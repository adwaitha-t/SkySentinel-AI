"""AI security assistant: answers questions about the monitoring session, grounded in
the frame index.

How an answer is produced (retrieve, then write, then check):

1. Route. A rule-based parser reads the question for intent (count, loitering, time
   window, suspicious activity, telemetry, a path...), objects (colour, make, model,
   type, clothing, plate), places ("near the gate") and times ("after midnight",
   "between 22:00 and 01:00").
2. Retrieve. It queries the SQLite index and builds a *fact pack*: short factual
   statements, each carrying the frame IDs and alert IDs that support it, plus a
   direct one-line answer computed in code. Counting and time arithmetic happen
   here, not in the language model.
3. Write. With GEMINI_API_KEY set, Gemini turns the fact pack into a readable
   answer. It is told to use only these facts and to cite them as [F12] /
   [ALT-0002]. Without a key, or if Gemini fails, the answer is rendered from the
   same facts by template (the rule-based fallback).
4. Check. Every frame or alert ID Gemini cites must exist in the fact pack. If not,
   its answer is discarded for the template answer and a warning is returned.
   If retrieval finds nothing, Gemini is not called at all: the answer is
   "no record of that", so there is nothing to invent from.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Callable, Optional

from .config import Settings, get_settings
from .database import FrameIndex
from .simulator import haversine_m

log = logging.getLogger(__name__)

LLM = Callable[[str, str], str]          # (system_instruction, prompt) -> text

COLORS = ("blue", "red", "white", "black", "grey", "gray", "silver", "green", "yellow", "orange", "brown", "dark")
SUBTYPE_WORDS = {
    "pickup": "pickup_truck", "pick-up": "pickup_truck", "box truck": "box_truck", "truck": "truck",
    "lorry": "truck", "sedan": "sedan", "car": "car", "van": "van", "suv": "suv", "hatchback": "hatchback",
    "cat": "cat", "dog": "dog",
}
TRUCKS = {"truck", "pickup_truck", "box_truck"}
CARS = {"car", "sedan", "hatchback", "suv"}
GARMENT_WORDS = ("hoodie", "jacket", "vest", "uniform", "overalls", "shirt", "coat")
ROLE_WORDS = {"guard": "security_guard", "worker": "delivery_staff", "delivery": "delivery_staff",
              "gardener": "grounds_staff"}
ZONE_WORDS = [   # (phrase, zone) - longest phrases first
    ("outside the gate", "street_front"), ("guard post", "guard_post"), ("main gate", "main_gate"),
    ("parking", "parking_lot"), ("loading", "loading_bay"), ("storage", "storage_yard"),
    ("container", "storage_yard"), ("fence", "north_fence"), ("perimeter", "north_fence"),
    ("garage", "garage"), ("driveway", "driveway"), ("lawn", "lawn"), ("garden", "lawn"),
    ("street", "street_front"), ("road", "street_front"), ("dock", "dock"), ("gate", "main_gate"),
    ("yard", "storage_yard"),
]
# object words the system has no detector for: asking about them must not match something else
UNKNOWN_OBJECTS = ("helicopter", "plane", "aircraft", "airplane", "boat", "bicycle", "bike", "motorcycle",
                   "motorbike", "scooter", "bus", "tractor", "horse", "cow", "bird", "deer", "ambulance",
                   "fire truck", "police car", "weapon", "gun", "knife", "fire", "smoke")
PLATE_RE = re.compile(r"\b([A-Za-z]{2}\s?\d{1,2}\s?[A-Za-z]{1,3}\s?\d{3,4})\b")
CLOCK_RE = r"(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?|midnight|noon|midday"


# --------------------------------------------------------------------------------------
# Data shapes
# --------------------------------------------------------------------------------------

@dataclass
class Fact:
    text: str
    frame_ids: list[int] = field(default_factory=list)
    alert_ids: list[str] = field(default_factory=list)

    def render(self) -> str:
        cites = [f"F{f}" for f in sorted(set(self.frame_ids))[:12]] + sorted(set(self.alert_ids))
        return f"{self.text} [{', '.join(cites)}]" if cites else self.text


@dataclass
class FactPack:
    intent: str
    lead: str                     # the direct answer, computed in code
    facts: list[Fact]
    found: bool = True

    def allowed_frames(self) -> set[int]:
        return {f for fact in self.facts for f in fact.frame_ids}

    def allowed_alerts(self) -> set[str]:
        return {a for fact in self.facts for a in fact.alert_ids}

    def as_text(self) -> str:
        return "\n".join(f"- {f.render()}" for f in self.facts)


@dataclass
class ParsedQuestion:
    text: str
    intents: list[str]
    colors: list[str] = field(default_factory=list)
    make: Optional[str] = None
    model: Optional[str] = None
    subtypes: list[str] = field(default_factory=list)
    garments: list[str] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    zones: list[str] = field(default_factory=list)
    near: bool = False
    plate: Optional[str] = None
    start: Optional[datetime] = None
    end: Optional[datetime] = None
    night: bool = False
    any_person: bool = False
    unknown_object: Optional[str] = None
    focus_track_ids: list[str] = field(default_factory=list)   # set by follow-up resolution

    @property
    def has_object(self) -> bool:
        return bool(self.colors or self.make or self.model or self.subtypes or self.garments
                    or self.roles or self.plate or self.focus_track_ids)

    @property
    def has_time(self) -> bool:
        return bool(self.start or self.end or self.night)


class LLMError(Exception):
    pass


# --------------------------------------------------------------------------------------
# Gemini
# --------------------------------------------------------------------------------------

class GeminiClient:
    """Thin wrapper over google-genai. The key comes from the environment only."""

    def __init__(self, api_key: str, model: str, timeout_s: float = 25.0):
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:                      # optional dependency
            raise LLMError("google-genai is not installed") from exc
        self._types = types
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self.model = model

    def __call__(self, system: str, prompt: str) -> str:
        try:
            resp = self._client.models.generate_content(
                model=self.model, contents=prompt,
                config=self._types.GenerateContentConfig(system_instruction=system, temperature=0.2,
                                                         max_output_tokens=1200))
        except Exception as exc:                        # network, quota, auth ...
            raise LLMError(f"{type(exc).__name__}: {str(exc)[:200]}") from exc
        text = (resp.text or "").strip()
        if not text:
            raise LLMError("empty response (possibly blocked by safety filters)")
        return text


SYSTEM_PROMPT = """You are SkySentinel, a security analyst assistant for a property monitored by a docked drone.
You answer questions about one monitoring session using ONLY the facts provided.

Rules:
- Use only the FACTS. Never add events, objects, times, people or vehicles that are not in them.
- Counts, times and durations in the facts and in DIRECT ANSWER were computed from the database: repeat them exactly, never recompute.
- Cite the facts you use with their tags exactly as given, e.g. [F12] or [F12, F13] or [ALT-0002]. Never cite an ID that is not in the facts.
- If the facts do not answer the question, say so plainly.
- The data comes from a simulated drone feed. Do not describe it as real camera footage.
- Be concise: start with a one- or two-sentence answer, then short bullet points if useful. Use plain language a property owner understands."""


# --------------------------------------------------------------------------------------
# Assistant
# --------------------------------------------------------------------------------------

def _hm(ts: datetime) -> str:
    return f"{ts:%H:%M}"


def _span(frames: list[int]) -> str:
    return ", ".join(f"F{f}" for f in sorted(set(frames)))


class SecurityAssistant:
    def __init__(self, index: FrameIndex, session_id: str, settings: Optional[Settings] = None,
                 llm: Optional[LLM] = None, use_llm: Optional[bool] = None):
        self.index = index
        self.session_id = session_id
        self.settings = settings or get_settings()
        self._llm = llm
        self._llm_error: Optional[str] = None
        if self._llm is None and (use_llm if use_llm is not None else self.settings.gemini_enabled):
            try:
                self._llm = GeminiClient(self.settings.gemini_api_key, self.settings.gemini_model)
            except LLMError as exc:
                self._llm_error = str(exc)
                log.warning("Gemini disabled: %s", exc)
        self._zones = {z["zone_id"]: z for z in index.zones(session_id)}
        stats = index.stats(session_id)
        self._start: Optional[datetime] = stats["start"]
        self._end: Optional[datetime] = stats["end"]

    @property
    def mode(self) -> str:
        return "gemini" if self._llm else "rule_based"

    # ---- public -----------------------------------------------------------------------

    def ask(self, question: str, history: Optional[list[dict]] = None) -> dict:
        question = (question or "").strip()
        if not question:
            raise ValueError("question is empty")
        if len(question) > 500:
            raise ValueError("question is too long (max 500 characters)")
        self.__dict__.pop("_tb", None)          # objects may have changed since the last question
        parsed = self.parse(question)
        self._carry_over(parsed, history)
        pack = self.retrieve(parsed)
        return self._respond(question, pack, history)

    def summarize(self) -> dict:
        self.__dict__.pop("_tb", None)
        pack = self._summary_pack()
        result = self._respond("Summarise this monitoring session for the property owner. Begin with a single "
                               "sentence that summarises the whole video, then the key points.", pack, None)
        result["one_sentence"] = pack.lead
        return result

    # ---- parsing ---------------------------------------------------------------------

    def parse(self, question: str) -> ParsedQuestion:
        q = question.lower()
        p = ParsedQuestion(text=question, intents=[])
        checks = [
            ("summary", r"\b(summar\w*|overview|recap|brief me|tl;?dr)\b"),
            ("count", r"\b(how many|number of|how often|count)\b|\bhow many times\b"),
            ("objects", r"\bwhat (objects|things|vehicles|people)\b|\b(what|which) .{0,20}\b(detected|seen|spotted|identified)\b|"
                        r"\bwhat did (you|the drone) (see|detect)\b|\blist (all )?(the )?objects\b"),
            ("loitering", r"\bloiter\w*|\blinger\w*|\bhang(ing)? around\b|\bwait(ing|ed)? (near|at|by)\b|\bstay(ed)? (near|at)\b"),
            ("suspicious", r"\bsuspicious\b|\balerts?\b|\bthreats?\b|\bincidents?\b|\bintru\w*|\bbreak[- ]?in\b|"
                           r"\btheft\b|\bsteal\w*|\bstole\b|\bdanger\w*|\bunusual\b|\bwrong\b|\bsecurity events?\b"),
            ("telemetry", r"\baltitude\b|\bbattery\b|\bwind\b|\btelemetry\b|\bflight\b|\bgps\b|\bsorties?\b|\bhow high\b|\bspeed\b"),
            ("path", r"\bwhere did\b|\bwhere (was|were|is)\b|\broute\b|\bpath\b|\bgo after\b|\bwent\b"),
            ("events", r"\bshow (me )?(all|every)\b|\bevents?\b|\bactivity\b|\bsightings?\b"),
        ]
        for name, pattern in checks:
            if re.search(pattern, q):
                p.intents.append(name)

        p.colors = [("grey" if c == "gray" else c) for c in COLORS if re.search(rf"\b{c}\b", q)]
        if re.search(r"\bford\b", q):
            p.make = "Ford"
        if re.search(r"\bf-?150\b", q):
            p.model, p.make = "F150", "Ford"
            if "truck" not in q and "pickup" not in q:
                p.subtypes.append("pickup_truck")
        for word, sub in SUBTYPE_WORDS.items():
            if re.search(rf"\b{word}s?\b", q) and sub not in p.subtypes:
                if sub == "truck" and ("pickup_truck" in p.subtypes or "box_truck" in p.subtypes):
                    continue
                p.subtypes.append(sub)
        p.garments = [g for g in GARMENT_WORDS if re.search(rf"\b{g}s?\b", q)]
        q_people = q.replace("guard post", " ")           # a place, not a guard
        p.roles = sorted({r for w, r in ROLE_WORDS.items() if re.search(rf"\b{w}s?\b", q_people)})
        for word in UNKNOWN_OBJECTS:
            if re.search(rf"\b{word}s?\b", q):
                p.unknown_object = word
                break
        known_after_color = set(SUBTYPE_WORDS) | set(GARMENT_WORDS) | set(ROLE_WORDS) | {
            "ford", "f150", "f-150", "person", "man", "woman", "people", "vehicle", "vehicles", "one", "ones"}
        for c in p.colors:
            m2 = re.search(rf"\b{c}\s+([a-z0-9-]+)", q)
            if m2 and m2.group(1) not in known_after_color and not m2.group(1).rstrip("s") in known_after_color \
                    and not p.subtypes and not p.garments and not p.roles and not p.unknown_object:
                p.unknown_object = f"{c} {m2.group(1)}"
        p.any_person = bool(re.search(r"\b(anyone|anybody|someone|somebody|person|people|man|woman|intruder)\b", q))
        m = PLATE_RE.search(question)
        if m and re.search(r"\d", m.group(1)) and len(re.sub(r"\D", "", m.group(1))) >= 4:
            p.plate = m.group(1).upper()

        rest = q
        for phrase, zone in ZONE_WORDS:
            if phrase in rest:
                if zone not in p.zones:
                    p.zones.append(zone)
                rest = rest.replace(phrase, " ")
        p.near = bool(re.search(r"\b(near|around|by|close to|outside)\b", q))
        self._parse_time(q, p)
        return p

    def _carry_over(self, p: ParsedQuestion, history: Optional[list[dict]]) -> None:
        """Follow-ups like 'where did they go after that?' reuse the previous question's subject."""
        if not history or p.has_object or p.zones:
            return
        prev = next((h["content"] for h in reversed(history) if h.get("role") == "user"), None)
        if not prev or not re.search(r"\b(it|they|them|he|she|that|this|the same|its|their)\b", p.text.lower()):
            return
        old = self.parse(prev)
        if old.has_object:
            for attr in ("colors", "make", "model", "subtypes", "garments", "roles", "plate", "zones"):
                setattr(p, attr, getattr(old, attr))
            p.any_person = p.any_person or old.any_person
            return
        # the previous question named nobody ("was anyone loitering?"): 'they' is whoever
        # the previous answer was about - the first tracked object it mentions
        answer = next((str(h.get("content", "")) for h in reversed(history) if h.get("role") == "assistant"), "")
        first = answer.split("Supporting records:")[0].lower() or answer.lower()
        hits = [(first.find(t["label"].lower()), t["track_id"]) for t in self._tracks()
                if t["label"].lower() in first]
        if hits:
            p.focus_track_ids = [min(hits)[1]]

    def _clock(self, hh: str, mm: Optional[str], ampm: Optional[str], word: str) -> Optional[time]:
        if word == "midnight":
            return time(0, 0)
        if word in ("noon", "midday"):
            return time(12, 0)
        h, m = int(hh), int(mm or 0)
        if ampm:
            ampm = ampm.replace(".", "")
            if ampm == "pm" and h < 12:
                h += 12
            if ampm == "am" and h == 12:
                h = 0
        return time(h, m) if 0 <= h < 24 and 0 <= m < 60 else None

    def _resolve(self, t: time) -> datetime:
        """Map a clock time onto the session: the occurrence inside the session span."""
        day0: date = self._start.date() if self._start else date.today()
        dt = datetime.combine(day0, t)
        if self._start and dt < self._start - timedelta(hours=1):
            dt += timedelta(days=1)
        return dt

    def _parse_time(self, q: str, p: ParsedQuestion) -> None:
        def clock(m, offset=0):
            return self._clock(m.group(1 + offset), m.group(2 + offset), m.group(3 + offset), m.group(0 + offset))

        if m := re.search(rf"\bbetween\s+(({CLOCK_RE}))\s+and\s+(({CLOCK_RE}))", q):
            a = self._word_or_clock(m.group(1))
            b = self._word_or_clock(m.group(6))
            if a and b:
                p.start, p.end = self._resolve(a), self._resolve(b)
                if p.end < p.start:
                    p.end += timedelta(days=1)
                return
        if m := re.search(rf"\b(after|since|from|past)\s+({CLOCK_RE})", q):
            t = self._word_or_clock(m.group(2))
            if t:
                p.start = self._resolve(t)
        if m := re.search(rf"\b(before|until|till|by)\s+({CLOCK_RE})", q):
            t = self._word_or_clock(m.group(2))
            if t:
                p.end = self._resolve(t)
        if m := re.search(rf"\bat\s+(({CLOCK_RE}))\b", q):
            t = self._word_or_clock(m.group(1))
            if t and not (p.start or p.end):
                c = self._resolve(t)
                p.start, p.end = c - timedelta(minutes=15), c + timedelta(minutes=15)
        day0 = self._start.date() if self._start else date.today()
        for word, (a, b) in {"morning": (6, 12), "afternoon": (12, 17), "evening": (17, 21)}.items():
            if re.search(rf"\b{word}\b", q) and not (p.start or p.end):
                p.start, p.end = datetime.combine(day0, time(a)), datetime.combine(day0, time(b))
        if re.search(r"\b(at night|night|overnight|tonight|after dark|nighttime|night-time)\b", q) and not (p.start or p.end):
            p.night = True

    def _word_or_clock(self, s: str) -> Optional[time]:
        s = s.strip()
        if s in ("midnight", "noon", "midday"):
            return self._clock("0", None, None, s)
        m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?", s)
        if not m:
            return None
        if not m.group(2) and not m.group(3) and int(m.group(1)) > 24:
            return None
        return self._clock(m.group(1), m.group(2), m.group(3), "")

    # ---- retrieval --------------------------------------------------------------------

    def retrieve(self, p: ParsedQuestion) -> FactPack:
        i = p.intents
        if p.unknown_object and not (p.subtypes or p.garments or p.roles):
            seen = sorted({t["display_name"] for t in self._tracks()})
            return FactPack("unknown_object", f"There is no record of a {p.unknown_object} in this session. "
                                              f"The objects on record are: {'; '.join(seen) or 'none'}.", [], found=False)
        if "summary" in i and not (p.has_object or p.has_time):
            return self._summary_pack()
        if "telemetry" in i and not p.has_object:
            return self._telemetry_pack(p)
        if "loitering" in i:
            return self._loitering_pack(p)
        if "count" in i and (p.has_object or p.any_person):
            return self._count_pack(p)
        if "objects" in i and not p.has_object and not p.has_time:
            return self._objects_pack()
        if "suspicious" in i and not p.has_object:
            return self._suspicious_pack(p)
        if p.has_time:
            return self._time_pack(p)
        if "path" in i and (p.has_object or p.any_person):
            return self._path_pack(p)
        if p.has_object:
            return self._object_activity_pack(p)
        if p.zones:
            return self._zone_pack(p)
        if "count" in i or "objects" in i:
            return self._objects_pack()
        return self._text_pack(p)

    # helpers
    def _tracks(self) -> list[dict]:
        return self.index.tracks(self.session_id)

    def _zone_name(self, zid: Optional[str]) -> str:
        return self._zones[zid]["name"].lower() if zid in self._zones else (zid or "unknown place").replace("_", " ")

    def match_tracks(self, p: ParsedQuestion) -> list[dict]:
        if p.focus_track_ids:
            return [t for t in self._tracks() if t["track_id"] in p.focus_track_ids]
        out = []
        for t in self._tracks():
            s = t["summary"]
            attrs = " ".join(s.get("attributes", [])).lower()
            if p.plate and p.plate.replace(" ", "") not in {x.replace(" ", "") for x in s.get("plates", [])}:
                continue
            if p.model and (s.get("model") or "").replace("-", "").upper() != p.model:
                continue
            if p.make and (s.get("make") or "").lower() != p.make.lower():
                continue
            if p.subtypes:
                ok = False
                for sub in p.subtypes:
                    family = TRUCKS if sub == "truck" else CARS if sub == "car" else {sub}
                    ok |= t["subtype"] in family
                if not ok:
                    continue
            if p.garments and not all(g in attrs for g in p.garments):
                continue
            if p.roles and t.get("role") not in p.roles:
                continue
            if p.colors:
                own = {(t.get("color") or "").lower()} | set(attrs.split())
                if not all(c in own for c in p.colors):
                    continue
            if (p.garments or p.roles or (p.any_person and not p.subtypes)) and t["category"] != "person":
                continue
            out.append(t)
        return out

    def _expand_near(self, zones: list[str]) -> list[str]:
        out = list(zones)
        for z in zones:
            if z not in self._zones:
                continue
            for other, zz in self._zones.items():
                if other not in out and haversine_m(self._zones[z]["lat"], self._zones[z]["lon"],
                                                    zz["lat"], zz["lon"]) <= 40:
                    out.append(other)
        return out

    def _alert_fact(self, a: dict, with_evidence: bool = True) -> Fact:
        ev = f" Why: {' '.join(a['evidence'][:2])}" if with_evidence and a["evidence"] else ""
        return Fact(f"{a['severity'].upper()} alert at {_hm(a['created_at'])}: {a['description']}{ev} "
                    f"Recommended: {a['recommendation']}", a["frame_ids"], [a["alert_id"]])

    # ---- packs ------------------------------------------------------------------------

    def _summary_pack(self) -> FactPack:
        s = self.index.stats(self.session_id)
        tracks = self._tracks()
        alerts = self.index.alerts(self.session_id)
        sec = [a for a in alerts if a["track_ids"]]
        flight = [a for a in alerts if not a["track_ids"]]
        facts = [Fact(f"Session {self.session_id} (simulated feed): {s['frames']} frames over {s['sorties']} drone sorties "
                      f"from {s['start']:%d %b %H:%M} to {s['end']:%d %b %H:%M}; {s['detections']} detections of "
                      f"{s['unique_objects']} distinct objects; {s['alerts']} alerts in {s['incidents']} incident(s).")]
        for t in tracks:
            if t["category"] == "vehicle":
                sm = t["summary"]
                visits = "; ".join(
                    f"visit {v['number']} {v['start'][11:16]}-{v['end'][11:16]}"
                    + (" entered" if v["entry_frame"] else "") + (" left" if v["exit_frame"] else "")
                    for v in sm["visit_log"])
                facts.append(Fact(f"{t['display_name']}: {t['sightings']} sightings, {t['visits']} visits, "
                                  f"{t['entries']} entries, {t['exits']} exits ({visits}).", sm["frame_ids"][:6]))
        for ev in self.index.events(self.session_id, event_type="person_vehicle_link"):
            facts.append(Fact(ev["description"], ev["frame_ids"]))
        for a in sec + flight:
            facts.append(self._alert_fact(a, with_evidence=False))
        people = [t for t in tracks if t["category"] == "person"]
        benign = [t for t in people if t.get("role")]
        if benign:
            facts.append(Fact("Recognised on-duty people, not flagged: " + "; ".join(
                f"{t['label']} ({t['sightings']} sightings)" for t in benign) + ".",
                [t["summary"]["frame_ids"][0] for t in benign]))
        # one-sentence summary, from data
        f150 = next((t for t in tracks if t["subtype"] == "pickup_truck"), None)
        intr = next((self._tracks_by_id().get(tid) for a in sec for tid in a["track_ids"]
                     if self._tracks_by_id().get(tid, {}).get("category") == "person"), None)
        veh = next((self._tracks_by_id().get(tid) for a in sec for tid in a["track_ids"]
                    if self._tracks_by_id().get(tid, {}).get("category") == "vehicle"), None)
        parts = [f"Across {s['sorties']} simulated drone sorties ({s['start']:%d %b %H:%M} to {s['end']:%d %b %H:%M}) "
                 f"the agent tracked {s['unique_objects']} objects"]
        if f150:
            parts.append(f"; routine daytime traffic included the {f150['label']} entering {f150['entries']} times")
        if intr and veh:
            n_crit = sum(1 for a in sec if a["severity"] == "critical")
            parts.append(f", but after dark a {veh['label']} seen {veh['visits']} times dropped off a "
                         f"{intr['label']} who loitered at the {self._zone_name(intr['summary'].get('max_dwell_zone'))}, "
                         f"entered restricted areas and left with an item ({len(sec)} security alerts, {n_crit} critical)")
        elif sec:
            parts.append(f", raising {len(sec)} security alerts")
        else:
            parts.append(" with no security alerts")
        if flight:
            parts.append(f", plus {len(flight)} flight-safety alerts")
        lead = "".join(parts) + "."
        return FactPack("summary", lead, facts)

    def _tracks_by_id(self) -> dict[str, dict]:
        if not hasattr(self, "_tb"):
            self._tb = {t["track_id"]: t for t in self._tracks()}
        return self._tb

    def _objects_pack(self) -> FactPack:
        tracks = self._tracks()
        if not tracks:
            return FactPack("objects", "No objects have been detected in this session.", [], found=False)
        by_cat: dict[str, list[dict]] = {}
        for t in tracks:
            by_cat.setdefault(t["category"], []).append(t)
        facts = []
        for cat in ("vehicle", "person", "animal"):
            for t in by_cat.get(cat, []):
                role = f", recognised as {t['role'].replace('_', ' ')}" if t.get("role") else ""
                facts.append(Fact(f"{cat.title()}: {t['display_name']} - {t['sightings']} sightings, "
                                  f"{_hm(t['first_seen'])}-{_hm(t['last_seen'])}{role}.", t["summary"]["frame_ids"][:4]))
        counts = ", ".join(f"{len(by_cat.get(c, []))} {c}{'s' if len(by_cat.get(c, [])) != 1 else ''}"
                           for c in ("vehicle", "person", "animal") if by_cat.get(c))
        n_det = self.index.stats(self.session_id)["detections"]
        lead = (f"{len(tracks)} distinct objects were detected ({counts}) across {n_det} detections: "
                + "; ".join(t["display_name"] for t in tracks) + ".")
        return FactPack("objects", lead, facts)

    def _count_pack(self, p: ParsedQuestion) -> FactPack:
        tracks = self.match_tracks(p)
        what = p.text.strip().rstrip("?")
        if not tracks:
            vehicles = [t["display_name"] for t in self._tracks() if t["category"] == "vehicle"]
            return FactPack("count", f"There is no record of that object in this session. "
                                     f"Vehicles on record: {'; '.join(vehicles) or 'none'}.", [], found=False)
        facts, leads = [], []
        for t in tracks:
            sm = t["summary"]
            if t["category"] == "vehicle":
                entries = self.index.events(self.session_id, event_type="vehicle_entry", track_id=t["track_id"])
                exits = self.index.events(self.session_id, event_type="vehicle_exit", track_id=t["track_id"])
                for e in entries + exits:
                    facts.append(Fact(e["description"], e["frame_ids"]))
                for v in sm["visit_log"]:
                    note = "entry observed" if v["entry_frame"] else ("entry not observed (first seen inside)"
                                                                      if v["entry_inferred"] else "seen outside the property only")
                    facts.append(Fact(f"Visit {v['number']} of {t['display_name']}: {v['start'][11:16]} to "
                                      f"{v['end'][11:16]}, {note}{', exit observed' if v['exit_frame'] else ''}.",
                                      v.get("frame_ids") or [x for x in (v["entry_frame"], v["exit_frame"]) if x]))
                facts.append(Fact(f"{t['display_name']} appears in {t['sightings']} frames in total.", sm["frame_ids"]))
                vl = sm["visit_log"]
                inferred = sum(1 for v in vl if v["entry_inferred"])
                outside = sum(1 for v in vl if not v["on_property"])
                parts = [f"{t['entries']} observed entr{'ies' if t['entries'] != 1 else 'y'} through the gate"]
                if inferred:
                    parts.append(f"{inferred} visit{'s' if inferred != 1 else ''} first seen already inside")
                if outside:
                    parts.append(f"{outside} on the street outside only")
                parts.append(f"{t['exits']} exit{'s' if t['exits'] != 1 else ''}")
                leads.append(f"the {t['display_name']} made {t['visits']} separate appearance"
                             f"{'s' if t['visits'] != 1 else ''} ({', '.join(parts)}) and was seen in "
                             f"{t['sightings']} frames")
            else:
                facts.append(Fact(f"{t['display_name']}: {t['sightings']} sightings between {_hm(t['first_seen'])} "
                                  f"and {_hm(t['last_seen'])}, places: "
                                  f"{', '.join(self._zone_name(z) for z in sm['zone_path'])}.", sm["frame_ids"]))
                leads.append(f"the {t['display_name']} was seen in {t['sightings']} frames")
        lead = "In this session, " + "; ".join(leads) + "."
        if len(tracks) > 1:
            cats = {t["category"] for t in tracks}
            noun = ("people" if cats == {"person"} else "vehicles" if cats == {"vehicle"} else "objects")
            lead = f"{len(tracks)} distinct {noun} match. " + lead
        return FactPack("count", lead, facts)

    def _loitering_pack(self, p: ParsedQuestion) -> FactPack:
        zones = self._expand_near(p.zones) if (p.zones and p.near) else p.zones
        alerts = [a for a in self.index.alerts(self.session_id, rule_id="loitering")
                  if not zones or a["zone_id"] in zones]
        facts = [self._alert_fact(a) for a in alerts]
        alerted = {(tid, a["zone_id"]) for a in alerts for tid in a["track_ids"]}
        # other long stays in those zones that were judged benign - reported for transparency
        best: dict[tuple, dict] = {}
        for ev in self.index.events(self.session_id, event_type="dwell"):
            if zones and ev["zone_id"] not in zones:
                continue
            key = (ev["track_id"], ev["zone_id"])
            if key not in alerted and (key not in best or ev["details"]["minutes"] > best[key]["details"]["minutes"]):
                best[key] = ev
        tb = self._tracks_by_id()
        for (tid, zid), ev in best.items():
            t = tb.get(tid, {})
            role = t.get("role")
            why = (f"not flagged: recognised on-duty {role.replace('_', ' ')}" if role
                   else "not flagged: below the loitering threshold for that time of day")
            facts.append(Fact(f"{ev['description']} ({why}).", ev["frame_ids"]))
        where = " or ".join(self._zone_name(z) for z in zones) if zones else "anywhere on the property"
        if alerts:
            a = alerts[0]
            lead = (f"Yes. {a['description']} This raised alert {a['alert_id']} ({a['severity']}).")
            if len(alerts) > 1:
                lead += f" {len(alerts) - 1} more loitering alert(s) were raised."
        else:
            lead = f"No loitering was flagged at {where}."
        if not facts:
            return FactPack("loitering", lead + " No one stayed in one place long enough to measure.", [], found=True)
        return FactPack("loitering", lead, facts)

    def _time_pack(self, p: ParsedQuestion) -> FactPack:
        start, end = p.start, p.end
        events = self.index.events(self.session_id, start=start, end=end)
        alerts = self.index.alerts(self.session_id)
        if p.night:
            is_night = lambda ts: ts.hour >= 19 or ts.hour < 6
            events = [e for e in events if is_night(e["timestamp"])]
            alerts = [a for a in alerts if is_night(a["created_at"])]
            label = "at night (19:00-06:00)"
        else:
            alerts = [a for a in alerts if (not start or a["created_at"] >= start) and (not end or a["created_at"] <= end)]
            label = (f"between {start:%d %b %H:%M} and {end:%d %b %H:%M}" if start and end
                     else f"after {start:%d %b %H:%M}" if start else f"before {end:%d %b %H:%M}")
        if p.zones:
            events = [e for e in events if e["zone_id"] in p.zones]
            alerts = [a for a in alerts if a["zone_id"] in p.zones]
        if p.has_object:
            ids = {t["track_id"] for t in self.match_tracks(p)}
            events = [e for e in events if e["track_id"] in ids]
            alerts = [a for a in alerts if set(a["track_ids"]) & ids]
        frames = self.index.search_frames(self.session_id, start=start, end=end, limit=1000)["frames"]
        if p.night:
            frames = [f for f in frames if f["lighting"] == "night"]
        if p.zones:
            frames = [f for f in frames if f["zone_id"] in p.zones or any(d["zone_id"] in p.zones for d in f["detections"])]
        if p.has_object:
            frames = [f for f in frames if any(d["track_id"] in ids for d in f["detections"])]
        if not events and not alerts:
            return FactPack("time", f"Nothing was recorded {label}" +
                            (f" ({len(frames)} frames were captured, all without notable events)." if frames else "."),
                            [Fact(f"{len(frames)} frames captured {label}.", [f["frame_id"] for f in frames][:10])]
                            if frames else [], found=bool(frames))
        facts = [Fact(f"{_hm(e['timestamp'])} - {e['description']}", e["frame_ids"])
                 for e in events if e["event_type"] != "dwell" or e["details"].get("minutes", 0) >= 5][:40]
        facts += [self._alert_fact(a, with_evidence=False) for a in alerts]
        sev = {}
        for a in alerts:
            sev[a["severity"]] = sev.get(a["severity"], 0) + 1
        sev_txt = ", ".join(f"{n} {s}" for s, n in sorted(sev.items(), key=lambda kv: -["low", "medium", "high", "critical"].index(kv[0])))
        lead = (f"{label[0].upper() + label[1:]}: {len(frames)} frames, {len(events)} recorded events and "
                f"{len(alerts)} alert{'s' if len(alerts) != 1 else ''}{f' ({sev_txt})' if sev_txt else ''}.")
        if alerts:
            lead += " Most serious: " + max(alerts, key=lambda a: ["low", "medium", "high", "critical"].index(a["severity"]))["title"] + "."
        return FactPack("time", lead, facts)

    def _suspicious_pack(self, p: ParsedQuestion) -> FactPack:
        alerts = self.index.alerts(self.session_id)
        if p.zones:
            alerts = [a for a in alerts if a["zone_id"] in p.zones]
        if not alerts:
            return FactPack("suspicious", "No suspicious events or alerts were recorded" +
                            (f" at {', '.join(self._zone_name(z) for z in p.zones)}." if p.zones else "."), [], found=False)
        sec = [a for a in alerts if a["track_ids"]]
        flight = [a for a in alerts if not a["track_ids"]]
        facts = [self._alert_fact(a) for a in sec + flight]
        incidents = sorted({a["incident_id"] for a in sec if a["incident_id"]})
        tb = self._tracks_by_id()
        for inc in incidents:
            members = [a for a in sec if a["incident_id"] == inc]
            people = {tid for a in members for tid in a["track_ids"] if tb.get(tid, {}).get("category") == "person"}
            for tid in people:
                path = " -> ".join(self._zone_name(z) for z in tb[tid]["summary"]["zone_path"])
                facts.append(Fact(f"{inc}: {tb[tid]['label']} route: {path}.", tb[tid]["summary"]["frame_ids"]))
        lead = (f"{len(sec)} security alert{'s' if len(sec) != 1 else ''}"
                + (f" forming {len(incidents)} incident{'s' if len(incidents) != 1 else ''}" if incidents else "")
                + (f", plus {len(flight)} flight-safety alert{'s' if len(flight) != 1 else ''}" if flight else "") + ". "
                + "In order: " + "; ".join(f"{_hm(a['created_at'])} {a['title']} ({a['severity']})" for a in sec + flight) + ".")
        return FactPack("suspicious", lead, facts)

    def _telemetry_pack(self, p: ParsedQuestion) -> FactPack:
        tel = self.index.telemetry(self.session_id)
        if not tel:
            return FactPack("telemetry", "No telemetry has been recorded.", [], found=False)
        alt = [t["altitude_m"] for t in tel]
        hi = max(tel, key=lambda t: t["altitude_m"])
        lo = min((t for t in tel if t["flight_mode"] not in ("TAKEOFF", "LANDING", "RTL")), key=lambda t: t["altitude_m"])
        bat = min(tel, key=lambda t: t["battery_pct"])
        wind = max(tel, key=lambda t: t["wind_speed_mps"])
        sorties = sorted({t["sortie_id"] for t in tel})
        facts = [
            Fact(f"{len(tel)} telemetry samples over {len(sorties)} sorties; altitude ranged {min(alt):.0f}-{max(alt):.0f} m "
                 f"(average {sum(alt) / len(alt):.0f} m).", []),
            Fact(f"Highest altitude {hi['altitude_m']:.0f} m at {_hm(hi['timestamp'])}.", [hi["frame_id"]]),
            Fact(f"Lowest patrol altitude {lo['altitude_m']:.0f} m at {_hm(lo['timestamp'])}.", [lo["frame_id"]]),
            Fact(f"Lowest battery {bat['battery_pct']:.0f}% at {_hm(bat['timestamp'])} ({bat['flight_mode']}).", [bat["frame_id"]]),
            Fact(f"Strongest wind {wind['wind_speed_mps']:.1f} m/s at {_hm(wind['timestamp'])}.", [wind["frame_id"]]),
        ]
        flight = [a for a in self.index.alerts(self.session_id) if not a["track_ids"]]
        facts += [self._alert_fact(a) for a in flight]
        lead = (f"The drone flew {len(sorties)} sorties. Altitude stayed between {min(alt):.0f} and {max(alt):.0f} m; "
                + (f"{len(flight)} flight-safety alert{'s' if len(flight) != 1 else ''} were raised: "
                   + "; ".join(f"{a['title']} at {_hm(a['created_at'])}" for a in flight) + "."
                   if flight else "no flight-safety alerts were raised."))
        return FactPack("telemetry", lead, facts)

    def _path_pack(self, p: ParsedQuestion) -> FactPack:
        tracks = [t for t in self.match_tracks(p) if t["category"] == "person"] or self.match_tracks(p)
        if not tracks and p.any_person:
            tracks = [t for t in self._tracks() if t["category"] == "person"]
        if not tracks:
            return FactPack("path", "There is no record of that person or object in this session.", [], found=False)
        facts, leads = [], []
        tb = self._tracks_by_id()
        for t in tracks[:4]:
            sm = t["summary"]
            path = " -> ".join(self._zone_name(z) for z in sm["zone_path"])
            facts.append(Fact(f"{t['display_name']} route: {path} ({_hm(t['first_seen'])}-{_hm(t['last_seen'])}).",
                              sm["frame_ids"]))
            for ev in self.index.events(self.session_id, track_id=t["track_id"]):
                if ev["event_type"] in ("zone_transition", "person_vehicle_link", "vehicle_entry", "vehicle_exit"):
                    facts.append(Fact(ev["description"], ev["frame_ids"]))
            for vid in sm.get("linked_tracks", []):
                if vid in tb:
                    facts.append(Fact(f"{t['label']} is linked to the {tb[vid]['display_name']}.",
                                      tb[vid]["summary"]["frame_ids"][-2:]))
            leads.append(f"The {t['display_name']} went: {path}")
        return FactPack("path", ". ".join(leads) + ".", facts)

    def _object_activity_pack(self, p: ParsedQuestion) -> FactPack:
        tracks = self.match_tracks(p)
        if not tracks:
            return FactPack("object", "There is no record of that object in this session.", [], found=False)
        facts = []
        for t in tracks:
            for ev in self.index.events(self.session_id, track_id=t["track_id"]):
                if ev["event_type"] == "dwell" and ev["details"].get("minutes", 0) < 5:
                    continue
                facts.append(Fact(f"{_hm(ev['timestamp'])} - {ev['description']}", ev["frame_ids"]))
            frames = self.index.search_frames(self.session_id, track_id=t["track_id"], limit=200)["frames"]
            for f in frames:
                facts.append(Fact(f"Frame at {_hm(f['timestamp'])}, {self._zone_name(f['zone_id'])}: {f['description']}",
                                  [f["frame_id"]]))
            for a in self.index.alerts(self.session_id):
                if t["track_id"] in a["track_ids"]:
                    facts.append(self._alert_fact(a, with_evidence=False))
        names = "; ".join(f"{t['display_name']} ({t['sightings']} sightings, {_hm(t['first_seen'])}-{_hm(t['last_seen'])})"
                          for t in tracks)
        n_frames = len({f for x in facts for f in x.frame_ids})
        return FactPack("object", f"Found {len(tracks)} matching object{'s' if len(tracks) != 1 else ''}: {names}, "
                                  f"in {n_frames} frames.", facts[:60])

    def _zone_pack(self, p: ParsedQuestion) -> FactPack:
        zones = self._expand_near(p.zones) if p.near else p.zones
        facts = []
        for z in zones:
            for f in self.index.search_frames(self.session_id, zone=z, limit=200)["frames"]:
                facts.append(Fact(f"{_hm(f['timestamp'])} at {self._zone_name(z)}: {f['description']}", [f["frame_id"]]))
        alerts = [a for a in self.index.alerts(self.session_id) if a["zone_id"] in zones]
        facts += [self._alert_fact(a, with_evidence=False) for a in alerts]
        where = ", ".join(self._zone_name(z) for z in zones)
        if not facts:
            return FactPack("zone", f"Nothing was recorded at {where}.", [], found=False)
        return FactPack("zone", f"{len(facts) - len(alerts)} frames show the {where}; {len(alerts)} alert"
                                f"{'s' if len(alerts) != 1 else ''} were raised there.", facts)

    def _text_pack(self, p: ParsedQuestion) -> FactPack:
        stop = {"the", "a", "an", "was", "were", "is", "are", "did", "do", "does", "any", "what", "who", "when",
                "where", "how", "there", "of", "in", "on", "at", "to", "show", "me", "all", "and", "or", "it", "i",
                "you", "see", "happen", "happened", "tell", "about"}
        words = [w for w in re.findall(r"[a-z0-9]+", p.text.lower()) if w not in stop and len(w) > 2]
        if not words:
            return FactPack("search", "I could not tell what to look for. Try asking about an object (\"the red sedan\"), "
                                      "a place (\"the storage yard\"), a time (\"after midnight\") or \"suspicious events\".",
                            [], found=False)
        hits: dict[int, dict] = {}
        for w in words:                         # any word may match; rank by how many match
            for f in self.index.search_frames(self.session_id, text_query=w, limit=200)["frames"]:
                hits.setdefault(f["frame_id"], {"f": f, "n": 0})["n"] += 1
        if not hits:
            return FactPack("search", f"No frames mention {', '.join(words)}.", [], found=False)
        ranked = sorted(hits.values(), key=lambda h: (-h["n"], h["f"]["frame_id"]))[:10]
        facts = [Fact(f"{_hm(h['f']['timestamp'])} at {self._zone_name(h['f']['zone_id'])}: {h['f']['description']}",
                      [h["f"]["frame_id"]]) for h in sorted(ranked, key=lambda h: h["f"]["frame_id"])]
        return FactPack("search", f"{len(hits)} frames mention {', '.join(words)}; the most relevant are listed.", facts)

    # ---- answer writing and checking ---------------------------------------------------

    def _rule_answer(self, pack: FactPack) -> str:
        if not pack.facts:
            return pack.lead
        lines = [pack.lead, "", "Supporting records:"] + [f"- {f.render()}" for f in pack.facts[:25]]
        if len(pack.facts) > 25:
            lines.append(f"- ... and {len(pack.facts) - 25} more records.")
        return "\n".join(lines)

    @staticmethod
    def check_grounding(answer: str, pack: FactPack) -> dict:
        """Every [F..] / ALT-.... citation must come from the fact pack."""
        cited_frames = {int(x) for group in re.findall(r"\[([^\]]*)\]", answer)
                        for x in re.findall(r"\bF(\d+)\b", group)}
        cited_frames |= {int(x) for x in re.findall(r"\bframes?\s+(\d+)\b", answer, flags=re.I)}
        cited_alerts = set(re.findall(r"\bALT-\d{4}\b", answer))
        unknown = sorted([f"F{f}" for f in cited_frames - pack.allowed_frames()]
                         + list(cited_alerts - pack.allowed_alerts()))
        return {"cited_frames": sorted(cited_frames), "cited_alerts": sorted(cited_alerts),
                "unknown_citations": unknown, "passed": not unknown}

    def _respond(self, question: str, pack: FactPack, history: Optional[list[dict]]) -> dict:
        base = {
            "question": question, "intent": pack.intent, "found": pack.found,
            "facts": [{"text": f.text, "frame_ids": f.frame_ids, "alert_ids": f.alert_ids} for f in pack.facts],
            "citations": {"frames": sorted(pack.allowed_frames()), "alerts": sorted(pack.allowed_alerts())},
            "warning": None,
        }
        if self._llm is None:
            warning = f"Gemini unavailable ({self._llm_error}); rule-based answer." if self._llm_error else None
            return {**base, "answer": self._rule_answer(pack), "mode": "rule_based",
                    "grounding": {"passed": True, "unknown_citations": [], "checked": False}, "warning": warning}
        if not pack.found or not pack.facts:
            # nothing retrieved: do not give the model room to invent
            return {**base, "answer": pack.lead, "mode": "rule_based",
                    "grounding": {"passed": True, "unknown_citations": [], "checked": False}}

        convo = ""
        if history:
            turns = [h for h in history if h.get("role") in ("user", "assistant")][-4:]
            convo = "RECENT CONVERSATION (for context only, not a source of facts):\n" + "\n".join(
                f"{h['role']}: {str(h.get('content', ''))[:400]}" for h in turns) + "\n\n"
        prompt = (f"{convo}QUESTION: {question}\n\nDIRECT ANSWER (computed from the database): {pack.lead}\n\n"
                  f"FACTS (each ends with the IDs of the frames/alerts that support it):\n{pack.as_text()}\n\n"
                  "Write the answer now, citing facts with their tags.")
        try:
            text = self._llm(SYSTEM_PROMPT, prompt)
        except LLMError as exc:
            log.warning("Gemini call failed: %s", exc)
            return {**base, "answer": self._rule_answer(pack), "mode": "rule_based",
                    "grounding": {"passed": True, "unknown_citations": [], "checked": False},
                    "warning": f"Gemini call failed ({exc}); showing the rule-based answer."}
        grounding = {**self.check_grounding(text, pack), "checked": True}
        if not grounding["passed"]:
            log.warning("Gemini cited records not in the fact pack: %s", grounding["unknown_citations"])
            return {**base, "answer": self._rule_answer(pack), "mode": "rule_based", "grounding": grounding,
                    "rejected_llm_answer": text,
                    "warning": "Gemini's answer cited records that were not retrieved "
                               f"({', '.join(grounding['unknown_citations'])}), so it was discarded for the rule-based answer."}
        return {**base, "answer": text, "mode": "gemini", "grounding": grounding}

"""Perception: turn a frame into a list of `Detection`s.

Every detector implements the same one-method interface, `detect(frame)`, so the
rest of the pipeline does not care where detections come from:

* `SimulatedDetector` - reads the simulator's ground-truth annotations. This is the
  stand-in for a real object detector (e.g. YOLO + a colour/plate classifier). It strips
  the simulator's track identity, so re-identification downstream is real work.
* `CaptionDetector` - reads only the frame's text caption ("A blue Ford F150 is
  entering through the main gate") with deterministic language rules. This is what
  you would run over the output of a vision-language model, and it lets a user type a
  new frame by hand and push it through the same pipeline.

A real CV model plugs in as a third class with the same `detect` method.

Nothing here claims real video understanding: both detectors work on simulated data.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Protocol

from .models import Detection, Frame, Lighting, ObjectCategory
from .simulator import ZONES


class Detector(Protocol):
    name: str

    def detect(self, frame: Frame) -> list[Detection]: ...


def _zone_point(zone_id: str, frame: Frame) -> tuple[float, float]:
    zone = ZONES.get(zone_id)
    if zone is None:                       # unknown zone: fall back to where the drone is
        return frame.telemetry.lat, frame.telemetry.lon
    return zone.lat, zone.lon


# --------------------------------------------------------------------------------------
# Structured (simulated) detector
# --------------------------------------------------------------------------------------

class SimulatedDetector:
    """Detections from simulated ground truth, with realistic degradation.

    At night (thermal camera) colour is unreliable, so confidence drops by 10%.
    Objects below `min_confidence` are discarded, as a real detector would threshold.
    """
    name = "simulated"

    def __init__(self, min_confidence: float = 0.5, night_penalty: float = 0.9):
        self.min_confidence = min_confidence
        self.night_penalty = night_penalty

    def detect(self, frame: Frame) -> list[Detection]:
        out: list[Detection] = []
        for obj in frame.annotations:
            conf = obj.confidence * (self.night_penalty if frame.lighting == Lighting.NIGHT else 1.0)
            if conf < self.min_confidence:
                continue
            lat, lon = _zone_point(obj.zone_id, frame)
            out.append(Detection(
                frame_id=frame.frame_id, timestamp=frame.timestamp, category=obj.category,
                subtype=obj.subtype, color=obj.color, make=obj.make, model=obj.model, plate=obj.plate,
                attributes=list(obj.attributes), action=obj.action, zone_id=obj.zone_id,
                lat=lat, lon=lon, confidence=round(conf, 3), source=self.name,
            ))   # note: obj.gt_track_id is deliberately not passed on
        return out


# --------------------------------------------------------------------------------------
# Caption (text) detector
# --------------------------------------------------------------------------------------

COLORS = ("blue", "red", "white", "black", "grey", "gray", "silver", "green", "yellow", "orange",
          "brown", "dark", "beige", "maroon")
_NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5, "2": 2, "3": 3, "4": 4, "5": 5}

# (regex, category, subtype, make, model) - most specific first; spans already matched are skipped
_OBJECT_PATTERNS: list[tuple[str, ObjectCategory, str, Optional[str], Optional[str]]] = [
    (r"ford\s+f-?150(?:\s+pickup(?:\s+truck)?)?", ObjectCategory.VEHICLE, "pickup_truck", "Ford", "F150"),
    (r"\bf-?150\b(?:\s+pickup(?:\s+truck)?)?", ObjectCategory.VEHICLE, "pickup_truck", "Ford", "F150"),
    (r"\bpickup(?:\s+truck)?\b", ObjectCategory.VEHICLE, "pickup_truck", None, None),
    (r"\bbox\s+truck\b", ObjectCategory.VEHICLE, "box_truck", None, None),
    (r"\btrucks?\b", ObjectCategory.VEHICLE, "truck", None, None),
    (r"\bsedan\b", ObjectCategory.VEHICLE, "sedan", None, None),
    (r"\bhatchback\b", ObjectCategory.VEHICLE, "hatchback", None, None),
    (r"\bsuv\b", ObjectCategory.VEHICLE, "suv", None, None),
    (r"\bvan\b", ObjectCategory.VEHICLE, "van", None, None),
    (r"\b(?:motorcycle|motorbike|scooter)\b", ObjectCategory.VEHICLE, "motorcycle", None, None),
    (r"\bcar\b", ObjectCategory.VEHICLE, "car", None, None),
    (r"\bsecurity\s+guard\b", ObjectCategory.PERSON, "adult", None, None),
    # "guard post", "visitor parking" are places, not people
    (r"\b(?:person|man|woman|gardener|guard|worker|driver|resident|visitor|intruder|individual|someone)\b"
     r"(?!\s+(?:post|booth|cabin|house|room|parking|lot|bay|entrance|gate))",
     ObjectCategory.PERSON, "adult", None, None),
    (r"\bcat\b", ObjectCategory.ANIMAL, "cat", None, None),
    (r"\bdog\b", ObjectCategory.ANIMAL, "dog", None, None),
]
_GROUP_PATTERN = re.compile(r"\b(two|three|four|five|[2-5])\s+(?:\w+\s+)?(workers|people|persons|men|women|guards)\b")
_NEGATION = re.compile(r"\b(?:no|nobody|without|not)\s+(?:\w+\s+){0,2}$")
_PLATE = re.compile(r"\b([A-Z]{2}\s?\d{1,2}\s?[A-Z]{1,3}\s?\d{3,4})\b")
_GARMENT = re.compile(r"\bin\s+(?:a|an|the)?\s*((?:[\w-]+\s+)?(?:hoodie|jacket|vest|uniforms?|overalls|shirt|coat))\b")
_CARRY = re.compile(r"\b(?:carrying|with)\s+(?:a|an|the)\s+((?:large\s+|small\s+)?(?:bag|box|backpack|tools?))\b")

# action keywords, checked in priority order within the clause that mentions the object
_VEHICLE_ACTIONS = [
    (r"\b(?:exits?|exiting|leaves|leaving|drives?\s+(?:away|off)|departs?)\b", "exiting"),
    (r"\b(?:circl\w*|drives?\s+slowly|cruis\w*)\b", "circling"),
    (r"\b(?:enters?|entering|arriv\w*|pulls?\s+in(?:to)?)\b", "entering"),
    (r"\b(?:park\w*|pulls?\s+up|stationary|stopped)\b", "parked"),
]
_PERSON_ACTIONS = [
    (r"\bgets?\s+out\s+of\b|\bexits?\s+the\b", "exiting_vehicle"),
    (r"\bgets?\s+in(?:to)?\b", "entering_vehicle"),
    (r"\bclimb\w*\b", "climbing"),
    (r"\b(?:opening|tamper\w*|forc\w*|break\w*\s+into)\b", "tampering"),
    (r"\bunload\w*\b", "unloading"),
    (r"\bcarry\w*\b|\bcarries\b", "carrying"),
    (r"\bpac\w*\b", "pacing"),
    (r"\b(?:mow\w*|trim\w*|working|gardening)\b", "working"),
    (r"\b(?:stand\w*|waiting|still\s+(?:at|near|standing)|lingering)\b", "standing"),
    (r"\b(?:walk\w*|crosses|crossing|trots?)\b", "walking"),
]
_ANIMAL_ACTIONS = [(r"\b(?:walk\w*|crosses|crossing|trots?|runs?)\b", "walking")]


@dataclass
class _Mention:
    start: int
    end: int
    category: ObjectCategory
    subtype: str
    make: Optional[str]
    model: Optional[str]
    count: int = 1
    role: Optional[str] = None


def _clauses(text: str) -> list[tuple[int, int]]:
    """Character spans of clauses: split on sentence ends, semicolons and ', then'."""
    spans, start = [], 0
    for m in re.finditer(r"[.;!?](?:\s|$)|,\s+then\b", text):
        spans.append((start, m.start()))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


class CaptionDetector:
    """Rule-based reader of free-text frame captions.

    Deterministic and explainable: each detection can be traced to the words that
    produced it. It handles colour adjectives, make/model, plates, clothing, carried
    items, groups ("two workers"), negation ("no people in view") and one-clause
    action verbs. It does not resolve pronouns ("he", "it").
    """
    name = "caption"

    def detect(self, frame: Frame) -> list[Detection]:
        text = frame.description
        low = text.lower()
        mentions = self._find_mentions(low)
        clauses = _clauses(low)
        plate_match = _PLATE.search(text)
        found: list[Detection] = []
        seen_keys: set[tuple] = set()
        for m in mentions:
            c_start, c_end = next(((a, b) for a, b in clauses if a <= m.start < b), (0, len(low)))
            clause = low[c_start:c_end]
            color = self._color_before(low, m.start, c_start)
            attributes: list[str] = []
            plate = None
            if m.category == ObjectCategory.PERSON:
                tail = low[m.end:c_end]
                g = _GARMENT.match(tail.lstrip()) or _GARMENT.search(tail[:40])
                if g:
                    garment = re.sub(r"uniforms\b", "uniform", g.group(1).strip())
                    attributes.append(garment)
                    color = garment.split()[0] if garment.split()[0] in COLORS else color
                carried = _CARRY.search(clause)
                if carried:
                    attributes.append(carried.group(1))
                if m.role:
                    attributes.append(m.role)
                action = self._action(clause, _PERSON_ACTIONS, default="observed")
            elif m.category == ObjectCategory.VEHICLE:
                # verbs like "gets out of" in the same clause describe the person, not the car
                own_clause = clause if not any(p.start >= c_start and p.end <= c_end and
                                               p.category == ObjectCategory.PERSON and p.start < m.start
                                               for p in mentions) else ""
                action = self._action(own_clause, _VEHICLE_ACTIONS, default="parked" if own_clause == "" else "observed")
                if plate_match and plate_match.start() > m.start and plate_match.start() - m.end < 45:
                    plate = re.sub(r"\s+", " ", plate_match.group(1))
            else:
                action = self._action(clause, _ANIMAL_ACTIONS, default="observed")

            key = (m.category, m.subtype, color, tuple(attributes))
            # "the red sedan ... the red sedan" in one caption is one object, not two
            if m.count == 1 and key in seen_keys:
                continue
            seen_keys.add(key)
            lat, lon = _zone_point(frame.zone_id, frame)
            for _ in range(m.count):
                found.append(Detection(
                    frame_id=frame.frame_id, timestamp=frame.timestamp, category=m.category,
                    subtype=m.subtype, color=color, make=m.make, model=m.model, plate=plate,
                    attributes=list(attributes), action=action, zone_id=frame.zone_id, lat=lat, lon=lon,
                    confidence=0.75 if frame.lighting == Lighting.NIGHT else 0.8, source=self.name,
                ))
        return found

    # -- helpers --------------------------------------------------------------------

    def _find_mentions(self, low: str) -> list[_Mention]:
        taken: list[tuple[int, int]] = []
        mentions: list[_Mention] = []

        def free(a: int, b: int) -> bool:
            return all(b <= s or a >= e for s, e in taken)

        for g in _GROUP_PATTERN.finditer(low):
            if _NEGATION.search(low[:g.start()]):
                continue
            noun = g.group(2)
            role = "delivery worker" if noun == "workers" else ("security guard" if noun == "guards" else None)
            mentions.append(_Mention(g.start(), g.end(), ObjectCategory.PERSON, "adult", None, None,
                                     count=_NUMBERS[g.group(1)], role=role))
            taken.append((g.start(), g.end()))
        for pattern, cat, subtype, make, model in _OBJECT_PATTERNS:
            for m in re.finditer(pattern, low):
                if not free(m.start(), m.end()) or _NEGATION.search(low[:m.start()]):
                    continue
                word = m.group(0)
                role = ("security guard" if "guard" in word else "gardener" if word == "gardener"
                        else "delivery worker" if word == "worker" else None)
                mentions.append(_Mention(m.start(), m.end(), cat, subtype, make, model, role=role))
                taken.append((m.start(), m.end()))
        return sorted(mentions, key=lambda x: x.start)

    @staticmethod
    def _color_before(low: str, pos: int, clause_start: int) -> Optional[str]:
        window = low[max(clause_start, pos - 30):pos].split()
        for word in reversed(window[-3:]):
            w = word.strip(",()")
            if w in COLORS:
                return "grey" if w == "gray" else w
        return None

    @staticmethod
    def _action(clause: str, table: list[tuple[str, str]], default: str) -> str:
        for pattern, action in table:
            if re.search(pattern, clause):
                return action
        return default


DETECTORS = {"simulated": SimulatedDetector, "caption": CaptionDetector}


def get_detector(name: str = "simulated") -> Detector:
    try:
        return DETECTORS[name]()
    except KeyError:
        raise ValueError(f"Unknown detector {name!r}; choose from {sorted(DETECTORS)}") from None

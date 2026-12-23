"""Temporal intelligence: memory across frames.

The engine takes frames one at a time, as a live feed would deliver them, and keeps a
running picture of the session:

* Re-identification: each detection is linked to a *track* (one real-world object)
  by licence plate when one is readable, otherwise by appearance (colour, make, model,
  clothing, carried items), otherwise by short-term continuity (same place, minutes
  later). Every link records *how* it was made, so conclusions can be explained.
* Visits: a vehicle's sightings are grouped into visits with entry and exit. Not
  being seen is not the same as leaving: a car parked inside the gate stays in the same
  visit through a long gap. A new visit starts only after an observed exit, or after a
  long gap when the car was last seen moving or outside the property.
* Dwell: consecutive sightings of an object in the same zone become a dwell segment,
  so "how long has this person been at the gate" has an answer.
* Correlation: a person seen getting out of or into a vehicle is linked to it, and a
  person's path through zones is kept, so an incident reads as one story.

The engine only records facts and derived events. Deciding what is *alarming* is the
alert engine's job (alert_engine.py), which reads this state after every frame.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Iterable, Optional

from .models import Detection, Event, Frame, ObjectCategory, Observation, Zone, describe_object
from .simulator import ZONES

# Tunables, in one place so the report can state them.
VISIT_GAP = timedelta(minutes=60)          # unseen this long while moving/outside => left
DWELL_MAX_GAP = timedelta(minutes=20)      # two sightings in one zone this close => still there
CONTINUITY_WINDOW = timedelta(minutes=10)  # cue-less person matched to someone seen this recently
TRACK_MEMORY = timedelta(hours=24)         # appearance matching only against tracks seen this recently
DWELL_MILESTONES_MIN = (5, 10, 15, 30, 60)

STATIONARY_ACTIONS = {"parked", "standing", "unloading", "working", "observed"}
GARMENTS = ("hoodie", "jacket", "vest", "uniform", "overalls", "shirt", "coat")
CARRIED = ("bag", "backpack", "box", "tool")
_SUBTYPE_FAMILY = {
    "truck": {"truck", "pickup_truck", "box_truck"},
    "car": {"car", "sedan", "hatchback", "suv"},
}
ROLE_RULES = [   # attire-based role hints; a real site would use an access-control roster
    ("security_guard", ("security guard", "hi-vis vest")),
    ("delivery_staff", ("delivery worker", "orange uniform")),
    ("grounds_staff", ("gardener", "green overalls")),
]


# --------------------------------------------------------------------------------------
# State objects
# --------------------------------------------------------------------------------------

@dataclass
class Sighting:
    timestamp: datetime
    frame_id: int
    zone_id: str
    action: str
    match_basis: str


@dataclass
class Visit:
    number: int
    start: datetime
    end: datetime
    frame_ids: list[int]
    zones: list[str]
    entry_frame: Optional[int] = None
    exit_frame: Optional[int] = None
    on_property: bool = False                 # was it ever seen inside the property

    @property
    def closed(self) -> bool:
        return self.exit_frame is not None

    @property
    def entry_inferred(self) -> bool:
        """Seen inside the property without the entry itself being observed."""
        return self.entry_frame is None and self.on_property

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass
class DwellSegment:
    zone_id: str
    start: datetime
    end: datetime
    frame_ids: list[int]
    actions: list[str]
    milestones_emitted: set[int] = field(default_factory=set)

    @property
    def minutes(self) -> float:
        """Observed lower bound: first to last sighting in this zone."""
        return (self.end - self.start).total_seconds() / 60.0


@dataclass
class Track:
    track_id: str
    category: ObjectCategory
    subtype: str
    color: Optional[str]
    make: Optional[str]
    model: Optional[str]
    plates: set[str]
    attributes: set[str]
    first_seen: datetime
    last_seen: datetime
    sightings: list[Sighting] = field(default_factory=list)
    visits: list[Visit] = field(default_factory=list)
    dwell: list[DwellSegment] = field(default_factory=list)
    linked_tracks: set[str] = field(default_factory=set)
    role: Optional[str] = None
    role_basis: Optional[str] = None

    @property
    def label(self) -> str:
        return describe_object(self.category, self.subtype, self.color, self.make, self.model,
                               sorted(self.attributes))

    @property
    def display_name(self) -> str:
        plate = f" ({sorted(self.plates)[0]})" if self.plates else ""
        return f"{self.label}{plate}"

    @property
    def last(self) -> Sighting:
        return self.sightings[-1]

    @property
    def frame_ids(self) -> list[int]:
        return [s.frame_id for s in self.sightings]

    @property
    def zone_path(self) -> list[str]:
        """Zones in the order visited, consecutive repeats collapsed."""
        path: list[str] = []
        for s in self.sightings:
            if not path or path[-1] != s.zone_id:
                path.append(s.zone_id)
        return path

    def entries(self) -> int:
        return sum(1 for v in self.visits if v.entry_frame is not None)

    def exits(self) -> int:
        return sum(1 for v in self.visits if v.exit_frame is not None)

    def max_dwell(self) -> Optional[DwellSegment]:
        return max(self.dwell, key=lambda d: d.minutes, default=None)

    def summary(self) -> dict:
        md = self.max_dwell()
        return {
            "track_id": self.track_id,
            "label": self.label,
            "display_name": self.display_name,
            "category": self.category.value,
            "subtype": self.subtype,
            "color": self.color,
            "make": self.make,
            "model": self.model,
            "plates": sorted(self.plates),
            "attributes": sorted(self.attributes),
            "role": self.role,
            "role_basis": self.role_basis,
            "first_seen": self.first_seen.isoformat(),
            "last_seen": self.last_seen.isoformat(),
            "sightings": len(self.sightings),
            "frame_ids": self.frame_ids,
            "visits": len(self.visits),
            "entries": self.entries(),
            "exits": self.exits(),
            "visit_log": [
                {"number": v.number, "start": v.start.isoformat(), "end": v.end.isoformat(),
                 "entry_frame": v.entry_frame, "exit_frame": v.exit_frame,
                 "entry_inferred": v.entry_inferred, "on_property": v.on_property,
                 "minutes": round(v.duration.total_seconds() / 60, 1), "zones": v.zones,
                 "frame_ids": list(v.frame_ids)}
                for v in self.visits
            ],
            "zone_path": self.zone_path,
            "max_dwell_minutes": round(md.minutes, 1) if md else 0.0,
            "max_dwell_zone": md.zone_id if md else None,
            "linked_tracks": sorted(self.linked_tracks),
            "match_bases": sorted({s.match_basis for s in self.sightings}),
        }


# --------------------------------------------------------------------------------------
# Appearance helpers
# --------------------------------------------------------------------------------------

def _garments(attributes: Iterable[str]) -> dict[str, Optional[str]]:
    out: dict[str, Optional[str]] = {}
    for a in attributes:
        for g in GARMENTS:
            if re.search(rf"\b{g}s?\b", a):
                modifier = re.sub(rf"\b{g}s?\b", "", a).strip() or None
                out[g] = modifier
    return out


def _carried(attributes: Iterable[str]) -> set[str]:
    return {c for a in attributes for c in CARRIED if re.search(rf"\b{c}s?\b", a)}


def _subtypes_compatible(a: str, b: str) -> bool:
    if a == b:
        return True
    for family in _SUBTYPE_FAMILY.values():
        if a in family and b in family and ("truck" in (a, b) or "car" in (a, b)):
            return True        # a generic word matches its specific kinds, not sibling kinds
    return False


def _infer_role(attributes: set[str]) -> tuple[Optional[str], Optional[str]]:
    for role, cues in ROLE_RULES:
        for cue in cues:
            if any(cue in a for a in attributes):
                return role, f"attire/label: {cue}"
    return None, None


def _zone_name(zone_id: str) -> str:
    z = ZONES.get(zone_id)
    return z.name if z else zone_id.replace("_", " ")


def _fmt_minutes(minutes: float) -> str:
    m = int(round(minutes))
    return f"{m // 60}h {m % 60:02d}m" if m >= 60 else f"{m} min"


# --------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------

class IntelligenceEngine:
    def __init__(self, zones: Optional[dict[str, Zone]] = None):
        self.zones = zones or ZONES
        self.tracks: dict[str, Track] = {}
        self.observations: list[Observation] = []
        self.events: list[Event] = []
        self.frames_processed = 0
        self.last_frame: Optional[Frame] = None
        self._counters = {ObjectCategory.VEHICLE: 0, ObjectCategory.PERSON: 0, ObjectCategory.ANIMAL: 0}
        # Matching cost must not grow with the whole history, so detections are compared
        # only with recently active tracks of the same category. Plates are exact keys, so
        # a known plate is still recognised days later through this index.
        self._active: dict[ObjectCategory, list[Track]] = {c: [] for c in ObjectCategory}
        self._plate_index: dict[str, Track] = {}

    # ---- public API -----------------------------------------------------------------

    def process(self, frame: Frame, detections: list[Detection]) -> tuple[list[Observation], list[Event]]:
        """Ingest one frame. Returns the observations and events it produced."""
        if self.last_frame and frame.timestamp < self.last_frame.timestamp:
            raise ValueError(f"frame {frame.frame_id} is older than frame {self.last_frame.frame_id}; "
                             "frames must arrive in time order")
        self.frames_processed += 1
        self.last_frame = frame
        new_obs: list[Observation] = []
        new_events: list[Event] = []

        assignments = self._assign(detections, frame.timestamp)
        frame_tracks: list[tuple[Detection, Track]] = []
        for det, (track, basis) in zip(detections, assignments):
            is_new = track is None
            if is_new:
                track = self._new_track(det)
                basis = "new"
            events = self._update_track(track, det, basis, is_new)
            frame_tracks.append((det, track))
            obs = Observation(
                observation_id=len(self.observations) + 1, frame_id=frame.frame_id, timestamp=det.timestamp,
                track_id=track.track_id, label=track.display_name if det.category == ObjectCategory.VEHICLE else track.label,
                category=det.category, action=det.action, zone_id=det.zone_id, zone_name=_zone_name(det.zone_id),
                lat=det.lat, lon=det.lon, confidence=det.confidence, match_basis=basis,
            )
            self.observations.append(obs)
            new_obs.append(obs)
            new_events.extend(events)

        new_events.extend(self._link_people_and_vehicles(frame, frame_tracks))
        return new_obs, new_events

    def process_all(self, frames: Iterable[Frame], detector) -> "IntelligenceEngine":
        for f in sorted(frames, key=lambda x: (x.timestamp, x.frame_id)):
            self.process(f, detector.detect(f))
        return self

    def tracks_by(self, category: Optional[ObjectCategory] = None) -> list[Track]:
        return [t for t in self.tracks.values() if category is None or t.category == category]

    def find_tracks(self, *, category: Optional[ObjectCategory] = None, color: Optional[str] = None,
                    make: Optional[str] = None, model: Optional[str] = None, subtype: Optional[str] = None,
                    plate: Optional[str] = None, attribute: Optional[str] = None) -> list[Track]:
        """Tracks matching every given field (case-insensitive; subtype matches families,
        e.g. 'truck' finds pickup and box trucks)."""
        def eq(a, b):
            return b is None or (a is not None and a.lower() == b.lower())
        out = []
        for t in self.tracks.values():
            if category and t.category != category:
                continue
            if not (eq(t.color, color) and eq(t.make, make)):
                continue
            if model and (t.model is None or t.model.replace("-", "").lower() != model.replace("-", "").lower()):
                continue
            if subtype and not (_subtypes_compatible(subtype.lower(), t.subtype) or subtype.lower() in t.subtype):
                continue
            if plate and plate.replace(" ", "").upper() not in {p.replace(" ", "") for p in t.plates}:
                continue
            if attribute and not any(attribute.lower() in a for a in t.attributes):
                continue
            out.append(t)
        return out

    def events_of(self, *event_types: str) -> list[Event]:
        return [e for e in self.events if e.event_type in event_types]

    def stats(self) -> dict:
        by_cat = {c.value: 0 for c in ObjectCategory}
        for t in self.tracks.values():
            by_cat[t.category.value] += 1
        by_type: dict[str, int] = {}
        for e in self.events:
            by_type[e.event_type] = by_type.get(e.event_type, 0) + 1
        return {
            "frames_processed": self.frames_processed,
            "observations": len(self.observations),
            "unique_objects": len(self.tracks),
            "unique_by_category": by_cat,
            "events_by_type": by_type,
        }

    # ---- re-identification ------------------------------------------------------------

    def _match_score(self, track: Track, det: Detection, now: datetime) -> Optional[tuple[float, str]]:
        if track.category != det.category:
            return None
        gap = now - track.last_seen

        if det.category == ObjectCategory.VEHICLE:
            if det.plate and track.plates:
                return (1.0, "plate") if det.plate in track.plates else None
            if not _subtypes_compatible(det.subtype, track.subtype):
                return None
            for a, b in ((det.color, track.color), (det.make, track.make), (det.model, track.model)):
                if a and b and a.lower() != b.lower():
                    return None
            score = 0.5 + 0.2 * bool(det.color and track.color) + 0.2 * bool(det.make and track.make) \
                + 0.1 * (det.subtype == track.subtype)
            return score, "appearance"

        if det.category == ObjectCategory.PERSON:
            dg, tg = _garments(det.attributes), _garments(track.attributes)
            shared = set(dg) & set(tg)
            if any(dg[g] and tg[g] and dg[g] != tg[g] for g in shared):
                return None                                  # same garment, different colour
            if shared:
                return 0.8, "appearance"
            if dg and tg:
                return None                                  # both described, nothing in common
            if _carried(det.attributes) & _carried(track.attributes):
                return 0.6, "appearance"
            role_d, _ = _infer_role(set(det.attributes))
            if role_d and role_d == track.role:
                return 0.6, "appearance"
            if not dg and gap <= CONTINUITY_WINDOW:
                near = det.zone_id == track.last.zone_id or self._adjacent(det.zone_id, track.last.zone_id)
                if near:
                    return 0.4, "continuity"
            return None

        # animals
        if det.subtype != track.subtype or (det.color and track.color and det.color != track.color):
            return None
        return (0.5, "appearance") if gap <= timedelta(hours=1) else None

    def _assign(self, detections: list[Detection], now: datetime) -> list[tuple[Optional[Track], Optional[str]]]:
        """Greedy one-to-one assignment: within one frame a track can match only one
        detection (two workers in matching uniforms are two people)."""
        candidates = []
        for i, det in enumerate(detections):
            pool = self._active_tracks(det.category, now)
            if det.plate and det.plate in self._plate_index and self._plate_index[det.plate] not in pool:
                pool = pool + [self._plate_index[det.plate]]
            for t in pool:
                m = self._match_score(t, det, now)
                if m:
                    # prefer the best score, then the most recently seen track
                    candidates.append((m[0], t.last_seen, i, t, m[1]))
        candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
        result: list[tuple[Optional[Track], Optional[str]]] = [(None, None)] * len(detections)
        used_tracks, used_dets = set(), set()
        for score, _, i, t, basis in candidates:
            if i in used_dets or t.track_id in used_tracks:
                continue
            result[i] = (t, basis)
            used_dets.add(i)
            used_tracks.add(t.track_id)
        return result

    def _active_tracks(self, category: ObjectCategory, now: datetime) -> list[Track]:
        live = [t for t in self._active[category] if now - t.last_seen <= TRACK_MEMORY]
        self._active[category] = live          # forget stale tracks for matching (still stored)
        return live

    def _adjacent(self, a: str, b: str, within_m: float = 60.0) -> bool:
        za, zb = self.zones.get(a), self.zones.get(b)
        if not za or not zb:
            return False
        from .simulator import haversine_m
        return haversine_m(za.lat, za.lon, zb.lat, zb.lon) <= within_m

    # ---- track updates ----------------------------------------------------------------

    def _new_track(self, det: Detection) -> Track:
        self._counters[det.category] += 1
        prefix = {"vehicle": "V", "person": "P", "animal": "A"}[det.category.value]
        track = Track(
            track_id=f"{prefix}-{self._counters[det.category]:03d}", category=det.category, subtype=det.subtype,
            color=det.color, make=det.make, model=det.model, plates=set(), attributes=set(),
            first_seen=det.timestamp, last_seen=det.timestamp,
        )
        self.tracks[track.track_id] = track
        self._active[det.category].append(track)
        return track

    def _event(self, ts: datetime, etype: str, desc: str, track: Optional[Track] = None,
               zone_id: Optional[str] = None, frame_ids: Optional[list[int]] = None, **details) -> Event:
        ev = Event(event_id=len(self.events) + 1, timestamp=ts, event_type=etype,
                   track_id=track.track_id if track else None, zone_id=zone_id, description=desc,
                   frame_ids=frame_ids or [], details=details)
        self.events.append(ev)
        return ev

    def _update_track(self, track: Track, det: Detection, basis: str, is_new: bool) -> list[Event]:
        events: list[Event] = []
        prev = track.sightings[-1] if track.sightings else None
        zone = self.zones.get(det.zone_id)
        zname = _zone_name(det.zone_id)
        hhmm = f"{det.timestamp:%H:%M}"

        # enrich the profile: a later, clearer view may add plate, make or clothing
        if det.plate:
            track.plates.add(det.plate)
            self._plate_index[det.plate] = track
        if track not in self._active[track.category]:
            self._active[track.category].append(track)     # a plate match revived an old track
        for attr in ("color", "make", "model"):
            if getattr(track, attr) is None and getattr(det, attr):
                setattr(track, attr, getattr(det, attr))
        if track.subtype in _SUBTYPE_FAMILY and det.subtype not in _SUBTYPE_FAMILY:
            track.subtype = det.subtype                      # 'truck' refined to 'pickup_truck'
        track.attributes.update(det.attributes)
        if track.role is None:
            track.role, track.role_basis = _infer_role(track.attributes)

        track.sightings.append(Sighting(det.timestamp, det.frame_id, det.zone_id, det.action, basis))
        track.last_seen = det.timestamp

        if is_new:
            events.append(self._event(det.timestamp, "first_sighting",
                                      f"{track.display_name[0].upper()}{track.display_name[1:]} first seen at {zname.lower()}, {hhmm}.",
                                      track, det.zone_id, [det.frame_id], action=det.action))

        if track.category == ObjectCategory.VEHICLE:
            events.extend(self._update_visits(track, det, prev, zone, zname, hhmm, basis))
        events.extend(self._update_dwell(track, det, prev, zname))

        if (track.category == ObjectCategory.PERSON and prev and prev.zone_id != det.zone_id):
            restricted = bool(zone and zone.restricted)
            events.append(self._event(
                det.timestamp, "zone_transition",
                f"{track.label[0].upper()}{track.label[1:]} moved from {_zone_name(prev.zone_id).lower()} to {zname.lower()}"
                f"{' (restricted zone)' if restricted else ''}, {hhmm}.",
                track, det.zone_id, [prev.frame_id, det.frame_id], from_zone=prev.zone_id, to_zone=det.zone_id,
                restricted=restricted))
        return events

    def _update_visits(self, track: Track, det: Detection, prev: Optional[Sighting], zone: Optional[Zone],
                       zname: str, hhmm: str, basis: str) -> list[Event]:
        events: list[Event] = []
        current = track.visits[-1] if track.visits else None
        on_property = bool(zone and zone.on_property)
        starts_new = current is None or current.closed
        if current and not current.closed and prev:
            gap = det.timestamp - prev.timestamp
            prev_zone = self.zones.get(prev.zone_id)
            parked_inside = prev.action in STATIONARY_ACTIONS and bool(prev_zone and prev_zone.on_property)
            if gap > VISIT_GAP and not parked_inside:
                starts_new = True                  # long unseen while moving/outside => it had left

        if starts_new:
            current = Visit(number=len(track.visits) + 1, start=det.timestamp, end=det.timestamp,
                            frame_ids=[], zones=[])
            track.visits.append(current)
            if current.number > 1:
                earlier = ", ".join(f"{v.start:%H:%M}" for v in track.visits[:-1])
                how = ("matched by licence plate" if basis == "plate"
                       else "matched by appearance; plate not readable in this frame" if not det.plate
                       else "matched by appearance")
                events.append(self._event(
                    det.timestamp, "repeat_appearance",
                    f"{track.display_name[0].upper()}{track.display_name[1:]} is back: appearance #{current.number} "
                    f"at {zname.lower()}, {hhmm} (earlier: {earlier}; {how}).",
                    track, det.zone_id, [det.frame_id], appearance=current.number, match_basis=basis,
                    earlier_frames=[v.frame_ids[0] for v in track.visits[:-1]]))

        current.end = det.timestamp
        current.frame_ids.append(det.frame_id)
        if not current.zones or current.zones[-1] != det.zone_id:
            current.zones.append(det.zone_id)
        current.on_property = current.on_property or on_property

        if det.action == "entering" and current.entry_frame is None:
            current.entry_frame = det.frame_id
            n = track.entries()
            events.append(self._event(
                det.timestamp, "vehicle_entry",
                f"{track.display_name[0].upper()}{track.display_name[1:]} entered via {zname.lower()}, {hhmm}"
                f"{f' (entry #{n} this session)' if n > 1 else ''}.",
                track, det.zone_id, [det.frame_id], entry_number=n))
        elif det.action == "exiting" and current.exit_frame is None:
            current.exit_frame = det.frame_id
            stay = _fmt_minutes(current.duration.total_seconds() / 60)
            where = "left via" if on_property else "drove away from"
            events.append(self._event(
                det.timestamp, "vehicle_exit",
                f"{track.display_name[0].upper()}{track.display_name[1:]} {where} {zname.lower()}, {hhmm} "
                f"(observed for {stay} on this visit).",
                track, det.zone_id, current.frame_ids[:1] + [det.frame_id], visit=current.number,
                visit_minutes=round(current.duration.total_seconds() / 60, 1)))
        return events

    def _update_dwell(self, track: Track, det: Detection, prev: Optional[Sighting], zname: str) -> list[Event]:
        events: list[Event] = []
        seg = track.dwell[-1] if track.dwell else None
        # A parked vehicle that was never seen leaving is still parked, however long the gap.
        still_parked = (track.category == ObjectCategory.VEHICLE and prev is not None
                        and prev.action == "parked" and det.action in ("parked", "exiting"))
        if seg and seg.zone_id == det.zone_id and prev and (
                det.timestamp - prev.timestamp <= DWELL_MAX_GAP or still_parked):
            seg.end = det.timestamp
            seg.frame_ids.append(det.frame_id)
            seg.actions.append(det.action)
        else:
            seg = DwellSegment(det.zone_id, det.timestamp, det.timestamp, [det.frame_id], [det.action])
            track.dwell.append(seg)

        if track.category == ObjectCategory.PERSON:
            for milestone in DWELL_MILESTONES_MIN:
                if seg.minutes >= milestone and milestone not in seg.milestones_emitted:
                    seg.milestones_emitted.add(milestone)
                    if milestone != max(m for m in DWELL_MILESTONES_MIN if m <= seg.minutes):
                        continue                    # only announce the highest milestone reached now
                    events.append(self._event(
                        det.timestamp, "dwell",
                        f"{track.label[0].upper()}{track.label[1:]} has stayed at {zname.lower()} for "
                        f"{_fmt_minutes(seg.minutes)} (since {seg.start:%H:%M}).",
                        track, det.zone_id, list(seg.frame_ids), minutes=round(seg.minutes, 1),
                        since=seg.start.isoformat(), role=track.role))
        return events

    def _link_people_and_vehicles(self, frame: Frame, frame_tracks: list[tuple[Detection, Track]]) -> list[Event]:
        events: list[Event] = []
        vehicles = [(d, t) for d, t in frame_tracks if t.category == ObjectCategory.VEHICLE]
        if not vehicles:
            return events
        for det, person in frame_tracks:
            if person.category != ObjectCategory.PERSON or det.action not in ("exiting_vehicle", "entering_vehicle"):
                continue
            # the vehicle in the same zone, else the only vehicle in frame
            same_zone = [t for d, t in vehicles if d.zone_id == det.zone_id]
            vehicle = same_zone[0] if same_zone else (vehicles[0][1] if len(vehicles) == 1 else None)
            if vehicle is None:
                continue
            first_link = vehicle.track_id not in person.linked_tracks
            person.linked_tracks.add(vehicle.track_id)
            vehicle.linked_tracks.add(person.track_id)
            verb = "got out of" if det.action == "exiting_vehicle" else "got into"
            events.append(self._event(
                det.timestamp, "person_vehicle_link",
                f"{person.label[0].upper()}{person.label[1:]} {verb} the {vehicle.display_name} at "
                f"{_zone_name(det.zone_id).lower()}, {det.timestamp:%H:%M}.",
                person, det.zone_id, [frame.frame_id], vehicle_track=vehicle.track_id, action=det.action,
                first_link=first_link))
        return events


def analyze_frames(frames: Iterable[Frame], detector) -> IntelligenceEngine:
    """Convenience: run the detector and the engine over a batch of frames."""
    return IntelligenceEngine().process_all(frames, detector)

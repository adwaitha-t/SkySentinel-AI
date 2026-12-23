"""Alert engine: decides what needs a human's attention, right away.

After every frame it reads the intelligence engine's state (tracks, dwell, visits,
links) and that frame's telemetry, and applies explicit rules. Each rule:

* states its trigger in plain words (RULES below), so the report and dashboard can
  show exactly why an alert exists;
* cites the frames that support it, and the reasons, as `evidence`;
* gives a concrete recommendation;
* is de-duplicated by a key (rule, object, place). A continuing situation updates one
  alert, raising severity and adding frames, rather than raising a new alert per frame.

False alerts are avoided by context, not by luck:
* Roles: a security guard standing at the guard post at night is doing their job.
  Delivery and grounds staff are expected only in business hours.
* Purpose: a vehicle that comes back and parks on the property (the owner's truck) is
  not suspicious. One that keeps returning without stopping is.
* Animals never raise security alerts.
* Take-off, landing and return-to-dock legs are excluded from altitude checks.

Grouping into incidents: alerts that involve the same objects, or objects linked to
each other (a person and the car they got out of), form one incident.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Optional

from .config import Settings, get_settings
from .intelligence import GARMENTS, IntelligenceEngine, Track, Visit
from .models import (
    Alert,
    Event,
    FlightMode,
    Frame,
    Lighting,
    ObjectCategory,
    Observation,
    Severity,
)
from .simulator import ZONES, lighting_for

BUSINESS_HOURS = (time(7, 0), time(19, 0))
ROLE_ALLOWED = {               # role -> when it is normal for them to be around
    "security_guard": "always",
    "delivery_staff": "business_hours",
    "grounds_staff": "business_hours",
}

RULES = {
    "loitering": "A person without an on-duty role stays in one place outside "
                       "restricted zones for 5+ minutes at night (20+ minutes at a perimeter "
                       "point by day). Critical from 15 minutes at night.",
    "restricted_zone": "A person or vehicle is seen inside a restricted zone (north fence, "
                       "storage yard). Security guards are exempt. Critical at night.",
    "suspicious_action": "Someone climbs a fence or tampers with property outside a restricted zone.",
    "repeat_vehicle": "A vehicle makes 2+ aimless visits within 24 h - circling, waiting outside the "
                      "property, or leaving without parking - possible casing. High from the 3rd. A visit "
                      "with no evidence either way does not count.",
    "suspected_theft": "A person who was in a restricted zone gets into a vehicle, especially "
                       "while carrying something. Updated when the vehicle leaves.",
    "unusual_altitude": "Drone above the 120 m ceiling (high) or below 20 m while patrolling (medium). "
                        "Take-off, landing and return legs are excluded.",
    "flight_safety": "Wind above 12 m/s, battery below 25% outside return-to-dock, fewer than 8 GPS "
                     "satellites, or link signal below 40%.",
}


_IN_ZONE_VERB = {
    "climbing": "climbing", "tampering": "tampering with property in", "carrying": "carrying an item out of",
    "standing": "standing in", "walking": "walking in", "pacing": "pacing in", "parked": "parked in",
}


@dataclass
class AlertChange:
    alert: Alert
    kind: str          # "new" or "updated"


def _hhmm(ts: datetime) -> str:
    return f"{ts:%H:%M}"


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _is_business_hours(ts: datetime) -> bool:
    return BUSINESS_HOURS[0] <= ts.time() < BUSINESS_HOURS[1]


def role_on_duty(track: Track, ts: datetime) -> bool:
    allowed = ROLE_ALLOWED.get(track.role or "")
    return allowed == "always" or (allowed == "business_hours" and _is_business_hours(ts))


class AlertEngine:
    def __init__(self, settings: Optional[Settings] = None, *, night_loiter_min: float = 5,
                 day_loiter_min: float = 20, critical_loiter_min: float = 15,
                 max_wind_mps: float = 12.0, min_battery_pct: float = 25.0):
        self.settings = settings or get_settings()
        self.night_loiter_min = night_loiter_min
        self.day_loiter_min = day_loiter_min
        self.critical_loiter_min = critical_loiter_min
        self.max_wind_mps = max_wind_mps
        self.min_battery_pct = min_battery_pct
        self.alerts: dict[str, Alert] = {}
        self._by_key: dict[tuple, str] = {}

    # ---- public ------------------------------------------------------------------

    def evaluate(self, frame: Frame, intel: IntelligenceEngine, observations: list[Observation],
                 events: list[Event]) -> list[AlertChange]:
        """Apply every rule to the newest frame. Returns alerts created or escalated."""
        changes: list[AlertChange] = []
        for obs in observations:
            track = intel.tracks[obs.track_id]
            changes += self._loitering(frame, intel, track, obs)
            changes += self._restricted(frame, intel, track, obs)
            changes += self._suspicious_action(frame, track, obs)
        for ev in events:
            if ev.event_type in ("repeat_appearance", "first_sighting"):
                track = intel.tracks.get(ev.track_id or "")
                if track and track.category == ObjectCategory.VEHICLE:
                    changes += self._repeat_vehicle(frame, track)
            if ev.event_type in ("person_vehicle_link", "vehicle_exit"):
                changes += self._theft(frame, intel, ev)
        changes += self._altitude(frame)
        changes += self._flight_safety(frame)
        self._assign_incidents(intel)
        for c in changes:                     # snapshots were taken before grouping
            c.alert.incident_id = self.alerts[c.alert.alert_id].incident_id
        return changes

    def incident_map(self) -> dict[str, Optional[str]]:
        return {a.alert_id: a.incident_id for a in self.alerts.values()}

    def sorted_alerts(self) -> list[Alert]:
        return sorted(self.alerts.values(), key=lambda a: (a.created_at, a.alert_id))

    # ---- bookkeeping -------------------------------------------------------------

    def _raised_at(self, key: tuple, frame: Frame) -> datetime:
        aid = self._by_key.get(key)
        return self.alerts[aid].created_at if aid else frame.timestamp

    def _upsert(self, key: tuple, frame: Frame, *, rule_id: str, severity: Severity, title: str,
                description: str, recommendation: str, zone_id: Optional[str], track_ids: list[str],
                frame_ids: list[int], evidence: list[str], confidence: float) -> list[AlertChange]:
        existing_id = self._by_key.get(key)
        if existing_id is None:
            alert = Alert(
                alert_id=f"ALT-{len(self.alerts) + 1:04d}", rule_id=rule_id, severity=severity, title=title,
                description=description, recommendation=recommendation, created_at=frame.timestamp,
                updated_at=frame.timestamp, zone_id=zone_id, track_ids=sorted(set(track_ids)),
                frame_ids=sorted(set(frame_ids)), evidence=evidence, confidence=round(confidence, 2),
                history=[f"{_hhmm(frame.timestamp)} raised as {severity.value} (frame {frame.frame_id})"],
            )
            self.alerts[alert.alert_id] = alert
            self._by_key[key] = alert.alert_id
            return [AlertChange(alert.model_copy(deep=True), "new")]

        alert = self.alerts[existing_id]
        new_frames = sorted(set(alert.frame_ids) | set(frame_ids))
        escalated = severity.rank > alert.severity.rank
        if not escalated and new_frames == alert.frame_ids:
            return []
        if escalated:
            alert.history.append(f"{_hhmm(frame.timestamp)} escalated {alert.severity.value} -> "
                                 f"{severity.value} (frame {frame.frame_id})")
            alert.severity = severity
        alert.title, alert.description, alert.recommendation = title, description, recommendation
        alert.updated_at = frame.timestamp
        alert.frame_ids = new_frames
        alert.track_ids = sorted(set(alert.track_ids) | set(track_ids))
        alert.evidence = evidence
        alert.confidence = round(max(alert.confidence, confidence), 2)
        return [AlertChange(alert.model_copy(deep=True), "updated")]

    def _assign_incidents(self, intel: IntelligenceEngine) -> None:
        """Union alerts that share an object, counting linked objects as shared."""
        alerts = self.sorted_alerts()
        parent = list(range(len(alerts)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def footprint(a: Alert) -> set[str]:
            ids = set(a.track_ids)
            for t in list(ids):
                if t in intel.tracks:
                    ids |= intel.tracks[t].linked_tracks
            return ids                        # flight-safety alerts have none: no incident

        prints = [footprint(a) for a in alerts]
        for i in range(len(alerts)):
            for j in range(i + 1, len(alerts)):
                if prints[i] & prints[j]:
                    parent[find(i)] = find(j)
        roots: dict[int, str] = {}
        for i, a in enumerate(alerts):
            if not prints[i]:
                a.incident_id = None
                continue
            r = find(i)
            roots.setdefault(r, f"INC-{len(roots) + 1:03d}")
            a.incident_id = roots[r]

    # ---- security rules ------------------------------------------------------------

    def _linked_vehicle_note(self, intel: IntelligenceEngine, track: Track) -> list[str]:
        notes = []
        for tid in sorted(track.linked_tracks):
            v = intel.tracks.get(tid)
            if v and v.category == ObjectCategory.VEHICLE:
                n = len(v.visits)
                notes.append(f"Arrived in / linked to {v.display_name}"
                             f"{f', which has made {n} separate appearances this session' if n > 1 else ''}.")
        return notes

    def _loitering(self, frame: Frame, intel: IntelligenceEngine, track: Track, obs: Observation) -> list[AlertChange]:
        if track.category != ObjectCategory.PERSON or not track.dwell:
            return []
        seg = track.dwell[-1]
        zone = ZONES.get(seg.zone_id)
        if zone is None or zone.restricted or role_on_duty(track, frame.timestamp):
            return []
        night = frame.lighting == Lighting.NIGHT
        threshold = self.night_loiter_min if night else (self.day_loiter_min if zone.perimeter else None)
        if threshold is None or seg.minutes < threshold:
            return []
        minutes = round(seg.minutes)
        severity = (Severity.CRITICAL if night and seg.minutes >= self.critical_loiter_min
                    else Severity.HIGH if night else Severity.MEDIUM)
        actions = sorted(set(seg.actions))
        extras = sorted(a for a in track.attributes if not any(g in a for g in GARMENTS))
        evidence = [
            f"Seen at {zone.name.lower()} in {len(seg.frame_ids)} consecutive frames from {_hhmm(seg.start)} to "
            f"{_hhmm(seg.end)} ({minutes} min observed).",
            f"{'Night-time (thermal camera)' if night else 'Daytime'}; threshold {threshold:g} min.",
            f"Behaviour: {', '.join(actions)}" + (f"; also noted: {', '.join(extras)}" if extras else "") + ".",
            "No on-duty role recognised (not a guard, or staff outside business hours).",
        ] + self._linked_vehicle_note(intel, track)
        key = ("loitering", track.track_id, seg.start)
        return self._upsert(
            key, frame, rule_id="loitering",
            severity=severity, title=f"Person loitering at {zone.name.lower()}",
            description=f"{_cap(track.label)} loitering at {zone.name.lower()}, {_hhmm(self._raised_at(key, frame))}"
                        f" - present {minutes} min ({_hhmm(seg.start)}-{_hhmm(seg.end)}).",
            recommendation=("Dispatch the guard to the " + zone.name.lower() + "; switch on floodlights and the "
                            "loudspeaker warning; keep the drone hovering on the subject; confirm the gate is locked."
                            if night else "Ask the guard to check the visitor's purpose; keep the drone on station."),
            zone_id=zone.zone_id, track_ids=[track.track_id], frame_ids=list(seg.frame_ids), evidence=evidence,
            confidence=obs.confidence,
        )

    def _restricted(self, frame: Frame, intel: IntelligenceEngine, track: Track, obs: Observation) -> list[AlertChange]:
        zone = ZONES.get(obs.zone_id)
        if zone is None or not zone.restricted or track.category == ObjectCategory.ANIMAL:
            return []
        if track.role == "security_guard":
            return []
        night = frame.lighting == Lighting.NIGHT
        here = [s for s in track.sightings if s.zone_id == zone.zone_id]
        acts = [s.action for s in here]
        how = []
        if "climbing" in acts:
            how.append("entered by climbing the fence")
        if "tampering" in acts:
            how.append("tampering with property (e.g. opening a container)")
        if "carrying" in acts or any("bag" in a for a in track.attributes):
            how.append("carrying an item")
        path = " -> ".join(ZONES[z].name.lower() if z in ZONES else z for z in track.zone_path)
        evidence = [
            f"{zone.name} is a restricted zone ({zone.description.lower()}).",
            f"Seen there in frames {', '.join(map(str, [s.frame_id for s in here]))} "
            f"({_hhmm(here[0].timestamp)}-{_hhmm(here[-1].timestamp)}).",
            *(f"Behaviour: {h}." for h in how),
            f"Route so far: {path}.",
            f"{'Night-time' if night else 'Daytime'}; no on-duty role recognised.",
        ] + self._linked_vehicle_note(intel, track)
        what = "Intrusion" if track.category == ObjectCategory.PERSON else "Vehicle"
        return self._upsert(
            ("restricted", track.track_id, zone.zone_id), frame, rule_id="restricted_zone",
            severity=Severity.CRITICAL if night or how else Severity.HIGH,
            title=f"{what} in restricted zone: {zone.name.lower()}",
            description=f"{_cap(track.label)} {_IN_ZONE_VERB.get(obs.action, 'seen in')} the {zone.name.lower()} "
                        f"(restricted zone), {_hhmm(frame.timestamp)}" + (f": {'; '.join(how)}" if how else "") + ".",
            recommendation=("Call the police and the property owner now; dispatch the guard with a radio, not alone; "
                            "keep the drone tracking the person; preserve these frames as evidence."
                            if night else "Send the guard to verify authorisation; keep the drone on the subject."),
            zone_id=zone.zone_id, track_ids=[track.track_id], frame_ids=[s.frame_id for s in here],
            evidence=evidence, confidence=obs.confidence,
        )

    def _suspicious_action(self, frame: Frame, track: Track, obs: Observation) -> list[AlertChange]:
        zone = ZONES.get(obs.zone_id)
        if (track.category != ObjectCategory.PERSON or obs.action not in ("climbing", "tampering")
                or (zone and zone.restricted) or track.role == "security_guard"):
            return []
        zname = zone.name.lower() if zone else obs.zone_id
        return self._upsert(
            ("suspicious_action", track.track_id, obs.zone_id), frame, rule_id="suspicious_action",
            severity=Severity.HIGH, title=f"Suspicious activity at {zname}",
            description=f"{_cap(track.label)} {obs.action} at {zname}, {_hhmm(frame.timestamp)}.",
            recommendation="Dispatch the guard; keep the drone on the subject; check for damage.",
            zone_id=obs.zone_id, track_ids=[track.track_id], frame_ids=[obs.frame_id],
            evidence=[f"Action '{obs.action}' seen in frame {obs.frame_id}."], confidence=obs.confidence,
        )

    @staticmethod
    def _visit_behaviour(track: Track, visit: Visit) -> tuple[str, str]:
        """Classify one visit as 'purposeful', 'aimless' or 'unknown', with a description.

        'Aimless' needs positive evidence - circling, waiting outside the property, or
        leaving without having parked. A car seen once entering and then not looked at
        again is 'unknown', not suspicious: absence of evidence is not evidence.
        """
        fids = set(visit.frame_ids)
        sights = [s for s in track.sightings if s.frame_id in fids]
        inside = lambda s: bool(ZONES.get(s.zone_id) and ZONES[s.zone_id].on_property)
        parked_inside = any(s.action == "parked" and inside(s) for s in sights)
        circled = any(s.action == "circling" for s in sights)
        outside = any(not inside(s) for s in sights)
        left_without_parking = visit.exit_frame is not None and not parked_inside
        acts = []
        for s in sights:
            zn = ZONES[s.zone_id].name.lower() if s.zone_id in ZONES else s.zone_id
            word = f"{s.action} at {zn}"
            if not acts or acts[-1] != word:
                acts.append(word)
        if parked_inside:
            status = "purposeful"
        elif circled or outside or left_without_parking:
            status = "aimless"
        else:
            status = "unknown"
        return status, f"{_hhmm(visit.start)}: " + ", ".join(acts)

    def _repeat_vehicle(self, frame: Frame, track: Track) -> list[AlertChange]:
        window_start = frame.timestamp - timedelta(hours=24)
        recent = [v for v in track.visits if v.end >= window_start]
        behaviour = [self._visit_behaviour(track, v) for v in recent]
        aimless = [(v, words) for v, (status, words) in zip(recent, behaviour) if status == "aimless"]
        if len(aimless) < 2:
            return []
        night_visits = sum(1 for v, _ in aimless if lighting_for(v.start) != Lighting.DAY)
        severity = Severity.HIGH if len(aimless) >= 3 else Severity.MEDIUM
        plate = sorted(track.plates)[0] if track.plates else None
        plate_note = (f"Plate {plate} was read at {_hhmm(next(s.timestamp for s in track.sightings if s.match_basis in ('new', 'plate')))}"
                      f"; later sightings matched by appearance." if plate else "No plate read yet.")
        evidence = [f"Visit {i + 1}: {words}." for i, (_, words) in enumerate(aimless)] + [
            f"{len(aimless)} visits without stopping on the property in 24 h; {night_visits} after dark.",
            plate_note,
        ]
        return self._upsert(
            ("repeat_vehicle", track.track_id), frame, rule_id="repeat_vehicle", severity=severity,
            title=f"Repeated drive-bys: {track.label}",
            description=f"{_cap(track.display_name)} has approached the property {len(aimless)} times since "
                        f"{_hhmm(aimless[0][0].start)} without stopping - possible reconnaissance. Latest: "
                        f"{_hhmm(frame.timestamp)}.",
            recommendation="Log the plate and description; brief the guard and keep the gate closed; prioritise this "
                           "vehicle in drone patrols tonight; report to police if it returns or stops outside.",
            zone_id=track.last.zone_id, track_ids=[track.track_id],
            frame_ids=[fid for v, _ in aimless for fid in v.frame_ids], evidence=evidence, confidence=0.8,
        )

    def _theft(self, frame: Frame, intel: IntelligenceEngine, ev: Event) -> list[AlertChange]:
        if ev.event_type == "person_vehicle_link":
            if ev.details.get("action") != "entering_vehicle":
                return []
            person = intel.tracks[ev.track_id]
            vehicle = intel.tracks[ev.details["vehicle_track"]]
        else:   # vehicle_exit: update an open theft alert for a person linked to this vehicle
            vehicle = intel.tracks[ev.track_id]
            person = next((intel.tracks[t] for t in vehicle.linked_tracks
                           if ("theft", t) in self._by_key), None)
            if person is None:
                return []
        restricted_sights = [s for s in person.sightings if ZONES.get(s.zone_id) and ZONES[s.zone_id].restricted]
        if not restricted_sights or person.role == "security_guard":
            return []
        carrying = any("bag" in a or "box" in a for a in person.attributes) or any(
            s.action == "carrying" for s in person.sightings)
        zones = sorted({ZONES[s.zone_id].name.lower() for s in restricted_sights})
        plate = sorted(vehicle.plates)[0] if vehicle.plates else None
        plate_seen = next((s for s in vehicle.sightings if s.match_basis in ("new", "plate")), None)
        boarding = next(s for s in person.sightings if s.action == "entering_vehicle")
        evidence = [
            f"Was inside restricted {' and '.join(zones)} (frames {', '.join(str(s.frame_id) for s in restricted_sights)}).",
            "Left carrying an item." if carrying else "No carried item seen.",
            f"Got into the {vehicle.label} at {_hhmm(boarding.timestamp)} (frame {boarding.frame_id}).",
        ]
        frames = [s.frame_id for s in restricted_sights] + [boarding.frame_id]
        departed = vehicle.visits[-1].exit_frame if vehicle.visits else None
        if departed:
            evidence.append(f"Vehicle drove away at {_hhmm(vehicle.last_seen)} (frame {departed}).")
            frames.append(departed)
        if plate and plate_seen:
            evidence.append(f"Vehicle identified earlier: plate {plate} read at {_hhmm(plate_seen.timestamp)} "
                            f"(frame {plate_seen.frame_id}), {len(vehicle.visits)} appearances this session.")
            frames.append(plate_seen.frame_id)
        return self._upsert(
            ("theft", person.track_id), frame, rule_id="suspected_theft",
            severity=Severity.CRITICAL if carrying else Severity.HIGH,
            title="Suspected theft and getaway" if carrying else "Intruder left in a vehicle",
            description=f"{_cap(person.label)} entered the restricted {' and '.join(zones)}, left "
                        f"{'carrying an item ' if carrying else ''}and got into the {vehicle.display_name}"
                        f"{', which then drove away' if departed else ''}, {_hhmm(frame.timestamp)}.",
            recommendation=(f"Call the police now: give plate {plate}, " if plate else "Call the police now: give ")
                           + f"a {vehicle.label}, last seen leaving the street outside the main gate at "
                             f"{_hhmm(vehicle.last_seen)}. Check the storage yard for missing items; export the "
                             "cited frames as evidence.",
            zone_id=boarding.zone_id, track_ids=[person.track_id, vehicle.track_id], frame_ids=frames,
            evidence=evidence, confidence=0.85,
        )

    # ---- flight-safety rules -----------------------------------------------------------

    def _altitude(self, frame: Frame) -> list[AlertChange]:
        t = frame.telemetry
        if t.flight_mode in (FlightMode.TAKEOFF, FlightMode.LANDING, FlightMode.DOCKED, FlightMode.RTL):
            return []
        s = self.settings
        if t.altitude_m > s.max_altitude_m:
            sev, kind = Severity.HIGH, "high"
            title = f"Drone above altitude ceiling ({t.altitude_m:.0f} m)"
            rec = ("Command descent to patrol altitude (45 m) now; check for wind-induced climb; file an "
                   "airspace deviation note for the flight log.")
            why = f"Altitude {t.altitude_m:.0f} m exceeds the {s.max_altitude_m:.0f} m ceiling."
        elif t.altitude_m < s.min_patrol_altitude_m:
            sev, kind = Severity.MEDIUM, "low"
            title = f"Drone unusually low ({t.altitude_m:.0f} m)"
            rec = ("Command climb to patrol altitude; check obstacle clearance near "
                   f"{ZONES[frame.zone_id].name.lower() if frame.zone_id in ZONES else frame.zone_id}; "
                   "consider returning to dock if wind persists.")
            why = f"Altitude {t.altitude_m:.0f} m is below the {s.min_patrol_altitude_m:.0f} m patrol minimum."
        else:
            return []
        evidence = [why, f"Flight mode {t.flight_mode.value}, wind {t.wind_speed_mps:.1f} m/s, "
                         f"speed {t.speed_mps:.1f} m/s, battery {t.battery_pct:.0f}%."]
        return self._upsert(
            ("altitude", t.sortie_id, kind), frame, rule_id="unusual_altitude", severity=sev, title=title,
            description=f"{title} during {t.sortie_id}, {_hhmm(frame.timestamp)}.", recommendation=rec,
            zone_id=frame.zone_id, track_ids=[], frame_ids=[frame.frame_id], evidence=evidence, confidence=0.99,
        )

    def _flight_safety(self, frame: Frame) -> list[AlertChange]:
        t = frame.telemetry
        checks = []
        if t.wind_speed_mps > self.max_wind_mps:
            checks.append(("wind", f"High wind ({t.wind_speed_mps:.1f} m/s)",
                           f"Wind {t.wind_speed_mps:.1f} m/s exceeds the {self.max_wind_mps:.0f} m/s limit.",
                           "Shorten the sortie and return to dock; hold further launches until wind drops."))
        if t.battery_pct < self.min_battery_pct and t.flight_mode not in (FlightMode.RTL, FlightMode.LANDING):
            checks.append(("battery", f"Low battery ({t.battery_pct:.0f}%)",
                           f"Battery {t.battery_pct:.0f}% below {self.min_battery_pct:.0f}% while not returning.",
                           "Return to dock now."))
        if t.gps_satellites < 8:
            checks.append(("gps", f"Weak GPS ({t.gps_satellites} satellites)",
                           f"Only {t.gps_satellites} satellites in view.", "Hold position, then return to dock."))
        if t.signal_strength_pct < 40:
            checks.append(("link", f"Weak control link ({t.signal_strength_pct:.0f}%)",
                           f"Signal {t.signal_strength_pct:.0f}%.", "Return to dock; check the dock antenna."))
        changes = []
        for kind, title, why, rec in checks:
            changes += self._upsert(
                ("flight_safety", t.sortie_id, kind), frame, rule_id="flight_safety", severity=Severity.MEDIUM,
                title=title, description=f"{title} during {t.sortie_id}, {_hhmm(frame.timestamp)}.",
                recommendation=rec, zone_id=frame.zone_id, track_ids=[], frame_ids=[frame.frame_id],
                evidence=[why], confidence=0.99,
            )
        return changes

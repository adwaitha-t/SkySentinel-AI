"""Drone simulator: produces the video frames and telemetry a docked drone would send.

There is no real camera here. Each frame carries:
  * `description` - a text caption, standing in for what a vision-language model would
    say about the image ("A blue Ford F150 is entering through the main gate").
  * `telemetry`   - position, altitude, speed, heading, battery, flight mode, wind.
  * `annotations` - simulated ground truth for the objects in view (used by the
    simulated detector, and by tests to check what the later stages conclude).

Two sources are provided:
  * `build_scripted_session()` - one day (21-22 Dec 2026) of nine sorties over a fictional
    property, written to contain both normal activity and a realistic intrusion, so
    that every alert rule has something real to fire on and something to stay quiet on.
  * `generate_background_frames()` - seeded random, benign traffic for load and
    false-positive testing.

All times are property-local time.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Iterator, Optional

from .config import get_settings
from .models import (
    FlightMode,
    Frame,
    Lighting,
    ObjectCategory,
    SceneObject,
    Session,
    Telemetry,
    Zone,
)

# --------------------------------------------------------------------------------------
# Property layout
# --------------------------------------------------------------------------------------

PROPERTY_NAME = "Ridgeview Estate (simulated property)"
BASE_LAT, BASE_LON = 18.559800, 73.779400        # fictional site; coordinates are illustrative
SESSION_DATE = date(2026, 12, 21)

_M_PER_DEG_LAT = 111_320.0


def offset_latlon(lat: float, lon: float, north_m: float, east_m: float) -> tuple[float, float]:
    """Move a point by metres north/east (flat-earth approximation, fine at property scale)."""
    dlat = north_m / _M_PER_DEG_LAT
    dlon = east_m / (_M_PER_DEG_LAT * math.cos(math.radians(lat)))
    return lat + dlat, lon + dlon


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def _zone(zone_id, name, north_m, east_m, radius_m, restricted=False, perimeter=False, description="",
          on_property=True):
    lat, lon = offset_latlon(BASE_LAT, BASE_LON, north_m, east_m)
    return Zone(
        zone_id=zone_id, name=name, lat=round(lat, 6), lon=round(lon, 6), radius_m=radius_m,
        restricted=restricted, perimeter=perimeter, description=description, on_property=on_property,
    )


ZONES: dict[str, Zone] = {
    z.zone_id: z
    for z in [
        _zone("dock", "Drone dock (rooftop)", 0, 0, 8, description="Docking station on the main building roof"),
        _zone("main_gate", "Main gate", -95, 10, 15, perimeter=True, description="Only vehicle entry/exit point"),
        _zone("street_front", "Street outside main gate", -120, 10, 25, description="Public road; outside the property",
              on_property=False),
        _zone("driveway", "Driveway", -55, 10, 15, description="Gate to house and garage"),
        _zone("garage", "Garage", -20, 35, 12, description="Residence garage"),
        _zone("parking_lot", "Visitor parking lot", -70, -40, 20, description="Visitor bays inside the gate"),
        _zone("loading_bay", "Loading bay", 30, -45, 15, description="Deliveries, business hours only"),
        _zone("lawn", "Front lawn", -40, -15, 20, description="Garden"),
        _zone("guard_post", "Guard post", -85, 30, 6, description="Night security guard station"),
        _zone("north_fence", "North perimeter fence", 110, 0, 30, restricted=True, perimeter=True,
              description="Boundary fence; nobody should be here"),
        _zone("storage_yard", "Storage yard", 75, 40, 20, restricted=True,
              description="Equipment containers; authorised staff only"),
    ]
}

# --------------------------------------------------------------------------------------
# Tracked objects in the scripted scenario (ground truth identities)
# --------------------------------------------------------------------------------------

_TRACKS: dict[str, dict] = {
    "veh-f150": dict(category=ObjectCategory.VEHICLE, subtype="pickup_truck", color="blue",
                     make="Ford", model="F150", plate="MH12 AB 4521"),
    "veh-boxtruck": dict(category=ObjectCategory.VEHICLE, subtype="box_truck", color="white",
                         plate="MH14 CD 7788", attributes=["delivery livery"]),
    "veh-sedan": dict(category=ObjectCategory.VEHICLE, subtype="sedan", color="red", plate="MH12 EF 9031"),
    "per-owner": dict(category=ObjectCategory.PERSON, subtype="adult", color="grey", attributes=["grey jacket"]),
    "per-worker1": dict(category=ObjectCategory.PERSON, subtype="adult", color="orange",
                        attributes=["orange uniform", "delivery worker"]),
    "per-worker2": dict(category=ObjectCategory.PERSON, subtype="adult", color="orange",
                        attributes=["orange uniform", "delivery worker"]),
    "per-gardener": dict(category=ObjectCategory.PERSON, subtype="adult", color="green",
                         attributes=["green overalls", "gardener"]),
    "per-guard": dict(category=ObjectCategory.PERSON, subtype="adult", color="yellow",
                      attributes=["hi-vis vest", "security guard"]),
    "per-intruder": dict(category=ObjectCategory.PERSON, subtype="adult", color="black",
                         attributes=["dark hoodie"]),
    "ani-cat": dict(category=ObjectCategory.ANIMAL, subtype="cat"),
}


def _obj(track: str, action: str, zone: str, *, conf: float = 0.92, plate: Optional[str] = "keep",
         extra: tuple[str, ...] = ()) -> SceneObject:
    spec = dict(_TRACKS[track])
    if plate != "keep":                      # plate not readable in this frame (night, angle)
        spec["plate"] = plate
    spec["attributes"] = list(spec.get("attributes", [])) + list(extra)
    return SceneObject(gt_track_id=track, action=action, zone_id=zone, confidence=conf, **spec)


# --------------------------------------------------------------------------------------
# The scripted day
# --------------------------------------------------------------------------------------

@dataclass
class _Shot:
    day: int                      # 0 = 21 Dec, 1 = 22 Dec (after midnight)
    hhmm: str
    zone: str
    description: str
    objects: list[SceneObject] = field(default_factory=list)
    mode: FlightMode = FlightMode.PATROL
    altitude: Optional[float] = None   # override; otherwise derived from mode
    wind: Optional[float] = None


@dataclass
class _Sortie:
    sortie_id: str
    label: str
    shots: list[_Shot]


def _scripted_sorties() -> list[_Sortie]:
    F, H, R, T = FlightMode.PATROL, FlightMode.HOVER, FlightMode.RTL, FlightMode.TAKEOFF
    return [
        _Sortie("SORTIE-01", "Morning patrol", [
            _Shot(0, "09:05", "dock", "Drone lifts off from the rooftop dock. Perimeter clear; no people or vehicles in view.", mode=T),
            _Shot(0, "09:12", "main_gate", "A blue Ford F150 pickup truck (plate MH12 AB 4521) is entering through the main gate.",
                  [_obj("veh-f150", "entering", "main_gate")], mode=H),
            _Shot(0, "09:15", "garage", "The blue Ford F150 pulls up and parks in front of the garage.",
                  [_obj("veh-f150", "parked", "garage")]),
            _Shot(0, "09:16", "garage", "A man in a grey jacket gets out of the blue Ford F150 and walks toward the garage door.",
                  [_obj("veh-f150", "parked", "garage"), _obj("per-owner", "exiting_vehicle", "garage")], mode=H),
            _Shot(0, "09:28", "north_fence", "Routine pass along the north perimeter fence. Fence intact, no activity."),
            _Shot(0, "09:38", "dock", "Patrol complete. Drone returning to the dock.", mode=R),
        ]),
        _Sortie("SORTIE-02", "Delivery window", [
            _Shot(0, "10:30", "main_gate", "A white box truck with delivery livery (plate MH14 CD 7788) enters through the main gate.",
                  [_obj("veh-boxtruck", "entering", "main_gate")], mode=H),
            _Shot(0, "10:36", "loading_bay", "The white box truck is parked at the loading bay. Two workers in orange uniforms are unloading boxes.",
                  [_obj("veh-boxtruck", "parked", "loading_bay"), _obj("per-worker1", "unloading", "loading_bay"),
                   _obj("per-worker2", "unloading", "loading_bay")]),
            _Shot(0, "10:52", "loading_bay", "Unloading continues at the loading bay; two workers in orange uniforms carry boxes inside.",
                  [_obj("veh-boxtruck", "parked", "loading_bay"), _obj("per-worker1", "unloading", "loading_bay"),
                   _obj("per-worker2", "unloading", "loading_bay")]),
            _Shot(0, "11:03", "main_gate", "The white box truck exits through the main gate.",
                  [_obj("veh-boxtruck", "exiting", "main_gate")], mode=H),
        ]),
        _Sortie("SORTIE-03", "Midday patrol", [
            _Shot(0, "12:00", "garage", "Blue Ford F150 parked at the garage. No one around it.",
                  [_obj("veh-f150", "parked", "garage")]),
            _Shot(0, "12:08", "lawn", "A gardener in green overalls is mowing the front lawn.",
                  [_obj("per-gardener", "working", "lawn", extra=("lawn mower",))]),
            _Shot(0, "12:16", "parking_lot", "Visitor parking lot is empty. Area quiet."),
        ]),
        _Sortie("SORTIE-04", "Afternoon patrol", [
            _Shot(0, "13:40", "garage", "The man in the grey jacket gets into the blue Ford F150 at the garage.",
                  [_obj("veh-f150", "parked", "garage"), _obj("per-owner", "entering_vehicle", "garage")], mode=H),
            _Shot(0, "13:44", "main_gate", "The blue Ford F150 exits through the main gate.",
                  [_obj("veh-f150", "exiting", "main_gate")], mode=H),
        ]),
        _Sortie("SORTIE-05", "Evening patrol", [
            _Shot(0, "17:45", "main_gate", "The blue Ford F150 (plate MH12 AB 4521) enters through the main gate again.",
                  [_obj("veh-f150", "entering", "main_gate")], mode=H),
            _Shot(0, "17:48", "garage", "The blue Ford F150 parks at the garage; the driver in the grey jacket walks into the house.",
                  [_obj("veh-f150", "parked", "garage"), _obj("per-owner", "walking", "garage")]),
            _Shot(0, "18:00", "driveway", "Driveway clear. Outdoor lights have switched on."),
        ]),
        _Sortie("SORTIE-06", "Dusk patrol", [
            _Shot(0, "19:30", "parking_lot", "A red sedan (plate MH12 EF 9031) enters the visitor parking lot and circles slowly between the bays. Nobody gets out.",
                  [_obj("veh-sedan", "circling", "parking_lot", conf=0.85)], mode=H),
            _Shot(0, "19:36", "main_gate", "The red sedan leaves through the main gate without stopping.",
                  [_obj("veh-sedan", "exiting", "main_gate", conf=0.84, plate=None)], mode=H),
            _Shot(0, "19:44", "driveway", "A cat crosses the driveway.",
                  [_obj("ani-cat", "walking", "driveway", conf=0.78)]),
            _Shot(0, "19:48", "dock", "Patrol complete. Drone returning to the dock.", mode=R),
        ]),
        _Sortie("SORTIE-07", "Night patrol 1", [
            _Shot(0, "22:10", "street_front", "A red sedan drives slowly along the street outside the main gate, then speeds up.",
                  [_obj("veh-sedan", "circling", "street_front", conf=0.74, plate=None)]),
            _Shot(0, "22:18", "guard_post", "A security guard in a hi-vis vest is standing at the guard post.",
                  [_obj("per-guard", "standing", "guard_post")], mode=H),
            _Shot(0, "22:24", "guard_post", "The security guard in the hi-vis vest is still at the guard post, checking a clipboard.",
                  [_obj("per-guard", "standing", "guard_post")], mode=H),
            _Shot(0, "22:28", "dock", "Patrol complete. Drone returning to the dock.", mode=R),
        ]),
        _Sortie("SORTIE-08", "Night patrol 2", [
            _Shot(0, "23:48", "street_front", "A red sedan with its headlights off is parked on the street outside the main gate.",
                  [_obj("veh-sedan", "parked", "street_front", conf=0.80, plate=None)]),
            _Shot(0, "23:53", "street_front", "A person in a dark hoodie gets out of the red sedan.",
                  [_obj("veh-sedan", "parked", "street_front", conf=0.80, plate=None),
                   _obj("per-intruder", "exiting_vehicle", "street_front", conf=0.83)], mode=H),
            _Shot(0, "23:56", "main_gate", "A person in a dark hoodie is standing at the main gate, looking at the keypad.",
                  [_obj("per-intruder", "standing", "main_gate", conf=0.86)], mode=H),
            _Shot(1, "00:01", "main_gate", "The person in the dark hoodie is still standing near the main gate.",
                  [_obj("per-intruder", "standing", "main_gate", conf=0.87)], mode=H),
            _Shot(1, "00:06", "main_gate", "The person in the dark hoodie paces back and forth at the main gate, testing the gate latch.",
                  [_obj("per-intruder", "pacing", "main_gate", conf=0.85, extra=("testing gate latch",))], mode=H),
            _Shot(1, "00:11", "main_gate", "The person in the dark hoodie is still at the main gate, talking on a phone.",
                  [_obj("per-intruder", "standing", "main_gate", conf=0.86, extra=("on phone",))], mode=H),
            _Shot(1, "00:16", "north_fence", "A person in a dark hoodie is climbing the north perimeter fence.",
                  [_obj("per-intruder", "climbing", "north_fence", conf=0.88)], mode=H),
            _Shot(1, "00:20", "storage_yard", "A person in a dark hoodie is inside the storage yard, opening a storage container.",
                  [_obj("per-intruder", "tampering", "storage_yard", conf=0.89)], mode=H),
            _Shot(1, "00:25", "storage_yard", "The person in the dark hoodie leaves the storage yard carrying a large bag.",
                  [_obj("per-intruder", "carrying", "storage_yard", conf=0.88, extra=("large bag",))], mode=H),
            _Shot(1, "00:29", "street_front", "The person with the bag gets into the red sedan outside the main gate.",
                  [_obj("per-intruder", "entering_vehicle", "street_front", conf=0.82, extra=("large bag",)),
                   _obj("veh-sedan", "parked", "street_front", conf=0.80, plate=None)], mode=H),
            _Shot(1, "00:31", "street_front", "The red sedan drives away at speed with its headlights off.",
                  [_obj("veh-sedan", "exiting", "street_front", conf=0.79, plate=None)]),
            _Shot(1, "00:36", "dock", "Drone returning to the dock; battery low.", mode=R),
        ]),
        _Sortie("SORTIE-09", "Post-incident check (high wind)", [
            _Shot(1, "01:03", "storage_yard", "Follow-up pass over the storage yard: a container door is open; no people in view.", wind=9.0),
            _Shot(1, "01:07", "north_fence", "Strong gusts push the drone low over the north fence. A fence section is bent; no people in view.",
                  altitude=14.0, wind=13.5),
            _Shot(1, "01:11", "lawn", "The drone climbs sharply after a gust; wide view of the property, no movement detected.",
                  altitude=134.0, wind=12.0),
            _Shot(1, "01:16", "main_gate", "Main gate closed; area clear.", wind=8.0),
            _Shot(1, "01:22", "dock", "Drone returning to the dock.", mode=R, wind=7.5),
        ]),
    ]


# What the scripted day contains, stated once. Later stages are tested against this,
# so "what should the agent conclude?" is written down before the agent is built.
SCENARIO_GROUND_TRUTH = {
    "frame_count": 43,
    "sortie_count": 9,
    "f150_entries": 2,             # 09:12 and 17:45 -> "a blue Ford F150 entered twice today"
    "f150_exits": 1,               # 13:44
    "f150_sightings": 8,           # frames in which the F150 is visible
    "truck_frames": 12,            # frames containing any truck (F150 pickup + box truck)
    "red_sedan_appearances": 3,    # 19:30, 22:10, 23:48 - separate approaches, i.e. casing the property
    "loitering": {"zone": "main_gate", "start": "2026-12-21T23:56", "end": "2026-12-22T00:11"},
    "restricted_intrusions": ["north_fence", "storage_yard"],
    "altitude_anomaly_frames": [40, 41],        # 14 m and 134 m
    "benign_dwell": ["per-guard", "per-worker1", "per-worker2", "per-gardener"],  # must NOT alert
}


# --------------------------------------------------------------------------------------
# Telemetry synthesis
# --------------------------------------------------------------------------------------

_MODE_ALT = {FlightMode.TAKEOFF: 15.0, FlightMode.PATROL: 45.0, FlightMode.HOVER: 35.0,
             FlightMode.RTL: 30.0, FlightMode.LANDING: 5.0, FlightMode.DOCKED: 0.0}
_MODE_SPEED = {FlightMode.TAKEOFF: 2.5, FlightMode.PATROL: 8.0, FlightMode.HOVER: 0.4,
               FlightMode.RTL: 10.0, FlightMode.LANDING: 1.0, FlightMode.DOCKED: 0.0}
BATTERY_DRAIN_PCT_PER_MIN = 1.4


def lighting_for(ts: datetime) -> Lighting:
    minutes = ts.hour * 60 + ts.minute
    if 7 * 60 <= minutes < 17 * 60 + 30:
        return Lighting.DAY
    if 17 * 60 + 30 <= minutes < 18 * 60 + 30 or 6 * 60 + 30 <= minutes < 7 * 60:
        return Lighting.DUSK
    return Lighting.NIGHT


def _ts(day: int, hhmm: str) -> datetime:
    hh, mm = (int(x) for x in hhmm.split(":"))
    return datetime.combine(SESSION_DATE + timedelta(days=day), time(hh, mm))


def _build_frames(sorties: list[_Sortie], rng: random.Random, start_frame_id: int = 1) -> list[Frame]:
    frames: list[Frame] = []
    fid = start_frame_id
    dock = ZONES["dock"]
    for sortie in sorties:
        start_ts = _ts(sortie.shots[0].day, sortie.shots[0].hhmm) - timedelta(minutes=2)  # launched 2 min earlier
        start_battery = 100.0 - rng.uniform(0.0, 2.0)
        prev_lat, prev_lon = dock.lat, dock.lon
        for shot in sortie.shots:
            ts = _ts(shot.day, shot.hhmm)
            zone = ZONES[shot.zone]
            if shot.zone == "dock":
                lat, lon = dock.lat, dock.lon
            else:   # drone holds a stand-off position near the zone, with GPS noise
                lat, lon = offset_latlon(zone.lat, zone.lon, rng.uniform(-8, 8), rng.uniform(-8, 8))
            altitude = shot.altitude if shot.altitude is not None else _MODE_ALT[shot.mode] + rng.uniform(-1.5, 1.5)
            speed = _MODE_SPEED[shot.mode] + (rng.uniform(0, 0.6) if shot.mode != FlightMode.HOVER else 0.0)
            heading = bearing_deg(prev_lat, prev_lon, lat, lon) if (lat, lon) != (prev_lat, prev_lon) else 0.0
            minutes_flown = (ts - start_ts).total_seconds() / 60.0
            battery = max(0.0, start_battery - BATTERY_DRAIN_PCT_PER_MIN * minutes_flown)
            wind = shot.wind if shot.wind is not None else round(rng.uniform(1.0, 4.5), 1)
            light = lighting_for(ts)
            telemetry = Telemetry(
                timestamp=ts, sortie_id=sortie.sortie_id, lat=round(lat, 6), lon=round(lon, 6),
                altitude_m=round(altitude, 1), speed_mps=round(speed, 1), heading_deg=round(heading, 1) % 360,
                battery_pct=round(battery, 1), flight_mode=shot.mode, wind_speed_mps=wind,
                gps_satellites=rng.randint(12, 18), signal_strength_pct=round(rng.uniform(86, 99), 1),
            )
            frames.append(Frame(
                frame_id=fid, timestamp=ts, sortie_id=sortie.sortie_id,
                camera="IR" if light == Lighting.NIGHT else "EO", lighting=light, zone_id=shot.zone,
                description=shot.description, telemetry=telemetry, annotations=shot.objects,
            ))
            fid += 1
            prev_lat, prev_lon = lat, lon
    return frames


def build_scripted_session(seed: Optional[int] = None) -> Session:
    """The demo session: 43 frames over 9 sorties, 21 Dec 09:05 to 22 Dec 01:22.

    The story is fixed; the seed only changes telemetry noise (GPS jitter, battery
    start, signal), so results are reproducible for a given seed.
    """
    rng = random.Random(get_settings().sim_seed if seed is None else seed)
    frames = _build_frames(_scripted_sorties(), rng)
    return Session(
        session_id=f"SESSION-{SESSION_DATE.isoformat()}",
        property_name=PROPERTY_NAME,
        started_at=frames[0].timestamp,
        ended_at=frames[-1].timestamp,
        zones=list(ZONES.values()),
        frames=frames,
        is_simulated=True,
    )


# --------------------------------------------------------------------------------------
# Random background traffic (benign), for scale and false-positive tests
# --------------------------------------------------------------------------------------

_BENIGN_TEMPLATES = [
    # (zone, category, subtype, colours, action, caption template)
    ("lawn", ObjectCategory.PERSON, "adult", ["green", "blue"], "working", "A gardener in {color} overalls is trimming the hedge on the front lawn."),
    ("driveway", ObjectCategory.PERSON, "adult", ["white", "grey"], "walking", "A resident in a {color} shirt walks down the driveway."),
    ("parking_lot", ObjectCategory.VEHICLE, "sedan", ["silver", "black", "white"], "parked", "A {color} sedan is parked in the visitor parking lot."),
    ("loading_bay", ObjectCategory.VEHICLE, "van", ["white", "yellow"], "parked", "A {color} van is parked at the loading bay."),
    ("driveway", ObjectCategory.ANIMAL, "dog", ["brown", "black"], "walking", "A {color} dog trots across the driveway."),
    ("main_gate", ObjectCategory.VEHICLE, "hatchback", ["red", "grey", "white"], "entering", "A {color} hatchback enters through the main gate."),
]


def generate_background_frames(n: int, start: datetime, seed: int = 0, start_frame_id: int = 1,
                               interval_s: int = 60) -> list[Frame]:
    """`n` benign daytime frames, one every `interval_s` seconds from `start`.

    Night hours are skipped (the feed jumps to 07:00 next morning), because ordinary
    activity such as gardening is not ordinary at 2 am. Each frame shows one ordinary
    object (or nothing). Nothing here should raise an alert, which makes this a
    false-positive test as well as a load test.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    if interval_s <= 0:
        raise ValueError("interval_s must be > 0")
    rng = random.Random(seed)
    frames: list[Frame] = []
    sortie_len = 25                                  # frames per sortie before the drone re-docks
    ts = start - timedelta(seconds=interval_s)
    for i in range(n):
        ts = ts + timedelta(seconds=interval_s)
        if lighting_for(ts) != Lighting.DAY:         # skip to next morning
            next_day = ts.date() if ts.hour < 7 else ts.date() + timedelta(days=1)
            ts = datetime.combine(next_day, time(7, 0))
        sortie_id = f"BG-{i // sortie_len + 1:04d}"
        position_in_sortie = i % sortie_len
        if rng.random() < 0.25:
            zone_id = rng.choice([z for z in ZONES if z not in ("dock", "north_fence", "storage_yard")])
            objs: list[SceneObject] = []
            desc = f"Routine pass over the {ZONES[zone_id].name.lower()}. No activity."
        else:
            zone_id, cat, subtype, colours, action, tmpl = rng.choice(_BENIGN_TEMPLATES)
            colour = rng.choice(colours)
            objs = [SceneObject(gt_track_id=f"bg-{i}", category=cat, subtype=subtype, color=colour,
                                action=action, zone_id=zone_id, confidence=round(rng.uniform(0.7, 0.97), 2))]
            desc = tmpl.format(color=colour)
        zone = ZONES[zone_id]
        lat, lon = offset_latlon(zone.lat, zone.lon, rng.uniform(-8, 8), rng.uniform(-8, 8))
        light = lighting_for(ts)
        frames.append(Frame(
            frame_id=start_frame_id + i, timestamp=ts, sortie_id=sortie_id,
            camera="IR" if light == Lighting.NIGHT else "EO", lighting=light, zone_id=zone_id,
            description=desc,
            telemetry=Telemetry(
                timestamp=ts, sortie_id=sortie_id, lat=round(lat, 6), lon=round(lon, 6),
                altitude_m=round(45 + rng.uniform(-3, 3), 1), speed_mps=round(rng.uniform(5, 9), 1),
                heading_deg=round(rng.uniform(0, 359.9), 1),
                battery_pct=round(max(20.0, 100 - position_in_sortie * BATTERY_DRAIN_PCT_PER_MIN * interval_s / 60), 1),
                flight_mode=FlightMode.PATROL, wind_speed_mps=round(rng.uniform(1, 5), 1),
            ),
            annotations=objs,
        ))
    return frames


def iter_frames(session: Session) -> Iterator[Frame]:
    """Yield frames in time order, as a live feed would deliver them."""
    yield from sorted(session.frames, key=lambda f: (f.timestamp, f.frame_id))


def format_frame_line(frame: Frame) -> str:
    """The assignment's text format: 'Frame 1: ... | Time 09:12, location: main gate'."""
    t = frame.telemetry
    return (f"Frame {frame.frame_id}: {frame.description} | Time {frame.timestamp:%H:%M}, "
            f"location: {ZONES[frame.zone_id].name.lower()}, alt {t.altitude_m:.0f} m, "
            f"speed {t.speed_mps:.1f} m/s, battery {t.battery_pct:.0f}%")


if __name__ == "__main__":     # python -m skysentinel.simulator
    s = build_scripted_session()
    print(f"{s.property_name}: {len(s.frames)} frames, {s.started_at} -> {s.ended_at}")
    for f in iter_frames(s):
        print(format_frame_line(f))

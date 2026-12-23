"""Phase 1 tests: the simulator and telemetry validation.

These check that the simulated feed is well-formed and that it really contains the
situations the later stages must handle (and the benign ones they must ignore).
"""
from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from skysentinel.models import FlightMode, Frame, Lighting, ObjectCategory, Telemetry
from skysentinel.simulator import (
    SCENARIO_GROUND_TRUTH,
    ZONES,
    build_scripted_session,
    format_frame_line,
    generate_background_frames,
    haversine_m,
    iter_frames,
)

GT = SCENARIO_GROUND_TRUTH


@pytest.fixture(scope="module")
def session():
    return build_scripted_session(seed=42)


def _frames_with(session, track_id):
    return [f for f in session.frames if any(o.gt_track_id == track_id for o in f.annotations)]


# ---- shape of the feed ------------------------------------------------------------

def test_at_least_30_frames_and_matches_ground_truth(session):
    assert len(session.frames) >= 30
    assert len(session.frames) == GT["frame_count"]
    assert len({f.sortie_id for f in session.frames}) == GT["sortie_count"]


def test_frame_ids_unique_and_sequential(session):
    ids = [f.frame_id for f in session.frames]
    assert ids == list(range(1, len(ids) + 1))


def test_timestamps_strictly_increase_and_cross_midnight(session):
    ts = [f.timestamp for f in iter_frames(session)]
    assert all(a < b for a, b in zip(ts, ts[1:]))
    assert ts[0].date() != ts[-1].date(), "scenario must include after-midnight activity"
    assert session.started_at == ts[0] and session.ended_at == ts[-1]


def test_every_frame_has_complete_telemetry(session):
    for f in session.frames:
        t = f.telemetry
        assert t.timestamp == f.timestamp
        assert t.sortie_id == f.sortie_id
        for value in (t.lat, t.lon, t.altitude_m, t.speed_mps, t.heading_deg, t.battery_pct):
            assert value is not None


def test_drone_stays_over_the_property(session):
    dock = ZONES["dock"]
    for f in session.frames:
        assert haversine_m(dock.lat, dock.lon, f.telemetry.lat, f.telemetry.lon) < 250


def test_frame_position_is_near_its_zone(session):
    for f in session.frames:
        z = ZONES[f.zone_id]
        assert haversine_m(z.lat, z.lon, f.telemetry.lat, f.telemetry.lon) < 15, f.frame_id


def test_battery_drains_within_each_sortie(session):
    by_sortie = {}
    for f in iter_frames(session):
        by_sortie.setdefault(f.sortie_id, []).append(f.telemetry.battery_pct)
    for sortie, levels in by_sortie.items():
        assert all(a >= b for a, b in zip(levels, levels[1:])), sortie
        assert levels[-1] > 15, f"{sortie} ends below a safe reserve"


def test_night_frames_use_thermal_camera(session):
    for f in session.frames:
        if f.lighting == Lighting.NIGHT:
            assert f.camera == "IR"
        else:
            assert f.camera == "EO"


def test_seed_makes_session_reproducible():
    a, b = build_scripted_session(seed=7), build_scripted_session(seed=7)
    assert a.model_dump() == b.model_dump()
    c = build_scripted_session(seed=8)
    assert [f.description for f in a.frames] == [f.description for f in c.frames]   # story fixed
    assert [f.telemetry.lat for f in a.frames] != [f.telemetry.lat for f in c.frames]  # noise varies


def test_frame_line_matches_assignment_format(session):
    line = format_frame_line(session.frames[1])
    assert line.startswith("Frame 2: A blue Ford F150")
    assert "Time 09:12, location: main gate" in line


# ---- the scenario contains what later stages must detect --------------------------

def test_scenario_has_people_cars_trucks_and_animals(session):
    cats = {o.category for f in session.frames for o in f.annotations}
    subtypes = {o.subtype for f in session.frames for o in f.annotations}
    assert cats == {ObjectCategory.PERSON, ObjectCategory.VEHICLE, ObjectCategory.ANIMAL}
    assert {"pickup_truck", "box_truck", "sedan"} <= subtypes


def test_blue_f150_entries_exits_and_sightings(session):
    f150 = _frames_with(session, "veh-f150")
    actions = [o.action for f in f150 for o in f.annotations if o.gt_track_id == "veh-f150"]
    assert actions.count("entering") == GT["f150_entries"]
    assert actions.count("exiting") == GT["f150_exits"]
    assert len(f150) == GT["f150_sightings"]
    noon = [f for f in f150 if f.timestamp.strftime("%H:%M") == "12:00"]
    assert noon and noon[0].zone_id == "garage"           # "Blue Ford F150 spotted at garage, 12:00"


def test_entering_and_exiting_vehicles_present(session):
    actions = {o.action for f in session.frames for o in f.annotations}
    assert {"entering_vehicle", "exiting_vehicle", "entering", "exiting"} <= actions


def test_truck_frame_count(session):
    trucks = [f for f in session.frames if any("truck" in o.subtype for o in f.annotations)]
    assert len(trucks) == GT["truck_frames"]


def test_loitering_person_at_main_gate_after_midnight(session):
    lo = GT["loitering"]
    start, end = datetime.fromisoformat(lo["start"]), datetime.fromisoformat(lo["end"])
    frames = [f for f in _frames_with(session, "per-intruder") if f.zone_id == lo["zone"]]
    assert frames[0].timestamp == start and frames[-1].timestamp == end
    assert end - start >= timedelta(minutes=10)
    assert all(f.lighting == Lighting.NIGHT for f in frames)
    assert any(f.timestamp.strftime("%H:%M") == "00:01" for f in frames)


def test_restricted_zone_intrusion_present(session):
    restricted = {z for z, zone in ZONES.items() if zone.restricted}
    assert set(GT["restricted_intrusions"]) == restricted
    hit = {o.zone_id for f in session.frames for o in f.annotations
           if o.category == ObjectCategory.PERSON and o.zone_id in restricted}
    assert hit == restricted


def test_red_sedan_returns_three_times_and_loses_plate_at_night(session):
    sedan = _frames_with(session, "veh-sedan")
    # A new approach starts after the car was seen leaving, or after a long gap.
    # A short gap alone is not a departure: from 23:53 to 00:29 the drone follows the
    # intruder and the parked sedan is out of view for 36 minutes, but never left.
    approaches, last_ts, last_action = 0, None, None
    for f in sedan:
        action = next(o.action for o in f.annotations if o.gt_track_id == "veh-sedan")
        if last_ts is None or last_action == "exiting" or f.timestamp - last_ts > timedelta(minutes=60):
            approaches += 1
        last_ts, last_action = f.timestamp, action
    assert approaches == GT["red_sedan_appearances"]
    plates = [o.plate for f in sedan for o in f.annotations if o.gt_track_id == "veh-sedan"]
    assert plates[0] == "MH12 EF 9031" and plates[-1] is None   # re-ID cannot rely on plates


def test_altitude_anomalies_present(session):
    by_id = {f.frame_id: f for f in session.frames}
    low, high = (by_id[i].telemetry.altitude_m for i in GT["altitude_anomaly_frames"])
    assert low < 20 and high > 120
    normal = [f for f in session.frames if f.frame_id not in GT["altitude_anomaly_frames"]]
    assert all(10 <= f.telemetry.altitude_m <= 120 for f in normal)


def test_benign_long_dwell_actors_exist(session):
    # the guard and delivery workers stay put for a while: a naive loitering rule would fire
    for track in GT["benign_dwell"]:
        assert _frames_with(session, track), track
    guard = _frames_with(session, "per-guard")
    assert guard[-1].timestamp - guard[0].timestamp >= timedelta(minutes=5)
    assert all(f.lighting == Lighting.NIGHT for f in guard)


# ---- telemetry validation --------------------------------------------------------

def _telemetry(**overrides):
    base = dict(timestamp=datetime(2026, 12, 21, 12, 0), sortie_id="S", lat=18.56, lon=73.78,
                altitude_m=45, speed_mps=8, heading_deg=90, battery_pct=80, flight_mode=FlightMode.PATROL)
    base.update(overrides)
    return Telemetry(**base)


@pytest.mark.parametrize("field,value", [
    ("lat", 91), ("lat", -90.5), ("lon", 181), ("altitude_m", -1), ("speed_mps", -0.1),
    ("heading_deg", 360), ("battery_pct", 101), ("battery_pct", -1),
])
def test_corrupt_telemetry_is_rejected(field, value):
    with pytest.raises(ValidationError):
        _telemetry(**{field: value})


def test_operationally_unusual_but_valid_telemetry_is_accepted():
    # 134 m breaks the flight ceiling but is a real reading: the alert engine must see it
    assert _telemetry(altitude_m=134).altitude_m == 134


def test_frame_rejects_mismatched_telemetry_timestamp():
    tel = _telemetry()
    with pytest.raises(ValidationError):
        Frame(frame_id=1, timestamp=tel.timestamp + timedelta(seconds=5), sortie_id="S", camera="EO",
              lighting=Lighting.DAY, zone_id="lawn", description="test frame", telemetry=tel)


# ---- background generator --------------------------------------------------------

def test_background_generator_scales_and_is_benign():
    start = datetime(2026, 12, 23, 9, 0)
    frames = generate_background_frames(2000, start, seed=1, start_frame_id=1000)
    assert len(frames) == 2000
    assert frames[0].frame_id == 1000 and frames[-1].frame_id == 2999
    restricted = {z for z, zone in ZONES.items() if zone.restricted}
    assert not any(f.zone_id in restricted for f in frames)
    assert not any(o.zone_id in restricted for f in frames for o in f.annotations)
    assert all(20 <= f.telemetry.altitude_m <= 120 for f in frames)
    assert generate_background_frames(50, start, seed=1)[10].description == \
        generate_background_frames(50, start, seed=1)[10].description


def test_background_generator_rejects_negative_count():
    with pytest.raises(ValueError):
        generate_background_frames(-1, datetime(2026, 12, 23))


def test_background_generator_stays_in_daylight():
    frames = generate_background_frames(3000, datetime(2026, 12, 23, 16, 0), seed=3)
    assert all(f.lighting == Lighting.DAY for f in frames)
    ts = [f.timestamp for f in frames]
    assert all(a < b for a, b in zip(ts, ts[1:]))
    assert ts[-1].date() > ts[0].date()      # rolled over into later days

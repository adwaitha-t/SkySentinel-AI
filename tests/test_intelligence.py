"""Phase 2 tests: temporal intelligence (tracking, visits, dwell, correlation).

The main tests run with *both* detectors: the conclusions should not depend on
whether detections came from structured data or from parsed captions.
"""
from datetime import datetime, timedelta

import pytest

from skysentinel.intelligence import IntelligenceEngine, analyze_frames
from skysentinel.models import ObjectCategory
from skysentinel.perception import CaptionDetector, SimulatedDetector
from skysentinel.simulator import SCENARIO_GROUND_TRUTH as GT, build_scripted_session, generate_background_frames
from tests.test_perception import make_frame

DETECTORS = [SimulatedDetector, CaptionDetector]


@pytest.fixture(scope="module")
def session():
    return build_scripted_session(seed=42)


@pytest.fixture(scope="module", params=DETECTORS, ids=lambda d: d.name)
def engine(request, session):
    eng = analyze_frames(session.frames, request.param())
    eng.detector_name = request.param.name
    return eng


def one(tracks):
    assert len(tracks) == 1, [t.display_name for t in tracks]
    return tracks[0]


# ---- re-identification -------------------------------------------------------------

def test_unique_objects(engine):
    s = engine.stats()
    assert s["frames_processed"] == GT["frame_count"]
    assert s["unique_by_category"] == {"person": 6, "vehicle": 3, "animal": 1}


def test_blue_f150_entered_twice(engine):
    f150 = one(engine.find_tracks(color="blue", make="Ford", model="F150"))
    assert f150.entries() == GT["f150_entries"]
    assert f150.exits() == GT["f150_exits"]
    assert len(f150.sightings) == GT["f150_sightings"]
    assert len(f150.visits) == 2


def test_parked_car_unseen_for_hours_did_not_leave(engine):
    """09:16 -> 12:00 -> 13:40 the F150 is parked at the garage and mostly unseen:
    still one visit, and its parked time spans the whole gap."""
    f150 = one(engine.find_tracks(model="F150"))
    first = f150.visits[0]
    assert first.start == datetime(2026, 12, 21, 9, 12) and first.end == datetime(2026, 12, 21, 13, 44)
    assert f150.max_dwell().zone_id == "garage" and f150.max_dwell().minutes >= 240


def test_red_sedan_reidentified_without_plate(engine):
    sedan = one(engine.find_tracks(color="red", subtype="sedan"))
    assert len(sedan.visits) == GT["red_sedan_appearances"]
    assert "appearance" in {s.match_basis for s in sedan.sightings}     # plate unreadable at night
    repeat = [e for e in engine.events_of("repeat_appearance") if e.track_id == sedan.track_id]
    assert [e.details["appearance"] for e in repeat] == [2, 3]
    assert "plate not readable" in repeat[-1].description


def test_sedan_out_of_view_while_parked_is_one_visit(engine):
    sedan = one(engine.find_tracks(color="red", subtype="sedan"))
    last = sedan.visits[-1]
    assert last.start == datetime(2026, 12, 21, 23, 48) and last.end == datetime(2026, 12, 22, 0, 31)
    assert last.exit_frame is not None and not last.entry_inferred   # it never came onto the property


def test_sedan_first_entry_is_inferred(engine):
    sedan = one(engine.find_tracks(color="red", subtype="sedan"))
    assert sedan.visits[0].entry_inferred         # first seen circling inside the lot


def test_two_workers_in_same_uniform_are_two_tracks(engine):
    workers = engine.find_tracks(attribute="orange uniform")
    assert len(workers) == 2
    assert all(len(w.sightings) == 2 for w in workers)
    assert all(w.role == "delivery_staff" for w in workers)


def test_all_truck_sightings(engine, session):
    trucks = engine.find_tracks(subtype="truck")
    assert {t.subtype for t in trucks} == {"pickup_truck", "box_truck"}
    frames = sorted({fid for t in trucks for fid in t.frame_ids})
    # the caption of frame 9 never mentions the parked box truck, so the caption detector misses it
    expected = GT["truck_frames"] if engine.detector_name == "simulated" else GT["truck_frames"] - 1
    assert len(frames) == expected


# ---- dwell & correlation -----------------------------------------------------------

def test_person_dwell_at_main_gate(engine):
    intruder = one(engine.find_tracks(attribute="dark hoodie"))
    seg = intruder.max_dwell()
    assert seg.zone_id == "main_gate"
    assert seg.start == datetime.fromisoformat(GT["loitering"]["start"])
    assert seg.end == datetime.fromisoformat(GT["loitering"]["end"])
    assert seg.minutes == 15
    milestones = [e.details["minutes"] for e in engine.events_of("dwell") if e.track_id == intruder.track_id
                  and e.zone_id == "main_gate"]
    assert milestones == [5, 10, 15]


def test_intruder_path_and_vehicle_link(engine):
    intruder = one(engine.find_tracks(attribute="dark hoodie"))
    sedan = one(engine.find_tracks(color="red", subtype="sedan"))
    assert intruder.zone_path == ["street_front", "main_gate", "north_fence", "storage_yard", "street_front"]
    assert sedan.track_id in intruder.linked_tracks and intruder.track_id in sedan.linked_tracks
    restricted = [e for e in engine.events_of("zone_transition") if e.details["restricted"]]
    assert [e.zone_id for e in restricted] == ["north_fence", "storage_yard"]


def test_owner_linked_to_f150(engine):
    owner = one(engine.find_tracks(attribute="grey jacket"))
    f150 = one(engine.find_tracks(model="F150"))
    assert f150.track_id in owner.linked_tracks


def test_guard_role_inferred(engine):
    guard = one(engine.find_tracks(attribute="hi-vis vest"))
    assert guard.role == "security_guard" and guard.max_dwell().minutes == 6


def test_observation_log_line_format(engine):
    noon = [o for o in engine.observations if o.frame_id == 11]
    assert noon[0].log_line() == "Blue Ford F150 pickup truck (MH12 AB 4521) parked at garage, 12:00."
    gate = [o for o in engine.observations if o.frame_id == 30]
    assert gate[0].log_line() == "Person in dark hoodie standing at main gate, 00:01."


def test_every_event_cites_frames(engine):
    for e in engine.events:
        assert e.frame_ids, e
        assert all(1 <= f <= GT["frame_count"] for f in e.frame_ids)


# ---- behaviour on edge cases -------------------------------------------------------------

def test_out_of_order_frames_rejected():
    eng = IntelligenceEngine()
    eng.process(make_frame("A red sedan enters through the main gate.", hhmm="12:00", frame_id=2), [])
    with pytest.raises(ValueError):
        eng.process(make_frame("Area quiet.", hhmm="11:00", frame_id=1), [])


def test_different_plates_are_different_cars():
    det, eng = CaptionDetector(), IntelligenceEngine()
    for i, text in enumerate(["A red sedan (plate MH12 EF 9031) enters through the main gate.",
                              "A red sedan (plate MH01 ZZ 1111) enters through the main gate."]):
        f = make_frame(text, hhmm=f"12:0{i}", frame_id=i + 1)
        eng.process(f, det.detect(f))
    assert len(eng.tracks) == 2


def test_different_clothing_is_different_people():
    det, eng = CaptionDetector(), IntelligenceEngine()
    for i, text in enumerate(["A person in a dark hoodie is standing at the main gate.",
                              "A person in a white shirt is standing at the main gate."]):
        f = make_frame(text, hhmm=f"23:0{i}", frame_id=i + 1)
        eng.process(f, det.detect(f))
    assert len(eng.tracks) == 2


def test_cue_less_person_matched_by_continuity_only_nearby_and_soon():
    det, eng = CaptionDetector(), IntelligenceEngine()
    frames = [make_frame("A person is standing at the main gate.", hhmm="23:00", frame_id=1),
              make_frame("A person is standing at the main gate.", hhmm="23:05", frame_id=2),
              make_frame("A person is standing at the main gate.", hhmm="23:50", frame_id=3)]
    for f in frames:
        eng.process(f, det.detect(f))
    assert len(eng.tracks) == 2
    assert [o.match_basis for o in eng.observations] == ["new", "continuity", "new"]


def test_engine_scales_to_thousands_of_frames():
    import time
    frames = generate_background_frames(3000, datetime(2026, 12, 23, 7, 0), seed=5)
    t0 = time.perf_counter()
    eng = analyze_frames(frames, SimulatedDetector())
    elapsed = time.perf_counter() - t0
    assert eng.frames_processed == 3000
    assert elapsed < 30, f"{elapsed:.1f}s"


def test_plate_recognised_after_track_memory_expires():
    """Appearance matching forgets after 24 h, but a plate is an exact key."""
    det, eng = CaptionDetector(), IntelligenceEngine()
    f1 = make_frame("A red sedan (plate MH12 EF 9031) enters through the main gate.", hhmm="12:00", frame_id=1)
    eng.process(f1, det.detect(f1))
    f2 = f1.model_copy(update={"frame_id": 2, "timestamp": f1.timestamp + timedelta(days=3),
                               "telemetry": f1.telemetry.model_copy(update={"timestamp": f1.timestamp + timedelta(days=3)})})
    eng.process(f2, det.detect(f2))
    f3 = make_frame("A red sedan enters through the main gate.", hhmm="12:00", frame_id=3)
    f3 = f3.model_copy(update={"timestamp": f1.timestamp + timedelta(days=6),
                               "telemetry": f3.telemetry.model_copy(update={"timestamp": f1.timestamp + timedelta(days=6)})})
    eng.process(f3, det.detect(f3))
    assert [o.match_basis for o in eng.observations] == ["new", "plate", "new"]

"""Phase 3 tests: alert generation, escalation, false-positive avoidance, incidents."""
from datetime import datetime, timedelta

import pytest

from skysentinel.alert_engine import RULES, AlertEngine
from skysentinel.models import FlightMode, Lighting, Severity
from skysentinel.perception import CaptionDetector, SimulatedDetector
from skysentinel.pipeline import MonitoringPipeline, run_session
from skysentinel.simulator import SCENARIO_GROUND_TRUTH as GT, build_scripted_session, generate_background_frames, lighting_for
from tests.test_perception import make_frame

# rule -> (frame where first raised, severity at that moment, final severity)
EXPECTED = {
    ("repeat_vehicle", None): (23, Severity.MEDIUM, Severity.HIGH),
    ("loitering", "main_gate"): (30, Severity.HIGH, Severity.CRITICAL),
    ("restricted_zone", "north_fence"): (33, Severity.CRITICAL, Severity.CRITICAL),
    ("restricted_zone", "storage_yard"): (34, Severity.CRITICAL, Severity.CRITICAL),
    ("suspected_theft", None): (36, Severity.CRITICAL, Severity.CRITICAL),
    ("unusual_altitude", "low"): (40, Severity.MEDIUM, Severity.MEDIUM),
    ("unusual_altitude", "high"): (41, Severity.HIGH, Severity.HIGH),
    ("flight_safety", "wind"): (40, Severity.MEDIUM, Severity.MEDIUM),
}


@pytest.fixture(scope="module")
def session():
    return build_scripted_session(seed=42)


@pytest.fixture(scope="module", params=["simulated", "caption"])
def pipe(request, session):
    return run_session(session.frames, request.param)


def _key(alert):
    if alert.rule_id == "unusual_altitude":
        return alert.rule_id, "high" if "ceiling" in alert.title else "low"
    if alert.rule_id == "flight_safety":
        return alert.rule_id, "wind" if "wind" in alert.title.lower() else alert.title
    if alert.rule_id in ("loitering", "restricted_zone"):
        return alert.rule_id, alert.zone_id
    return alert.rule_id, None


def _first_change(pipe, alert_id):
    for r in pipe.results:
        for c in r.alert_changes:
            if c.alert.alert_id == alert_id:
                return r.frame, c.alert
    raise AssertionError(alert_id)


# ---- the scripted day: exactly the expected alerts, no more ---------------------------

def test_exact_alert_set(pipe):
    assert sorted(_key(a) for a in pipe.alerts.sorted_alerts()) == sorted(EXPECTED)


@pytest.mark.parametrize("key", list(EXPECTED), ids=lambda k: f"{k[0]}-{k[1]}")
def test_alert_raised_immediately_with_right_severity(pipe, key):
    alert = next(a for a in pipe.alerts.sorted_alerts() if _key(a) == key)
    frame, snapshot = _first_change(pipe, alert.alert_id)
    first_frame, first_sev, final_sev = EXPECTED[key]
    assert frame.frame_id == first_frame          # raised on the frame where the condition became true
    assert snapshot.severity == first_sev         # snapshot = severity at that moment
    assert alert.severity == final_sev


def test_alert_raised_at_midnight(pipe):
    """'Person loitering at main gate, 00:01' - the assignment's own example."""
    loiter = next(a for a in pipe.alerts.sorted_alerts() if a.rule_id == "loitering")
    assert loiter.created_at == datetime(2026, 12, 22, 0, 1)
    assert loiter.description.startswith("Person in dark hoodie loitering at main gate, 00:01")
    assert loiter.frame_ids == [29, 30, 31, 32]
    assert any("red sedan" in e for e in loiter.evidence)      # correlated with the car it came in


def test_every_alert_is_explainable(pipe):
    for a in pipe.alerts.sorted_alerts():
        assert a.rule_id in RULES
        assert a.recommendation and a.evidence and a.frame_ids
        assert all(1 <= f <= GT["frame_count"] for f in a.frame_ids)
        assert a.history[0].startswith(f"{a.created_at:%H:%M} raised")
        assert 0 < a.confidence <= 1


def test_security_alerts_form_one_incident(pipe):
    security = [a for a in pipe.alerts.sorted_alerts() if a.track_ids]
    assert {a.incident_id for a in security} == {"INC-001"}
    flight = [a for a in pipe.alerts.sorted_alerts() if not a.track_ids]
    assert all(a.incident_id is None for a in flight)


def test_theft_alert_recalls_plate_read_hours_earlier(pipe):
    theft = next(a for a in pipe.alerts.sorted_alerts() if a.rule_id == "suspected_theft")
    assert "MH12 EF 9031" in theft.recommendation
    assert 19 in theft.frame_ids                         # 19:30 frame where the plate was read
    assert 37 in theft.frame_ids                         # getaway frame
    assert "drove away" in theft.description


def test_no_alert_for_benign_actors(pipe):
    flagged = {t for a in pipe.alerts.sorted_alerts() for t in a.track_ids}
    names = {pipe.intel.tracks[t].label for t in flagged}
    assert names == {"person in dark hoodie", "red sedan"}
    for benign in ("security guard in hi-vis vest", "delivery worker in orange uniform",
                   "gardener in green overalls", "cat", "person in grey jacket"):
        assert benign not in names
    f150 = pipe.intel.find_tracks(model="F150")[0]
    assert f150.track_id not in flagged                  # came back twice, but parked: owner's truck


def test_takeoff_and_return_legs_not_altitude_alerts(pipe, session):
    alt_frames = {f for a in pipe.alerts.sorted_alerts() if a.rule_id == "unusual_altitude" for f in a.frame_ids}
    assert alt_frames == set(GT["altitude_anomaly_frames"])
    takeoff = session.frames[0]
    assert takeoff.telemetry.flight_mode == FlightMode.TAKEOFF and takeoff.telemetry.altitude_m < 20


# ---- false-positive suite on hand-written situations --------------------------------

def run_texts(items, detector=None):
    """items: (hh:mm, zone, caption). Returns the pipeline after processing them."""
    p = MonitoringPipeline(detector=detector or CaptionDetector())
    base = datetime(2026, 12, 21)
    for i, (hhmm, zone, text) in enumerate(items, start=1):
        f = make_frame(text, zone, "00:00", frame_id=i)
        h, m = map(int, hhmm.split(":"))
        ts = base + timedelta(hours=h, minutes=m) + (timedelta(days=1) if h < 6 else timedelta())
        light = lighting_for(ts)
        f = f.model_copy(update={"timestamp": ts, "lighting": light, "camera": "IR" if light == Lighting.NIGHT else "EO",
                                 "telemetry": f.telemetry.model_copy(update={"timestamp": ts})})
        p.ingest(f)
    return p


def rules(p):
    return sorted(a.rule_id for a in p.alerts.sorted_alerts())


def test_guard_standing_all_night_is_not_loitering():
    p = run_texts([(f"23:{m:02d}", "guard_post", "A security guard in a hi-vis vest is standing at the guard post.")
                   for m in range(0, 60, 5)])
    assert rules(p) == []


def test_guard_patrolling_storage_yard_is_not_intrusion():
    p = run_texts([("23:00", "storage_yard", "A security guard in a hi-vis vest is walking through the storage yard.")])
    assert rules(p) == []


def test_delivery_staff_by_day_ok_but_at_night_loitering():
    day = run_texts([(f"11:{m:02d}", "main_gate", "Two workers in orange uniforms are standing at the main gate.")
                     for m in range(0, 30, 5)])
    assert rules(day) == []
    night = run_texts([(f"23:{m:02d}", "main_gate", "A worker in an orange uniform is standing at the main gate.")
                       for m in range(0, 15, 5)])
    assert rules(night) == ["loitering"]


def test_brief_stop_at_night_is_not_loitering():
    p = run_texts([("23:00", "main_gate", "A person in a dark hoodie is standing at the main gate."),
                   ("23:03", "main_gate", "A person in a dark hoodie is standing at the main gate."),
                   ("23:05", "driveway", "A person in a dark hoodie walks up the driveway.")])
    assert rules(p) == []


def test_daytime_visitor_waits_long_at_gate_is_medium():
    p = run_texts([(f"14:{m:02d}", "main_gate", "A person in a white shirt is standing at the main gate.")
                   for m in range(0, 30, 5)])
    alert = p.alerts.sorted_alerts()[0]
    assert rules(p) == ["loitering"] and alert.severity == Severity.MEDIUM
    assert alert.created_at.strftime("%H:%M") == "14:20"


def test_animals_never_alert():
    p = run_texts([(f"02:{m:02d}", "storage_yard", "A dog trots across the storage yard.") for m in range(0, 30, 5)])
    assert rules(p) == []


def test_daytime_restricted_entry_is_high_not_critical():
    p = run_texts([("10:00", "storage_yard", "A person in a blue shirt is walking in the storage yard.")])
    a = p.alerts.sorted_alerts()[0]
    assert a.rule_id == "restricted_zone" and a.severity == Severity.HIGH


def test_fence_climb_outside_restricted_zone_is_suspicious_action():
    p = run_texts([("15:00", "lawn", "A person in a red jacket is climbing over the garden wall.")])
    assert rules(p) == ["suspicious_action"]


def test_vehicle_that_parks_on_property_is_not_casing():
    p = run_texts([("19:00", "main_gate", "A black SUV enters through the main gate."),
                   ("19:05", "parking_lot", "A black SUV is parked in the visitor parking lot."),
                   ("19:40", "main_gate", "The black SUV exits through the main gate."),
                   ("21:00", "main_gate", "A black SUV enters through the main gate."),
                   ("21:05", "parking_lot", "A black SUV is parked in the visitor parking lot.")])
    assert rules(p) == []


def test_two_drive_bys_raise_medium_casing():
    p = run_texts([("20:00", "street_front", "A grey hatchback drives slowly past the main gate."),
                   ("22:00", "street_front", "A grey hatchback drives slowly past the main gate.")])
    a = p.alerts.sorted_alerts()[0]
    assert a.rule_id == "repeat_vehicle" and a.severity == Severity.MEDIUM


def test_low_battery_alert_only_outside_return_to_dock():
    p = MonitoringPipeline(detector=SimulatedDetector())
    f = make_frame("Routine pass over the lawn.", "lawn", "12:00")
    p.ingest(f.model_copy(update={"telemetry": f.telemetry.model_copy(update={"battery_pct": 18})}))
    assert rules(p) == ["flight_safety"]
    p2 = MonitoringPipeline(detector=SimulatedDetector())
    p2.ingest(f.model_copy(update={"telemetry": f.telemetry.model_copy(
        update={"battery_pct": 18, "flight_mode": FlightMode.RTL})}))
    assert rules(p2) == []


def test_continuing_condition_updates_one_alert():
    p = run_texts([(f"01:{m:02d}", "main_gate", "A person in a dark hoodie is standing at the main gate.")
                   for m in range(0, 40, 5)])
    assert len(p.alerts.alerts) == 1
    a = p.alerts.sorted_alerts()[0]
    assert a.severity == Severity.CRITICAL and len(a.frame_ids) == 8
    assert len(a.history) == 2                     # raised high, escalated to critical once


def test_background_traffic_raises_no_alerts():
    frames = generate_background_frames(3000, datetime(2026, 12, 23, 7, 0), seed=11)
    p = run_session(frames, "simulated")
    assert p.alerts.alerts == {}, [a.title for a in p.alerts.sorted_alerts()][:5]


def test_thresholds_are_configurable():
    p = MonitoringPipeline(detector=CaptionDetector(), alerts=AlertEngine(night_loiter_min=20))
    base = run_texts([(f"23:{m:02d}", "main_gate", "A person in a dark hoodie is standing at the main gate.")
                      for m in range(0, 15, 5)])
    assert rules(base) == ["loitering"]
    for r in base.results:
        p.ingest(r.frame)
    assert rules(p) == []


def test_single_unfollowed_sightings_are_not_casing():
    """Seen entering three times, never looked at again: no evidence of aimlessness."""
    p = run_texts([(f"{h}:00", "main_gate", "A red hatchback enters through the main gate.") for h in (10, 12, 14)])
    assert rules(p) == []

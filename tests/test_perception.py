"""Phase 2 tests: perception (object detection) on simulated frames."""
from collections import Counter
from datetime import datetime

import pytest

from skysentinel.models import FlightMode, Frame, Lighting, ObjectCategory, Telemetry
from skysentinel.perception import CaptionDetector, SimulatedDetector, get_detector
from skysentinel.simulator import ZONES, build_scripted_session


@pytest.fixture(scope="module")
def session():
    return build_scripted_session(seed=42)


def make_frame(description: str, zone: str = "main_gate", hhmm: str = "12:00", frame_id: int = 1) -> Frame:
    """A hand-written frame, as a user would type it into the dashboard."""
    h, m = map(int, hhmm.split(":"))
    ts = datetime(2026, 12, 21, h, m)
    night = h < 6 or h >= 19
    return Frame(
        frame_id=frame_id, timestamp=ts, sortie_id="TEST", camera="IR" if night else "EO",
        lighting=Lighting.NIGHT if night else Lighting.DAY, zone_id=zone, description=description,
        telemetry=Telemetry(timestamp=ts, sortie_id="TEST", lat=ZONES[zone].lat, lon=ZONES[zone].lon,
                            altitude_m=40, speed_mps=0.5, heading_deg=0, battery_pct=80,
                            flight_mode=FlightMode.HOVER),
    )


# ---- simulated detector -------------------------------------------------------

def test_simulated_detector_finds_every_annotated_object(session):
    det = SimulatedDetector()
    for f in session.frames:
        assert len(det.detect(f)) == len(f.annotations)


def test_simulated_detector_hides_ground_truth_identity(session):
    d = SimulatedDetector().detect(session.frames[1])[0]
    assert "gt_track_id" not in d.model_dump()


def test_truck_logged_correctly(session):
    """'Truck logged correctly': make, model, colour, plate, action, zone and time."""
    d = SimulatedDetector().detect(session.frames[1])[0]
    assert (d.category, d.subtype, d.color, d.make, d.model) == (ObjectCategory.VEHICLE, "pickup_truck", "blue", "Ford", "F150")
    assert d.plate == "MH12 AB 4521"
    assert d.action == "entering" and d.zone_id == "main_gate"
    assert d.timestamp == datetime(2026, 12, 21, 9, 12)
    assert (d.lat, d.lon) == (ZONES["main_gate"].lat, ZONES["main_gate"].lon)
    assert d.label() == "blue Ford F150 pickup truck"


def test_night_lowers_confidence(session):
    by_id = {f.frame_id: f for f in session.frames}
    day = SimulatedDetector().detect(by_id[2])[0].confidence          # 09:12, EO
    night = SimulatedDetector().detect(by_id[30])[0].confidence       # 00:01, IR
    assert night < by_id[30].annotations[0].confidence
    assert day == by_id[2].annotations[0].confidence


def test_confidence_threshold_drops_weak_detections(session):
    assert SimulatedDetector(min_confidence=0.99).detect(session.frames[1]) == []


def test_get_detector_rejects_unknown_name():
    with pytest.raises(ValueError):
        get_detector("yolo-v99")


# ---- caption detector ------------------------------------------------------------

def test_caption_detector_agrees_with_ground_truth(session):
    """Category + subtype recall against simulated ground truth, measured honestly.
    The one known miss: frame 9's caption never mentions the parked box truck."""
    det = CaptionDetector()
    tp = fn = fp = 0
    for f in session.frames:
        gt = Counter((o.category, o.subtype) for o in f.annotations)
        got = Counter((d.category, d.subtype) for d in det.detect(f))
        tp += sum((gt & got).values())
        fn += sum((gt - got).values())
        fp += sum((got - gt).values())
    recall, precision = tp / (tp + fn), tp / (tp + fp)
    assert precision == 1.0
    assert recall >= 0.97, recall


def test_caption_reads_make_model_colour_plate():
    d = CaptionDetector().detect(make_frame("A blue Ford F150 pickup truck (plate MH12 AB 4521) is entering through the main gate."))
    assert len(d) == 1
    assert (d[0].color, d[0].make, d[0].model, d[0].subtype, d[0].plate, d[0].action) == \
        ("blue", "Ford", "F150", "pickup_truck", "MH12 AB 4521", "entering")


def test_caption_separates_person_and_vehicle_actions():
    d = CaptionDetector().detect(make_frame("A man in a grey jacket gets out of the blue Ford F150 and walks toward the garage door.", "garage"))
    person = next(x for x in d if x.category == ObjectCategory.PERSON)
    car = next(x for x in d if x.category == ObjectCategory.VEHICLE)
    assert person.action == "exiting_vehicle" and "grey jacket" in person.attributes
    assert car.action == "parked"          # 'gets out of' describes the man, not the truck


def test_caption_counts_groups():
    d = CaptionDetector().detect(make_frame("Two workers in orange uniforms are unloading boxes.", "loading_bay"))
    assert len(d) == 2 and all(x.action == "unloading" and "orange uniform" in x.attributes for x in d)


@pytest.mark.parametrize("text", [
    "Visitor parking lot is empty. Area quiet.",
    "Routine pass along the fence; no people in view.",
    "Strong gusts; no person visible near the guard post.",
    "Main gate closed; area clear.",
])
def test_caption_no_false_objects(text):
    assert CaptionDetector().detect(make_frame(text)) == []


def test_caption_reads_carried_items_and_climbing():
    d = CaptionDetector().detect(make_frame("A person in a dark hoodie is climbing the north fence carrying a large bag.", "north_fence", "00:16"))
    assert len(d) == 1
    assert d[0].action == "climbing" and {"dark hoodie", "large bag"} <= set(d[0].attributes)


def test_caption_handles_free_text_from_a_user():
    d = CaptionDetector().detect(make_frame("A silver SUV enters the main gate while a dog trots across the driveway."))
    kinds = {(x.category, x.subtype) for x in d}
    assert kinds == {(ObjectCategory.VEHICLE, "suv"), (ObjectCategory.ANIMAL, "dog")}

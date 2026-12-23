"""Phase 5 tests: the FastAPI backend (in-memory database, no network)."""
import pytest
from fastapi.testclient import TestClient

import skysentinel.service as service_module
from skysentinel.service import MonitoringService
from skysentinel.simulator import SCENARIO_GROUND_TRUTH as GT


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(service_module, "_service", MonitoringService("sqlite://"))
    from main import app
    with TestClient(app) as c:
        yield c


def test_health_says_simulated(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["data"] == "simulated"
    assert body["session_id"] == "SESSION-2026-12-21"


def test_summary(client):
    s = client.get("/api/summary").json()
    assert s["frames"] == GT["frame_count"] and s["alerts"] == 8 and s["incidents"] == 1
    assert s["is_simulated"] is True and s["detector"] == "simulated"


def test_search_frames_by_object_time_zone_text(client):
    assert client.get("/api/frames", params={"object": "truck"}).json()["total"] == GT["truck_frames"]
    after = client.get("/api/frames", params={"start": "2026-12-22T00:00:00"}).json()
    assert [f["frame_id"] for f in after["frames"]] == list(range(30, 44))
    gate = client.get("/api/frames", params={"zone": "main_gate", "category": "person"}).json()
    assert [f["frame_id"] for f in gate["frames"]] == [29, 30, 31, 32]
    assert client.get("/api/frames", params={"q": "hoodie gate"}).json()["total"] == 5


def test_frame_detail_and_404(client):
    f = client.get("/api/frames/2").json()
    assert f["detections"][0]["label"].startswith("blue Ford F150")
    r = client.get("/api/frames/999")
    assert r.status_code == 404 and "not found" in r.json()["error"]


def test_truck_events_endpoint(client):
    body = client.get("/api/objects/truck/events").json()
    assert len(body["frame_ids"]) == GT["truck_frames"] and len(body["tracks"]) == 2


def test_alerts_and_alert_frames(client):
    alerts = client.get("/api/alerts").json()
    assert len(alerts) == 8
    critical = client.get("/api/alerts", params={"min_severity": "critical"}).json()
    assert {a["rule_id"] for a in critical} == {"loitering", "restricted_zone", "suspected_theft"}
    theft = next(a for a in alerts if a["rule_id"] == "suspected_theft")
    detail = client.get(f"/api/alerts/{theft['alert_id']}").json()
    assert [f["frame_id"] for f in detail["frames"]] == [19, 33, 34, 35, 36, 37]
    assert client.get("/api/alerts/ALT-9999").status_code == 404


def test_tracks_events_telemetry_rules(client):
    tracks = client.get("/api/tracks", params={"category": "vehicle"}).json()
    assert len(tracks) == 3
    f150 = next(t for t in tracks if t["subtype"] == "pickup_truck")
    detail = client.get(f"/api/tracks/{f150['track_id']}").json()
    assert detail["entries"] == 2 and len(detail["frames"]) == GT["f150_sightings"]
    assert len(client.get("/api/events", params={"event_type": "vehicle_entry"}).json()) == 3
    assert len(client.get("/api/telemetry").json()) == GT["frame_count"]
    assert "loitering" in client.get("/api/rules").json()


def test_ingest_frame_raises_alert_in_real_time(client):
    """A user types frames; the second one at the gate after 5+ min raises loitering."""
    r1 = client.post("/api/frames", json={"description": "A person in a white shirt is standing at the main gate.",
                                          "zone_id": "main_gate", "timestamp": "2026-12-22T02:00:00"})
    assert r1.status_code == 201
    body = r1.json()
    assert body["frame"]["frame_id"] == GT["frame_count"] + 1
    assert body["detections"][0]["label"] == "person in white shirt" and body["alerts"] == []
    r2 = client.post("/api/frames", json={"description": "The person in the white shirt is still standing at the main gate.",
                                          "zone_id": "main_gate", "timestamp": "2026-12-22T02:06:00"})
    alerts = r2.json()["alerts"]
    assert len(alerts) == 1 and alerts[0]["rule_id"] == "loitering" and alerts[0]["change"] == "new"
    # and it is in the index straight away
    assert client.get(f"/api/frames/{GT['frame_count'] + 2}").json()["alert_ids"] == [alerts[0]["alert_id"]]
    assert client.get("/api/summary").json()["alerts"] == 9


def test_ingest_continues_existing_tracks(client):
    """A typed frame of the red sedan is matched to the sedan from the scripted day."""
    body = client.post("/api/frames", json={"description": "A red sedan drives slowly past the main gate.",
                                            "zone_id": "street_front", "timestamp": "2026-12-22T03:00:00"}).json()
    sedan = next(t for t in client.get("/api/tracks", params={"category": "vehicle"}).json() if t["subtype"] == "sedan")
    assert body["observations"][0]["track_id"] == sedan["track_id"]
    assert body["observations"][0]["match_basis"] == "appearance"


@pytest.mark.parametrize("payload,status,fragment", [
    ({"description": "hi there", "zone_id": "moon_base"}, 400, "unknown zone"),
    ({"description": "x", "zone_id": "main_gate"}, 422, None),
    ({"description": "A cat on the lawn.", "zone_id": "lawn", "timestamp": "2026-12-21T08:00:00"}, 400, "earlier"),
    ({"description": "A cat on the lawn.", "zone_id": "lawn", "battery_pct": 150}, 422, None),
    ({"description": "A cat on the lawn.", "zone_id": "lawn", "flight_mode": "BARREL_ROLL"}, 400, "flight_mode"),
])
def test_ingest_validation(client, payload, status, fragment):
    r = client.post("/api/frames", json=payload)
    assert r.status_code == status
    if fragment:
        assert fragment in r.json()["error"]


def test_bad_query_params(client):
    assert client.get("/api/alerts", params={"min_severity": "apocalyptic"}).status_code == 422
    assert client.get("/api/frames", params={"limit": 0}).status_code == 422
    r = client.get("/api/frames", params={"start": "2026-12-22T00:00:00", "end": "2026-12-21T00:00:00"})
    assert r.status_code == 400


def test_reset_with_caption_detector(client):
    s = client.post("/api/session/reset", json={"detector": "caption"}).json()
    assert s["detector"] == "caption" and s["alerts"] == 8
    assert client.post("/api/session/reset", json={"detector": "yolo"}).status_code == 400


def test_benchmark(client):
    b = client.post("/api/benchmark", params={"n_frames": 500}).json()
    assert b["frames"] == 500 and b["alerts"] == 0 and b["analysis_frames_per_s"] > 0
    assert client.post("/api/benchmark", params={"n_frames": 999999}).status_code == 422


def test_service_ingest_accepts_iso_string_timestamp():
    """The in-process dashboard client passes the time as an ISO string, like the HTTP API does."""
    from skysentinel.service import MonitoringService, ServiceError
    svc = MonitoringService(database_url="sqlite:///:memory:")
    r = svc.ingest_text_frame("A white van enters through the main gate.", "main_gate",
                              timestamp="2026-12-22T01:40:00")
    assert r["frame"]["timestamp"].startswith("2026-12-22T01:40") or str(r["frame"]["timestamp"]).startswith("2026-12-22 01:40")
    import pytest
    with pytest.raises(ServiceError):
        svc.ingest_text_frame("A cat on the lawn.", "lawn", timestamp="not a time")

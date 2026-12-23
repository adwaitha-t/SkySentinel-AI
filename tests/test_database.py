"""Phase 4 tests: database persistence and frame retrieval."""
import time
from datetime import datetime

import pytest

from skysentinel.database import FrameIndex, index_session
from skysentinel.models import Session
from skysentinel.perception import get_detector
from skysentinel.pipeline import MonitoringPipeline
from skysentinel.simulator import (
    SCENARIO_GROUND_TRUTH as GT,
    ZONES,
    build_scripted_session,
    generate_background_frames,
)


@pytest.fixture(scope="module")
def session():
    return build_scripted_session(seed=42)


@pytest.fixture(scope="module")
def indexed(session):
    idx = FrameIndex("sqlite://")
    pipe = index_session(session, idx)
    return idx, session.session_id, pipe


# ---- persistence ------------------------------------------------------------------

def test_every_frame_stored_with_telemetry(indexed, session):
    idx, sid, _ = indexed
    assert idx.stats(sid)["frames"] == GT["frame_count"]
    for f in session.frames:
        row = idx.get_frame(sid, f.frame_id)
        assert row["timestamp"] == f.timestamp and row["description"] == f.description
        assert row["altitude_m"] == f.telemetry.altitude_m and row["battery_pct"] == f.telemetry.battery_pct
        assert row["zone_id"] == f.zone_id and len(row["detections"]) == len(f.annotations)


def test_counts_match_pipeline(indexed):
    idx, sid, pipe = indexed
    s = idx.stats(sid)
    assert s["detections"] == len(pipe.intel.observations)
    assert s["events"] == len(pipe.intel.events)
    assert s["unique_objects"] == len(pipe.intel.tracks)
    assert s["alerts"] == len(pipe.alerts.alerts) == 8
    assert s["incidents"] == 1


def test_persists_to_disk_and_survives_reopen(tmp_path, session):
    url = f"sqlite:///{tmp_path / 'sub' / 'index.db'}"
    index_session(session, FrameIndex(url))
    reopened = FrameIndex(url)                 # a fresh process would do exactly this
    sid = reopened.latest_session_id()
    assert sid == session.session_id
    assert reopened.stats(sid)["frames"] == GT["frame_count"]
    assert [a["alert_id"] for a in reopened.alerts(sid)] == [f"ALT-{i:04d}" for i in range(1, 9)]
    assert (tmp_path / "sub" / "index.db").exists()


def test_reindexing_replaces_instead_of_duplicating(session):
    idx = FrameIndex("sqlite://")
    index_session(session, idx)
    index_session(session, idx)
    assert idx.stats(session.session_id)["frames"] == GT["frame_count"]
    assert idx.stats(session.session_id)["alerts"] == 8


def test_sessions_are_isolated(session):
    idx = FrameIndex("sqlite://")
    index_session(session, idx)
    bg = generate_background_frames(100, datetime(2026, 12, 23, 9), seed=2)
    other = Session(session_id="SESSION-BG", property_name="bg", started_at=bg[0].timestamp,
                    ended_at=bg[-1].timestamp, zones=list(ZONES.values()), frames=bg)
    index_session(other, idx)
    assert idx.stats(session.session_id)["frames"] == GT["frame_count"]
    assert idx.stats("SESSION-BG")["frames"] == 100 and idx.stats("SESSION-BG")["alerts"] == 0
    assert {s["session_id"] for s in idx.sessions()} == {session.session_id, "SESSION-BG"}


def test_live_mode_frame_queryable_as_soon_as_processed(session):
    """A frame and the alert it raises are in the index before the next frame arrives."""
    idx = FrameIndex("sqlite://")
    pipe = MonitoringPipeline(detector=get_detector("simulated"))
    idx.start_session(session, "simulated")
    pipe.sinks.append(idx.sink(session.session_id, pipe.intel, commit_every=1))
    for f in session.frames:
        result = pipe.ingest(f)
        assert idx.get_frame(session.session_id, f.frame_id) is not None
        for alert in result.new_alerts:
            stored = idx.get_alert(session.session_id, alert.alert_id)
            assert stored and stored["created_at"] == f.timestamp
        if f.frame_id == 30:      # 00:01: the loitering alert is already queryable
            assert [a["rule_id"] for a in idx.alerts(session.session_id, rule_id="loitering")] == ["loitering"]


def test_alert_escalation_persisted(indexed):
    idx, sid, _ = indexed
    loiter = idx.alerts(sid, rule_id="loitering")[0]
    assert loiter["severity"] == "critical" and len(loiter["history"]) == 2
    assert loiter["incident_id"] == "INC-001"


# ---- retrieval ---------------------------------------------------------------------

def test_all_truck_events(indexed):
    idx, sid, _ = indexed
    trucks = idx.object_events(sid, "truck")
    assert len(trucks["frame_ids"]) == GT["truck_frames"]
    assert {t["subtype"] for t in trucks["tracks"]} == {"pickup_truck", "box_truck"}
    types = [e["event_type"] for e in trucks["events"]]
    assert types.count("vehicle_entry") == 3 and types.count("vehicle_exit") == 2
    assert all(trucks["sightings"][i]["timestamp"] <= trucks["sightings"][i + 1]["timestamp"]
               for i in range(len(trucks["sightings"]) - 1))


def test_frames_for_alert(indexed):
    idx, sid, pipe = indexed
    for alert in pipe.alerts.sorted_alerts():
        frames = idx.frames_for_alert(sid, alert.alert_id)
        assert [f["frame_id"] for f in frames] == sorted(alert.frame_ids)
        assert all(alert.alert_id in f["alert_ids"] for f in frames)
    theft = next(a for a in pipe.alerts.sorted_alerts() if a.rule_id == "suspected_theft")
    assert [f["frame_id"] for f in idx.frames_for_alert(sid, theft.alert_id)] == [19, 33, 34, 35, 36, 37]


def test_search_by_object(indexed):
    idx, sid, _ = indexed
    assert idx.search_frames(sid, object="F150")["total"] == GT["f150_sightings"]
    assert idx.search_frames(sid, object="truck")["total"] == GT["truck_frames"]
    assert idx.search_frames(sid, object="cat")["total"] == 1
    assert idx.search_frames(sid, object="helicopter")["total"] == 0


def test_search_by_time_range(indexed):
    idx, sid, _ = indexed
    after_midnight = idx.search_frames(sid, start=datetime(2026, 12, 22, 0, 0))
    assert [f["frame_id"] for f in after_midnight["frames"]] == list(range(30, 44))
    window = idx.search_frames(sid, start=datetime(2026, 12, 21, 12, 0), end=datetime(2026, 12, 21, 12, 59))
    assert [f["frame_id"] for f in window["frames"]] == [11, 12, 13]


def test_search_by_location(indexed):
    idx, sid, _ = indexed
    assert [f["frame_id"] for f in idx.search_frames(sid, zone="storage_yard")["frames"]] == [34, 35, 39]
    people_at_gate = idx.search_frames(sid, zone="main_gate", category="person")
    assert [f["frame_id"] for f in people_at_gate["frames"]] == [29, 30, 31, 32]


def test_search_combines_filters_on_same_detection(indexed):
    idx, sid, _ = indexed
    red_sedan = [f["frame_id"] for f in idx.search_frames(sid, color="red", object="sedan")["frames"]]
    assert red_sedan == [19, 20, 23, 27, 28, 36, 37]
    assert idx.search_frames(sid, color="blue", object="sedan")["total"] == 0   # no mixing across objects


def test_search_by_activity_plate_and_alert(indexed):
    idx, sid, _ = indexed
    assert [f["frame_id"] for f in idx.search_frames(sid, action="climbing")["frames"]] == [33]
    assert [f["frame_id"] for f in idx.search_frames(sid, action="entering")["frames"]] == [2, 7, 16]
    assert idx.search_frames(sid, plate="mh12ab4521")["total"] == GT["f150_sightings"]
    flagged = {f["frame_id"] for f in idx.search_frames(sid, has_alert=True)["frames"]}
    assert {30, 33, 36, 40, 41} <= flagged and 2 not in flagged


def test_free_text_search(indexed):
    idx, sid, _ = indexed
    assert idx.fts_enabled
    assert [f["frame_id"] for f in idx.search_frames(sid, text_query="hoodie gate")["frames"]] == [29, 30, 31, 32, 36]
    assert idx.search_frames(sid, text_query="unload")["total"] == 2          # prefix match: unloading
    assert idx.search_frames(sid, text_query='"); DROP TABLE frames; --')["total"] == 0
    assert idx.stats(sid)["frames"] == GT["frame_count"]                       # still there


def test_free_text_fallback_without_fts(session):
    idx = FrameIndex("sqlite://")
    idx.fts_enabled = False
    index_session(session, idx)
    assert [f["frame_id"] for f in idx.search_frames(session.session_id, text_query="storage yard")["frames"]] == [34, 35, 39]


def test_pagination(indexed):
    idx, sid, _ = indexed
    p1 = idx.search_frames(sid, limit=10, offset=0)
    p2 = idx.search_frames(sid, limit=10, offset=10)
    assert p1["total"] == p2["total"] == GT["frame_count"]
    assert [f["frame_id"] for f in p1["frames"]] == list(range(1, 11))
    assert [f["frame_id"] for f in p2["frames"]] == list(range(11, 21))


def test_events_and_tracks_queries(indexed):
    idx, sid, _ = indexed
    entries = idx.events(sid, event_type="vehicle_entry")
    assert [e["timestamp"].strftime("%H:%M") for e in entries] == ["09:12", "10:30", "17:45"]
    f150 = [t for t in idx.tracks(sid, "vehicle") if t["subtype"] == "pickup_truck"][0]
    assert (f150["entries"], f150["exits"], f150["visits"]) == (2, 1, 2)
    assert len(idx.telemetry(sid)) == GT["frame_count"]


def test_time_queries_use_an_index(indexed):
    idx, _, _ = indexed
    from sqlalchemy import text
    with idx.engine.connect() as c:
        plan = " ".join(str(r) for r in c.execute(text(
            "EXPLAIN QUERY PLAN SELECT * FROM frames WHERE session_id='s' AND timestamp > '2026-12-22'")))
    assert "ix_frames_time" in plan


def test_bulk_index_and_query_speed(tmp_path):
    frames = generate_background_frames(10_000, datetime(2026, 12, 23, 7), seed=4)
    s = Session(session_id="BULK", property_name="bulk", started_at=frames[0].timestamp,
                ended_at=frames[-1].timestamp, zones=list(ZONES.values()), frames=frames)
    idx = FrameIndex(f"sqlite:///{tmp_path / 'bulk.db'}")
    t0 = time.perf_counter()
    index_session(s, idx, commit_every=500)
    write_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    res = idx.search_frames("BULK", object="van", start=datetime(2026, 12, 25), limit=50)
    query_ms = (time.perf_counter() - t0) * 1000
    assert idx.stats("BULK")["frames"] == 10_000 and res["total"] > 0
    assert write_s < 60 and query_ms < 500, (write_s, query_ms)

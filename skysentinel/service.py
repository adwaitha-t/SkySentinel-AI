"""Service layer: one object that owns the index and the live pipeline.

The FastAPI app (main.py) is a thin HTTP shell over this class, and the Streamlit
dashboard can call it directly (single-process deploy) or via HTTP. Both paths
run the same code.

On start the demo session is (re)built: the simulated day is deterministic, so the
in-memory state (tracks, open alerts) and the stored index always agree. Frames
added afterwards go through the same live pipeline and are indexed immediately.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta
from typing import Any, Optional

from .ai_assistant import SecurityAssistant
from .alert_engine import RULES
from .config import get_settings
from .database import FrameIndex
from .models import FlightMode, Frame, Lighting, Session, Telemetry
from .perception import CaptionDetector, get_detector
from .pipeline import FrameResult, MonitoringPipeline
from .simulator import ZONES, build_scripted_session, generate_background_frames, lighting_for


class ServiceError(Exception):
    """An error caused by the request (bad zone, out-of-order time ...)."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class MonitoringService:
    def __init__(self, database_url: Optional[str] = None, detector: str = "simulated", seed: Optional[int] = None):
        self.index = FrameIndex(database_url or get_settings().database_url)
        self._lock = threading.RLock()
        self._assistant: Optional[SecurityAssistant] = None
        self.reset(detector=detector, seed=seed)

    # ---- session lifecycle -------------------------------------------------------------

    def reset(self, detector: str = "simulated", seed: Optional[int] = None) -> dict:
        """Rebuild the demo session from the simulator and index it."""
        if detector not in ("simulated", "caption"):
            raise ServiceError(f"detector must be 'simulated' or 'caption', not {detector!r}")
        with self._lock:
            session = build_scripted_session(seed)
            pipe = MonitoringPipeline(detector=get_detector(detector))
            self.index.start_session(session, detector)
            sink = self.index.sink(session.session_id, pipe.intel, commit_every=len(session.frames))
            pipe.sinks.append(sink)
            t0 = time.perf_counter()
            pipe.run(session.frames)
            sink.flush()
            pipe.sinks[0] = self.index.sink(session.session_id, pipe.intel, commit_every=1)   # live mode from now
            self.session, self.pipe, self.detector_name = session, pipe, detector
            self.session_id = session.session_id
            self.built_in_ms = round((time.perf_counter() - t0) * 1000, 1)
            self._assistant = None          # rebuilt lazily against the new session
            return self.summary()

    # ---- read ----------------------------------------------------------------------------

    def summary(self) -> dict:
        stats = self.index.stats(self.session_id)
        lat = [r.latency_ms for r in self.pipe.results]
        return {
            **stats,
            "property_name": self.session.property_name,
            "detector": self.detector_name,
            "is_simulated": True,
            "avg_frame_latency_ms": round(sum(lat) / len(lat), 3) if lat else 0.0,
            "build_ms": self.built_in_ms,
            "gemini_enabled": get_settings().gemini_enabled,
            "assistant_mode": self.assistant.mode,
        }

    def frames(self, **filters) -> dict:
        return self.index.search_frames(self.session_id, **filters)

    def frame(self, frame_id: int) -> dict:
        f = self.index.get_frame(self.session_id, frame_id)
        if f is None:
            raise ServiceError(f"frame {frame_id} not found", 404)
        return f

    def object_events(self, obj: str) -> dict:
        return self.index.object_events(self.session_id, obj)

    def alerts(self, **filters) -> list[dict]:
        try:
            return self.index.alerts(self.session_id, **filters)
        except KeyError as exc:
            raise ServiceError(f"unknown severity {exc}; use low, medium, high or critical") from None

    def alert(self, alert_id: str) -> dict:
        a = self.index.get_alert(self.session_id, alert_id)
        if a is None:
            raise ServiceError(f"alert {alert_id} not found", 404)
        return {**a, "frames": self.index.frames_for_alert(self.session_id, alert_id)}

    def events(self, **filters) -> list[dict]:
        return self.index.events(self.session_id, **filters)

    def tracks(self, category: Optional[str] = None) -> list[dict]:
        return self.index.tracks(self.session_id, category)

    def track(self, track_id: str) -> dict:
        t = next((t for t in self.index.tracks(self.session_id) if t["track_id"] == track_id), None)
        if t is None:
            raise ServiceError(f"object {track_id} not found", 404)
        return {**t, "events": self.index.events(self.session_id, track_id=track_id),
                "frames": self.index.search_frames(self.session_id, track_id=track_id)["frames"]}

    def telemetry(self) -> list[dict]:
        return self.index.telemetry(self.session_id)

    def detections(self) -> list[dict]:
        return self.index.detections(self.session_id)

    def zones(self) -> list[dict]:
        return self.index.zones(self.session_id)

    @staticmethod
    def rules() -> dict:
        return RULES

    # ---- write: a new frame arrives ---------------------------------------------------

    def ingest_text_frame(self, description: str, zone_id: str, timestamp: Optional[datetime] = None,
                          altitude_m: float = 40.0, speed_mps: float = 0.5, battery_pct: float = 80.0,
                          wind_speed_mps: float = 3.0, flight_mode: str = "HOVER") -> dict:
        """Push a hand-written frame (caption + optional telemetry) through the live
        pipeline. Detections come from the caption detector."""
        description = (description or "").strip()
        if len(description) < 3:
            raise ServiceError("description must be at least 3 characters")
        if len(description) > 1000:
            raise ServiceError("description must be at most 1000 characters")
        if zone_id not in ZONES:
            raise ServiceError(f"unknown zone {zone_id!r}; choose from {sorted(ZONES)}")
        if isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp.strip()) if timestamp.strip() else None
            except ValueError:
                raise ServiceError(f"timestamp {timestamp!r} is not an ISO date-time (YYYY-MM-DDTHH:MM)") from None
        try:
            mode = FlightMode(flight_mode.upper())
        except ValueError:
            raise ServiceError(f"flight_mode must be one of {[m.value for m in FlightMode]}") from None
        with self._lock:
            last = self.pipe.intel.last_frame
            ts = timestamp or (last.timestamp + timedelta(minutes=1) if last else datetime.now().replace(microsecond=0))
            if last and ts < last.timestamp:
                raise ServiceError(f"timestamp {ts:%Y-%m-%d %H:%M} is earlier than the latest frame "
                                   f"({last.timestamp:%Y-%m-%d %H:%M}); frames must arrive in time order")
            zone = ZONES[zone_id]
            light = lighting_for(ts)
            try:
                frame = Frame(
                    frame_id=(last.frame_id + 1) if last else 1, timestamp=ts, sortie_id="MANUAL",
                    camera="IR" if light == Lighting.NIGHT else "EO", lighting=light, zone_id=zone_id,
                    description=description,
                    telemetry=Telemetry(timestamp=ts, sortie_id="MANUAL", lat=zone.lat, lon=zone.lon,
                                        altitude_m=altitude_m, speed_mps=speed_mps, heading_deg=0,
                                        battery_pct=battery_pct, flight_mode=mode, wind_speed_mps=wind_speed_mps),
                )
            except ValueError as exc:      # pydantic validation of telemetry ranges
                raise ServiceError(f"invalid frame: {exc}") from None
            result = self.pipe.ingest(frame, CaptionDetector().detect(frame))
            return self._result_dict(result)

    @staticmethod
    def _result_dict(r: FrameResult) -> dict:
        return {
            "frame": r.frame.model_dump(mode="json"),
            "detections": [{**d.model_dump(mode="json"), "label": d.label()} for d in r.detections],
            "observations": [{**o.model_dump(mode="json"), "log_line": o.log_line()} for o in r.observations],
            "events": [e.model_dump(mode="json") for e in r.events],
            "alerts": [{"change": c.kind, **c.alert.model_dump(mode="json")} for c in r.alert_changes],
            "latency_ms": round(r.latency_ms, 3),
        }

    # ---- AI assistant -------------------------------------------------------------------

    @property
    def assistant(self) -> SecurityAssistant:
        if self._assistant is None:
            self._assistant = SecurityAssistant(self.index, self.session_id)
        return self._assistant

    def ask(self, question: str, history: Optional[list[dict]] = None) -> dict:
        try:
            with self._lock:
                return self.assistant.ask(question, history)
        except ValueError as exc:
            raise ServiceError(str(exc)) from None

    def session_summary(self) -> dict:
        with self._lock:
            return self.assistant.summarize()

    # ---- scale demo ---------------------------------------------------------------------

    @staticmethod
    def benchmark(n_frames: int = 5000, seed: int = 7) -> dict:
        """Run n benign frames through a throw-away pipeline + in-memory index."""
        if not 1 <= n_frames <= 20_000:
            raise ServiceError("n_frames must be between 1 and 20000")
        frames = generate_background_frames(n_frames, datetime(2027, 1, 1, 7, 0), seed=seed)
        s = Session(session_id="BENCH", property_name="benchmark", started_at=frames[0].timestamp,
                    ended_at=frames[-1].timestamp, zones=list(ZONES.values()), frames=frames)
        idx = FrameIndex("sqlite://")
        pipe = MonitoringPipeline(detector=get_detector("simulated"))
        t0 = time.perf_counter()
        pipe.run(frames)
        analyse_s = time.perf_counter() - t0
        from .database import index_session
        t0 = time.perf_counter()
        index_session(s, idx, commit_every=500)
        index_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        hits = idx.search_frames("BENCH", object="van", limit=20)["total"]
        query_ms = (time.perf_counter() - t0) * 1000
        return {
            "frames": n_frames, "unique_objects": len(pipe.intel.tracks), "alerts": len(pipe.alerts.alerts),
            "analysis_frames_per_s": round(n_frames / analyse_s), "index_frames_per_s": round(n_frames / index_s),
            "sample_query_ms": round(query_ms, 1), "sample_query_hits": hits,
            "note": "Benign simulated traffic; zero alerts expected (false-positive check).",
        }


_service: Optional[MonitoringService] = None
_service_lock = threading.Lock()


def get_service() -> MonitoringService:
    """Process-wide service, created on first use."""
    global _service
    with _service_lock:
        if _service is None:
            _service = MonitoringService()
        return _service

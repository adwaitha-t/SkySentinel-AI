"""The monitoring pipeline: one call per incoming frame.

    frame -> perception (detections) -> intelligence (observations, events)
          -> alert engine (new / escalated alerts) -> sinks (database, live UI)

Sinks are plain callables that receive each `FrameResult`, so storage and
notification are attached without the analysis stages knowing about them.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from .alert_engine import AlertChange, AlertEngine
from .intelligence import IntelligenceEngine
from .models import Detection, Event, Frame, Observation
from .perception import Detector, get_detector


@dataclass
class FrameResult:
    frame: Frame
    detections: list[Detection]
    observations: list[Observation]
    events: list[Event]
    alert_changes: list[AlertChange]
    latency_ms: float = 0.0
    incidents: dict = field(default_factory=dict)   # alert_id -> incident_id, when alerts changed

    @property
    def new_alerts(self):
        return [c.alert for c in self.alert_changes if c.kind == "new"]


Sink = Callable[[FrameResult], None]


@dataclass
class MonitoringPipeline:
    detector: Detector = field(default_factory=lambda: get_detector("simulated"))
    intel: IntelligenceEngine = field(default_factory=IntelligenceEngine)
    alerts: AlertEngine = field(default_factory=AlertEngine)
    sinks: list[Sink] = field(default_factory=list)
    results: list[FrameResult] = field(default_factory=list)

    def ingest(self, frame: Frame, detections: Optional[list[Detection]] = None) -> FrameResult:
        t0 = time.perf_counter()
        dets = self.detector.detect(frame) if detections is None else detections
        observations, events = self.intel.process(frame, dets)
        changes = self.alerts.evaluate(frame, self.intel, observations, events)
        result = FrameResult(frame, dets, observations, events, changes,
                             latency_ms=(time.perf_counter() - t0) * 1000,
                             incidents=self.alerts.incident_map() if changes else {})
        self.results.append(result)
        for sink in self.sinks:
            sink(result)
        return result

    def run(self, frames: Iterable[Frame]) -> list[FrameResult]:
        return [self.ingest(f) for f in sorted(frames, key=lambda x: (x.timestamp, x.frame_id))]

    def summary(self) -> dict:
        alerts = self.alerts.sorted_alerts()
        by_sev: dict[str, int] = {}
        for a in alerts:
            by_sev[a.severity.value] = by_sev.get(a.severity.value, 0) + 1
        lat = [r.latency_ms for r in self.results]
        return {
            **self.intel.stats(),
            "detector": self.detector.name,
            "alerts": len(alerts),
            "alerts_by_severity": by_sev,
            "incidents": len({a.incident_id for a in alerts if a.incident_id}),
            "avg_frame_latency_ms": round(sum(lat) / len(lat), 3) if lat else 0.0,
        }


def run_session(frames: Iterable[Frame], detector: str = "simulated", sinks: Optional[list[Sink]] = None) -> MonitoringPipeline:
    p = MonitoringPipeline(detector=get_detector(detector), sinks=list(sinks or []))
    p.run(frames)
    return p

"""SkySentinel AI - FastAPI backend.

Run locally:   uvicorn main:app --reload
Docs:          http://localhost:8000/docs

All data is simulated (see skysentinel/simulator.py); responses say so in /health
and /api/summary.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from skysentinel import __version__
from skysentinel.config import get_settings
from skysentinel.service import ServiceError, get_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("skysentinel.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    svc = get_service()            # builds and indexes the demo session once at start-up
    log.info("Session %s ready: %s frames, %s alerts", svc.session_id,
             svc.summary()["frames"], svc.summary()["alerts"])
    yield


app = FastAPI(
    title="SkySentinel AI",
    version=__version__,
    description="Drone security analyst agent: frame indexing, temporal tracking, explainable alerts. "
                "Prototype running on simulated drone video captions and telemetry.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(ServiceError)
async def service_error_handler(_req: Request, exc: ServiceError):
    return JSONResponse(status_code=exc.status, content={"error": str(exc)})


@app.exception_handler(Exception)
async def unhandled_error_handler(req: Request, exc: Exception):
    log.exception("Unhandled error on %s %s", req.method, req.url.path)
    return JSONResponse(status_code=500, content={"error": "internal server error",
                                                  "detail": type(exc).__name__})


# ---- meta -------------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def root():
    return {"name": "SkySentinel AI", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    svc = get_service()
    return {"status": "ok", "version": __version__, "session_id": svc.session_id,
            "data": "simulated", "gemini_enabled": get_settings().gemini_enabled,
            "assistant_mode": svc.assistant.mode,
            "full_text_search": svc.index.fts_enabled}


# ---- session ----------------------------------------------------------------------------

class ResetRequest(BaseModel):
    detector: str = Field("simulated", description="'simulated' (structured) or 'caption' (parse text only)")
    seed: Optional[int] = Field(None, description="Telemetry noise seed; the story itself is fixed")


@app.get("/api/summary")
def summary():
    return get_service().summary()


@app.post("/api/session/reset")
def reset(req: ResetRequest):
    return get_service().reset(detector=req.detector, seed=req.seed)


@app.get("/api/zones")
def zones():
    return get_service().zones()


@app.get("/api/rules")
def rules():
    return get_service().rules()


# ---- frames & search --------------------------------------------------------------------

@app.get("/api/frames")
def search_frames(
    object: Optional[str] = Query(None, description="e.g. truck, F150, sedan, hoodie, cat"),
    category: Optional[str] = Query(None, pattern="^(person|vehicle|animal)$"),
    color: Optional[str] = None,
    zone: Optional[str] = Query(None, description="zone id, e.g. main_gate"),
    action: Optional[str] = Query(None, description="e.g. entering, exiting, standing, climbing"),
    plate: Optional[str] = None,
    track_id: Optional[str] = None,
    sortie: Optional[str] = None,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    q: Optional[str] = Query(None, description="free-text search over captions and detections"),
    has_alert: Optional[bool] = None,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    if start and end and start > end:
        raise ServiceError("start must be before end")
    return get_service().frames(object=object, category=category, color=color, zone=zone, action=action,
                                plate=plate, track_id=track_id, sortie=sortie, start=start, end=end,
                                text_query=q, has_alert=has_alert, limit=limit, offset=offset)


@app.get("/api/frames/{frame_id}")
def get_frame(frame_id: int):
    return get_service().frame(frame_id)


class FrameIn(BaseModel):
    description: str = Field(..., min_length=3, max_length=1000,
                             examples=["A person in a dark hoodie is standing at the main gate."])
    zone_id: str = Field(..., examples=["main_gate"])
    timestamp: Optional[datetime] = Field(None, description="Defaults to one minute after the latest frame")
    altitude_m: float = Field(40.0, ge=0, le=1000)
    speed_mps: float = Field(0.5, ge=0, le=40)
    battery_pct: float = Field(80.0, ge=0, le=100)
    wind_speed_mps: float = Field(3.0, ge=0, le=60)
    flight_mode: str = "HOVER"


@app.post("/api/frames", status_code=201)
def ingest_frame(frame: FrameIn):
    """Analyse a new frame in real time: detections, tracking, events and any alerts."""
    return get_service().ingest_text_frame(**frame.model_dump())


@app.get("/api/objects/{name}/events")
def object_events(name: str):
    """E.g. /api/objects/truck/events - 'show all truck events'."""
    return get_service().object_events(name)


# ---- tracks, events, alerts, telemetry ------------------------------------------------

@app.get("/api/tracks")
def tracks(category: Optional[str] = Query(None, pattern="^(person|vehicle|animal)$")):
    return get_service().tracks(category)


@app.get("/api/tracks/{track_id}")
def track(track_id: str):
    return get_service().track(track_id)


@app.get("/api/events")
def events(event_type: Optional[str] = None, track_id: Optional[str] = None,
           start: Optional[datetime] = None, end: Optional[datetime] = None,
           limit: int = Query(1000, ge=1, le=5000)):
    return get_service().events(event_type=event_type, track_id=track_id, start=start, end=end, limit=limit)


@app.get("/api/detections")
def detections():
    return get_service().detections()


@app.get("/api/alerts")
def alerts(min_severity: Optional[str] = Query(None, pattern="^(low|medium|high|critical)$"),
           rule_id: Optional[str] = None, incident_id: Optional[str] = None):
    return get_service().alerts(min_severity=min_severity, rule_id=rule_id, incident_id=incident_id)


@app.get("/api/alerts/{alert_id}")
def alert(alert_id: str):
    """The alert with every supporting frame."""
    return get_service().alert(alert_id)


@app.get("/api/telemetry")
def telemetry():
    return get_service().telemetry()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, examples=["Was anyone loitering near the gate?"])
    history: Optional[list[dict]] = Field(None, description="Earlier turns: [{role: user|assistant, content}]")


@app.post("/api/assistant/ask")
def ask(req: AskRequest):
    """Answer a question from stored observations only, with citations to frames and alerts."""
    return get_service().ask(req.question, req.history)


@app.get("/api/assistant/summary")
def session_summary():
    """One-sentence summary of the whole session, plus a grounded narrative."""
    return get_service().session_summary()


@app.post("/api/benchmark")
def benchmark(n_frames: int = Query(5000, ge=1, le=20000)):
    """Throughput check on benign simulated traffic (also a false-positive check)."""
    return get_service().benchmark(n_frames)

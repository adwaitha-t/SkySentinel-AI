"""How the dashboard reaches the agent.

* `LocalClient` calls the service in the same process: one deployable unit
  (Streamlit Cloud), no network hop.
* `HttpClient` calls the FastAPI backend (API_BASE_URL set): the dashboard and API
  deploy separately (e.g. both on Render).

Both expose the same methods and return plain JSON-style dicts, so the dashboard
code does not know which one it has.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional, Protocol

import requests


class ClientError(Exception):
    pass


class AgentClient(Protocol):
    mode: str
    def summary(self) -> dict: ...
    def frames(self, **filters) -> dict: ...
    def frame(self, frame_id: int) -> dict: ...
    def object_events(self, name: str) -> dict: ...
    def alerts(self, **filters) -> list[dict]: ...
    def alert(self, alert_id: str) -> dict: ...
    def events(self, **filters) -> list[dict]: ...
    def tracks(self, category: Optional[str] = None) -> list[dict]: ...
    def track(self, track_id: str) -> dict: ...
    def telemetry(self) -> list[dict]: ...
    def detections(self) -> list[dict]: ...
    def zones(self) -> list[dict]: ...
    def rules(self) -> dict: ...
    def ingest(self, **frame) -> dict: ...
    def ask(self, question: str, history: Optional[list[dict]] = None) -> dict: ...
    def session_summary(self) -> dict: ...
    def reset(self, detector: str = "simulated") -> dict: ...
    def benchmark(self, n_frames: int) -> dict: ...


def _jsonable(value: Any) -> Any:
    """Make in-process results look like HTTP results (ISO strings for datetimes)."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


class LocalClient:
    mode = "in-process"

    def __init__(self, service=None):
        from .service import get_service
        self.svc = service or get_service()

    def _call(self, fn, *a, **kw):
        from .service import ServiceError
        try:
            return _jsonable(fn(*a, **kw))
        except ServiceError as exc:
            raise ClientError(str(exc)) from exc

    def summary(self): return self._call(self.svc.summary)
    def frames(self, **f):
        if "q" in f:
            f["text_query"] = f.pop("q")
        return self._call(self.svc.frames, **f)
    def frame(self, frame_id): return self._call(self.svc.frame, frame_id)
    def object_events(self, name): return self._call(self.svc.object_events, name)
    def alerts(self, **f): return self._call(self.svc.alerts, **f)
    def alert(self, alert_id): return self._call(self.svc.alert, alert_id)
    def events(self, **f): return self._call(self.svc.events, **f)
    def tracks(self, category=None): return self._call(self.svc.tracks, category)
    def track(self, track_id): return self._call(self.svc.track, track_id)
    def telemetry(self): return self._call(self.svc.telemetry)
    def detections(self): return self._call(self.svc.detections)
    def zones(self): return self._call(self.svc.zones)
    def rules(self): return self._call(self.svc.rules)
    def ingest(self, **frame): return self._call(self.svc.ingest_text_frame, **frame)
    def ask(self, question, history=None): return self._call(self.svc.ask, question, history)
    def session_summary(self): return self._call(self.svc.session_summary)
    def reset(self, detector="simulated"): return self._call(self.svc.reset, detector=detector)
    def benchmark(self, n_frames): return self._call(self.svc.benchmark, n_frames)


class HttpClient:
    mode = "http"

    def __init__(self, base_url: str, timeout: float = 60.0):
        base_url = base_url.strip().rstrip("/")
        if "://" not in base_url:                 # "my-api.onrender.com" -> https://...
            base_url = "https://" + base_url
        self.base = base_url
        self.timeout = timeout
        self.http = requests.Session()

    def _req(self, method: str, path: str, **kw):
        try:
            r = self.http.request(method, f"{self.base}{path}", timeout=self.timeout, **kw)
        except requests.RequestException as exc:
            raise ClientError(f"Cannot reach the API at {self.base}: {type(exc).__name__}") from exc
        if r.status_code >= 400:
            try:
                body = r.json()
                msg = body.get("error") or body.get("detail") or r.text
            except ValueError:
                msg = r.text
            raise ClientError(f"API error {r.status_code}: {msg}")
        return r.json()

    @staticmethod
    def _params(f: dict) -> dict:
        return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in f.items() if v not in (None, "")}

    def summary(self): return self._req("GET", "/api/summary")
    def frames(self, **f):
        if "text_query" in f:
            f["q"] = f.pop("text_query")
        return self._req("GET", "/api/frames", params=self._params(f))
    def frame(self, frame_id): return self._req("GET", f"/api/frames/{frame_id}")
    def object_events(self, name): return self._req("GET", f"/api/objects/{requests.utils.quote(name)}/events")
    def alerts(self, **f): return self._req("GET", "/api/alerts", params=self._params(f))
    def alert(self, alert_id): return self._req("GET", f"/api/alerts/{alert_id}")
    def events(self, **f): return self._req("GET", "/api/events", params=self._params(f))
    def tracks(self, category=None): return self._req("GET", "/api/tracks", params=self._params({"category": category}))
    def track(self, track_id): return self._req("GET", f"/api/tracks/{track_id}")
    def telemetry(self): return self._req("GET", "/api/telemetry")
    def detections(self): return self._req("GET", "/api/detections")
    def zones(self): return self._req("GET", "/api/zones")
    def rules(self): return self._req("GET", "/api/rules")
    def ingest(self, **frame): return self._req("POST", "/api/frames", json=self._params(frame))
    def ask(self, question, history=None):
        return self._req("POST", "/api/assistant/ask", json={"question": question, "history": history})
    def session_summary(self): return self._req("GET", "/api/assistant/summary")
    def reset(self, detector="simulated"): return self._req("POST", "/api/session/reset", json={"detector": detector})
    def benchmark(self, n_frames): return self._req("POST", "/api/benchmark", params={"n_frames": n_frames})


def make_client(api_base_url: Optional[str] = None):
    from .config import get_settings
    url = api_base_url if api_base_url is not None else get_settings().api_base_url
    return HttpClient(url) if url else LocalClient()

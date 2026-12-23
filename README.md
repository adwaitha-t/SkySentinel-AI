# SkySentinel AI — Drone Security Analyst Agent

A prototype agent that watches a property through a docked drone. It reads the drone's
telemetry and frames as they arrive, recognises objects and activity, remembers them across
the whole day, raises alerts straight away, indexes every frame so it can be searched, and
answers questions about what it saw.

> **All data is simulated.** There is no real video. Each frame is a text caption (what a
> vision model would report) plus telemetry, produced by a scripted, seeded simulator. No
> result in this project is a real computer-vision result, and the dashboard says so on
> every page.

| | |
|---|---|
| Dashboard | `streamlit run dashboard.py` — <http://localhost:8501> |
| API | `uvicorn main:app` — <http://localhost:8000/docs> |
| Tests | `pytest` — 211 tests |
| Docs | [Architecture](docs/ARCHITECTURE.md) · [Feature spec](docs/FEATURE_SPEC.md) · [Testing report](docs/TESTING_REPORT.md) · [Report](docs/REPORT.md) · [Video script](docs/VIDEO_SCRIPT.md) |

![Architecture](docs/architecture.svg)

## What it does

* **Logs with context** — `Blue Ford F150 pickup truck (MH12 AB 4521) parked at garage, 12:00.`
* **Remembers across frames** — re-identifies the same vehicle by plate, then by look when the
  plate can't be read at night; counts visits, entries and exits ("the blue F150 entered
  twice"); measures how long people stay; links a person to the car they got out of.
* **Raises alerts immediately** — `Person in dark hoodie loitering at main gate, 00:01`
  (critical, frames F29–F32, recommendation: dispatch the guard, floodlights on…). Seven rules:
  loitering, restricted zone, suspicious action, repeat vehicle, suspected theft, unusual
  altitude, flight safety. Related alerts are grouped into one incident.
* **Doesn't cry wolf** — the guard staying at the guard post, workers unloading and the
  gardener are not flagged, and the reason is shown. 0 alerts on 50,000 frames of benign
  simulated traffic.
* **Frame-by-frame index** — SQLite with full-text search. Query by time, object, colour,
  zone, activity, plate or free text: "show all truck events" → 12 frames.
* **Answers questions, grounded** — "How many times did the blue F150 appear?",
  "What happened after midnight?". Every answer cites frames `[F12]` and alerts. Gemini
  writes the wording when a key is set; any answer citing something that wasn't retrieved is
  thrown away. Without a key a rule-based writer answers from the same facts.
* **One-sentence session summary**, live frame replay, a form to type in your own frame and
  watch it go through the pipeline, and a scale benchmark.

## Quick start (local)

Requires Python 3.11.

```bash
python3.11 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env
```

(optional) put a Gemini key in `.env` as `GEMINI_API_KEY=...`. Without one the assistant runs in rule-based mode.

```bash
streamlit run dashboard.py
```

The dashboard builds the simulated session at start-up (~50 ms) and runs the agent
in-process. To run the API as well:

```bash
uvicorn main:app --port 8000
```

To make the dashboard a pure client of that API, set `API_BASE_URL=http://localhost:8000`
before starting Streamlit.

Run the tests:

```bash
pytest
```

## Configuration

All credentials and settings come from environment variables (or `.env` locally,
Streamlit secrets on Streamlit Cloud). Nothing secret is in the repository.

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(empty)* | Optional. Enables Gemini for the assistant's wording. Empty → rule-based. |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name. |
| `DATABASE_URL` | `sqlite:///./data/skysentinel.db` | Where the frame index lives. |
| `API_BASE_URL` | *(empty)* | Dashboard only. Empty → run the agent in-process; set → call this FastAPI URL (`https://` is added if missing). |
| `SIM_SEED` | `42` | Seed for the simulated background traffic. |

## Deployment

The index is rebuilt from the simulated session every time a service starts, so an
ephemeral disk is fine. Frames typed in through "Add a Frame" last until the service restarts.

### Render (dashboard + API, from the Blueprint)

1. Push this folder to a GitHub repository (the `.gitignore` keeps `.env`, the database and
   the assignment brief out).
2. In Render: **New → Blueprint**, pick the repository. Render reads [`render.yaml`](render.yaml)
   and creates two free web services:
   * `skysentinel-dashboard` — the Streamlit app (`streamlit run dashboard.py --server.port $PORT --server.address 0.0.0.0`), health check `/_stcore/health`.
   * `skysentinel-api` — FastAPI (`uvicorn main:app --host 0.0.0.0 --port $PORT`), health check `/health`, docs at `/docs`.
3. When asked for `GEMINI_API_KEY`, paste a key or leave it blank for rule-based mode.
4. Open the dashboard URL. The first request after an idle period takes ~1 minute on the
   free plan while the service wakes up.

The dashboard runs the agent in-process by default, so it never waits on the API's cold
start. To make it call the API instead, set `API_BASE_URL` on the dashboard service to the
API's URL (e.g. `skysentinel-api.onrender.com`).

Without the Blueprint: create a **Web Service**, runtime Python, build command
`pip install -r requirements.txt`, and use one of the start commands above. Set
`PYTHON_VERSION=3.11.9`.

### Streamlit Community Cloud (dashboard only)

1. Push to GitHub.
2. <https://share.streamlit.io> → **Create app** → pick the repository, branch, and main
   file `dashboard.py`. Under **Advanced settings** choose Python 3.11.
3. Under **Advanced settings → Secrets** paste (see [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example)):

   ```toml
   GEMINI_API_KEY = "your-key"
   ```

   or leave it empty for rule-based mode. The dashboard copies top-level secrets into
   environment variables at start-up, so the agent reads them the same way everywhere.
4. Deploy. The agent runs in-process; no separate API is needed.

### Checked before shipping

The deployment was rehearsed locally: a fresh virtualenv installed from `requirements.txt`,
the exact Render start commands bound to `$PORT`, `/health` and `/docs` answered, and the
whole dashboard test suite passed with the dashboard in HTTP mode against that API. The
actual Render / Streamlit Cloud deploys need your accounts.

## Project layout

```
dashboard.py              Streamlit dashboard (10 pages)
main.py                   FastAPI app
skysentinel/
  models.py               shared pydantic models: Frame, Telemetry, Detection, Alert, ...
  simulator.py            property, zones, scripted day, background traffic generator
  perception.py           Detector protocol: SimulatedDetector, CaptionDetector
  intelligence.py         tracking, re-identification, visits, dwell, links
  alert_engine.py         7 alert rules, escalation, incidents
  pipeline.py             per-frame pipeline with sinks
  database.py             SQLite frame index (SQLAlchemy, FTS5)
  ai_assistant.py         retrieve → write → check assistant, Gemini + rule-based
  service.py              one service object used by the API and the dashboard
  client.py               in-process or HTTP client for the dashboard
  config.py               settings from environment variables
tests/                    211 pytest tests
docs/                     architecture, feature spec, testing report, report, video script
render.yaml, Procfile     deployment
```

## Limits (honest list)

* Detections come from captions, not pixels. The `Detector` interface is where a real model
  (a VLM or YOLO + attribute classifiers) would plug in; nothing here measures real
  detection accuracy.
* Roles ("security guard") are inferred from clothing, which can be spoofed. A real
  deployment needs an access roster.
* One property, one drone, one SQLite file. See the scaling section of the
  [report](docs/REPORT.md) for what changes at fleet scale.
* The live Gemini path is covered by tests with a stubbed model; it has not been exercised
  against the real Gemini API in this environment.

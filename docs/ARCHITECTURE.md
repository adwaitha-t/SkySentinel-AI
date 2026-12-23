# Architecture

![SkySentinel AI architecture](architecture.svg)

## Design in one paragraph

Every frame goes through the same four steps **as it arrives**: perception turns pixels (here,
a caption) into detections; intelligence decides which real-world object each detection is
and updates that object's history; the alert engine checks the rules against that history;
and the index commits the frame, its detections, events and any alert changes. Because the
pipeline keeps state between frames, "the red sedan is back for the third time" is a
conclusion reached at frame 27, not something found later by a batch job. The assistant and
the dashboard only ever *read* what the pipeline wrote, so an answer can always point at the
frames behind it.

## Components

| Stage | Module | Input → output | Key decisions |
|---|---|---|---|
| Feed | `simulator.py` | → `Frame` (caption + `Telemetry`) | A scripted, seeded day at a fictional property (11 zones, 9 sorties, 43 frames) with a known answer key (`SCENARIO_GROUND_TRUTH`), plus a benign background-traffic generator for scale and false-positive tests. EO camera by day, IR at night. Telemetry validation rejects impossible values; operationally odd values (134 m) are kept so the alert engine can flag them. |
| Perception | `perception.py` | `Frame` → `[Detection]` | A `Detector` protocol with two implementations. `SimulatedDetector` reads the scripted objects but strips their ground-truth identity (so tracking is honest) and lowers confidence at night. `CaptionDetector` parses free text — the same thing a VLM's caption would give — so users can type their own frames. Both produce identical tracks and alerts on the scripted day. |
| Intelligence | `intelligence.py` | `[Detection]` → `[Observation]`, `[Event]`, tracks | Re-identification in order of strength: plate → appearance (colour, make, model, clothing) → spatial/temporal continuity. One-to-one assignment per frame so two people in the same uniform stay two tracks. **"Not seen" is not "left"**: a parked car the drone didn't look at for hours is still the same visit. Visits, entries/exits, dwell segments, zone paths, person↔vehicle links, roles inferred from attire. Only tracks active in the last 24 h are matched (plus a plate index), which keeps matching cost flat as history grows. |
| Alerts | `alert_engine.py` | observations + tracks + telemetry → `[AlertChange]` | Seven rules (below). Each alert carries severity, description, recommendation, evidence lines, supporting frame IDs, confidence and a history of changes. Alerts are de-duplicated by key and **escalate** (loitering: high at 5 min → critical at 15 min). Alerts sharing or linked by tracks are grouped into an incident (union-find). Benign roles (guard, delivery staff, grounds staff) are exempt where it makes sense. |
| Index | `database.py` | `FrameResult` → SQLite | Tables: `sessions, zones, frames, detections, tracks, events, alerts, alert_frames`. B-tree indexes on time, zone, category, subtype, colour, plate, track. FTS5 virtual table over captions (falls back to `LIKE` if FTS5 is missing). WAL mode. Live mode commits each frame so it is queryable immediately; bulk mode batches commits. |
| Service | `service.py` | — | One `MonitoringService` used by both the API and the dashboard: rebuilds the demo session at start-up, accepts typed frames into the live pipeline, runs the benchmark. |
| API | `main.py` | HTTP | FastAPI over the service. Validation errors are 400/422 with a readable message; unknown IDs are 404; unexpected errors are logged and returned as 500 JSON. |
| Assistant | `ai_assistant.py` | question → answer + citations | See below. |
| Dashboard | `dashboard.py`, `client.py` | — | Streamlit. Uses the agent in-process (single deploy) or over HTTP (`API_BASE_URL`). |

### Alert rules

| Rule | Fires when | Severity |
|---|---|---|
| `loitering` | A person without an on-duty role stays in one place ≥5 min at night (≥20 min at a perimeter point by day) | medium by day; high at night; critical from 15 min at night |
| `restricted_zone` | A person or vehicle inside the north fence or storage yard (guards exempt) | high; critical at night, or if they climbed in, tampered or carried something |
| `suspicious_action` | Climbing or tampering outside a restricted zone | high |
| `repeat_vehicle` | A vehicle makes ≥2 *aimless* visits in 24 h (circling, waiting outside, leaving without parking). A visit with no evidence either way does not count | medium; high from the 3rd |
| `suspected_theft` | A person who was in a restricted zone gets into a vehicle; updated when the vehicle leaves | high; critical if carrying something |
| `unusual_altitude` | Above the 120 m ceiling, or below 20 m while patrolling | high / medium |
| `flight_safety` | Wind above 12 m/s, battery below 25% outside return-to-dock, fewer than 8 GPS satellites, or link signal below 40% | medium |

### The assistant: retrieve → write → check

1. **Route and retrieve.** The question is parsed for objects (colour, make, plate,
   clothing, role), zones, times ("after midnight" is mapped onto the session's own dates)
   and intent (count, loitering, path, suspicious, telemetry…). The matching facts are pulled
   from the index into a *fact pack*; each fact carries the frame and alert IDs behind it.
   Counts and the headline answer are computed in code, not by the model.
2. **Write.** If a Gemini key is set, Gemini rewrites the fact pack into an answer, with a
   system prompt that forbids anything not in the facts and requires `[F#]` citations.
3. **Check.** Every frame/alert ID the answer cites must be in the fact pack. If any isn't,
   the Gemini answer is discarded and the rule-based answer is used, with a warning.
4. **Fallback.** Without a key, on any API error, or when nothing was found (Gemini is not
   called at all then: "There is no record of a helicopter in this session"), the rule-based
   writer answers from the same facts.

## Data flow for one frame (live)

```
Frame arrives ─► detector.detect(frame)            ~µs
              ─► intelligence.process(frame, dets)  re-ID, visits, dwell, links, events
              ─► alert_engine.evaluate(...)          new / updated alerts, incident ids
              ─► index sink: insert frame, detections, events, upsert tracks + alerts, COMMIT
              ─► frame is now searchable; dashboard and assistant see it on the next read
```

Measured on the demo session: ~0.07 ms per frame for detect → track → alert; the whole
43-frame session including indexing builds in ~43 ms.

## Scaling: what holds and what changes

Measured on an Apple-silicon laptop, Python 3.11, benign simulated traffic
(`POST /api/benchmark`, also on the dashboard's "Add a Frame" page):

| Frames | Objects | Analysis (frames/s) | Indexing (frames/s) | Sample query | False alerts |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 31 | 45,952 | 2,256 | 4.9 ms | 0 |
| 5,000 | 105 | 35,201 | 2,204 | 7.9 ms | 0 |
| 20,000 | 435 | 30,191 | 1,613 | 28.4 ms | 0 |

* **Analysis is not the bottleneck.** One drone at 1 frame/s is ~86k frames/day; the
  pipeline handles that in ~3 s. The 24 h active-track window is what keeps it flat: before
  it, matching every frame against every track ever seen dropped throughput from ~47k to
  ~10k frames/s.
* **Indexing is.** SQLite with one commit per frame writes ~2k frames/s. For a fleet:
  Postgres (+ pgvector for embedding search) or a time-series store, partitioned by
  property and day, with writes batched per second.
* **Perception is the real cost** once it is a model, not a parser: a VLM at a few frames
  per second per GPU. The fix is to only send frames worth looking at (motion, change
  detection, a cheap detector first) and to run perception at the dock or edge.
* **Fleet shape.** Each property's pipeline is independent (its own tracks and rules), so it
  shards by property: a queue (Kafka / NATS) per site → stateless perception workers →
  one stateful intelligence+alert worker per property → shared store. Alerts go out
  through webhooks / push, not polling.
* **Assistant at scale.** Retrieval stays in the database (filters + full-text, later
  vectors); the LLM only ever sees a small fact pack, so its cost does not grow with history.

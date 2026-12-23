# Feature spec — SkySentinel AI

## The problem for a property owner

A docked drone can patrol a site every hour, but someone still has to watch the footage.
Nobody watches it all. Incidents are noticed the next morning, if at all, and finding "the
clip where the red car came back" means scrubbing through hours of video. Generic motion
alerts make it worse: the guard on patrol, the delivery van and the gardener all trigger
them, so people learn to ignore alerts.

## Value

SkySentinel AI is an analyst that watches every frame, remembers the whole day, and only
speaks up when something matters.

* **Know straight away, with a next step.** "Person loitering at main gate, 00:01 — dispatch
  the guard, switch on floodlights." Alerts arrive on the frame that triggers them, with the
  frames behind them and a recommended action.
* **Connect the dots a single frame can't.** A red sedan drives past three times in the
  evening, a person gets out, lingers at the gate, climbs the fence, leaves with something
  and drives off in the same car. That is one incident with five linked alerts, not five
  unrelated motion events.
* **Fewer false alarms.** Known routines (a guard at the guard post, a delivery being
  unloaded, the gardener) are recognised and not flagged, and the dashboard says why.
* **Find anything in seconds.** "Show all truck events", "what happened after midnight",
  "frames for alert ALT-0005". Searchable by object, time, place, plate and free text, or by
  asking in plain English.

## Key requirements

1. **Real-time and stateful.** Each frame is processed when it arrives, and the
   conclusions depend on everything seen before (re-identification, visit counts, dwell
   time). *Acceptance:* the loitering alert is raised on the frame at 00:01, not in a later
   batch; the blue F150 is counted as entering twice, even though it was out of view for
   hours while parked.
2. **Every alert and answer is explainable and traceable to frames.** Alerts carry
   severity, evidence, supporting frame IDs and a recommendation. Assistant answers cite
   frames and alerts, and an LLM answer that cites anything it wasn't given is rejected.
   *Acceptance:* every alert lists ≥1 supporting frame; asking about something that never
   happened returns "no record", not an invented event.
3. **Low false-alarm rate on normal activity.** *Acceptance:* zero alerts for the scripted
   benign actors, and zero alerts on large volumes of simulated benign traffic.

## Feature list (as built)

| Area | Feature |
|---|---|
| Ingest | Simulated drone feed: 43 frames over 9 sorties, timestamps, GPS, altitude, speed, heading, battery, wind, EO/IR camera. Benign traffic generator for scale. Type-your-own frame. |
| Perception | Pluggable detector interface; structured detector and free-text caption parser (objects, colour, make/model, plate, clothing, carried items, actions). |
| Context | Re-identification (plate → appearance → continuity), visits with entry/exit, dwell time, routes, person↔vehicle links, role inference. |
| Alerts | 7 rules: loitering, restricted zone, suspicious action, repeat vehicle, suspected theft, unusual altitude, flight safety. Severity, escalation, recommendations, incident grouping. |
| Index | SQLite frame-by-frame index with full-text search; queries by object, time, zone, colour, activity, plate, alert. |
| Assistant | Grounded Q&A with citations; Gemini optional, rule-based fallback; one-sentence session summary; follow-up questions. |
| Dashboard | Overview with map, live monitor with replay, alert cards, timeline, detection log, tracked objects, telemetry charts, frame search, AI chat, add-a-frame, scale benchmark. |
| API | REST API with OpenAPI docs for integration. |

## Out of scope for the prototype

Real video and a trained vision model; multiple drones or properties; user accounts and
access control; sending alerts out (SMS, push, VMS); an access roster to replace role
inference from clothing.

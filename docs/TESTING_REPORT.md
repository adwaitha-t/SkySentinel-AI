# Testing report

**Result: 211 tests, 211 passing** (`pytest`, ~13 s, Python 3.11.9, macOS arm64,
22 Dec 2026).

All tests run against **simulated data**. They check that the agent reasons correctly over
the frames it is given. They do not, and cannot, measure real-world detection accuracy:
there are no real images in this project.

## How the scenario makes testing possible

The simulator plays out a scripted day at a fictional property with a known answer key
(`SCENARIO_GROUND_TRUTH`): how many times the blue F150 entered (2) and exited (1), how many
frames show a truck (12), when the person at the gate started loitering (23:56) and when that
became an alert (00:01), which zones were intruded, which frames have altitude problems
(F40, F41), and which actors stay a long time *without* being suspicious (guard, two
delivery workers, gardener). Most tests compare the agent's output with this key, so a
test can fail for a wrong answer, not only for a crash.

## Coverage by area

| File | Tests | What it checks |
|---|---:|---|
| `test_simulator.py` | 32 | ≥30 frames; IDs and timestamps strictly increase across midnight; full telemetry on every frame; positions near their zone; battery drains within a sortie; IR at night; seeded runs are identical; corrupt telemetry is rejected (8 cases) while operationally odd values are accepted; background traffic is benign, daytime-only and scales. |
| `test_perception.py` | 16 | Every annotated object found; ground-truth identity hidden from the detector; **truck logged correctly**; night lowers confidence; confidence threshold; caption detector vs. ground truth; make/model/colour/plate read from text; person vs. vehicle actions; groups ("two workers"); no false objects from "guard post", "visitor parking" etc.; free text typed by a user. |
| `test_intelligence.py` | 34 | 10 unique objects; **blue F150 entered twice**; a parked car unseen for hours did not leave; red sedan re-identified at night without its plate; two workers in the same uniform stay two tracks; different plates / clothing are different objects; person dwell at the gate; intruder path and link to the sedan; owner linked to the F150; guard role inferred; log-line format; every event cites frames; out-of-order frames rejected; scales to thousands of frames; plate recognised after track memory expires. |
| `test_alert_engine.py` | 45 | Exactly the expected 8 alerts; each raised on the right frame with the right severity; **loitering alert raised at midnight (00:01)**; every alert has evidence, frames and a recommendation; security alerts form one incident; theft alert recalls a plate read hours earlier; **no alert for benign actors**; take-off/landing legs are not altitude alerts; a guard standing all night is not loitering; plus rule-level cases. |
| `test_database.py` | 20 | Every frame stored with telemetry; counts match the pipeline; **persists to disk and survives reopening**; re-indexing replaces rather than duplicates; sessions isolated; a live frame is queryable as soon as it is processed; alert escalation persisted; **all truck events**; **frames for an alert**; search by object, time range, location, combined filters on the same detection, activity, plate, alert; full-text search with and without FTS5; pagination; time queries use an index (query plan checked); bulk index and query speed. |
| `test_api.py` | 18 | Health says "simulated"; summary; search; frame detail and 404; truck events endpoint; alerts and their frames; tracks/events/telemetry/rules; **a typed frame raises an alert in real time**; typed frames continue existing tracks; input validation (4 cases); bad query parameters; reset with the caption detector; benchmark; string timestamps. |
| `test_ai_assistant.py` | 32 | The brief's questions ("What objects were detected?", "How many times did the blue F150 appear?", "Was anyone loitering near the gate?", "What happened after midnight?", "Show all suspicious events", "Show all truck events"); one-sentence summary; **unknown objects get "no record"** (green helicopter, bicycle, white van, black SUV); a time with nothing recorded; every citation points at a real frame; time parsing onto the session's dates (6 cases); entity parsing; follow-up questions; **an LLM answer citing an invented frame is rejected**; an LLM citing a real frame it wasn't given is rejected; LLM failure falls back; LLM not called when nothing is found; no key → rule-based; bad key setup reported, not crashing; frames added live are visible to the assistant. |
| `test_dashboard.py` | 14 | Streamlit `AppTest` runs the real dashboard: all 10 pages render and say "SIMULATED"; search presets (truck → 12 frames); chat answer cites ALT-0002; add-a-frame raises an intrusion alert; Streamlit Cloud secrets reach the agent. |

The seven areas the brief asked for map as follows: object detection → perception;
vehicle tracking → intelligence; loitering and alert generation → alert engine; telemetry
validation → simulator; database persistence and frame retrieval → database and API.

## Emergency and dynamic scenarios

* **Night intrusion, end to end** (scripted): repeat drive-bys (ALT-0001, medium → high),
  loitering at the gate (ALT-0002, high at 00:01 → critical at 00:11), fence climb
  (ALT-0003), storage yard (ALT-0004), getaway in the sedan (ALT-0005, critical; cites the
  plate read at F19, hours earlier). All five are grouped as INC-001.
* **Drone safety**: flying at 14 m in 13.5 m/s wind (ALT-0006, ALT-0007) and climbing to
  134 m (ALT-0008). Flight alerts are not grouped with the security incident.
* **Dynamic input**: frames typed into the API or the dashboard go through the caption
  detector and the live pipeline. Tested: a fence climb typed at night raises a critical
  intrusion alert on that frame; a typed frame mentioning an existing car continues its
  track; invalid input (empty caption, unknown zone, time going backwards, malformed time)
  is rejected with a readable error.
* **Detector swap**: the whole session re-run with the caption detector (text only) gives
  the same tracks and alerts. Caption detector against ground truth: recall 0.97,
  precision 1.0. The one miss is a truck that frame 9's caption doesn't mention.

## False positives

* The scripted benign actors raise nothing: a guard at the guard post (6+ min), two delivery
  workers in the loading bay, the gardener, the owner's parked F150, a cat.
* Benign background traffic: **0 alerts** on 1k, 5k and 20k frames (benchmark) and on 50k
  frames across 10 seeds during development.
* This found a real bug: background cars seen once while "entering" were counted as
  aimless visits, producing casing alerts. Fixed by requiring positive evidence (circling,
  waiting outside, leaving without parking); a visit with no evidence either way doesn't
  count.

## Do the tests catch bugs? (mutation checks)

Each check below deliberately broke one piece of logic and confirmed the suite fails,
then put the code back.

| Change made on purpose | Tests that failed |
|---|---|
| Disable the "parked car not seen ≠ left" rule | Intelligence visit counts |
| Disable one-to-one assignment in re-ID | Two-workers test |
| Remove the role exemption (guard/staff) from alerts | 10 tests |
| Disable the assistant's citation check | 2 tests |
| Re-introduce the dashboard search-state bug | Search presets test |

## Bugs found by testing, by phase

| Phase | Bug | How it was found |
|---|---|---|
| 1 | Red sedan counted as 4 visits because it was unseen 23:53–00:29 while parked | Ground-truth test |
| 2 | "Visitor parking" and "guard post" parsed as people; plate read window too short | Caption vs. ground truth |
| 2 | Matching against all past tracks: 47k → 10k frames/s | Scale test |
| 3 | Alert history showed later severities (shared mutable snapshot) | Escalation test |
| 3 | False casing alerts on benign traffic | 50k-frame false-positive run |
| 4 | Incident IDs stored before incidents merged | DB vs. pipeline comparison |
| 6 | "Green helicopter" matched the gardener's green overalls | Unknown-object tests |
| 7 | Follow-up "where did they go?" answered about the wrong people | Clicking through the dashboard |
| 7 | Typed frame crashed (time passed as text) | Clicking through the dashboard |
| 7 | Frame Search crashed on presets (Streamlit key clash) | Clicking through the dashboard |
| 8 | KPI tiles unreadable on narrow screens; sidebar covering content on phones | Mobile viewport check |

Each fix came with a test (or tightened an existing one).

## Performance

| Frames | Analysis (frames/s) | Indexing (frames/s) | Sample query | False alerts |
|---:|---:|---:|---:|---:|
| 1,000 | 45,952 | 2,256 | 4.9 ms | 0 |
| 5,000 | 35,201 | 2,204 | 7.9 ms | 0 |
| 20,000 | 30,191 | 1,613 | 28.4 ms | 0 |

Per frame on the demo session: ~0.07 ms for detect → track → alert.

## Deployment rehearsal

A fresh virtualenv installed from `requirements.txt` (it resolved Streamlit 1.69, newer than
the development environment). The exact Render start commands were run with `$PORT`, and
`/health` and `/docs` responded. The dashboard test suite then passed with the dashboard in
HTTP mode against that API.

## Not tested

* Real images or video, or any real vision model.
* The live Gemini API. The Gemini path is tested with a stubbed model (grounded answer
  used; invented citations rejected; errors fall back). No key was available in the
  development environment.
* The actual Render and Streamlit Cloud deployments, which need the owner's accounts.
* Load from many simultaneous dashboard users.

# SkySentinel AI — Drone Security Analyst Agent

**Technical report · FlytBase Agentic AI Engineer assignment · December 2026**

> ✍️ **To fill in (you):** deployed link · video link · your name.
> Notes marked ✍️ are the parts only you can write; please don't let anything here speak for
> you where it shouldn't. Delete these notes before exporting.

---

## 1. Summary

SkySentinel AI is a working prototype of an agent that watches a property through a docked
drone. It reads frames and telemetry as they arrive, recognises vehicles, people and animals,
keeps track of each one across the whole day, raises explained alerts the moment a rule is
met, indexes every frame in a searchable database, and answers questions in plain English
with citations to the frames behind each answer.

All data is simulated: frames are text captions plus telemetry, as the brief allows. The
scenario is a scripted day and night at a fictional property, built so that the correct
answers are known in advance and the agent can be checked against them.

What the reviewer can try on the deployed dashboard:

* **Overview**: a one-sentence AI summary of the day, the alerts, and a map of the property.
* **Live Monitor**: replay the feed and watch the conclusions and alerts appear frame by
  frame.
* **AI Assistant**: "How many times did the blue F150 appear?", "What happened after
  midnight?", "Did a green helicopter land?" (it says there is no record).
* **Frame Search**: "All truck events" returns 12 frames.
* **Add a Frame**: type "A person in a black jacket is climbing the north perimeter fence"
  and see an alert raised on that frame.

## 2. Approach and design

### How I broke the problem down

The brief describes one agent, but there are three different problems inside it:

1. **Seeing**: turning a frame into "what is in it" (perception).
2. **Remembering**: deciding that the red sedan at 22:10 and the one at 00:29 are the
   same car, and that a car not seen for four hours while parked never left (context).
3. **Judging**: deciding which of those facts deserves an alert, and what to do about it.

Most of the brief's examples ("entered twice today", "loitering at midnight") are problems
of remembering and judging, not of seeing. So the design puts most of its effort into a
**stateful per-frame pipeline**. Perception sits behind an interface, so a real model can
replace the simulated one without touching the rest.

The build went in eight phases, each finished with tests and a check of the actual output
before the next began:

| Phase | Built | Verified by |
|---|---|---|
| 1 | Project setup, data models, simulator with an answer key | 32 tests; printed the feed and read it |
| 2 | Perception (two detectors) and temporal intelligence | 82 tests; detector vs. ground truth; throughput |
| 3 | Alert engine | 127 tests; exact alert set; 50k benign frames → 0 alerts |
| 4 | SQLite frame index | 147 tests; query plans; bulk speed |
| 5 | FastAPI | 164 tests; live server checked by hand |
| 6 | Grounded AI assistant | 195 tests; stubbed LLM, including a lying one |
| 7 | Streamlit dashboard | 210 tests; every page clicked in a browser |
| 8 | Deployment and documents | 211 tests; clean install and production start commands rehearsed |

### Key design decisions

**A scenario with an answer key, not random data.** The simulated day is scripted: owner's
blue Ford F150 comes and goes, a delivery truck unloads, a guard does rounds, and at night a
red sedan drives past three times, drops someone off who loiters at the gate, climbs the
fence, takes something from the storage yard and drives off. Because the script knows the
truth (2 entries, 12 truck frames, loitering from 23:56, etc.), the tests check *answers*,
not just that code runs. A separate seeded generator produces large volumes of normal
traffic for scale and false-alarm testing.

**"Not seen" is not "left".** A drone only sees what it is pointed at. The F150 sat in the
garage for hours between sightings; a naive "gap → new visit" rule counted four visits.
Visits only end on an observed exit or a long gap when the vehicle wasn't parked inside.
This was the first real bug, found by the ground-truth test in phase 1.

**Re-identification that degrades gracefully.** Match by plate when it's readable, by
appearance (colour, make, model, clothing) when it isn't — at night the sedan's plate isn't
readable, but it is still recognised — and by position and time as a last resort.
Assignment is one-to-one per frame, so two workers in identical uniforms stay two people.

**Alerts need positive evidence.** The repeat-vehicle rule ("casing") originally counted any
second visit. On 50,000 frames of normal traffic it fired on ordinary cars. Now a visit only
counts if there is evidence it was aimless (circling, waiting outside, leaving without
parking). Roles matter too: the guard standing at the guard post is not loitering, and the
dashboard shows why it wasn't flagged.

**Alerts are explanations, not flags.** Each alert has a severity, the evidence lines, the
frames, a recommendation and a confidence. Alerts escalate (loitering went high at 00:01,
critical at 00:11), keep their history, and are grouped into an incident when they share
people or vehicles, so the night's events read as one story (INC-001, five alerts).

**The LLM writes; the code decides.** The assistant retrieves facts from the index, and
counts and headline answers are computed in code. Gemini, if configured, only words the
answer. Every frame or alert it cites must be one it was given; otherwise the answer is
discarded and the rule-based answer is shown. When nothing matches, the LLM isn't called at
all. This is how "never invent events" is enforced rather than requested.

**One service, two front doors.** The FastAPI app and the dashboard both call the same
service object. The dashboard can run it in-process (one deploy, no cold-start chain on free
hosting) or call the API over HTTP.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full diagram and component table.

![Architecture](architecture.svg)

## 3. Assumptions

* **No real video.** Frames are captions of what a vision model would report, as the brief
  allows. Nothing here is a computer-vision accuracy result.
* **One property, one docked drone**, fixed named zones (gate, garage, loading bay, north
  fence, storage yard…), with restricted zones and business hours (07:00–19:00) defined in
  code.
* **Night = thermal camera**: lower detection confidence; plates usually unreadable.
* **Roles from appearance** (hi-vis vest → guard). This is spoofable; a real site would use
  an access roster or badge system.
* **Indian plate format** in the scenario (e.g. MH12 AB 4521).
* **Thresholds** (5 min night loitering, 120 m ceiling, 12 m/s wind, 25% battery) are
  reasonable defaults, not tuned on real data.

> ✍️ **To fill in (you):** any assumption you made yourself about the property or the
> operator that isn't covered above.

## 4. Tool choices

| Choice | Why |
|---|---|
| Python | Fastest route for data + AI work; the ecosystem FlytBase-style perception would use. |
| Pydantic models | One validated `Frame`/`Telemetry`/`Alert` shape shared by every stage; bad telemetry is rejected at the edge. |
| Rules for alerts, not an LLM | Alerts must be immediate, deterministic, testable and explainable. An LLM is used where language matters (answers, summary), not where a missed alert is costly. |
| SQLite + SQLAlchemy + FTS5 | Zero-ops, ships with Python, real SQL indexes and full-text search, enough for one site. SQLAlchemy keeps the move to Postgres a connection-string change. |
| FastAPI | Typed, validated REST with automatic OpenAPI docs, for integration with other systems. |
| Streamlit + Plotly | A presentable, interactive dashboard in one Python file; deploys free on Streamlit Cloud or Render. |
| Gemini (`google-genai`), optional | Cheap, fast model for wording answers. Optional so the app always works; grounded so it can't invent. |
| Pytest + Streamlit AppTest | Unit tests for the logic and real end-to-end runs of the dashboard script. |
| Render / Streamlit Cloud | Free hosting that runs from the repository; Blueprint file makes the Render deploy one step. |

Not used, on purpose: an agent framework (LangChain etc.). The control flow here is a fixed
pipeline plus one retrieval step, and plain code made it easier to test and explain.

## 5. Results

**Frames in** (simulated feed, the format the brief suggested):

```
Frame 11: Blue Ford F150 parked at the garage. No one around it. | Time 12:00, location: garage, alt 45 m
Frame 23: A red sedan drives slowly along the street outside the main gate, then speeds up. | Time 22:10
Frame 30: The person in the dark hoodie is still standing near the main gate. | Time 00:01, location: main gate
Frame 33: A person in a dark hoodie is climbing the north perimeter fence. | Time 00:16
Frame 36: The person with the bag gets into the red sedan outside the main gate. | Time 00:29
Frame 41: The drone climbs sharply after a gust; wide view of the property. | Time 01:11, alt 134 m
```

**Logs out** (the brief's format):
`Blue Ford F150 pickup truck (MH12 AB 4521) parked at garage, 12:00.` (matched by plate)

**Alerts out**: 8 in the session: 5 security (one incident), 3 flight safety.

| ID | Severity | Alert | Recommendation (abridged) |
|---|---|---|---|
| ALT-0001 | high | Red sedan (MH12 EF 9031) approached 3 times since 19:30 without stopping — possible reconnaissance | Log the plate; brief the guard, keep the gate closed; prioritise the vehicle in tonight's patrols |
| ALT-0002 | critical | Person in dark hoodie loitering at main gate, 00:01 — 15 min (23:56–00:11) | Dispatch the guard; floodlights and loudspeaker; keep the drone on the subject; confirm the gate is locked |
| ALT-0003 | critical | Person in dark hoodie climbing the north perimeter fence (restricted), 00:16 | Call the police and the owner; send the guard with a radio, not alone; keep the drone tracking; preserve frames |
| ALT-0004 | critical | Person in dark hoodie opened a container and carried an item out of the storage yard, 00:20–00:25 | As ALT-0003 |
| ALT-0005 | critical | Suspected theft and getaway: entered restricted areas, left carrying an item, got into the red sedan (MH12 EF 9031), which drove away, 00:31 | Call the police with plate MH12 EF 9031; check the yard for missing items; export the cited frames |
| ALT-0006 | medium | Drone unusually low (14 m), 01:07 | Climb to patrol altitude; check obstacle clearance near the fence |
| ALT-0007 | medium | High wind (13.5 m/s), 01:07 | Shorten the sortie and return to dock; hold launches |
| ALT-0008 | high | Drone above altitude ceiling (134 m), 01:11 | Descend to 45 m now; file an airspace deviation note |

ALT-0005 is worth noting: the plate in its recommendation was read at 19:30 (frame 19), in
daylight, five hours before the theft. At night the plate wasn't readable; the car was
recognised by appearance and linked back to that earlier sighting.

**Not flagged** (and the dashboard says why): the guard at the guard post (on-duty role),
two delivery workers unloading for 16 min (delivery staff in business hours), the gardener,
the parked F150, a cat.

**Assistant** (rule-based mode; Gemini mode uses the same facts):

* *"How many times did the blue Ford F150 appear?"* → "…made 2 separate appearances
  (2 observed entries through the gate, 1 exit) and was seen in 8 frames." [F2, F3, F4…]
* *"Was anyone loitering near the gate?"* → "Yes. Person in dark hoodie loitering at main
  gate, 00:01 … This raised alert ALT-0002 (critical)." It also lists the guard's 6-minute
  stay and why it was not flagged.
* *"Where did they go after that?"* (follow-up) → "street outside main gate → main gate →
  north perimeter fence → storage yard → street outside main gate."
* *"Did a green helicopter land?"* → "There is no record of a helicopter in this session…"
* **One-sentence summary**: "Across 9 simulated drone sorties (21 Dec 09:05 to 22 Dec 01:22)
  the agent tracked 10 objects; routine daytime traffic included the blue Ford F150 pickup
  truck entering 2 times, but after dark a red sedan seen 3 times dropped off a person in
  dark hoodie who loitered at the main gate, entered restricted areas and left with an item
  (5 security alerts, 4 critical), plus 3 flight-safety alerts."

## 6. Testing

211 automated tests, all passing. Details in [TESTING_REPORT.md](TESTING_REPORT.md). In short:

* **Behaviour against the answer key**: "truck logged correctly", "F150 entered twice",
  "alert raised at midnight", exactly 8 alerts on the right frames with the right severities.
* **Emergency scenarios**: the full night intrusion, drone over the ceiling, high wind.
* **Dynamic input**: frames typed into the API and dashboard go through the live pipeline;
  a fence climb typed at night raises a critical alert on that frame; bad input is rejected
  with a clear message.
* **False alarms**: 0 alerts on 50k frames of normal traffic, and none for the benign actors.
* **The LLM can't lie**: a stubbed model that cites invented frames is rejected; failures
  fall back.
* **Tests that bite**: I broke five pieces of logic on purpose and each time the suite failed.
* **Bugs found**: eleven, listed with how each was caught. Three of them were only found
  by clicking through the dashboard in a browser, which is why the dashboard now has its own
  end-to-end tests.

## 7. Scaling

Measured with benign simulated traffic on a laptop:

| Frames | Analysis | Indexing | Query | False alerts |
|---:|---:|---:|---:|---:|
| 1,000 | 45,952 /s | 2,256 /s | 4.9 ms | 0 |
| 20,000 | 30,191 /s | 1,613 /s | 28.4 ms | 0 |

* A drone at 1 frame/s makes ~86k frames a day. Analysis handles that in seconds; the
  24-hour active-track window keeps matching cost flat as history grows (without it,
  throughput fell from 47k to 10k frames/s).
* **The real costs at scale are perception and storage.** A vision model runs at a few
  frames per second per GPU, so only frames worth looking at should reach it (motion, change
  detection or a cheap detector first), ideally at the dock. SQLite's per-frame commits cap
  out around 2k frames/s; a fleet needs Postgres or a time-series store, partitioned by site
  and day, with batched writes.
* **Shape for a fleet**: each property's reasoning is independent, so it shards by property.
  Per-site queue → stateless perception workers → one stateful tracking+alert worker per
  property → shared store → alerts pushed out by webhook.
* **The assistant scales with the question, not the history**: retrieval happens in the
  database and the LLM only sees a small fact pack.

## 8. How I used AI tools

The whole build was done with **Claude Code** in the Claude desktop app.

**My first prompt** was a full brief, not "build me a drone agent". It covered:

* the stack (Python, FastAPI, Streamlit, SQLite/SQLAlchemy, Gemini, Plotly, Pytest);
* the module list;
* the features, including no false alerts for normal activity;
* constraints:
  * it must work without a Gemini key;
  * credentials come from environment variables;
  * all dashboard features must actually work;
  * **"Do not fabricate real video detection or test results when using simulated data"**;
* the process: build phase by phase, and after each phase explain, run the tests and fix
  errors before moving on.

After that I steered one phase at a time ("Start phase 2" … "Start phase 8").

**What the AI did:** wrote the code, the tests and these documents; proposed the scripted
scenario and its answer key; ran the tests, servers and benchmarks; clicked through the
dashboard in a built-in browser and fixed what it found.

**What the process caught:** the per-phase "verify before moving on" rule is where most of the
value came from. The eleven bugs in the testing report were all found by checking real
output against expectations, not by reading code. Examples:

* the visit-count bug from the ground-truth test;
* false casing alerts that only showed up on 50k frames of normal traffic;
* a "green helicopter" question that matched the gardener's green overalls;
* three dashboard crashes found only by using the dashboard.

> ✍️ **To fill in (you), the most important part of this section for the reviewers:**
> * What you did before the first prompt: how you read the brief, why you chose this stack
>   and a phased plan, what you were worried about.
> * Where you pushed back on or changed what the AI produced (any prompt you rewrote, any
>   output you rejected, anything you asked it to redo).
> * What you checked yourself and how you convinced yourself it works.
> * Roughly how long each part took.

## 9. Next steps

1. **Real perception.** Plug a vision-language model (or YOLO + attribute classifiers + plate
   OCR) into the `Detector` interface; run it on real drone footage; measure precision and
   recall per class, by day and night, against labelled frames.
2. **Real telemetry.** Read MAVLink / dock telemetry instead of the simulator.
3. **Alert delivery and feedback.** Push alerts to a guard's phone; let operators mark alerts
   as false or true, and use that to tune thresholds per site.
4. **Access roster.** Replace role-from-clothing with known vehicles and staff schedules.
5. **Semantic search.** Store frame embeddings (pgvector) so "someone carrying a ladder" works
   without exact words.
6. **Fleet scale.** Postgres, a per-site queue and per-property workers, as in section 7.
7. **Drone actions.** Let the agent suggest or request drone moves (hover on subject, follow
   vehicle) through the dock's API, with a human approving.

## 10. New tools

> ✍️ **To fill in (you):** which of these were new to you (for example SQLite FTS5,
> FastAPI, Streamlit, the Gemini SDK, Render), and how you got up to speed.

## 11. Limits

* No real images; detection accuracy in the real world is unmeasured.
* The live Gemini API was not exercised during development (no key available). The Gemini
  path is tested with a stubbed model, and the app runs fully in rule-based mode.
* Role inference from clothing is spoofable.
* One site, one drone, SQLite. On free hosting, frames typed in by users last until the
  service restarts; the demo session is rebuilt at every start.

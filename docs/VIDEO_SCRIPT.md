# Video walkthrough script (about 7 minutes)

Target: 5–8 minutes, your own voice, **~80% demo, ~20% process**. Record the deployed
dashboard in a browser at 1440×900 or larger. Times are cumulative. The spoken lines are a
guide: say them in your own words. ✍️ marks lines only you can fill in.

**Before recording:** open the deployed dashboard and wait for it to load (free hosting
sleeps; the first load takes up to a minute). Open a second tab on the API's `/docs`. Have
the Claude Code session and the `docs/` folder ready for the process part.

---

## 0:00 – 0:30 · Hook (Overview page)

**Show:** Overview page, top of the screen.

**Say:** "This is SkySentinel, an agent that watches a property through a docked drone. In
one sentence, here's what it concluded about the whole day…" *(read the AI summary
aloud)*. "Everything here is simulated: each frame is a caption plus telemetry, not real
video. I'll show how it gets from frames to that sentence, and how I built it."

## 0:30 – 1:15 · The day at a glance (Overview)

**Show:**
1. The KPI tiles: 43 frames, 9 sorties, 10 objects, 8 alerts, 1 incident.
2. Scroll to the property map. Hover a red diamond and a drone point.
3. Scroll to the activity chart.

**Say:** "Daytime is routine: the owner's blue F150, a delivery truck, a guard on rounds.
After ten at night the alerts stack up. That's one connected incident, which I'll walk
through. Note the per-frame latency: under a tenth of a millisecond to detect, track and
judge each frame."

## 1:15 – 2:45 · Live replay: context across frames (Live Monitor)

**Show:**
1. Live Monitor. Step to **F11** (12:00): the camera view and the log line "blue Ford F150
   … parked at garage".
2. Step to **F23** (22:10, red sedan).
3. Step to **F27**: point at "what the agent concluded".
4. Step to **F30** (00:01): the loitering alert card appears.
5. Step to **F36**: the theft alert.
6. Optional: press **Replay from here** for a few seconds.

**Say:**
- At F11: "Each frame is a caption plus telemetry. The detector pulls out the objects,
  colour, make, plate and what they're doing."
- At F23 and F27: "The red sedan's plate isn't readable at night, but it's recognised by
  appearance as the car seen at 19:30. That's its third aimless pass, so the repeat-vehicle
  alert escalates to high."
- At F30: "Here's the brief's example: person loitering at main gate, 00:01. It's raised on
  this frame, not in a batch afterwards, because the person has been there since 23:56 and
  it's night. It has evidence, the four frames behind it, and a concrete recommendation."
- At F36: "The person who was in the storage yard gets into the same red sedan. The agent
  links them, and its recommendation gives the police the plate it read five hours
  earlier."

## 2:45 – 3:30 · Alerts and false alarms (Alerts page)

**Show:**
1. The Alerts page. Expand **ALT-0002**: evidence, history (high 00:01 → critical 00:11),
   supporting frames table.
2. Point at the **INC-001** tags.
3. Switch the type filter to Flight safety: altitude 134 m, wind.

**Say:** "Every alert explains itself. Five security alerts are grouped as one incident
because they share the same person and car. Just as important is what it didn't flag: the
guard at the guard post, delivery workers unloading, the gardener. On fifty thousand frames
of normal simulated traffic it raised zero alerts."

## 3:30 – 4:15 · The index (Frame Search)

**Show:**
1. Frame Search: click **All truck events** (12 frames).
2. Click **After midnight**.
3. Type the plate `MH12 EF 9031` and search.
4. Optional: the API tab, `GET /api/objects/truck/events`.

**Say:** "Every frame is indexed in SQLite as it arrives, with detections, tracks, events
and alerts, plus full-text search. 'Show all truck events' is the brief's own example, and
the same queries are on the REST API for other systems."

## 4:15 – 5:15 · Asking questions (AI Assistant)

**Show:**
1. Ask "How many times did the blue Ford F150 appear?"
2. Ask "Was anyone loitering near the gate?", then type "Where did they go after that?"
3. Ask "Did a green helicopter land?"
4. Open **Retrieved facts** on one answer. Point at the mode badge.

**Say:**
- On the F150 answer: "Two appearances, two entries, eight frames. The count is computed in
  code, and every answer cites the frames behind it."
- On the follow-up: "Follow-ups work: 'they' means the person from the previous answer."
- On the helicopter: "It won't invent things. Nothing matched, so the model isn't even
  called."
- On the mode badge: "With a Gemini key, Gemini writes the wording, but if it cites a frame
  it wasn't given, the answer is thrown out and the rule-based one is shown instead."
  *(Say which mode the deployed app is in.)*

## 5:15 – 5:45 · Dynamic input and scale (Add a Frame)

**Show:**
1. Add a Frame: pick "Fence climb (restricted)" (the zone is set for you), press
   **Analyse frame**. A critical intrusion alert appears.
2. Open the scale check and run 5,000 frames.

**Say:**
- On the alert: "That frame went through exactly the same live pipeline."
- On the benchmark: "About thirty-five thousand frames a second for analysis, about two
  thousand for indexing, and zero false alerts. Indexing and, in a real system, the vision
  model are the bottlenecks. In the report I explain how this shards per property for a
  fleet."

## 5:45 – 7:15 · How I built it (process, ~20%)

**Show:**
1. The Claude Code session: scroll to your **first prompt** (the full brief).
2. Then a phase message ("Start phase 3") and the test output after it.
3. Briefly: `docs/TESTING_REPORT.md`, the bugs-found table.

**Say:**
- ✍️ "Before I prompted anything, I …" *(how you read the brief; why you broke it into
  seeing, remembering and judging; why you picked this stack).*
- "My first prompt was a full spec: the stack, the modules, the features and the
  constraints. In particular: work without an API key, and never fabricate detection or test
  results. Then I had the AI build one phase at a time, and nothing moved on until the tests
  passed and I'd seen real output."
- "That's where the bugs came out." *(Pick two.)*
  - "The first version counted the parked F150 as four visits, because 'not seen' isn't
    'left'."
  - "The casing rule fired on ordinary cars until it needed positive evidence."
  - "Three dashboard crashes only showed up when the dashboard was actually used, so it now
    has its own end-to-end tests."
- ✍️ "One place I changed what the AI produced was …"
- ✍️ "What was new to me was …, and I learned it by …"

## 7:15 – 7:30 · Close

**Say:** "Next steps would be real perception behind the same interface, real dock
telemetry, and alerts pushed to the guard's phone with feedback to tune them. The report has
the architecture, test results and scaling numbers. Thanks for watching."

---

**Checklist:** voice audible throughout · under 8:00 · the deployed URL visible at the start
· say once, clearly, that the data is simulated · upload as unlisted YouTube, Loom or Drive
with link access for anyone.

# Handover: next steps to finish and submit

The project is built and tested (211 tests passing). What's left is to **understand it,
deploy it, finish the report, record the video and submit**. FlytBase wants **three links**,
all viewable by anyone with the link: a deployed app, a report (PDF or Google Doc on Drive)
and a 5–8 min video in your own voice.

> **Important:** the brief says the work must be your own, and reviewers grade *how you
> directed the AI*. The report's "How I used AI tools" section and the video's process part
> must describe what **you** actually did. Rewrite them in your own words. Don't submit
> anything you can't explain in an interview.

Rough time: about 1 day in total. Do step 1 properly; the interview will test it.

---

## Step 0 · What you need (15 min)

- [ ] **Python 3.11**: check with `python3.11 --version`. If it's missing, install it from python.org or with `brew install python@3.11`.
- [ ] **git** and a **GitHub** account.
- [ ] A **Render** account (render.com, sign in with GitHub) *or* a **Streamlit Community Cloud** account (share.streamlit.io, sign in with GitHub).
- [ ] A **Google** account, for Drive (the report) and optionally YouTube (the video).
- [ ] Optional: a **Gemini API key** from Google AI Studio (aistudio.google.com → Get API key). The app works fully without one.
- [ ] A screen recorder with a mic: Loom, QuickTime (File → New Screen Recording) or OBS.

## Step 1 · Understand the project (2–3 h, don't skip)

1. Read, in this order:
   1. `README.md`
   2. `docs/FEATURE_SPEC.md`
   3. `docs/ARCHITECTURE.md` (with `docs/architecture.svg`)
   4. `docs/REPORT.md`
   5. `docs/TESTING_REPORT.md`
2. Set it up locally (from the project folder):

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   cp .env.example .env
   pytest                              # expect: 211 passed
   streamlit run dashboard.py          # opens http://localhost:8501
   ```

3. Click through **every page** of the dashboard:
   1. **Overview:** read the AI summary aloud. Hover over the map.
   2. **Live Monitor:** step through frames F11, F23, F27, F30 and F36, and watch the alerts appear.
   3. **Alerts:** open "Why this alert" on ALT-0002 and ALT-0005.
   4. **Frame Search:** click "All truck events" (it should return 12 frames). Search the plate `MH12 EF 9031`.
   5. **AI Assistant:** try every suggested question, then the follow-up "Where did they go after that?"
   6. **Add a Frame:** pick the "Fence climb" example and press Analyse. You should see a critical alert.
   7. **Add a Frame:** open the scale check and run 5,000 frames.
4. Optional: run the API too, with `uvicorn main:app --port 8000`, and open http://localhost:8000/docs.
5. Make sure you can explain these in your own words. Interviewers will ask about them:
   - **The data is simulated.** Frames are text captions plus telemetry; there is no real video or vision model.
   - **The pipeline:** detect → track (re-identify by plate, then appearance, then position and time) → alert rules → SQLite index, per frame, as each frame arrives.
   - **"Not seen ≠ left":** why the parked F150 still counts as one visit.
   - **Why the repeat-vehicle rule needs "positive evidence":** it used to raise false alerts on normal traffic.
   - **How the assistant avoids inventing things:** it retrieves facts first, the LLM only writes the wording, and any citation the LLM wasn't given gets its answer rejected.
   - **Scaling:** what the bottlenecks are and how it would work for a fleet (`ARCHITECTURE.md`, "Scaling").
   - **What you would do next** (`REPORT.md` section 9).

## Step 2 · Optional: turn on Gemini (20 min)

1. Put your key in `.env`: `GEMINI_API_KEY=your-key`. **Never commit `.env`**; it's already in `.gitignore`.
2. Restart `streamlit run dashboard.py`. The sidebar should say **Assistant: Gemini**.
3. Ask a few questions. Under each answer you should see "Gemini · citations verified ✓".
4. If you get a model error, set `GEMINI_MODEL` to a model your key supports (see the model list in AI Studio) and restart.
5. If anything fails, the app falls back to rule-based answers on its own. You can also simply submit without a key.

> This is the one part that was never tested against the real Gemini API, so check it
> before deploying with a key.

## Step 3 · Put the code on GitHub (15 min)

1. Create a new repository on github.com. Private is fine for Render. For Streamlit Cloud, public is simplest.
2. From the project folder:

   ```bash
   git init
   git add .
   git status        # check: no .env, no .venv, no data/*.db, no FlytBase PDF in the list
   git commit -m "SkySentinel AI: drone security analyst agent"
   git branch -M main
   git remote add origin https://github.com/<you>/<repo>.git
   git push -u origin main
   ```

## Step 4 · Deploy (30–45 min). Pick ONE option

### Option A: Render (dashboard + API)

1. render.com → **New → Blueprint** → connect GitHub → pick the repository.
2. Render reads `render.yaml` and shows two services: `skysentinel-dashboard` and `skysentinel-api`. Click **Apply**.
3. When asked for `GEMINI_API_KEY`, paste the key or leave it blank.
4. Wait for both builds to finish (about 5 minutes).
5. Open the dashboard's URL (`https://skysentinel-dashboard-xxxx.onrender.com`). This is your **deployed link**.
6. Also open `<api-url>/docs` and `<api-url>/health`. Mentioning the API in the report is a plus.

### Option B: Streamlit Community Cloud (dashboard only)

1. share.streamlit.io → **Create app** → pick the repo, branch `main`, main file `dashboard.py`.
2. Under **Advanced settings**:
   1. Set Python to **3.11**.
   2. Under **Secrets**, paste `GEMINI_API_KEY = "your-key"`, or leave it empty.
3. Deploy. The URL (`https://<name>.streamlit.app`) is your **deployed link**.

### Check the deploy (both options)

- [ ] Open the link in an **incognito window**, and on your phone.
- [ ] Every page loads, and the sidebar says "SIMULATED DATA".
- [ ] "All truck events" returns 12 frames, and the assistant answers questions.
- [ ] Free plans sleep after about 15 minutes idle. The first visit then takes up to a minute. Open the link yourself before the review, and don't delete the service until hiring is over.
- [ ] To keep a Render service awake, you can add a free uptime monitor (e.g. UptimeRobot) that pings the URL every 10 minutes, or use a paid instance.

## Step 5 · Finish the report (2–3 h, half the grade)

1. Open `docs/REPORT.md`.
2. At the top, add your name, the **deployed link** and (after step 6) the **video link**.
3. Fill in **every ✍️ note** truthfully:
   1. **Section 3:** any assumptions of your own.
   2. **Section 8 (most important):** rewrite the whole section in your own words.
      - What you did before your first prompt, and how you broke down the problem.
      - Your actual prompts.
      - Where you corrected or rejected the AI's output.
      - What you checked yourself.
      - How long each part took.
   3. **Section 10:** which tools were new to you, and how you learned them.
4. Delete all the ✍️ lines and the note under the title.
5. Optionally, add 2–3 dashboard screenshots to the Results section, e.g. `![Overview](overview.png)` with the image saved in `docs/`.
6. Make the PDF:

   ```bash
   pip install markdown
   python docs/make_pdf.py          # writes docs/REPORT.pdf (needs Chrome installed)
   ```

   Open the PDF and read it through once.
   - No Chrome? Open `docs/REPORT.html` in any browser and print to PDF.
   - Or paste the Markdown into a Google Doc.
7. Upload it to **Google Drive** → Share → **General access: Anyone with the link (Viewer)** → copy the link.

## Step 6 · Record the video (2–3 h including retakes)

1. Follow `docs/VIDEO_SCRIPT.md`, and say it in your own words, not read word for word. Fill in its ✍️ lines.
2. Before recording:
   - Open the deployed dashboard and let it wake up.
   - Close notifications.
   - Zoom the browser so the text is readable.
   - Do a 10-second sound test.
3. Rules from the brief:
   - **5 to 8 minutes.**
   - **Your own voiceover.** No voiceover means outright rejection.
   - About **80% demo, 20% your process.** Show your real prompts and IDE.
4. Say clearly once that the data is simulated.
5. Upload it as **unlisted YouTube**, Loom, or Drive (Anyone with the link). Copy the link.
6. Watch the uploaded version once to check the sound and length.

## Step 7 · Submit

1. Put the three links in the assignment portal:
   1. **Deployed link:** the dashboard URL, not GitHub.
   2. **Report:** the Google Drive link to the PDF or Doc.
   3. **Video:** the YouTube, Loom or Drive link.
2. Test **each link in an incognito window**, so you see it as someone who isn't logged in.
3. Submit within the **2-day window**.
4. Keep the app running until you hear back.

## Step 8 · Before the interview

- Re-read the "Key design decisions" in `REPORT.md` and the bugs-found table in `TESTING_REPORT.md`.
- Be ready to run `pytest` live, add a frame live, and explain any file in `skysentinel/`.
- Have an honest answer ready for "what would you change?" (see the "Limits" and "Next steps" sections of the report).

## Quick troubleshooting

| Problem | Fix |
|---|---|
| `pip install` fails | Make sure you're on Python 3.11 (`python --version` inside the venv). |
| Dashboard shows "Cannot reach the API" | `API_BASE_URL` is set but the API is down. Unset it to run in-process. |
| Render build fails | Check `PYTHON_VERSION=3.11.9` is set on the service; read the build log. |
| Streamlit Cloud can't find the app | Main file path must be `dashboard.py`; Python 3.11 under Advanced settings. |
| Assistant says rule-based on deploy | No key, or the key wasn't saved. Re-check Secrets or env vars, then restart. |
| First load is very slow | Free plan waking up. Wait about a minute. |

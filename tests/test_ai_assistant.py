"""Phase 6 tests: the AI security assistant.

No network: Gemini is replaced by stand-in functions with the same (system, prompt) -> text
interface, to test the grounding check and every fallback path. The real Gemini call
is not exercised here.
"""
import pytest
from fastapi.testclient import TestClient

import skysentinel.service as service_module
from skysentinel.ai_assistant import LLMError, SecurityAssistant
from skysentinel.service import MonitoringService


@pytest.fixture(scope="module")
def svc():
    return MonitoringService("sqlite://")


@pytest.fixture(scope="module")
def bot(svc):
    return SecurityAssistant(svc.index, svc.session_id, use_llm=False)


def ask(bot, q, **kw):
    r = bot.ask(q, **kw)
    assert r["mode"] == "rule_based"
    return r


# ---- the assignment's example questions (rule-based fallback, no key) -----------------

def test_what_objects_were_detected(bot):
    r = ask(bot, "What objects were detected?")
    assert r["intent"] == "objects"
    assert r["answer"].startswith("10 distinct objects were detected (3 vehicles, 6 persons, 1 animal)")
    for name in ("blue Ford F150", "white box truck", "red sedan", "person in dark hoodie", "cat"):
        assert name in r["answer"]


def test_how_many_times_blue_f150(bot):
    r = ask(bot, "How many times did the blue Ford F150 appear?")
    assert r["intent"] == "count"
    assert "2 separate appearances" in r["answer"] and "2 observed entries" in r["answer"]
    assert "1 exit" in r["answer"] and "8 frames" in r["answer"]
    assert {2, 15, 16} <= set(r["citations"]["frames"])


def test_anyone_loitering_near_gate(bot):
    r = ask(bot, "Was anyone loitering near the gate?")
    assert r["answer"].startswith("Yes. Person in dark hoodie loitering at main gate, 00:01")
    assert "ALT-0002" in r["citations"]["alerts"]
    # the guard at the nearby guard post is reported, with why it was not flagged
    assert "not flagged: recognised on-duty security guard" in r["answer"]


def test_what_happened_after_midnight(bot):
    r = ask(bot, "What happened after midnight?")
    assert r["intent"] == "time"
    assert "14 frames" in r["answer"] and "7 alerts" in r["answer"]
    # every event reported happened after midnight ...
    import re
    times = [re.match(r"(?:\w+ alert at )?(\d\d):\d\d", f["text"]).group(1) for f in r["facts"]]
    assert all(int(h) < 6 for h in times), times
    # ... but may cite earlier evidence: loitering began 23:56 (F29), plate read 19:30 (F19)
    assert {29, 19} <= set(r["citations"]["frames"])
    assert "storage yard" in r["answer"] and "drove away" in r["answer"]


def test_show_all_suspicious_events(bot):
    r = ask(bot, "Show all suspicious events")
    assert r["answer"].startswith("5 security alerts forming 1 incident, plus 3 flight-safety alerts")
    assert r["citations"]["alerts"] == [f"ALT-{i:04d}" for i in range(1, 9)]
    assert "route: street outside main gate -> main gate -> north perimeter fence -> storage yard" in r["answer"]


def test_show_all_truck_events(bot):
    r = ask(bot, "Show all truck events")
    assert "2 matching objects" in r["answer"] and "in 12 frames" in r["answer"]


def test_one_sentence_summary(bot):
    s = bot.summarize()
    one = s["one_sentence"]
    assert one.count(".") <= 2 and one.endswith(".")
    for must in ("9 simulated drone sorties", "10 objects", "red sedan seen 3 times", "person in dark hoodie",
                 "5 security alerts, 4 critical", "3 flight-safety alerts"):
        assert must in one
    assert s["intent"] == "summary" and s["citations"]["alerts"]


# ---- never invent ---------------------------------------------------------------------

@pytest.mark.parametrize("q", ["Did a green helicopter land?", "Was there a bicycle?", "Did the white van show up?",
                               "How many times did the black SUV appear?"])
def test_unknown_objects_get_no_record(bot, q):
    r = ask(bot, q)
    assert r["found"] is False and "no record" in r["answer"].lower()
    assert r["citations"]["frames"] == []


def test_time_with_nothing_recorded(bot):
    r = ask(bot, "What happened between 3am and 5am?")
    assert r["answer"].startswith("Nothing was recorded")


def test_every_citation_points_at_real_frames(bot, svc):
    total = svc.summary()["frames"]
    for q in ["What objects were detected?", "Show all suspicious events", "What happened at the storage yard?",
              "Where did the person in the hoodie go?", "What was the drone's highest altitude?"]:
        r = ask(bot, q)
        assert all(1 <= f <= total for f in r["citations"]["frames"])


# ---- parsing ---------------------------------------------------------------------------

@pytest.mark.parametrize("q,start,end", [
    ("after midnight", "2026-12-22 00:00", None),
    ("after 10 pm", "2026-12-21 22:00", None),
    ("after 1am", "2026-12-22 01:00", None),
    ("before noon", None, "2026-12-21 12:00"),
    ("between 23:00 and 00:30", "2026-12-21 23:00", "2026-12-22 00:30"),
    ("between 10am and 11:30am", "2026-12-21 10:00", "2026-12-21 11:30"),
])
def test_time_parsing_maps_onto_session(bot, q, start, end):
    p = bot.parse(f"what happened {q}?")
    fmt = lambda d: d.strftime("%Y-%m-%d %H:%M") if d else None
    assert (fmt(p.start), fmt(p.end)) == (start, end)


def test_entity_parsing(bot):
    p = bot.parse("How many times did the blue Ford F-150 come in?")
    assert (p.colors, p.make, p.model) == (["blue"], "Ford", "F150")
    p = bot.parse("Who was standing near the guard post at night?")
    assert p.zones == ["guard_post"] and p.near and p.night and p.roles == []
    p = bot.parse("Did the security guard leave?")
    assert p.roles == ["security_guard"]


def test_follow_up_reuses_subject(bot):
    history = [{"role": "user", "content": "Tell me about the person in the dark hoodie"},
               {"role": "assistant", "content": "..."}]
    r = ask(bot, "Where did they go?", history=history)
    assert r["intent"] == "path" and "north perimeter fence" in r["answer"]


def test_follow_up_resolves_to_subject_of_previous_answer(bot):
    """'Was anyone loitering?' names nobody; 'they' must be the person the answer was about."""
    first = ask(bot, "Was anyone loitering near the gate?")
    history = [{"role": "user", "content": "Was anyone loitering near the gate?"},
               {"role": "assistant", "content": first["answer"]}]
    r = ask(bot, "Where did they go after that?", history=history)
    assert r["answer"].startswith("The person in dark hoodie went: street outside main gate -> main gate")
    assert "grey jacket" not in r["answer"] and "gardener" not in r["answer"]


def test_input_validation(bot):
    with pytest.raises(ValueError):
        bot.ask("   ")
    with pytest.raises(ValueError):
        bot.ask("x" * 501)


# ---- Gemini path, grounding check and fallbacks (stand-in models) ---------------------------

def test_llm_answer_used_when_grounded(svc):
    seen = {}

    def good(system, prompt):
        seen["system"], seen["prompt"] = system, prompt
        return "Yes - a person in a dark hoodie loitered at the main gate from 23:56 to 00:11 [F29, F30, F31, F32] [ALT-0002]."

    r = SecurityAssistant(svc.index, svc.session_id, llm=good).ask("Was anyone loitering near the gate?")
    assert r["mode"] == "gemini" and r["grounding"]["passed"] and r["warning"] is None
    assert "Use only the FACTS" in seen["system"]
    assert "DIRECT ANSWER" in seen["prompt"] and "[F29, F30, F31, F32, ALT-0002]" in seen["prompt"]


def test_llm_answer_with_invented_citation_is_rejected(svc):
    def liar(system, prompt):
        return "A second intruder appeared at the garage [F99] and was flagged [ALT-0042]."

    r = SecurityAssistant(svc.index, svc.session_id, llm=liar).ask("Was anyone loitering near the gate?")
    assert r["mode"] == "rule_based" and not r["grounding"]["passed"]
    assert set(r["grounding"]["unknown_citations"]) == {"F99", "ALT-0042"}
    assert "discarded" in r["warning"] and r["answer"].startswith("Yes. Person in dark hoodie")
    assert r["rejected_llm_answer"].startswith("A second intruder")


def test_llm_cites_real_frame_not_in_retrieved_facts_is_rejected(svc):
    """Frame 2 exists, but it is not evidence for this question."""
    r = SecurityAssistant(svc.index, svc.session_id, llm=lambda s, p: "The intruder arrived in frame 2.").ask(
        "Was anyone loitering near the gate?")
    assert r["mode"] == "rule_based" and r["grounding"]["unknown_citations"] == ["F2"]


def test_llm_failure_falls_back(svc):
    def down(system, prompt):
        raise LLMError("ServiceUnavailable: 503")

    r = SecurityAssistant(svc.index, svc.session_id, llm=down).ask("What objects were detected?")
    assert r["mode"] == "rule_based" and "503" in r["warning"]
    assert r["answer"].startswith("10 distinct objects")


def test_llm_not_called_when_nothing_found(svc):
    calls = []
    bot = SecurityAssistant(svc.index, svc.session_id, llm=lambda s, p: calls.append(1) or "made up")
    r = bot.ask("Did a green helicopter land?")
    assert calls == [] and "no record" in r["answer"].lower()


def test_no_key_means_rule_based(svc, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    bot = SecurityAssistant(svc.index, svc.session_id)
    assert bot.mode == "rule_based"


def test_bad_key_setup_reported_not_crashing(svc, monkeypatch):
    import skysentinel.ai_assistant as mod

    def broken(*a, **k):
        raise LLMError("google-genai is not installed")

    monkeypatch.setattr(mod, "GeminiClient", broken)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    r = SecurityAssistant(svc.index, svc.session_id).ask("What objects were detected?")
    assert r["mode"] == "rule_based" and "not installed" in r["warning"]


# ---- API -----------------------------------------------------------------------------------

@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr(service_module, "_service", MonitoringService("sqlite://"))
    from main import app
    with TestClient(app) as c:
        yield c


def test_api_ask_and_summary(client):
    r = client.post("/api/assistant/ask", json={"question": "How many times did the blue Ford F150 appear?"})
    assert r.status_code == 200 and "2 separate appearances" in r.json()["answer"]
    s = client.get("/api/assistant/summary").json()
    assert s["one_sentence"].startswith("Across 9 simulated drone sorties")
    assert client.get("/health").json()["assistant_mode"] == "rule_based"
    assert client.post("/api/assistant/ask", json={"question": ""}).status_code == 422


def test_api_assistant_sees_frames_added_live(client):
    client.post("/api/frames", json={"description": "A silver SUV enters through the main gate.", "zone_id": "main_gate"})
    r = client.post("/api/assistant/ask", json={"question": "How many times did the silver SUV appear?"}).json()
    assert r["found"] and "1 separate appearance" in r["answer"]

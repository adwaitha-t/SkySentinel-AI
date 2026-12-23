"""Smoke tests for the Streamlit dashboard: every page renders without an exception and the
interactive controls (search presets, assistant, frame form) work. Uses Streamlit's AppTest,
which runs the real script in-process against the simulated session."""
import os

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = ["Overview", "Live Monitor", "Alerts", "Event Timeline", "Detection Log", "Tracked Objects",
         "Drone Telemetry", "Frame Search", "AI Assistant", "Add a Frame"]
ROOT = os.path.dirname(os.path.dirname(__file__))


@pytest.fixture()
def app(monkeypatch, tmp_path):
    monkeypatch.setenv("API_BASE_URL", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'dash.db'}")
    at = AppTest.from_file(os.path.join(ROOT, "dashboard.py"), default_timeout=60)
    at.run()
    assert not at.exception
    return at


def goto(at, page):
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, f"{page}: {at.exception}"
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(app, page):
    goto(app, page)
    text = " ".join(m.value for m in app.markdown)
    assert "SIMULATED" in text                       # every page says the data is simulated


def test_search_presets(app):
    goto(app, "Frame Search")
    found = {}
    for label in ["All truck events", "After midnight", "People at the gate", "Frames with alerts"]:
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception, label
        found[label] = next(m.value for m in app.markdown if "frames** match" in m.value)
    assert found["All truck events"].startswith("**12 frames**")          # matches the ground truth


def test_assistant_answers_with_citations(app):
    goto(app, "AI Assistant")
    app.chat_input[0].set_value("Was anyone loitering near the gate?").run()
    assert not app.exception
    answers = [m.value for m in app.markdown if "ALT-0002" in m.value]
    assert answers, "loitering answer should cite ALT-0002"


def test_add_frame_raises_alert(app):
    goto(app, "Add a Frame")
    app.text_area[0].set_value("A person in a black jacket is climbing the north perimeter fence.")
    zone = next(s for s in app.selectbox if s.label == "Zone")
    zone.set_value("north_fence")
    next(b for b in app.button if b.label == "Analyse frame").click()
    app.run()
    assert not app.exception
    assert any("analysed" in s.value for s in app.success)
    assert any("Intrusion" in m.value or "restricted" in m.value.lower() for m in app.markdown)


def test_streamlit_cloud_secrets_reach_the_agent(monkeypatch, tmp_path):
    """On Streamlit Cloud credentials live in st.secrets; the dashboard copies them into the
    environment the agent reads. A variable that is already set is not overwritten."""
    monkeypatch.setenv("API_BASE_URL", "")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'dash.db'}")
    monkeypatch.delenv("SS_TEST_SECRET", raising=False)
    monkeypatch.setenv("SS_TEST_PRESET", "from-env")
    at = AppTest.from_file(os.path.join(ROOT, "dashboard.py"), default_timeout=60)
    at.secrets["SS_TEST_SECRET"] = "from-secrets"
    at.secrets["SS_TEST_PRESET"] = "from-secrets"
    at.run()
    assert not at.exception
    assert os.environ["SS_TEST_SECRET"] == "from-secrets"
    assert os.environ["SS_TEST_PRESET"] == "from-env"
    os.environ.pop("SS_TEST_SECRET", None)

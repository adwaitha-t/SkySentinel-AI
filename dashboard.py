"""SkySentinel AI - security operations dashboard (Streamlit).

Run:  streamlit run dashboard.py
With API_BASE_URL set it talks to the FastAPI backend; otherwise it runs the agent
in-process (single-service deploy).
"""
from __future__ import annotations

import html
import math
import time
from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import os

def _secrets_to_env():
    """Streamlit Community Cloud keeps credentials in st.secrets; the agent reads environment
    variables. Copy top-level secrets across (an env var that is already set wins)."""
    try:
        for k, v in st.secrets.items():
            if isinstance(v, (str, int, float)) and not os.environ.get(k):
                os.environ[k] = str(v)
    except Exception:          # no secrets file: local run or Render, env vars are used directly
        pass


_secrets_to_env()

from skysentinel.client import ClientError, make_client  # noqa: E402

st.set_page_config(page_title="SkySentinel AI", page_icon="🛰️", layout="wide", initial_sidebar_state="auto")

# ---- design tokens (dark mode; status colours reserved for severity, always with a label) ----
SURFACE, TEXT, TEXT2, GRID = "#1a1d22", "#efefef", "#9c9c9c", "#2b2f36"
SEV = {"critical": "#dc3c3d", "high": "#f18a59", "medium": "#fbb315", "low": "#0aac23"}
SEV_ORDER = ["critical", "high", "medium", "low"]
CAT = {"vehicle": "#338ced", "person": "#e76624", "animal": "#00a888"}   # first three validated slots
ACCENT = "#338ced"

st.markdown(f"""
<style>
  .block-container {{ padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1500px; }}
  h1, h2, h3 {{ letter-spacing: -0.01em; }}
  .ss-title {{ display:flex; align-items:center; gap:.8rem; margin-bottom:.2rem; }}
  .ss-title h1 {{ margin:0; font-size:1.7rem; }}
  .pill {{ display:inline-block; padding:.15rem .55rem; border-radius:999px; font-size:.72rem; font-weight:600;
          letter-spacing:.04em; border:1px solid {GRID}; color:{TEXT2}; background:#15181c; }}
  .pill-sim {{ color:#fbb315; border-color:#5a4512; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(140px, 1fr)); gap:.75rem; margin-bottom:.4rem; }}
  .kpi {{ background:{SURFACE}; border:1px solid {GRID}; border-radius:12px; padding:.85rem 1rem; height:100%; }}
  .kpi .label {{ color:{TEXT2}; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; }}
  .kpi .value {{ font-size:1.7rem; font-weight:700; margin-top:.15rem; }}
  .kpi .sub {{ color:{TEXT2}; font-size:.78rem; }}
  .card {{ background:{SURFACE}; border:1px solid {GRID}; border-radius:12px; padding:1rem 1.1rem; margin-bottom:.8rem; }}
  .alert-card {{ border-left:5px solid var(--sev); }}
  .sev {{ display:inline-block; padding:.1rem .5rem; border-radius:6px; font-size:.72rem; font-weight:700;
          color:#111; background:var(--sev); text-transform:uppercase; letter-spacing:.05em; }}
  .muted {{ color:{TEXT2}; font-size:.85rem; }}
  .rec {{ background:#15212f; border:1px solid #23415f; border-radius:8px; padding:.55rem .75rem; margin-top:.55rem; font-size:.9rem; }}
  .summary {{ background:linear-gradient(90deg,#16263a,#1a1d22); border:1px solid #23415f; border-radius:12px;
              padding:1rem 1.2rem; font-size:1.02rem; line-height:1.5; }}
  .cam {{ position:relative; border-radius:12px; overflow:hidden; border:1px solid {GRID}; min-height:330px;
          font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .cam.EO {{ background: radial-gradient(ellipse at 50% 40%, #2c4057 0%, #18222e 55%, #0d1117 100%); }}
  .cam.IR {{ background: radial-gradient(ellipse at 50% 40%, #3a3f3a 0%, #1f231f 55%, #0b0d0b 100%); }}
  .cam .hud {{ position:absolute; font-size:.78rem; color:#d8ffe0; text-shadow:0 0 4px #000; }}
  .cam .tl {{ top:10px; left:12px; }} .cam .tr {{ top:10px; right:12px; text-align:right; }}
  .cam .bl {{ bottom:10px; left:12px; right:12px; }}
  .cam .cross {{ position:absolute; top:50%; left:50%; width:70px; height:70px; margin:-35px 0 0 -35px;
                 border:1px solid rgba(216,255,224,.55); border-radius:50%; }}
  .cam .cross:before, .cam .cross:after {{ content:""; position:absolute; background:rgba(216,255,224,.55); }}
  .cam .cross:before {{ left:50%; top:-14px; bottom:-14px; width:1px; }}
  .cam .cross:after {{ top:50%; left:-14px; right:-14px; height:1px; }}
  .cam .boxes {{ position:absolute; top:62px; left:12px; right:12px; display:flex; flex-wrap:wrap; gap:8px; }}
  .bbox {{ border:2px solid var(--c); border-radius:4px; padding:.25rem .45rem; font-size:.74rem;
           background:rgba(0,0,0,.45); color:#fff; }}
  .caption {{ background:rgba(0,0,0,.6); border-radius:8px; padding:.5rem .7rem; color:#fff; font-family:inherit;
              font-size:.86rem; margin-top:.4rem; }}
  .rec-dot {{ display:inline-block; width:9px; height:9px; border-radius:50%; background:#dc3c3d; margin-right:5px; }}
  .chip {{ display:inline-block; padding:.12rem .5rem; margin:.1rem .2rem .1rem 0; border-radius:999px;
           background:#15212f; border:1px solid #23415f; font-size:.75rem; color:#cfe3ff; }}
  div[data-testid="stSidebarNav"] {{ display:none; }}
</style>
""", unsafe_allow_html=True)


# ---- data access ------------------------------------------------------------------

@st.cache_resource(show_spinner="Starting the agent and indexing the simulated session...")
def get_client():
    return make_client()


def api(fn_name: str, *args, **kwargs):
    """Call the client; show a readable error instead of a stack trace."""
    try:
        return getattr(get_client(), fn_name)(*args, **kwargs)
    except ClientError as exc:
        st.error(str(exc))
        st.stop()


@st.cache_data(ttl=300, show_spinner=False)
def cached(fn_name: str, version: int, *args, **kwargs):
    return getattr(get_client(), fn_name)(*args, **kwargs)


def data(fn_name: str, *args, **kwargs):
    try:
        return cached(fn_name, st.session_state.get("version", 0), *args, **kwargs)
    except ClientError as exc:
        st.error(str(exc))
        st.stop()


def invalidate():
    st.session_state["version"] = st.session_state.get("version", 0) + 1


def ts(s) -> datetime:
    return pd.to_datetime(s).to_pydatetime()


def hm(s) -> str:
    return ts(s).strftime("%H:%M")


def esc(s) -> str:
    return html.escape(str(s))


def zone_names() -> dict:
    return {z["zone_id"]: z["name"] for z in data("zones")}


def fig_style(fig: go.Figure, height: int = 320, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=36, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT, size=12), showlegend=legend,
        legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT2)),
        hoverlabel=dict(bgcolor="#0f1216", bordercolor=GRID, font=dict(color=TEXT)),
        title=dict(font=dict(size=14, color=TEXT), x=0, xanchor="left"),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=TEXT2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=TEXT2))
    return fig


def kpi_row(items):
    """KPI tiles in a CSS grid that re-flows to fewer columns on narrow screens."""
    st.markdown('<div class="kpi-grid">' + "".join(
        f'<div class="kpi"><div class="label">{esc(l)}</div><div class="value">{esc(v)}</div>'
        f'<div class="sub">{esc(s_)}</div></div>' for l, v, s_ in items) + "</div>", unsafe_allow_html=True)




def sev_badge(sev: str) -> str:
    return f'<span class="sev" style="--sev:{SEV.get(sev, "#888")}">{esc(sev)}</span>'


def alert_card(a: dict, show_frames: bool = True, key_prefix: str = "a"):
    zn = zone_names().get(a.get("zone_id"), a.get("zone_id") or "")
    inc = f' · <span class="chip">{esc(a["incident_id"])}</span>' if a.get("incident_id") else ""
    st.markdown(
        f'<div class="card alert-card" style="--sev:{SEV.get(a["severity"], "#888")}">'
        f'{sev_badge(a["severity"])} &nbsp;<b>{esc(a["title"])}</b>'
        f'<div class="muted">{esc(a["alert_id"])} · raised {hm(a["created_at"])} · {esc(a["rule_id"])}'
        f'{" · " + esc(zn) if zn else ""}{inc} · confidence {a["confidence"]:.0%}</div>'
        f'<div style="margin-top:.45rem">{esc(a["description"])}</div>'
        f'<div class="rec"><b>Recommended action:</b> {esc(a["recommendation"])}</div></div>',
        unsafe_allow_html=True)
    if show_frames:
        with st.expander(f"Why this alert · supporting frames ({len(a['frame_ids'])})"):
            st.markdown("**Evidence**\n" + "\n".join(f"- {esc(e)}" for e in a["evidence"]))
            st.markdown("**History**\n" + "\n".join(f"- {esc(h)}" for h in a["history"]))
            frames = api("alert", a["alert_id"])["frames"]
            st.dataframe(pd.DataFrame([{"frame": f["frame_id"], "time": ts(f["timestamp"]).strftime("%d %b %H:%M"),
                                        "zone": zone_names().get(f["zone_id"], f["zone_id"]),
                                        "caption": f["description"]} for f in frames]),
                         hide_index=True, width="stretch")


def frames_table(frames: list[dict]):
    zn = zone_names()
    rows = [{"frame": f["frame_id"], "time": ts(f["timestamp"]).strftime("%d %b %H:%M"),
             "zone": zn.get(f["zone_id"], f["zone_id"]), "camera": f["camera"],
             "objects": ", ".join(d["label"] for d in f["detections"]) or "-",
             "alerts": ", ".join(f["alert_ids"]) or "", "caption": f["description"],
             "alt (m)": f["altitude_m"], "battery %": f["battery_pct"]} for f in frames]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"caption": st.column_config.TextColumn(width="large")})


# ---- sidebar ------------------------------------------------------------------------

PAGES = ["Overview", "Live Monitor", "Alerts", "Event Timeline", "Detection Log", "Tracked Objects",
         "Drone Telemetry", "Frame Search", "AI Assistant", "Add a Frame"]

with st.sidebar:
    st.markdown("### 🛰️ SkySentinel AI")
    st.caption("Drone security analyst agent")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed", key="page")
    st.divider()
    summary = data("summary")
    st.markdown(f'<span class="pill pill-sim">SIMULATED DATA</span>', unsafe_allow_html=True)
    st.caption(f"{summary['property_name']}")
    st.caption(f"Session `{summary['session_id']}`")
    st.caption(f"Agent: {get_client().mode} · Assistant: "
               f"{'Gemini' if summary.get('assistant_mode') == 'gemini' else 'rule-based (no Gemini key)'}")
    st.caption(f"Detector: {summary['detector']} · Search: {'FTS5' if summary.get('fts_enabled') else 'LIKE'}")
    with st.expander("Session controls"):
        det = st.selectbox("Detector", ["simulated", "caption"], index=["simulated", "caption"].index(summary["detector"]),
                           help="simulated = structured detections; caption = parse the text captions only")
        if st.button("Rebuild session", width="stretch",
                     help="Re-run the whole simulated day through the pipeline. Frames you added are removed."):
            api("reset", det)
            invalidate()
            st.session_state.pop("chat", None)
            st.rerun()


def header(title: str, subtitle: str = ""):
    st.markdown(f'<div class="ss-title"><h1>{esc(title)}</h1><span class="pill pill-sim">SIMULATED FEED</span></div>',
                unsafe_allow_html=True)
    if subtitle:
        st.caption(subtitle)


# ---- pages ------------------------------------------------------------------------------

def page_overview():
    header("Security Operations Overview",
           f"{ts(summary['start']).strftime('%d %b %H:%M')} – {ts(summary['end']).strftime('%d %b %H:%M')} · "
           f"text captions + telemetry from a simulated docked drone")
    s = data("session_summary")
    st.markdown(f'<div class="summary">🧠 <b>AI session summary</b> '
                f'<span class="muted">({esc(s["mode"].replace("_", "-"))})</span><br>{esc(s["one_sentence"])}</div>',
                unsafe_allow_html=True)
    st.write("")
    sev = summary.get("alerts_by_severity", {})
    kpi_row([
        ("Frames indexed", summary["frames"], f"{summary['sorties']} sorties"),
        ("Objects tracked", summary["unique_objects"], f"{summary['detections']} detections"),
        ("Alerts", summary["alerts"], f"{sev.get('critical', 0)} critical · {sev.get('high', 0)} high"),
        ("Incidents", summary["incidents"], "linked alert groups"),
        ("Events logged", summary["events"], "entries, exits, dwell, links"),
        ("Per-frame latency", f"{summary['avg_frame_latency_ms']:.2f} ms", "detect → track → alert"),
    ])
    st.write("")

    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(property_map(), width="stretch", config={"displayModeBar": False})
    with right:
        alerts = data("alerts")
        counts = {s_: sum(1 for a in alerts if a["severity"] == s_) for s_ in SEV_ORDER}
        fig = go.Figure(go.Bar(x=[counts[s_] for s_ in SEV_ORDER], y=[s_.title() for s_ in SEV_ORDER], orientation="h",
                               marker=dict(color=[SEV[s_] for s_ in SEV_ORDER], cornerradius=4),
                               text=[counts[s_] for s_ in SEV_ORDER], textposition="outside",
                               textfont=dict(color=TEXT), hovertemplate="%{y}: %{x} alerts<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title="Alerts by severity", bargap=0.45)
        st.plotly_chart(fig_style(fig, 220, legend=False), width="stretch", config={"displayModeBar": False})
        st.markdown("**Latest critical alerts**")
        for a in [a for a in reversed(alerts) if a["severity"] == "critical"][:3]:
            st.markdown(f'{sev_badge(a["severity"])} <b>{hm(a["created_at"])}</b> {esc(a["title"])}',
                        unsafe_allow_html=True)
    st.plotly_chart(activity_chart(), width="stretch", config={"displayModeBar": False})


def _xy(lat, lon, lat0, lon0):
    return ((lon - lon0) * 111_320 * math.cos(math.radians(lat0)), (lat - lat0) * 111_320)


def property_map() -> go.Figure:
    zones = data("zones")
    dock = next(z for z in zones if z["zone_id"] == "dock")
    lat0, lon0 = dock["lat"], dock["lon"]
    fig = go.Figure()
    for z in zones:
        x, y = _xy(z["lat"], z["lon"], lat0, lon0)
        r = z["radius_m"]
        color = "#dc3c3d" if z["restricted"] else ("#5f6672" if z["on_property"] else "#3d424a")
        fig.add_shape(type="circle", x0=x - r, x1=x + r, y0=y - r, y1=y + r, line=dict(color=color, width=1.5,
                      dash="dot" if not z["on_property"] else "solid"),
                      fillcolor="rgba(220,60,61,0.10)" if z["restricted"] else "rgba(150,160,175,0.05)")
        short = {"street_front": "Street (public)", "dock": "Dock", "north_fence": "North fence"}.get(
            z["zone_id"], z["name"].replace(" (rooftop)", ""))
        fig.add_annotation(x=x + (r + 4 if z["zone_id"] in ("guard_post", "garage") else 0),
                           y=y + (0 if z["zone_id"] in ("guard_post", "garage") else r + 6),
                           xanchor="left" if z["zone_id"] in ("guard_post", "garage") else "center",
                           text=short + (" ⛔" if z["restricted"] else ""),
                           showarrow=False, font=dict(size=10, color=TEXT2))
    tel = data("telemetry")
    pts = [_xy(t["lat"], t["lon"], lat0, lon0) for t in tel]
    fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines+markers", name="Drone position",
                             line=dict(color="rgba(51,140,237,0.35)", width=1.5),
                             marker=dict(size=6, color=ACCENT),
                             text=[f"F{t['frame_id']} {hm(t['timestamp'])} · alt {t['altitude_m']:.0f} m" for t in tel],
                             hovertemplate="%{text}<extra></extra>"))
    alerts = [a for a in data("alerts") if a["zone_id"]]
    zmap = {z["zone_id"]: z for z in zones}
    for sev_ in SEV_ORDER:
        group = [a for a in alerts if a["severity"] == sev_ and a["zone_id"] in zmap]
        if not group:
            continue
        xy = [_xy(zmap[a["zone_id"]]["lat"], zmap[a["zone_id"]]["lon"], lat0, lon0) for a in group]
        fig.add_trace(go.Scatter(x=[p[0] + (i % 3 - 1) * 5 for i, p in enumerate(xy)], y=[p[1] for p in xy],
                                 mode="markers", name=f"{sev_.title()} alert",
                                 marker=dict(size=15, color=SEV[sev_], symbol="diamond", line=dict(color=SURFACE, width=2)),
                                 text=[f"{a['alert_id']} {hm(a['created_at'])} · {a['title']}" for a in group],
                                 hovertemplate="%{text}<extra></extra>"))
    xs = [_xy(z["lat"], z["lon"], lat0, lon0)[0] for z in zones]
    ys = [_xy(z["lat"], z["lon"], lat0, lon0)[1] for z in zones]
    pad = 45
    fig.update_xaxes(title="metres east of dock", range=[min(xs) - pad - 40, max(xs) + pad + 40], showgrid=False,
                     constrain="domain")
    fig.update_yaxes(title="metres north of dock", range=[min(ys) - pad, max(ys) + pad], showgrid=False,
                     scaleanchor="x", scaleratio=1)
    fig.update_layout(title="Property map · zones, drone positions and alert locations")
    fig = fig_style(fig, 540)
    fig.update_layout(legend=dict(orientation="h", y=-0.14, x=0), margin=dict(l=10, r=10, t=36, b=40))
    return fig


def activity_chart() -> go.Figure:
    events = data("events")
    alerts = data("alerts")
    labels = {"first_sighting": "New object", "vehicle_entry": "Vehicle entry", "vehicle_exit": "Vehicle exit",
              "repeat_appearance": "Repeat appearance", "person_vehicle_link": "Person ↔ vehicle",
              "zone_transition": "Zone change", "dwell": "Dwell"}
    rows = list(labels.values())
    fig = go.Figure()
    df = pd.DataFrame(events)
    if not df.empty:
        df["t"] = pd.to_datetime(df["timestamp"])
        df["row"] = df["event_type"].map(labels).fillna(df["event_type"])
        fig.add_trace(go.Scatter(x=df["t"], y=df["row"], mode="markers", name="Event",
                                 marker=dict(size=9, color="#7f8a99", line=dict(color=SURFACE, width=2)),
                                 text=df["description"], hovertemplate="%{x|%H:%M} · %{text}<extra></extra>"))
    for sev_ in SEV_ORDER:
        g = [a for a in alerts if a["severity"] == sev_]
        if g:
            fig.add_trace(go.Scatter(x=[ts(a["created_at"]) for a in g], y=["Alert raised"] * len(g), mode="markers",
                                     name=f"{sev_.title()} alert",
                                     marker=dict(size=13, color=SEV[sev_], symbol="diamond", line=dict(color=SURFACE, width=2)),
                                     text=[f"{a['alert_id']} · {a['title']}" for a in g],
                                     hovertemplate="%{x|%H:%M} · %{text}<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(rows)) + ["Alert raised"])
    fig.update_layout(title="Activity across the session · what the agent concluded, and when")
    return fig_style(fig, 340)


def camera_view(f: dict) -> str:
    t_ = f
    boxes = "".join(f'<span class="bbox" style="--c:{CAT.get(d["category"], "#888")}">{esc(d["label"])} · '
                    f'{esc(d["action"].replace("_", " "))} · {d["confidence"]:.0%}</span>' for d in f["detections"])
    if not boxes:
        boxes = '<span class="bbox" style="--c:#5f6672">no objects detected</span>'
    zn = zone_names().get(f["zone_id"], f["zone_id"])
    return (f'<div class="cam {esc(f["camera"])}"><div class="cross"></div>'
            f'<div class="hud tl"><span class="rec-dot"></span>{esc(f["camera"])} · {esc(f["sortie_id"])} · F{f["frame_id"]}<br>'
            f'{ts(f["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")}</div>'
            f'<div class="hud tr">ALT {t_["altitude_m"]:.0f} m · SPD {t_["speed_mps"]:.1f} m/s<br>'
            f'HDG {t_["heading_deg"]:.0f}° · BAT {t_["battery_pct"]:.0f}% · {esc(t_["flight_mode"])}</div>'
            f'<div class="boxes">{boxes}</div>'
            f'<div class="hud bl">⌖ {esc(zn)} · {t_["lat"]:.5f}, {t_["lon"]:.5f}'
            f'<div class="caption">“{esc(f["description"])}”</div></div></div>')


def page_live():
    header("Live Monitor", "Step through the feed frame by frame, or replay it as it arrived. "
                           "There is no real video: each frame is a text caption plus telemetry.")
    tel = data("telemetry")
    ids = [t["frame_id"] for t in tel]
    if not ids:
        st.info("No frames yet.")
        return
    if "live_frame" not in st.session_state or st.session_state["live_frame"] not in ids:
        st.session_state["live_frame"] = ids[0]
    c1, c2, c3, c4 = st.columns([1, 1, 6, 2])
    idx = ids.index(st.session_state["live_frame"])
    if c1.button("◀ Prev", width="stretch", disabled=idx == 0):
        st.session_state["live_frame"] = ids[idx - 1]
        st.rerun()
    if c2.button("Next ▶", width="stretch", disabled=idx == len(ids) - 1):
        st.session_state["live_frame"] = ids[idx + 1]
        st.rerun()
    c3.select_slider("Frame", options=ids, key="live_frame",
                     format_func=lambda i: f"F{i} · {hm(tel[ids.index(i)]['timestamp'])}", label_visibility="collapsed")
    replay = c4.button("⏵ Replay from here", width="stretch", type="primary")
    area = st.empty()
    if replay:
        for fid in ids[ids.index(st.session_state["live_frame"]):]:
            with area.container():
                render_frame(fid, compact=True)
            time.sleep(0.9)
        st.session_state["replayed_to"] = ids[-1]
    else:
        with area.container():
            render_frame(st.session_state["live_frame"])


def render_frame(fid: int, compact: bool = False):
    f = data("frame", fid)
    left, right = st.columns([3, 2])
    with left:
        st.markdown(camera_view(f), unsafe_allow_html=True)
        st.caption("Simulated frame: the caption stands in for what a vision model would report about the image.")
    with right:
        m = st.columns(3)
        m[0].metric("Altitude", f"{f['altitude_m']:.0f} m")
        m[1].metric("Battery", f"{f['battery_pct']:.0f}%")
        m[2].metric("Wind", f"{f['wind_speed_mps']:.1f} m/s")
        st.markdown("**Detections**")
        if f["detections"]:
            st.dataframe(pd.DataFrame([{"object": d["label"], "action": d["action"].replace("_", " "),
                                        "track": d["track_id"], "matched by": d["match_basis"],
                                        "conf": f"{d['confidence']:.0%}"} for d in f["detections"]]),
                         hide_index=True, width="stretch")
        else:
            st.caption("Nothing detected in this frame.")
        evs = [e for e in data("events") if fid in e["frame_ids"] and e["frame_ids"][-1] == fid]
        if evs:
            st.markdown("**What the agent concluded**")
            for e in evs:
                st.markdown(f"- {esc(e['description'])}")
        # alerts that cite this frame and had already been raised by this moment. The index keeps
        # each alert's latest state, so say so: its text may include later frames.
        for a in data("alerts"):
            if a["alert_id"] not in f["alert_ids"] or ts(a["created_at"]) > ts(f["timestamp"]):
                continue
            if ts(a["created_at"]) == ts(f["timestamp"]):
                st.caption(f"Alert raised on this frame · latest status shown (last updated {hm(a['updated_at'])})")
                alert_card(a, show_frames=False)
            else:
                st.markdown(f'{sev_badge(a["severity"])} ongoing since {hm(a["created_at"])}: {esc(a["title"])} '
                            f'<span class="muted">({esc(a["alert_id"])})</span>', unsafe_allow_html=True)


def page_alerts():
    header("Security Alerts", "Every alert states its rule, its evidence, the frames behind it and a recommended action.")
    alerts = data("alerts")
    c1, c2 = st.columns([3, 2])
    sel = c1.multiselect("Severity", SEV_ORDER, default=SEV_ORDER)
    kind = c2.selectbox("Type", ["All", "Security (people & vehicles)", "Flight safety"])
    shown = [a for a in alerts if a["severity"] in sel and (
        kind == "All" or (kind.startswith("Security") and a["track_ids"]) or (kind == "Flight safety" and not a["track_ids"]))]
    st.caption(f"{len(shown)} of {len(alerts)} alerts · newest last · grouped incidents share an INC tag")
    for a in shown:
        alert_card(a)
    with st.expander("Alert rules in force"):
        for k, v in data("rules").items():
            st.markdown(f"- **{k}** — {esc(v)}")


def page_timeline():
    header("Event Timeline", "Higher-level events the intelligence engine derived across frames.")
    tracks = data("tracks")
    fig = go.Figure()
    for t in tracks:
        sm = t["summary"]
        spans = ([(v["start"], v["end"]) for v in sm["visit_log"]] if sm["visit_log"]
                 else [(t["first_seen"], t["last_seen"])])
        for a, b in spans:
            a_, b_ = ts(a), ts(b)
            if b_ - a_ < timedelta(minutes=4):
                b_ = a_ + timedelta(minutes=4)          # keep single sightings visible
            fig.add_trace(go.Bar(base=[a_], x=[(b_ - a_).total_seconds() * 1000], y=[t["display_name"]], orientation="h",
                                 marker=dict(color=CAT[t["category"]], cornerradius=4), showlegend=False,
                                 hovertemplate=f"{esc(t['display_name'])}<br>{a_:%H:%M}–{ts(b):%H:%M}<extra></extra>"))
    for cat, col in CAT.items():
        fig.add_trace(go.Bar(x=[None], y=[None], marker_color=col, name=cat.title()))
    fig.update_xaxes(type="date")
    fig.update_layout(title="Object presence · visits (vehicles) and first-to-last sighting (people, animals)",
                      barmode="overlay", bargap=0.35)
    st.plotly_chart(fig_style(fig, 380), width="stretch", config={"displayModeBar": False})

    events = data("events")
    types = sorted({e["event_type"] for e in events})
    c1, c2 = st.columns([3, 2])
    sel = c1.multiselect("Event types", types, default=[t for t in types if t != "first_sighting"])
    obj = c2.text_input("Object contains", placeholder="e.g. sedan, hoodie, F150")
    tb = {t["track_id"]: t["display_name"] for t in tracks}
    rows = [{"time": ts(e["timestamp"]).strftime("%d %b %H:%M"), "type": e["event_type"],
             "object": tb.get(e["track_id"], ""), "description": e["description"],
             "frames": ", ".join(f"F{x}" for x in e["frame_ids"])}
            for e in events if e["event_type"] in sel and (not obj or obj.lower() in tb.get(e["track_id"], "").lower())]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=420,
                 column_config={"description": st.column_config.TextColumn(width="large")})


def page_detections():
    header("Object Detection Log", "Every detection with time, place, activity, confidence and how it was linked to a tracked object.")
    dets = data("detections")
    zn = zone_names()
    df = pd.DataFrame(dets)
    if df.empty:
        st.info("No detections yet.")
        return
    c1, c2 = st.columns([1, 2])
    cats = c1.multiselect("Category", ["vehicle", "person", "animal"], default=["vehicle", "person", "animal"])
    with c2:
        counts = df.groupby(["category", "subtype"]).size().reset_index(name="n").sort_values("n")
        fig = go.Figure(go.Bar(x=counts["n"], y=counts["subtype"].str.replace("_", " "), orientation="h",
                               marker=dict(color=[CAT[c] for c in counts["category"]], cornerradius=4),
                               text=counts["n"], textposition="outside", textfont=dict(color=TEXT),
                               hovertemplate="%{y}: %{x} detections<extra></extra>"))
        fig.update_layout(title="Detections by object type (colour = category)")
        st.plotly_chart(fig_style(fig, 230, legend=False), width="stretch", config={"displayModeBar": False})
    df = df[df["category"].isin(cats)]
    df["log"] = [f"{r.label[0].upper()}{r.label[1:]} {r.action.replace('_', ' ')} at {zn.get(r.zone_id, r.zone_id).lower()}, "
                 f"{ts(r.timestamp):%H:%M}." for r in df.itertuples()]
    st.dataframe(df[["frame_id", "timestamp", "log", "category", "color", "plate", "confidence", "track_id",
                     "match_basis", "source"]].rename(columns={"frame_id": "frame", "log": "log entry"}),
                 hide_index=True, width="stretch", height=480,
                 column_config={"timestamp": st.column_config.DatetimeColumn(format="DD MMM HH:mm"),
                                "confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                                "log entry": st.column_config.TextColumn(width="large")})


def page_objects():
    header("Tracked Objects", "Each real-world object the agent believes it has seen, linked across frames.")
    tracks = data("tracks")
    zn = zone_names()
    st.dataframe(pd.DataFrame([{"id": t["track_id"], "object": t["display_name"], "category": t["category"],
                                "role": (t["role"] or "").replace("_", " "), "sightings": t["sightings"],
                                "visits": t["visits"] if t["category"] == "vehicle" else None,
                                "entries": t["entries"] if t["category"] == "vehicle" else None,
                                "exits": t["exits"] if t["category"] == "vehicle" else None,
                                "longest stay (min)": t["max_dwell_minutes"],
                                "first seen": hm(t["first_seen"]), "last seen": hm(t["last_seen"])} for t in tracks]),
                 hide_index=True, width="stretch")
    choice = st.selectbox("Inspect an object", [t["track_id"] for t in tracks],
                          format_func=lambda i: next(f"{i} · {t['display_name']}" for t in tracks if t["track_id"] == i))
    t = data("track", choice)
    sm = t["summary"]
    kpi_row([
        ("Sightings", t["sightings"], f"{hm(t['first_seen'])} – {hm(t['last_seen'])}"),
        ("Visits", t["visits"] if t["category"] == "vehicle" else "–", f"{t['entries']} in · {t['exits']} out"),
        ("Longest stay", f"{t['max_dwell_minutes']:.0f} min", zn.get(sm.get("max_dwell_zone"), "")),
        ("Matched by", ", ".join(sm["match_bases"]), "plate / appearance / continuity"),
    ])
    st.write("")
    st.markdown("**Route:** " + " → ".join(esc(zn.get(z, z)) for z in sm["zone_path"]))
    if sm["linked_tracks"]:
        st.markdown("**Linked to:** " + ", ".join(f'<span class="chip">{esc(x)}</span>' for x in sm["linked_tracks"]),
                    unsafe_allow_html=True)
    if sm["visit_log"]:
        st.dataframe(pd.DataFrame([{"visit": v["number"], "from": v["start"][11:16], "to": v["end"][11:16],
                                    "minutes": v["minutes"], "entry": f"F{v['entry_frame']}" if v["entry_frame"]
                                    else ("not seen (inside)" if v["entry_inferred"] else "outside only"),
                                    "exit": f"F{v['exit_frame']}" if v["exit_frame"] else "-",
                                    "places": " → ".join(zn.get(z, z) for z in v["zones"])} for v in sm["visit_log"]]),
                     hide_index=True, width="stretch")
    st.markdown("**Events**")
    for e in t["events"]:
        st.markdown(f"- `{hm(e['timestamp'])}` {esc(e['description'])}")
    st.markdown("**Frames**")
    frames_table(t["frames"])


def page_telemetry():
    header("Drone Telemetry", "Altitude, battery, wind and speed for every frame, split by sortie.")
    tel = pd.DataFrame(data("telemetry"))
    if tel.empty:
        st.info("No telemetry yet.")
        return
    tel["t"] = pd.to_datetime(tel["timestamp"])
    kpi_row([
        ("Sorties", tel["sortie_id"].nunique(), f"{len(tel)} samples"),
        ("Altitude range", f"{tel['altitude_m'].min():.0f}–{tel['altitude_m'].max():.0f} m", "ceiling 120 m"),
        ("Lowest battery", f"{tel['battery_pct'].min():.0f}%", ""),
        ("Max wind", f"{tel['wind_speed_mps'].max():.1f} m/s", "limit 12 m/s"),
    ])

    def series(col, title, unit, limits=()):
        fig = go.Figure()
        for sid, g in tel.groupby("sortie_id", sort=False):     # separate line per sortie: no line across dock time
            fig.add_trace(go.Scatter(x=g["t"], y=g[col], mode="lines+markers", line=dict(color=ACCENT, width=2),
                                     marker=dict(size=6), name=sid, showlegend=False,
                                     customdata=g[["frame_id", "flight_mode"]],
                                     hovertemplate=f"%{{x|%H:%M}} · %{{y:.1f}} {unit} · F%{{customdata[0]}} %{{customdata[1]}}"
                                                   f"<extra>{sid}</extra>"))
        for value, label, color in limits:
            fig.add_hline(y=value, line=dict(color=color, width=1, dash="dash"),
                          annotation=dict(text=label, font=dict(color=TEXT2, size=11)), annotation_position="top left")
        fig.update_layout(title=title)
        return fig_style(fig, 260, legend=False)

    a, b = st.columns(2)
    a.plotly_chart(series("altitude_m", "Altitude (m)", "m", [(120, "120 m ceiling", SEV["high"]),
                                                             (20, "20 m patrol minimum", SEV["medium"])]),
                   width="stretch", config={"displayModeBar": False})
    b.plotly_chart(series("battery_pct", "Battery (%)", "%", [(25, "25% reserve", SEV["medium"])]),
                   width="stretch", config={"displayModeBar": False})
    a, b = st.columns(2)
    a.plotly_chart(series("wind_speed_mps", "Wind (m/s)", "m/s", [(12, "12 m/s limit", SEV["medium"])]),
                   width="stretch", config={"displayModeBar": False})
    b.plotly_chart(series("speed_mps", "Ground speed (m/s)", "m/s"), width="stretch",
                   config={"displayModeBar": False})
    st.markdown("**Flight-safety alerts**")
    flight = [x for x in data("alerts") if not x["track_ids"]]
    for x in flight:
        alert_card(x, show_frames=False)
    if not flight:
        st.caption("None.")
    with st.expander("Raw telemetry table"):
        st.dataframe(tel.drop(columns=["t"]), hide_index=True, width="stretch")


def page_search():
    header("Frame Search", "Query the frame index by object, time, place, activity, plate or free text.")
    zn = zone_names()
    quick = st.columns(5)
    presets = {
        "All truck events": {"object": "truck"},
        "After midnight": {"start": "2026-12-22T00:00:00"},
        "Storage yard (restricted)": {"zone": "storage_yard"},
        "People at the gate": {"zone": "main_gate", "category": "person"},
        "Frames with alerts": {"has_alert": True},
    }
    for col, (label, f) in zip(quick, presets.items()):
        if col.button(label, width="stretch"):
            st.session_state["search_filters"] = f
    with st.form("search"):
        c = st.columns(4)
        obj = c[0].text_input("Object", placeholder="truck, F150, sedan, hoodie, cat")
        cat = c[1].selectbox("Category", ["", "vehicle", "person", "animal"])
        color = c[2].text_input("Colour", placeholder="red")
        zone = c[3].selectbox("Zone", [""] + list(zn), format_func=lambda z: zn.get(z, "Any zone"))
        c = st.columns(4)
        action = c[0].selectbox("Activity", ["", "entering", "exiting", "parked", "circling", "standing", "pacing", "walking",
                                             "climbing", "tampering", "carrying", "unloading", "working",
                                             "exiting_vehicle", "entering_vehicle"])
        plate = c[1].text_input("Plate", placeholder="MH12 AB 4521")
        start = c[2].text_input("From (YYYY-MM-DD HH:MM)", placeholder="2026-12-22 00:00")
        end = c[3].text_input("To (YYYY-MM-DD HH:MM)", placeholder="")
        q = st.text_input("Free text", placeholder="e.g. hoodie gate, container, unloading")
        if st.form_submit_button("Search", type="primary"):
            f = {"object": obj, "category": cat, "color": color, "zone": zone, "action": action, "plate": plate, "q": q}
            for key, val in (("start", start), ("end", end)):
                if val.strip():
                    try:
                        f[key] = datetime.strptime(val.strip(), "%Y-%m-%d %H:%M").isoformat()
                    except ValueError:
                        st.error(f"'{val}' is not in YYYY-MM-DD HH:MM format.")
                        return
            st.session_state["search_filters"] = {k: v for k, v in f.items() if v}
    f = st.session_state.get("search_filters")
    if f is None:
        st.caption("Pick a preset or run a search.")
        return
    filt = dict(f)
    for key in ("start", "end"):
        if key in filt:
            filt[key] = ts(filt[key])
    res = api("frames", limit=500, **filt)
    chips = " ".join(f'<span class="chip">{esc(k)}: {esc(v)}</span>' for k, v in f.items())
    st.markdown(f"**{res['total']} frames** match {chips}", unsafe_allow_html=True)
    if res["frames"]:
        frames_table(res["frames"])
        if f.get("object"):
            ev = data("object_events", f["object"])
            if ev["events"]:
                with st.expander(f"Derived events for '{f['object']}' ({len(ev['events'])})"):
                    for e in ev["events"]:
                        st.markdown(f"- `{hm(e['timestamp'])}` {esc(e['description'])}")


SUGGESTED = ["What objects were detected?", "How many times did the blue Ford F150 appear?",
             "Was anyone loitering near the gate?", "What happened after midnight?", "Show all suspicious events",
             "Where did the person in the hoodie go?", "What was the drone's highest altitude?",
             "Did a green helicopter land?"]


def page_assistant():
    mode = summary.get("assistant_mode")
    header("AI Security Assistant",
           "Answers come only from stored observations and cite the frames [F#] and alerts behind them. "
           + ("Written by Gemini, then checked against the retrieved facts." if mode == "gemini"
              else "No Gemini key configured: answers are written by the rule-based fallback from the same facts."))
    chat = st.session_state.setdefault("chat", [])
    cols = st.columns(4)
    for i, q in enumerate(SUGGESTED):
        if cols[i % 4].button(q, key=f"sugg{i}", width="stretch"):
            st.session_state["pending_q"] = q
    if st.button("🧠 Summarise the whole session"):
        s = api("session_summary")
        chat.append({"role": "user", "content": "Summarise the whole session."})
        chat.append({"role": "assistant", "content": s["answer"], "meta": s})
    for i, m in enumerate(chat):
        with st.chat_message(m["role"], avatar="🛰️" if m["role"] == "assistant" else None):
            st.markdown(m["content"])
            meta = m.get("meta")
            if meta:
                g = meta.get("grounding", {})
                badge = "Gemini" if meta["mode"] == "gemini" else "rule-based"
                check = ("citations verified ✓" if g.get("checked") and g.get("passed")
                         else "citation check failed: fell back" if g.get("checked") else "no model output to check")
                st.caption(f"{badge} · intent: {meta['intent']} · {check}")
                if meta.get("warning"):
                    st.warning(meta["warning"])
                if meta["citations"]["alerts"] or meta["citations"]["frames"]:
                    st.markdown(" ".join(f'<span class="chip">{esc(a)}</span>' for a in meta["citations"]["alerts"])
                                + " " + " ".join(f'<span class="chip">F{x}</span>' for x in meta["citations"]["frames"][:30]),
                                unsafe_allow_html=True)
                with st.expander(f"Retrieved facts ({len(meta['facts'])})"):
                    for fct in meta["facts"]:
                        st.markdown(f"- {esc(fct['text'])}")
    q = st.chat_input("Ask about the monitoring session...") or st.session_state.pop("pending_q", None)
    if q:
        history = [{"role": m["role"], "content": m["content"]} for m in chat[-6:]]
        with st.spinner("Searching the frame index..."):
            r = api("ask", q, history)
        chat.append({"role": "user", "content": q})
        chat.append({"role": "assistant", "content": r["answer"], "meta": r})
        st.rerun()


EXAMPLES = {
    "Person loitering at the gate (night)": ("A person in a black jacket is standing at the main gate, looking at the keypad.", "main_gate"),
    "Fence climb (restricted)": ("A person in a black jacket is climbing the north perimeter fence.", "north_fence"),
    "Red sedan returns": ("A red sedan drives slowly along the street outside the main gate.", "street_front"),
    "Delivery van (benign)": ("A white van enters through the main gate.", "main_gate"),
    "Guard on patrol (benign)": ("A security guard in a hi-vis vest is walking through the storage yard.", "storage_yard"),
}


def page_ingest():
    header("Add a Frame", "Type what the camera sees. The frame goes through the same live pipeline: the caption "
                          "detector, the tracking engine, the alert rules and the index.")
    ex = st.selectbox("Start from an example", ["(write your own)"] + list(EXAMPLES))
    text0, zone0 = EXAMPLES.get(ex, ("", "main_gate"))
    zn = zone_names()
    last = data("telemetry")[-1] if data("telemetry") else None
    with st.form("ingest"):
        desc = st.text_area("Frame caption", value=text0, max_chars=1000,
                            placeholder="e.g. A blue pickup truck enters through the main gate.")
        c = st.columns(4)
        zone = c[0].selectbox("Zone", list(zn), index=list(zn).index(zone0), format_func=lambda z: zn[z])
        default_t = (ts(last["timestamp"]) + timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M") if last else ""
        when = c[1].text_input("Time (YYYY-MM-DD HH:MM)", value=default_t,
                               help="Must not be earlier than the latest frame")
        alt = c[2].number_input("Altitude (m)", 0.0, 500.0, 40.0, 1.0)
        wind = c[3].number_input("Wind (m/s)", 0.0, 60.0, 3.0, 0.5)
        go_ = st.form_submit_button("Analyse frame", type="primary")
    if go_:
        try:
            when_dt = datetime.strptime(when.strip(), "%Y-%m-%d %H:%M").isoformat() if when.strip() else None
        except ValueError:
            st.error("Time must be in YYYY-MM-DD HH:MM format.")
            return
        try:
            r = get_client().ingest(description=desc, zone_id=zone, timestamp=when_dt, altitude_m=alt, wind_speed_mps=wind)
        except ClientError as exc:
            st.error(str(exc))
            return
        invalidate()
        st.session_state["last_ingest"] = r
    r = st.session_state.get("last_ingest")
    if r:
        st.success(f"Frame F{r['frame']['frame_id']} analysed in {r['latency_ms']:.2f} ms and indexed.")
        a, b = st.columns(2)
        with a:
            st.markdown("**Detections (caption detector)**")
            if r["observations"]:
                for o in r["observations"]:
                    st.markdown(f"- {esc(o['log_line'])} <span class='muted'>· track {esc(o['track_id'])}, "
                                f"matched by {esc(o['match_basis'])}</span>", unsafe_allow_html=True)
            else:
                st.caption("No objects recognised in the caption.")
            st.markdown("**Events**")
            for e in r["events"] or []:
                st.markdown(f"- {esc(e['description'])}")
            if not r["events"]:
                st.caption("No new events.")
        with b:
            st.markdown("**Alerts**")
            for al in r["alerts"]:
                st.caption(f"{al['change']} alert")
                alert_card(al, show_frames=False)
            if not r["alerts"]:
                st.caption("No alert: nothing in this frame (in context) meets an alert rule.")
    st.divider()
    with st.expander("Scale check: run thousands of benign frames through a throw-away pipeline"):
        n = st.select_slider("Frames", [1000, 2000, 5000, 10000, 20000], value=5000)
        if st.button("Run benchmark"):
            with st.spinner("Running..."):
                b_ = api("benchmark", n)
            kpi_row([
                ("Analysis", f"{b_['analysis_frames_per_s']:,}/s", "frames through detect→track→alert"),
                ("Indexing", f"{b_['index_frames_per_s']:,}/s", "frames written to SQLite"),
                ("Query", f"{b_['sample_query_ms']} ms", f"{b_['sample_query_hits']} hits"),
                ("False alerts", b_["alerts"], "on benign traffic"),
            ])


{
    "Overview": page_overview, "Live Monitor": page_live, "Alerts": page_alerts, "Event Timeline": page_timeline,
    "Detection Log": page_detections, "Tracked Objects": page_objects, "Drone Telemetry": page_telemetry,
    "Frame Search": page_search, "AI Assistant": page_assistant, "Add a Frame": page_ingest,
}[page]()

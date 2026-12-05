"""AeroSentinel — Drone Security Analyst Agent Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import uuid

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import ALERT_THRESHOLDS, MODEL_CONFIG, SCENARIOS_DIR, VIDEO_DIR, get_api_key
from core.analyzer import format_detection_log
from core.db import (
    clear_db,
    get_all_alerts,
    get_all_entities,
    get_overview_stats,
    init_db,
    query_frames,
)
from core.ingest import IngestError
from core.memory import ContextMemory
from core.pipeline import process_frames
from core.qa import answer_question, generate_session_summary
from core.rules import RuleEngine
from core.vision import process_video_bytes

st.set_page_config(
    page_title="AeroSentinel | Drone Security Analyst",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        background-color: #F1F5F9;
        color: #0F172A;
    }
    .stApp p, .stApp span, .stApp label, .stApp li,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stWidgetLabel"] label {
        color: #1E293B;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        color: #0F172A;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    [data-testid="stCaptionContainer"] p {
        color: #475569 !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
        border-top: 4px solid #1E3A8A;
    }
    section[data-testid="stSidebar"] * {
        color: #1E293B;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1380px;
    }
    /* Inputs & controls contrast */
    .stTextInput input, .stTextArea textarea, .stNumberInput input,
    [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
    }
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        border-bottom: 1px solid #CBD5E1;
        padding-bottom: 0.15rem;
    }
    .stTabs [data-baseweb="tab"] {
        color: #475569 !important;
        font-weight: 500;
        padding: 0.5rem 0.9rem;
        border-radius: 8px 8px 0 0;
    }
    .stTabs [aria-selected="true"] {
        color: #1E3A8A !important;
        font-weight: 700 !important;
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-bottom: 2px solid #1E3A8A !important;
    }
    /* Buttons */
    .stButton > button[kind="primary"], .stFormSubmitButton > button {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 6px rgba(30, 58, 138, 0.22);
    }
    .stButton > button:not([kind="primary"]) {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
    }
    .ops-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 1.1rem 1.4rem;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #1E3A8A;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        margin-bottom: 1.1rem;
    }
    .ops-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #0F172A !important;
        margin: 0;
    }
    .ops-subtitle {
        font-size: 0.88rem;
        color: #475569 !important;
        margin: 0.2rem 0 0 0;
    }
    .badge {
        display: inline-block;
        padding: 0.26rem 0.7rem;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        margin-left: 0.35rem;
    }
    .badge-sim { background: #EFF6FF; color: #1E40AF !important; border: 1px solid #BFDBFE; }
    .badge-ok { background: #ECFDF5; color: #065F46 !important; border: 1px solid #A7F3D0; }
    .badge-warn { background: #FEF2F2; color: #991B1B !important; border: 1px solid #FECACA; }
    .metric-card {
        border-radius: 12px;
        padding: 1.05rem 1.2rem;
        color: #FFFFFF !important;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.09);
    }
    .metric-card * {
        color: #FFFFFF !important;
    }
    .card-indigo { background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%); }
    .card-purple { background: linear-gradient(135deg, #5B21B6 0%, #8B5CF6 100%); }
    .card-teal { background: linear-gradient(135deg, #0F766E 0%, #14B8A6 100%); }
    .card-red { background: linear-gradient(135deg, #B91C1C 0%, #EF4444 100%); }
    .card-amber { background: linear-gradient(135deg, #B45309 0%, #F59E0B 100%); }
    .metric-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.92;
        font-weight: 600;
    }
    .metric-value {
        font-size: 1.72rem;
        font-weight: 700;
        margin-top: 0.25rem;
        letter-spacing: -0.02em;
    }
    .alert-card {
        background: #FFFFFF;
        border-left: 5px solid #1E3A8A;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    .alert-card strong, .alert-card p {
        color: #0F172A !important;
    }
    .sev-Critical { border-left-color: #DC2626; }
    .sev-High { border-left-color: #EA580C; }
    .sev-Medium { border-left-color: #D97706; }
    .sev-Warning { border-left-color: #CA8A04; }
    .sev-Info { border-left-color: #2563EB; }
    .frame-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .frame-box strong, .frame-box p {
        color: #0F172A !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _load_scenario_file(name: str) -> list[dict]:
    path = Path(SCENARIOS_DIR) / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _init_session() -> None:
    if "session_id" not in st.session_state:
        sid = uuid.uuid4().hex[:12]
        st.session_state["session_id"] = sid
        db_path = Path(tempfile.gettempdir()) / f"aerosentinel_{sid}.db"
        st.session_state["db_path"] = str(db_path)
        st.session_state["memory"] = ContextMemory()
        st.session_state["rule_engine"] = RuleEngine()
        st.session_state["replay_idx"] = 0
        st.session_state["active_scenario"] = "sample_demo"
        init_db(db_path)
        sample = _load_scenario_file("sample_demo")
        st.session_state["editor_json"] = json.dumps(sample, indent=2)
        process_frames(
            sample,
            db_path,
            memory=st.session_state["memory"],
            rule_engine=st.session_state["rule_engine"],
        )


def _reset_and_process(raw_frames: list[dict], scenario_label: str) -> None:
    db_path = st.session_state["db_path"]
    clear_db(db_path)
    st.session_state["memory"] = ContextMemory()
    st.session_state["rule_engine"] = RuleEngine()
    st.session_state["replay_idx"] = 0
    st.session_state["active_scenario"] = scenario_label
    process_frames(
        raw_frames,
        db_path,
        memory=st.session_state["memory"],
        rule_engine=st.session_state["rule_engine"],
    )


_init_session()
db_path = st.session_state["db_path"]

# Sidebar: Configuration & Scenario Loader
with st.sidebar:
    st.markdown("### Control Panel")
    groq_ok = bool(get_api_key("groq"))
    gemini_ok = bool(get_api_key("google"))

    st.markdown(
        f"<span class='badge {'badge-ok' if groq_ok else 'badge-warn'}'>"
        f"Groq: {'configured' if groq_ok else 'key missing (fallback)'}</span>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<span class='badge {'badge-ok' if gemini_ok else 'badge-warn'}'>"
        f"Gemini: {'configured' if gemini_ok else 'key missing'}</span>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Text: `{MODEL_CONFIG['text_mode']['model']}`\n\n"
        f"Vision: `{MODEL_CONFIG['video_vision']['model']}`"
    )

    st.divider()
    input_mode = st.radio(
        "Input Mode",
        ["Frame descriptions + telemetry", "Upload video (MP4)"],
        index=0,
    )

    if input_mode == "Frame descriptions + telemetry":
        scenarios = sorted(p.stem for p in Path(SCENARIOS_DIR).glob("*.json"))
        selected_scenario = st.selectbox(
            "Bundled Telemetry Scenario",
            scenarios,
            index=scenarios.index("sample_demo") if "sample_demo" in scenarios else 0,
        )
        if st.button("Load sample scenario", use_container_width=True, type="primary"):
            data = _load_scenario_file(selected_scenario)
            clear_db(db_path)
            st.session_state["memory"] = ContextMemory()
            st.session_state["rule_engine"] = RuleEngine()
            st.session_state["replay_idx"] = 0
            st.session_state["active_scenario"] = f"{selected_scenario} (not processed yet)"
            st.session_state["editor_json"] = json.dumps(data, indent=2)
            st.rerun()
    else:
        st.caption("Choose a bundled drone feed from `data/video/` or upload your own MP4 clip in the Input tab.")

# Header
stats = get_overview_stats(db_path)
frames_all = query_frames(db_path)
alerts_all = get_all_alerts(db_path)
entities_all = get_all_entities(db_path)

st.markdown(
    f"""
    <div class="ops-header">
        <div>
            <p class="ops-title">AeroSentinel — Autonomous Drone Security Analyst</p>
            <p class="ops-subtitle">AI-Powered Perimeter Intelligence • Vision + Telemetry Fusion • Real-Time Anomaly &amp; Threat Triage • Session <code>{st.session_state['session_id']}</code></p>
        </div>
        <div>
            <span class="badge badge-sim">SIMULATED TELEMETRY</span>
            <span class="badge {'badge-warn' if stats['critical_alerts'] > 0 else 'badge-ok'}">
                {'ATTENTION NEEDED' if stats['alerts'] > 0 else 'NOMINAL'}
            </span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# A. Overview Cards
c1, c2, c3, c4, c5 = st.columns(5)
cards = [
    (c1, "Drone Status", "Docked / Patrol", "card-indigo"),
    (c2, "Frames Processed", str(stats["frames"]), "card-purple"),
    (c3, "Total Detections", str(stats["detections"]), "card-teal"),
    (c4, "Alerts (Critical)", f"{stats['alerts']} ({stats['critical_alerts']})", "card-red"),
    (c5, "Tracked (Veh / Per)", f"{stats['vehicles']} / {stats['people']}", "card-amber"),
]
for col, label, val, color_cls in cards:
    col.markdown(
        f'<div class="metric-card {color_cls}"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{val}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("")

# Main Navigation Tabs
tab_monitor, tab_alerts, tab_logs, tab_search, tab_telemetry, tab_analyst, tab_try = st.tabs(
    [
        "Input & Replay",
        f"Alert Centre ({stats['alerts']})",
        "Event Logs",
        "Frame Explorer",
        "Telemetry",
        "AI Analyst",
        "Try It",
    ]
)

# B. Input / Monitor + Simulated Replay
with tab_monitor:
    col_in, col_rep = st.columns([1.05, 1.15], gap="large")
    with col_in:
        if input_mode == "Frame descriptions + telemetry":
            st.subheader("Frame Descriptions + Telemetry (JSON)")
            st.caption(
                "Select any **Bundled Telemetry Scenario** in the left sidebar and click **Load sample scenario** "
                "(or paste/edit JSON records with `ts`, `zone`, `lat`, `lon`, `altitude_m`, `battery_pct`, `description`), "
                "then click **Process Frames** to run AI analysis and alert triage."
            )
            raw_text = st.text_area(
                "Edit or paste frame records",
                value=st.session_state.get("editor_json", "[]"),
                height=290,
            )
            if st.button("Process Frames", type="primary"):
                try:
                    parsed = json.loads(raw_text)
                    st.session_state["editor_json"] = raw_text
                    _reset_and_process(parsed, "custom_batch")
                    st.success(f"Processed {len(parsed)} frame(s) successfully.")
                    st.rerun()
                except (json.JSONDecodeError, IngestError) as exc:
                    st.error(f"Validation error: {exc}")
        else:
            st.subheader("Drone Video Feed Analysis (MP4)")
            st.caption(
                "Select a sample drone feed from `data/video/` or upload your own MP4 clip (max 50 MB). "
                "OpenCV samples frames at your chosen interval, Gemini Vision extracts detections, and results are cached."
            )
            video_source = st.radio(
                "Video Source",
                ["Select from Sample Drone Feed", "Upload MP4 Clip"],
                horizontal=True,
            )
            v_zone = st.text_input(
                "Simulated Telemetry Zone (optional)",
                value="",
                placeholder="Leave blank to infer from video (or type e.g. main gate, perimeter)",
            )
            v_interval = st.slider("Sampling interval (seconds)", 1.0, 5.0, 2.0, 0.5)

            selected_video_bytes: bytes | None = None
            selected_video_name: str = ""

            if video_source == "Select from Sample Drone Feed":
                sample_videos = sorted(Path(VIDEO_DIR).glob("*.mp4")) if Path(VIDEO_DIR).exists() else []
                if not sample_videos:
                    st.warning("No sample .mp4 files found in `data/video/`.")
                else:
                    chosen_name = st.selectbox(
                        "Sample Drone Feed (`data/video/`)",
                        [p.name for p in sample_videos],
                    )
                    chosen_path = Path(VIDEO_DIR) / chosen_name
                    selected_video_bytes = chosen_path.read_bytes()
                    selected_video_name = chosen_name
                    st.video(selected_video_bytes)
                    st.caption(f"Previewing `{chosen_name}` ({len(selected_video_bytes) / (1024 * 1024):.2f} MB).")
            else:
                uploaded = st.file_uploader("Choose an MP4 clip (max 50 MB)", type=["mp4"])
                if uploaded is not None:
                    selected_video_bytes = uploaded.getvalue()
                    selected_video_name = uploaded.name
                    st.video(selected_video_bytes)
                    st.caption(
                        f"Selected `{selected_video_name}` ({len(selected_video_bytes) / (1024 * 1024):.2f} MB). "
                        "Simulated default telemetry will be paired with sampled frames."
                    )

            if selected_video_bytes is not None and st.button("Analyse video", type="primary"):
                try:
                    clear_db(db_path)
                    st.session_state["memory"] = ContextMemory()
                    st.session_state["rule_engine"] = RuleEngine()
                    st.session_state["replay_idx"] = 0
                    st.session_state["active_scenario"] = f"video:{selected_video_name}"
                    res = process_video_bytes(
                        video_bytes=selected_video_bytes,
                        filename=selected_video_name,
                        db_path=db_path,
                        sample_interval_sec=v_interval,
                        zone=v_zone.strip() or None,
                        memory=st.session_state["memory"],
                        rule_engine=st.session_state["rule_engine"],
                    )
                    st.success(
                        f"Sampled & analysed {res['frames_processed']} frame(s); "
                        f"created {res['alerts_created']} alert(s)."
                    )
                    st.rerun()
                except ValueError as exc:
                    st.error(f"Video validation error: {exc}")

    with col_rep:
        st.subheader("Simulated Frame-by-Frame Replay")
        if not frames_all:
            st.info("No frames loaded.")
        else:
            max_idx = len(frames_all) - 1
            idx = min(st.session_state.get("replay_idx", 0), max_idx)
            b1, b2, b3, b4 = st.columns([1, 1, 1, 2])
            if b1.button("⏮ Reset", use_container_width=True):
                st.session_state["replay_idx"] = 0
                st.rerun()
            if b2.button("◀ Prev", use_container_width=True) and idx > 0:
                st.session_state["replay_idx"] = idx - 1
                st.rerun()
            if b3.button("Next ▶", use_container_width=True) and idx < max_idx:
                st.session_state["replay_idx"] = idx + 1
                st.rerun()
            if max_idx > 0:
                idx = b4.slider("Frame", 0, max_idx, idx, label_visibility="collapsed")
            else:
                b4.caption("Frame 1 of 1")
                idx = 0
            st.session_state["replay_idx"] = idx

            cur = frames_all[idx]
            st.markdown(
                f"""
                <div class="frame-box">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <strong>Frame #{cur['id']} • {cur['zone'].upper()}</strong>
                        <span class="badge badge-sim">source: {cur['source']}</span>
                    </div>
                    <p style="color:#94A3B8;font-size:0.85rem;margin:0.35rem 0;">
                        <code>{cur['ts']}</code> • Alt: {cur['altitude_m']} m • Battery: {cur['battery_pct']}% • ({cur['lat']:.4f}, {cur['lon']:.4f})
                    </p>
                    <p style="font-size:1.02rem;margin:0.5rem 0 0.75rem 0;">{cur['description']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if cur["detections"]:
                st.markdown("**Detections:**")
                for d in cur["detections"]:
                    st.caption(
                        f"• `{d['type']}` / `{d['subtype']}` | color: `{d['color']}` | model: `{d['model']}` | action: `{d['action']}`"
                    )
            else:
                st.caption("No objects detected in this frame.")

            frame_alerts = [a for a in alerts_all if cur["id"] in a["evidence_frame_ids"]]
            if frame_alerts:
                for fa in frame_alerts:
                    st.warning(f"[{fa['severity']}] {fa['rule']}: {fa['message']}")

# D. Alert Centre
with tab_alerts:
    st.subheader("Security & Safety Alerts")
    if not alerts_all:
        st.success("No alerts raised for the current session.")
    else:
        frame_lookup = {f["id"]: f for f in frames_all}
        sev_badge_colors = {
            "Critical": "#DC2626",
            "High": "#EA580C",
            "Medium": "#D97706",
            "Warning": "#CA8A04",
            "Info": "#2563EB",
        }
        sev_bg_tint = {
            "Critical": "#FEF2F2",
            "High": "#FFF7ED",
            "Medium": "#FFFBEB",
            "Warning": "#FEFCE8",
            "Info": "#EFF6FF",
        }
        for al in alerts_all:
            sev = al["severity"]
            badge_bg = sev_badge_colors.get(sev, "#1E3A8A")
            card_bg = sev_bg_tint.get(sev, "#FFFFFF")
            origin = "AI Contextual Triage" if al["rule"].startswith("AI:") else "Deterministic Rule"
            st.markdown(
                f"""
                <div class="alert-card sev-{sev}" style="background:{card_bg};">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <div>
                            <span style="background:{badge_bg};color:#FFFFFF;padding:0.18rem 0.55rem;border-radius:6px;font-size:0.72rem;font-weight:700;margin-right:0.5rem;">{sev.upper()}</span>
                            <strong>{al['rule']}</strong>
                            <span class="badge badge-sim" style="margin-left:0.4rem;">{origin}</span>
                        </div>
                        <code>{al['ts']}</code>
                    </div>
                    <p style="margin:0.45rem 0 0.3rem 0;font-weight:500;">{al['message']}</p>
                    <p style="color:#475569;font-size:0.88rem;margin:0;">
                        <strong>Recommended action:</strong> {al['recommendation']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander(f"Inspect evidence frames ({len(al['evidence_frame_ids'])}) — Alert #{al['id']}"):
                for fid in al["evidence_frame_ids"]:
                    ef = frame_lookup.get(fid)
                    if ef:
                        st.markdown(
                            f"- **Frame #{ef['id']}** (`{ef['ts']}`, `{ef['zone']}`, alt `{ef['altitude_m']}m`, bat `{ef['battery_pct']}%`): {ef['description']}"
                        )

# C. Event Logs
with tab_logs:
    st.subheader("Chronological Event Logs")
    log_rows = []
    for f in frames_all:
        if f["detections"]:
            for d in f["detections"]:
                log_rows.append(
                    {
                        "Frame ID": f["id"],
                        "Timestamp": f["ts"],
                        "Zone": f["zone"],
                        "Event Log": format_detection_log(d, f["zone"], f["ts"]),
                        "Source": f["source"],
                        "Battery %": f["battery_pct"],
                    }
                )
        else:
            log_rows.append(
                {
                    "Frame ID": f["id"],
                    "Timestamp": f["ts"],
                    "Zone": f["zone"],
                    "Event Log": f"No objects detected at {f['zone']}, {f['ts'][11:16]}.",
                    "Source": f["source"],
                    "Battery %": f["battery_pct"],
                }
            )
    if log_rows:
        st.dataframe(pd.DataFrame(log_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No event logs available.")

# E. Frame Explorer / Search
with tab_search:
    st.subheader("Frame Explorer & Indexed Search")
    fc1, fc2, fc3, fc4, fc5, fc6 = st.columns(6)
    f_start = fc1.text_input("Start ISO time", value="")
    f_end = fc2.text_input("End ISO time", value="")
    f_type = fc3.selectbox("Object Type", ["All", "person", "vehicle", "animal", "hazard"])
    f_subtype = fc4.text_input("Subtype (e.g. truck)", value="")
    f_color = fc5.text_input("Colour", value="")
    f_zone = fc6.text_input("Zone", value="")
    f_text = st.text_input("Keyword search (description / model)", value="")

    results = query_frames(
        db_path,
        start_ts=f_start.strip() or None,
        end_ts=f_end.strip() or None,
        obj_type=f_type,
        subtype=f_subtype.strip() or None,
        color=f_color.strip() or None,
        zone=f_zone.strip() or None,
        search_text=f_text.strip() or None,
    )
    if not results:
        st.info("No matching frames found. Try clearing one or more filters.")
    else:
        table_data = [
            {
                "Frame ID": r["id"],
                "Timestamp": r["ts"],
                "Zone": r["zone"],
                "Description": r["description"],
                "Detections": ", ".join(
                    f"{d['type']}:{d['subtype']}({d['color']},{d['action']})" for d in r["detections"]
                )
                or "none",
                "Source": r["source"],
            }
            for r in results
        ]
        st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

# F. Telemetry
with tab_telemetry:
    st.subheader("Simulated Drone Telemetry & Alert Timeline")
    if not frames_all:
        st.info("No telemetry records available.")
    else:
        df_tel = pd.DataFrame(frames_all)
        t1, t2 = st.columns(2)
        with t1:
            fig_bat = go.Figure()
            fig_bat.add_trace(
                go.Scatter(
                    x=df_tel["ts"],
                    y=df_tel["battery_pct"],
                    mode="lines+markers",
                    name="Battery %",
                    line=dict(color="#38BDF8", width=2.5),
                )
            )
            fig_bat.add_hline(
                y=ALERT_THRESHOLDS["battery_low_threshold_pct"],
                line_dash="dash",
                line_color="#EF4444",
                annotation_text="Low Battery Threshold (25%)",
            )
            fig_bat.update_layout(
                title="Battery Percentage Over Time (Simulated)",
                template="plotly_white",
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
                yaxis=dict(range=[0, 105]),
                height=340,
            )
            st.plotly_chart(fig_bat, use_container_width=True)

        with t2:
            fig_alt = go.Figure()
            fig_alt.add_trace(
                go.Scatter(
                    x=df_tel["ts"],
                    y=df_tel["altitude_m"],
                    mode="lines+markers",
                    name="Altitude (m)",
                    line=dict(color="#10B981", width=2.5),
                )
            )
            if alerts_all:
                df_al = pd.DataFrame(alerts_all)
                fig_alt.add_trace(
                    go.Scatter(
                        x=df_al["ts"],
                        y=[df_tel["altitude_m"].max() + 1] * len(df_al),
                        mode="markers+text",
                        name="Alerts",
                        text=df_al["rule"],
                        textposition="top center",
                        marker=dict(color="#EF4444", size=10, symbol="diamond"),
                    )
                )
            fig_alt.update_layout(
                title="Drone Altitude & Alert Markers (Simulated)",
                template="plotly_white",
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
                height=340,
            )
            st.plotly_chart(fig_alt, use_container_width=True)

# G. AI Analyst
with tab_analyst:
    st.subheader("Session Summary & Grounded Follow-Up Q&A")
    summary_text, summary_src = generate_session_summary(db_path)
    st.info(f"**Session Summary** (`{summary_src}`): {summary_text}")

    q_input = st.text_input(
        "Ask a follow-up question",
        placeholder="e.g. What objects were in the video? / Were there any trucks at the gate? / What happened after midnight?",
    )
    if st.button("Ask Analyst"):
        ans_text, ans_src = answer_question(q_input, db_path)
        st.caption(f"Response provenance: `{ans_src}`")
        st.markdown(ans_text)

# H. Try It
with tab_try:
    st.subheader("Try It — Add a Custom Frame + Telemetry")
    with st.form("try_it_form"):
        tc1, tc2, tc3 = st.columns(3)
        t_ts = tc1.text_input("ISO Timestamp", value="2026-12-04T00:10:00")
        t_zone = tc2.text_input("Zone", value="main gate")
        t_bat = tc3.number_input("Battery %", min_value=0.0, max_value=100.0, value=72.0)

        tc4, tc5, tc6 = st.columns(3)
        t_lat = tc4.number_input("Latitude", value=18.5204, format="%.4f")
        t_lon = tc5.number_input("Longitude", value=73.8567, format="%.4f")
        t_alt = tc6.number_input("Altitude (m)", min_value=0.0, value=15.0)

        t_desc = st.text_input(
            "Frame Description",
            value="A red truck entering through the main gate",
        )
        submitted = st.form_submit_button("Ingest & Analyse Frame", type="primary")
        if submitted:
            try:
                res = process_frames(
                    [
                        {
                            "ts": t_ts,
                            "zone": t_zone,
                            "lat": t_lat,
                            "lon": t_lon,
                            "altitude_m": t_alt,
                            "battery_pct": t_bat,
                            "description": t_desc,
                        }
                    ],
                    db_path,
                    memory=st.session_state["memory"],
                    rule_engine=st.session_state["rule_engine"],
                )
                st.success(
                    f"Frame #{res['frame_ids'][0]} ingested! Alerts created: {res['alerts_created']}."
                )
                st.rerun()
            except IngestError as exc:
                st.error(f"Invalid frame: {exc}")

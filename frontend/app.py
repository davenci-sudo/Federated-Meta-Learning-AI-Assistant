# Federated AI Studio - modern Streamlit frontend
# Connects to the existing FastAPI backend. No backend/model files are modified.

import requests
import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime

st.set_page_config(
    page_title="Federated AI Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_API = "http://127.0.0.1:8001"
PREFERENCES = ["Balanced", "Concise", "Detailed", "Step-by-step", "Technical"]

# ---------- Theme ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #0a0d17;
        --panel: #111827;
        --panel2: #151e30;
        --line: rgba(148,163,184,.16);
        --muted: #9aa8bf;
        --text: #eef3ff;
        --violet: #8b7cff;
        --cyan: #42d6e8;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', ui-sans-serif, system-ui, sans-serif;
    }
    .stApp {
        background:
          radial-gradient(ellipse at 10% 0%, rgba(91,75,190,.18), transparent 35%),
          radial-gradient(ellipse at 95% 8%, rgba(37,160,190,.12), transparent 30%),
          var(--bg);
        color: var(--text);
    }
    [data-testid="stHeader"] { background: rgba(10,13,23,.75); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101729 0%, #0d1321 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: #e9efff; }
    h1, h2, h3 {
        font-family: 'Space Grotesk', 'DM Sans', sans-serif !important;
        letter-spacing: -.035em;
        color: #f4f6ff !important;
    }
    p, label, span, div { }
    .hero {
        padding: 1.5rem 1.7rem;
        border: 1px solid rgba(139,124,255,.25);
        border-radius: 22px;
        background: linear-gradient(120deg, rgba(91,75,190,.20), rgba(27,151,176,.10)),
                    rgba(17,24,39,.82);
        margin-bottom: 1.2rem;
    }
    .eyebrow {
        color: #9b91ff;
        text-transform: uppercase;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .16em;
    }
    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        color: #fff;
        font-size: clamp(1.8rem, 4vw, 2.65rem);
        line-height: 1.1;
        font-weight: 700;
        margin: .35rem 0 .5rem 0;
    }
    .hero-copy { color: #b8c4da; font-size: 1rem; max-width: 760px; }
    .metric-card {
        background: linear-gradient(145deg, rgba(24,34,54,.96), rgba(16,24,39,.96));
        border: 1px solid var(--line);
        border-radius: 17px;
        padding: 1rem 1.1rem;
        min-height: 112px;
    }
    .metric-label { color: #9eacc3; font-size: .82rem; font-weight: 600; }
    .metric-value { color: #f4f6ff; font-size: 1.65rem; font-weight: 700; margin-top: .35rem; }
    .metric-note { color: #8b9ab4; font-size: .75rem; margin-top: .1rem; }
    .section-kicker {
        color: #a99fff; font-size: .72rem; font-weight: 700;
        letter-spacing: .13em; text-transform: uppercase;
    }
    .soft-panel {
        background: rgba(17,24,39,.78);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.1rem 1.2rem;
    }
    .status-dot {
        display: inline-block; width: 8px; height: 8px;
        border-radius: 50%; background: #43d6a1; margin-right: 8px;
        box-shadow: 0 0 12px rgba(67,214,161,.55);
    }
    .small-muted { color: #9aa8bf; font-size: .85rem; }
    div[data-testid="stChatMessage"] {
        background: rgba(17,24,39,.72);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: .8rem 1rem;
    }
    .stButton > button {
        border-radius: 11px;
        border: 1px solid rgba(139,124,255,.35);
        background: linear-gradient(110deg, rgba(105,89,220,.95), rgba(57,139,190,.95));
        color: white;
        font-weight: 650;
        transition: .18s ease;
    }
    .stButton > button:hover {
        border-color: rgba(66,214,232,.8);
        color: white;
        transform: translateY(-1px);
    }
    .stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] {
        background-color: #111a2a !important;
        color: #f3f6ff !important;
        border-color: rgba(148,163,184,.22) !important;
    }
    [data-testid="stMetric"] {
        background: rgba(17,24,39,.72);
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 12px 15px;
    }
    hr { border-color: var(--line); }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- State ----------
if "api_base" not in st.session_state:
    st.session_state.api_base = DEFAULT_API
if "preference" not in st.session_state:
    st.session_state.preference = "Balanced"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "feedback_total" not in st.session_state:
    st.session_state.feedback_total = 0
if "last_health" not in st.session_state:
    st.session_state.last_health = None


def api_url(path: str) -> str:
    return st.session_state.api_base.rstrip("/") + path


def api_get(path: str, timeout: int = 12):
    response = requests.get(api_url(path), timeout=timeout)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict, timeout: int = 300):
    response = requests.post(api_url(path), json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()


def metric_card(label, value, note=""):
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def page_header(kicker, title, subtitle):
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown(
        '<div style="padding:.5rem 0 1.1rem 0">'
        '<div style="font-size:.72rem;letter-spacing:.16em;color:#9b91ff;font-weight:700">FEDERATED AI</div>'
        '<div style="font-family:Space Grotesk;font-size:1.55rem;font-weight:700;color:#fff">Studio</div>'
        '<div style="color:#91a0ba;font-size:.78rem">Personalized intelligence workspace</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "WORKSPACE",
        ["Overview", "AI Workspace", "Personalization", "Federated Inference", "System Monitor"],
        label_visibility="visible",
        key="workspace_page",
    )
    st.divider()
    st.markdown("**Backend connection**")
    st.session_state.api_base = st.text_input(
        "API base URL",
        value=st.session_state.api_base,
        help="The FastAPI backend address. Default is port 8001.",
    ).strip() or DEFAULT_API
    st.markdown(
        '<div class="small-muted"><span class="status-dot"></span>Frontend ready</div>',
        unsafe_allow_html=True,
    )
    st.caption("Existing backend and model files remain unchanged.")

# ---------- Overview ----------
if page == "Overview":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Personal AI • Federated learning • Adaptation</div>
          <div class="hero-title">Your intelligence workspace.</div>
          <div class="hero-copy">A unified interface for conversational AI, preference learning,
          and federated model inference. Explore the system and adapt how your assistant responds.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    health = None
    health_error = None
    try:
        health = api_get("/health")
        st.session_state.last_health = health
    except Exception as exc:
        health_error = str(exc)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("CONVERSATIONS", len(st.session_state.messages), "Messages in this session")
    with c2:
        metric_card("FEEDBACK SENT", st.session_state.feedback_total, "This session")
    with c3:
        metric_card("ACTIVE PREFERENCE", st.session_state.preference, "Current response style")
    with c4:
        metric_card("BACKEND", "Online" if health else "Unavailable", "API health check")

    st.write("")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("### System overview")
        if health:
            rows = [
                ("AI model", health.get("ai_model", "Unknown")),
                ("Personalization", health.get("personalization", "Unknown")),
                ("Ollama", health.get("ollama", "Unknown")),
                ("Federated model", health.get("federated_model", "Unknown")),
            ]
            for name, value in rows:
                st.markdown(
                    f'<div class="soft-panel" style="margin:.45rem 0;padding:.8rem 1rem">'
                    f'<span class="status-dot"></span><b>{name}</b>'
                    f'<span style="float:right;color:#aebbd0">{value}</span></div>',
                    unsafe_allow_html=True,
                )
            st.caption("Statuses are reported by the backend health endpoint.")
        else:
            st.error(f"Cannot reach backend: {health_error}")
            st.info("Start the FastAPI server on port 8001, then refresh this page.")
    with right:
        st.markdown("### Quick launch")
        st.markdown('<div class="soft-panel">', unsafe_allow_html=True)
        st.markdown("**AI Workspace**")
        st.write("Chat with your assistant and submit response feedback.")
        if st.button("Open AI Workspace", use_container_width=True):
            st.session_state.workspace_page = "AI Workspace"
            st.rerun()
        st.markdown("---")
        st.markdown("**Personalization**")
        st.write("Review preference scores learned from your feedback.")
        if st.button("View personalization", use_container_width=True):
            st.session_state.workspace_page = "Personalization"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

# ---------- AI Workspace ----------
elif page == "AI Workspace":
    page_header("CONVERSATIONAL AI", "AI Workspace", "Chat with your assistant and teach it which response style works best.")
    top1, top2 = st.columns([1, 2])
    with top1:
        st.session_state.preference = st.selectbox(
            "Response preference",
            PREFERENCES,
            index=PREFERENCES.index(st.session_state.preference),
        )
    with top2:
        st.markdown(
            f'<div class="soft-panel" style="padding:.75rem 1rem;margin-top:1.65rem">'
            f'<span class="small-muted">ACTIVE RESPONSE STYLE</span><br>'
            f'<b style="font-size:1.05rem">{st.session_state.preference}</b>'
            f'</div>',
            unsafe_allow_html=True,
        )

    for i, item in enumerate(st.session_state.messages):
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            if item["role"] == "assistant" and item.get("user_message"):
                st.caption(f"Preference: {item.get('preference', 'Balanced')} · Intent: {item.get('intent', 'N/A')}")
                fb1, fb2, _ = st.columns([1, 1, 5])
                with fb1:
                    if st.button("Helpful", key=f"like_{i}"):
                        try:
                            api_post("/feedback", {
                                "message": item["user_message"],
                                "response": item["content"],
                                "preference": item.get("preference", "Balanced"),
                                "liked": 1,
                            }, timeout=20)
                            st.session_state.feedback_total += 1
                            st.success("Feedback submitted.")
                        except Exception as exc:
                            st.error(f"Feedback failed: {exc}")
                with fb2:
                    if st.button("Not helpful", key=f"dislike_{i}"):
                        try:
                            api_post("/feedback", {
                                "message": item["user_message"],
                                "response": item["content"],
                                "preference": item.get("preference", "Balanced"),
                                "liked": 0,
                            }, timeout=20)
                            st.session_state.feedback_total += 1
                            st.success("Feedback submitted.")
                        except Exception as exc:
                            st.error(f"Feedback failed: {exc}")

prompt = st.chat_input("Ask your assistant something...") if page == "AI Workspace" else None
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    try:
        result = api_post("/chat", {
            "message": prompt,
            "preference": st.session_state.preference,
        })
        answer = result.get("response", "The backend returned no response text.")
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "user_message": prompt,
            "preference": result.get("preference", st.session_state.preference),
            "intent": result.get("intent", "N/A"),
        })
    except requests.exceptions.Timeout:
        st.session_state.messages.append({
            "role": "assistant",
            "content": "The assistant request timed out. Check that Ollama is running and try again.",
        })
    except Exception as exc:
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"Could not contact the backend: {exc}",
        })
    st.rerun()

# ---------- Personalization ----------
elif page == "Personalization":
    page_header("ADAPTIVE EXPERIENCE", "Personalization", "Preference recommendations are calculated from the feedback stored by your backend.")
    try:
        data = api_get("/personalize-from-feedback")
        if data.get("status") == "success":
            pref = data.get("recommended_preference", "Unknown")
            scores = data.get("scores", {})
            a, b, c = st.columns(3)
            with a:
                metric_card("RECOMMENDED STYLE", pref, "Highest model score")
            with b:
                metric_card("FEEDBACK RECORDS", data.get("feedback_count", 0), "Stored by backend")
            with c:
                metric_card("PREFERENCES SCORED", len(scores), "Available response styles")
            st.write("")
            frame = pd.DataFrame(
                [{"Preference": k, "Score": float(v)} for k, v in scores.items()]
            ).sort_values("Score", ascending=True)
            fig = px.bar(
                frame, x="Score", y="Preference", orientation="h",
                text=frame["Score"].map(lambda x: f"{x:.3f}"),
                color="Score", color_continuous_scale=["#3b82f6", "#8b7cff", "#42d6e8"],
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#dce6f8", coloraxis_showscale=False,
                xaxis_title="Personalization score", yaxis_title="",
                margin=dict(l=10, r=10, t=25, b=10), height=350,
            )
            fig.update_traces(textposition="outside", cliponaxis=False)
            st.plotly_chart(fig, use_container_width=True)
            st.info(f"Recommended response style: **{pref}**. You can select it in AI Workspace.")
        else:
            st.warning(data.get("message", "The personalization model is not ready yet."))
            st.write(f"Feedback records available: **{data.get('feedback_count', 0)}**")
            st.caption("The current backend requires at least two feedback records, including both helpful and not-helpful feedback.")
    except Exception as exc:
        st.error(f"Could not load personalization results: {exc}")

# ---------- Federated Inference ----------
elif page == "Federated Inference":
    page_header("FEDERATED MODEL", "Federated Inference", "Run a prediction using the loaded global model checkpoint.")
    st.markdown(
        '<div class="soft-panel"><b>Inference interface</b><br>'
        '<span class="small-muted">Adjust the eight numeric input features and send them to the existing /federated-predict endpoint. '
        'Feature meanings are not labelled because the backend does not expose a feature-name schema.</span></div>',
        unsafe_allow_html=True,
    )
    defaults = [0.9, 0.1, 0.2, 0.2, 0.9, 0.3, 0.8, 0.9]
    feature_values = []
    col_a, col_b = st.columns(2)
    for idx, default in enumerate(defaults):
        target = col_a if idx < 4 else col_b
        with target:
            feature_values.append(
                st.slider(
                    f"Input feature {idx + 1}",
                    min_value=0.0, max_value=1.0,
                    value=float(default), step=0.01,
                    key=f"federated_feature_{idx}",
                )
            )
    if st.button("Run federated prediction", type="primary", use_container_width=True):
        try:
            result = api_post("/federated-predict", {"features": feature_values}, timeout=30)
            st.session_state.last_prediction = result
        except Exception as exc:
            st.error(f"Prediction request failed: {exc}")
    if st.session_state.get("last_prediction"):
        result = st.session_state.last_prediction
        st.write("")
        x, y = st.columns([1, 2])
        with x:
            metric_card("PREDICTED CLASS", result.get("prediction", "N/A"), result.get("model", "Federated Global Model"))
        with y:
            probs = result.get("probabilities", [])
            if len(probs) == 2:
                pf = pd.DataFrame({"Class": ["Class 0", "Class 1"], "Probability": probs})
                fig = px.bar(pf, x="Class", y="Probability", text=pf["Probability"].map(lambda v: f"{v:.1%}"),
                             color="Class", color_discrete_sequence=["#8b7cff", "#42d6e8"])
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                 font_color="#dce6f8", showlegend=False, yaxis_range=[0, 1],
                                 margin=dict(l=10, r=10, t=20, b=10), height=260)
                st.plotly_chart(fig, use_container_width=True)
        st.caption("This page performs inference only; it does not start a federated training round.")

# ---------- System Monitor ----------
elif page == "System Monitor":
    page_header("CONNECTIVITY & STATUS", "System Monitor", "Inspect the status information exposed by the backend.")
    if st.button("Refresh backend status", type="primary"):
        try:
            st.session_state.last_health = api_get("/health")
            st.success("Backend status refreshed.")
        except Exception as exc:
            st.error(f"Backend connection failed: {exc}")
    health = st.session_state.last_health
    if health is None:
        try:
            health = api_get("/health")
            st.session_state.last_health = health
        except Exception as exc:
            st.error(f"Cannot reach {st.session_state.api_base}: {exc}")
    if health:
        st.markdown("### Backend-reported component status")
        for key, value in health.items():
            if key == "status":
                continue
            st.markdown(
                f'<div class="soft-panel" style="margin:.5rem 0;padding:.9rem 1rem">'
                f'<b>{key.replace("_", " ").title()}</b>'
                f'<span style="float:right;color:#b8c6dc">{value}</span></div>',
                unsafe_allow_html=True,
            )
        st.caption("These values come from the backend /health response. 'Configured' does not independently verify that an external service is reachable.")
    st.write("")
    st.markdown("### Runtime details")
    st.code(f"API endpoint: {st.session_state.api_base}\nFrontend: Streamlit\nProject: Federated AI Studio", language="text")

st.markdown("---")
st.caption("Federated AI Studio · Frontend interface for the existing Federated Meta-Learning AI Assistant")

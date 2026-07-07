from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

# ---------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent if APP_DIR.name == "app" else APP_DIR
SRC_DIR = PROJECT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference import predict
from llm import load_llm


# ---------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="SafeDialog",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }

        .hero {
            padding: 1.4rem 1.5rem;
            border-radius: 20px;
            background: linear-gradient(135deg, #0f172a 0%, #111827 45%, #1e293b 100%);
            color: white;
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: 0 12px 32px rgba(0,0,0,0.18);
        }

        .hero h1 {
            margin: 0;
            font-size: 2.2rem;
            line-height: 1.1;
        }

        .hero p {
            margin: 0.45rem 0 0 0;
            color: rgba(255,255,255,0.84);
            font-size: 0.98rem;
        }

        .metric-card {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: #0b1220;
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: 0 10px 22px rgba(0,0,0,0.10);
            color: white;
        }

        .metric-label {
            font-size: 0.82rem;
            color: rgba(255,255,255,0.68);
            margin-bottom: 0.25rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }

        .metric-value {
            font-size: 1.7rem;
            font-weight: 700;
            line-height: 1.1;
        }

        .subtle {
            color: #64748b;
            font-size: 0.92rem;
        }

        .card {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: white;
            border: 1px solid #e5e7eb;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
        }

        .section-title {
            font-size: 1.02rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }

        .tech-pill, .vuln-pill, .safe-pill, .manip-pill {
            display: inline-block;
            padding: 0.35rem 0.65rem;
            margin: 0.2rem 0.25rem 0.2rem 0;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            border: 1px solid transparent;
        }

        .tech-pill {
            background: #ecfeff;
            color: #155e75;
            border-color: #a5f3fc;
        }

        .vuln-pill {
            background: #fef3c7;
            color: #92400e;
            border-color: #fde68a;
        }

        .safe-pill {
            background: #ecfdf5;
            color: #166534;
            border-color: #bbf7d0;
        }

        .manip-pill {
            background: #fee2e2;
            color: #991b1b;
            border-color: #fecaca;
        }

        .small-note {
            font-size: 0.84rem;
            color: #64748b;
        }

        textarea {
            border-radius: 14px !important;
        }

        .stButton button {
            border-radius: 12px;
            padding: 0.55rem 1rem;
            font-weight: 600;
        }

        .footer-note {
            margin-top: 1.5rem;
            color: #64748b;
            font-size: 0.82rem;
            text-align: center;
        }

        .divider {
            border-top: 1px solid #e5e7eb;
            margin: 1rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def get_risk_level(score: float) -> str:
    if score >= 0.80:
        return "High"
    if score >= 0.55:
        return "Medium"
    return "Low"


def get_risk_color(score: float) -> str:
    if score >= 0.80:
        return "#dc2626"
    if score >= 0.55:
        return "#f59e0b"
    return "#16a34a"


def clean_text(text: str) -> str:
    return " ".join(str(text).split()).strip()


def render_badges(items: List[Dict[str, Any]], kind: str = "tech") -> str:
    if not items:
        if kind == "tech":
            return '<span class="small-note">No technique above threshold.</span>'
        return '<span class="small-note">No vulnerability above threshold.</span>'

    pill_class = "tech-pill" if kind == "tech" else "vuln-pill"
    parts = []
    for item in items:
        label = item.get("label", "Unknown")
        conf = item.get("confidence", 0.0)
        parts.append(
            f'<span class="{pill_class}">{label} · {conf:.2f}</span>'
        )
    return "".join(parts)


def load_text_from_file(uploaded_file) -> Optional[str]:
    if uploaded_file is None:
        return None

    filename = uploaded_file.name.lower()

    if filename.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")

    if filename.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except Exception:
            st.error("PDF support requires `pypdf`. Install it with `pip install pypdf`.")
            return None

        try:
            reader = PdfReader(uploaded_file)
            pages = []
            for page in reader.pages:
                pages.append(page.extract_text() or "")
            return "\n".join(pages)
        except Exception as e:
            st.error(f"Could not read PDF: {e}")
            return None

    st.error("Unsupported file type. Please upload a .txt or .pdf file.")
    return None


def build_report_markdown(
    dialogue: str,
    prediction: Dict[str, Any],
    explanation: str,
    safety_advice: str,
    summary: str,
) -> str:
    techniques = prediction.get("techniques", [])
    vulnerabilities = prediction.get("vulnerabilities", [])
    pred_label = prediction.get("prediction", "unknown")
    safe_prob = prediction.get("safe_probability", 0.0)
    manip_prob = prediction.get("manipulative_probability", 0.0)
    risk_score = prediction.get("risk_score", manip_prob)
    risk_level = get_risk_level(float(risk_score))

    tech_lines = "\n".join(
        [f"- {x.get('label', 'Unknown')} ({x.get('confidence', 0.0):.2f})" for x in techniques]
    ) or "- None"

    vuln_lines = "\n".join(
        [f"- {x.get('label', 'Unknown')} ({x.get('confidence', 0.0):.2f})" for x in vulnerabilities]
    ) or "- None"

    return f"""# SafeDialog Analysis Report

## Overview
- **Prediction:** {pred_label}
- **Risk level:** {risk_level}
- **Risk score:** {risk_score:.3f}
- **Safe probability:** {safe_prob:.3f}
- **Manipulative probability:** {manip_prob:.3f}

## Summary
{summary}

## Detected Techniques
{tech_lines}

## Detected Vulnerabilities
{vuln_lines}

## Explanation
{explanation}

## Safety Advice
{safety_advice}

## Dialogue
{dialogue}
"""


def format_confidence_bar(score: float) -> str:
    score = max(0.0, min(1.0, score))
    filled = int(score * 20)
    bar = "█" * filled + "░" * (20 - filled)
    return f"{bar} {score*100:.1f}%"


@st.cache_resource
def get_llm():
    # Uses GROQ_API_KEY and GROQ_MODEL from environment if available.
    return load_llm()


def summarize_prediction(prediction: Dict[str, Any]) -> Dict[str, Any]:
    techniques = prediction.get("techniques", []) or []
    vulnerabilities = prediction.get("vulnerabilities", []) or []

    risk_score = prediction.get("risk_score")
    if risk_score is None:
        risk_score = prediction.get("manipulative_probability", 0.0)

    return {
        "prediction": prediction.get("prediction", "unknown"),
        "risk_score": float(risk_score),
        "safe_probability": float(prediction.get("safe_probability", 0.0)),
        "manipulative_probability": float(prediction.get("manipulative_probability", 0.0)),
        "techniques": techniques,
        "vulnerabilities": vulnerabilities,
        "risk_level": get_risk_level(float(risk_score)),
    }


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ SafeDialog")
    st.caption("Manipulative conversation detection + LLM explanation")

    st.markdown("### Input options")
    input_mode = st.radio(
        "Choose input mode",
        ["Paste text", "Upload .txt", "Upload .pdf"],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("### Analysis settings")
    use_llm = st.toggle("Generate LLM explanation", value=True)
    use_report = st.toggle("Generate full report", value=True)
    max_points = st.slider("Explanation bullet points", 3, 8, 5)

    st.markdown("### Model info")
    st.write("Classifier: DistilBERT multi-task")
    st.write("LLM: Groq API")
    st.write("Focus: manipulation + technique + vulnerability")

    st.markdown("---")
    st.caption("Tip: paste a full conversation for best results.")


# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>SafeDialog</h1>
        <p>Detect manipulative language, surface likely tactics and vulnerabilities, and generate a clear explanation.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")


# ---------------------------------------------------------------------
# Input area
# ---------------------------------------------------------------------
default_text = """You always mess things up. Nobody else would put up with you, so don't think you can leave."""

uploaded_file = None
if input_mode != "Paste text":
    uploaded_file = st.file_uploader(
        "Upload a conversation file",
        type=["txt", "pdf"],
        accept_multiple_files=False,
    )

input_text = st.text_area(
    "Conversation",
    value=default_text if input_mode == "Paste text" else "",
    height=220,
    placeholder="Paste the dialogue or upload a .txt/.pdf file...",
    label_visibility="collapsed",
)

if uploaded_file is not None:
    loaded = load_text_from_file(uploaded_file)
    if loaded:
        input_text = loaded
        st.success(f"Loaded: {uploaded_file.name}")


# ---------------------------------------------------------------------
# Action button
# ---------------------------------------------------------------------
analyze_clicked = st.button("Analyze conversation", use_container_width=True)

if analyze_clicked:
    if not input_text or not clean_text(input_text):
        st.error("Please provide a conversation to analyze.")
        st.stop()

    dialogue = clean_text(input_text)

    with st.spinner("Running classifier..."):
        prediction = predict(dialogue)

    norm = summarize_prediction(prediction)
    risk_score = float(norm["risk_score"])
    risk_level = norm["risk_level"]

    # -----------------------------------------------------------------
    # Top metrics row
    # -----------------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Risk score</div>
                <div class="metric-value" style="color:{get_risk_color(risk_score)};">
                    {risk_score*100:.1f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Risk level</div>
                <div class="metric-value">{risk_level}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Prediction</div>
                <div class="metric-value">
                    {norm["prediction"].title()}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Manipulative probability</div>
                <div class="metric-value">{norm["manipulative_probability"]*100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown(
        f"""
        <div class="card">
            <div class="section-title">Risk gauge</div>
            <div style="font-family: monospace; font-size: 1rem;">
                {format_confidence_bar(risk_score)}
            </div>
            <div class="small-note">Higher values indicate stronger model confidence in manipulation risk.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # -----------------------------------------------------------------
    # Main tabs
    # -----------------------------------------------------------------
    tab_overview, tab_details, tab_llm, tab_report, tab_raw = st.tabs(
        ["Overview", "Details", "LLM Analysis", "Report", "Raw Output"]
    )

    with tab_overview:
        left, right = st.columns([1.2, 1])

        with left:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Detected Techniques**")
            st.markdown(render_badges(norm["techniques"], kind="tech"), unsafe_allow_html=True)
            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            st.markdown("**Detected Vulnerabilities**")
            st.markdown(render_badges(norm["vulnerabilities"], kind="vuln"), unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Quick summary**")
            if norm["prediction"] == "manipulative":
                st.markdown(
                    '<span class="manip-pill">Manipulative language detected</span>',
                    unsafe_allow_html=True,
                )
                st.write(
                    "The model flags this dialogue as potentially manipulative based on the learned patterns."
                )
            else:
                st.markdown(
                    '<span class="safe-pill">Appears safe / low risk</span>',
                    unsafe_allow_html=True,
                )
                st.write(
                    "The model does not strongly flag this dialogue as manipulative."
                )

            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            st.markdown("**Probabilities**")
            st.write(f"Safe: {norm['safe_probability']*100:.1f}%")
            st.write(f"Manipulative: {norm['manipulative_probability']*100:.1f}%")
            st.markdown("</div>", unsafe_allow_html=True)

    with tab_details:
        st.markdown("### Prediction breakdown")

        d1, d2 = st.columns(2)
        with d1:
            st.markdown("#### Techniques")
            if norm["techniques"]:
                for item in norm["techniques"]:
                    st.write(f"• {item.get('label', 'Unknown')} — {item.get('confidence', 0.0):.2f}")
            else:
                st.info("No technique crossed the threshold.")

        with d2:
            st.markdown("#### Vulnerabilities")
            if norm["vulnerabilities"]:
                for item in norm["vulnerabilities"]:
                    st.write(f"• {item.get('label', 'Unknown')} — {item.get('confidence', 0.0):.2f}")
            else:
                st.info("No vulnerability crossed the threshold.")

        st.markdown("### Original dialogue")
        st.text_area(
            "Dialogue preview",
            value=dialogue,
            height=220,
            label_visibility="collapsed",
        )

    with tab_llm:
        if use_llm:
            try:
                llm = get_llm()
                with st.spinner("Generating explanation and safety guidance..."):
                    explanation = llm.generate_explanation(dialogue, prediction, max_points=max_points)
                    safety_advice = llm.generate_safety_advice(dialogue, prediction)
                    summary = llm.generate_summary(dialogue)

                st.markdown("### Summary")
                st.write(summary)

                st.markdown("### Explanation")
                st.write(explanation)

                st.markdown("### Safety advice")
                st.write(safety_advice)

                st.session_state["llm_summary"] = summary
                st.session_state["llm_explanation"] = explanation
                st.session_state["llm_safety_advice"] = safety_advice

            except Exception as e:
                st.error(f"LLM generation failed: {e}")
                st.info("Check GROQ_API_KEY and GROQ_MODEL in your environment.")
        else:
            st.info("LLM explanation is turned off in the sidebar.")

    with tab_report:
        if use_report and use_llm:
            try:
                llm = get_llm()
                if "llm_summary" in st.session_state:
                    summary = st.session_state["llm_summary"]
                    explanation = st.session_state["llm_explanation"]
                    safety_advice = st.session_state["llm_safety_advice"]
                else:
                    with st.spinner("Generating report content..."):
                        summary = llm.generate_summary(dialogue)
                        explanation = llm.generate_explanation(dialogue, prediction, max_points=max_points)
                        safety_advice = llm.generate_safety_advice(dialogue, prediction)

                report_md = build_report_markdown(
                    dialogue=dialogue,
                    prediction=prediction,
                    explanation=explanation,
                    safety_advice=safety_advice,
                    summary=summary,
                )

                st.markdown("### Markdown report")
                st.code(report_md, language="markdown")

                st.download_button(
                    label="Download report (.md)",
                    data=report_md,
                    file_name="safedialog_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

            except Exception as e:
                st.error(f"Could not generate report: {e}")
        else:
            st.info("Enable the LLM explanation and report toggles in the sidebar.")

    with tab_raw:
        st.json(
            {
                "prediction": prediction,
                "normalized": norm,
            }
        )

    st.markdown(
        f"""
        <div class="footer-note">
            SafeDialog • DistilBERT classifier + Groq LLM explanation
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.info("Paste a conversation or upload a .txt/.pdf file, then click **Analyze conversation**.")
    st.markdown(
        """
        <div class="card">
            <div class="section-title">What SafeDialog does</div>
            <p class="subtle">
                It classifies dialogue as safe or manipulative, predicts likely tactics and vulnerabilities,
                and optionally generates a human-readable explanation and report.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
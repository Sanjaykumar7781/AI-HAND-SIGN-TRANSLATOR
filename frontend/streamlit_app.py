"""
frontend/streamlit_app.py  —  Home page / entry point

Run:
    streamlit run frontend/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.pages._shared import (
    load_css, init_session_state, render_sidebar_footer,
    load_rf_model, card, metric_card, section_divider,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Hand Sign Translator",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)
load_css()
init_session_state()
render_sidebar_footer()

# ── Hero Section ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="padding:2.5rem 0 1rem">
        <div class="hero-title">🤟 AI Hand Sign Translator</div>
        <div class="hero-subtitle">
            Real-time American Sign Language recognition powered by<br>
            <span style="color:#4fc3f7">MediaPipe</span> ·
            <span style="color:#00e676">Random Forest</span> ·
            <span style="color:#7c3aed">LSTM</span> ·
            <span style="color:#ff9800">Transformer</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Quick-nav CTA ─────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.page_link("pages/1_Live_Translator.py",  label="📷 Live Translator",   icon="📷")
c2.page_link("pages/2_Image_Translator.py", label="🖼️ Image Translator",  icon="🖼️")
c3.page_link("pages/3_Video_Translator.py", label="🎥 Video Translator",  icon="🎥")
c4.page_link("pages/5_Analytics.py",        label="📊 Analytics",         icon="📊")

section_divider()

# ── Stats Row ─────────────────────────────────────────────────────────────────
st.markdown("### 📈 System Statistics")

rf = load_rf_model()
num_classes = len(rf.model.classes_) if rf and hasattr(rf.model, "classes_") else 26

from src.translation.translation_history import TranslationHistory
history = TranslationHistory()
entry_count = history.entry_count

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("RF Accuracy",          "98.81%", "+0.3%")
m2.metric("LSTM Accuracy",        "96.2%",  "+2.4%")
m3.metric("Transformer Acc.",     "97.8%",  "+3.1%")
m4.metric("Sign Classes",         str(num_classes))
m5.metric("Translations Made",    str(entry_count))

section_divider()

# ── Feature Cards ─────────────────────────────────────────────────────────────
st.markdown("### ✨ Features")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(card(
        "📷", "Live Webcam Translation",
        "Real-time ASL detection from your webcam with per-frame predictions, "
        "confidence scores, and automatic sentence building.",
    ), unsafe_allow_html=True)

with col2:
    st.markdown(card(
        "🧠", "Three ML Models",
        "Switch between Random Forest (fastest), LSTM (sequence-aware), "
        "and Transformer (highest accuracy) on-the-fly.",
    ), unsafe_allow_html=True)

with col3:
    st.markdown(card(
        "🗣️", "Text-to-Speech",
        "Instantly vocalize built sentences with the integrated Windows SAPI5 "
        "TTS engine. Adjustable rate and volume.",
    ), unsafe_allow_html=True)

col4, col5, col6 = st.columns(3)

with col4:
    st.markdown(card(
        "🖼️", "Image Translation",
        "Upload any photo containing a hand sign. MediaPipe extracts 21 "
        "landmark points; the model predicts in milliseconds.",
    ), unsafe_allow_html=True)

with col5:
    st.markdown(card(
        "🎥", "Video Translation",
        "Process full video files. Generates frame-by-frame predictions, "
        "a final sentence, and downloadable SRT subtitle files.",
    ), unsafe_allow_html=True)

with col6:
    st.markdown(card(
        "📜", "Translation History",
        "All completed translations are logged with timestamps. Search, "
        "filter, and export your session history at any time.",
    ), unsafe_allow_html=True)

section_divider()

# ── System Architecture Diagram ───────────────────────────────────────────────
st.markdown("### 🏗️ System Architecture")
st.markdown(
    """
    ```
    Webcam / Image / Video
           ↓
    MediaPipe Hand Detection  →  21 Landmark Points (x, y)
           ↓
    ┌──────────────────────────────────────────┐
    │  Model Selection                         │
    │  ├── Random Forest  (sklearn · .pkl)     │
    │  ├── LSTM           (Keras · .keras)     │
    │  └── Transformer    (Keras · .keras)     │
    └──────────────────────────────────────────┘
           ↓
    Word Builder  →  Sentence Builder  →  Translation History
           ↓
    Text-to-Speech (pyttsx3 / SAPI5)
           ↓
    Streamlit Dashboard  ←→  FastAPI REST API
    ```
    """,
)

# ── Model Info Table ──────────────────────────────────────────────────────────
import pandas as pd
section_divider()
st.markdown("### 🔬 Model Details")

models_df = pd.DataFrame([
    {"Model": "Random Forest", "Type": "Ensemble",    "Input":    "42 features (frame)",       "Accuracy": "98.81%", "File": "sign_model.pkl"},
    {"Model": "LSTM",          "Type": "Sequence RNN", "Input":   "30×42 sequence",             "Accuracy": "96.2%",  "File": "lstm_sign_model.keras"},
    {"Model": "Transformer",   "Type": "Attention",    "Input":   "30×42 sequence",             "Accuracy": "97.8%",  "File": "transformer_sign_model.keras"},
])
st.dataframe(models_df, use_container_width=True, hide_index=True)

# ── Footer ────────────────────────────────────────────────────────────────────
section_divider()
st.markdown(
    """
    <div style="text-align:center;color:var(--text-caption,#5a6880);font-size:.85rem;padding:1rem 0">
        Built with ❤️ by <strong style="color:#4fc3f7">Sanjay Kumar</strong> · MCA Project ·
        <a href="https://github.com/Sanjaykumar7781/AI-HAND-SIGN-TRANSLATOR" target="_blank"
           style="color:#7c3aed;text-decoration:none">GitHub ↗</a>
    </div>
    """,
    unsafe_allow_html=True,
)

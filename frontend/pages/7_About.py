"""
frontend/pages/7_About.py
Project overview, architecture, tech stack, and developer info.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from frontend.pages._shared import page_setup, section_divider

page_setup("About", "ℹ️")

st.markdown('<div class="page-title">ℹ️ About This Project</div>', unsafe_allow_html=True)

# ── Hero summary ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="card animate-in" style="padding:2rem;text-align:center;background:
         linear-gradient(135deg,rgba(79,195,247,.08),rgba(124,58,237,.08))">
        <div style="font-size:3.5rem">🤟</div>
        <h2 style="color:#4fc3f7;font-family:'Space Grotesk',sans-serif;
                   font-size:1.8rem;margin:.5rem 0">AI Hand Sign Translator</h2>
        <p style="color:#8892b0;max-width:600px;margin:0 auto;line-height:1.7">
            A full-stack machine-learning system that detects, translates,
            and vocalises American Sign Language (ASL) gestures in real time
            using MediaPipe, Random Forest, LSTM, and Transformer models.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

section_divider()

# ── Two-column layout ──────────────────────────────────────────────────────────
col_l, col_r = st.columns([1, 1], gap="large")

with col_l:
    st.markdown("### 👨‍💻 Developer")
    st.markdown(
        """
        <div class="card">
            <div class="card-title">🎓 Profile</div>
            <table style="width:100%;border-collapse:collapse;color:var(--text-primary)">
                <tr><td style="color:var(--text-muted);padding:.4rem 0;width:45%">Name</td>
                    <td><strong>Sanjay Kumar</strong></td></tr>
                <tr><td style="color:var(--text-muted);padding:.4rem 0">Course</td>
                    <td><strong>MCA (Master of Computer Applications)</strong></td></tr>
                <tr><td style="color:var(--text-muted);padding:.4rem 0">Project</td>
                    <td><strong>AI Hand Sign Translator</strong></td></tr>
                <tr><td style="color:var(--text-muted);padding:.4rem 0">GitHub</td>
                    <td><a href="https://github.com/Sanjaykumar7781/AI-HAND-SIGN-TRANSLATOR"
                           style="color:#4fc3f7" target="_blank">Sanjaykumar7781 ↗</a></td></tr>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_divider()

    st.markdown("### 🎯 Project Goals")
    goals = [
        "Break communication barriers for the deaf/mute community",
        "Provide real-time, low-latency ASL recognition",
        "Compare multiple ML architectures on the same task",
        "Build a production-ready, modular ML pipeline",
        "Enable future mobile / cloud deployment via FastAPI",
    ]
    for g in goals:
        st.markdown(f"✅ {g}")

with col_r:
    st.markdown("### 🛠️ Technology Stack")
    st.markdown(
        """
        <div class="card">
            <div class="card-title">Core Libraries</div>
        """,
        unsafe_allow_html=True,
    )

    tech = [
        ("🖐️", "MediaPipe",         "Google's hand landmark detection"),
        ("👁️", "OpenCV",            "Frame capture & preprocessing"),
        ("🌲", "Scikit-Learn",       "Random Forest classifier"),
        ("🧠", "TensorFlow/Keras",  "LSTM & Transformer models"),
        ("⚡", "FastAPI",            "REST API backend"),
        ("🌐", "Streamlit",         "Web dashboard frontend"),
        ("📊", "Plotly",            "Interactive analytics charts"),
        ("🗣️", "pyttsx3",           "Text-to-speech engine"),
        ("🐼", "Pandas / NumPy",    "Data processing"),
        ("💾", "SQLAlchemy",        "Database ORM"),
    ]

    for icon, name, desc in tech:
        st.markdown(
            f'<div class="tech-badge">{icon} <strong>{name}</strong>'
            f'<span style="color:var(--text-caption);margin-left:.5rem;font-size:.78rem">'
            f'— {desc}</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

# ── Architecture ───────────────────────────────────────────────────────────────
section_divider()
st.markdown("### 🏗️ Architecture Overview")

st.markdown(
    """
    <div class="card">
    <div class="card-title">Pipeline</div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    ```
    Input Layer
    ├── 📷 Webcam  (cv2.VideoCapture)
    ├── 🖼️ Image   (PIL / cv2.imread)
    └── 🎥 Video   (cv2.VideoCapture on file)
            ↓
    Detection Layer
    └── 🖐️ MediaPipe Hands  →  21 landmarks × (x, y)  =  42 features
            ↓
    Inference Layer
    ├── 🌲 Random Forest   (sklearn · 42 features · frame-level)
    ├── 🧠 LSTM            (Keras  · 30×42 sequence)
    └── ⚡ Transformer     (Keras  · 30×42 sequence)
            ↓
    Post-processing
    └── 📝 WordBuilder  →  SentenceBuilder  →  TranslationHistory
            ↓
    Output Layer
    ├── 🗣️ Text-to-Speech  (pyttsx3 / SAPI5)
    ├── 🌐 Streamlit Dashboard
    └── 🚀 FastAPI REST API  →  Mobile / Cloud
    ```
    """,
)
st.markdown("</div>", unsafe_allow_html=True)

# ── Features ───────────────────────────────────────────────────────────────────
section_divider()
st.markdown("### ✨ Feature Matrix")

import pandas as pd
features_df = pd.DataFrame([
    {"Feature": "Real-time webcam detection",    "RF": "✅", "LSTM": "✅", "Transformer": "✅"},
    {"Feature": "Image upload prediction",       "RF": "✅", "LSTM": "❌", "Transformer": "❌"},
    {"Feature": "Video file translation",        "RF": "✅", "LSTM": "❌", "Transformer": "❌"},
    {"Feature": "Sequence-aware recognition",    "RF": "❌", "LSTM": "✅", "Transformer": "✅"},
    {"Feature": "Text-to-speech output",         "RF": "✅", "LSTM": "✅", "Transformer": "✅"},
    {"Feature": "SRT subtitle generation",       "RF": "✅", "LSTM": "❌", "Transformer": "❌"},
    {"Feature": "Translation history",           "RF": "✅", "LSTM": "✅", "Transformer": "✅"},
    {"Feature": "FastAPI REST endpoint",         "RF": "✅", "LSTM": "❌", "Transformer": "❌"},
])
st.dataframe(features_df, use_container_width=True, hide_index=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
section_divider()
st.markdown(
    """
    <div style="text-align:center;color:var(--text-caption);font-size:.85rem;padding:1rem 0">
        MIT Licence · 2024–2026 · Built with ❤️ for the AI/ML community
    </div>
    """,
    unsafe_allow_html=True,
)

"""
Streamlit frontend for the AI Hand Sign Translator.

Run:
    streamlit run frontend/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import requests
import streamlit as st

# Project root on path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ai.gemini_service import GeminiService
from src.translation.translation_history import TranslationHistory

API_URL = os.getenv("API_URL", "http://localhost:8000")

# ---------------------------------------------------------------------------
# Page config & dark theme
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Hand Sign Translator",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0e1117; color: #fafafa; }
    .main-header { font-size: 2.2rem; font-weight: 700; color: #4fc3f7; }
    .sub-header  { color: #90a4ae; margin-bottom: 1.5rem; }
    .card { background: #1a1f2e; padding: 1.2rem; border-radius: 10px;
            border: 1px solid #2d3748; margin-bottom: 1rem; }
  </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

PAGES = {
    "Home": "home",
    "Live Translator": "live",
    "Image Translator": "image",
    "Video Translator": "video",
    "History": "history",
    "AI Enhance": "ai",
}

st.sidebar.title("🤟 Sign Translator")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", list(PAGES.keys()))
st.sidebar.markdown("---")
st.sidebar.caption(f"API: `{API_URL}`")
dark_mode = st.sidebar.toggle("Dark Mode", value=True)

if not dark_mode:
    st.markdown("<style>.stApp{background:#f5f5f5;color:#111;}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def page_home():
    st.markdown('<p class="main-header">AI Hand Sign Translator</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Real-time hand sign recognition powered by MediaPipe & ML</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="card">**Live** — Webcam sign detection via CLI (`python main.py`)</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="card">**Image** — Upload a photo and predict the sign</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="card">**Video** — Translate signs from video files</div>', unsafe_allow_html=True)

    st.info("For live webcam translation, run `python main.py` → option 1. Use this UI for image, video, history, and AI features.")


def page_live():
    st.header("Live Translator")
    st.write("Upload a single webcam frame for prediction (via API), or use the CLI for full live mode.")
    frame = st.camera_input("Capture a sign")
    if frame and st.button("Predict Sign"):
        with st.spinner("Predicting..."):
            try:
                resp = requests.post(
                    f"{API_URL}/predict-live",
                    files={"file": ("frame.jpg", frame.getvalue(), "image/jpeg")},
                    timeout=30,
                )
                if resp.ok:
                    data = resp.json()
                    st.success(f"**{data['prediction']}** — {data['confidence']:.1f}% confidence")
                else:
                    st.error(resp.json().get("detail", resp.text))
            except requests.ConnectionError:
                st.warning("API not running. Start with: `uvicorn backend.api.app:app --reload`")


def page_image():
    st.header("Image Translator")
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded and st.button("Translate Image"):
        with st.spinner("Processing..."):
            try:
                resp = requests.post(
                    f"{API_URL}/predict-image",
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    timeout=60,
                )
                if resp.ok:
                    data = resp.json()
                    st.image(uploaded, caption="Uploaded image", use_container_width=True)
                    st.success(f"Prediction: **{data['prediction']}** ({data['confidence']:.1f}%)")
                else:
                    st.error(resp.json().get("detail", resp.text))
            except requests.ConnectionError:
                st.warning("API not running. Start the backend first.")


def page_video():
    st.header("Video Translator")
    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if uploaded and st.button("Translate Video"):
        with st.spinner("Translating video (this may take a while)..."):
            try:
                resp = requests.post(
                    f"{API_URL}/predict-video",
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    params={"show_preview": False},
                    timeout=600,
                )
                if resp.ok:
                    data = resp.json()
                    st.success(f"**Final translation:** {data['final_sentence'] or '(empty)'}")
                    st.write(f"Frames processed: {data['frames_processed']}")
                    if data.get("subtitle_path") and os.path.isfile(data["subtitle_path"]):
                        with open(data["subtitle_path"], encoding="utf-8") as f:
                            st.download_button("Download Subtitles (.srt)", f.read(), "subtitles.srt")
                    if data.get("summary_path") and os.path.isfile(data["summary_path"]):
                        with open(data["summary_path"], encoding="utf-8") as f:
                            st.download_button("Download Summary", f.read(), "summary.txt")
                else:
                    st.error(resp.json().get("detail", resp.text))
            except requests.ConnectionError:
                st.warning("API not running. Start the backend first.")


def page_history():
    st.header("Translation History")
    query = st.text_input("Search history")
    history = TranslationHistory()
    entries = history.search(query) if query else history.get_all()

    if not entries:
        st.info("No translations saved yet.")
        return

    for entry in entries:
        with st.expander(entry["timestamp"]):
            st.write(entry["text"])

    if st.button("Export History"):
        path = history.export()
        with open(path, encoding="utf-8") as f:
            st.download_button("Download Export", f.read(), "history_export.txt")


def page_ai():
    st.header("AI Enhance (Gemini)")
    text = st.text_area("Raw sign translation", placeholder="I AM FINE THANK YOU")
    gemini = GeminiService()

    if not gemini.available:
        st.warning("Set `GEMINI_API_KEY` environment variable to enable AI features.")

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Correct") and text:
            st.info(gemini.correct_sentence(text))
    with col2:
        if st.button("Improve Grammar") and text:
            st.info(gemini.improve_grammar(text))
    with col3:
        if st.button("Complete Context") and text:
            st.info(gemini.complete_context(text))

    if st.button("Get Suggestions") and text:
        for i, suggestion in enumerate(gemini.get_suggestions(text), 1):
            st.write(f"{i}. {suggestion}")


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

routes = {
    "home": page_home,
    "live": page_live,
    "image": page_image,
    "video": page_video,
    "history": page_history,
    "ai": page_ai,
}
routes[PAGES[page]]()

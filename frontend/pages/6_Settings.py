"""
frontend/pages/6_Settings.py
App-wide settings: theme, model, speech, API mode.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from frontend.pages._shared import (
    page_setup, load_rf_model, load_lstm_model, load_transformer_model,
    section_divider, status_badge,
)

page_setup("Settings", "⚙️")

st.markdown('<div class="page-title">⚙️ Settings</div>', unsafe_allow_html=True)
st.markdown("Configure appearance, model selection, speech, and API connectivity.")
section_divider()

# ── Layout ─────────────────────────────────────────────────────────────────────
col_l, col_r = st.columns(2, gap="large")

# ─── Left: Appearance + Model ──────────────────────────────────────────────────
with col_l:
    # -- Theme --
    st.markdown("### 🎨 Appearance")
    st.markdown(
        '<div class="card" style="padding:1.25rem">',
        unsafe_allow_html=True,
    )
    theme_options = ["Dark", "Light"]
    current_theme = st.session_state.get("theme", "Dark")
    new_theme = st.radio(
        "Theme",
        theme_options,
        index=theme_options.index(current_theme),
        horizontal=True,
        label_visibility="collapsed",
    )
    if new_theme != current_theme:
        st.session_state.theme = new_theme
        st.toast(f"Theme switched to {new_theme}", icon="🎨")
        st.rerun()
    st.markdown(
        f'Current: {status_badge(True, new_theme + " Mode")}',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    section_divider()

    # -- Model Selection --
    st.markdown("### 🧠 Inference Model")
    st.markdown(
        '<div class="card" style="padding:1.25rem">',
        unsafe_allow_html=True,
    )
    models = ["Random Forest", "LSTM", "Transformer"]
    current_model = st.session_state.get("selected_model", "Random Forest")
    new_model = st.selectbox(
        "Active Model",
        models,
        index=models.index(current_model),
        label_visibility="collapsed",
    )
    if new_model != current_model:
        st.session_state.selected_model = new_model
        st.toast(f"Model switched to {new_model}", icon="🧠")

    # Model status checks
    st.markdown("**Model Availability:**")

    # Check models — errors are stored in session_state by loaders in _shared.py
    model_checks = [
        ("Random Forest", load_rf_model(),   "_rf_error"),
        ("LSTM",          load_lstm_model(),  "_lstm_error"),
        ("Transformer",   load_transformer_model(), "_tr_error"),
    ]

    for name, predictor, err_key in model_checks:
        ok = predictor is not None
        err_msg = st.session_state.get(err_key, "")
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:.5rem;margin:.4rem 0">'
            f'<span style="min-width:110px">{name}</span> {status_badge(ok)}'
            f'</div>',
            unsafe_allow_html=True,
        )
        if not ok and err_msg:
            # Show first line of error cleanly
            first_line = err_msg.split("\n")[0]
            hint = err_msg.split("\n")[1] if "\n" in err_msg else ""
            st.markdown(
                f'<div style="color:var(--text-muted);font-size:.8rem;'
                f'margin:-.2rem 0 .5rem 1rem;padding:.4rem .8rem;'
                f'background:rgba(255,82,82,.06);border-left:2px solid #ff5252;'
                f'border-radius:0 4px 4px 0">'
                f'⚠️ {first_line}'
                + (f'<br><span style="color:#4fc3f7">{hint}</span>' if hint else "")
                + f'</div>',
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)


# ─── Right: Speech + API ───────────────────────────────────────────────────────
with col_r:
    st.markdown("### 🗣️ Speech Settings")
    st.markdown(
        '<div class="card" style="padding:1.25rem">',
        unsafe_allow_html=True,
    )

    voice_opt = st.selectbox(
        "Voice",
        ["Default (SAPI5 – Zira)", "Default (SAPI5 – David)"],
        label_visibility="visible",
    )

    tts_rate = st.slider(
        "Speech Rate (words/min)",
        min_value=50, max_value=350,
        value=st.session_state.get("tts_rate", 165),
        step=5,
    )
    st.session_state.tts_rate = tts_rate

    tts_vol = st.slider(
        "Volume",
        min_value=0.0, max_value=1.0,
        value=st.session_state.get("tts_volume", 1.0),
        step=0.05,
    )
    st.session_state.tts_volume = tts_vol

    if st.button("🔊 Test Speech", use_container_width=True):
        try:
            import time
            from src.speech.text_to_speech import speak
            speak("AI Hand Sign Translator is ready.",
                  pump_callback=lambda: time.sleep(0.01))
            st.success("✅ Speech test successful!")
        except Exception as e:
            st.error(f"TTS error: {e}")

    st.markdown("</div>", unsafe_allow_html=True)
    section_divider()

    st.markdown("### 🌐 API Settings")
    st.markdown(
        '<div class="card" style="padding:1.25rem">',
        unsafe_allow_html=True,
    )
    api_mode = st.toggle(
        "Use FastAPI Backend (instead of direct imports)",
        value=st.session_state.get("api_mode", False),
    )
    st.session_state.api_mode = api_mode

    api_url = st.text_input(
        "FastAPI URL",
        value=st.session_state.get("api_url", "http://localhost:8000"),
    )
    st.session_state.api_url = api_url

    if api_mode:
        if st.button("🏓 Test API Connection", use_container_width=True):
            try:
                import requests
                resp = requests.get(f"{api_url}/health", timeout=5)
                if resp.ok:
                    st.success(f"✅ API is online: {resp.json()}")
                else:
                    st.error(f"API returned {resp.status_code}")
            except Exception as e:
                st.error(f"Cannot reach API: {e}")
    else:
        st.info("Direct mode: Streamlit imports models locally (no API needed).")

    st.markdown("</div>", unsafe_allow_html=True)

# ── Confidence threshold ───────────────────────────────────────────────────────
section_divider()
st.markdown("### 🎯 Detection Settings")
st.markdown('<div class="card" style="padding:1.25rem">', unsafe_allow_html=True)
conf_thresh = st.slider(
    "Minimum Confidence Threshold (%)",
    min_value=10, max_value=90,
    value=st.session_state.get("conf_threshold", 40),
    step=5,
    help="Predictions below this threshold are discarded as 'nothing'.",
)
st.session_state["conf_threshold"] = conf_thresh

wb_buf = st.slider(
    "Word Builder Buffer Size (frames)",
    min_value=5, max_value=40,
    value=st.session_state.get("wb_buffer", 15),
    step=5,
    help="Number of frames to accumulate before committing a letter.",
)
st.session_state["wb_buffer"] = wb_buf
st.markdown("</div>", unsafe_allow_html=True)

# ── Reset ──────────────────────────────────────────────────────────────────────
section_divider()
if st.button("↩️ Reset All Settings to Defaults", type="secondary"):
    for key in ["theme", "selected_model", "api_mode", "tts_rate", "tts_volume",
                "conf_threshold", "wb_buffer"]:
        if key in st.session_state:
            del st.session_state[key]
    st.toast("Settings reset to defaults!", icon="↩️")
    st.rerun()

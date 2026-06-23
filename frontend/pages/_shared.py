"""
frontend/pages/_shared.py
Shared utilities imported by every Streamlit page:
  - Project root injection
  - CSS loader
  - Session state initialisation
  - Cached model loaders
"""
from __future__ import annotations

import sys
from pathlib import Path

# pyrefly: ignore [missing-import]
import streamlit as st

# ── Project root ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent   # …/AI HAND SIGN TRANSLATOR
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ── CSS loader ────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _read_css() -> str:
    """Read styles.css from disk once — result is cached for the server lifetime."""
    css_path = Path(__file__).resolve().parent.parent / "styles.css"
    return css_path.read_text(encoding="utf-8") if css_path.exists() else ""


def load_css() -> None:
    """Inject frontend/styles.css into every page (CSS is disk-cached)."""
    css = _read_css()
    if css:
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ── Page config helper ────────────────────────────────────────────────────────
def page_setup(title: str, icon: str = "🤟") -> None:
    """Call at the top of every page to apply consistent config + CSS."""
    st.set_page_config(
        page_title=f"{title} | AI Hand Sign Translator",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_css()
    init_session_state()
    render_sidebar_footer()


# ── Session state ─────────────────────────────────────────────────────────────
def init_session_state() -> None:
    defaults: dict = {
        "theme":          "Dark",
        "selected_model": "Random Forest",
        "api_mode":       False,       # True → call FastAPI; False → direct imports
        "api_url":        "http://localhost:8000",
        "run_webcam":     False,
        "last_prediction": "—",
        "last_confidence": 0.0,
        "sentence":       "",          # live sentence accumulator (string, not WordBuilder)
        "tts_rate":       165,
        "tts_volume":     1.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_sidebar_footer() -> None:
    with st.sidebar:
        st.markdown("---")
        st.markdown(
            """
            <div style="text-align:center;color:#5a6880;font-size:0.78rem;padding:0.5rem 0">
              🤟 AI Hand Sign Translator<br>
              <span style="color:#4fc3f7">v2.0</span> · Sanjay Kumar · MCA
            </div>
            """,
            unsafe_allow_html=True,
        )


# ── Cached model loaders ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading Random Forest model…")
def load_rf_model():
    try:
        from src.inference.predict import SignPredictor, MODEL_PATH
        abs_path = str(ROOT / MODEL_PATH)
        return SignPredictor(abs_path)
    except Exception as e:
        st.session_state["_rf_error"] = str(e)
        return None


@st.cache_resource(show_spinner="Loading LSTM model…")
def load_lstm_model():
    """Returns None if the LSTM .keras file hasn't been trained yet."""
    try:
        from src.inference.predict_lstm import LSTMSignPredictor, LSTM_MODEL_PATH, ENCODER_PATH as LSTM_ENC
        abs_model   = str(ROOT / LSTM_MODEL_PATH)
        abs_encoder = str(ROOT / LSTM_ENC)
        import os
        if not os.path.isfile(abs_model):
            st.session_state["_lstm_error"] = (
                f"Model file not found: {abs_model}\n"
                "Run: python main.py  →  Option 5 (Train LSTM)"
            )
            return None
        return LSTMSignPredictor(abs_model, abs_encoder)
    except Exception as e:
        st.session_state["_lstm_error"] = str(e)
        return None


@st.cache_resource(show_spinner="Loading Transformer model…")
def load_transformer_model():
    try:
        from src.inference.predict_transformer import (
            TransformerSignPredictor, TRANSFORMER_MODEL_PATH, ENCODER_PATH as TR_ENC,
        )
        abs_model   = str(ROOT / TRANSFORMER_MODEL_PATH)
        abs_encoder = str(ROOT / TR_ENC)
        import os
        if not os.path.isfile(abs_model):
            st.session_state["_tr_error"] = (
                f"Model file not found: {abs_model}\n"
                "Run: python main.py  →  Option 6 (Train Transformer)"
            )
            return None
        return TransformerSignPredictor(abs_model, abs_encoder)
    except Exception as e:
        st.session_state["_tr_error"] = str(e)
        return None


def get_active_model():
    """Return the currently selected cached predictor (or None)."""
    sel = st.session_state.get("selected_model", "Random Forest")
    if sel == "Random Forest":
        return load_rf_model()
    if sel == "LSTM":
        return load_lstm_model()
    if sel == "Transformer":
        return load_transformer_model()
    return None


# ── UI helpers ────────────────────────────────────────────────────────────────
def card(icon: str, title: str, body: str) -> str:
    return (
        f'<div class="card animate-in">'
        f'<span class="card-icon">{icon}</span>'
        f'<div class="card-title">{title}</div>'
        f'<div class="card-body">{body}</div>'
        f'</div>'
    )


def metric_card(value: str, label: str, delta: str = "") -> str:
    delta_html = f'<div class="metric-delta">▲ {delta}</div>' if delta else ""
    return (
        f'<div class="metric-card animate-in">'
        f'<span class="metric-value">{value}</span>'
        f'<div class="metric-label">{label}</div>'
        f'{delta_html}'
        f'</div>'
    )


def prediction_panel(sign: str = "—", confidence: float = 0.0) -> str:
    return (
        f'<div class="prediction-panel">'
        f'<p style="color:var(--text-muted);margin:0;font-size:.85rem;text-transform:uppercase;letter-spacing:1px">Current Sign</p>'
        f'<span class="prediction-sign">{sign}</span>'
        f'<span class="confidence-badge">{confidence:.1f}% confidence</span>'
        f'</div>'
    )


def sentence_strip(text: str) -> str:
    content = text if text.strip() else '<span class="sentence-placeholder">Start signing to build a sentence…</span>'
    return f'<div class="sentence-strip">{content}</div>'


def history_entry_html(ts: str, text: str) -> str:
    return (
        f'<div class="history-entry">'
        f'<div class="history-ts">🕐 {ts}</div>'
        f'<div class="history-text">{text}</div>'
        f'</div>'
    )


def section_divider() -> None:
    st.markdown('<hr class="section-divider"/>', unsafe_allow_html=True)


def status_badge(online: bool, label: str = "") -> str:
    cls = "status-online" if online else "status-offline"
    dot = "🟢" if online else "🔴"
    lbl = label or ("Online" if online else "Offline")
    return f'<span class="status-badge {cls}">{dot} {lbl}</span>'

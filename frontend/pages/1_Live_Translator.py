from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import streamlit as st

# Shared utilities (handles sys.path injection)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from frontend.pages._shared import (
    page_setup, get_active_model, load_rf_model, load_lstm_model, load_transformer_model,
    prediction_panel, sentence_strip, section_divider, status_badge,
)


@st.cache_resource(show_spinner=False)
def _get_hand_detector():
    """MediaPipe HandDetector — initialised ONCE for the whole Streamlit server."""
    from src.detection.hand_detector import HandDetector
    return HandDetector()


page_setup("Live Translator", "📷")

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown('<div class="page-title">📷 Live Translator</div>', unsafe_allow_html=True)

sel_model = st.session_state.get("selected_model", "Random Forest")
st.markdown(
    f'Using model: {status_badge(True, sel_model)} '
    f'<span style="color:var(--text-muted);font-size:.85rem">'
    f'&nbsp;(change in ⚙️ Settings)</span>',
    unsafe_allow_html=True,
)
st.markdown("<br>", unsafe_allow_html=True)

# ── Layout ─────────────────────────────────────────────────────────────────────
col_feed, col_panel = st.columns([2, 1], gap="large")

# ─── Right Control Panel ───────────────────────────────────────────────────────
with col_panel:
    st.markdown("#### Controls")
    btn_col1, btn_col2 = st.columns(2)

    if btn_col1.button("▶ Start", type="primary", use_container_width=True, key="btn_start"):
        st.session_state.run_webcam = True
        st.session_state.sentence = ""
        st.session_state.last_prediction = "—"
        st.session_state.last_confidence = 0.0
        st.rerun()

    if btn_col2.button("⏹ Stop", use_container_width=True, key="btn_stop"):
        st.session_state.run_webcam = False
        st.rerun()

    st.markdown("---")

    # Live prediction display (updates during loop via session state)
    pred_placeholder = st.empty()
    sent_placeholder = st.empty()

    pred_placeholder.markdown(
        prediction_panel(
            st.session_state.last_prediction,
            st.session_state.last_confidence,
        ),
        unsafe_allow_html=True,
    )
    sent_placeholder.markdown(
        sentence_strip(st.session_state.sentence),
        unsafe_allow_html=True,
    )

    section_divider()

    # Action buttons
    a1, a2, a3 = st.columns(3)
    speak_clicked = a1.button("🗣️", help="Speak sentence", use_container_width=True)
    clear_clicked = a2.button("🗑️", help="Clear sentence", use_container_width=True)
    save_clicked  = a3.button("💾", help="Save to history", use_container_width=True)

    if clear_clicked:
        st.session_state.sentence = ""
        st.session_state.last_prediction = "—"
        st.session_state.last_confidence = 0.0
        # Reset the persisted WordBuilder so it doesn't accumulate stale letters
        if "_word_builder" in st.session_state:
            st.session_state["_word_builder"].clear()
        st.rerun()

    if save_clicked and st.session_state.sentence.strip():
        from src.translation.translation_history import TranslationHistory
        TranslationHistory().save(st.session_state.sentence)
        st.toast("✅ Saved to history!", icon="💾")

    if speak_clicked and st.session_state.sentence.strip():
        try:
            from src.speech.text_to_speech import speak
            with st.spinner("Speaking…"):
                speak(st.session_state.sentence.strip(),
                      pump_callback=lambda: time.sleep(0.01))
        except Exception as e:
            st.error(f"TTS error: {e}")

    section_divider()
    st.markdown("#### Tips")
    st.info("Hold a sign steady for ~1s to register. **Nothing** gesture re-arms. "
            "Use **DEL** sign to backspace, **SPACE** sign to add a space.")

# ─── Left Video Feed ───────────────────────────────────────────────────────────
with col_feed:
    frame_window = st.empty()

    if not st.session_state.run_webcam:
        frame_window.markdown(
            """
            <div style="background:var(--bg-card);border:2px dashed var(--border);
                        border-radius:16px;padding:4rem;text-align:center;">
                <div style="font-size:4rem">📷</div>
                <div style="color:var(--text-muted);margin-top:1rem;font-size:1.1rem">
                    Webcam is offline<br>
                    <span style="font-size:.9rem">Click <strong>▶ Start</strong> to begin</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        # ── Model & helpers init ───────────────────────────────────────────────
        from src.translation.word_builder import WordBuilder

        # HandDetector: cached for the server lifetime (MediaPipe init is expensive)
        detector = _get_hand_detector()

        # WordBuilder: persisted in session_state so it survives Streamlit reruns
        if "_word_builder" not in st.session_state:
            st.session_state["_word_builder"] = WordBuilder()
        wb = st.session_state["_word_builder"]

        predictor = get_active_model()

        # Sequence buffer for LSTM / Transformer
        seq_buffer = None
        if sel_model in ("LSTM", "Transformer"):
            from src.utils.sequence_utils import SequenceBuffer
            seq_buffer = SequenceBuffer(sequence_length=30)

        if predictor is None:
            frame_window.error(
                f"⚠️ {sel_model} model not loaded. "
                "Train the model first or switch to Random Forest in ⚙️ Settings."
            )
            st.session_state.run_webcam = False
            st.stop()

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Cannot access webcam. Check camera permissions.")
            st.session_state.run_webcam = False
            st.stop()

        # ── Capture loop ──────────────────────────────────────────────────────
        fail_count = 0
        while st.session_state.run_webcam:
            ret, frame = cap.read()
            if not ret:
                fail_count += 1
                if fail_count > 30:
                    st.error("Webcam disconnected.")
                    break
                continue
            fail_count = 0

            frame, landmarks = detector.detect_hand(frame)

            # ── Inference ─────────────────────────────────────────────────────
            pred = "no hand"
            conf = 0.0

            if sel_model == "Random Forest":
                if len(landmarks) == 21:
                    pred, conf = predictor.predict_landmarks(landmarks)
            else:
                if seq_buffer:
                    if len(landmarks) == 21:
                        seq_buffer.append(landmarks)
                    else:
                        seq_buffer.append_empty()
                    seq = seq_buffer.get_sequence()
                    if seq is not None:
                        pred, conf = predictor.predict_sequence(seq)
                    else:
                        pred = "buffering…"

            # ── Word builder ──────────────────────────────────────────────────
            if pred not in ("no hand", "buffering…", "nothing", "—"):
                new_text = wb.update(pred)
                st.session_state.sentence = new_text

            st.session_state.last_prediction = pred
            st.session_state.last_confidence = conf

            # ── Overlay on frame ──────────────────────────────────────────────
            cv2.putText(frame, f"{pred}  {conf:.0f}%",
                        (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
            cv2.putText(frame, st.session_state.sentence or "(empty)",
                        (12, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 0), 2)

            # ── Push to browser ───────────────────────────────────────────────
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_window.image(frame_rgb, channels="RGB", use_container_width=True)

            # Update side panel
            pred_placeholder.markdown(prediction_panel(pred, conf), unsafe_allow_html=True)
            sent_placeholder.markdown(sentence_strip(st.session_state.sentence), unsafe_allow_html=True)

        cap.release()
        st.session_state.run_webcam = False

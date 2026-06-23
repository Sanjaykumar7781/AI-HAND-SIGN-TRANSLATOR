"""
frontend/pages/2_Image_Translator.py
Upload an image → MediaPipe landmark extraction → RF prediction.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from frontend.pages._shared import (
    page_setup, load_rf_model, prediction_panel, section_divider, status_badge,
)

page_setup("Image Translator", "🖼️")

st.markdown('<div class="page-title">🖼️ Image Translator</div>', unsafe_allow_html=True)
st.markdown(
    "Upload a photo containing a hand sign. MediaPipe will extract "
    "21 landmarks and the Random Forest model will predict the sign.",
)

section_divider()

# ── Layout ─────────────────────────────────────────────────────────────────────
col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown("#### 📤 Upload Image")
    uploaded = st.file_uploader(
        "Supported formats: JPG, JPEG, PNG",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded:
        st.image(uploaded, caption="Uploaded image", use_container_width=True)
        st.markdown(
            f'<span class="feature-tag">📁 {uploaded.name}</span>'
            f'<span class="feature-tag">📦 {len(uploaded.getvalue())//1024} KB</span>',
            unsafe_allow_html=True,
        )

with col_result:
    st.markdown("#### 🔍 Prediction")

    if not uploaded:
        st.markdown(
            """
            <div style="background:var(--bg-card);border:2px dashed var(--border);
                        border-radius:16px;padding:3rem;text-align:center;">
                <div style="font-size:3rem">🖼️</div>
                <div style="color:var(--text-muted);margin-top:1rem">
                    Upload an image to begin
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        detect_btn = st.button("🔍 Detect Hand Sign", type="primary", use_container_width=True)

        result_placeholder = st.empty()

        if detect_btn:
            with st.spinner("Processing landmarks…"):
                # Save to temp file
                suffix = Path(uploaded.name).suffix or ".jpg"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name

                try:
                    from src.feature_extraction.landmark_extractor import extract_landmarks
                    landmarks = extract_landmarks(tmp_path)
                finally:
                    os.unlink(tmp_path)

            if landmarks is None:
                result_placeholder.error(
                    "❌ No hand detected in the image.\n\n"
                    "Tips: ensure the hand is clearly visible with good lighting."
                )
            else:
                rf = load_rf_model()
                if rf is None:
                    result_placeholder.error("❌ Random Forest model not loaded.")
                else:
                    import pandas as pd
                    frame_df = pd.DataFrame([landmarks], columns=rf.model.feature_names_in_)
                    prediction = rf.model.predict(frame_df)[0]
                    confidence = float(max(rf.model.predict_proba(frame_df)[0]) * 100)

                    result_placeholder.markdown(
                        prediction_panel(str(prediction), confidence),
                        unsafe_allow_html=True,
                    )

                    section_divider()

                    # Action buttons
                    b1, b2 = st.columns(2)

                    if b1.button("🗣️ Speak Result", use_container_width=True):
                        try:
                            import time
                            from src.speech.text_to_speech import speak
                            with st.spinner("Speaking…"):
                                speak(str(prediction), pump_callback=lambda: time.sleep(0.01))
                        except Exception as e:
                            st.error(f"TTS error: {e}")

                    if b2.button("💾 Save to History", use_container_width=True):
                        from src.translation.translation_history import TranslationHistory
                        TranslationHistory().save(str(prediction))
                        st.toast("✅ Saved!", icon="💾")

                    # Show landmark data
                    with st.expander("🗺️ Extracted Landmarks (21 points)"):
                        lm_pairs = [(f"Point {i}", landmarks[i*2], landmarks[i*2+1])
                                    for i in range(min(21, len(landmarks)//2))]
                        lm_df = pd.DataFrame(lm_pairs, columns=["Landmark", "X", "Y"])
                        st.dataframe(lm_df, use_container_width=True, hide_index=True)


                    # Download result card
                    result_text = (
                        f"AI Hand Sign Translator - Image Result\n"
                        f"{'='*40}\n"
                        f"Prediction : {prediction}\n"
                        f"Confidence : {confidence:.2f}%\n"
                        f"Image      : {uploaded.name}\n"
                    )
                    st.download_button(
                        "📥 Download Result (.txt)",
                        data=result_text,
                        file_name="sign_prediction.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )

"""
frontend/pages/3_Video_Translator.py
Upload a video → VideoTranslator → predictions, subtitle, summary download.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from frontend.pages._shared import page_setup, section_divider

page_setup("Video Translator", "🎥")

st.markdown('<div class="page-title">🎥 Video Translator</div>', unsafe_allow_html=True)
st.markdown(
    "Upload a video file. The system processes it frame-by-frame using MediaPipe "
    "and the Random Forest model, then generates a translation and subtitle file."
)
section_divider()

col_up, col_res = st.columns([1, 1], gap="large")

with col_up:
    st.markdown("#### 📤 Upload Video")
    uploaded = st.file_uploader(
        "MP4, AVI, MOV, MKV",
        type=["mp4", "avi", "mov", "mkv"],
        label_visibility="collapsed",
    )
    if uploaded:
        st.video(uploaded)
        st.markdown(
            f'<span class="feature-tag">📁 {uploaded.name}</span>'
            f'<span class="feature-tag">📦 {len(uploaded.getvalue())//1024} KB</span>',
            unsafe_allow_html=True,
        )

with col_res:
    st.markdown("#### 🔍 Translation")
    if not uploaded:
        st.markdown(
            """
            <div style="background:var(--bg-card);border:2px dashed var(--border);
                        border-radius:16px;padding:3rem;text-align:center;">
                <div style="font-size:3rem">🎥</div>
                <div style="color:var(--text-muted);margin-top:1rem">
                    Upload a video to begin
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        process_btn = st.button("⚙️ Process Video", type="primary", use_container_width=True)
        result_placeholder = st.empty()

        if process_btn:
            suffix = Path(uploaded.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name

            try:
                with st.spinner("Translating video — this may take a while…"):
                    from src.video.video_translator import VideoTranslator
                    translator = VideoTranslator()
                    result = translator.translate_video(tmp_path, show_preview=False)
            except Exception as e:
                result_placeholder.error(f"❌ Video processing failed: {e}")
                result = None
            finally:
                os.unlink(tmp_path)

            if result:
                sentence = result.final_sentence or "(no signs detected)"
                st.success(f"✅ Translation complete!")

                st.markdown(
                    f'<div class="sentence-strip">{sentence}</div>',
                    unsafe_allow_html=True,
                )

                m1, m2 = st.columns(2)
                m1.metric("Frames Processed", str(result.frames_processed))
                m2.metric("Translation Length", f"{len(sentence)} chars")

                section_divider()
                st.markdown("#### 📥 Downloads")

                if result.final_sentence:
                    from src.translation.translation_history import TranslationHistory
                    TranslationHistory().save(result.final_sentence)

                    b1, b2 = st.columns(2)
                    if b1.button("🗣️ Speak", use_container_width=True):
                        try:
                            import time
                            from src.speech.text_to_speech import speak
                            speak(result.final_sentence,
                                  pump_callback=lambda: time.sleep(0.01))
                        except Exception as e:
                            st.error(f"TTS error: {e}")

                    st.download_button(
                        "📄 Download Translation (.txt)",
                        data=f"Translation:\n{sentence}\n\nFrames: {result.frames_processed}",
                        file_name="translation.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )

                if result.subtitle_path and os.path.isfile(result.subtitle_path):
                    with open(result.subtitle_path, encoding="utf-8") as f:
                        st.download_button(
                            "🎬 Download Subtitles (.srt)",
                            data=f.read(),
                            file_name="subtitles.srt",
                            mime="text/plain",
                            use_container_width=True,
                        )

                if result.summary_path and os.path.isfile(result.summary_path):
                    with open(result.summary_path, encoding="utf-8") as f:
                        content = f.read()
                    st.download_button(
                        "📋 Download Summary (.txt)",
                        data=content,
                        file_name="summary.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )
                    with st.expander("📋 Preview Summary"):
                        st.text(content)

"""
frontend/pages/4_History.py
View, search, export, and delete translation history.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from frontend.pages._shared import (
    page_setup, history_entry_html, section_divider,
)

page_setup("Translation History", "📜")

st.markdown('<div class="page-title">📜 Translation History</div>', unsafe_allow_html=True)

from src.translation.translation_history import TranslationHistory
history = TranslationHistory()

# ── Toolbar ────────────────────────────────────────────────────────────────────
tb1, tb2, tb3, tb4 = st.columns([3, 1, 1, 1])

with tb1:
    query = st.text_input(
        "Search", placeholder="🔍  Search translations…",
        label_visibility="collapsed",
    )

with tb2:
    export_btn = st.button("📥 Export", use_container_width=True)

with tb3:
    refresh_btn = st.button("🔄 Refresh", use_container_width=True)

with tb4:
    # Sort order
    sort_order = st.selectbox("Sort", ["Newest first", "Oldest first"],
                              label_visibility="collapsed")

section_divider()

# ── Fetch entries ──────────────────────────────────────────────────────────────
entries = history.search(query) if query.strip() else history.get_all()

if sort_order == "Newest first":
    entries = list(reversed(entries))

# ── Metrics ────────────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
col1.metric("Total Entries",   str(history.entry_count))
col2.metric("Showing",         str(len(entries)))
col3.metric("Query",           f'"{query}"' if query else "—")

section_divider()

# ── Export handler ─────────────────────────────────────────────────────────────
if export_btn:
    if entries:
        csv_rows = [f"{e['timestamp']},{e['text']}" for e in entries]
        csv_data = "timestamp,translation\n" + "\n".join(csv_rows)
        st.download_button(
            "💾 Download CSV",
            data=csv_data,
            file_name="translation_history.csv",
            mime="text/csv",
        )
        st.toast(f"Exported {len(entries)} entries!", icon="📥")
    else:
        st.warning("No entries to export.")

# ── Entry list ─────────────────────────────────────────────────────────────────
if not entries:
    st.markdown(
        """
        <div style="background:var(--bg-card);border:2px dashed var(--border);
                    border-radius:16px;padding:3rem;text-align:center;margin-top:1rem">
            <div style="font-size:3rem">📭</div>
            <div style="color:var(--text-muted);margin-top:1rem;font-size:1rem">
                No translations found.<br>
                <span style="font-size:.85rem">Complete a Live, Image, or Video translation to see entries here.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    # Paginate
    PAGE_SIZE = 20
    total_pages = max(1, (len(entries) + PAGE_SIZE - 1) // PAGE_SIZE)
    page_num = st.number_input(
        f"Page (1–{total_pages})", min_value=1, max_value=total_pages,
        value=1, step=1, label_visibility="visible",
    ) if total_pages > 1 else 1

    start = (page_num - 1) * PAGE_SIZE
    page_entries = entries[start: start + PAGE_SIZE]

    for entry in page_entries:
        col_entry, col_del = st.columns([10, 1])
        with col_entry:
            st.markdown(
                history_entry_html(entry["timestamp"], entry["text"]),
                unsafe_allow_html=True,
            )
        with col_del:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🗣️", key=f"speak_{entry['timestamp']}", help="Speak this"):
                try:
                    import time
                    from src.speech.text_to_speech import speak
                    speak(entry["text"], pump_callback=lambda: time.sleep(0.01))
                except Exception as e:
                    st.error(f"TTS: {e}")

    section_divider()

    # DataFrame view
    with st.expander("📊 Table View"):
        df = pd.DataFrame(entries)
        st.dataframe(df, use_container_width=True, hide_index=True)

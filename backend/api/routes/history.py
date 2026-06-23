"""
backend/api/routes/history.py
GET  /history            —  list / search translation history
POST /history/save       —  save a new entry
DELETE /history/clear    —  clear all history
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Query

from backend.api.schemas.models import HistoryEntry, SaveHistoryRequest
from src.translation.translation_history import TranslationHistory

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/history", tags=["History"])

_history = TranslationHistory()


@router.get("", response_model=list[HistoryEntry], summary="Get translation history")
async def get_history(
    query: str | None = Query(None, description="Search term (case-insensitive)"),
    limit: int = Query(100, ge=1, le=1000, description="Max entries to return"),
):
    """Return all (or filtered) translation history entries, newest first."""
    entries = _history.search(query) if query else _history.get_all()
    entries = list(reversed(entries))[:limit]
    return [HistoryEntry(timestamp=e["timestamp"], text=e["text"]) for e in entries]


@router.post("/save", response_model=dict, summary="Save a translation")
async def save_history(body: SaveHistoryRequest):
    """Persist a translation string to history with the current timestamp."""
    success = _history.save(body.text.strip())
    if not success:
        raise HTTPException(status_code=400, detail="Empty text — nothing saved.")
    logger.info("History entry saved: %r", body.text[:60])
    return {"status": "saved", "entry_count": _history.entry_count}


@router.get("/count", response_model=dict, summary="Get entry count")
async def history_count():
    """Return the number of entries in the translation history."""
    return {"count": _history.entry_count}

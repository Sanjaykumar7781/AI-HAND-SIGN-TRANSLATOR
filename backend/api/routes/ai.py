"""
backend/api/routes/ai.py
POST /ai/correct   —  Gemini sentence correction
POST /ai/grammar   —  Gemini grammar improvement
POST /ai/complete  —  Gemini context completion
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from backend.api.schemas.models import GeminiRequest, GeminiResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ai", tags=["AI Enhancement"])


def _get_gemini():
    """Lazily import GeminiService to avoid startup errors if key is missing."""
    from src.ai.gemini_service import GeminiService
    return GeminiService()


@router.post("/correct", response_model=GeminiResponse,
             summary="Correct a raw sign translation")
async def ai_correct(body: GeminiRequest):
    """Use Gemini to correct the grammar and structure of a sign translation."""
    gemini = _get_gemini()
    if not gemini.available:
        raise HTTPException(
            status_code=503,
            detail="Gemini unavailable — set GEMINI_API_KEY environment variable.",
        )
    corrected    = gemini.correct_sentence(body.text)
    suggestions  = gemini.get_suggestions(body.text)
    return GeminiResponse(input=body.text, output=corrected, suggestions=suggestions)


@router.post("/grammar", response_model=GeminiResponse,
             summary="Improve grammar of a translation")
async def ai_grammar(body: GeminiRequest):
    """Use Gemini to improve the grammatical quality of a sign translation."""
    gemini = _get_gemini()
    if not gemini.available:
        raise HTTPException(status_code=503, detail="Gemini unavailable.")
    improved = gemini.improve_grammar(body.text)
    return GeminiResponse(input=body.text, output=improved)


@router.post("/complete", response_model=GeminiResponse,
             summary="Complete translation context")
async def ai_complete(body: GeminiRequest):
    """Use Gemini to complete or expand the meaning of a partial translation."""
    gemini = _get_gemini()
    if not gemini.available:
        raise HTTPException(status_code=503, detail="Gemini unavailable.")
    completed = gemini.complete_context(body.text)
    return GeminiResponse(input=body.text, output=completed)

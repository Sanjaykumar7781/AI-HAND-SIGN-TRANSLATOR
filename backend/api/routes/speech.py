"""
backend/api/routes/speech.py
POST /speech  —  text-to-speech synthesis.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from backend.api.schemas.models import SpeechRequest, SpeechResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/speech", tags=["Speech"])


@router.post("", response_model=SpeechResponse, summary="Convert text to speech")
async def speech_endpoint(body: SpeechRequest):
    """
    Synthesise speech for the provided text using pyttsx3 (SAPI5 on Windows).

    Note: the speech plays on the server machine's audio output.
    """
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty.")
    try:
        import time
        from src.speech.text_to_speech import speak
        speak(text, pump_callback=lambda: time.sleep(0.01))
        logger.info("Speech synthesised: %r", text[:60])
        return SpeechResponse(status="ok", text=text)
    except Exception as exc:
        logger.exception("Speech synthesis failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

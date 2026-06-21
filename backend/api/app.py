"""
FastAPI application — REST API for sign translation.

Run:
    uvicorn backend.api.app:app --reload --port 8000

Swagger docs: http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from database import crud, init_db
from database.connection import get_db
from src.ai.gemini_service import GeminiService
from src.feature_extraction.landmark_extractor import extract_landmarks
from src.inference.predict import MODEL_PATH, SignPredictor
from src.speech.text_to_speech import speak
from src.translation.translation_history import TranslationHistory
from src.video.video_translator import VideoTranslator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Hand Sign Translator API",
    description="REST API for hand sign prediction, speech, history, and AI enhancement.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_predictor: SignPredictor | None = None
_gemini = GeminiService()
_history = TranslationHistory()


def get_predictor() -> SignPredictor:
    global _predictor
    if _predictor is None:
        if not os.path.isfile(MODEL_PATH):
            raise HTTPException(status_code=503, detail=f"Model not found: {MODEL_PATH}")
        _predictor = SignPredictor(MODEL_PATH)
    return _predictor


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    logger.info("API started — database initialized.")


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class SpeechRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to speak aloud.")


class SpeechResponse(BaseModel):
    status: str
    text: str


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float


class VideoTranslationResponse(BaseModel):
    final_sentence: str
    frames_processed: int
    subtitle_path: str | None
    summary_path: str | None


class HistoryEntry(BaseModel):
    timestamp: str
    text: str


class GeminiRequest(BaseModel):
    text: str


class GeminiResponse(BaseModel):
    input: str
    output: str
    suggestions: list[str] = []


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/")
def root():
    return {"message": "AI Hand Sign Translator API", "docs": "/docs"}


@app.post("/predict-image", response_model=PredictionResponse)
async def predict_image(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Upload an image and predict the hand sign."""
    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        features = extract_landmarks(tmp_path)
        if features is None:
            raise HTTPException(status_code=422, detail="No hand detected in image.")

        predictor = get_predictor()
        frame = pd.DataFrame([features], columns=predictor.model.feature_names_in_)
        prediction = predictor.model.predict(frame)[0]
        confidence = float(max(predictor.model.predict_proba(frame)[0]) * 100)

        crud.log_event(db, "predict_image", f"{prediction}:{confidence:.1f}")
        return PredictionResponse(prediction=str(prediction), confidence=confidence)
    finally:
        os.unlink(tmp_path)


@app.post("/predict-video", response_model=VideoTranslationResponse)
async def predict_video(
    file: UploadFile = File(...),
    show_preview: bool = False,
    db: Session = Depends(get_db),
):
    """Upload a video and translate signs frame-by-frame."""
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        translator = VideoTranslator()
        result = translator.translate_video(tmp_path, show_preview=show_preview)

        if result.final_sentence:
            _history.save(result.final_sentence)
            crud.create_translation(db, result.final_sentence, source="video")

        crud.log_event(db, "predict_video", result.final_sentence)
        return VideoTranslationResponse(
            final_sentence=result.final_sentence,
            frames_processed=result.frames_processed,
            subtitle_path=result.subtitle_path,
            summary_path=result.summary_path,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Video translation failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        os.unlink(tmp_path)


@app.post("/predict-live", response_model=PredictionResponse)
async def predict_live_frame(file: UploadFile = File(...)):
    """
    Predict sign from a single webcam frame (JPEG/PNG upload).

  Useful for web clients that capture individual frames.
    """
    suffix = Path(file.filename or "frame.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        features = extract_landmarks(tmp_path)
        if features is None:
            return PredictionResponse(prediction="no hand", confidence=0.0)

        predictor = get_predictor()
        frame = pd.DataFrame([features], columns=predictor.model.feature_names_in_)
        prediction = predictor.model.predict(frame)[0]
        confidence = float(max(predictor.model.predict_proba(frame)[0]) * 100)
        return PredictionResponse(prediction=str(prediction), confidence=confidence)
    finally:
        os.unlink(tmp_path)


@app.post("/speech", response_model=SpeechResponse)
async def speech_endpoint(body: SpeechRequest):
    """Convert text to speech using pyttsx3."""
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is empty.")
    try:
        speak(text)
        return SpeechResponse(status="ok", text=text)
    except Exception as exc:
        logger.exception("Speech failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/history", response_model=list[HistoryEntry])
async def get_history(query: str | None = None, db: Session = Depends(get_db)):
    """Return translation history (file log + database)."""
    entries = _history.get_all()
    if query:
        entries = _history.search(query)

    db_entries = crud.search_translations(db, query) if query else crud.list_translations(db)
    for row in db_entries:
        entries.append(
            HistoryEntry(
                timestamp=row.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                text=row.corrected_text or row.raw_text,
            )
        )
    return entries


@app.post("/ai/correct", response_model=GeminiResponse)
async def ai_correct(body: GeminiRequest):
    """Correct a raw sign translation using Gemini."""
    corrected = _gemini.correct_sentence(body.text)
    suggestions = _gemini.get_suggestions(body.text)
    return GeminiResponse(input=body.text, output=corrected, suggestions=suggestions)


@app.post("/ai/grammar", response_model=GeminiResponse)
async def ai_grammar(body: GeminiRequest):
    """Improve grammar using Gemini."""
    improved = _gemini.improve_grammar(body.text)
    return GeminiResponse(input=body.text, output=improved)


@app.post("/ai/complete", response_model=GeminiResponse)
async def ai_complete(body: GeminiRequest):
    """Complete partial context using Gemini."""
    completed = _gemini.complete_context(body.text)
    return GeminiResponse(input=body.text, output=completed)


@app.get("/analytics")
async def analytics(db: Session = Depends(get_db)):
    """Basic usage analytics."""
    return {
        "translation_count": crud.translation_count(db),
        "events": crud.event_counts(db),
        "file_history_count": _history.entry_count,
    }

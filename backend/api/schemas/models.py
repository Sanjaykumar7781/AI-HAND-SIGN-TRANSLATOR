"""
backend/api/schemas/models.py
All Pydantic request/response schemas for the FastAPI backend.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


# ── Prediction ─────────────────────────────────────────────────────────────────

class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    model_used: str = "Random Forest"

    model_config = {"json_schema_extra": {
        "example": {"prediction": "A", "confidence": 97.3, "model_used": "Random Forest"}
    }}


class VideoTranslationResponse(BaseModel):
    final_sentence: str
    frames_processed: int
    subtitle_path: str | None = None
    summary_path: str | None = None


# ── Speech ─────────────────────────────────────────────────────────────────────

class SpeechRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500,
                      description="Text to convert to speech.")

class SpeechResponse(BaseModel):
    status: str
    text: str


# ── History ────────────────────────────────────────────────────────────────────

class HistoryEntry(BaseModel):
    timestamp: str
    text: str

class SaveHistoryRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Translation to save.")


# ── AI / Gemini ────────────────────────────────────────────────────────────────

class GeminiRequest(BaseModel):
    text: str = Field(..., min_length=1)

class GeminiResponse(BaseModel):
    input: str
    output: str
    suggestions: list[str] = []


# ── Health ─────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    models: dict[str, bool]

# backend/api/schemas/__init__.py
from backend.api.schemas.models import (
    PredictionResponse,
    VideoTranslationResponse,
    SpeechRequest,
    SpeechResponse,
    HistoryEntry,
    GeminiRequest,
    GeminiResponse,
    HealthResponse,
)

__all__ = [
    "PredictionResponse",
    "VideoTranslationResponse",
    "SpeechRequest",
    "SpeechResponse",
    "HistoryEntry",
    "GeminiRequest",
    "GeminiResponse",
    "HealthResponse",
]

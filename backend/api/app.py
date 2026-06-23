"""
backend/api/app.py
FastAPI application — REST API for AI Hand Sign Translator.

Run:
    uvicorn backend.api.app:app --reload --port 8000

Swagger docs : http://localhost:8000/docs
ReDoc        : http://localhost:8000/redoc
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ── Project root on path ───────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ── App factory ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI Hand Sign Translator API",
    description=(
        "Production-ready REST API for hand sign prediction, speech synthesis, "
        "translation history, and AI enhancement via Gemini.\n\n"
        "**Run Streamlit dashboard:** `streamlit run frontend/streamlit_app.py`\n\n"
        "**GitHub:** https://github.com/Sanjaykumar7781/AI-HAND-SIGN-TRANSLATOR"
    ),
    version="2.0.0",
    contact={"name": "Sanjay Kumar", "url": "https://github.com/Sanjaykumar7781"},
    license_info={"name": "MIT"},
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ───────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Database init on startup ───────────────────────────────────────────────────
@app.on_event("startup")
def on_startup() -> None:
    try:
        from database import init_db
        init_db()
        logger.info("Database initialised.")
    except Exception as exc:
        logger.warning("Database init skipped: %s", exc)

    logger.info("AI Hand Sign Translator API v2.0 started. Docs: /docs")


# ── Root routes ────────────────────────────────────────────────────────────────
@app.get("/", tags=["Root"], summary="API info")
def root():
    return {
        "name":    "AI Hand Sign Translator API",
        "version": "2.0.0",
        "docs":    "/docs",
        "health":  "/health",
    }


@app.get("/health", tags=["Root"], summary="Health check")
def health():
    """Check API health and model file availability."""
    from backend.api.services.predictor import model_availability
    avail = model_availability()
    return JSONResponse({
        "status":  "ok",
        "version": "2.0.0",
        "models":  avail,
    })


@app.get("/analytics", tags=["Root"], summary="Usage analytics")
def analytics():
    """Basic usage analytics from translation history."""
    try:
        from src.translation.translation_history import TranslationHistory
        history = TranslationHistory()
        return {
            "file_history_count": history.entry_count,
            "status": "ok",
        }
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


# ── Register route modules ─────────────────────────────────────────────────────
from backend.api.routes.image   import router as image_router
from backend.api.routes.live    import router as live_router
from backend.api.routes.video   import router as video_router
from backend.api.routes.speech  import router as speech_router
from backend.api.routes.history import router as history_router
from backend.api.routes.ai      import router as ai_router

app.include_router(image_router)
app.include_router(live_router)
app.include_router(video_router)
app.include_router(speech_router)
app.include_router(history_router)
app.include_router(ai_router)

logger.info("Registered routes: /predict-image, /predict-live, /predict-video, "
            "/speech, /history, /ai/correct, /ai/grammar, /ai/complete")

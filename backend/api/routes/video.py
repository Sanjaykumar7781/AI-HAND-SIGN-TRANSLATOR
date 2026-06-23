"""
backend/api/routes/video.py
POST /predict-video  —  full video file translation.
"""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from backend.api.schemas.models import VideoTranslationResponse
from src.translation.translation_history import TranslationHistory

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/predict-video", tags=["Video"])

_history = TranslationHistory()


@router.post("", response_model=VideoTranslationResponse,
             summary="Translate signs from a video file")
async def predict_video(
    file: UploadFile = File(...),
    show_preview: bool = Query(False, description="Show OpenCV preview window"),
):
    """
    Upload a video file (MP4, AVI, MOV, MKV).

    The server processes every frame with MediaPipe + Random Forest,
    builds a translated sentence, and generates SRT subtitles.

    Returns the final sentence, frame count, subtitle path, and summary path.
    """
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        from src.video.video_translator import VideoTranslator
        translator = VideoTranslator()
        result = translator.translate_video(tmp_path, show_preview=show_preview)

        if result.final_sentence:
            _history.save(result.final_sentence)
            logger.info("Video translated: %s", result.final_sentence)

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

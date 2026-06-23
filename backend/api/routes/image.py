"""
backend/api/routes/image.py
POST /predict-image  —  single-image hand sign prediction.
"""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.api.schemas.models import PredictionResponse
from backend.api.services.predictor import get_rf_predictor
from src.feature_extraction.landmark_extractor import extract_landmarks

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/predict-image", tags=["Image"])


@router.post("", response_model=PredictionResponse, summary="Predict sign from image")
async def predict_image(file: UploadFile = File(...)):
    """
    Upload an image (JPEG/PNG) containing a hand sign.

    Returns the predicted sign label and confidence score.
    """
    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        features = extract_landmarks(tmp_path)
        if features is None:
            raise HTTPException(status_code=422, detail="No hand detected in image.")

        predictor = get_rf_predictor()
        frame_df  = pd.DataFrame([features], columns=predictor.model.feature_names_in_)
        prediction = predictor.model.predict(frame_df)[0]
        confidence = float(max(predictor.model.predict_proba(frame_df)[0]) * 100)

        logger.info("Image prediction: %s (%.1f%%)", prediction, confidence)
        return PredictionResponse(
            prediction=str(prediction),
            confidence=confidence,
            model_used="Random Forest",
        )
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Image prediction failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        os.unlink(tmp_path)

"""
backend/api/routes/live.py
POST /predict-live  —  single webcam-frame prediction.
"""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from backend.api.schemas.models import PredictionResponse
from backend.api.services.predictor import get_rf_predictor
from src.feature_extraction.landmark_extractor import extract_landmarks

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/predict-live", tags=["Live"])


@router.post("", response_model=PredictionResponse,
             summary="Predict sign from a single webcam frame")
async def predict_live_frame(
    file: UploadFile = File(...),
    model: str = Query("random_forest",
                       description="Model to use: random_forest | lstm | transformer"),
):
    """
    Submit a single captured frame (JPEG/PNG) from a webcam.

    Returns the predicted sign without requiring a full video sequence.
    Useful for web clients that capture individual frames over HTTP.
    """
    suffix = Path(file.filename or "frame.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        features = extract_landmarks(tmp_path)
        if features is None:
            return PredictionResponse(
                prediction="no hand", confidence=0.0, model_used="—"
            )

        # Only RF supports frame-level prediction; sequence models need 30 frames
        if model != "random_forest":
            raise HTTPException(
                status_code=400,
                detail="Frame-level prediction only supports random_forest. "
                       "For LSTM/Transformer, use the live webcam CLI or submit sequences.",
            )

        predictor  = get_rf_predictor()
        frame_df   = pd.DataFrame([features], columns=predictor.model.feature_names_in_)
        prediction = predictor.model.predict(frame_df)[0]
        confidence = float(max(predictor.model.predict_proba(frame_df)[0]) * 100)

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
        logger.exception("Live frame prediction failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        os.unlink(tmp_path)

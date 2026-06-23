"""
backend/api/services/predictor.py
Singleton model loader shared across all route handlers.
Thread-safe lazy initialization.
"""
from __future__ import annotations

import logging
import os
import threading

logger = logging.getLogger(__name__)

_lock = threading.Lock()

# ── Random Forest ──────────────────────────────────────────────────────────────
_rf_predictor = None

def get_rf_predictor():
    global _rf_predictor
    with _lock:
        if _rf_predictor is None:
            from src.inference.predict import SignPredictor, MODEL_PATH
            if not os.path.isfile(MODEL_PATH):
                raise FileNotFoundError(f"RF model not found: {MODEL_PATH}")
            _rf_predictor = SignPredictor(MODEL_PATH)
            logger.info("Random Forest predictor loaded from %s", MODEL_PATH)
    return _rf_predictor


# ── LSTM ───────────────────────────────────────────────────────────────────────
_lstm_predictor = None

def get_lstm_predictor():
    global _lstm_predictor
    with _lock:
        if _lstm_predictor is None:
            from src.inference.predict_lstm import LSTMSignPredictor, LSTM_MODEL_PATH, ENCODER_PATH
            if not os.path.isfile(LSTM_MODEL_PATH):
                raise FileNotFoundError(f"LSTM model not found: {LSTM_MODEL_PATH}")
            _lstm_predictor = LSTMSignPredictor(LSTM_MODEL_PATH, ENCODER_PATH)
            logger.info("LSTM predictor loaded from %s", LSTM_MODEL_PATH)
    return _lstm_predictor


# ── Transformer ────────────────────────────────────────────────────────────────
_transformer_predictor = None

def get_transformer_predictor():
    global _transformer_predictor
    with _lock:
        if _transformer_predictor is None:
            from src.inference.predict_transformer import (
                TransformerSignPredictor, TRANSFORMER_MODEL_PATH, ENCODER_PATH,
            )
            if not os.path.isfile(TRANSFORMER_MODEL_PATH):
                raise FileNotFoundError(
                    f"Transformer model not found: {TRANSFORMER_MODEL_PATH}"
                )
            _transformer_predictor = TransformerSignPredictor(TRANSFORMER_MODEL_PATH, ENCODER_PATH)
            logger.info("Transformer predictor loaded from %s", TRANSFORMER_MODEL_PATH)
    return _transformer_predictor


def model_availability() -> dict[str, bool]:
    """Return a dict of model name → available (True/False) without loading them."""
    from src.inference.predict import MODEL_PATH
    from src.inference.predict_lstm import LSTM_MODEL_PATH
    from src.inference.predict_transformer import TRANSFORMER_MODEL_PATH

    return {
        "random_forest":  os.path.isfile(MODEL_PATH),
        "lstm":           os.path.isfile(LSTM_MODEL_PATH),
        "transformer":    os.path.isfile(TRANSFORMER_MODEL_PATH),
    }

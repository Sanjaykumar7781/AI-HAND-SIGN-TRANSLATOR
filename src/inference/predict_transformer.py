"""
Inference layer for the AI Hand Sign Translator using the Transformer sequence model.

Provides:
    - Live webcam translation using sequences
    - Keyboard controls (T/C/S/Q) and on-screen overlay
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import cv2
import joblib
import numpy as np
from tensorflow import keras

from src.detection.hand_detector import HandDetector
from src.speech.text_to_speech import speak, verify_speech_engine
from src.translation.translation_history import TranslationHistory
from src.translation.word_builder import WordBuilder
from src.utils.sequence_utils import SequenceBuffer

# Import TransformerEncoder so Keras can deserialize the model.
# Guard with a clear error if the class is missing (e.g. old train_transformer.py).
try:
    from src.training.train_transformer import TransformerEncoder
except ImportError as _te_err:
    raise ImportError(
        "Could not import TransformerEncoder from src.training.train_transformer. "
        "Ensure train_transformer.py defines the TransformerEncoder class "
        f"(original error: {_te_err})"
    ) from _te_err

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TRANSFORMER_MODEL_PATH = "models/transformers/transformer_sign_model.keras"
ENCODER_PATH = "models/lstm/label_encoder.pkl"  # Same encoder
WINDOW_TITLE = "AI Hand Sign Translator (Transformer Mode)"
CONFIDENCE_THRESHOLD = 40.0
MAX_CAMERA_FAILURES = 30
SEQUENCE_LENGTH = 30

KEY_SPEAK = (ord("t"), ord("T"))
KEY_CLEAR = (ord("c"), ord("C"))
KEY_SAVE = (ord("s"), ord("S"))
KEY_QUIT = (ord("q"), ord("Q"))
NO_KEY_PRESSED = 255


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------

class TransformerSignPredictor:
    """Load the Transformer model and run predictions on sequence buffers."""

    def __init__(self, model_path: str = TRANSFORMER_MODEL_PATH, encoder_path: str = ENCODER_PATH) -> None:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Transformer model not found: {model_path}")
        if not os.path.isfile(encoder_path):
            raise FileNotFoundError(f"Label encoder not found: {encoder_path}")

        try:
            # First attempt: load without custom_objects.
            # Models trained with the functional transformer_encoder() helper
            # (the default build_transformer_model) don't need custom_objects.
            self.model = keras.models.load_model(model_path)
        except Exception:
            try:
                # Second attempt: load with TransformerEncoder registered.
                # Required if the model was retrained using the TransformerEncoder class layer.
                self.model = keras.models.load_model(
                    model_path,
                    custom_objects={"TransformerEncoder": TransformerEncoder}
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load Transformer model from '{model_path}'. "
                    f"Try retraining: python -m src.training.train_transformer. "
                    f"Original error: {exc}"
                ) from exc


        self.encoder = joblib.load(encoder_path)

    def predict_sequence(self, sequence: np.ndarray) -> tuple[str, float]:
        """Predict a sign label and confidence from a sequence of landmarks."""
        # sequence shape is (1, 30, 42)
        prediction_prob = self.model.predict(sequence, verbose=0)[0]
        class_idx = np.argmax(prediction_prob)
        confidence = float(prediction_prob[class_idx] * 100)
        
        if confidence < CONFIDENCE_THRESHOLD:
            return "nothing", confidence
            
        label = self.encoder.classes_[class_idx]
        return label, confidence


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

@dataclass
class TransformerTranslationSession:
    """Shared state for a single live translation session with Transformer."""

    builder: WordBuilder = field(default_factory=WordBuilder)
    history: TranslationHistory = field(default_factory=TranslationHistory)
    sequence_buffer: SequenceBuffer = field(default_factory=lambda: SequenceBuffer(sequence_length=SEQUENCE_LENGTH))
    last_prediction: str = "—"
    last_confidence: float = 0.0


# ---------------------------------------------------------------------------
# Overlay and keyboard
# ---------------------------------------------------------------------------

def draw_overlay(frame, session: TransformerTranslationSession) -> None:
    height = frame.shape[0]
    font = cv2.FONT_HERSHEY_SIMPLEX

    buffer_fill = len(session.sequence_buffer.buffer)
    buffer_status = f"Buffer: {buffer_fill}/{SEQUENCE_LENGTH}"

    lines = [
        (f"Transf Pred: {session.last_prediction}", (0, 255, 0), 0.85, 2, 30),
        (f"Confidence: {session.last_confidence:.1f}%", (0, 255, 255), 0.75, 2, 65),
        (f"Sentence: {session.builder.current_text or '(empty)'}", (255, 0, 0), 0.75, 2, 105),
        (buffer_status, (255, 255, 0), 0.6, 1, 140),
        ("Instructions:", (200, 200, 200), 0.6, 1, height - 110),
        ("[T] Speak   [C] Clear   [S] Save   [Q] Quit", (200, 200, 200), 0.6, 1, height - 80),
    ]

    for text, color, scale, thickness, y_pos in lines:
        cv2.putText(frame, text, (20, y_pos), font, scale, color, thickness)


def _pump_opencv_events() -> None:
    cv2.waitKey(10)


def _trigger_speech(session: TransformerTranslationSession) -> None:
    current_text = session.builder.current_text
    text_to_speak = current_text.strip()
    if not text_to_speak:
        return
    try:
        speak(text_to_speak, pump_callback=_pump_opencv_events)
    except Exception as exc:
        print(f"[SPEECH] ERROR: {exc}")


def handle_keyboard(key: int, session: TransformerTranslationSession) -> bool:
    if key == NO_KEY_PRESSED:
        return False

    if key in KEY_QUIT:
        return True

    if key in KEY_CLEAR:
        session.builder.clear()
        session.sequence_buffer.clear()
        return False

    if key in KEY_SAVE:
        session.history.save(session.builder.current_text)
        return False

    if key in KEY_SPEAK:
        _trigger_speech(session)
        return False

    return False


def _process_frame(
    frame,
    landmarks: list,
    predictor: TransformerSignPredictor,
    session: TransformerTranslationSession,
) -> None:
    if len(landmarks) == 21:
        session.sequence_buffer.append(landmarks)
    else:
        session.sequence_buffer.append_empty()

    sequence = session.sequence_buffer.get_sequence()
    if sequence is not None:
        prediction, confidence = predictor.predict_sequence(sequence)
        
        if prediction != "nothing":
            session.last_prediction = prediction
            session.last_confidence = confidence
            session.builder.update(prediction)
    else:
        session.last_prediction = "buffering..."
        session.last_confidence = 0.0


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def run_transformer_live_translation(camera_index: int = 0) -> None:
    print("\n[TRANSFORMER] Starting sequence-based hand sign translation...")

    try:
        predictor = TransformerSignPredictor()
    except FileNotFoundError as exc:
        print(f"[TRANSFORMER] ERROR — Model file missing: {exc}")
        print("[TRANSFORMER] Train the model first: python -m src.training.train_transformer")
        return
    except RuntimeError as exc:
        print(f"[TRANSFORMER] ERROR — Model loading failed: {exc}")
        return
    except Exception as exc:
        print(f"[TRANSFORMER] ERROR — Unexpected: {exc}")
        import traceback; traceback.print_exc()
        return

    detector = HandDetector()
    session = TransformerTranslationSession()
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print("[TRANSFORMER] ERROR — could not open webcam.")
        return

    verify_speech_engine()

    read_failures = 0

    try:
        while True:
            ret, frame = cap.read()

            if not ret or frame is None:
                read_failures += 1
                if read_failures >= MAX_CAMERA_FAILURES:
                    break
                continue

            read_failures = 0
            frame, landmarks = detector.detect_hand(frame)
            _process_frame(frame, landmarks, predictor, session)
            draw_overlay(frame, session)

            cv2.imshow(WINDOW_TITLE, frame)
            key = cv2.waitKey(1) & 0xFF

            if handle_keyboard(key, session):
                break

    except KeyboardInterrupt:
        print("\n[TRANSFORMER] Interrupted by user.")
    except Exception as exc:
        print(f"[TRANSFORMER] ERROR: {exc}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[TRANSFORMER] Session ended.\n")

if __name__ == "__main__":
    run_transformer_live_translation()

"""
Inference layer for the AI Hand Sign Translator.

Provides:
    - Live webcam translation
    - Single-image sign prediction
    - Video file translation
    - Keyboard controls (T/C/S/Q) and on-screen overlay
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import cv2
import joblib
import pandas as pd

from src.detection.hand_detector import HandDetector
from src.feature_extraction.landmark_extractor import extract_landmarks
from src.speech.text_to_speech import speak, verify_speech_engine
from src.translation.translation_history import TranslationHistory
from src.translation.word_builder import WordBuilder

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_PATH = "models/trained_models/sign_model.pkl"
WINDOW_TITLE = "AI Hand Sign Translator"
CONFIDENCE_THRESHOLD = 40.0
MAX_CAMERA_FAILURES = 30  # consecutive bad frames before treating cam as lost

KEY_SPEAK = (ord("t"), ord("T"))
KEY_CLEAR = (ord("c"), ord("C"))
KEY_SAVE = (ord("s"), ord("S"))
KEY_QUIT = (ord("q"), ord("Q"))
NO_KEY_PRESSED = 255


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------


class SignPredictor:
    """Load the Random Forest model once and run predictions on landmarks."""

    def __init__(self, model_path: str = MODEL_PATH) -> None:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        self.model = joblib.load(model_path)

    def predict_landmarks(self, landmarks: list) -> tuple[str, float]:
        """Predict a sign label and confidence from 21 hand landmarks."""
        features: list[float] = []
        for point in landmarks:
            features.extend(point)

        frame = pd.DataFrame([features], columns=self.model.feature_names_in_)
        prediction = self.model.predict(frame)[0]
        confidence = float(max(self.model.predict_proba(frame)[0]) * 100)

        if confidence < CONFIDENCE_THRESHOLD:
            prediction = "nothing"

        return prediction, confidence


# ---------------------------------------------------------------------------
# Session state (speech + history per run)
# ---------------------------------------------------------------------------


@dataclass
class TranslationSession:
    """Shared state for a single live or video translation session."""

    builder: WordBuilder = field(default_factory=WordBuilder)
    history: TranslationHistory = field(default_factory=TranslationHistory)
    last_prediction: str = "—"
    last_confidence: float = 0.0


# ---------------------------------------------------------------------------
# Overlay and keyboard
# ---------------------------------------------------------------------------


def draw_overlay(frame, session: TranslationSession) -> None:
    """Render prediction, confidence, sentence, and control hints on frame."""
    height = frame.shape[0]
    font = cv2.FONT_HERSHEY_SIMPLEX

    lines = [
        (f"Prediction: {session.last_prediction}", (0, 255, 0), 0.85, 2, 30),
        (f"Confidence: {session.last_confidence:.1f}%", (0, 255, 255), 0.75, 2, 65),
        (f"Sentence: {session.builder.current_text or '(empty)'}", (255, 0, 0), 0.75, 2, 105),
        ("Instructions:", (200, 200, 200), 0.6, 1, height - 110),
        ("[T] Speak   [C] Clear   [S] Save   [Q] Quit", (200, 200, 200), 0.6, 1, height - 80),
    ]

    for text, color, scale, thickness, y_pos in lines:
        cv2.putText(frame, text, (20, y_pos), font, scale, color, thickness)


def _pump_opencv_events() -> None:
    """Process OpenCV window events while TTS runs on a worker thread."""
    cv2.waitKey(10)


def _trigger_speech(session: TranslationSession) -> None:
    """
    Speak the current sentence when T is pressed.

    Speech is only ever called from here (keyboard handler), never from the
    per-frame detection loop, so there is no infinite speech loop.
    """
    print("T pressed")

    current_text = session.builder.current_text
    text_to_speak = current_text.strip()
    print(f"Current text: {current_text!r}")

    if not text_to_speak:
        print("[SPEECH] Sentence is empty — nothing to speak.")
        return

    print(f"Speaking: {text_to_speak}")

    try:
        print("[SPEECH] Calling speak()...")
        # pump_callback keeps the OpenCV window alive and lets COM/SAPI work
        # on Windows while audio is playing on the worker thread.
        speak(text_to_speak, pump_callback=_pump_opencv_events)
        print("[SPEECH] Speech finished.")
    except Exception as exc:
        print(f"[SPEECH] ERROR — speech failed: {exc}")
        import traceback

        traceback.print_exc()


def handle_keyboard(key: int, session: TranslationSession) -> bool:
    """
    Process one key press.

    Returns True when the caller should exit the capture loop (Q pressed).
    """
    if key == NO_KEY_PRESSED:
        return False

    key_char = chr(key) if 32 <= key <= 126 else "?"
    print(f"[KEY] Detected key code {key} ('{key_char}')")

    if key in KEY_QUIT:
        print("[KEY] Q pressed — exiting.")
        return True

    if key in KEY_CLEAR:
        session.builder.clear()
        print("[KEY] C pressed — sentence cleared.")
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
    predictor: SignPredictor,
    session: TranslationSession,
) -> None:
    """Run detection on one frame and update session prediction state."""
    if len(landmarks) == 21:
        prediction, confidence = predictor.predict_landmarks(landmarks)
        session.last_prediction = prediction
        session.last_confidence = confidence
        session.builder.update(prediction)
    else:
        session.last_prediction = "no hand"
        session.last_confidence = 0.0


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def run_live_translation(
    camera_index: int = 0,
    model_path: str = MODEL_PATH,
) -> None:
    """Open the webcam and translate hand signs in real time until Q is pressed."""
    print("\n[LIVE] Starting live hand sign translation...")
    print("[LIVE] Click the OpenCV window, then use T / C / S / Q.\n")

    try:
        predictor = SignPredictor(model_path)
    except FileNotFoundError as exc:
        print(f"[LIVE] ERROR — {exc}")
        return

    detector = HandDetector()
    session = TranslationSession()
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print("[LIVE] ERROR — could not open webcam.")
        return

    verify_speech_engine()

    read_failures = 0

    try:
        while True:
            ret, frame = cap.read()

            if not ret or frame is None:
                read_failures += 1
                if read_failures >= MAX_CAMERA_FAILURES:
                    print("[LIVE] Webcam disconnected or unreadable — closing.")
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
        print("\n[LIVE] Interrupted by user.")
    except Exception as exc:
        print(f"[LIVE] ERROR — unexpected failure: {exc}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[LIVE] Camera released. Session ended.\n")


def run_image_translation(image_path: str, model_path: str = MODEL_PATH) -> None:
    """Predict the sign shown in a single image file."""
    print(f"\n[IMAGE] Processing: {image_path}")

    if not os.path.isfile(image_path):
        print("[IMAGE] ERROR — file not found.")
        return

    try:
        predictor = SignPredictor(model_path)
    except FileNotFoundError as exc:
        print(f"[IMAGE] ERROR — {exc}")
        return

    features = extract_landmarks(image_path)
    if features is None:
        print("[IMAGE] No hand detected in the image.")
        return

    frame = pd.DataFrame([features], columns=predictor.model.feature_names_in_)
    prediction = predictor.model.predict(frame)[0]
    confidence = float(max(predictor.model.predict_proba(frame)[0]) * 100)

    print(f"[IMAGE] Prediction : {prediction}")
    print(f"[IMAGE] Confidence : {confidence:.2f}%")

    image = cv2.imread(image_path)
    if image is None:
        print("[IMAGE] Could not display image (read failed).")
        return

    cv2.putText(
        image,
        f"{prediction} ({confidence:.1f}%)",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        image,
        "Press any key to close",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    cv2.imshow("Image Prediction", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print("[IMAGE] Done.\n")


def run_video_translation(video_path: str, model_path: str = MODEL_PATH) -> None:
    """Translate signs from a video file with the same controls as live mode."""
    print(f"\n[VIDEO] Processing: {video_path}")

    if not os.path.isfile(video_path):
        print("[VIDEO] ERROR — file not found.")
        return

    try:
        predictor = SignPredictor(model_path)
    except FileNotFoundError as exc:
        print(f"[VIDEO] ERROR — {exc}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("[VIDEO] ERROR — could not open video file.")
        return

    detector = HandDetector()
    session = TranslationSession()
    read_failures = 0

    try:
        while True:
            ret, frame = cap.read()

            if not ret or frame is None:
                read_failures += 1
                if read_failures >= MAX_CAMERA_FAILURES:
                    print("[VIDEO] End of video or unreadable stream.")
                    break
                continue

            read_failures = 0
            frame, landmarks = detector.detect_hand(frame)
            _process_frame(frame, landmarks, predictor, session)
            draw_overlay(frame, session)

            cv2.imshow(WINDOW_TITLE, frame)
            key = cv2.waitKey(1) & 0xFF

            if handle_keyboard(key, session):
                print("[VIDEO] Quit requested.")
                break

        final_text = session.builder.current_text.strip()
        if final_text:
            print(f"[VIDEO] Final translation: {final_text}")
            save = input("Save this translation to history? (y/n): ").strip().lower()
            if save == "y":
                session.history.save(final_text)

    except KeyboardInterrupt:
        print("\n[VIDEO] Interrupted by user.")
    except Exception as exc:
        print(f"[VIDEO] ERROR — unexpected failure: {exc}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[VIDEO] Session ended.\n")


def main() -> None:
    """Allow running live translation directly: python -m src.inference.predict"""
    run_live_translation()


if __name__ == "__main__":
    main()

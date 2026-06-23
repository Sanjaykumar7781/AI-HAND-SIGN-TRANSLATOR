from __future__ import annotations

import cv2
import pandas as pd

from src.feature_extraction.landmark_extractor import extract_landmarks
from src.inference.predict import MODEL_PATH, SignPredictor


def predict_image_file(image_path: str, model_path: str = MODEL_PATH) -> tuple[str, float] | None:
    """Predict a sign from an image path and return (label, confidence)."""
    predictor = SignPredictor(model_path)
    features = extract_landmarks(image_path)
    if features is None:
        return None

    frame = pd.DataFrame([features], columns=predictor.model.feature_names_in_)
    prediction = str(predictor.model.predict(frame)[0])
    confidence = float(max(predictor.model.predict_proba(frame)[0]) * 100)
    return prediction, confidence


def main() -> None:
    image_path = input("Enter image path: ").strip().strip('"').strip("'")
    if not image_path:
        print("No image path provided.")
        return

    result = predict_image_file(image_path)
    if result is None:
        print("No hand detected.")
        return

    prediction, confidence = result
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence:.2f}%")

    image = cv2.imread(image_path)
    if image is None:
        print("Could not read image for display.")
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
    cv2.imshow("Prediction", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

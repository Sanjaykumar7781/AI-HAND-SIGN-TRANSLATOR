import cv2
import joblib
import pandas as pd

from src.feature_extraction.landmark_extractor import extract_landmarks

model = joblib.load(
    "models/trained_models/sign_model.pkl"
)

image_path = input(
    "Enter image path: "
)

features = extract_landmarks(
    image_path
)

if features is None:

    print("No hand detected.")

else:

    print(f"Extracted {len(features)} features")

    X = pd.DataFrame(
        [features],
        columns=model.feature_names_in_
    )

    prediction = model.predict(X)[0]

    confidence = max(
        model.predict_proba(X)[0]
    ) * 100

    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence:.2f}%")
    print(features[:10])
    image = cv2.imread(image_path)

    cv2.putText(
        image,
        f"{prediction} ({confidence:.1f}%)",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "Prediction",
        image
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()
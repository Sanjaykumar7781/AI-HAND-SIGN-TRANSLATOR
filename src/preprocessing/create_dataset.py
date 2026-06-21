import os
import pandas as pd

from src.feature_extraction.landmark_extractor import extract_landmarks

DATA_DIR = "data/raw"

dataset = []

total_images = 0

for label in os.listdir(DATA_DIR):
    label_path = os.path.join(DATA_DIR, label)

    if os.path.isdir(label_path):
        total_images += len(os.listdir(label_path))

print(f"Found {total_images} images")

processed = 0

for label in os.listdir(DATA_DIR):

    label_path = os.path.join(DATA_DIR, label)

    if not os.path.isdir(label_path):
        continue

    print(f"\nProcessing class: {label}")

    for image_name in os.listdir(label_path):

        image_path = os.path.join(label_path, image_name)

        processed += 1

        if processed % 50 == 0:
            print(f"Processed {processed}/{total_images}")

        features = extract_landmarks(image_path)

        if features:
            features.append(label)
            dataset.append(features)

print(f"\nExtracted landmarks from {len(dataset)} images")

df = pd.DataFrame(dataset)

os.makedirs("data/processed", exist_ok=True)

df.to_csv(
    "data/processed/hand_sign_dataset.csv",
    index=False
)

print("Dataset Created Successfully")
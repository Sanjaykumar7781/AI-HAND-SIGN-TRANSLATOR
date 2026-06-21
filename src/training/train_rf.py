# src/training/train_rf.py

import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report
)

# Load dataset
df = pd.read_csv(
    "data/processed/hand_sign_dataset.csv"
)

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Training Samples: {len(X_train)}")
print(f"Testing Samples : {len(X_test)}")

# Model
model = RandomForestClassifier(
    n_estimators=500,
    max_depth=30,
    random_state=42,
    n_jobs=-1
)

print("Training model...")

model.fit(X_train, y_train)

# Predictions
pred = model.predict(X_test)

# Accuracy
acc = accuracy_score(y_test, pred)

print(f"\nAccuracy: {acc:.4f}")

# Detailed Report
print("\nClassification Report:")
print(classification_report(y_test, pred))

# Save Model
os.makedirs(
    "models/trained_models",
    exist_ok=True
)

joblib.dump(
    model,
    "models/trained_models/sign_model.pkl"
)

print("\nModel saved successfully!")
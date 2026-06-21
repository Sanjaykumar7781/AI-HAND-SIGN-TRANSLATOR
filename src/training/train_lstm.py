# src/training/train_lstm.py
"""
LSTM training pipeline for hand sign landmark sequences.

Does NOT replace the Random Forest model — this is an additional model.

Run:
    python -m src.training.train_lstm

Output:
    models/lstm/lstm_sign_model.keras
    models/lstm/label_encoder.pkl
"""

from __future__ import annotations

import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib

# GPU Detection and Mixed Precision
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    try:
        for gpu in physical_devices:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU detected and memory growth enabled: {physical_devices}")
        # Enable Mixed Precision
        keras.mixed_precision.set_global_policy('mixed_float16')
        print("Mixed precision enabled.")
    except Exception as e:
        print(f"Failed to setup GPU/Mixed Precision: {e}")
else:
    print("No GPU detected, falling back to CPU.")

DATASET_PATH = "data/processed/sequence_dataset.npy"
LABELS_PATH = "data/processed/sequence_labels.npy"
ENCODER_PATH = "models/lstm/label_encoder.pkl"
MODEL_DIR = "models/lstm"
MODEL_PATH = os.path.join(MODEL_DIR, "lstm_sign_model.keras")
LOG_DIR = os.path.join(MODEL_DIR, "logs")

SEQUENCE_LENGTH = 30
FEATURES_PER_STEP = 42


def build_lstm_model(num_classes: int) -> keras.Model:
    """Build a stacked LSTM classifier."""
    model = keras.Sequential(
        [
            layers.Input(shape=(SEQUENCE_LENGTH, FEATURES_PER_STEP)),
            layers.LSTM(128, return_sequences=True),
            layers.Dropout(0.3),
            layers.LSTM(64),
            layers.Dropout(0.3),
            layers.Dense(128, activation="relu"),
            layers.Dense(num_classes, activation="softmax", dtype="float32"), # Ensure output is float32 for mixed precision
        ],
        name="sign_lstm",
    )
    
    # Learning Rate Scheduler
    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=1e-3,
        decay_steps=1000,
        decay_rate=0.9
    )
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_schedule),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    if not os.path.isfile(DATASET_PATH) or not os.path.isfile(LABELS_PATH):
        raise FileNotFoundError(f"Sequence datasets not found. Run create_sequence_dataset.py first.")

    print("Loading sequence dataset...")
    X = np.load(DATASET_PATH)
    y = np.load(LABELS_PATH)
    
    encoder = joblib.load(ENCODER_PATH)
    num_classes = len(encoder.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"Classes: {list(encoder.classes_)}")

    model = build_lstm_model(num_classes)
    model.summary()

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    callbacks = [
        keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True),
        keras.callbacks.TensorBoard(log_dir=LOG_DIR),
    ]

    print("\nTraining LSTM...")
    history = model.fit(
        X_train,
        y_train,
        validation_split=0.15,
        epochs=50,
        batch_size=64, # Batch optimization
        callbacks=callbacks,
        verbose=1,
    )

    print("\nEvaluating...")
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    
    # Calculate Precision, Recall, F1
    report = classification_report(y_test, y_pred, target_names=encoder.classes_)
    print("\nClassification Report:\n", report)

    model.save(MODEL_PATH)
    print(f"\nLSTM model saved to {MODEL_PATH}")
    print(f"TensorBoard logs saved to {LOG_DIR}")


if __name__ == "__main__":
    main()

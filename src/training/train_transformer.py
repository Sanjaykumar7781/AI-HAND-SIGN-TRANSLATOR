# src/training/train_transformer.py
"""
Transformer encoder training pipeline for hand sign landmarks.

Does NOT replace Random Forest or LSTM — this is an additional model.

Run:
    python -m src.training.train_transformer

Output:
    models/transformers/sign_transformer.keras
    models/transformers/label_encoder.pkl
"""

from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from tensorflow import keras
from tensorflow.keras import layers

DATASET_PATH = "data/processed/hand_sign_dataset.csv"
MODEL_DIR = "models/transformers"
MODEL_PATH = os.path.join(MODEL_DIR, "sign_transformer.keras")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")

TIMESTEPS = 5
FEATURES_PER_STEP = 42
D_MODEL = 64
NUM_HEADS = 4
FF_DIM = 128


def build_dataset(df: pd.DataFrame):
    """Build sequence arrays for the transformer."""
    X_flat = df.iloc[:, :-1].values.astype(np.float32)
    y_raw = df.iloc[:, -1].values

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    sequences = np.zeros((len(X_flat), TIMESTEPS, FEATURES_PER_STEP), dtype=np.float32)
    for i, row in enumerate(X_flat):
        for t in range(TIMESTEPS):
            noise = np.random.normal(0, 0.002, size=row.shape)
            sequences[i, t] = row + noise

    joblib.dump(encoder, ENCODER_PATH)
    return sequences, y, encoder


def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0.1):
    """Single transformer encoder block with multi-head attention."""
    x = layers.LayerNormalization(epsilon=1e-6)(inputs)
    x = layers.MultiHeadAttention(
        key_dim=head_size, num_heads=num_heads, dropout=dropout
    )(x, x)
    x = layers.Dropout(dropout)(x)
    res = x + inputs

    x = layers.LayerNormalization(epsilon=1e-6)(res)
    x = layers.Dense(ff_dim, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(inputs.shape[-1])(x)
    return x + res


def build_transformer_model(num_classes: int) -> keras.Model:
    """Build a transformer encoder classifier."""
    inputs = layers.Input(shape=(TIMESTEPS, FEATURES_PER_STEP))
    x = layers.Dense(D_MODEL)(inputs)

    for _ in range(2):
        x = transformer_encoder(x, D_MODEL // NUM_HEADS, NUM_HEADS, FF_DIM)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="sign_transformer")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    if not os.path.isfile(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    print("Loading dataset...")
    df = pd.read_csv(DATASET_PATH)
    X, y, encoder = build_dataset(df)
    num_classes = len(encoder.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")

    model = build_transformer_model(num_classes)
    model.summary()

    os.makedirs(MODEL_DIR, exist_ok=True)

    callbacks = [
        keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True),
    ]

    print("\nTraining Transformer...")
    model.fit(
        X_train,
        y_train,
        validation_split=0.15,
        epochs=40,
        batch_size=64,
        callbacks=callbacks,
        verbose=1,
    )

    print("\nEvaluating...")
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=encoder.classes_))

    model.save(MODEL_PATH)
    print(f"\nTransformer model saved to {MODEL_PATH}")
    print(f"Label encoder saved to {ENCODER_PATH}")


if __name__ == "__main__":
    main()

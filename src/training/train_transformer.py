# src/training/train_transformer.py
"""
Transformer encoder training pipeline for hand sign landmark sequences.

Does NOT replace Random Forest or LSTM — this is an additional model.

Run:
    python -m src.training.train_transformer

Output:
    models/transformers/transformer_sign_model.keras
    models/transformers/label_encoder.pkl
"""

from __future__ import annotations

import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# GPU/Mixed Precision setup — only runs when training directly, NOT on import.
# predict_transformer.py imports TransformerEncoder from this module, and we
# must NOT run GPU setup as a side effect of that import.
if __name__ == "__main__":
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        try:
            for gpu in physical_devices:
                tf.config.experimental.set_memory_growth(gpu, True)
            keras.mixed_precision.set_global_policy('mixed_float16')
            print("GPU & Mixed precision enabled.")
        except Exception as e:
            print(f"GPU setup failed: {e}")


DATASET_PATH = "data/processed/sequence_dataset.npy"
LABELS_PATH = "data/processed/sequence_labels.npy"
ENCODER_PATH = "models/lstm/label_encoder.pkl"  # Reuse the same encoder
MODEL_DIR = "models/transformers"
MODEL_PATH = os.path.join(MODEL_DIR, "transformer_sign_model.keras")
LOG_DIR = os.path.join(MODEL_DIR, "logs")

SEQUENCE_LENGTH = 30
FEATURES_PER_STEP = 42
D_MODEL = 64
NUM_HEADS = 4
FF_DIM = 128


# ---------------------------------------------------------------------------
# TransformerEncoder — Keras subclassed Layer
# ---------------------------------------------------------------------------
# This class is imported by predict_transformer.py as a custom_object when
# loading the saved .keras model.  It must be defined here (in the training
# module) so both training and inference share the exact same architecture.
# ---------------------------------------------------------------------------

class TransformerEncoder(tf.keras.layers.Layer):
    """
    A single Transformer encoder block.

    Architecture:
        LayerNorm → MultiHeadAttention → Dropout → Residual
        LayerNorm → Dense(ff_dim, relu) → Dropout → Dense(d_model) → Residual
    """

    def __init__(self, head_size: int, num_heads: int, ff_dim: int, dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.head_size = head_size
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout

        # Build sub-layers
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.attn = tf.keras.layers.MultiHeadAttention(
            key_dim=head_size, num_heads=num_heads, dropout=dropout
        )
        self.drop1 = tf.keras.layers.Dropout(dropout)

        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.ff1 = tf.keras.layers.Dense(ff_dim, activation="relu")
        self.drop2 = tf.keras.layers.Dropout(dropout)
        # ff2 is built lazily because output dim depends on input shape
        self.ff2 = None

    def build(self, input_shape):
        d_model = input_shape[-1]
        self.ff2 = tf.keras.layers.Dense(d_model)
        super().build(input_shape)

    def call(self, inputs, training=False):
        # --- Attention block ---
        x = self.norm1(inputs)
        x = self.attn(x, x, training=training)
        x = self.drop1(x, training=training)
        res = x + inputs

        # --- Feed-forward block ---
        x = self.norm2(res)
        x = self.ff1(x)
        x = self.drop2(x, training=training)
        x = self.ff2(x)
        return x + res

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "head_size": self.head_size,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout": self.dropout_rate,
        })
        return cfg


# ---------------------------------------------------------------------------
# Functional helper (kept for backward compatibility — NOT a Keras layer)
# ---------------------------------------------------------------------------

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
    inputs = layers.Input(shape=(SEQUENCE_LENGTH, FEATURES_PER_STEP))
    x = layers.Dense(D_MODEL)(inputs)

    for _ in range(2):
        x = transformer_encoder(x, D_MODEL // NUM_HEADS, NUM_HEADS, FF_DIM, dropout=0.3)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)

    model = keras.Model(inputs, outputs, name="sign_transformer")
    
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
    print("\n--- STARTING TRANSFORMER TRAINING PIPELINE ---")
    
    try:
        if not os.path.isfile(DATASET_PATH):
            raise FileNotFoundError(f"Sequence datasets not found: {DATASET_PATH}\n--> Have you run create_sequence_dataset.py yet?")

        print("[DEBUG] Dataset file found. Loading sequence dataset...")
        X = np.load(DATASET_PATH)
        y = np.load(LABELS_PATH)
        print("[DEBUG] Dataset Loaded Successfully.")
        print(f"[DEBUG] Dataset Shape: X={X.shape}, y={y.shape}")
        
        encoder = joblib.load(ENCODER_PATH)
        num_classes = len(encoder.classes_)
        print(f"[DEBUG] Encoder loaded. Number of classes: {num_classes}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print(f"[DEBUG] Training samples: {len(X_train)} | Test samples: {len(X_test)}")

        print("[DEBUG] Building Transformer Model...")
        model = build_transformer_model(num_classes)
        model.summary()
        print("[DEBUG] Model Built Successfully.")

        os.makedirs(MODEL_DIR, exist_ok=True)
        os.makedirs(LOG_DIR, exist_ok=True)

        callbacks = [
            keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            keras.callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True),
            keras.callbacks.TensorBoard(log_dir=LOG_DIR),
        ]

        print("\n[DEBUG] Training Started...")
        model.fit(
            X_train,
            y_train,
            validation_split=0.15,
            epochs=50,
            batch_size=64,
            callbacks=callbacks,
            verbose=1,
        )
        print("\n[DEBUG] Training Completed!")

        print("\n[DEBUG] Evaluating Transformer...")
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        acc = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {acc:.4f}")
        
        # --- DYNAMIC CLASS DETECTION & MAPPING ---
        all_classes_ids = set(range(num_classes))
        detected_true_classes = set(np.unique(y_test))
        detected_pred_classes = set(np.unique(y_pred))
        
        # The classes actually present in the evaluation (either true or predicted)
        detected_classes = list(detected_true_classes | detected_pred_classes)
        detected_classes.sort()
        
        # Build target_names dynamically from detected labels
        target_names = [encoder.classes_[i] for i in detected_classes]
        
        # Debugging Output requested
        print("\n--- DEBUGGING OUTPUT ---")
        print("Detected Classes (Evaluation):", len(detected_classes))
        print("Class IDs (Evaluation):", detected_classes)
        print("Train Classes:", len(np.unique(y_train)))
        print("Test Classes:", len(detected_true_classes))
        print("Predicted Classes:", len(detected_pred_classes))
        
        # Detect missing classes
        missing_classes_ids = all_classes_ids - set(detected_classes)
        missing_classes = [encoder.classes_[i] for i in missing_classes_ids]
        
        print("\nNumber of detected classes:", len(detected_classes))
        print("Missing classes:", missing_classes)
        print("------------------------\n")
        
        # Safety Check
        assert len(target_names) == len(detected_classes), "Target names mismatch!"

        # --- CLASSIFICATION REPORT ---
        print("\nClassification Report:")
        print(classification_report(
            y_test, 
            y_pred, 
            labels=detected_classes, 
            target_names=target_names,
            zero_division=0
        ))
        
        # --- CONFUSION MATRIX ---
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_test, y_pred, labels=detected_classes)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=target_names, yticklabels=target_names)
        plt.title('Transformer Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        cm_path = os.path.join(MODEL_DIR, "transformer_confusion_matrix.png")
        plt.savefig(cm_path)
        plt.close()
        print(f"\n[DEBUG] Confusion matrix saved to {cm_path}")

        model.save(MODEL_PATH)
        print(f"[DEBUG] Transformer model saved to {MODEL_PATH}")

    except Exception as e:
        print("\n=================================")
        print("ERROR DURING TRAINING PIPELINE:")
        print(e)
        import traceback
        traceback.print_exc()
        print("=================================\n")

if __name__ == "__main__":
    main()

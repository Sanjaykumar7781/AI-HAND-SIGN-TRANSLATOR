"""
Evaluation pipeline for the LSTM hand sign model.
Generates confusion matrix, classification report, and compares with Random Forest.
"""

from __future__ import annotations

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow import keras

LSTM_MODEL_PATH = "models/lstm/lstm_sign_model.keras"
RF_MODEL_PATH = "models/trained_models/sign_model.pkl"
ENCODER_PATH = "models/lstm/label_encoder.pkl"
SEQUENCE_DATASET_PATH = "data/processed/sequence_dataset.npy"
SEQUENCE_LABELS_PATH = "data/processed/sequence_labels.npy"
STATIC_DATASET_PATH = "data/processed/hand_sign_dataset.csv"


def plot_confusion_matrix(y_true, y_pred, classes, title="Confusion Matrix", filename="cm.png"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    os.makedirs("models/lstm", exist_ok=True)
    plt.savefig(f"models/lstm/{filename}")
    print(f"Saved confusion matrix to models/lstm/{filename}")
    plt.close()


def evaluate_lstm():
    print("=== Evaluating LSTM Model ===")
    if not os.path.exists(LSTM_MODEL_PATH):
        print(f"LSTM model not found at {LSTM_MODEL_PATH}. Train it first.")
        return None

    print("Loading sequence data...")
    X_seq = np.load(SEQUENCE_DATASET_PATH)
    y_seq = np.load(SEQUENCE_LABELS_PATH)
    
    encoder = joblib.load(ENCODER_PATH)
    classes = encoder.classes_
    
    # Normally we should evaluate on a held-out test set, but for simplicity we evaluate on the whole sequence set or a split
    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42, stratify=y_seq)
    
    print("Loading LSTM model...")
    model = keras.models.load_model(LSTM_MODEL_PATH)
    
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"LSTM Accuracy: {acc:.4f}\n")
    print("LSTM Classification Report:")
    print(classification_report(y_test, y_pred, target_names=classes))
    
    plot_confusion_matrix(y_test, y_pred, classes, title="LSTM Confusion Matrix", filename="lstm_cm.png")
    return acc


def evaluate_rf():
    print("=== Evaluating Random Forest Model ===")
    if not os.path.exists(RF_MODEL_PATH):
        print("RF model not found.")
        return None
        
    print("Loading static data...")
    df = pd.read_csv(STATIC_DATASET_PATH)
    X_flat = df.iloc[:, :-1].values
    y_raw = df.iloc[:, -1].values
    
    print("Loading RF model...")
    rf_model = joblib.load(RF_MODEL_PATH)
    
    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(X_flat, y_raw, test_size=0.2, random_state=42, stratify=y_raw)
    
    y_pred = rf_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"Random Forest Accuracy: {acc:.4f}\n")
    return acc


def main():
    lstm_acc = evaluate_lstm()
    rf_acc = evaluate_rf()
    
    print("=== COMPARISON REPORT ===")
    if lstm_acc is not None and rf_acc is not None:
        print(f"Random Forest Accuracy: {rf_acc*100:.2f}%")
        print(f"LSTM Sequence Accuracy: {lstm_acc*100:.2f}%")
        diff = lstm_acc - rf_acc
        print(f"Difference: {diff*100:+.2f}%")
        print("\nNote: Random Forest evaluates on static frames, while LSTM evaluates on 30-frame sequences.")
    else:
        print("Could not complete comparison. Ensure both models are trained.")


if __name__ == "__main__":
    main()

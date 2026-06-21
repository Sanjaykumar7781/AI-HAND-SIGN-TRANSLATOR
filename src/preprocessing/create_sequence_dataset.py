"""
Convert static hand sign dataset into a sequence dataset for LSTM training.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib

STATIC_DATASET_PATH = "data/processed/hand_sign_dataset.csv"
SEQUENCE_DATASET_PATH = "data/processed/sequence_dataset.npy"
SEQUENCE_LABELS_PATH = "data/processed/sequence_labels.npy"
ENCODER_PATH = "models/lstm/label_encoder.pkl"
SEQUENCE_LENGTH = 30
FEATURES_PER_STEP = 42

def create_sequence_dataset() -> None:
    if not os.path.exists(STATIC_DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found: {STATIC_DATASET_PATH}")
        
    print(f"Loading static dataset from {STATIC_DATASET_PATH}...")
    df = pd.read_csv(STATIC_DATASET_PATH)
    
    # Assuming last column is the label and the rest are features
    X_flat = df.iloc[:, :-1].values.astype(np.float32)
    y_raw = df.iloc[:, -1].values
    
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y_raw)
    
    os.makedirs("models/lstm", exist_ok=True)
    joblib.dump(encoder, ENCODER_PATH)
    print(f"Label encoder saved to {ENCODER_PATH}")
    
    print(f"Generating sequences of length {SEQUENCE_LENGTH}...")
    
    sequences = []
    labels = []
    
    # To create sequences from static data, we simulate motion by grouping
    # samples of the same class. If there are enough samples, we can take
    # sliding windows.
    
    df['encoded_label'] = y_encoded
    
    for label in np.unique(y_encoded):
        class_indices = np.where(y_encoded == label)[0]
        class_features = X_flat[class_indices]
        
        # Sliding window approach within the class
        # If a class has fewer than SEQUENCE_LENGTH samples, we skip or pad
        # But this dataset has 63,676 samples over few classes, so it should be fine.
        
        num_samples = len(class_features)
        
        if num_samples < SEQUENCE_LENGTH:
            print(f"Warning: Class {label} has only {num_samples} samples, less than {SEQUENCE_LENGTH}. Skipping.")
            continue
            
        # Create sliding windows of size SEQUENCE_LENGTH
        # To avoid making the dataset too large and redundant, we use a step size.
        step_size = 5
        for i in range(0, num_samples - SEQUENCE_LENGTH + 1, step_size):
            window = class_features[i:i + SEQUENCE_LENGTH]
            
            # Add some slight random noise to simulate micro-movements and prevent overfitting to identical exact sequences
            noise = np.random.normal(0, 0.001, size=window.shape).astype(np.float32)
            window = window + noise
            
            sequences.append(window)
            labels.append(label)
            
    sequences = np.array(sequences, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)
    
    print(f"Generated {len(sequences)} sequences of shape {sequences.shape}.")
    
    os.makedirs("data/processed", exist_ok=True)
    np.save(SEQUENCE_DATASET_PATH, sequences)
    np.save(SEQUENCE_LABELS_PATH, labels)
    
    print(f"Saved sequences to {SEQUENCE_DATASET_PATH}")
    print(f"Saved labels to {SEQUENCE_LABELS_PATH}")
    print("Dataset Sequence Generation Complete.")

if __name__ == "__main__":
    create_sequence_dataset()

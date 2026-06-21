"""
Sequence utilities for the AI Hand Sign Translator LSTM model.
Provides helpers for managing sliding window buffers for sequences.
"""

from __future__ import annotations

import collections
import numpy as np


class SequenceBuffer:
    """Maintains a rolling buffer of frames for sequence-based models."""

    def __init__(self, sequence_length: int = 30, feature_size: int = 42) -> None:
        self.sequence_length = sequence_length
        self.feature_size = feature_size
        self.buffer = collections.deque(maxlen=sequence_length)

    def append(self, landmarks: list) -> None:
        """Add a frame's landmarks to the buffer."""
        # Convert landmarks (21 points x 2 coordinates) to a flat list
        features: list[float] = []
        for point in landmarks:
            features.extend(point)
            
        if len(features) != self.feature_size:
            # If the feature size doesn't match (e.g. no hand), pad with zeros
            features = [0.0] * self.feature_size
            
        self.buffer.append(features)

    def append_empty(self) -> None:
        """Add an empty frame to the buffer (e.g. when no hand is detected)."""
        self.buffer.append([0.0] * self.feature_size)

    def get_sequence(self) -> np.ndarray | None:
        """
        Return the sequence as a numpy array if the buffer is full.
        Returns None if the buffer is not yet full.
        """
        if len(self.buffer) < self.sequence_length:
            return None
        return np.array([self.buffer], dtype=np.float32)

    def clear(self) -> None:
        """Clear the sequence buffer."""
        self.buffer.clear()

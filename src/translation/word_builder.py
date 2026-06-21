"""
Stable sign-to-text builder for live and video translation.

Supports A–Z letters, repeated letters (HELLO), SPACE, DELETE (del),
and ignores unstable or held-sign duplicates.
"""

from __future__ import annotations

from collections import Counter, deque

# Gestures that are not single letters but control the sentence.
SPECIAL_GESTURES = frozenset({"nothing", "space", "del"})


class WordBuilder:
    """
    Convert a stream of per-frame predictions into a stable sentence.

    Stability: a gesture must dominate the rolling buffer before it commits.
    Repeat letters: after committing, the hand must "release" (nothing or a
    different stable gesture) before the same letter can be added again.
    """

    def __init__(
        self,
        buffer_size: int = 15,
        stability_threshold: int = 12,
    ) -> None:
        self.buffer_size = buffer_size
        self.stability_threshold = stability_threshold
        self.buffer: deque[str] = deque(maxlen=buffer_size)
        self.current_text = ""
        # False after a commit until the user releases or changes gesture.
        self._armed = True
        self._last_committed: str | None = None

    def update(self, prediction: str) -> str:
        """
        Feed one frame prediction and return the current sentence.

        Does not modify text until the prediction is stable enough.
        """
        self.buffer.append(prediction)

        if len(self.buffer) < self.buffer_size:
            return self.current_text

        gesture, count = Counter(self.buffer).most_common(1)[0]

        # Ignore flickering predictions that never reach stability.
        if count < self.stability_threshold:
            return self.current_text

        # "nothing" means the hand released — re-arm for the next gesture.
        if gesture == "nothing":
            self._armed = True
            return self.current_text

        # While disarmed, ignore the same held sign to prevent duplicates.
        if not self._armed:
            if gesture != self._last_committed:
                self._armed = True
            else:
                return self.current_text

        if gesture == "space":
            self._commit_space()
            return self.current_text

        if gesture == "del":
            self._commit_delete()
            return self.current_text

        if gesture in SPECIAL_GESTURES:
            return self.current_text

        # Standard A–Z letter.
        self.current_text += gesture
        self._lock_after_commit(gesture)
        return self.current_text

    def clear(self) -> None:
        """Reset the sentence and all internal stability state."""
        self.buffer.clear()
        self.current_text = ""
        self._armed = True
        self._last_committed = None

    def _commit_space(self) -> None:
        """Add a word boundary without stacking multiple trailing spaces."""
        if self.current_text and not self.current_text.endswith(" "):
            self.current_text += " "
        self._lock_after_commit("space")

    def _commit_delete(self) -> None:
        """Remove the last character from the sentence."""
        if self.current_text:
            self.current_text = self.current_text[:-1]
        self._lock_after_commit("del")

    def _lock_after_commit(self, gesture: str) -> None:
        """Prevent the same held gesture from committing repeatedly."""
        self._last_committed = gesture
        self._armed = False
        self.buffer.clear()

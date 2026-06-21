"""
Google Gemini AI features for sign translation post-processing.

Requires environment variable: GEMINI_API_KEY

Features:
    - Sentence correction
    - Grammar improvement
    - Context completion
    - AI suggestions
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

try:
    import google.generativeai as genai
except ImportError:  # pragma: no cover
    genai = None  # type: ignore[assignment]


class GeminiService:
    """Wrapper around the Google Gemini API for text enhancement."""

    def __init__(self, api_key: str | None = None, model_name: str = "gemini-1.5-flash") -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model_name = model_name
        self._model: Any = None

        if genai is None:
            logger.warning("google-generativeai is not installed.")
            return

        if self.api_key:
            genai.configure(api_key=self.api_key)
            self._model = genai.GenerativeModel(self.model_name)
        else:
            logger.warning("GEMINI_API_KEY not set — AI features disabled.")

    @property
    def available(self) -> bool:
        return self._model is not None

    def _generate(self, prompt: str) -> str:
        if not self.available:
            return "[Gemini unavailable — set GEMINI_API_KEY and install google-generativeai]"
        try:
            response = self._model.generate_content(prompt)
            return (response.text or "").strip()
        except Exception as exc:
            logger.error("Gemini API error: %s", exc)
            return f"[Gemini error: {exc}]"

    def correct_sentence(self, text: str) -> str:
        """
        Correct a raw sign-language translation.

        Example:
            Input : I AM FINE THANK YOU
            Output: I'm fine, thank you.
        """
        prompt = (
            "You are helping decode hand-sign translations. "
            "Correct spelling and capitalization only. Keep meaning identical. "
            "Return ONLY the corrected sentence.\n\n"
            f"Input: {text.strip()}"
        )
        return self._generate(prompt)

    def improve_grammar(self, text: str) -> str:
        """Improve grammar while preserving meaning."""
        prompt = (
            "Improve the grammar of this hand-sign translation. "
            "Return ONLY the improved sentence.\n\n"
            f"Input: {text.strip()}"
        )
        return self._generate(prompt)

    def complete_context(self, text: str) -> str:
        """Complete a partial sentence with natural context."""
        prompt = (
            "Complete this partial hand-sign translation naturally. "
            "Return ONLY the completed sentence.\n\n"
            f"Partial: {text.strip()}"
        )
        return self._generate(prompt)

    def get_suggestions(self, text: str, count: int = 3) -> list[str]:
        """Return alternative phrasings for a translation."""
        prompt = (
            f"Give {count} alternative natural English phrasings for this "
            f"hand-sign translation. Return one suggestion per line, no numbering.\n\n"
            f"Input: {text.strip()}"
        )
        result = self._generate(prompt)
        lines = [line.strip() for line in result.splitlines() if line.strip()]
        return lines[:count] if lines else [result]

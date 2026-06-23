"""Manual smoke test for local text-to-speech setup.

This file lives at the repository root, so pytest discovers it by default.
Keep all pyttsx3 work behind a function/main guard so environments without a
registered Windows SAPI voice do not fail during test collection.
"""

from __future__ import annotations

import pytest


def test_speech_engine_initializes() -> None:
    pyttsx3 = pytest.importorskip("pyttsx3")
    try:
        engine = pyttsx3.init()
    except Exception as exc:  # noqa: BLE001 - environment-dependent TTS setup
        pytest.skip(f"TTS engine is not available in this environment: {exc}")
    finally:
        if "engine" in locals():
            del engine


def main() -> None:
    import pyttsx3

    engine = pyttsx3.init()
    engine.say("Hello World")
    engine.runAndWait()


if __name__ == "__main__":
    main()

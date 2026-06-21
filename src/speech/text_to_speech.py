"""
Text-to-speech using pyttsx3.

Windows + OpenCV fix:
    SAPI5 (pyttsx3) needs a COM message pump. OpenCV's waitKey() loop runs on
    the main thread, which starves COM when runAndWait() is called there.
    Speech therefore runs on a dedicated worker thread with pythoncom.CoInitialize(),
    while the main thread pumps OpenCV events via an optional callback.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import traceback
from typing import Callable

import pyttsx3

logger = logging.getLogger(__name__)

# Prevent overlapping utterances from colliding on the audio device.
_speech_lock = threading.Lock()

# Optional OpenCV event pump passed in from predict.py during speak().
PumpCallback = Callable[[], None]

# Seconds to wait if a previous utterance is still playing before giving up.
_SPEECH_LOCK_TIMEOUT = 30.0


def _configure_engine(engine: pyttsx3.Engine) -> None:
    """Apply reliable defaults so audio is audible on all platforms."""
    try:
        engine.setProperty("rate", 165)
        engine.setProperty("volume", 1.0)
        voices = engine.getProperty("voices")
        if voices:
            engine.setProperty("voice", voices[0].id)
    except Exception as exc:
        logger.warning("Could not configure TTS voice properties: %s", exc)


def _init_engine() -> pyttsx3.Engine:
    """Create a pyttsx3 engine with the correct Windows driver when needed."""
    last_error: Exception | None = None
    for attempt in range(1, 3):
        try:
            if sys.platform == "win32":
                engine = pyttsx3.init(driverName="sapi5")
            else:
                engine = pyttsx3.init()
            _configure_engine(engine)
            return engine
        except Exception as exc:
            last_error = exc
            logger.warning("TTS engine init attempt %s failed: %s", attempt, exc)
            time.sleep(0.15)
    raise RuntimeError("Could not initialize pyttsx3 engine") from last_error


def verify_speech_engine() -> bool:
    """
    Quick health-check: initialize the TTS engine without speaking.

    Call at live-session startup to surface configuration problems early.
    """
    com_initialized = False
    try:
        if sys.platform == "win32":
            import pythoncom

            pythoncom.CoInitialize()
            com_initialized = True

        engine = _init_engine()
        voices = engine.getProperty("voices") or []
        logger.info("TTS engine health-check passed (%d voice(s)).", len(voices))
        print(f"[TTS] Engine ready — {len(voices)} voice(s) available.")
        del engine
        return True
    except Exception as exc:
        logger.error("TTS engine health-check failed: %s", exc)
        print(f"[TTS] WARNING — speech engine check failed: {exc}")
        return False
    finally:
        if com_initialized:
            import pythoncom

            pythoncom.CoUninitialize()


def _speak_on_worker(text: str) -> None:
    """
    Run TTS on a dedicated thread with COM initialized (required on Windows).
    """
    com_initialized = False
    if sys.platform == "win32":
        import pythoncom

        pythoncom.CoInitialize()
        com_initialized = True

    engine = None
    try:
        msg = f"Initializing pyttsx3 engine (platform={sys.platform})..."
        logger.debug(msg)
        print(f"[TTS] {msg}")
        engine = _init_engine()
        print(f"[TTS] Engine ready. Queueing text ({len(text)} chars).")
        engine.say(text)
        print("[TTS] engine.runAndWait() started...")
        engine.runAndWait()
        print("[TTS] engine.runAndWait() finished.")
        logger.info("Speech completed for %d characters.", len(text))
    finally:
        # Do not call engine.stop() after a successful runAndWait — on some
        # Windows setups that cuts audio before it reaches the speaker.
        if engine is not None:
            try:
                del engine
            except Exception:
                pass
        if com_initialized:
            import pythoncom

            pythoncom.CoUninitialize()


def speak(text: str, pump_callback: PumpCallback | None = None) -> None:
    """
    Speak *text* aloud.

    Parameters
    ----------
    text:
        Sentence to speak. Empty / whitespace input is ignored safely.
    pump_callback:
        Optional callable (e.g. ``lambda: cv2.waitKey(10)``) invoked on the
        main thread while the worker speaks, keeping the OpenCV window alive.
    """
    cleaned = text.strip()
    if not cleaned:
        print("[TTS] speak() called with empty text — skipping.")
        return

    print(f"[TTS] speak() called with: '{cleaned}'")
    logger.info("speak() requested: %r", cleaned)

    acquired = _speech_lock.acquire(timeout=_SPEECH_LOCK_TIMEOUT)
    if not acquired:
        msg = "Speech lock timeout — previous utterance still running."
        logger.error(msg)
        print(f"[TTS] ERROR — {msg}")
        raise TimeoutError(msg)

    done = threading.Event()
    error: list[BaseException] = []

    def worker() -> None:
        try:
            _speak_on_worker(cleaned)
        except BaseException as exc:  # noqa: BLE001 — surface all TTS failures
            error.append(exc)
            print(f"[TTS] ERROR inside worker thread: {exc}")
            traceback.print_exc()
        finally:
            done.set()

    print("[TTS] Starting speech worker thread...")
    thread = threading.Thread(target=worker, name="pyttsx3-speech", daemon=False)
    thread.start()

    # Keep the OpenCV GUI responsive while the worker thread uses COM/SAPI.
    while not done.is_set():
        if pump_callback is not None:
            try:
                pump_callback()
            except Exception as pump_exc:
                print(f"[TTS] WARNING — pump callback error: {pump_exc}")
        else:
            time.sleep(0.01)

    thread.join()
    _speech_lock.release()

    if error:
        raise error[0]

    print("[TTS] speak() completed successfully.")

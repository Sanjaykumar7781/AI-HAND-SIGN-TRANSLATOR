"""
AI Hand Sign Translator — main application entry point.

Run from the project root:
    python main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path when launched as a script.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.predict import (
    run_image_translation,
    run_live_translation,
    run_video_translation,
)
# NOTE: LSTM and Transformer are imported lazily inside handle_choice()
# so that a missing model or broken dependency does NOT crash the menu.
from src.translation.translation_history import TranslationHistory
from src.video.video_translator import VideoTranslator
import subprocess
import os

MENU = """
=================================
AI HAND SIGN TRANSLATOR
=================================

1. Live Sign Detection (Random Forest)
2. Live Sign Detection (LSTM Sequence)
3. Live Sign Detection (Transformer)
4. Image Translation
5. Video Translation
6. Translation History
7. Start Streamlit Dashboard
8. Start API Server
9. Exit
"""

HISTORY_MENU = """
--- Translation History ---
1. View All
2. Search
3. Export
4. Back
"""


def _prompt_path(label: str) -> str:
    """Ask the user for a file path and strip surrounding quotes."""
    raw = input(f"{label}: ").strip()
    return raw.strip('"').strip("'")


def show_menu() -> None:
    """Display the main application menu."""
    print(MENU)


def _history_submenu() -> None:
    """Translation history: view, search, or export."""
    history = TranslationHistory()
    while True:
        print(HISTORY_MENU)
        sub = input("Enter Choice: ").strip()
        if sub == "1":
            history.display()
        elif sub == "2":
            query = input("Search term: ").strip()
            history.display(query or None)
        elif sub == "3":
            path = input("Export path (Enter for default): ").strip().strip('"')
            history.export(path or None)
        elif sub == "4":
            break
        else:
            print("Invalid choice.\n")


def handle_choice(choice: str) -> bool:
    """
    Execute the selected menu option.

    Returns False when the application should exit.
    """
    if choice == "1":
        run_live_translation()
        return True

    if choice == "2":
        try:
            from src.inference.predict_lstm import run_lstm_live_translation
            run_lstm_live_translation()
        except ImportError as exc:
            print(f"\n[LSTM] Import error — {exc}")
        except Exception as exc:
            print(f"\n[LSTM] ERROR — {exc}")
        return True

    if choice == "3":
        try:
            from src.inference.predict_transformer import run_transformer_live_translation
            run_transformer_live_translation()
        except ImportError as exc:
            print(f"\n[Transformer] Import error — {exc}")
            print("[Transformer] Ensure the model is trained and TransformerEncoder is defined.")
        except Exception as exc:
            print(f"\n[Transformer] ERROR — {exc}")
        return True

    if choice == "4":
        image_path = _prompt_path("Enter image path")
        if image_path:
            run_image_translation(image_path)
        else:
            print("No path provided.\n")
        return True

    if choice == "5":
        video_path = _prompt_path("Enter video path")
        if video_path:
            mode = input("Mode: [1] Interactive  [2] Batch with subtitles (default 2): ").strip()
            if mode == "1":
                run_video_translation(video_path)
            else:
                try:
                    translator = VideoTranslator()
                    result = translator.translate_video(video_path, show_preview=True)
                    print(f"\n[VIDEO] Final: {result.final_sentence}")
                    print(f"[VIDEO] Subtitles: {result.subtitle_path}")
                    print(f"[VIDEO] Summary : {result.summary_path}\n")
                    if result.final_sentence:
                        TranslationHistory().save(result.final_sentence)
                except Exception as exc:
                    print(f"[VIDEO] ERROR — {exc}\n")
        else:
            print("No path provided.\n")
        return True

    if choice == "6":
        _history_submenu()
        return True
        
    if choice == "7":
        print("\nStarting Streamlit Dashboard...\n")
        subprocess.Popen([sys.executable, "-m", "streamlit", "run", "frontend/streamlit_app.py"])
        return True
        
    if choice == "8":
        print("\nStarting FastAPI Server...\n")
        subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.api.app:app", "--reload", "--port", "8000"])
        return True

    if choice == "9":
        print("\nThank you for using AI Hand Sign Translator. Goodbye!\n")
        return False

    print("\nInvalid choice. Please enter a number between 1 and 9.\n")
    return True


def main() -> None:
    """Run the interactive terminal menu until the user chooses Exit."""
    print("\nWelcome to AI Hand Sign Translator\n")

    running = True
    while running:
        show_menu()
        choice = input("Enter Choice: ").strip()
        running = handle_choice(choice)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nApplication interrupted. Goodbye!\n")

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
from src.inference.predict_lstm import run_lstm_live_translation
from src.translation.translation_history import TranslationHistory
from src.video.video_translator import VideoTranslator

MENU = """
=================================
AI HAND SIGN TRANSLATOR
=================================

1. Live Sign Detection (Random Forest)
2. Live Sign Detection (LSTM Sequence)
3. Image Translation
4. Video Translation
5. Translation History
6. Exit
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

    Returns False when the application should exit (option 6).
    """
    if choice == "1":
        run_live_translation()
        return True

    if choice == "2":
        run_lstm_live_translation()
        return True

    if choice == "3":
        image_path = _prompt_path("Enter image path")
        if image_path:
            run_image_translation(image_path)
        else:
            print("No path provided.\n")
        return True

    if choice == "4":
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

    if choice == "5":
        _history_submenu()
        return True

    if choice == "6":
        print("\nThank you for using AI Hand Sign Translator. Goodbye!\n")
        return False

    print("\nInvalid choice. Please enter 1, 2, 3, 4, 5, or 6.\n")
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

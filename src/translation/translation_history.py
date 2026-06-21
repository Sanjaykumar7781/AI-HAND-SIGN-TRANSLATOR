"""
Persistent translation history stored in history/translations.txt.

Each entry is a timestamp followed by the translated sentence.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

DEFAULT_HISTORY_PATH = Path("history/translations.txt")


class TranslationHistory:
    """Append-only log of completed translations with timestamps."""

    def __init__(self, file_path: str | Path = DEFAULT_HISTORY_PATH) -> None:
        self.file_path = Path(file_path)
        self._ensure_file_exists()

    def _ensure_file_exists(self) -> None:
        """Create the history directory and file if they do not exist."""
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.file_path.exists():
            self.file_path.touch()

    def save(self, text: str) -> bool:
        """
        Save a non-empty translation with the current timestamp.

        Returns True when the entry was written, False when text was empty.
        """
        cleaned = text.strip()
        if not cleaned:
            print("[HISTORY] Nothing to save — sentence is empty.")
            return False

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"{timestamp}\n{cleaned}\n\n"

        try:
            with self.file_path.open("a", encoding="utf-8") as handle:
                handle.write(entry)
            print(f"[HISTORY] Saved translation at {timestamp}.")
            return True
        except OSError as exc:
            print(f"[HISTORY] ERROR — could not save translation: {exc}")
            return False

    def get_all(self) -> list[dict[str, str]]:
        """Return all entries as a list of {timestamp, text} dicts."""
        self._ensure_file_exists()
        try:
            content = self.file_path.read_text(encoding="utf-8").strip()
        except OSError:
            return []

        if not content:
            return []

        entries: list[dict[str, str]] = []
        blocks = content.split("\n\n")
        for block in blocks:
            lines = block.strip().splitlines()
            if len(lines) >= 2 and _looks_like_timestamp(lines[0]):
                entries.append({"timestamp": lines[0], "text": "\n".join(lines[1:])})
        return entries

    def search(self, query: str) -> list[dict[str, str]]:
        """Return entries whose text contains *query* (case-insensitive)."""
        query_lower = query.strip().lower()
        if not query_lower:
            return self.get_all()
        return [
            entry
            for entry in self.get_all()
            if query_lower in entry["text"].lower()
            or query_lower in entry["timestamp"].lower()
        ]

    def export(self, export_path: str | Path | None = None) -> str:
        """
        Export all history entries to a file.

        Returns the path of the exported file.
        """
        target = Path(export_path) if export_path else self.file_path.parent / "export.txt"
        target.parent.mkdir(parents=True, exist_ok=True)

        entries = self.get_all()
        lines: list[str] = ["AI HAND SIGN TRANSLATOR — HISTORY EXPORT", "=" * 40, ""]
        for entry in entries:
            lines.append(entry["timestamp"])
            lines.append(entry["text"])
            lines.append("")

        target.write_text("\n".join(lines), encoding="utf-8")
        print(f"[HISTORY] Exported {len(entries)} entries to {target}")
        return str(target)

    def display(self, query: str | None = None) -> None:
        """Print saved translations to the terminal, optionally filtered."""
        self._ensure_file_exists()

        entries = self.search(query) if query else self.get_all()

        print("\n" + "=" * 35)
        print("TRANSLATION HISTORY")
        if query:
            print(f"(filter: {query!r})")
        print("=" * 35)

        if not entries:
            print("No translations found.")
            print("=" * 35 + "\n")
            return

        for entry in entries:
            print(entry["timestamp"])
            print(entry["text"])
            print()
        print("=" * 35 + "\n")

    @property
    def entry_count(self) -> int:
        """Return the number of saved translation entries."""
        if not self.file_path.exists():
            return 0

        try:
            content = self.file_path.read_text(encoding="utf-8").strip()
        except OSError:
            return 0

        if not content:
            return 0

        # Each entry is "timestamp\\ntext\\n\\n" — count timestamp lines.
        return sum(1 for line in content.splitlines() if _looks_like_timestamp(line))


def _looks_like_timestamp(line: str) -> bool:
    """Check whether a line matches the expected timestamp format."""
    try:
        datetime.strptime(line.strip(), "%Y-%m-%d %H:%M:%S")
        return True
    except ValueError:
        return False

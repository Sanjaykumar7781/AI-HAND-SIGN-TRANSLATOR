"""Run from project root: python validate_syntax.py."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).parent
EXCLUDED_DIRS = {".git", ".venv", "__pycache__", "node_modules"}


def python_files() -> list[Path]:
    """Return all project Python files, excluding generated/vendor folders."""
    files: list[Path] = []
    for path in ROOT.rglob("*.py"):
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        files.append(path)
    return sorted(files)


def main() -> int:
    errors = []
    files = python_files()
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if not path.exists():
            print(f"  MISSING  {rel}")
            errors.append(rel)
            continue
        try:
            ast.parse(path.read_text(encoding="utf-8"))
            print(f"  OK       {rel}")
        except SyntaxError as exc:
            print(f"  SYNTAX   {rel}  ->  line {exc.lineno}: {exc.msg}")
            errors.append(rel)

    print()
    if errors:
        print(f"RESULT: {len(errors)} error(s) - see above")
        return 1

    print(f"RESULT: All {len(files)} files passed syntax check")
    return 0


if __name__ == "__main__":
    sys.exit(main())

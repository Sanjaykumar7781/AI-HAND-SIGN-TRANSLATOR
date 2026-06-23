"""validate_syntax.py — Run from project root: python validate_syntax.py"""
import ast, sys
from pathlib import Path

ROOT = Path(__file__).parent
FILES = [
    "frontend/streamlit_app.py",
    "frontend/pages/_shared.py",
    "frontend/pages/1_Live_Translator.py",
    "frontend/pages/2_Image_Translator.py",
    "frontend/pages/3_Video_Translator.py",
    "frontend/pages/4_History.py",
    "frontend/pages/5_Analytics.py",
    "frontend/pages/6_Settings.py",
    "frontend/pages/7_About.py",
    "backend/api/app.py",
    "backend/api/schemas/models.py",
    "backend/api/services/predictor.py",
    "backend/api/routes/image.py",
    "backend/api/routes/live.py",
    "backend/api/routes/video.py",
    "backend/api/routes/speech.py",
    "backend/api/routes/history.py",
    "backend/api/routes/ai.py",
    "tests/test_api.py",
    "main.py",
    "src/inference/predict.py",
    "src/inference/predict_lstm.py",
    "src/inference/predict_transformer.py",
    "src/training/train_transformer.py",
]

errors = []
for rel in FILES:
    path = ROOT / rel
    if not path.exists():
        print(f"  MISSING  {rel}")
        errors.append(rel)
        continue
    try:
        ast.parse(path.read_text(encoding="utf-8"))
        print(f"  OK       {rel}")
    except SyntaxError as e:
        print(f"  SYNTAX   {rel}  ->  line {e.lineno}: {e.msg}")
        errors.append(rel)

print()
if errors:
    print(f"RESULT: {len(errors)} error(s) — see above")
    sys.exit(1)
else:
    print(f"RESULT: All {len(FILES)} files passed syntax check ✅")
    sys.exit(0)

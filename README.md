# AI Hand Sign Translator

Real-time hand sign recognition and translation using MediaPipe, Random Forest, and optional LSTM/Transformer models.

## Features

- **Live webcam** sign detection with word building (T/C/S/Q controls)
- **Image** and **video** translation
- **Text-to-speech** (pyttsx3, Windows COM-safe)
- **Translation history** with search and export
- **FastAPI** REST backend with Swagger docs
- **Streamlit** web UI (dark mode)
- **SQLite** database for translations and analytics
- **LSTM Sequence** model for temporal motion capture (in addition to Random Forest)
- **Gemini AI** sentence correction and suggestions

## Quick Start

```powershell
cd "AI HAND SIGN TRANSLATOR"
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### Terminal App

```powershell
python main.py
```

### FastAPI Backend

```powershell
uvicorn backend.api.app:app --reload --port 8000
```

Swagger: http://localhost:8000/docs

### Streamlit Frontend

```powershell
streamlit run frontend/streamlit_app.py
```

### Train Models

```powershell
# Random Forest (existing static model)
python src/training/train_rf.py

# LSTM (Sequence model with Mixed Precision)
python src/preprocessing/create_sequence_dataset.py
python -m src.training.train_lstm

# Compare Random Forest vs LSTM
python -m src.training.evaluate_lstm
```

## Environment Variables

Copy `.env.example` to `.env`:

```
GEMINI_API_KEY=your_key   # optional
API_URL=http://localhost:8000
```

## Project Structure

```
├── main.py                    # Terminal menu
├── backend/api/app.py         # FastAPI REST API
├── frontend/streamlit_app.py  # Streamlit UI
├── database/                  # SQLite ORM
├── history/                   # Translation log files
├── models/
│   ├── trained_models/        # Random Forest (.pkl)
│   ├── lstm/                  # LSTM (.keras, .pkl, logs)
│   └── transformers/          # Transformer (.keras)
└── src/
    ├── detection/             # MediaPipe hand detector
    ├── inference/             # predict.py, predict_lstm.py, predict_image.py
    ├── preprocessing/         # create_dataset.py, create_sequence_dataset.py
    ├── speech/                # text_to_speech.py
    ├── translation/           # word_builder, history
    ├── video/                 # video translator + subtitles
    ├── ai/                    # Gemini integration
    ├── utils/                 # sequence_utils.py
    └── training/              # train_rf.py, train_lstm.py, evaluate_lstm.py
```

## Keyboard Controls (Live Mode)

| Key | Action |
|-----|--------|
| T | Speak sentence |
| C | Clear sentence |
| S | Save to history |
| Q | Quit |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/predict-image` | Upload image → predict sign |
| POST | `/predict-video` | Upload video → translate |
| POST | `/predict-live` | Upload frame → predict |
| POST | `/speech` | Text-to-speech |
| GET | `/history` | Translation history |
| POST | `/ai/correct` | Gemini sentence correction |
| GET | `/analytics` | Usage analytics |

## License

MIT

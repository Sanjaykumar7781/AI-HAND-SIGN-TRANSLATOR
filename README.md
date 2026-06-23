<div align="center">

# AI Hand Sign Translator

### Real-time hand sign recognition and translation using Computer Vision and Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge&logo=google&logoColor=white)](https://mediapipe.dev/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

[![Status](https://img.shields.io/badge/Status-Active%20Development-brightgreen?style=flat-square)]()
[![Model Accuracy](https://img.shields.io/badge/RF%20Accuracy-98.81%25-success?style=flat-square)]()
[![MCA Project](https://img.shields.io/badge/MCA-Final%20Year%20Project-blueviolet?style=flat-square)]()

</div>

## Overview

AI Hand Sign Translator detects a hand in webcam, image, or video input, extracts 21 MediaPipe hand landmarks, predicts the shown sign with a trained model, and builds the predictions into readable text. The project also includes text-to-speech, translation history, AI text enhancement through Gemini, model training scripts, and API routes for integration work.

The main working application is the Python terminal menu in `main.py`. The Streamlit dashboard is the functional web UI. A React/Vite frontend scaffold is also present, but it is currently a starter app and not the main product UI.

## Main Features

- Live webcam sign translation
- Single-image sign prediction
- Video translation with SRT subtitle and text summary export
- Random Forest, LSTM, and Transformer inference paths
- MediaPipe hand landmark detection
- Stability-based word and sentence building
- Text-to-speech with `pyttsx3`
- Translation history storage and export
- FastAPI backend with prediction, speech, history, analytics, and Gemini AI routes
- Streamlit dashboard with live, image, video, history, analytics, settings, and about pages
- Training scripts for Random Forest, LSTM, and Transformer models

## Project Structure

```text
AI HAND SIGN TRANSLATOR/
|-- main.py                         # Interactive terminal application
|-- requirements.txt                # Python dependencies
|-- .env.example                    # Optional environment variable template
|-- Dockerfile                      # Present, currently empty
|-- README_RANDOM_FOREST.md         # Random Forest model documentation
|-- README_LSTM.md                  # LSTM model documentation
|-- README_TRANSFORMER.md           # Transformer model documentation
|-- backend/
|   |-- api/
|   |   |-- app.py                  # FastAPI application
|   |   |-- routes/                 # API route modules
|   |   |-- schemas/                # Pydantic models
|   |   `-- services/               # Model loading and prediction helpers
|-- database/
|   |-- connection.py               # SQLite engine/session setup
|   |-- crud.py                     # Database operations
|   `-- models.py                   # SQLAlchemy models
|-- data/
|   |-- raw/                        # Raw sign image dataset by class
|   |-- processed/                  # Processed CSV/NumPy datasets
|   `-- test/                       # Sample test images
|-- frontend/
|   |-- streamlit_app.py            # Streamlit dashboard home page
|   |-- pages/                      # Streamlit feature pages
|   |-- styles.css                  # Streamlit styling
|   |-- package.json                # React/Vite scaffold
|   `-- src/                        # React starter app files
|-- history/
|   |-- translations.txt            # File-based translation log
|   `-- video_output/               # Generated video subtitles/summaries
|-- models/
|   |-- trained_models/
|   |   `-- sign_model.pkl          # Random Forest model
|   |-- lstm/
|   |   |-- lstm_sign_model.keras   # LSTM model
|   |   `-- label_encoder.pkl       # Sequence label encoder
|   `-- transformers/
|       `-- transformer_sign_model.keras
|-- src/
|   |-- ai/                         # Gemini text enhancement
|   |-- detection/                  # MediaPipe hand detector
|   |-- feature_extraction/         # Landmark extraction
|   |-- inference/                  # RF, LSTM, Transformer prediction
|   |-- preprocessing/              # Dataset generation scripts
|   |-- speech/                     # Text-to-speech
|   |-- training/                   # Model training/evaluation scripts
|   |-- translation/                # Word builder and history
|   |-- utils/                      # Sequence helpers
|   `-- video/                      # Video translation pipeline
`-- tests/                          # API and word-builder tests
```

## Technology Stack

| Area | Tools |
| --- | --- |
| Core language | Python |
| Computer vision | OpenCV, MediaPipe |
| Machine learning | scikit-learn, TensorFlow/Keras |
| Data handling | NumPy, Pandas |
| Web dashboard | Streamlit |
| API | FastAPI, Uvicorn, Pydantic |
| Database | SQLite, SQLAlchemy |
| Speech | pyttsx3, pywin32 |
| AI enhancement | Google Generative AI / Gemini |
| Tests | pytest, httpx |
| Frontend scaffold | React, Vite |

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```bash
.\.venv\Scripts\Activate.ps1
```

Command Prompt:

```bash
.\.venv\Scripts\activate.bat
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Optional environment variable for Gemini

Gemini features are disabled unless `GEMINI_API_KEY` is set.

```bash
set GEMINI_API_KEY=your_api_key_here
```

PowerShell:

```bash
$env:GEMINI_API_KEY="your_api_key_here"
```

macOS/Linux:

```bash
export GEMINI_API_KEY="your_api_key_here"
```

## Run the Application

### Terminal application

```bash
python main.py
```

Menu options:

```text
1. Live Sign Detection (Random Forest)
2. Live Sign Detection (LSTM Sequence)
3. Live Sign Detection (Transformer)
4. Image Translation
5. Video Translation
6. Translation History
7. Start Streamlit Dashboard
8. Start API Server
9. Exit
```

Live/video keyboard controls:

| Key | Action |
| --- | --- |
| `T` | Speak current sentence |
| `C` | Clear sentence |
| `S` | Save sentence to history |
| `Q` | Quit camera/video window |

### Streamlit dashboard

```bash
streamlit run frontend/streamlit_app.py
```

Default URL:

```text
http://localhost:8501
```

### FastAPI backend

```bash
uvicorn backend.api.app:app --reload --port 8000
```

Useful URLs:

```text
http://localhost:8000/
http://localhost:8000/health
http://localhost:8000/docs
http://localhost:8000/redoc
```

### React/Vite scaffold

The React frontend is present as a starter scaffold, not the current working app UI.

```bash
cd frontend
npm install
npm run dev
```

## API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | API information |
| `GET` | `/health` | API health and model availability |
| `GET` | `/analytics` | Basic history analytics |
| `POST` | `/predict-image` | Predict sign from uploaded image |
| `POST` | `/predict-live` | Predict sign from uploaded live frame |
| `POST` | `/predict-video` | Translate uploaded video |
| `POST` | `/speech` | Speak supplied text |
| `GET` | `/history` | List translation history |
| `GET` | `/history/count` | Count history entries |
| `POST` | `/history/save` | Save a translation |
| `POST` | `/ai/correct` | Correct raw sign translation with Gemini |
| `POST` | `/ai/grammar` | Improve grammar with Gemini |
| `POST` | `/ai/complete` | Complete partial translation with Gemini |

## Models and Data

Detailed model documentation:

- [Random Forest README](README_RANDOM_FOREST.md)
- [LSTM README](README_LSTM.md)
- [Transformer README](README_TRANSFORMER.md)

Expected model files:

```text
models/trained_models/sign_model.pkl
models/lstm/lstm_sign_model.keras
models/lstm/label_encoder.pkl
models/transformers/transformer_sign_model.keras
```

Important data outputs:

```text
data/processed/hand_sign_dataset.csv
data/processed/sequence_dataset.npy
data/processed/sequence_labels.npy
```

The Random Forest model uses 42 features per frame: `x` and `y` coordinates for 21 hand landmarks. LSTM and Transformer models use 30-frame sequences of the same 42-feature landmark vectors.

## Training Workflow

Create the static landmark dataset:

```bash
python src/preprocessing/create_dataset.py
```

Train the Random Forest model:

```bash
python src/training/train_rf.py
```

Create the sequence dataset:

```bash
python -m src.preprocessing.create_sequence_dataset
```

Train the LSTM model:

```bash
python -m src.training.train_lstm
```

Evaluate the LSTM model:

```bash
python -m src.training.evaluate_lstm
```

Train the Transformer model:

```bash
python -m src.training.train_transformer
```

## Testing

Run the test suite:

```bash
pytest
```

Run API tests only:

```bash
pytest tests/test_api.py -v
```

Run the word-builder script:

```bash
python tests/test_word_builder.py
```

## Notes and Known Limitations

- Webcam features require a local camera and an environment where OpenCV windows can open.
- Text-to-speech is configured mainly for Windows through `pyttsx3` and `pywin32`.
- Gemini routes require `GEMINI_API_KEY`.
- The Streamlit dashboard is the usable frontend; the React/Vite folder is currently a starter scaffold.
- The Dockerfile exists but does not currently define a container build.

## Author

Sanjay Kumar

GitHub: `Sanjaykumar7781`



<div align="center">

# 🤟 AI Hand Sign Translator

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

---

## 📖 Overview

**AI Hand Sign Translator** is a computer vision and machine learning application that translates hand signs into text and speech in real time. It uses **Google MediaPipe** for 21-point hand landmark detection, feeds those landmarks into a trained **Random Forest** classifier, assembles the predictions into words and sentences via a stability-based **Word Builder**, and finally converts the output to speech using **Pyttsx3**.

The project is designed to be **self-contained and runnable without any server infrastructure** — the full application works from `main.py` or the Streamlit frontend. A FastAPI backend is included as an optional component for future API-based integrations.

> **Intended for:** Accessibility tooling, assistive technology research, and MCA final-year project demonstration.

---

## ✅ Current Working Features

| Feature | Status | Notes |
|---------|--------|-------|
| MediaPipe Hand Detection | ✅ Working | 21-point landmark tracking, real-time |
| Hand Landmark Extraction | ✅ Working | 42 features (x, y per landmark) |
| Dataset Creation Pipeline | ✅ Working | Static CSV + sequence `.npy` generation |
| Random Forest Classifier | ✅ Production | ~98.81% accuracy on test set |
| Live Webcam Translation | ✅ Working | Real-time, keyboard-controlled |
| Image Translation | ✅ Working | Single image → prediction + confidence |
| Video Translation | ✅ Working | Frame-by-frame + SRT subtitle export |
| Word Builder | ✅ Working | Stability-based debouncing, repeat-letter support |
| Sentence Builder | ✅ Working | Accumulates words into a sentence |
| Text-to-Speech | ✅ Working | Windows SAPI5 (pyttsx3), thread-safe |
| Translation History | ✅ Working | File-based log with search and export |
| Interactive Terminal Menu | ✅ Working | `python main.py` — full feature access |

### ⚠️ Experimental Features

| Feature | Status | Notes |
|---------|--------|-------|
| LSTM Model | ⚠️ Under Testing | Trained on sequence data; accuracy under evaluation |
| Transformer Model | ⚠️ Under Testing | Model file exists; real-time accuracy under evaluation |
| Streamlit Frontend | ⚠️ Under Optimization | Functional, performance being improved |

### 🔧 Optional Components

| Feature | Status | Notes |
|---------|--------|-------|
| FastAPI Backend | 🔧 Optional | Not required to run the project |

---

## 🔄 System Workflow

```
Webcam / Image / Video Input
         │
         ▼
  MediaPipe Detection
  (21-point landmarks)
         │
         ▼
  Landmark Extractor
  (42 float features)
         │
         ▼
  Random Forest Model
  (Static Sign Classification)
         │
         ▼
  Prediction + Confidence Score
         │
         ▼
    Word Builder
  (Stability-buffered)
         │
         ▼
   Sentence Builder
  (Accumulated output)
         │
    ┌────┴────┐
    ▼         ▼
Terminal   Text-to-Speech
Display    (pyttsx3 / SAPI5)
```

---

## 💻 Technology Stack

| Category | Technology |
|----------|-----------|
| **Language** | Python 3.10+ |
| **Computer Vision** | OpenCV, Google MediaPipe |
| **Machine Learning** | Scikit-Learn (Random Forest) |
| **Deep Learning** | TensorFlow / Keras (LSTM, Transformer — experimental) |
| **Frontend** | Streamlit *(under optimization)* |
| **API Layer** | FastAPI + Uvicorn *(optional)* |
| **Speech Synthesis** | Pyttsx3 (SAPI5, Windows COM-safe threading) |
| **Data** | NumPy, Pandas |
| **Storage** | File-based history (`.txt`), SQLite *(optional)* |

---

## 📁 Project Structure

```
AI HAND SIGN TRANSLATOR/
│
├── main.py                          # ✅ Main terminal application menu
│
├── frontend/
│   ├── streamlit_app.py             # Streamlit home page
│   ├── styles.css                   # UI design system
│   └── pages/
│       ├── 1_Live_Translator.py     # Webcam translation page
│       ├── 2_Image_Translator.py    # Image upload page
│       ├── 3_Video_Translator.py    # Video translation page
│       ├── 4_History.py             # Translation history page
│       ├── 5_Analytics.py           # Model analytics page
│       ├── 6_Settings.py            # App settings page
│       └── 7_About.py               # About page
│
├── backend/
│   └── api/
│       ├── app.py                   # FastAPI app (optional)
│       ├── routes/                  # API route handlers
│       ├── schemas/                 # Pydantic request/response models
│       └── services/                # Model loader services
│
├── src/
│   ├── detection/
│   │   └── hand_detector.py         # MediaPipe HandDetector wrapper
│   ├── feature_extraction/
│   │   └── landmark_extractor.py    # Static image landmark extractor
│   ├── inference/
│   │   ├── predict.py               # Random Forest live/image/video inference
│   │   ├── predict_lstm.py          # LSTM sequence inference (experimental)
│   │   └── predict_transformer.py   # Transformer inference (experimental)
│   ├── preprocessing/
│   │   ├── create_dataset.py        # Static CSV dataset builder
│   │   └── create_sequence_dataset.py # Sequence .npy dataset builder
│   ├── speech/
│   │   └── text_to_speech.py        # Thread-safe pyttsx3 TTS
│   ├── training/
│   │   ├── train_rf.py              # Random Forest training pipeline
│   │   ├── train_lstm.py            # LSTM training pipeline
│   │   ├── train_transformer.py     # Transformer training pipeline
│   │   └── evaluate_lstm.py         # LSTM evaluation and comparison
│   ├── translation/
│   │   ├── word_builder.py          # Stability-based letter accumulator
│   │   └── translation_history.py   # File-based history log
│   ├── utils/
│   │   └── sequence_utils.py        # Sliding window sequence buffer
│   └── video/
│       └── video_translator.py      # Video frame pipeline + SRT export
│
├── models/
│   ├── trained_models/
│   │   └── sign_model.pkl           # ✅ Random Forest (production)
│   ├── lstm/
│   │   ├── lstm_sign_model.keras    # LSTM model (train before use)
│   │   └── label_encoder.pkl        # Class label encoder
│   └── transformers/
│       └── transformer_sign_model.keras  # Transformer model (experimental)
│
├── data/
│   └── processed/
│       ├── hand_sign_dataset.csv    # Static feature dataset
│       ├── sequence_dataset.npy     # Sequence dataset for LSTM/Transformer
│       └── sequence_labels.npy      # Encoded sequence labels
│
├── history/                         # Translation logs and video outputs
├── tests/                           # API and integration tests
├── requirements.txt
├── .env.example
└── Dockerfile
```

---

## 🚀 Installation

### Prerequisites

- Python **3.10** or higher
- Webcam (for live translation)
- Windows recommended (for SAPI5 Text-to-Speech)

### Step 1 — Clone the Repository

```bash
git clone https://github.com/Sanjaykumar7781/AI-HAND-SIGN-TRANSLATOR.git
cd "AI HAND SIGN TRANSLATOR"
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv .venv

# Windows
.\.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Environment Variables *(Optional — only needed for Gemini AI features)*

```bash
# Copy the example file
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_google_gemini_key_here   # Optional
```

---

## 🎯 Usage

### Run Terminal Version *(Recommended)*

```bash
python main.py
```

The interactive menu provides access to all core features:

```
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
```

**Live Mode Keyboard Controls** *(press inside the OpenCV window)*:

| Key | Action |
|-----|--------|
| `T` | Speak the current sentence (Text-to-Speech) |
| `C` | Clear the sentence buffer |
| `S` | Save the sentence to history |
| `Q` | Quit the camera feed |

---

### Run Streamlit Frontend *(Experimental)*

```bash
streamlit run frontend/streamlit_app.py
```

Opens at **http://localhost:8501** with 7 pages:

| Page | Description |
|------|-------------|
| 🏠 Home | Project overview and model stats |
| 📷 Live Translator | Webcam-based real-time translation |
| 🖼️ Image Translator | Upload an image for sign prediction |
| 🎥 Video Translator | Upload a video for full translation + SRT |
| 📜 History | Browse, search, and export translation history |
| 📊 Analytics | Model accuracy and performance charts |
| ⚙️ Settings | Model selection, TTS settings, API mode |

---

### Optional: Run FastAPI Backend

> ⚠️ **The project works completely without this.** FastAPI is included for future cloud deployment and mobile/web integration only.

```bash
uvicorn backend.api.app:app --reload --port 8000
```

Swagger UI available at: **http://localhost:8000/docs**

---

## 🧠 Machine Learning Models

### Random Forest — ✅ Production Ready

> The **recommended model** for all translations.

| Property | Value |
|----------|-------|
| Algorithm | Random Forest (Scikit-Learn) |
| Input Features | 42 (x, y per 21 landmarks) |
| Training Accuracy | ~98.81% |
| Inference Speed | ~2–5 ms per frame |
| Model File | `models/trained_models/sign_model.pkl` |
| Status | ✅ Production |

### LSTM — ⚠️ Experimental

| Property | Value |
|----------|-------|
| Algorithm | Stacked LSTM (TensorFlow/Keras) |
| Input | 30-frame sequence × 42 features |
| Architecture | LSTM(128) → Dropout → LSTM(64) → Dense |
| Training | Trained on sliding-window static sequences |
| Status | ⚠️ Under testing — requires: `python -m src.training.train_lstm` |

### Transformer — ⚠️ Experimental

| Property | Value |
|----------|-------|
| Algorithm | Transformer Encoder (Multi-Head Attention) |
| Input | 30-frame sequence × 42 features |
| Architecture | Dense projection → 2× TransformerEncoder → GlobalAvgPool → Dense |
| Status | ⚠️ Under testing |

---

## ℹ️ FastAPI — Optional Component

> **The project does NOT require FastAPI to run.**

The full application — live webcam, image, video translation, text-to-speech, and translation history — works entirely through:

```bash
python main.py                            # Terminal version
streamlit run frontend/streamlit_app.py   # Web UI version
```

FastAPI is included **only** for:
- Future cloud/server deployment
- Mobile application integration
- Third-party API access
- Microservice architecture scalability

---

## 📊 Training Your Own Models

### Step 1 — Collect Dataset

Use a webcam to record images for each sign class, organized by label folder.

### Step 2 — Create Static Dataset

```bash
python -m src.preprocessing.create_dataset
```

### Step 3 — Train Random Forest

```bash
python -m src.training.train_rf
```

### Step 4 — Create Sequence Dataset *(for LSTM/Transformer)*

```bash
python -m src.preprocessing.create_sequence_dataset
```

### Step 5 — Train LSTM *(experimental)*

```bash
python -m src.training.train_lstm
```

### Step 6 — Train Transformer *(experimental)*

```bash
python -m src.training.train_transformer
```

---

## 🔮 Future Improvements

- [ ] **Stabilize LSTM model** — validate real-time accuracy on live webcam
- [ ] **Stabilize Transformer model** — benchmark against Random Forest
- [ ] **Optimize Streamlit performance** — reduce latency closer to terminal version
- [ ] **Cloud Deployment** — Docker + AWS/GCP containerization
- [ ] **Mobile Application** — React Native or Flutter wrapper
- [ ] **Gemini AI Integration** — Grammar correction and natural language completion
- [ ] **ISL Support** — Indian Sign Language class expansion
- [ ] **Two-Hand Detection** — Support for signs requiring both hands

---

## 🖼️ Screenshots

> *Screenshots coming soon — currently under development*

| Terminal Menu | Live Translation | Streamlit Dashboard |
|:---:|:---:|:---:|
| *(coming soon)* | *(coming soon)* | *(coming soon)* |

---

## 🤝 Contributing

Contributions are welcome. Please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -m 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

---

## 👨‍💻 Author

<div align="center">

**Sanjay Kumar**
MCA Student | Computer Vision & ML Enthusiast

[![GitHub](https://img.shields.io/badge/GitHub-Sanjaykumar7781-181717?style=for-the-badge&logo=github)](https://github.com/Sanjaykumar7781)

</div>

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

```
MIT License — free to use, modify, and distribute with attribution.
```

---

<div align="center">

**⭐ If this project helped you, please consider giving it a star!**

*Built with ❤️ for accessibility and assistive technology*

</div>

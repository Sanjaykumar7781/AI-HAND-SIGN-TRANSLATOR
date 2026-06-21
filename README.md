# 🤟 AI Hand Sign Translator

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg?style=for-the-badge&logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-%23FF6F00.svg?style=for-the-badge&logo=TensorFlow&logoColor=white)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-27338e?style=for-the-badge&logo=OpenCV&logoColor=white)](https://opencv.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=FastAPI&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

---

## 📖 Overview

**AI Hand Sign Translator** is a state-of-the-art, real-time sign language recognition and translation system. Leveraging the power of **Computer Vision, Machine Learning, Deep Learning, and Generative AI**, this project seamlessly converts complex hand signs into readable text and synthesized speech. 

Built as a comprehensive multi-modal pipeline, it supports live webcam detection, static image translation, and batch video processing. The application is backed by a robust FastAPI REST infrastructure and features an intuitive Streamlit frontend, making it a highly scalable and accessible communication tool.

---

## ✨ Features

- ✅ **MediaPipe Hand Detection:** Highly accurate 21-point hand tracking.
- ✅ **Landmark Extraction:** Advanced spatial coordinate extraction for feature engineering.
- ✅ **Random Forest Model:** Extremely fast static sign classification (~98.81% Accuracy).
- ✅ **LSTM Sequence Recognition:** Temporal motion capture for dynamic sign recognition.
- ✅ **Multi-Modal Translation:** Support for **Images**, **Live Webcam streams**, and **Video** files.
- ✅ **Word & Sentence Builder:** Intelligently constructs meaningful sentences from raw character streams.
- ✅ **Text-to-Speech (TTS):** Instant audio synthesis of translated text.
- ✅ **Translation History:** Automatically logs translations for future reference.
- ✅ **FastAPI Backend:** Fully decoupled RESTful API architecture.
- ✅ **Streamlit Frontend:** Beautiful, responsive web UI for dashboard analytics.
- ✅ **SQLite Database:** Local data persistence via Object Relational Mapping (ORM).
- ✅ **Gemini AI Sentence Correction:** Generative AI integration for grammar correction and smart suggestions.
- ✅ **Confidence Scoring:** Real-time visual feedback on model certainty.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Video/Camera/Image Input] -->|Frames| B(MediaPipe Detector)
    B -->|21 Hand Landmarks| C{Feature Extractor}
    
    C -->|Static Coordinates| D1[Random Forest Model]
    C -->|30-Frame Sequence Buffer| D2[LSTM Model]
    
    D1 -->|Label + Confidence| E[Word Builder]
    D2 -->|Label + Confidence| E
    
    E -->|Raw Sentence| F[Gemini AI Engine]
    F -->|Grammar & Context Correction| G[Sentence Builder]
    
    G -->|Final Text| H1[Streamlit UI / Terminal Overlay]
    G -->|Final Text| H2[Pyttsx3 TTS Audio]
    G -->|Final Text| H3[(SQLite Database)]
```

---

## 🔄 Project Workflow

1. **Dataset Generation:** Raw images → Feature Extraction → `.csv` / `.npy` datasets.
2. **Landmark Extraction:** Capturing exact (x,y) coordinates of hand nodes.
3. **Model Inference:** Passing features to Random Forest (Static) or LSTM (Temporal).
4. **Prediction:** Yielding the class label with confidence scores.
5. **Word Builder:** Assembling characters based on temporal thresholds.
6. **Sentence Builder & AI:** Grouping words and applying Gemini AI for natural language correction.
7. **Speech Output:** Synthesizing the final corrected sentence into audible speech.

---

## 💻 Technologies Used

| Category | Technologies |
|---|---|
| **Core Language** | Python 3 |
| **Computer Vision** | OpenCV, MediaPipe |
| **Machine Learning** | Scikit-Learn (Random Forest), NumPy, Pandas |
| **Deep Learning** | TensorFlow, Keras (LSTM) |
| **Backend API** | FastAPI, Uvicorn |
| **Frontend/UI** | Streamlit |
| **Database** | SQLite, SQLAlchemy ORM |
| **Generative AI** | Google Gemini API |
| **Audio Synthesis** | Pyttsx3 (Windows COM-safe) |

---

## 📁 Folder Structure

```text
├── main.py                    # Terminal interactive menu
├── backend/api/app.py         # FastAPI REST endpoints
├── frontend/streamlit_app.py  # Streamlit dashboard
├── database/                  # SQLite ORM models and engines
├── history/                   # Local logs and output files
├── models/                    
│   ├── trained_models/        # Random Forest (.pkl)
│   ├── lstm/                  # LSTM (.keras, encoder, logs)
│   └── transformers/          # Transformer (.keras) [Future]
└── src/
    ├── detection/             # MediaPipe wrappers
    ├── inference/             # Live/Image/Video/LSTM prediction loops
    ├── preprocessing/         # Dataset generation scripts
    ├── speech/                # TTS engine
    ├── translation/           # Word/Sentence builders
    ├── video/                 # Subtitle generators
    ├── ai/                    # Gemini API integration
    ├── utils/                 # Sequence buffers and utilities
    └── training/              # Model training pipelines
```

---

## 🚀 Installation Guide

### 1. Clone Repository
```bash
git clone https://github.com/Sanjaykumar7781/AI-HAND-SIGN-TRANSLATOR.git
cd "AI HAND SIGN TRANSLATOR"
```

### 2. Create Virtual Environment
```bash
python -m venv .venv
# On Windows:
.\.venv\Scripts\activate
# On Mac/Linux:
source .venv/bin/activate
```

### 3. Install Requirements
```bash
pip install -r requirements.txt
```

### 4. Set Environment Variables
Copy `.env.example` to `.env` and add your keys:
```env
GEMINI_API_KEY=your_google_gemini_key_here
API_URL=http://localhost:8000
```

### 5. Run Application (Terminal CLI)
```bash
python main.py
```

---

## 🎯 Usage

The primary application can be launched via `python main.py`. It presents an interactive menu supporting:

- **Live Translation:** Uses your webcam to predict signs in real-time. Choose between Random Forest (Static) or LSTM (Sequence) models.
- **Image Translation:** Provide an absolute path to an image to classify the sign within it.
- **Video Translation:** Run batch translation on an `.mp4` file to generate a summarized output and `.srt` subtitles.
- **History:** View, search, and export past translations from the SQLite database.

### Speech Controls (Live Mode)
While the webcam overlay is active, ensure the window is focused and press:
- `[T]` - Trigger text-to-speech for the current sentence.
- `[C]` - Clear the current sentence buffer.
- `[S]` - Save the current sentence to history.
- `[Q]` - Quit the camera feed.

---

## 🧠 Machine Learning Models

### 1. Random Forest (Static)
- **Role:** High-speed, high-accuracy classification of static hand poses.
- **Features:** 42 spatial landmarks per frame.
- **Accuracy:** ~98.81%

### 2. LSTM (Sequence Processing)
- **Role:** Analyzes temporal motion over a rolling 30-frame window.
- **Architecture:** Stacked LSTM (128 units → 64 units) with Dropout layers.
- **Optimization:** Mixed precision (`float16`) GPU training.

### 3. Transformer (Future Roadmap)
- Implementation of Self-Attention mechanisms for robust temporal pattern matching.

---

## 🔮 Future Enhancements

- 🚀 **Transformer Models:** Full deployment of self-attention networks for translation.
- 🌍 **Multilingual Translation:** Support for local sign languages (ISL, ASL, BSL).
- ☁️ **Cloud Deployment:** Containerization and deployment to AWS/GCP.
- 🐳 **Docker Support:** Ready-to-go `docker-compose` orchestration.
- 📱 **Mobile App:** A React Native or Flutter wrapper for mobile accessibility.

---

## 📈 Performance Metrics

| Metric | Random Forest | LSTM Sequence |
|---|---|---|
| **Accuracy** | ~98.81% | *Evaluating on Temporal Test Set* |
| **Inference Speed** | ~2-5ms / frame | ~15-20ms / sequence |
| **Memory Footprint** | Extremely Low | Moderate (GPU Optimized) |

---

## 🎉 Project Outcomes

This project successfully bridges the communication gap for the deaf and hard-of-hearing communities. By combining lightweight traditional machine learning (Random Forest) with advanced deep learning (LSTM) and modern Generative AI (Gemini), the system operates at the cutting edge of real-time accessibility tech.

---

## 📜 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for more information.

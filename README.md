# 🧠 Multimodal Emotion Intelligence Platform (MEIP) v2.1

> A production-grade, stateful multimodal emotion tracking platform combining Adaptive High-Precision Facial ROI and FFMPEG-Free Acoustic Intelligence.

![MEIP Interface](frontend/public/vite.svg)

## 🌟 Overview
MEIP is a modern, high-performance platform designed to parse human emotional states through visual and auditory tracking. Unlike basic ML pipelines, MEIP features a **Multimodal Intelligence Layer** that synchronizes facial expressions with vocal acoustics to deliver actionable insights.

The system prioritizes reliability over forced predictions by explicitly modeling uncertainty and dynamically adapting modality influence based on confidence.

## 🚀 Key Features

* **Real-time multimodal inference**: WebSocket-based streaming inference pipeline for low-latency live analysis.
* **Confidence-aware multimodal fusion**: Adaptive fusion strategy that adjusts face/voice influence based on confidence and agreement.
* **Explicit uncertainty modeling**: Handles `confident`, `uncertain`, `no_face`, and stream `stale` states.
* **Temporal smoothing**: Sliding history stabilization to reduce frame-level emotion jitter.
* **Interpretable decision diagnostics**: Fusion mode, modality weights, and per-modality scores are exposed in API responses.
* **Modular AI service architecture**: FastAPI route/service split for scalable backend evolution.

## 🏗️ Project Architecture

```text
happiness project/
├── backend/
│   ├── routes/             # FastAPI APIRouters (emotion, audio, fusion, analytics)
│   ├── services/           # AI engines (DeepFace, Librosa, MTCNN)
│   ├── utils/              # Session logging & telemetry
│   └── main.py             # App bootstrap
├── frontend/
│   ├── src/App.jsx         # React Hub & PCM WAV Encoder
│   └── index.css           # Premium Design System
├── data/                   # Session logs & static weights
├── requirements.txt        # Production dependencies (MTCNN, DeepFace, Librosa)
└── run_meip.ps1            # Automated Windows Bootstrapper
```

### Runtime Inference Flow

```text
Webcam -> FastAPI WebSocket (/api/v1/stream)
	-> Face Emotion Engine (DeepFace)
	-> State Tracker (confidence threshold + smoothing + stale handling)
	-> Session Logger (structured events)
	-> React Dashboard

Audio Upload/Recording -> FastAPI (/api/v1/detect/audio)
			 -> Voice Emotion Engine (librosa features)

Image + Audio -> Fusion Endpoint (/api/v1/detect/fusion)
	      -> Adaptive Fusion Engine
	      -> Diagnostics + Final Emotion
```

## ⚡ Setup & Installation

### 1. Unified Boot (Windows)
```powershell
.\run_meip.ps1
```

### 2. Manual Installation
**Backend:**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
# Lightweight runtime (faster, lower storage)
pip install fastapi uvicorn python-multipart numpy opencv-python librosa

# Full multimodal runtime (heavy; includes DeepFace/TensorFlow stack)
# pip install -r requirements.txt
uvicorn backend.main:app --port 8080 --reload
```

### 3. macOS / Linux Quick Start (Recommended)

```bash
cd /Users/srinivasch/Desktop/MultiModal\ Emotion\ Intelligence\ Platform
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Lightweight runtime (recommended if storage is limited)
python -m pip install fastapi uvicorn python-multipart numpy opencv-python librosa

# Full multimodal runtime (heavy; includes DeepFace/TensorFlow stack)
# python -m pip install -r requirements.txt

uvicorn backend.main:app --host 127.0.0.1 --port 8080 --reload
```

**Frontend:**
```powershell
cd frontend
npm install
npm run dev
```

### 4. Runtime Configuration (Optional)

```bash
export CONF_THRESHOLD=0.5
export FACE_SELECTION_STRATEGY=largest   # largest | confidence
export STALE_FRAME_THRESHOLD=8
export MEIP_API_VERSION=v2.1
```

## ✅ Smoke Test Commands

Run these after backend + frontend start:

```bash
# Health check
curl http://127.0.0.1:8080/health

# List analytics sessions
curl http://127.0.0.1:8080/api/v1/analytics/sessions
```

Note:

* Lightweight mode is enough to boot backend/frontend and test health + API wiring.
* Full face-emotion inference quality requires the heavier DeepFace/TensorFlow dependencies.

For endpoint tests with files:

```bash
# Image endpoint
curl -X POST http://127.0.0.1:8080/api/v1/detect/image \
	-F "file=@/absolute/path/to/sample.jpg"

# Audio endpoint
curl -X POST http://127.0.0.1:8080/api/v1/detect/audio \
	-F "file=@/absolute/path/to/sample.wav"

# Fusion endpoint
curl -X POST http://127.0.0.1:8080/api/v1/detect/fusion \
	-F "image=@/absolute/path/to/sample.jpg" \
	-F "audio=@/absolute/path/to/sample.wav"
```

---

## 🔝 Version History Highlights
* **v2.1**: Added confidence-aware adaptive fusion with interpretable diagnostics and explicit reliability states.
* **v2.0**: Implemented Adaptive Detector Optimization (Hybrid OpenCV/MTCNN engine for speed & precision).
* **v2.8**: Switched to MTCNN for near-perfect facial ROI alignment.
* **v2.7**: Native Browser PCM WAV encoding (Removes FFMPEG requirement).
* **v2.6**: Acoustic peak-normalization and heuristic recalibration.
* **v2.5**: Modular FastAPI refactor and Static Fusion launch.

## 🏭 Industrial Relevance

System design is extendable to industrial monitoring use cases such as operator fatigue detection, safety monitoring, and human-state analytics.

This architecture is also suitable for:

* Control room operator attention tracking.
* Human-in-the-loop quality and safety workflows.
* Contact-center emotion trend analytics.
* Decision-support dashboards requiring explainable AI outputs.

## 🎬 Demo

Add a short 20-30 second demo GIF/video here showing:

* Live stream with confidence and state transitions.
* Fusion result with mode and modality diagnostics.
* Analytics playback from logged sessions.


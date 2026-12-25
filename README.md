# Multimodal Emotion Intelligence Platform (MEIP) v2.1

> A stateful multimodal emotion tracking platform combining DeepFace facial analysis and a RAVDESS-trained speech emotion classifier.

![MEIP Interface](frontend/public/vite.svg)

## Overview
MEIP parses human emotional states through visual and auditory inputs. A fusion layer combines facial expressions with vocal acoustics and explicitly models uncertainty (`confident`, `uncertain`, `no_face`, `stale`) instead of forcing a label when confidence is low.

## Key Features

* **Real-time multimodal inference**: WebSocket-based streaming inference pipeline for live facial analysis.
* **Confidence-aware multimodal fusion**: Heuristic fusion strategy that adjusts face/voice weights based on confidence and agreement.
* **Explicit uncertainty modeling**: Handles `confident`, `uncertain`, `no_face`, and stream `stale` states.
* **Temporal smoothing**: Sliding history stabilization to reduce frame-level emotion jitter.
* **Interpretable decision diagnostics**: Fusion mode, modality weights, and per-modality scores are exposed in API responses.
* **Modular AI service architecture**: FastAPI route/service split.

## Project Architecture

```text
multi-modal-emotion/
├── backend/
│   ├── routes/             # FastAPI APIRouters (emotion, audio, fusion, analytics)
│   ├── services/           # Face (DeepFace), voice (scikit-learn), fusion, smoothing
│   ├── utils/              # Session logging & telemetry
│   └── main.py             # App bootstrap
├── frontend/
│   ├── src/App.jsx         # React Hub & PCM WAV Encoder
│   └── index.css           # Styles
├── ml/
│   ├── train_voice.py      # RAVDESS training/eval for classical voice models
│   ├── train_cnn.py        # PyTorch log-mel CNN training/eval (same split)
│   ├── export_onnx.py      # ONNX opset-17 export + numerical parity check
│   ├── benchmark.py        # CPU latency/size benchmark & dynamic int8 quant
│   ├── eval_robustness.py  # Telephony, G.711 mu-law, and noise eval on test actors
│   ├── train_ssl.py        # Frozen WavLM-base-plus embedding + layer probe
│   └── results/            # Saved metrics (JSON) and ONNX exports
├── data/                   # Session logs (data/ravdess/ is gitignored)
├── requirements.txt        # Backend dependencies (MTCNN, DeepFace, Librosa)
├── requirements-ml.txt     # ML-only dependencies (PyTorch, ONNX, ONNX Runtime)
└── run_meip.ps1            # Windows bootstrap script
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

## Voice Model Results

Protocol: RAVDESS speech (24 actors, 1,440 clips; `calm` folded into `neutral` for 7 classes: `angry`, `sad`, `happy`, `fear`, `surprise`, `disgust`, `neutral`). Speaker-independent split: actors 1–16 train (960 clips), 17–20 validation (240 clips), 21–24 test (240 clips). Model selection used validation macro-F1 only; the selected model was refit on train+val and evaluated once on the untouched test actors. Source: `ml/results/voice_metrics.json` (`scikit-learn==1.7.2`).

| Model | Val macro-F1 | Test accuracy | Test macro-F1 |
| --- | --- | --- | --- |
| `majority_baseline` | 0.0476 | 0.2000 | 0.0476 |
| `logistic_regression` (selected) | 0.4757 | 0.4667 | 0.4738 |
| `svm_rbf` | 0.4572 | — | — |

On validation, `svm_rbf` had higher raw accuracy (0.5250 vs 0.4958) by predicting the majority class (`neutral`, 47/48) while missing `sad` (1/32), so macro-F1 selection chose `logistic_regression`.

### Model Comparison (CPU, single clip)

Same RAVDESS speaker-independent split (actors 21–24 test, 240 clips). Latency is median / p95 over 200 timed runs after 20 warmups (`ml/results/cnn_metrics.json`, `ml/results/benchmark.json`).

| Model | Test acc | Test macro-F1 | Params | Size (MB) | Median (ms) | p95 (ms) | Timing scope |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `logistic_regression` (pkl) | 0.4667 | 0.4738 | — | 0.0201 | 11.099 | 12.545 | librosa + predict |
| `SmallAudioCNN` (PyTorch fp32) | 0.4542 | 0.4265 | 60,855 | 0.2403 | 1.059 | 2.235 | model only (log-mel input) |
| `SmallAudioCNN` (ONNX fp32) | 0.4542 | 0.4265 | 60,855 | 0.2347 | 0.323 | 0.342 | model only (log-mel input) |
| `SmallAudioCNN` (ONNX int8) | 0.4417 | 0.4120 | 60,855 | 0.0700 | 0.344 | 0.383 | model only (log-mel input) |
| `WavLM-base-plus` + LR (layer 7, C=1.0) | 0.7083 | 0.6912 | frozen 94,381,936 backbone + 5,383 head | — | 71.09 | — | embedding extraction on M1 MPS |

Notes:
* **CNN vs classical baseline**: The CNN achieved higher validation macro-F1 (0.5156 at epoch 36 vs 0.4757), but performed **worse** on the untouched test actors (acc 0.4542 vs 0.4667, macro-F1 0.4265 vs 0.4738). Two likely factors: the CNN checkpoint was trained on train only (960 clips) while `logistic_regression` was refit on train+val (1,200 clips), and the 4-actor validation split showed noisy per-epoch BatchNorm variance.
* **Frozen WavLM probe (`ml/results/ssl_metrics.json`)**: Pretrained `microsoft/wavlm-base-plus` embeddings substantially outperform hand-crafted features and the small CNN trained from scratch (`+0.2416` acc / `+0.2174` macro-F1 over `logistic_regression` on the same test actors). Per-layer validation macro-F1 peaked in the middle layers (layer 0: `0.5045`, layer 5: `0.6939`, **layer 7: `0.7091`**, layer 8: `0.7074`, layer 12: `0.6249`). The real compute cost is `71.09 ms/clip` mean embedding extraction time measured across all 1,440 clips on Apple M1 MPS (not directly comparable to the CPU single-clip timings above).
* **ONNX & quantisation**: ONNX Runtime fp32 matched PyTorch within `2.86e-06` max abs diff and cut CPU forward latency from 1.059 ms to 0.323 ms (p95 from 2.235 ms to 0.342 ms). Dynamic int8 quantisation shrank the model by 70% (0.2347 MB → 0.0700 MB) at a small accuracy cost (acc 0.4542 → 0.4417, macro-F1 0.4265 → 0.4120) and was slightly slower on CPU (0.344 ms vs 0.323 ms) due to quantise/dequantise overhead on this small graph.
* The API serves the scikit-learn pipeline (`StandardScaler` + logistic regression, selected on validation macro-F1), saved at `backend/services/voice_svm_model.pkl`.

### Robustness to Phone-Line Audio and Noise

Evaluated on the untouched test actors (21–24, 240 clips, deterministic seed `0`, no retraining). Corruptions simulate 8 kHz telephony (300–3400 Hz order-4 Butterworth zero-phase band-pass), G.711-style 8-bit μ-law companding (`mu=255`), and additive white Gaussian noise calibrated to clip RMS. Source: `ml/results/robustness.json`.

| Condition | LR acc | LR F1 | LR ΔF1 | CNN acc | CNN F1 | CNN ΔF1 | WavLM acc | WavLM F1 | WavLM ΔF1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clean` | 0.4667 | 0.4738 | +0.0000 | 0.4542 | 0.4265 | +0.0000 | 0.7083 | 0.6912 | +0.0000 |
| `telephony` | 0.2167 | 0.1429 | -0.3309 | 0.1750 | 0.1167 | -0.3098 | 0.6292 | 0.6010 | -0.0902 |
| `mulaw` | 0.2375 | 0.2044 | -0.2694 | 0.2917 | 0.2649 | -0.1616 | 0.6333 | 0.5996 | -0.0916 |
| `noise_20db` | 0.2667 | 0.1913 | -0.2825 | 0.4125 | 0.3960 | -0.0305 | 0.5083 | 0.4322 | -0.2590 |
| `noise_10db` | 0.2792 | 0.1721 | -0.3017 | 0.3125 | 0.2484 | -0.1781 | 0.4583 | 0.3708 | -0.3204 |
| `noise_5db` | 0.2583 | 0.1533 | -0.3205 | 0.2833 | 0.1961 | -0.2304 | 0.4708 | 0.3935 | -0.2977 |
| `telephony_noise_10db` | 0.1833 | 0.1102 | -0.3636 | 0.2958 | 0.2180 | -0.2085 | 0.4583 | 0.3681 | -0.3231 |

All models were trained/probed on clean studio RAVDESS speech with no telephony or codec augmentation, so degradation under domain shift is expected. Logistic regression collapsed across every corruption (worst on `telephony_noise_10db` at `0.1102` macro-F1, `0.1833` acc — below the `0.2000` majority baseline), including light `noise_20db` (`-0.2825` F1). The CNN held up better on `noise_20db` (`-0.0305` F1, benefiting from its light Gaussian noise and SpecAugment training augmentations) but still collapsed on pure `telephony` (`0.1167` F1, `-0.3098`). Frozen WavLM degraded far less on band-limiting and G.711 companding (`telephony` `-0.0902` F1, `mulaw` `-0.0916` F1), yet still dropped sharply under additive white noise (`noise_20db` `-0.2590` F1, `telephony_noise_10db` `-0.3231` F1) — remaining higher than both baselines in absolute F1 on every condition.

### Reproduce

```bash
mkdir -p data/ravdess && cd data/ravdess
curl -L -o r.zip "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
unzip -q r.zip && rm r.zip && cd ../..

# Classical baseline + saved API model
python -m ml.train_voice --data data/ravdess

# PyTorch CNN + ONNX export + CPU benchmark + robustness (uses requirements-ml.txt)
pip install -r requirements-ml.txt
python -m ml.train_cnn --data data/ravdess
python -m ml.export_onnx --data data/ravdess
python -m ml.benchmark --data data/ravdess
python -m ml.eval_robustness --data data/ravdess

# Frozen WavLM embedding probe (+ optional robustness on selected layer/C)
python -m ml.train_ssl --data data/ravdess --robustness
```

## Limitations

* **Face emotion** uses pretrained DeepFace (not trained or evaluated in this repo).
* **Voice model** is trained on acted studio speech (RAVDESS) only, so expect a domain gap on real-world calls, microphones, and background noise.
* **Fusion weights** are hand-set heuristics, not learned from multimodal labeled data.

## What I'd Do Next

* **Cross-corpus evaluation**: Test generalization on unseen corpora (e.g., CREMA-D, TESS) to measure speaker/microphone/corpus shift.
* **Noise & codec robustness**: Evaluate and augment under telephony codecs (8 kHz/Opus/MP3), room reverb, and background noise.
* **Spoof / deepfake detection head**: Extend the log-mel CNN (or a multi-task backbone) with an audio anti-spoofing head trained on a dedicated deepfake dataset.

---

## Version History
Ordered chronologically (note: version numbering reset from v2.8 to v2.0):
* **v2.5**: Modular FastAPI refactor and static fusion launch.
* **v2.6**: Acoustic peak-normalization and heuristic recalibration.
* **v2.7**: Native browser PCM WAV encoding (removes FFMPEG requirement).
* **v2.8**: Switched to MTCNN for facial ROI alignment.
* **v2.0**: Hybrid OpenCV/MTCNN detector selection.
* **v2.1**: Confidence-aware fusion with interpretable diagnostics and explicit reliability states.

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


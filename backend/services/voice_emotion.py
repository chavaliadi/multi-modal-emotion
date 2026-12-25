import numpy as np
import librosa
import os
import pickle
import logging

logger = logging.getLogger(__name__)

# ── Emotion label set ──────────────────────────────────────────────────────────
EMOTIONS = ["angry", "sad", "happy", "fear", "surprise", "disgust", "neutral"]

# Path to persist the trained model so it only trains once
_MODEL_CACHE_PATH = os.path.join(os.path.dirname(__file__), "voice_svm_model.pkl")


# ── Feature extraction ─────────────────────────────────────────────────────────
def extract_features(file_path: str) -> np.ndarray:
    """
    Extracts a rich feature vector from an audio file:
    - 40 MFCCs (mean + std)
    - 40 MFCC deltas (mean + std)
    - 40 MFCC delta-deltas (mean + std)
    - RMS energy (mean + std)
    - Spectral centroid (mean + std)
    - Spectral rolloff (mean + std)
    - Zero-crossing rate (mean + std)

    Total: 248-dim feature vector.
    """
    y, sr = librosa.load(file_path, sr=22050, mono=True)

    # Normalize to prevent "whisper neutrality" on quiet microphones
    if len(y) > 0 and np.max(np.abs(y)) > 0:
        y = librosa.util.normalize(y)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    rms = librosa.feature.rms(y=y)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)

    def stats(feat):
        return np.concatenate([np.mean(feat, axis=1), np.std(feat, axis=1)])

    features = np.concatenate([
        stats(mfcc),
        stats(mfcc_delta),
        stats(mfcc_delta2),
        [np.mean(rms), np.std(rms)],
        [np.mean(centroid), np.std(centroid)],
        [np.mean(rolloff), np.std(rolloff)],
        [np.mean(zcr), np.std(zcr)],
    ])
    return features.astype(np.float32)


# ── Model loader ───────────────────────────────────────────────────────────────
def _load_model():
    if not os.path.exists(_MODEL_CACHE_PATH):
        raise FileNotFoundError(
            "Voice model missing. Run: python -m ml.train_voice --data data/ravdess")
    with open(_MODEL_CACHE_PATH, "rb") as f:
        return pickle.load(f)


# ── Public service class ───────────────────────────────────────────────────────
class VoiceEmotionAnalyzer:
    """
    Speech Emotion Recognition service using a scikit-learn classifier pipeline.

    Model: Selected via validation macro-F1 (StandardScaler + LogisticRegression or
    calibrated RBF-kernel SVM) and loaded from voice_svm_model.pkl beside this file.
    Features: 40 MFCCs + deltas + delta-deltas, RMS, centroid, rolloff, ZCR (248-dim).
    Training: RAVDESS speech with a speaker-independent split via ml/train_voice.py.
    """

    def __init__(self):
        self._model = _load_model()

    def predict_emotion(self, file_path: str) -> dict:
        """
        Predicts emotion from a WAV/audio file.

        Returns a dict with keys:
          emotion (str), confidence (float 0-1), metrics (dict), features_extracted (bool)
        """
        try:
            features = extract_features(file_path)
            feat_2d = features.reshape(1, -1)

            proba = self._model.predict_proba(feat_2d)[0]
            pred_idx = int(np.argmax(proba))
            emotion = EMOTIONS[pred_idx]
            confidence = float(proba[pred_idx])

            # Build a full per-emotion score map for diagnostics
            scores = {EMOTIONS[i]: round(float(p), 4) for i, p in enumerate(proba)}

            # Quick acoustic summary for the metrics field (for UI display)
            y, sr = librosa.load(file_path, sr=22050, mono=True)
            energy = float(np.mean(librosa.feature.rms(y=y)))
            pitch_proxy = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))

            logger.info(f"[VOICE] Predicted: {emotion} ({confidence:.2%}) | energy={energy:.4f} pitch_proxy={pitch_proxy:.1f}")

            return {
                "emotion": emotion,
                "confidence": confidence,
                "features_extracted": True,
                "scores": scores,
                "metrics": {
                    "energy": energy,
                    "pitch": pitch_proxy,
                },
            }

        except Exception as e:
            logger.error(f"[VOICE] Prediction error: {e}")
            return {
                "emotion": "neutral",
                "confidence": 0.0,
                "features_extracted": False,
                "error": str(e),
            }

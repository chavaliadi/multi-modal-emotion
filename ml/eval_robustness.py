"""Evaluate voice models under telephony, G.711 mu-law, and noise corruptions.

Uses the untouched RAVDESS test actors (21-24) and the exact inference paths
from ml/train_voice.py and ml/train_cnn.py. No retraining is performed.

Usage (from repo root):
    python -m ml.eval_robustness --data data/ravdess
"""
import argparse
import json
import pickle
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.metrics import accuracy_score, f1_score

from backend.services.voice_emotion import EMOTIONS, extract_features
from ml.export_onnx import load_cnn
from ml.train_cnn import CHECKPOINT_PATH, load_waveform, waveform_to_logmel
from ml.train_voice import MODEL_PATH, RAVDESS_EMOTION

RESULTS_PATH = Path("ml/results/robustness.json")
SEED = 0
TELEPHONY_SR = 8000


def apply_telephony(y: np.ndarray, sr: int) -> np.ndarray:
    """Resample to 8 kHz, apply 300-3400 Hz Butterworth band-pass, resample back."""
    y_8k = resample_poly(y, TELEPHONY_SR, sr).astype(np.float32)
    sos = butter(4, [300, 3400], btype="bandpass", fs=TELEPHONY_SR, output="sos")
    filtered = sosfiltfilt(sos, y_8k).astype(np.float32)
    restored = resample_poly(filtered, sr, TELEPHONY_SR).astype(np.float32)
    if len(restored) > len(y):
        restored = restored[: len(y)]
    elif len(restored) < len(y):
        restored = np.pad(restored, (0, len(y) - len(restored)))
    return restored


def apply_mulaw(y: np.ndarray, sr: int, mu: float = 255.0) -> np.ndarray:
    """Apply telephony band-limiting plus 8-bit G.711-style mu-law companding."""
    tel = apply_telephony(y, sr)
    x = np.clip(tel, -1.0, 1.0)
    companded = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    quantised = np.round(((companded + 1.0) / 2.0) * 255.0) / 255.0 * 2.0 - 1.0
    expanded = np.sign(quantised) * ((1.0 + mu) ** np.abs(quantised) - 1.0) / mu
    return expanded.astype(np.float32)


def add_white_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    rms = float(np.sqrt(np.mean(y ** 2)))
    if rms == 0.0:
        return y.copy()
    noise_std = rms / (10.0 ** (snr_db / 20.0))
    noise = rng.normal(0.0, noise_std, size=y.shape).astype(np.float32)
    return (y + noise).astype(np.float32)


def build_corruptions() -> list[tuple[str, Callable[[np.ndarray, int, np.random.Generator], np.ndarray]]]:
    return [
        ("clean", lambda y, sr, rng: y.copy()),
        ("telephony", lambda y, sr, rng: apply_telephony(y, sr)),
        ("mulaw", lambda y, sr, rng: apply_mulaw(y, sr)),
        ("noise_20db", lambda y, sr, rng: add_white_noise(y, 20.0, rng)),
        ("noise_10db", lambda y, sr, rng: add_white_noise(y, 10.0, rng)),
        ("noise_5db", lambda y, sr, rng: add_white_noise(y, 5.0, rng)),
        ("telephony_noise_10db", lambda y, sr, rng: add_white_noise(apply_telephony(y, sr), 10.0, rng)),
    ]


def load_test_files(data_dir: Path) -> tuple[list[Path], np.ndarray]:
    files = sorted(f for f in data_dir.rglob("*.wav") if int(f.stem.split("-")[6]) >= 21)
    if not files:
        raise SystemExit(f"No test actor .wav files (actors >= 21) found under {data_dir}")
    labels = np.array(
        [EMOTIONS.index(RAVDESS_EMOTION[f.stem.split("-")[2]]) for f in files],
        dtype=np.int64,
    )
    return files, labels


def score(labels: np.ndarray, preds: list[int], clean: dict | None = None) -> dict:
    acc = float(accuracy_score(labels, preds))
    f1 = float(f1_score(labels, preds, average="macro"))
    entry = {
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
    }
    if clean is None:
        entry["accuracy_drop"] = 0.0
        entry["macro_f1_drop"] = 0.0
    else:
        entry["accuracy_drop"] = round(acc - clean["accuracy"], 4)
        entry["macro_f1_drop"] = round(f1 - clean["macro_f1"], 4)
    return entry


def write_corrupted_dir(
    files: list[Path],
    out_dir: Path,
    corrupt_fn: Callable[[np.ndarray, int, np.random.Generator], np.ndarray],
    seed: int,
) -> list[str]:
    rng = np.random.default_rng(seed)
    paths = []
    for f in files:
        y, sr = sf.read(str(f), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        corrupted = np.clip(corrupt_fn(y, sr, rng), -1.0, 1.0)
        out_path = out_dir / f.name
        sf.write(str(out_path), corrupted, sr, subtype="PCM_16")
        paths.append(str(out_path))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/ravdess"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    files, labels = load_test_files(args.data)
    with open(MODEL_PATH, "rb") as f:
        classical_model = pickle.load(f)
    cnn = load_cnn(CHECKPOINT_PATH)

    conditions = build_corruptions()
    results = {
        "seed": args.seed,
        "num_test_clips": len(files),
        "models": {
            "logistic_regression": {},
            "cnn_pytorch": {},
        },
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        for cond_name, corrupt_fn in conditions:
            cond_dir = tmp_root / cond_name
            cond_dir.mkdir(parents=True, exist_ok=True)
            wav_paths = write_corrupted_dir(files, cond_dir, corrupt_fn, args.seed)

            X = np.stack([extract_features(p) for p in wav_paths])
            lr_preds = classical_model.predict(X).tolist()
            lr_clean = results["models"]["logistic_regression"].get("clean")
            results["models"]["logistic_regression"][cond_name] = score(labels, lr_preds, lr_clean)

            specs = np.stack([waveform_to_logmel(load_waveform(p)) for p in wav_paths]).astype(np.float32)
            with torch.no_grad():
                cnn_preds = cnn(torch.from_numpy(specs)).argmax(dim=1).tolist()
            cnn_clean = results["models"]["cnn_pytorch"].get("clean")
            results["models"]["cnn_pytorch"][cond_name] = score(labels, cnn_preds, cnn_clean)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))

    header = f"{'condition':22s} | {'LR acc':>7s} {'LR F1':>7s} {'dF1':>7s} | {'CNN acc':>7s} {'CNN F1':>7s} {'dF1':>7s}"
    print(header)
    print("-" * len(header))
    for cond_name, _ in conditions:
        lr = results["models"]["logistic_regression"][cond_name]
        cn = results["models"]["cnn_pytorch"][cond_name]
        print(
            f"{cond_name:22s} | {lr['accuracy']:7.4f} {lr['macro_f1']:7.4f} {lr['macro_f1_drop']:+7.4f} | "
            f"{cn['accuracy']:7.4f} {cn['macro_f1']:7.4f} {cn['macro_f1_drop']:+7.4f}"
        )
    print(f"saved robustness results -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()

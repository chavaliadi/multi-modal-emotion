"""Frozen WavLM-base-plus embedding extraction + per-layer logistic regression probe.

Uses the exact same RAVDESS speaker-independent split and label mapping as
ml/train_voice.py (actors 1-16 train, 17-20 validation, 21-24 test).
Selects (layer, C) by validation macro-F1 only, refits on train+val, and
evaluates once on the untouched test actors.

Usage (from repo root):
    python -m ml.train_ssl --data data/ravdess
    python -m ml.train_ssl --data data/ravdess --robustness
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import librosa
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoFeatureExtractor, WavLMModel

from backend.services.voice_emotion import EMOTIONS
from ml.eval_robustness import (
    RESULTS_PATH as ROBUSTNESS_PATH,
    SEED as ROBUSTNESS_SEED,
    build_corruptions,
    load_test_files,
    score as robustness_score,
    write_corrupted_dir,
)
from ml.train_voice import RAVDESS_EMOTION

MODEL_NAME = "microsoft/wavlm-base-plus"
SAMPLE_RATE = 16000
MAX_DURATION_SEC = 6.0
MAX_SAMPLES = int(SAMPLE_RATE * MAX_DURATION_SEC)
C_GRID = [0.01, 0.1, 1.0]

CACHE_PATH = Path("ml/cache/wavlm_embeddings.npz")
RESULTS_PATH = Path("ml/results/ssl_metrics.json")


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_wav_16k(file_path: str | Path) -> np.ndarray:
    y, _ = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=True)
    if len(y) > MAX_SAMPLES:
        y = y[:MAX_SAMPLES]
    return y.astype(np.float32)


def extract_layer_embeddings(
    paths: list[str],
    extractor: AutoFeatureExtractor,
    model: WavLMModel,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Mean-pool every hidden state over time -> (n_clips, n_layers, 768)."""
    all_embs = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i, p in enumerate(paths, start=1):
            wav = load_wav_16k(p)
            inputs = extractor(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            input_values = inputs["input_values"].to(device)
            outputs = model(input_values, output_hidden_states=True)
            pooled = torch.stack([h.mean(dim=1).squeeze(0) for h in outputs.hidden_states], dim=0)
            all_embs.append(pooled.cpu().numpy().astype(np.float32))
            if i % 200 == 0 or i == len(paths):
                elapsed = time.perf_counter() - t0
                print(f"extracted {i}/{len(paths)} clips ({elapsed:.1f}s)")
    total_sec = time.perf_counter() - t0
    ms_per_clip = (total_sec / len(paths)) * 1000.0
    return np.stack(all_embs, axis=0), ms_per_clip


def load_or_extract(
    data_dir: Path,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float, str]:
    files = sorted(data_dir.rglob("*.wav"))
    if not files:
        raise SystemExit(f"No .wav files found under {data_dir}")

    file_names = [f.name for f in files]
    if CACHE_PATH.exists():
        cached = np.load(CACHE_PATH, allow_pickle=True)
        if list(cached["files"]) == file_names:
            return (
                cached["embeddings"],
                cached["y"],
                cached["actors"],
                int(cached["backbone_params"]),
                float(cached["extract_ms_per_clip"]),
                str(cached["device"]),
            )

    print(f"loading {MODEL_NAME} on {device}...")
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    model = WavLMModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    backbone_params = sum(p.numel() for p in model.parameters())
    print(f"backbone_params={backbone_params}")

    embeddings, ms_per_clip = extract_layer_embeddings(
        [str(f) for f in files], extractor, model, device
    )
    parts = [f.stem.split("-") for f in files]
    y = np.array([EMOTIONS.index(RAVDESS_EMOTION[p[2]]) for p in parts], dtype=np.int64)
    actors = np.array([int(p[6]) for p in parts], dtype=np.int64)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE_PATH,
        embeddings=embeddings,
        y=y,
        actors=actors,
        files=file_names,
        backbone_params=backbone_params,
        extract_ms_per_clip=ms_per_clip,
        device=str(device),
    )
    return embeddings, y, actors, backbone_params, ms_per_clip, str(device)


def make_probe(c_value: float):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_value, max_iter=3000),
    )


def evaluate_probe(model, X: np.ndarray, y: np.ndarray) -> dict:
    preds = model.predict(X)
    return {
        "accuracy": round(float(accuracy_score(y, preds)), 4),
        "macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
        "confusion_matrix": confusion_matrix(y, preds, labels=range(len(EMOTIONS))).tolist(),
    }


def run_robustness(
    data_dir: Path,
    final_probe,
    selected_layer: int,
    device: torch.device,
) -> None:
    files, labels = load_test_files(data_dir)
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    model = WavLMModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    conditions = build_corruptions()
    wavlm_rob = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        for cond_name, corrupt_fn in conditions:
            cond_dir = tmp_root / cond_name
            cond_dir.mkdir(parents=True, exist_ok=True)
            wav_paths = write_corrupted_dir(files, cond_dir, corrupt_fn, ROBUSTNESS_SEED)
            embs, ms = extract_layer_embeddings(wav_paths, extractor, model, device)
            preds = final_probe.predict(embs[:, selected_layer, :]).tolist()
            clean = wavlm_rob.get("clean")
            wavlm_rob[cond_name] = robustness_score(labels, preds, clean)
            print(
                f"wavlm {cond_name:22s} | acc={wavlm_rob[cond_name]['accuracy']:.4f} "
                f"f1={wavlm_rob[cond_name]['macro_f1']:.4f} "
                f"dF1={wavlm_rob[cond_name]['macro_f1_drop']:+.4f} ({ms:.1f} ms/clip)"
            )

    rob = json.loads(ROBUSTNESS_PATH.read_text()) if ROBUSTNESS_PATH.exists() else {"models": {}}
    rob["models"]["wavlm_base_plus"] = wavlm_rob
    ROBUSTNESS_PATH.write_text(json.dumps(rob, indent=2))
    print(f"updated robustness results -> {ROBUSTNESS_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/ravdess"))
    parser.add_argument("--robustness", action="store_true")
    args = parser.parse_args()

    device = select_device()
    embeddings, y, actors, backbone_params, ms_per_clip, extract_device = load_or_extract(
        args.data, device
    )
    train_mask = actors <= 16
    val_mask = (actors >= 17) & (actors <= 20)
    test_mask = actors >= 21
    n_clips, n_layers, hidden_dim = embeddings.shape
    print(
        f"embeddings={embeddings.shape} | device={extract_device} "
        f"({ms_per_clip:.1f} ms/clip) | backbone_params={backbone_params}"
    )

    per_layer_val = []
    best_key = None
    best_f1 = -1.0

    for layer in range(n_layers):
        X_tr = embeddings[train_mask, layer, :]
        X_va = embeddings[val_mask, layer, :]
        scores_by_c = {}
        layer_best_c = None
        layer_best_f1 = -1.0
        layer_best_acc = 0.0
        for c_val in C_GRID:
            probe = make_probe(c_val)
            probe.fit(X_tr, y[train_mask])
            preds = probe.predict(X_va)
            acc = float(accuracy_score(y[val_mask], preds))
            f1 = float(f1_score(y[val_mask], preds, average="macro"))
            scores_by_c[str(c_val)] = round(f1, 4)
            if f1 > layer_best_f1:
                layer_best_f1 = f1
                layer_best_acc = acc
                layer_best_c = c_val
        per_layer_val.append(
            {
                "layer": layer,
                "best_c": layer_best_c,
                "val_accuracy": round(layer_best_acc, 4),
                "val_macro_f1": round(layer_best_f1, 4),
                "macro_f1_by_c": scores_by_c,
            }
        )
        print(
            f"layer {layer:02d} | best C={layer_best_c:<4g} "
            f"val_acc={layer_best_acc:.4f} val_f1={layer_best_f1:.4f}"
        )
        if layer_best_f1 > best_f1:
            best_f1 = layer_best_f1
            best_key = (layer, layer_best_c)

    selected_layer, selected_c = best_key
    final_probe = make_probe(selected_c)
    final_probe.fit(embeddings[train_mask | val_mask, selected_layer, :], y[train_mask | val_mask])
    test_metrics = evaluate_probe(final_probe, embeddings[test_mask, selected_layer, :], y[test_mask])
    head_params = hidden_dim * len(EMOTIONS) + len(EMOTIONS)
    print(
        f"selected layer={selected_layer} C={selected_c} | "
        f"val macro-F1={best_f1:.4f} | "
        f"test acc={test_metrics['accuracy']:.4f} macro-F1={test_metrics['macro_f1']:.4f}"
    )

    report = {
        "model_name": MODEL_NAME,
        "labels": EMOTIONS,
        "device": extract_device,
        "extract_ms_per_clip": round(ms_per_clip, 2),
        "num_clips": n_clips,
        "num_layers": n_layers,
        "hidden_dim": hidden_dim,
        "backbone_params": backbone_params,
        "head_params": head_params,
        "c_grid": C_GRID,
        "per_layer_val": per_layer_val,
        "selected_layer": selected_layer,
        "selected_c": selected_c,
        "selected_val_macro_f1": round(best_f1, 4),
        "test": test_metrics,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2))
    print(f"saved metrics -> {RESULTS_PATH}")

    if args.robustness:
        run_robustness(args.data, final_probe, selected_layer, device)


if __name__ == "__main__":
    main()

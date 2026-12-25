"""Benchmark CPU single-clip latency and artifact size across voice models.

Measures 200 timed runs after 20 warmups for:
  (a) Classical voice pipeline (pkl) including librosa feature extraction
  (b) CNN in PyTorch (log-mel input tensor)
  (c) CNN in ONNX Runtime fp32 (log-mel input tensor)
  (d) CNN in ONNX Runtime dynamic int8 (log-mel input tensor)

Also evaluates fp32 and int8 ONNX test accuracy and macro-F1 on actors 21-24.

Usage (from repo root):
    python -m ml.benchmark --data data/ravdess
"""
import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import accuracy_score, f1_score

from backend.services.voice_emotion import extract_features
from ml.export_onnx import ONNX_PATH, load_cnn
from ml.train_cnn import CHECKPOINT_PATH, load_dataset, waveform_to_logmel
from ml.train_voice import MODEL_PATH as CLASSICAL_MODEL_PATH

INT8_ONNX_PATH = Path("ml/results/cnn_int8.onnx")
BENCHMARK_PATH = Path("ml/results/benchmark.json")

WARMUP_RUNS = 20
TIMED_RUNS = 200


def measure_latency_ms(fn: Callable[[], object], warmup: int = WARMUP_RUNS, runs: int = TIMED_RUNS) -> dict:
    for _ in range(warmup):
        fn()
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "median_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def eval_onnx(session: ort.InferenceSession, specs: np.ndarray, labels: np.ndarray) -> dict:
    logits = session.run(None, {"log_mel": specs})[0]
    preds = logits.argmax(axis=1)
    return {
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
    }


def file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/ravdess"))
    parser.add_argument("--warmup", type=int, default=WARMUP_RUNS)
    parser.add_argument("--runs", type=int, default=TIMED_RUNS)
    args = parser.parse_args()

    test_files = sorted(f for f in args.data.rglob("*.wav") if int(f.stem.split("-")[6]) >= 21)
    if not test_files:
        raise SystemExit(f"No test actor .wav files found under {args.data}")
    sample_wav = str(test_files[0])

    waveforms, y, actors = load_dataset(args.data)
    test_mask = actors >= 21
    test_specs = np.stack([waveform_to_logmel(w) for w in waveforms[test_mask]]).astype(np.float32)
    test_labels = y[test_mask]
    single_spec_np = test_specs[:1]
    single_spec_pt = torch.from_numpy(single_spec_np)

    # (a) Classical pipeline (pkl) including librosa feature extraction
    with open(CLASSICAL_MODEL_PATH, "rb") as f:
        classical_model = pickle.load(f)

    def run_classical():
        feat = extract_features(sample_wav).reshape(1, -1)
        return classical_model.predict_proba(feat)

    # (b) CNN in PyTorch (CPU)
    cnn = load_cnn(CHECKPOINT_PATH)

    def run_pytorch():
        with torch.no_grad():
            return cnn(single_spec_pt)

    # (c) CNN in ONNX Runtime (fp32, CPU)
    ort_opts = ort.SessionOptions()
    fp32_sess = ort.InferenceSession(
        str(ONNX_PATH), sess_options=ort_opts, providers=["CPUExecutionProvider"]
    )
    fp32_eval = eval_onnx(fp32_sess, test_specs, test_labels)

    def run_onnx_fp32():
        return fp32_sess.run(None, {"log_mel": single_spec_np})

    # (d) CNN in ONNX Runtime (dynamic int8, CPU)
    quantize_dynamic(
        model_input=str(ONNX_PATH),
        model_output=str(INT8_ONNX_PATH),
        weight_type=QuantType.QInt8,
    )
    int8_sess = ort.InferenceSession(
        str(INT8_ONNX_PATH), sess_options=ort_opts, providers=["CPUExecutionProvider"]
    )
    int8_eval = eval_onnx(int8_sess, test_specs, test_labels)

    def run_onnx_int8():
        return int8_sess.run(None, {"log_mel": single_spec_np})

    report = {
        "device": "cpu",
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "warmup_runs": args.warmup,
        "timed_runs": args.runs,
        "sample_clip": test_files[0].name,
        "models": {
            "classical_pkl_with_librosa": {
                "path": str(CLASSICAL_MODEL_PATH),
                "size_mb": file_size_mb(CLASSICAL_MODEL_PATH),
                "includes_preprocessing": True,
                **measure_latency_ms(run_classical, args.warmup, args.runs),
            },
            "cnn_pytorch_fp32": {
                "path": str(CHECKPOINT_PATH),
                "size_mb": file_size_mb(CHECKPOINT_PATH),
                "includes_preprocessing": False,
                **measure_latency_ms(run_pytorch, args.warmup, args.runs),
            },
            "cnn_onnx_fp32": {
                "path": str(ONNX_PATH),
                "size_mb": file_size_mb(ONNX_PATH),
                "includes_preprocessing": False,
                **measure_latency_ms(run_onnx_fp32, args.warmup, args.runs),
                "test": fp32_eval,
            },
            "cnn_onnx_int8": {
                "path": str(INT8_ONNX_PATH),
                "size_mb": file_size_mb(INT8_ONNX_PATH),
                "includes_preprocessing": False,
                **measure_latency_ms(run_onnx_int8, args.warmup, args.runs),
                "test": int8_eval,
            },
        },
    }

    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARK_PATH.write_text(json.dumps(report, indent=2))

    for name, info in report["models"].items():
        extra = ""
        if "test" in info:
            extra = f" | test acc={info['test']['accuracy']:.4f} f1={info['test']['macro_f1']:.4f}"
        print(
            f"{name:28s} size={info['size_mb']:.4f} MB | "
            f"median={info['median_ms']:.3f} ms p95={info['p95_ms']:.3f} ms{extra}"
        )
    print(f"saved benchmark -> {BENCHMARK_PATH}")


if __name__ == "__main__":
    main()

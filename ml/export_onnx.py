"""Export the trained PyTorch CNN to ONNX and verify numerical parity.

Usage (from repo root):
    python -m ml.export_onnx --data data/ravdess
"""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from ml.train_cnn import (
    CHECKPOINT_PATH,
    EMOTIONS,
    SmallAudioCNN,
    load_dataset,
    waveform_to_logmel,
)

ONNX_PATH = Path("ml/results/cnn.onnx")
ATOL = 1e-4


def load_cnn(checkpoint_path: Path = CHECKPOINT_PATH) -> SmallAudioCNN:
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint missing: {checkpoint_path}. Run: python -m ml.train_cnn --data data/ravdess"
        )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = SmallAudioCNN(num_classes=len(ckpt.get("labels", EMOTIONS)), dropout=0.3)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def export_and_verify(data_dir: Path, batch_size: int = 8) -> float:
    model = load_cnn(CHECKPOINT_PATH)
    waveforms, _, actors = load_dataset(data_dir)
    test_waves = waveforms[actors >= 21][:batch_size]
    if len(test_waves) == 0:
        raise SystemExit(f"No test actor clips (actors >= 21) found under {data_dir}")

    batch = np.stack([waveform_to_logmel(w) for w in test_waves]).astype(np.float32)
    dummy = torch.from_numpy(batch[:1])

    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(ONNX_PATH),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["log_mel"],
        output_names=["logits"],
        dynamic_axes={"log_mel": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )

    with torch.no_grad():
        torch_out = model(torch.from_numpy(batch)).numpy()

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"log_mel": batch})[0]

    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    print(f"exported -> {ONNX_PATH} ({ONNX_PATH.stat().st_size / (1024 * 1024):.3f} MB)")
    print(f"parity check on {len(test_waves)} test clips: max_abs_diff={max_diff:.2e} (tol={ATOL:.0e})")

    if max_diff > ATOL:
        raise RuntimeError(
            f"ONNX parity check failed: max_abs_diff={max_diff:.2e} exceeds {ATOL:.0e}"
        )
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/ravdess"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    export_and_verify(args.data, batch_size=args.batch_size)


if __name__ == "__main__":
    main()

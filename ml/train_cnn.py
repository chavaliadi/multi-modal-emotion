"""Train and evaluate a small log-mel CNN on RAVDESS (speech, 24 actors).

Uses the same speaker-independent split and label mapping as ml/train_voice.py:
actors 1-16 train, 17-20 validation, 21-24 test. Early stopping selects the
checkpoint with the best validation macro-F1; test is evaluated once at the end.

Usage (from repo root):
    python -m ml.train_cnn --data data/ravdess
"""
import argparse
import json
import random
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

from backend.services.voice_emotion import EMOTIONS
from ml.train_voice import RAVDESS_EMOTION

SEED = 42
SAMPLE_RATE = 16000
DURATION_SEC = 3.0
NUM_SAMPLES = int(SAMPLE_RATE * DURATION_SEC)
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 64

CACHE_PATH = Path("ml/cache/ravdess_wav16k.npz")
CHECKPOINT_PATH = Path("ml/results/cnn.pt")
RESULTS_PATH = Path("ml/results/cnn_metrics.json")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_waveform(file_path: str | Path) -> np.ndarray:
    """Load audio as 16 kHz mono, peak-normalised, cropped/padded to 3 s."""
    y, _ = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=True)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.0:
        y = y / peak
    if len(y) > NUM_SAMPLES:
        start = (len(y) - NUM_SAMPLES) // 2
        y = y[start : start + NUM_SAMPLES]
    elif len(y) < NUM_SAMPLES:
        y = np.pad(y, (0, NUM_SAMPLES - len(y)))
    return y.astype(np.float32)


def load_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(data_dir.rglob("*.wav"))
    if not files:
        raise SystemExit(f"No .wav files found under {data_dir}")

    if CACHE_PATH.exists():
        cached = np.load(CACHE_PATH, allow_pickle=True)
        if list(cached["files"]) == [f.name for f in files]:
            return cached["waveforms"], cached["y"], cached["actors"]

    waveforms = np.stack([load_waveform(f) for f in files])
    parts = [f.stem.split("-") for f in files]
    y = np.array([EMOTIONS.index(RAVDESS_EMOTION[p[2]]) for p in parts], dtype=np.int64)
    actors = np.array([int(p[6]) for p in parts], dtype=np.int64)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE_PATH, waveforms=waveforms, y=y, actors=actors, files=[f.name for f in files])
    return waveforms, y, actors


def waveform_to_logmel(wave: np.ndarray) -> np.ndarray:
    """Compute per-sample standardised log-mel spectrogram (1, N_MELS, T)."""
    mel = librosa.feature.melspectrogram(
        y=wave,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
    log_mel = np.log(mel + 1e-6).astype(np.float32)
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
    return log_mel[np.newaxis, :, :]


def spec_augment(spec: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply SpecAugment-style frequency and time masking in place on a copy."""
    out = spec.copy()
    _, n_mels, n_frames = out.shape
    f_width = int(rng.integers(1, 9))
    f_start = int(rng.integers(0, n_mels - f_width + 1))
    out[:, f_start : f_start + f_width, :] = 0.0

    t_width = int(rng.integers(1, 25))
    t_start = int(rng.integers(0, n_frames - t_width + 1))
    out[:, :, t_start : t_start + t_width] = 0.0
    return out


class RavdessLogMelDataset(Dataset):
    def __init__(self, waveforms: np.ndarray, labels: np.ndarray, augment: bool, seed: int):
        self.waveforms = waveforms
        self.labels = labels
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.specs = None if augment else np.stack([waveform_to_logmel(w) for w in waveforms])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self.augment:
            wave = self.waveforms[idx].copy()
            wave *= float(self.rng.uniform(0.7, 1.3))
            noise_std = float(self.rng.uniform(0.0, 0.005))
            wave += self.rng.normal(0.0, noise_std, size=wave.shape).astype(np.float32)
            spec = waveform_to_logmel(wave)
            if self.rng.random() < 0.8:
                spec = spec_augment(spec, self.rng)
        else:
            spec = self.specs[idx]
        return torch.from_numpy(spec), int(self.labels[idx])


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class SmallAudioCNN(nn.Module):
    def __init__(self, num_classes: int = len(EMOTIONS), dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(1, 16),
            _conv_block(16, 32),
            _conv_block(32, 64),
            _conv_block(64, 64),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(self.dropout(x))


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(y.tolist())
    return {
        "accuracy": round(float(accuracy_score(targets, preds)), 4),
        "macro_f1": round(float(f1_score(targets, preds, average="macro")), 4),
        "confusion_matrix": confusion_matrix(
            targets, preds, labels=range(len(EMOTIONS))
        ).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Folder with RAVDESS Actor_XX/*.wav")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    waveforms, y, actors = load_dataset(args.data)
    train_mask = actors <= 16
    val_mask = (actors >= 17) & (actors <= 20)
    test_mask = actors >= 21
    print(
        f"device={device} | clips: train={train_mask.sum()} "
        f"val={val_mask.sum()} test={test_mask.sum()}"
    )

    train_ds = RavdessLogMelDataset(waveforms[train_mask], y[train_mask], augment=True, seed=args.seed)
    val_ds = RavdessLogMelDataset(waveforms[val_mask], y[val_mask], augment=False, seed=args.seed)
    test_ds = RavdessLogMelDataset(waveforms[test_mask], y[test_mask], augment=False, seed=args.seed)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = SmallAudioCNN(num_classes=len(EMOTIONS), dropout=0.3).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"model params={param_count}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    epochs_no_improve = 0
    epochs_run = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y_batch)

        val_metrics = evaluate(model, val_loader, device)
        train_loss = total_loss / len(train_ds)
        epochs_run = epoch
        print(
            f"epoch {epoch:02d}/{args.epochs} | loss={train_loss:.4f} "
            f"val_acc={val_metrics['accuracy']:.3f} val_f1={val_metrics['macro_f1']:.3f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"early stopping at epoch {epoch} (best={best_epoch})")
                break

    model.load_state_dict(best_state)
    best_val_metrics = evaluate(model, val_loader, device)
    test_metrics = evaluate(model, test_loader, device)
    print(
        f"best_epoch={best_epoch} | val macro-F1={best_val_metrics['macro_f1']:.3f} | "
        f"test acc={test_metrics['accuracy']:.3f} macro-F1={test_metrics['macro_f1']:.3f}"
    )

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "labels": EMOTIONS,
            "sample_rate": SAMPLE_RATE,
            "num_samples": NUM_SAMPLES,
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "n_mels": N_MELS,
            "param_count": param_count,
            "best_epoch": best_epoch,
            "seed": args.seed,
        },
        CHECKPOINT_PATH,
    )

    report = {
        "labels": EMOTIONS,
        "torch": torch.__version__,
        "seed": args.seed,
        "param_count": param_count,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "val": best_val_metrics,
        "test": test_metrics,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2))
    print(f"saved checkpoint -> {CHECKPOINT_PATH}, metrics -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()

"""Train and evaluate the voice emotion model on RAVDESS (speech, 24 actors).

Speaker-independent split: actors 1-16 train, 17-20 validation, 21-24 test.
Model selection uses validation macro-F1 only; test is reported once at the end.

Usage (from repo root):
    python -m ml.train_voice --data data/ravdess
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import sklearn
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from backend.services.voice_emotion import EMOTIONS, extract_features

MODEL_PATH = Path("backend/services/voice_svm_model.pkl")
CACHE_PATH = Path("ml/cache/ravdess_features.npz")
RESULTS_PATH = Path("ml/results/voice_metrics.json")

# RAVDESS filename: modality-channel-emotion-intensity-statement-repetition-actor.wav
RAVDESS_EMOTION = {
    "01": "neutral", "02": "neutral",  # calm is folded into neutral
    "03": "happy", "04": "sad", "05": "angry",
    "06": "fear", "07": "disgust", "08": "surprise",
}


def load_dataset(data_dir: Path):
    files = sorted(data_dir.rglob("*.wav"))
    if not files:
        raise SystemExit(f"No .wav files found under {data_dir}")

    if CACHE_PATH.exists():
        cached = np.load(CACHE_PATH, allow_pickle=True)
        if list(cached["files"]) == [f.name for f in files]:
            return cached["X"], cached["y"], cached["actors"]

    X = np.stack(Parallel(n_jobs=-1)(delayed(extract_features)(str(f)) for f in files))
    parts = [f.stem.split("-") for f in files]
    y = np.array([EMOTIONS.index(RAVDESS_EMOTION[p[2]]) for p in parts])
    actors = np.array([int(p[6]) for p in parts])

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE_PATH, X=X, y=y, actors=actors, files=[f.name for f in files])
    return X, y, actors


def evaluate(model, X, y):
    pred = model.predict(X)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "confusion_matrix": confusion_matrix(y, pred, labels=range(len(EMOTIONS))).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Folder with RAVDESS Actor_XX/*.wav")
    args = parser.parse_args()

    X, y, actors = load_dataset(args.data)
    train, val, test = actors <= 16, (actors >= 17) & (actors <= 20), actors >= 21
    print(f"clips: train={train.sum()} val={val.sum()} test={test.sum()}")

    candidates = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, C=0.5)),
        "svm_rbf": make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(SVC(kernel="rbf", C=10, gamma="scale"), cv=3)),
    }

    report = {"labels": EMOTIONS, "sklearn": sklearn.__version__, "models": {}}
    for name, model in candidates.items():
        model.fit(X[train], y[train])
        report["models"][name] = {"val": evaluate(model, X[val], y[val])}
        print(f"{name:22s} val macro-F1 = {report['models'][name]['val']['macro_f1']:.3f}")

    best = max(
        (n for n in candidates if n != "majority_baseline"),
        key=lambda n: report["models"][n]["val"]["macro_f1"],
    )

    # Final model: refit on train+val, then evaluate on the untouched test actors.
    final = clone(candidates[best]).fit(X[train | val], y[train | val])
    report["selected"] = best
    report["test"] = evaluate(final, X[test], y[test])
    report["test_majority_baseline"] = evaluate(candidates["majority_baseline"], X[test], y[test])
    print(f"selected={best} | test acc={report['test']['accuracy']:.3f} "
          f"macro-F1={report['test']['macro_f1']:.3f} "
          f"(majority baseline acc={report['test_majority_baseline']['accuracy']:.3f})")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2))
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(final, f)
    print(f"saved model -> {MODEL_PATH}, metrics -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()

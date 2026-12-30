"""
Load the ML training data (data/train/train_*.csv) into numpy arrays.

numpy arrays are like Python lists of numbers, but fast and with a "shape":
an array of shape (N, 21, 3) is N frames x 21 landmarks x (x, y, z).
scikit-learn wants its input as arrays: one row per example, one column per feature.

What comes out of load_training_data():
    landmarks  shape (N, 21, 3)  one hand per row, exactly as MediaPipe gave it
    labels     shape (N,)        the true label of each frame, e.g. "FIST"
    sessions   shape (N,)        which recording session it came from, e.g. "s2"

Frames with no hand are skipped: there is nothing for a classifier to look at.
(In the live app "no hand" is handled before classification anyway.)

The session column matters for validation: neighbouring frames are almost
identical, so we must never train on part of a session and validate on the
rest of it. See train.py.

SAFETY: the fixed test set (data/test/) must never be used for training,
feature choices or tuning, so this loader refuses to read from it.
"""

import csv
from pathlib import Path

import numpy as np

TRAIN_DIR = Path("data/train")
TEST_DIR = Path("data/test")

# The five classes the ML model learns. Order is used for printing reports.
LABELS = ["OPEN_PALM", "INDEX_POINT", "FIST", "THUMBS_UP", "NONE"]

NUM_LANDMARKS = 21


def session_name(path: Path) -> str:
    """'data/train/train_s2.csv' -> 's2'."""
    return path.stem.removeprefix("train_")


def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read one recorder CSV, keeping only frames where a hand was found.

    Returns (landmarks of shape (n, 21, 3), labels of shape (n,)).
    """
    rows_landmarks = []
    rows_labels = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["hand_present"] != "1":
                continue  # no hand in this frame: nothing to learn from
            points = [
                [float(row[f"x{i}"]), float(row[f"y{i}"]), float(row[f"z{i}"])] for i in range(NUM_LANDMARKS)
            ]
            rows_landmarks.append(points)
            rows_labels.append(row["true_label"])
    landmarks = np.array(rows_landmarks, dtype=float).reshape(-1, NUM_LANDMARKS, 3)
    return landmarks, np.array(rows_labels, dtype=str)


def load_training_data(train_dir: Path = TRAIN_DIR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load every train_*.csv in train_dir and stack them together.

    Returns (landmarks (N, 21, 3), labels (N,), sessions (N,)).
    """
    train_dir = Path(train_dir)
    if train_dir.resolve() == TEST_DIR.resolve() or TEST_DIR.resolve() in train_dir.resolve().parents:
        raise ValueError("Refusing to train on the fixed test set (data/test/).")

    paths = sorted(train_dir.glob("train_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No train_*.csv files found in {train_dir}")

    all_landmarks, all_labels, all_sessions = [], [], []
    for path in paths:
        landmarks, labels = load_csv(path)
        all_landmarks.append(landmarks)
        all_labels.append(labels)
        all_sessions.append(np.full(len(labels), session_name(path)))  # same session name on every row

    # np.concatenate glues the per-file arrays end to end into one big array.
    return np.concatenate(all_landmarks), np.concatenate(all_labels), np.concatenate(all_sessions)


def landmarks_to_array(landmarks: list) -> np.ndarray:
    """Turn 21 landmark objects (anything with .x .y .z, e.g. MediaPipe's or
    replay's Landmark) into a (21, 3) array, the same format as the training data.
    Used to classify live frames and test-set frames with the ML model."""
    return np.array([[p.x, p.y, p.z] for p in landmarks], dtype=float)


if __name__ == "__main__":
    # Quick look at what's in data/train:   python -m ml.data
    landmarks, labels, sessions = load_training_data()
    print(f"Loaded {len(labels)} hand frames, landmarks array shape {landmarks.shape}")
    for session in sorted(set(sessions)):
        in_session = labels[sessions == session]  # a "mask": keeps only rows where the condition is True
        counts = ", ".join(f"{label} {np.sum(in_session == label)}" for label in LABELS)
        print(f"  {session}: {len(in_session)} frames  ({counts})")

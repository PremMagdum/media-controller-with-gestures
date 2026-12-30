"""
Train the ML gesture classifier and estimate how well it works on NEW conditions.

Run from the project root:   python -m ml.train

Plan:
  1. Load data/train/ and turn every frame into 63 features (features.py).
  2. VALIDATION, "leave one session out": for each session (s1, s2, s3),
     train on the other two and test on it. Three scores, one per session.
     Why not a random split of all frames? Neighbouring frames are nearly
     identical (30 per second), so a random split puts near-copies on both
     sides and the score looks great while telling us nothing. It's like
     marking an exam using questions the student has already seen answered.
     Holding out a whole session (different light, position, distance) asks
     the real question: does it work in conditions it hasn't seen?
  3. Any tuning (e.g. number of trees) is judged on these validation scores
     ONLY. The fixed test set (data/test/) is not touched here at all.
  4. Train one final model on ALL three sessions and save it with joblib.

Jargon:
  RandomForest  many small decision trees (flowchart-style "is this number
                bigger than that?" rules), each trained on a random slice of
                the data; they vote. Like asking 100 people and taking the
                majority: individual mistakes cancel out.
  fit(X, y)     train: X = features (one row per frame), y = the true labels.
  predict(X)    give back a predicted label for each row.
"""

from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from ml.augment import augment
from ml.data import LABELS, load_training_data
from ml.features import features_for_all
from ml.predict import MODEL_PATH



class FoldResult(NamedTuple):
    """The result of one validation round ("fold")."""

    held_out: str  # the session that was NOT trained on, e.g. "s3"
    y_true: np.ndarray  # its true labels
    y_pred: np.ndarray  # what the model predicted for it


def make_model() -> RandomForestClassifier:
    """A fresh, untrained model. Change the settings here if you tune.

    n_estimators = number of trees. random_state fixes the randomness, so
    running the script twice gives the same numbers (repeatable results).
    """
    return RandomForestClassifier(n_estimators=100, random_state=0)


def leave_one_session_out(landmarks: np.ndarray, y: np.ndarray, sessions: np.ndarray,
                          rng: np.random.Generator) -> list[FoldResult]:
    """Train on all sessions but one, predict the held-out one; repeat for each.

    Args:
        landmarks: hand landmarks, shape (N, 21, 3).
        y: true labels, shape (N,).
        sessions: session name of each row, shape (N,), e.g. "s1".
        rng: random number generator.

    Returns:
        One FoldResult per session.
    """
    results = []
    for held_out in sorted(set(sessions)):
        mask_held_out = sessions == held_out
        mask_train = ~mask_held_out

        # Training part: augment it, THEN make features
        train_landmarks, train_labels = augment(landmarks[mask_train], y[mask_train], rng)
        X_train = features_for_all(train_landmarks)

        # Held-out part: real frames only, never augmented
        X_val = features_for_all(landmarks[mask_held_out])

        model = make_model()
        model.fit(X_train, train_labels)
        y_pred = model.predict(X_val)
        results.append(FoldResult(held_out=held_out, y_true=y[mask_held_out], y_pred=y_pred))

    return results


def train_final_model(X: np.ndarray, y: np.ndarray) -> RandomForestClassifier:
    """Train one model on ALL the training data (the one we save and use)."""
    model = make_model()
    model.fit(X, y)
    return model


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def print_fold(result: FoldResult, title: str = "Held out") -> None:
    """Accuracy overall and per label, plus a confusion matrix, for one fold.

    Confusion matrix: rows = the TRUE label, columns = what the model SAID.
    The diagonal is the correct answers; anything off the diagonal is a mix-up,
    e.g. row FIST, column THUMBS_UP = fists the model called thumbs-up.
    """
    overall = np.mean(result.y_true == result.y_pred)
    print(f"\n{title} {result.held_out}: {len(result.y_true)} frames, accuracy {overall:.1%}")
    for label in LABELS:
        mask = result.y_true == label
        if mask.any():
            print(f"  {label:12s} {np.mean(result.y_pred[mask] == label):6.1%}  ({mask.sum()} frames)")

    matrix = confusion_matrix(result.y_true, result.y_pred, labels=LABELS)
    short = [label[:6] for label in LABELS]
    print("  confusion (rows = true, columns = predicted):")
    print("  " + " " * 12 + "".join(f"{s:>8s}" for s in short))
    for label, row in zip(LABELS, matrix):
        print(f"  {label:12s}" + "".join(f"{n:8d}" for n in row))


def main() -> None:
    landmarks, y, sessions = load_training_data()
    rng = np.random.default_rng(0)   # fixed seed, so every run gives the same numbers
    print(f"Training data: {landmarks.shape[0]} frames, sessions {sorted(str(s) for s in set(sessions))}")

    results = leave_one_session_out(landmarks, y, sessions, rng)
    for result in results:
        print_fold(result)
    mean_accuracy = np.mean([np.mean(r.y_true == r.y_pred) for r in results])
    print(f"\nMean leave-one-session-out accuracy: {mean_accuracy:.1%}")

    # Final model: augment ALL the data, then make features, then train.
    all_landmarks, all_labels = augment(landmarks, y, rng)
    print(f"Final model: {all_landmarks.shape[0]} frames after augmentation")
    model = train_final_model(features_for_all(all_landmarks), all_labels)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)  # joblib saves the trained model to a file, to load later
    print(f"Saved final model (trained on all sessions) to {MODEL_PATH}")


if __name__ == "__main__":
    main()

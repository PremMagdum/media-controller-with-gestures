"""
Score the saved ML model on the VALIDATION clips (data/val/val_*.csv).

This is the yardstick for fixes to the model (augmentation, new features):
    1. score the current model             -> the "before"
    2. change train.py / features.py, run  python -m ml.train
    3. score again                         -> the "after"
Pick fixes on THESE numbers, never on data/test/ (the fixed test set).

Run from the project root:   python -m ml.evaluate
"""

from pathlib import Path

import numpy as np

from ml.data import load_csv
from ml.predict import MODEL_PATH, MLClassifier
from ml.train import FoldResult, print_fold

VAL_DIR = Path("data/val")


def main() -> None:
    classifier = MLClassifier()
    print(f"Model: {MODEL_PATH}")
    paths = sorted(VAL_DIR.glob("val_*.csv"))
    if not paths:
        print(f"No val_*.csv files in {VAL_DIR}")
        return

    summary = []
    for path in paths:
        landmarks, labels = load_csv(path)  # hand frames only
        predictions = np.array(classifier.classify_many(landmarks))
        print_fold(FoldResult(held_out=path.stem, y_true=labels, y_pred=predictions), title="Clip")
        summary.append((path.stem, np.mean(predictions == labels)))

    print("\nSummary (accuracy on hand frames):")
    for name, accuracy in summary:
        print(f"  {name:18s} {accuracy:6.1%}")
    print(f"  {'mean':18s} {np.mean([a for _, a in summary]):6.1%}")


if __name__ == "__main__":
    main()

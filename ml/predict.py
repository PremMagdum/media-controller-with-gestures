"""
Use the trained model: landmarks in, gesture label out.

The model file comes from `python -m ml.train` (models/gesture_rf.joblib).
It gives the same kind of answer as controller.gestures.classify_gesture(),
plus "THUMBS_UP", so the rest of the pipeline (state machine, actions) can
use either classifier without changing.

    classifier = MLClassifier()
    classifier.classify(landmarks)            # one live frame (MediaPipe landmarks)
    classifier.classify_many(landmark_array)  # many frames at once (replay), much faster
"""

from pathlib import Path

import joblib
import numpy as np

from ml.data import landmarks_to_array
from ml.features import features_for_all, landmarks_to_features

MODEL_PATH = Path("models/gesture_rf.joblib")


class MLClassifier:
    """Wraps the saved RandomForest so it can be called like the rules."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} not found: train it first with  python -m ml.train")
        self.model = joblib.load(model_path)

    def classify(self, landmarks: list) -> str:
        """One hand (21 objects with .x .y .z) -> a label such as "THUMBS_UP"."""
        features = landmarks_to_features(landmarks_to_array(landmarks))
        # predict() expects a table (many rows), so wrap the one row in a list.
        return str(self.model.predict([features])[0])

    def classify_many(self, landmarks: np.ndarray) -> list[str]:
        """(N, 21, 3) array -> N labels. One predict() call for all of them,
        far faster than N separate calls."""
        if len(landmarks) == 0:
            return []
        return [str(label) for label in self.model.predict(features_for_all(landmarks))]

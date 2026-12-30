"""
Features: turn one hand's 21 landmarks into 63 numbers for the classifier.

Why not feed the raw x, y, z straight in?
Raw coordinates say WHERE the hand is in the image and HOW BIG it looks,
not just what SHAPE it makes. A fist at the left of the frame and a fist at
the right would look like completely different numbers, so the model would
have to learn every gesture at every position and distance. Instead we make
the numbers describe only the shape:

    1. Position-independent: measure every landmark relative to the wrist
       (landmark 0), so the wrist is always at (0, 0, 0).
       Analogy: giving directions "from the front door" instead of in GPS
       coordinates. The house can be anywhere; the directions stay the same.

    2. Size-independent: divide by a measure of hand size, so a hand close to
       the camera (big) and far away (small) give the same numbers.
       Analogy: measuring a drawing in "hand-lengths" instead of centimetres.

Input:  a numpy array of shape (21, 3), rows = landmarks, columns = x, y, z.
Output: a numpy array of shape (63,): the 21 relative points, flattened.

Tests:   pytest -v tests/test_features.py
"""

import numpy as np

WRIST = 0
MIDDLE_MCP = 9  # base knuckle of the middle finger


def landmarks_to_features(landmarks: np.ndarray) -> np.ndarray:
    """Turn (21, 3) landmarks into 63 position- and size-independent features.

    Args:
        landmarks: shape (21, 3), one row per landmark: x, y, z.

    Returns:
        Shape (63,). Landmark 0 (the wrist) comes out as 0, 0, 0.
    """

    relative = landmarks - landmarks[WRIST]

    size = np.linalg.norm(relative[MIDDLE_MCP])

    features = relative / size if size > 0 else relative
    return features.flatten()

def features_for_all(landmarks: np.ndarray) -> np.ndarray:
    """Apply landmarks_to_features() to every frame.

    (N, 21, 3) -> (N, 63): the table scikit-learn trains on, one row per frame.
    """
    return np.array([landmarks_to_features(hand) for hand in landmarks])

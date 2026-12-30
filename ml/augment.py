"""
Data augmentation: make extra, slightly different copies of the training frames.

The problem it fixes (see results.md, "ML vs rules" and "Validation set"):
every training hand was a right palm, upright. Shown a mirrored hand (left hand,
or back of the hand) or a tilted one, the model fails, because it never saw one.
Instead of recording every orientation, we GENERATE them from what we have:

    mirror   flip left <-> right: a right palm becomes what a left palm looks like.
    rotate   turn the whole hand around the wrist by a small angle, like a steering wheel.

The label doesn't change: a mirrored or tilted fist is still a fist.
Analogy: learning to recognise a friend's face from photos, then also studying
the same photos flipped and slightly turned. No new photos needed.

IMPORTANT, in train.py: augment only the TRAINING rows of each fold, never the
held-out session (otherwise its near-copies would be on both sides of the split).

Input landmarks are raw MediaPipe values, shape (21, 3): x and y are 0-1 across
the 640x480 image, z is depth.

Tests:   pytest -v tests/test_augment.py
"""

import numpy as np

WRIST = 0
ASPECT = 640 / 480  # image width / height: x units are wider than y units
# Max rotation per label. Fix 1 (chosen): +-30 for every label. Fix 2 tried 60 for the
# other labels plus rotated mirror copies; not chosen (results.md, "Fix 2 result").
THUMB_MAX_ANGLE = 30  # past ~45 a thumbs-up becomes a sideways thumb (not THUMBS_UP)
OTHER_MAX_ANGLE = 30  # fix 1 value (fix 2 used 60)


def mirror(landmarks: np.ndarray) -> np.ndarray:
    """Flip a hand left <-> right, as if seen in a mirror. Returns a NEW (21, 3) array.

    Only x changes (y = up/down and z = depth are the same in a mirror).
    """
    flipped = landmarks.copy()
    flipped[:, 0] = 1 - flipped[:, 0]  # flip x across the middle of the image
    return flipped


def rotate(landmarks: np.ndarray, degrees: float) -> np.ndarray:
    """Turn the hand around the wrist by `degrees` in the image plane. Returns a NEW array.

    z (depth) is unchanged; x and y rotate around the wrist.
    """
    relative = landmarks - landmarks[WRIST]  # wrist is the origin
    relative[:, 0] *= ASPECT  # make x and y the same unit before rotating
    rotated = relative.copy()
    theta = np.radians(degrees)
    rotated[:, 0] = relative[:, 0] * np.cos(theta) - relative[:, 1] * np.sin(theta)
    rotated[:, 1] = relative[:, 0] * np.sin(theta) + relative[:, 1] * np.cos(theta)
    rotated[:, 0] /= ASPECT  # change back to original units
    rotated += landmarks[WRIST]
    return rotated


def max_angle(label: str) -> float:
    """Return the maximum rotation angle for a given label."""
    if label == "THUMBS_UP":
        return THUMB_MAX_ANGLE
    else:
        return OTHER_MAX_ANGLE


def augment(
    landmarks: np.ndarray, labels: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return the original frames PLUS augmented copies, with matching labels.

    Args:
        landmarks: (N, 21, 3) training frames.
        labels: (N,) their labels.
        rng: random number generator, e.g. np.random.default_rng(0), so results repeat.

    Returns:
        (M, 21, 3) landmarks and (M,) labels, with M > N.
    """

    mirrored = np.array([mirror(hand) for hand in landmarks])

    rotated = np.array([rotate(hand, rng.uniform(-max_angle(label), max_angle(label)))
                         for hand, label in zip(landmarks, labels)])

    # Fix 1: three groups (original, mirrored, rotated). Fix 2 added a fourth,
    # mirrored + rotated (results.md).
    augmented_landmarks = np.concatenate([landmarks, mirrored, rotated])
    augmented_labels = np.concatenate([labels, labels, labels])

    return augmented_landmarks, augmented_labels

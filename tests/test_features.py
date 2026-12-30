"""
Tests for ml/features.py: landmarks_to_features().

They describe what "position- and size-independent" means in code:
moving the hand or making it bigger must not change the features.

Run from the project root:   pytest -v tests/test_features.py
"""

import numpy as np
import pytest

from ml.features import landmarks_to_features

# A made-up but hand-shaped set of landmarks (21 rows of x, y, z), fixed by a
# seed so every run uses the same numbers.
RNG = np.random.default_rng(seed=0)
HAND = np.column_stack([RNG.uniform(0.3, 0.7, 21), RNG.uniform(0.3, 0.7, 21), RNG.uniform(-0.05, 0.05, 21)])


def test_shape_is_63():
    assert landmarks_to_features(HAND).shape == (63,)


def test_wrist_is_at_zero():
    assert landmarks_to_features(HAND)[:3] == pytest.approx([0.0, 0.0, 0.0])


def test_moving_the_hand_changes_nothing():
    moved = HAND + np.array([0.2, -0.1, 0.03])  # same hand shape, elsewhere in the frame
    assert landmarks_to_features(moved) == pytest.approx(landmarks_to_features(HAND))


def test_bigger_hand_changes_nothing():
    wrist = HAND[0]
    bigger = wrist + (HAND - wrist) * 1.8  # same shape, 1.8x bigger (closer to the camera)
    assert landmarks_to_features(bigger) == pytest.approx(landmarks_to_features(HAND))


def test_different_shapes_give_different_features():
    other = HAND.copy()
    other[8] += np.array([0.1, 0.1, 0.0])  # move the index fingertip
    assert not np.allclose(landmarks_to_features(other), landmarks_to_features(HAND))


def test_input_is_not_modified():
    original = HAND.copy()
    landmarks_to_features(HAND)
    assert np.array_equal(HAND, original)  # the function must not change the caller's array

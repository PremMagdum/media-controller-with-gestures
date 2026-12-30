"""
Tests for ml/augment.py.

Run from the project root:   pytest -v tests/test_augment.py
"""

import numpy as np
import pytest

from ml.augment import ASPECT, augment, mirror, rotate

RNG = np.random.default_rng(seed=1)
HAND = np.column_stack([RNG.uniform(0.3, 0.7, 21), RNG.uniform(0.3, 0.7, 21), RNG.uniform(-0.05, 0.05, 21)])


def pixels(landmarks: np.ndarray) -> np.ndarray:
    """x, y in real pixel units (640 x 480), to measure true distances and angles."""
    return landmarks[:, :2] * np.array([640, 480])


# ---- mirror ----


def test_mirror_flips_x_only():
    flipped = mirror(HAND)
    assert flipped[:, 1:] == pytest.approx(HAND[:, 1:])  # y and z unchanged
    assert not np.allclose(flipped[:, 0], HAND[:, 0])


def test_mirror_reverses_left_right_order():
    flipped = mirror(HAND)
    # Whatever was left of the wrist is now right of it, and vice versa.
    assert np.sign(flipped[1:, 0] - flipped[0, 0]) == pytest.approx(-np.sign(HAND[1:, 0] - HAND[0, 0]))


def test_mirror_twice_gives_back_the_original():
    assert mirror(mirror(HAND)) == pytest.approx(HAND)


def test_mirror_does_not_change_input():
    original = HAND.copy()
    mirror(HAND)
    assert np.array_equal(HAND, original)


# ---- rotate ----


def test_rotate_zero_changes_nothing():
    assert rotate(HAND, 0.0) == pytest.approx(HAND)


def test_rotate_keeps_wrist_and_z():
    turned = rotate(HAND, 30.0)
    assert turned[0] == pytest.approx(HAND[0])
    assert turned[:, 2] == pytest.approx(HAND[:, 2])


def test_rotate_keeps_real_distances():
    # A rotation must not stretch the hand. Measured in PIXELS, every point stays
    # the same distance from the wrist. (Fails if the 640x480 aspect ratio is ignored.)
    turned = rotate(HAND, 30.0)
    before = np.linalg.norm(pixels(HAND) - pixels(HAND)[0], axis=1)
    after = np.linalg.norm(pixels(turned) - pixels(turned)[0], axis=1)
    assert after == pytest.approx(before)


def test_rotate_turns_by_the_right_angle():
    # Measured in pixels, the wrist -> middle-knuckle direction turns by 30 degrees
    # (either direction counts: which way is "positive" is only a convention).
    turned = rotate(HAND, 30.0)
    v1 = pixels(HAND)[9] - pixels(HAND)[0]
    v2 = pixels(turned)[9] - pixels(turned)[0]
    angle = np.degrees(np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))))
    assert angle == pytest.approx(30.0, abs=1e-6)


def test_rotate_there_and_back():
    assert rotate(rotate(HAND, 25.0), -25.0) == pytest.approx(HAND)


def test_aspect_constant():
    assert ASPECT == pytest.approx(4 / 3)


# ---- augment ----


def test_augment_adds_copies_and_keeps_labels_aligned():
    hands = np.stack([HAND, HAND + 0.01, HAND - 0.01])
    labels = np.array(["FIST", "THUMBS_UP", "NONE"])
    out_hands, out_labels = augment(hands, labels, np.random.default_rng(0))
    assert len(out_hands) == len(out_labels)
    assert len(out_hands) > len(hands)
    assert out_hands.shape[1:] == (21, 3)
    assert set(out_labels) == set(labels)


def test_augment_keeps_the_originals():
    hands = np.stack([HAND, HAND + 0.01])
    labels = np.array(["FIST", "NONE"])
    out_hands, out_labels = augment(hands, labels, np.random.default_rng(0))
    for hand, label in zip(hands, labels):
        assert any(np.allclose(hand, h) and l == label for h, l in zip(out_hands, out_labels))


def test_augmented_copies_are_not_distorted():
    # Mirroring and rotating never stretch a hand: every output hand has the same
    # wrist-to-landmark distances (in pixels) as one of the input hands.
    rng = np.random.default_rng(2)
    hands = rng.uniform(0.3, 0.7, (4, 21, 3))
    labels = np.array(["FIST", "NONE", "OPEN_PALM", "THUMBS_UP"])
    out_hands, _ = augment(hands, labels, np.random.default_rng(0))

    def wrist_distances(hand):
        return np.linalg.norm(pixels(hand) - pixels(hand)[0], axis=1)

    inputs = [wrist_distances(h) for h in hands]
    for hand in out_hands:
        assert any(np.allclose(wrist_distances(hand), d) for d in inputs)


def test_augmented_copies_keep_each_wrist_height():
    # Mirroring (x only) and rotating AROUND THE HAND'S OWN WRIST both leave the
    # wrist's y unchanged, so every output wrist sits at the height of an input wrist.
    rng = np.random.default_rng(3)
    hands = rng.uniform(0.3, 0.7, (4, 21, 3))
    labels = np.array(["FIST", "NONE", "OPEN_PALM", "THUMBS_UP"])
    out_hands, _ = augment(hands, labels, np.random.default_rng(0))
    input_wrist_y = hands[:, 0, 1]
    for hand in out_hands:
        assert np.isclose(input_wrist_y, hand[0, 1]).any()


# ---- rotation limit for THUMBS_UP ----
# (Fix 2's tests for wider rotation and rotated mirror copies were removed when
# fix 1 was chosen; they are in git commit 727e187.)


def turn_from(original: np.ndarray, hand: np.ndarray) -> float:
    """How many degrees `hand` is turned compared with `original` OR its mirror image,
    whichever is closer, measured on the wrist -> middle-knuckle direction in pixels."""
    mirrored = original.copy()
    mirrored[:, 0] = 1 - mirrored[:, 0]
    v = pixels(hand)[9] - pixels(hand)[0]
    best = 180.0
    for start in (original, mirrored):
        u = pixels(start)[9] - pixels(start)[0]
        cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
        best = min(best, float(np.degrees(np.arccos(np.clip(cos, -1, 1)))))
    return best


def test_thumbs_up_is_never_rotated_past_30_degrees():
    # Past ~45 degrees a thumbs-up becomes a sideways thumb, which is NOT a THUMBS_UP.
    hands = np.stack([HAND] * 50)
    labels = np.array(["THUMBS_UP"] * 50)
    out_hands, out_labels = augment(hands, labels, np.random.default_rng(0))
    assert all(turn_from(HAND, h) <= 30 + 1e-6 for h in out_hands)

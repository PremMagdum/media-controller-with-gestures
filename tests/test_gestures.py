"""
Tests for classify_gesture() — no webcam needed.

We build fake hands out of hand-picked coordinates, so we know the right
answer in advance, then check that classify_gesture() agrees.

Run from the project root:   pytest -v
"""

import math
from dataclasses import dataclass

from controller.gestures import classify_gesture


# ---------------------------------------------------------------------------
# A fake landmark: just x, y, z — the same attributes MediaPipe's real
# landmarks have, so classify_gesture() can't tell the difference.
# ---------------------------------------------------------------------------
@dataclass
class FakeLandmark:
    x: float
    y: float
    z: float = 0.0


# Coordinates of an upright hand, palm facing the camera, roughly as it
# appears in our mirrored webcam image (y grows DOWNWARDS).
WRIST_XY = (0.50, 0.80)

# Base knuckle (MCP) of each finger.
FINGER_BASES = {
    "index": (0.42, 0.55),
    "middle": (0.50, 0.53),
    "ring": (0.57, 0.55),
    "pinky": (0.63, 0.58),
}

# Where PIP, DIP and TIP sit relative to the finger's base knuckle.
STRAIGHT_FINGER = [(0.00, -0.10), (0.00, -0.17), (0.00, -0.23)]  # pointing up
CURLED_FINGER = [(0.00, -0.06), (0.01, -0.02), (0.01, 0.03)]  # tip folded back down

# Thumb points 1-4 (CMC, MCP, IP, TIP), sticking out vs tucked across the palm.
THUMB_OUT = [(0.42, 0.73), (0.36, 0.66), (0.31, 0.60), (0.27, 0.55)]
THUMB_TUCKED = [(0.42, 0.73), (0.39, 0.67), (0.43, 0.63), (0.49, 0.64)]


def make_hand(thumb: bool, index: bool, middle: bool, ring: bool, pinky: bool) -> list[FakeLandmark]:
    """Build a fake hand. True = that finger is extended, False = curled.

    Returns 21 landmarks in MediaPipe's order: wrist, thumb (1-4),
    index (5-8), middle (9-12), ring (13-16), pinky (17-20).
    """
    points = [WRIST_XY]
    points += THUMB_OUT if thumb else THUMB_TUCKED
    for name, extended in [("index", index), ("middle", middle), ("ring", ring), ("pinky", pinky)]:
        base_x, base_y = FINGER_BASES[name]
        offsets = STRAIGHT_FINGER if extended else CURLED_FINGER
        points.append((base_x, base_y))  # the base knuckle (MCP)
        points += [(base_x + dx, base_y + dy) for dx, dy in offsets]
    return [FakeLandmark(x, y) for x, y in points]


def rotate(hand: list[FakeLandmark], degrees: float) -> list[FakeLandmark]:
    """Turn the whole hand around the wrist, like tilting your hand."""
    angle = math.radians(degrees)
    cx, cy = hand[0].x, hand[0].y
    return [
        FakeLandmark(
            cx + (p.x - cx) * math.cos(angle) - (p.y - cy) * math.sin(angle),
            cy + (p.x - cx) * math.sin(angle) + (p.y - cy) * math.cos(angle),
        )
        for p in hand
    ]


def shrink(hand: list[FakeLandmark], factor: float) -> list[FakeLandmark]:
    """Make the hand smaller around the wrist, like moving it away from the camera."""
    cx, cy = hand[0].x, hand[0].y
    return [FakeLandmark(cx + (p.x - cx) * factor, cy + (p.y - cy) * factor) for p in hand]


def mirror(hand: list[FakeLandmark]) -> list[FakeLandmark]:
    """Flip left-right: turns a right hand into a left hand."""
    return [FakeLandmark(1 - p.x, p.y) for p in hand]


# ---------------------------------------------------------------------------
# The basic gestures.
# ---------------------------------------------------------------------------
def test_open_palm():
    assert classify_gesture(make_hand(True, True, True, True, True)) == "OPEN_PALM"


def test_fist():
    assert classify_gesture(make_hand(False, False, False, False, False)) == "FIST"


def test_index_point():
    assert classify_gesture(make_hand(False, True, False, False, False)) == "INDEX_POINT"


# ---------------------------------------------------------------------------
# The thumb: it only matters for OPEN_PALM.
# ---------------------------------------------------------------------------
def test_fist_with_thumb_out_is_still_fist():
    assert classify_gesture(make_hand(True, False, False, False, False)) == "FIST"


def test_index_point_with_thumb_out_is_still_index_point():
    assert classify_gesture(make_hand(True, True, False, False, False)) == "INDEX_POINT"


def test_four_fingers_with_thumb_tucked_is_none():
    assert classify_gesture(make_hand(False, True, True, True, True)) == "NONE"


# ---------------------------------------------------------------------------
# Gestures we don't recognise must give "NONE".
# ---------------------------------------------------------------------------
def test_peace_sign_is_none():
    assert classify_gesture(make_hand(False, True, True, False, False)) == "NONE"


def test_pinky_only_is_none():
    assert classify_gesture(make_hand(False, False, False, False, True)) == "NONE"


# ---------------------------------------------------------------------------
# Robustness: the same gesture should still work when the hand is
# turned, smaller (further away), or the other hand.
# ---------------------------------------------------------------------------
def test_hand_turned_sideways():
    assert classify_gesture(rotate(make_hand(True, True, True, True, True), 90)) == "OPEN_PALM"
    assert classify_gesture(rotate(make_hand(False, True, False, False, False), 90)) == "INDEX_POINT"
    assert classify_gesture(rotate(make_hand(False, False, False, False, False), 90)) == "FIST"


def test_hand_far_from_camera():
    assert classify_gesture(shrink(make_hand(True, True, True, True, True), 0.4)) == "OPEN_PALM"
    assert classify_gesture(shrink(make_hand(False, False, False, False, False), 0.4)) == "FIST"


def test_left_hand():
    assert classify_gesture(mirror(make_hand(True, True, True, True, True))) == "OPEN_PALM"
    assert classify_gesture(mirror(make_hand(False, True, False, False, False))) == "INDEX_POINT"
    assert classify_gesture(mirror(make_hand(False, False, False, False, False))) == "FIST"

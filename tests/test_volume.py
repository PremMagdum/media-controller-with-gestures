"""
Tests for controller/volume.py and controller/system_volume.py (FakeVolume).

Run from the project root:   pytest -v tests/test_volume.py
"""

import math

import pytest

from controller.system_volume import FakeVolume
from controller.volume import VolumeSmoother, distance_to_volume, pinch_distance


class P:
    """A fake landmark with .x .y .z."""

    def __init__(self, x: float, y: float, z: float = 0.0) -> None:
        self.x, self.y, self.z = x, y, z


WIDTH, HEIGHT = 640, 480  # the camera image: landmark x is a fraction of WIDTH, y of HEIGHT


def make_hand(
    gap: float, scale: float = 1.0, shift: tuple[float, float] = (0.0, 0.0), turn_degrees: float = 0.0
) -> list[P]:
    """21 fake landmarks laid out in real PIXELS, then converted to MediaPipe's 0-1 units.

    Wrist at pixel (320, 380); middle knuckle 48 * scale pixels "above" it (the hand size);
    thumb tip and index tip `gap` hand-sizes apart. The whole hand can be turned around the
    wrist by `turn_degrees`. Everything else sits on the wrist.
    """
    size = 48.0 * scale  # hand size in pixels
    wx, wy = 320.0 + shift[0] * WIDTH, 380.0 + shift[1] * HEIGHT

    def place(dx: float, dy: float) -> P:
        """A point dx, dy pixels from the wrist (before turning), as a 0-1 landmark."""
        t = math.radians(turn_degrees)
        rx, ry = dx * math.cos(t) - dy * math.sin(t), dx * math.sin(t) + dy * math.cos(t)
        return P((wx + rx) / WIDTH, (wy + ry) / HEIGHT)

    pts = [place(0, 0) for _ in range(21)]
    pts[9] = place(0, -size)  # middle knuckle, straight up
    pts[4] = place(-gap * size / 2, -1.5 * size)  # thumb tip
    pts[8] = place(gap * size / 2, -1.5 * size)  # index tip
    return pts


# ---- pinch_distance ----


def test_pinch_distance_in_hand_sizes():
    assert pinch_distance(make_hand(gap=0.8)) == pytest.approx(0.8)


def test_pinch_distance_ignores_distance_from_camera():
    near = pinch_distance(make_hand(gap=0.8, scale=2.0))  # hand twice as big on screen
    far = pinch_distance(make_hand(gap=0.8, scale=0.5))
    assert near == pytest.approx(far)


def test_pinch_distance_ignores_position():
    assert pinch_distance(make_hand(0.8, shift=(0.2, -0.1))) == pytest.approx(0.8)


def test_pinch_distance_ignores_turning_the_hand():
    # The real point of the ASPECT fix: x and y are different pixel lengths (640 vs 480),
    # so without it, turning the hand changes the reading.
    upright = pinch_distance(make_hand(0.8))
    for degrees in (30, 45, 90, -60):
        assert pinch_distance(make_hand(0.8, turn_degrees=degrees)) == pytest.approx(upright)


def test_pinch_distance_touching_is_zero():
    assert pinch_distance(make_hand(gap=0.0)) == pytest.approx(0.0)


def test_pinch_distance_survives_zero_hand_size():
    hand = [P(0.5, 0.5) for _ in range(21)]  # degenerate frame: every point in one place
    result = pinch_distance(hand)
    assert result == result  # not NaN, no ZeroDivisionError


# ---- distance_to_volume ----


def test_volume_endpoints():
    assert distance_to_volume(0.2, 0.2, 1.2) == pytest.approx(0.0)
    assert distance_to_volume(1.2, 0.2, 1.2) == pytest.approx(1.0)


def test_volume_is_linear_in_between():
    assert distance_to_volume(0.7, 0.2, 1.2) == pytest.approx(0.5)


def test_volume_is_clamped():
    assert distance_to_volume(0.0, 0.2, 1.2) == 0.0
    assert distance_to_volume(3.0, 0.2, 1.2) == 1.0


# ---- VolumeSmoother ----


def test_first_update_jumps_straight_to_target():
    assert VolumeSmoother(alpha=0.2).update(0.7) == pytest.approx(0.7)


def test_alpha_one_means_no_smoothing():
    s = VolumeSmoother(alpha=1.0)
    s.update(0.2)
    assert s.update(0.9) == pytest.approx(0.9)


def test_ema_moves_a_fraction_of_the_gap():
    s = VolumeSmoother(alpha=0.5)
    s.update(0.0)
    assert s.update(1.0) == pytest.approx(0.5)
    assert s.update(1.0) == pytest.approx(0.75)


def test_steady_input_converges():
    s = VolumeSmoother(alpha=0.3)
    s.update(0.0)
    for _ in range(100):
        out = s.update(0.6)
    assert out == pytest.approx(0.6, abs=1e-6)


def test_dead_zone_ignores_small_wobbles():
    s = VolumeSmoother(alpha=1.0, dead_zone=0.05)
    s.update(0.50)
    assert s.update(0.53) == pytest.approx(0.50)  # 0.03 < dead zone: output stays
    assert s.update(0.47) == pytest.approx(0.50)


def test_dead_zone_passes_real_changes():
    s = VolumeSmoother(alpha=1.0, dead_zone=0.05)
    s.update(0.50)
    assert s.update(0.60) == pytest.approx(0.60)


def test_slow_drift_eventually_gets_through():
    # The dead zone compares with the last OUTPUT, so a steady slow change adds up.
    s = VolumeSmoother(alpha=1.0, dead_zone=0.05)
    s.update(0.50)
    outs = [s.update(0.50 + 0.02 * i) for i in range(1, 6)]  # 0.52, 0.54, ..., 0.60
    assert outs[0] == pytest.approx(0.50)
    assert outs[-1] > 0.50


def test_reset_forgets_history():
    s = VolumeSmoother(alpha=0.1)
    s.update(0.0)
    s.reset()
    assert s.update(0.8) == pytest.approx(0.8)  # behaves like a first update again


# ---- FakeVolume ----


def test_fake_volume_clamps_and_counts():
    v = FakeVolume(0.3)
    v.set(1.4)
    v.set(-0.2)
    assert v.get() == 0.0 and v.set_calls == 2

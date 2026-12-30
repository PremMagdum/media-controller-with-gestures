"""
Tests for VolumeDial (controller/volume.py): the DIAL-mode volume path.
Uses FakeVolume, so nothing real changes.

Run from the project root:   pytest -v tests/test_volume_dial_path.py
"""

import pytest

from controller.system_volume import FakeVolume
from controller.volume import PINCH_CLOSED, PINCH_OPEN, VolumeDial


def gap(volume: float) -> float:
    """The pinch distance that asks for `volume` (inverse of distance_to_volume)."""
    return PINCH_CLOSED + volume * (PINCH_OPEN - PINCH_CLOSED)


def make(level: float = 0.5, alpha: float = 1.0) -> tuple[VolumeDial, FakeVolume]:
    """alpha 1.0 = no smoothing, so the tests can check exact values."""
    volume = FakeVolume(level)
    dial = VolumeDial(volume, alpha=alpha, dead_zone=0.0, tolerance=0.05)
    dial.start()
    return dial, volume


def test_entering_with_a_pinch_leaves_the_volume_alone():
    dial, volume = make(0.5)
    for d in [gap(0.0), gap(0.1), gap(0.3)]:
        dial.update(d)
    assert volume.level == pytest.approx(0.5)
    assert volume.set_calls == 0  # not even a "set it to the same value" call


def test_after_pickup_the_volume_follows_up_and_down():
    dial, volume = make(0.5)
    dial.update(gap(0.1))
    dial.update(gap(0.5))  # caught
    dial.update(gap(0.8))
    assert volume.level == pytest.approx(0.8)
    dial.update(gap(0.2))
    assert volume.level == pytest.approx(0.2)


def test_update_reports_the_pickup_frame_only_once():
    dial, _ = make(0.5)
    picked = [dial.update(gap(v)) for v in [0.1, 0.3, 0.5, 0.6, 0.7]]
    assert picked == [False, False, True, False, False]


def test_a_new_session_holds_the_volume_again():
    dial, volume = make(0.5)
    dial.update(gap(0.5))
    dial.update(gap(0.9))
    assert volume.level == pytest.approx(0.9)
    dial.start()  # next ENTER_DIAL
    dial.update(gap(0.0))  # entering with a pinch again
    assert volume.level == pytest.approx(0.9)
    assert not dial.pickup.picked_up


def test_start_forgets_the_old_smoothing():
    """With smoothing, a new session must not glide from the last session's value."""
    dial, volume = make(0.5, alpha=0.5)
    dial.update(gap(0.5))
    for _ in range(30):
        dial.update(gap(0.9))  # settles near 0.9
    volume.level = 0.2  # someone changed the volume with the keyboard between sessions
    dial.start()
    dial.update(gap(0.0))
    assert volume.level == pytest.approx(0.2)


def test_start_holds_the_volume_as_it_is_now():
    dial, volume = make(0.5)
    volume.level = 0.7  # changed elsewhere before entry
    dial.start()
    dial.update(gap(0.5))  # 0.2 away from 0.7: no pickup yet
    assert volume.level == pytest.approx(0.7)

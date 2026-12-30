"""
Tests for SoftPickup (controller/volume.py).

Run from the project root:   pytest -v tests/test_pickup.py
"""

import pytest

from controller.volume import SoftPickup


def make(held: float = 0.5) -> SoftPickup:
    p = SoftPickup(tolerance=0.05)
    p.engage(held)
    return p


def feed(p: SoftPickup, targets: list[float]) -> list[float]:
    """Call update() for each target and collect the outputs."""
    return [p.update(t) for t in targets]


def test_entering_with_a_pinch_does_not_drop_the_volume():
    p = make(0.5)
    assert feed(p, [0.0, 0.02, 0.05]) == pytest.approx([0.5, 0.5, 0.5])
    assert not p.picked_up


def test_opening_up_to_the_volume_picks_it_up_then_follows():
    p = make(0.5)
    out = feed(p, [0.0, 0.2, 0.47, 0.6, 0.7])
    assert out == pytest.approx([0.5, 0.5, 0.47, 0.6, 0.7])
    assert p.picked_up


def test_after_pickup_it_follows_down_too():
    p = make(0.5)
    out = feed(p, [0.1, 0.5, 0.3, 0.1])
    assert out == pytest.approx([0.5, 0.5, 0.3, 0.1])


def test_a_fast_move_that_jumps_across_the_volume_still_picks_up():
    p = make(0.5)
    out = feed(p, [0.1, 0.3, 0.8])  # 0.3 -> 0.8 skips the 0.45..0.55 band
    assert out == pytest.approx([0.5, 0.5, 0.8])


def test_crossing_from_above_also_picks_up():
    p = make(0.3)
    out = feed(p, [0.9, 0.6, 0.1])
    assert out == pytest.approx([0.3, 0.3, 0.1])


def test_staying_on_one_side_never_picks_up():
    p = make(0.5)
    assert feed(p, [0.1, 0.3, 0.2, 0.4, 0.44]) == pytest.approx([0.5] * 5)


def test_just_inside_the_tolerance_counts_as_caught():
    # 0.54, not 0.55: 0.55 - 0.5 is 0.05000000000000004 in floating point, a rounding edge.
    p = make(0.5)
    assert feed(p, [0.54]) == pytest.approx([0.54])


def test_first_frame_already_at_the_volume_picks_up():
    p = make(0.0)  # volume at 0: entering with a pinch (target ~0) is already "caught"
    assert feed(p, [0.02, 0.2]) == pytest.approx([0.02, 0.2])


def test_engage_starts_a_fresh_session():
    p = make(0.5)
    feed(p, [0.1, 0.9])  # picked up (crossed)
    p.engage(0.6)
    assert not p.picked_up
    assert feed(p, [0.1, 0.2]) == pytest.approx([0.6, 0.6])


def test_engage_forgets_the_old_side():
    """A side left over from the last session must not count as a 'crossing' in the new one."""
    p = make(0.5)
    feed(p, [0.9])  # side: above
    p.engage(0.5)
    assert feed(p, [0.1]) == pytest.approx([0.5])

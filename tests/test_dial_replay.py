"""
Tests for tools/dial_replay.py: no webcam, no CSV files.

Each test builds a tiny fake clip by hand. Frames are 100 ms apart, so the
500 ms settle trim drops exactly the first 5 frames of a hold.

Run from the project root:   pytest -v tests/test_dial_replay.py
"""

import pytest

from dial_replay import changes_per_second, hold_jitter, hold_step_jitter, move_times, run_smoother, trimmed
from replay import Frame

MS = 100  # ms between fake frames


def make_frames(n: int) -> list[Frame]:
    """n frames, 100 ms apart. Landmarks aren't needed: these functions only use time."""
    return [Frame(i, i * MS, True, "NONE", False, None) for i in range(n)]


# ---------------------------------------------------------------------------
# hold_jitter
# ---------------------------------------------------------------------------
def test_jitter_docstring_example():
    frames = make_frames(4)
    outputs = [0.50, 0.52, 0.48, 0.50]
    assert hold_jitter(frames, outputs, [(0, 3)], settle_ms=0) == [pytest.approx(0.01414, abs=1e-4)]


def test_jitter_is_zero_when_perfectly_still():
    frames = make_frames(10)
    assert hold_jitter(frames, [0.4] * 10, [(0, 9)], settle_ms=0) == [0.0]


def test_jitter_skips_the_settle_time():
    # The first 5 frames (0-400 ms) are the hand settling: big values, must be ignored.
    frames = make_frames(10)
    outputs = [0.9, 0.1, 0.9, 0.1, 0.9] + [0.5] * 5
    assert hold_jitter(frames, outputs, [(0, 9)], settle_ms=500) == [0.0]


def test_jitter_only_uses_frames_inside_the_hold():
    # Frames 0-1 and 6-7 are moves (wild values); the hold is frames 2-5.
    frames = make_frames(8)
    outputs = [0.0, 1.0, 0.3, 0.3, 0.3, 0.3, 1.0, 0.0]
    assert hold_jitter(frames, outputs, [(2, 5)], settle_ms=0) == [0.0]


def test_jitter_drops_no_hand_frames():
    frames = make_frames(5)
    outputs = [0.50, None, 0.52, 0.48, 0.50]
    assert hold_jitter(frames, outputs, [(0, 4)], settle_ms=0) == [pytest.approx(0.01414, abs=1e-4)]


def test_jitter_one_value_per_hold_in_order():
    frames = make_frames(8)
    outputs = [0.2, 0.2, 0.2, 0.2, 0.6, 0.7, 0.6, 0.7]
    result = hold_jitter(frames, outputs, [(0, 3), (4, 7)], settle_ms=0)
    assert result == [0.0, pytest.approx(0.05)]


def test_jitter_skips_holds_with_fewer_than_two_values():
    # Hold 1 has only one hand frame left (the rest are None): left out, not a crash.
    frames = make_frames(7)
    outputs = [0.5, None, None, 0.5, 0.5, 0.5, 0.5]
    assert hold_jitter(frames, outputs, [(0, 2), (3, 6)], settle_ms=0) == [0.0]


# ---------------------------------------------------------------------------
# Trimming, smoothing, lag and change counting
# ---------------------------------------------------------------------------
def test_trimmed_drops_the_first_settle_ms():
    frames = make_frames(10)
    assert trimmed(frames, (2, 9), settle_ms=500) == [7, 8, 9]  # 700 ms - 200 ms >= 500
    assert trimmed(frames, (2, 4), settle_ms=0) == [2, 3, 4]


def test_run_smoother_alpha_one_passes_raw_through():
    targets = [0.2, 0.5, 0.9]
    assert run_smoother(targets, alpha=1.0, dead_zone=0.0) == targets


def test_run_smoother_resets_when_the_hand_is_lost():
    # After None, the next value is taken as-is (fresh start), not blended with 0.2.
    outputs = run_smoother([0.2, None, 0.8], alpha=0.5, dead_zone=0.0)
    assert outputs == [0.2, None, 0.8]


def test_run_smoother_blends_with_small_alpha():
    outputs = run_smoother([0.0, 1.0, 1.0], alpha=0.5, dead_zone=0.0)
    assert outputs == [0.0, 0.5, 0.75]


def test_move_time_measures_from_end_of_hold_to_90_percent():
    # Hold A at 0.2 (frames 0-2), move, hold B at 0.8 (frames 6-8). 90% of the way = 0.74.
    frames = make_frames(9)
    outputs = [0.2, 0.2, 0.2, 0.4, 0.6, 0.75, 0.8, 0.8, 0.8]
    # Move starts at frame 3 (300 ms); output passes 0.74 at frame 5 (500 ms) -> 200 ms.
    assert move_times(frames, outputs, [(0, 2), (6, 8)], [0.2, 0.8]) == [200]


def test_move_time_works_downwards_too():
    frames = make_frames(6)
    outputs = [0.8, 0.8, 0.5, 0.25, 0.2, 0.2]
    assert move_times(frames, outputs, [(0, 1), (4, 5)], [0.8, 0.2]) == [100]  # 0.25 <= 0.26 at frame 3


def test_small_moves_and_never_reached_are_none():
    frames = make_frames(6)
    small = [0.30] * 6
    assert move_times(frames, small, [(0, 1), (4, 5)], [0.30, 0.35]) == [None]  # step < MIN_STEP
    stuck = [0.2, 0.2, 0.3, 0.4, 0.5, 0.5]
    assert move_times(frames, stuck, [(0, 1), (4, 5)], [0.2, 0.8]) == [None]  # never reaches 0.74


def test_changes_per_second_counts_only_inside_holds():
    frames = make_frames(11)
    # Hold (0, 10) lasts 1.0 s; the output changes 3 times (None neighbours don't count).
    outputs = [0.5, 0.5, 0.6, 0.6, 0.6, None, 0.6, 0.7, 0.7, 0.8, 0.8]
    assert changes_per_second(frames, outputs, [(0, 10)]) == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# hold_step_jitter
# ---------------------------------------------------------------------------
def test_steps_docstring_example():
    frames = make_frames(4)
    outputs = [0.50, 0.52, 0.48, 0.50]
    assert hold_step_jitter(frames, outputs, [(0, 3)], settle_ms=0) == [pytest.approx(0.08 / 3)]


def test_steps_zero_when_perfectly_still():
    frames = make_frames(6)
    assert hold_step_jitter(frames, [0.4] * 6, [(0, 5)], settle_ms=0) == [0.0]


def test_steps_ignore_slow_drift_less_than_std_does():
    # A steady creep 0.40 -> 0.49: big spread, but every step is only 0.01.
    frames = make_frames(10)
    outputs = [0.40 + 0.01 * i for i in range(10)]
    assert hold_step_jitter(frames, outputs, [(0, 9)], settle_ms=0) == [pytest.approx(0.01)]


def test_steps_skip_the_settle_time_and_stay_inside_the_hold():
    # Frames 0-4 settle (wild), frames 5-9 still; frame 10 is after the hold (wild).
    frames = make_frames(11)
    outputs = [0.9, 0.1, 0.9, 0.1, 0.9, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0]
    assert hold_step_jitter(frames, outputs, [(0, 9)], settle_ms=500) == [0.0]


def test_steps_do_not_jump_across_missing_frames():
    # The docstring's second example: only the pair (0.52, 0.53) counts.
    frames = make_frames(4)
    outputs = [0.50, None, 0.52, 0.53]
    assert hold_step_jitter(frames, outputs, [(0, 3)], settle_ms=0) == [pytest.approx(0.01)]


def test_steps_skip_holds_without_a_pair():
    frames = make_frames(7)
    outputs = [0.5, None, 0.7, 0.3, 0.3, 0.3, 0.3]  # hold 1: no two neighbouring hand frames
    result = hold_step_jitter(frames, outputs, [(0, 2), (3, 6)], settle_ms=0)
    assert result == [0.0]

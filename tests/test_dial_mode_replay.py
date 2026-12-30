"""
Tests for gesture_for_controller() (controller/dial_mode.py) and dial_share()
(tools/dial_mode_replay.py).

Run from the project root:   pytest -v tests/test_dial_mode_replay.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from controller.control import GestureController  # noqa: E402
from controller.dial_mode import DIAL, ENTERING, GESTURES, gesture_for_controller  # noqa: E402
from dial_mode_replay import dial_periods, dial_share, pinch_starts  # noqa: E402
from replay import Frame, Landmark  # noqa: E402

TRIGGERS = ["OPEN_PALM", "INDEX_POINT", "THUMBS_UP"]


def frame(hand: bool) -> Frame:
    landmarks = [Landmark(0.5, 0.5, 0.0)] * 21 if hand else None
    return Frame(frame=0, timestamp_ms=0, hand_present=hand, true_label="NONE", intended=False, landmarks=landmarks)


# --- gesture_for_controller ------------------------------------------------------

@pytest.mark.parametrize("gesture", TRIGGERS + ["FIST", "NONE", "NO HAND"])
def test_gestures_mode_passes_the_label_through(gesture):
    assert gesture_for_controller(gesture, GESTURES) == gesture


@pytest.mark.parametrize("mode", [ENTERING, DIAL])
@pytest.mark.parametrize("gesture", TRIGGERS)
def test_no_trigger_gets_through_while_entering_or_dialling(gesture, mode):
    out = gesture_for_controller(gesture, mode)
    assert out not in TRIGGERS


@pytest.mark.parametrize("mode", [ENTERING, DIAL])
def test_blocked_frames_mean_no_gesture_not_a_fist(mode):
    assert gesture_for_controller("INDEX_POINT", mode) == "NONE"


def test_the_gate_resets_a_gesture_that_was_being_counted():
    """A point that started before ENTERING must not fire just after DIAL ends."""
    controller = GestureController(debounce_frames=3)
    labels = [
        gesture_for_controller("INDEX_POINT", GESTURES),  # DETECTING 1
        gesture_for_controller("INDEX_POINT", GESTURES),  # DETECTING 2
        gesture_for_controller("INDEX_POINT", ENTERING),  # gated: resets
        gesture_for_controller("INDEX_POINT", GESTURES),  # DETECTING 1 again
    ]
    actions = [controller.update(label, t / 30) for t, label in enumerate(labels)]
    assert actions == [None, None, None, None]


# --- dial_share --------------------------------------------------------------------

def test_dial_share_counts_hand_frames_outside_gestures():
    frames = [frame(True)] * 4
    modes = [GESTURES, ENTERING, DIAL, GESTURES]
    assert dial_share(frames, modes) == pytest.approx(50.0)


def test_dial_share_ignores_frames_without_a_hand():
    frames = [frame(True), frame(False), frame(False), frame(True)]
    modes = [GESTURES, DIAL, DIAL, DIAL]
    assert dial_share(frames, modes) == pytest.approx(50.0)


def test_dial_share_keeps_each_mode_with_its_own_frame():
    """The mode of a no-hand frame must not be paired with a later hand frame."""
    frames = [frame(False), frame(False), frame(True), frame(True)]
    modes = [DIAL, DIAL, GESTURES, GESTURES]  # the hand frames are both in GESTURES -> 0%
    assert dial_share(frames, modes) == 0.0


def test_dial_share_is_zero_with_no_hand_frames():
    assert dial_share([frame(False)] * 3, [DIAL] * 3) == 0.0


def test_dial_share_all_gestures_is_zero():
    assert dial_share([frame(True)] * 3, [GESTURES] * 3) == 0.0


# --- pinch_starts -------------------------------------------------

def test_pinch_starts_counts_each_run_of_entering_once():
    modes = [GESTURES, ENTERING, ENTERING, GESTURES, ENTERING, DIAL, DIAL, GESTURES, ENTERING]
    assert pinch_starts(modes) == 3


# --- dial_periods -------------------------------------------------

def timed(ms_list: list[int]) -> list[Frame]:
    return [Frame(frame=i, timestamp_ms=t, hand_present=True, true_label="NONE", intended=False, landmarks=None)
            for i, t in enumerate(ms_list)]


def test_dial_periods_measures_each_run_until_the_next_frame():
    frames = timed([0, 100, 200, 300, 400, 500, 600])
    modes = [GESTURES, DIAL, DIAL, GESTURES, DIAL, GESTURES, GESTURES]
    assert dial_periods(frames, modes) == pytest.approx([0.2, 0.1])


def test_dial_periods_closes_a_run_at_the_clip_end():
    frames = timed([0, 100, 200, 300])
    assert dial_periods(frames, [GESTURES, DIAL, DIAL, DIAL]) == pytest.approx([0.2])


def test_dial_periods_empty_without_dial():
    assert dial_periods(timed([0, 100]), [GESTURES, ENTERING]) == []

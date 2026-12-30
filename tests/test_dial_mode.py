"""
Tests for controller/dial_mode.py: DialMode.update() and is_dial_pose().

Run from the project root:   pytest -v tests/test_dial_mode.py

Every test pins its settings, so changing the defaults later (after measuring) doesn't
break them. Times are made-up seconds ("injected clock"), chosen as exact binary
fractions (0.25, 0.5 ...) so no test sits on a floating-point rounding edge.
"""

import pytest

from controller.dial_mode import DIAL, ENTER_DIAL, ENTERING, EXIT_DIAL, GESTURES, DialMode, is_dial_pose
from test_gestures import make_hand, mirror, rotate, shrink

PINCH = 0.1  # well inside pinch_enter (0.3)
HALF_OPEN = 0.4  # between pinch_enter (0.3) and pinch_release (0.5)
OPEN = 1.0  # past pinch_release
NO_HAND = None


def make() -> DialMode:
    """A DialMode with the settings these tests assume."""
    return DialMode(
        pinch_enter=0.3, pinch_release=0.5, enter_ms=500, lost_ms=250, idle_seconds=2.0, idle_move=0.05
    )


def step(dm: DialMode, distance: float | None, now: float, pose_ok: bool = True) -> str | None:
    """Feed one frame into the state machine."""
    return dm.update(distance, now, pose_ok)


def enter_dial(dm: DialMode, distance: float = PINCH) -> float:
    """Pinch from t = 0 until DIAL is entered at t = 0.5; return that time."""
    assert step(dm, distance, 0.0) is None
    assert step(dm, distance, 0.5) == ENTER_DIAL
    assert dm.mode == DIAL
    return 0.5


# --- GESTURES -> ENTERING -> DIAL ----------------------------------------------

def test_starts_in_gestures_mode_and_armed():
    dm = make()
    assert dm.mode == GESTURES and dm.armed


def test_open_hand_or_no_hand_stays_in_gestures():
    dm = make()
    assert step(dm, OPEN, 0.0) is None
    assert step(dm, NO_HAND, 0.25) is None
    assert step(dm, HALF_OPEN, 0.5) is None
    assert dm.mode == GESTURES


def test_pinch_starts_entering():
    dm = make()
    assert step(dm, PINCH, 0.0) is None
    assert dm.mode == ENTERING


def test_distance_equal_to_pinch_enter_is_not_a_pinch():
    dm = make()
    step(dm, 0.3, 0.0)
    assert dm.mode == GESTURES


def test_short_pinch_does_not_enter_dial():
    dm = make()
    step(dm, PINCH, 0.0)
    assert step(dm, PINCH, 0.25) is None
    assert step(dm, PINCH, 0.375) is None
    assert dm.mode == ENTERING


def test_pinch_held_long_enough_enters_dial_once():
    dm = make()
    enter_dial(dm)
    # Holding on after entering gives no second ENTER_DIAL event.
    assert step(dm, PINCH, 0.75) is None
    assert dm.mode == DIAL


def test_breaking_the_pinch_while_entering_goes_back_to_gestures():
    dm = make()
    step(dm, PINCH, 0.0)
    assert step(dm, HALF_OPEN, 0.25) is None
    assert dm.mode == GESTURES


def test_losing_the_hand_while_entering_goes_back_to_gestures():
    dm = make()
    step(dm, PINCH, 0.0)
    assert step(dm, NO_HAND, 0.25) is None
    assert dm.mode == GESTURES


def test_a_new_pinch_restarts_the_entry_timer():
    dm = make()
    step(dm, PINCH, 0.0)
    step(dm, OPEN, 0.25)  # broken
    step(dm, PINCH, 0.375)  # new pinch starts here
    assert step(dm, PINCH, 0.75) is None  # only 375 ms into the new pinch
    assert step(dm, PINCH, 0.875) == ENTER_DIAL  # 500 ms


# --- Leaving DIAL --------------------------------------------------------------

def test_a_short_dropout_stays_in_dial():
    dm = make()
    t = enter_dial(dm)
    assert step(dm, NO_HAND, t + 0.125) is None
    assert step(dm, NO_HAND, t + 0.25) is None  # exactly lost_ms: not MORE than it
    assert step(dm, PINCH, t + 0.375) is None  # the hand is back
    assert dm.mode == DIAL


def test_hand_gone_longer_than_lost_ms_leaves_dial():
    dm = make()
    t = enter_dial(dm)
    step(dm, NO_HAND, t + 0.125)
    assert step(dm, NO_HAND, t + 0.375) == EXIT_DIAL
    assert dm.mode == GESTURES


def test_dropout_timer_counts_from_the_last_frame_with_a_hand():
    dm = make()
    t = enter_dial(dm)
    step(dm, 0.5, t + 0.5)  # hand seen (and moved)
    assert step(dm, NO_HAND, t + 0.625) is None  # 125 ms since last seen
    assert step(dm, NO_HAND, t + 0.75) is None  # 250 ms: not more than lost_ms
    assert step(dm, NO_HAND, t + 0.875) == EXIT_DIAL  # 375 ms


def test_holding_still_for_idle_seconds_leaves_dial():
    dm = make()
    t = enter_dial(dm)
    assert step(dm, PINCH, t + 1.0) is None
    assert step(dm, PINCH, t + 1.75) is None
    assert step(dm, PINCH, t + 2.0) == EXIT_DIAL
    assert dm.mode == GESTURES


def test_small_wobbles_do_not_count_as_moving():
    dm = make()
    t = enter_dial(dm)
    step(dm, PINCH + 0.03, t + 1.0)  # within idle_move of the anchor
    step(dm, PINCH - 0.03, t + 1.5)
    assert step(dm, PINCH + 0.03, t + 2.0) == EXIT_DIAL


def test_moving_keeps_dial_mode_alive():
    dm = make()
    t = enter_dial(dm)
    assert step(dm, 0.5, t + 1.5) is None  # moved: idle timer restarts at t + 1.5
    assert step(dm, 0.5, t + 3.0) is None  # 1.5 s still
    assert step(dm, 0.5, t + 3.5) == EXIT_DIAL  # 2.0 s still


def test_movement_is_measured_from_the_last_anchor_not_the_last_frame():
    dm = make()
    t = enter_dial(dm)  # anchor 0.1
    # Creeping 0.03 per frame: no single frame moves > 0.05, but the total does.
    step(dm, 0.13, t + 0.5)
    step(dm, 0.16, t + 1.0)  # 0.06 from the anchor: counts as moving at t + 1.0
    assert step(dm, 0.16, t + 2.5) is None  # 1.5 s still
    assert step(dm, 0.16, t + 3.0) == EXIT_DIAL


# --- Re-arm after leaving --------------------------------------------------------

def test_still_pinched_after_idle_exit_does_not_re_enter():
    dm = make()
    t = enter_dial(dm)
    step(dm, PINCH, t + 2.0)  # idle exit, fingers still pinched
    assert not dm.armed
    assert step(dm, PINCH, t + 2.25) is None
    assert step(dm, PINCH, t + 3.0) is None
    assert dm.mode == GESTURES


def test_half_opening_does_not_re_arm():
    """Hysteresis: opening past pinch_enter but not past pinch_release isn't a release."""
    dm = make()
    t = enter_dial(dm)
    step(dm, PINCH, t + 2.0)  # idle exit
    step(dm, HALF_OPEN, t + 2.25)
    assert not dm.armed
    step(dm, PINCH, t + 2.5)
    assert dm.mode == GESTURES


def test_opening_past_release_re_arms_and_a_new_pinch_can_enter():
    dm = make()
    t = enter_dial(dm)
    step(dm, PINCH, t + 2.0)  # idle exit
    step(dm, OPEN, t + 2.25)
    assert dm.armed
    step(dm, PINCH, t + 2.5)
    assert dm.mode == ENTERING
    assert step(dm, PINCH, t + 3.0) == ENTER_DIAL


def test_hand_leaving_re_arms():
    dm = make()
    t = enter_dial(dm)
    step(dm, NO_HAND, t + 0.375)  # exit: hand gone
    step(dm, NO_HAND, t + 0.5)
    assert dm.armed
    step(dm, PINCH, t + 0.75)
    assert dm.mode == ENTERING


# --- The dial pose (redesign): pose_ok ------------------------------------------------

def test_pinch_without_the_dial_pose_does_not_start_entering():
    """A fist: thumb on the curled index tip (pinch-close), other fingers curled."""
    dm = make()
    step(dm, PINCH, 0.0, pose_ok=False)
    step(dm, PINCH, 1.0, pose_ok=False)
    assert dm.mode == GESTURES


def test_losing_the_pose_while_entering_goes_back_to_gestures():
    dm = make()
    step(dm, PINCH, 0.0, pose_ok=True)
    assert step(dm, PINCH, 0.25, pose_ok=False) is None
    assert dm.mode == GESTURES


def test_pose_lost_longer_than_lost_ms_leaves_dial():
    dm = make()
    t = enter_dial(dm)
    step(dm, 0.5, t + 0.125, pose_ok=False)  # hand curls: still a hand, but not the pose
    assert dm.mode == DIAL
    assert step(dm, 0.5, t + 0.375, pose_ok=False) == EXIT_DIAL


def test_a_short_pose_dropout_stays_in_dial():
    dm = make()
    t = enter_dial(dm)
    step(dm, PINCH, t + 0.125, pose_ok=False)
    step(dm, PINCH, t + 0.25, pose_ok=False)  # exactly lost_ms: not MORE than it
    step(dm, PINCH, t + 0.375, pose_ok=True)
    assert dm.mode == DIAL


def test_moving_without_the_pose_does_not_keep_dial_alive():
    """The redesign's point: normal movement after an accidental entry must exit quickly."""
    dm = make()
    t = enter_dial(dm)
    events = [step(dm, d, t + i * 0.125, pose_ok=False) for i, d in enumerate([0.2, 0.4, 0.6, 0.8], start=1)]
    assert EXIT_DIAL in events
    assert dm.mode == GESTURES


def test_no_hand_ignores_pose_ok():
    dm = make()
    t = enter_dial(dm)
    step(dm, NO_HAND, t + 0.125, pose_ok=True)  # pose_ok means nothing without a hand
    assert step(dm, NO_HAND, t + 0.375, pose_ok=True) == EXIT_DIAL


# --- is_dial_pose() -----------------------------------------------------------------------

def ok_sign():
    """Index curled towards the thumb, middle, ring and pinky straight."""
    return make_hand(thumb=False, index=False, middle=True, ring=True, pinky=True)


def test_ok_sign_is_the_dial_pose():
    assert is_dial_pose(ok_sign())


@pytest.mark.parametrize("thumb", [True, False])
def test_fist_is_not_the_dial_pose(thumb):
    assert not is_dial_pose(make_hand(thumb=thumb, index=False, middle=False, ring=False, pinky=False))


def test_open_palm_counts_as_the_pose_shape():
    """Only the other three fingers are checked here; the pinch distance rules out a palm."""
    assert is_dial_pose(make_hand(thumb=True, index=True, middle=True, ring=True, pinky=True))


@pytest.mark.parametrize("curled", ["middle", "ring", "pinky"])
def test_any_of_the_three_curled_is_not_the_pose(curled):
    fingers = {"middle": True, "ring": True, "pinky": True}
    fingers[curled] = False
    assert not is_dial_pose(make_hand(thumb=False, index=False, **fingers))


def test_index_point_is_not_the_pose():
    assert not is_dial_pose(make_hand(thumb=False, index=True, middle=False, ring=False, pinky=False))


def test_pose_survives_turning_shrinking_and_the_other_hand():
    hand = ok_sign()
    assert is_dial_pose(rotate(hand, 30)) and is_dial_pose(shrink(hand, 0.5)) and is_dial_pose(mirror(hand))

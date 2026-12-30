"""
Tests for the metric functions in tools/replay.py — no webcam, no CSV files.

Each test builds a tiny fake clip by hand, so it is easy to see what the
right answer should be. Frames are 33 ms apart (about 30 FPS).

Run from the project root:   pytest -v tests/test_replay.py
"""

from replay import (
    FireEvent,
    Frame,
    accuracy_by_label,
    false_triggers,
    find_attempts,
    naive_fire_events,
    score_attempts,
)

MS_PER_FRAME = 33


def make_frames(labels: list[str], intended: str = "", no_hand: set[int] = frozenset()) -> list[Frame]:
    """Build fake frames.

    labels:   the true_label of each frame.
    intended: a string of 0/1, one per frame, e.g. "0110" (blank = all 0).
    no_hand:  frame numbers with no hand.
    """
    intended = intended or "0" * len(labels)
    return [
        Frame(
            frame=i,
            timestamp_ms=i * MS_PER_FRAME,
            hand_present=i not in no_hand,
            true_label=label,
            intended=flag == "1",
            landmarks=None,  # the metric functions never look at landmarks
        )
        for i, (label, flag) in enumerate(zip(labels, intended))
    ]


def event(i: int, gesture: str = "OPEN_PALM") -> FireEvent:
    """An event fired on frame i."""
    return FireEvent(i, i * MS_PER_FRAME, gesture)


# ---------------------------------------------------------------------------
# find_attempts
# ---------------------------------------------------------------------------
def test_find_attempts():
    frames = make_frames(["NONE"] * 7, intended="0110010")
    assert find_attempts(frames) == [(1, 2), (5, 5)]


# ---------------------------------------------------------------------------
# accuracy_by_label
# ---------------------------------------------------------------------------
def test_accuracy_all_correct():
    frames = make_frames(["OPEN_PALM", "OPEN_PALM", "FIST"])
    assert accuracy_by_label(frames, ["OPEN_PALM", "OPEN_PALM", "FIST"]) == {
        "OPEN_PALM": (2, 2),
        "FIST": (1, 1),
    }


def test_accuracy_counts_mistakes():
    frames = make_frames(["OPEN_PALM", "OPEN_PALM", "INDEX_POINT"])
    assert accuracy_by_label(frames, ["OPEN_PALM", "NONE", "FIST"]) == {
        "OPEN_PALM": (1, 2),
        "INDEX_POINT": (0, 1),
    }


def test_accuracy_skips_no_hand_frames():
    frames = make_frames(["OPEN_PALM", "OPEN_PALM", "FIST"], no_hand={2})
    assert accuracy_by_label(frames, ["OPEN_PALM", "NONE", "NO HAND"]) == {"OPEN_PALM": (1, 2)}


# ---------------------------------------------------------------------------
# naive_fire_events
# ---------------------------------------------------------------------------
def test_naive_fires_on_each_change_to_a_trigger():
    preds = ["NONE", "OPEN_PALM", "OPEN_PALM", "NONE", "OPEN_PALM", "INDEX_POINT", "FIST"]
    frames = make_frames(["NONE"] * len(preds))
    assert naive_fire_events(frames, preds) == [event(1), event(4), event(5, "INDEX_POINT")]


def test_naive_fires_on_the_first_frame():
    frames = make_frames(["NONE"] * 2)
    assert naive_fire_events(frames, ["OPEN_PALM", "OPEN_PALM"]) == [event(0)]


def test_naive_never_fires_on_non_triggers():
    preds = ["FIST", "NONE", "NO HAND", "FIST"]
    assert naive_fire_events(make_frames(["NONE"] * 4), preds) == []


def test_naive_uses_custom_triggers():
    preds = ["NONE", "OPEN_PALM", "THUMBS_UP", "THUMBS_UP", "INDEX_POINT"]
    frames = make_frames(["NONE"] * len(preds))
    fired = naive_fire_events(frames, preds, frozenset({"THUMBS_UP", "INDEX_POINT"}))
    assert fired == [event(2, "THUMBS_UP"), event(4, "INDEX_POINT")]  # OPEN_PALM is ignored


# ---------------------------------------------------------------------------
# false_triggers
# ---------------------------------------------------------------------------
def test_every_event_is_false_without_attempts():
    frames = make_frames(["NONE"] * 10)
    events = [event(2), event(7)]
    assert false_triggers(events, frames, attempts=[]) == events


def test_event_inside_attempt_is_not_false():
    frames = make_frames(["OPEN_PALM"] * 10, intended="0011110000")
    assert false_triggers([event(4)], frames, find_attempts(frames)) == []


def test_event_in_grace_period_is_not_false():
    # Attempt ends on frame 5 (165 ms). Frame 9 is 297 ms: within 500 ms grace.
    frames = make_frames(["OPEN_PALM"] * 30, intended="001111" + "0" * 24)
    assert false_triggers([event(9)], frames, find_attempts(frames)) == []


def test_event_after_grace_period_is_false():
    # Attempt ends at 165 ms; frame 25 is 825 ms: more than 500 ms later.
    frames = make_frames(["OPEN_PALM"] * 30, intended="001111" + "0" * 24)
    assert false_triggers([event(25)], frames, find_attempts(frames)) == [event(25)]


def test_event_before_attempt_is_false():
    frames = make_frames(["OPEN_PALM"] * 10, intended="0000011110")
    assert false_triggers([event(1)], frames, find_attempts(frames)) == [event(1)]


# ---------------------------------------------------------------------------
# score_attempts
# ---------------------------------------------------------------------------
def test_hit_records_delay():
    # Attempt starts on frame 2 (66 ms); fires on frame 6 (198 ms) -> 132 ms delay.
    frames = make_frames(["OPEN_PALM"] * 10, intended="0011111100")
    score = score_attempts([event(6)], frames, find_attempts(frames))
    assert (score.hits, score.wrong, score.missed) == (1, 0, 0)
    assert score.delays_ms == [132]


def test_no_event_is_a_miss():
    frames = make_frames(["OPEN_PALM"] * 10, intended="0011111100")
    score = score_attempts([], frames, find_attempts(frames))
    assert (score.hits, score.wrong, score.missed) == (0, 0, 1)
    assert score.delays_ms == []


def test_wrong_gesture_is_counted_as_wrong():
    frames = make_frames(["OPEN_PALM"] * 10, intended="0011111100")
    score = score_attempts([event(5, "INDEX_POINT")], frames, find_attempts(frames))
    assert (score.hits, score.wrong, score.missed) == (0, 1, 0)


def test_only_first_event_in_window_counts():
    frames = make_frames(["OPEN_PALM"] * 10, intended="0011111100")
    score = score_attempts([event(4), event(6, "INDEX_POINT")], frames, find_attempts(frames))
    assert (score.hits, score.wrong, score.missed) == (1, 0, 0)


def test_two_attempts_scored_separately():
    labels = ["OPEN_PALM"] * 5 + ["INDEX_POINT"] * 25 + ["NONE"] * 10
    intended = "01110" + "0" * 15 + "11110" + "0" * 15
    frames = make_frames(labels, intended)
    events = [event(3), event(22, "INDEX_POINT")]
    score = score_attempts(events, frames, find_attempts(frames))
    assert (score.hits, score.wrong, score.missed) == (2, 0, 0)
    assert score.delays_ms == [66, 66]

"""
Tests for summarise() in tools/measure_live.py. No webcam: we build fake
TrialResult rows by hand and check the counts and medians.

Run from the project root:   pytest -v tests/test_live.py
"""

from measure_live import CORRECT, MISSED, REST_FALSE, WRONG, TrialResult, summarise


def palm(outcome: str, cue_to_action: float | None = None, seen_to_action: float | None = None,
         spotify_ok: bool = True) -> TrialResult:
    """A cued OPEN_PALM trial. `fired` is filled in to match the outcome."""
    fired = {CORRECT: "OPEN_PALM", WRONG: "INDEX_POINT", MISSED: None}[outcome]
    return TrialResult(1, "OPEN_PALM", outcome, fired=fired, cue_to_action_ms=cue_to_action,
                       seen_to_action_ms=seen_to_action, spotify_ok=spotify_ok)


def point(outcome: str, cue_to_action: float | None = None, seen_to_action: float | None = None) -> TrialResult:
    fired = {CORRECT: "INDEX_POINT", WRONG: "OPEN_PALM", MISSED: None}[outcome]
    return TrialResult(1, "INDEX_POINT", outcome, fired=fired, cue_to_action_ms=cue_to_action,
                       seen_to_action_ms=seen_to_action)


def rest_false() -> TrialResult:
    return TrialResult(1, "REST", REST_FALSE, fired="OPEN_PALM")


def test_counts_per_gesture():
    results = [palm(CORRECT, 700, 240), palm(CORRECT, 800, 250), palm(WRONG, 600), palm(MISSED),
               point(CORRECT, 900, 260), point(MISSED)]
    s = summarise(results)
    assert s["OPEN_PALM"]["tries"] == 4
    assert s["OPEN_PALM"]["correct"] == 2
    assert s["OPEN_PALM"]["wrong"] == 1
    assert s["OPEN_PALM"]["missed"] == 1
    assert s["INDEX_POINT"]["tries"] == 2
    assert s["INDEX_POINT"]["correct"] == 1
    assert s["INDEX_POINT"]["missed"] == 1


def test_all_adds_up_both_gestures():
    results = [palm(CORRECT, 700, 240), palm(WRONG, 600), point(CORRECT, 900, 260), point(MISSED)]
    s = summarise(results)
    assert s["ALL"]["tries"] == 4
    assert s["ALL"]["correct"] == 2
    assert s["ALL"]["wrong"] == 1
    assert s["ALL"]["missed"] == 1


def test_rest_false_triggers_are_ignored():
    results = [palm(CORRECT, 700, 240), rest_false(), rest_false()]
    s = summarise(results)
    assert "REST" not in s
    assert s["ALL"]["tries"] == 1


def test_medians_use_only_correct_trials():
    # The WRONG trial's 100 ms must not pull the median down.
    results = [palm(CORRECT, 700, 240), palm(CORRECT, 900, 260), palm(CORRECT, 800, 250), palm(WRONG, 100, 50)]
    s = summarise(results)
    assert s["OPEN_PALM"]["median_cue_to_action_ms"] == 800
    assert s["OPEN_PALM"]["median_seen_to_action_ms"] == 250


def test_all_median_pools_both_gestures():
    results = [palm(CORRECT, 600, 200), palm(CORRECT, 700, 220), point(CORRECT, 1000, 300)]
    s = summarise(results)
    assert s["ALL"]["median_cue_to_action_ms"] == 700
    assert s["ALL"]["median_seen_to_action_ms"] == 220


def test_median_is_none_without_correct_trials():
    s = summarise([point(MISSED), point(WRONG, 500)])
    assert s["INDEX_POINT"]["median_cue_to_action_ms"] is None
    assert s["INDEX_POINT"]["median_seen_to_action_ms"] is None


def test_spotify_fail_counts_correct_trials_marked_x():
    results = [palm(CORRECT, 700, 240, spotify_ok=False), palm(CORRECT, 800, 250), palm(MISSED)]
    s = summarise(results)
    assert s["OPEN_PALM"]["spotify_fail"] == 1
    assert s["ALL"]["spotify_fail"] == 1


def test_gesture_with_no_trials_is_left_out():
    s = summarise([palm(CORRECT, 700, 240)])
    assert "INDEX_POINT" not in s
    assert "OPEN_PALM" in s and "ALL" in s


# ---------------------------------------------------------------------------
# The ML run cues THUMBS_UP instead of OPEN_PALM
# ---------------------------------------------------------------------------
def thumb(outcome: str, cue_to_action: float | None = None, seen_to_action: float | None = None) -> TrialResult:
    fired = {CORRECT: "THUMBS_UP", WRONG: "INDEX_POINT", MISSED: None}[outcome]
    return TrialResult(1, "THUMBS_UP", outcome, fired=fired, cue_to_action_ms=cue_to_action,
                       seen_to_action_ms=seen_to_action)


def test_ml_targets_are_reported():
    from measure_live import TARGETS_BY_CLASSIFIER

    results = [thumb(CORRECT, 900, 400), thumb(MISSED), point(CORRECT, 800, 300)]
    s = summarise(results, TARGETS_BY_CLASSIFIER["ml"])
    assert s["THUMBS_UP"]["tries"] == 2 and s["THUMBS_UP"]["correct"] == 1
    assert s["INDEX_POINT"]["correct"] == 1
    assert s["ALL"]["tries"] == 3
    assert "OPEN_PALM" not in s


def test_cued_gestures_match_the_trigger_sets():
    # Every cued gesture must be able to fire in that mode, or every trial would be "missed".
    from controller.control import TRIGGER_GESTURES
    from controller.main import ML_TRIGGER_GESTURES
    from measure_live import TARGETS_BY_CLASSIFIER

    assert set(TARGETS_BY_CLASSIFIER["rules"]) == TRIGGER_GESTURES
    assert set(TARGETS_BY_CLASSIFIER["ml"]) == ML_TRIGGER_GESTURES

"""
Tests for make_classifier() in controller/main.py: which classifier and which
trigger gestures each --classifier option gives, and the command-line defaults. No webcam.

Run from the project root:   pytest -v tests/test_main.py
"""

from pathlib import Path

import pytest

from controller.control import TRIGGER_GESTURES
from controller.gestures import classify_gesture
from controller.main import ML_TRIGGER_GESTURES, make_classifier, parse_args
from ml.predict import MODEL_PATH


def test_rules_mode_is_unchanged():
    classify, triggers = make_classifier("rules")
    assert classify is classify_gesture
    assert triggers == TRIGGER_GESTURES == {"OPEN_PALM", "INDEX_POINT"}


def test_ml_triggers_swap_palm_for_thumbs_up():
    assert ML_TRIGGER_GESTURES == {"THUMBS_UP", "INDEX_POINT"}
    assert "OPEN_PALM" not in ML_TRIGGER_GESTURES


@pytest.mark.skipif(not Path(MODEL_PATH).exists(), reason="no trained model: run python -m ml.train")
def test_ml_mode_returns_a_working_classifier():
    classify, triggers = make_classifier("ml")
    assert triggers == ML_TRIGGER_GESTURES

    class P:  # stands in for a MediaPipe landmark
        def __init__(self, x: float, y: float) -> None:
            self.x, self.y, self.z = x, y, 0.0

    # An upright, roughly hand-shaped set of points: any valid label is fine,
    # we only check the call works and gives one of the five classes.
    hand = [P(0.5, 0.8)] + [P(0.4 + 0.01 * i, 0.7 - 0.02 * i) for i in range(20)]
    assert classify(hand) in {"OPEN_PALM", "INDEX_POINT", "FIST", "THUMBS_UP", "NONE"}


def test_unknown_classifier_is_an_error():
    with pytest.raises(ValueError):
        make_classifier("magic")


def test_defaults_are_ml_with_dial():
    args = parse_args([])
    assert args.classifier == "ml"
    assert args.dial is True
    assert args.dry_run is False


def test_dial_and_rules_can_be_turned_off():
    args = parse_args(["--classifier", "rules", "--no-dial"])
    assert args.classifier == "rules"
    assert args.dial is False


def test_old_dial_flag_still_works():
    # Commands logged in results.md use --classifier ml --dial.
    args = parse_args(["--classifier", "ml", "--dial"])
    assert args.classifier == "ml" and args.dial is True

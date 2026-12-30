"""
Tests for the gesture -> key mapping. These NEVER press a real key.

perform_action() takes a `press` function as an argument. Here we pass a fake
one that just writes down which key it was asked to press, so we can check
the behaviour without Spotify skipping tracks while pytest runs.

Run from the project root:   pytest -v tests/test_actions.py
"""

import pyautogui

from controller.actions import GESTURE_TO_KEY, perform_action
from controller.control import TRIGGER_GESTURES


class FakePress:
    """Stands in for pyautogui.press: records the keys instead of pressing them."""

    def __init__(self) -> None:
        self.keys: list[str] = []

    def __call__(self, key: str) -> None:
        self.keys.append(key)


# ---------------------------------------------------------------------------
# The mapping itself
# ---------------------------------------------------------------------------
def test_open_palm_is_play_pause():
    assert GESTURE_TO_KEY.get("OPEN_PALM") == "playpause"


def test_index_point_is_next_track():
    assert GESTURE_TO_KEY.get("INDEX_POINT") == "nexttrack"


def test_fist_is_not_mapped():
    """Fist is the neutral pose: it must never press anything."""
    assert "FIST" not in GESTURE_TO_KEY


def test_every_trigger_gesture_has_a_key():
    """If the controller can confirm it, there should be a key for it."""
    for gesture in TRIGGER_GESTURES:
        assert gesture in GESTURE_TO_KEY, gesture


def test_every_key_is_a_real_pyautogui_key():
    """A typo like 'play_pause' would silently do nothing in pyautogui."""
    for key in GESTURE_TO_KEY.values():
        assert key in pyautogui.KEYBOARD_KEYS, key


# ---------------------------------------------------------------------------
# perform_action()
# ---------------------------------------------------------------------------
def test_live_presses_the_key_once_and_returns_it():
    fake = FakePress()
    assert perform_action("OPEN_PALM", dry_run=False, press=fake) == "playpause"
    assert fake.keys == ["playpause"]


def test_live_next_track():
    fake = FakePress()
    assert perform_action("INDEX_POINT", dry_run=False, press=fake) == "nexttrack"
    assert fake.keys == ["nexttrack"]


def test_dry_run_returns_the_key_but_presses_nothing():
    fake = FakePress()
    assert perform_action("OPEN_PALM", dry_run=True, press=fake) == "playpause"
    assert fake.keys == []


def test_unmapped_gestures_press_nothing_and_return_none():
    for gesture in ["FIST", "NONE", "NO HAND", "SOMETHING_NEW"]:
        for dry_run in [True, False]:
            fake = FakePress()
            assert perform_action(gesture, dry_run=dry_run, press=fake) is None, gesture
            assert fake.keys == [], gesture


def test_every_trigger_has_a_key_in_both_modes():
    # Catches label typos (e.g. "THUMB_UP" vs "THUMBS_UP"): a trigger with no key
    # would fire and then do nothing, silently.
    from controller.main import ML_TRIGGER_GESTURES

    for gesture in TRIGGER_GESTURES | ML_TRIGGER_GESTURES:
        assert gesture in GESTURE_TO_KEY, f"{gesture} can fire but has no key"


def test_mapping_uses_only_real_labels():
    labels = {"OPEN_PALM", "INDEX_POINT", "FIST", "THUMBS_UP", "NONE"}
    assert set(GESTURE_TO_KEY) <= labels, f"unknown label(s): {set(GESTURE_TO_KEY) - labels}"

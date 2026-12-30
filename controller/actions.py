"""
Actuation: confirmed gesture -> Windows media key.

Windows sends media keys (play/pause, next track, ...) to whichever app is
playing media, so Spotify reacts even when its window is not in front.
PyAutoGUI "presses" the key as if on a real keyboard.
"""

from collections.abc import Callable

import pyautogui

# PyAutoGUI's FAIL-SAFE: if the mouse is in a screen corner when PyAutoGUI is
# about to act, it stops the program with an error. On by default; set
# explicitly so nobody turns it off by accident.
pyautogui.FAILSAFE = True

# FIST is the neutral pose, so it has no key.
GESTURE_TO_KEY: dict[str, str] = {
    "OPEN_PALM": "playpause",
    "INDEX_POINT": "nexttrack",
    "THUMBS_UP": "playpause",
}


def perform_action(
    gesture: str,
    dry_run: bool,
    press: Callable[[str], None] = pyautogui.press,
) -> str | None:
    """Press the key mapped to `gesture` (unless dry_run) and return its name.

    Args:
        gesture: a confirmed gesture from GestureController.update().
        dry_run: if True, don't press anything; just report the key.
        press:   the function that presses a key. Tests pass a fake one that
                 only records the call ("dependency injection").

    Returns:
        The key name if the gesture has a mapping (pressed or not), else None
        (and nothing is pressed).
    """
    key = GESTURE_TO_KEY.get(gesture)
    if key is None:
        return None
    if not dry_run:
        press(key)
    return key

"""
Tests for GestureController (the state machine) — no webcam, no waiting.

The trick: update() takes the current time as an argument (`now`), so the
tests can pass made-up times. "Wait 2 seconds" is just "pass a number 2.0
bigger" — the test still runs instantly. This is called INJECTING the clock.

Run from the project root:   pytest -v
"""

from controller.control import (
    COOLDOWN,
    DEBOUNCE_FRAMES,
    DEBOUNCE_MS,
    DETECTING,
    IDLE,
    REQUIRE_RELEASE,
    GestureController,
)

FPS = 30  # pretend the camera runs at 30 frames per second

# These tests check the LOGIC (counting, resetting, cooldown, re-arming), so
# they fix the debounce at 5 frames instead of using the chosen default.
# That way changing DEBOUNCE_FRAMES later doesn't break them.
N = 5


def feed(controller: GestureController, gestures: list[str], start: float = 0.0, fps: float = FPS) -> list[str]:
    """Send a list of per-frame gestures into the controller, one every 1/fps s
    (1/30 s unless told otherwise).

    Returns the list of actions that fired (usually empty or one item).
    """
    actions = []
    for i, gesture in enumerate(gestures):
        action = controller.update(gesture, start + i / fps)
        if action is not None:
            actions.append(action)
    return actions


# ---------------------------------------------------------------------------
# IDLE and DETECTING
# ---------------------------------------------------------------------------
def test_starts_idle():
    assert GestureController().state == IDLE


def test_chosen_settings():
    """The values picked from the test-set replay (results.md, Control logic)."""
    assert DEBOUNCE_FRAMES == 8
    assert GestureController().debounce_frames == 8
    assert REQUIRE_RELEASE is True


def test_one_frame_starts_detecting_but_does_not_fire():
    c = GestureController(debounce_frames=N)
    assert feed(c, ["OPEN_PALM"]) == []
    assert c.state == DETECTING
    assert c.candidate == "OPEN_PALM"
    assert c.count == 1


def test_four_frames_is_not_enough():
    c = GestureController(debounce_frames=N)
    assert feed(c, ["OPEN_PALM"] * 4) == []
    assert c.state == DETECTING
    assert c.count == 4


def test_five_frames_in_a_row_fires_once():
    c = GestureController(debounce_frames=N)
    assert feed(c, ["OPEN_PALM"] * 5) == ["OPEN_PALM"]
    assert c.state == COOLDOWN


def test_fires_on_exactly_the_fifth_frame():
    c = GestureController(debounce_frames=N)
    results = [c.update("INDEX_POINT", i / FPS) for i in range(5)]
    assert results == [None, None, None, None, "INDEX_POINT"]


def test_non_trigger_gestures_never_fire():
    c = GestureController(debounce_frames=N)
    assert feed(c, ["FIST"] * 10 + ["NONE"] * 10 + ["NO HAND"] * 10) == []
    assert c.state == IDLE


def test_interruption_by_non_trigger_goes_back_to_idle():
    c = GestureController(debounce_frames=N)
    assert feed(c, ["OPEN_PALM"] * 4 + ["NONE"]) == []
    assert c.state == IDLE


def test_switching_trigger_gesture_restarts_the_count():
    c = GestureController(debounce_frames=N)
    assert feed(c, ["OPEN_PALM"] * 3 + ["INDEX_POINT"]) == []
    assert c.state == DETECTING
    assert c.candidate == "INDEX_POINT"
    assert c.count == 1


def test_flicker_does_not_fire():
    """A one-frame wrong answer in the middle resets the count."""
    c = GestureController(debounce_frames=N)
    assert feed(c, ["OPEN_PALM", "OPEN_PALM", "NONE", "OPEN_PALM", "OPEN_PALM"]) == []


# ---------------------------------------------------------------------------
# COOLDOWN
# ---------------------------------------------------------------------------
def test_holding_the_gesture_does_not_fire_again_during_cooldown():
    c = GestureController(debounce_frames=N)
    # ~1.3 seconds of holding the palm up: fires once, then cooldown blocks it.
    assert feed(c, ["OPEN_PALM"] * 40) == ["OPEN_PALM"]
    assert c.state == COOLDOWN


def test_still_in_cooldown_just_before_it_ends():
    c = GestureController(debounce_frames=N)
    feed(c, ["OPEN_PALM"] * 5)  # fires at t = 4/30 ≈ 0.133 s
    c.update("NONE", 1.5)  # only ~1.37 s later
    assert c.state == COOLDOWN


def test_back_to_idle_after_cooldown():
    c = GestureController(debounce_frames=N)
    feed(c, ["OPEN_PALM"] * 5)  # fires at ≈ 0.133 s
    c.update("NONE", 2.0)  # ~1.87 s later -> cooldown is over
    assert c.state == IDLE


def test_can_fire_again_after_cooldown():
    c = GestureController(debounce_frames=N)
    assert feed(c, ["OPEN_PALM"] * 5) == ["OPEN_PALM"]
    # Two seconds later, point for a few frames: should fire exactly once.
    assert feed(c, ["INDEX_POINT"] * 7, start=2.0) == ["INDEX_POINT"]


def test_custom_settings_are_used():
    c = GestureController(debounce_frames=2, cooldown_seconds=0.5)
    assert feed(c, ["OPEN_PALM"] * 2) == ["OPEN_PALM"]
    c.update("NONE", 1.0)
    assert c.state == IDLE


# ---------------------------------------------------------------------------
# Re-arm rule: (a) re-fire (default) vs (b) require_release
#
# Timeline used below: 5 palm frames fire at t = 4/30 ≈ 0.133 s, so the
# cooldown ends at ≈ 1.633 s.
# ---------------------------------------------------------------------------
def test_require_release_is_off_by_default():
    assert GestureController().require_release is False


def test_default_refires_while_held():
    """(a) re-fire: holding the palm for 3 s fires again after the cooldown."""
    c = GestureController(debounce_frames=N)
    assert feed(c, ["OPEN_PALM"] * 90) == ["OPEN_PALM", "OPEN_PALM"]


def test_release_holding_fires_only_once():
    """(b) release: holding the palm for 3 s fires once, then waits."""
    c = GestureController(debounce_frames=N, require_release=True)
    assert feed(c, ["OPEN_PALM"] * 90) == ["OPEN_PALM"]
    assert c.state == COOLDOWN  # time is up, but the hand was never lowered


def test_release_rearms_after_non_trigger():
    c = GestureController(debounce_frames=N, require_release=True)
    feed(c, ["OPEN_PALM"] * 5)
    c.update("NONE", 2.0)  # cooldown over AND hand lowered
    assert c.state == IDLE
    assert feed(c, ["OPEN_PALM"] * 5, start=2.1) == ["OPEN_PALM"]


def test_release_during_cooldown_counts():
    """Lowering the hand while the cooldown is still running is enough."""
    c = GestureController(debounce_frames=N, require_release=True)
    feed(c, ["OPEN_PALM"] * 5)
    c.update("NONE", 0.5)  # released during the cooldown
    assert c.state == COOLDOWN  # ...but the time isn't up yet
    # At 2.0 s the time is up and the hand was released: the first frame goes
    # back to IDLE (and is ignored, like any COOLDOWN frame), then 5 more fire.
    assert feed(c, ["OPEN_PALM"] * 7, start=2.0) == ["OPEN_PALM"]


def test_release_still_waits_for_the_cooldown_time():
    c = GestureController(debounce_frames=N, require_release=True)
    feed(c, ["OPEN_PALM"] * 5)
    c.update("NONE", 0.5)
    c.update("NONE", 1.0)  # released, but only ~0.87 s after firing
    assert c.state == COOLDOWN


def test_release_fist_and_no_hand_also_count():
    for release_gesture in ["FIST", "NO HAND"]:
        c = GestureController(debounce_frames=N, require_release=True)
        feed(c, ["OPEN_PALM"] * 5)
        c.update(release_gesture, 2.0)
        assert c.state == IDLE, release_gesture


def test_release_switching_trigger_is_not_a_release():
    """Palm fires, then the hand changes straight to a point and holds it:
    no second action, because the hand was never lowered."""
    c = GestureController(debounce_frames=N, require_release=True)
    feed(c, ["OPEN_PALM"] * 5)
    assert feed(c, ["INDEX_POINT"] * 90, start=0.2) == []
    assert c.state == COOLDOWN


def test_release_applies_again_after_rearming():
    """After a release and a second action, holding still gives only one."""
    c = GestureController(debounce_frames=N, require_release=True)
    feed(c, ["OPEN_PALM"] * 5)
    c.update("NONE", 2.0)
    assert feed(c, ["OPEN_PALM"] * 90, start=2.1) == ["OPEN_PALM"]


def test_release_does_not_change_flicker_rejection():
    """require_release only changes re-arming, not the debounce."""
    c = GestureController(debounce_frames=N, require_release=True)
    assert feed(c, ["OPEN_PALM", "OPEN_PALM", "NONE", "OPEN_PALM", "OPEN_PALM"]) == []


# ---------------------------------------------------------------------------
# Time-based debounce (debounce_ms)
#
# The same gesture must be held continuously for debounce_ms, however many
# frames that takes. Frame i arrives at time i / fps, so with 220 ms:
#   30 FPS: frame 7 is at 233 ms  -> fires on the 8th frame (like 8 frames)
#   10 FPS: frame 3 is at 300 ms  -> fires on the 4th frame (not the 8th!)
# ---------------------------------------------------------------------------
MS = 220


def test_chosen_debounce_ms():
    assert DEBOUNCE_MS == 220


def test_debounce_ms_is_off_by_default():
    assert GestureController().debounce_ms is None


def test_ms_at_30fps_fires_on_the_eighth_frame():
    c = GestureController(debounce_ms=MS)
    results = [c.update("OPEN_PALM", i / 30) for i in range(8)]
    assert results == [None] * 7 + ["OPEN_PALM"]


def test_ms_at_10fps_fires_on_the_fourth_frame():
    """The whole point: in dim light (~10 FPS) it still fires after ~220 ms,
    not after 8 frames (= 700 ms)."""
    c = GestureController(debounce_ms=MS)
    results = [c.update("OPEN_PALM", i / 10) for i in range(4)]
    assert results == [None, None, None, "OPEN_PALM"]


def test_ms_ignores_debounce_frames():
    """With debounce_ms set, 3 frames at 10 FPS (200 ms) is not enough, even
    though debounce_frames=2 would have fired."""
    c = GestureController(debounce_frames=2, debounce_ms=MS)
    assert feed(c, ["OPEN_PALM"] * 3, fps=10) == []


def test_ms_many_fast_frames_are_not_enough_before_the_time():
    """At 120 FPS, 26 frames is only 208 ms: not yet. Frame 27 (225 ms) fires."""
    c = GestureController(debounce_ms=MS)
    results = [c.update("OPEN_PALM", i / 120) for i in range(28)]
    assert results[:27] == [None] * 27
    assert results[27] == "OPEN_PALM"


def test_ms_interruption_restarts_the_timer():
    c = GestureController(debounce_ms=MS)
    # Palm for 200 ms, one NONE frame, then palm again from t = 0.3 s.
    assert feed(c, ["OPEN_PALM"] * 7 + ["NONE"]) == []
    assert c.update("OPEN_PALM", 0.30) is None  # timer starts again here
    assert c.update("OPEN_PALM", 0.45) is None  # only 150 ms
    assert c.update("OPEN_PALM", 0.53) == "OPEN_PALM"  # 230 ms


def test_ms_switching_trigger_restarts_the_timer():
    c = GestureController(debounce_ms=MS)
    assert feed(c, ["OPEN_PALM"] * 6) == []  # palm 0 .. 167 ms
    assert c.update("INDEX_POINT", 0.20) is None  # point starts at 200 ms
    assert c.update("INDEX_POINT", 0.40) is None  # only 200 ms of pointing
    assert c.update("INDEX_POINT", 0.43) == "INDEX_POINT"  # 230 ms


def test_ms_timer_restarts_after_rearming():
    """After a cooldown, a new gesture needs its own full 220 ms."""
    c = GestureController(debounce_ms=MS, require_release=True)
    feed(c, ["OPEN_PALM"] * 8)  # fires at ~233 ms
    c.update("NONE", 2.0)  # released and cooldown over -> IDLE
    assert c.state == IDLE
    assert c.update("OPEN_PALM", 2.10) is None  # timer starts here
    assert c.update("OPEN_PALM", 2.25) is None  # 150 ms
    assert c.update("OPEN_PALM", 2.33) == "OPEN_PALM"  # 230 ms


def test_ms_flicker_still_rejected():
    c = GestureController(debounce_ms=MS)
    assert feed(c, ["OPEN_PALM"] * 4 + ["NONE"] + ["OPEN_PALM"] * 4) == []


def test_ms_holding_fires_once_with_release():
    c = GestureController(debounce_ms=MS, require_release=True)
    assert feed(c, ["OPEN_PALM"] * 90) == ["OPEN_PALM"]


def test_ms_status_text_shows_milliseconds():
    c = GestureController(debounce_ms=MS)
    c.update("OPEN_PALM", 1.0)
    c.update("OPEN_PALM", 1.1)
    assert c.status_text(1.1) == "DETECTING OPEN_PALM 100/220 ms"


# ---------------------------------------------------------------------------
# Custom trigger gestures (THUMBS_UP with the ML classifier)
# ---------------------------------------------------------------------------
THUMB_TRIGGERS = {"THUMBS_UP", "INDEX_POINT"}


def test_default_triggers_are_unchanged():
    c = GestureController(debounce_frames=N)
    assert c.trigger_gestures == {"OPEN_PALM", "INDEX_POINT"}
    assert feed(c, ["THUMBS_UP"] * 10) == []  # not a trigger by default


def test_custom_trigger_fires():
    c = GestureController(debounce_frames=N, trigger_gestures=THUMB_TRIGGERS)
    assert feed(c, ["THUMBS_UP"] * N) == ["THUMBS_UP"]


def test_gesture_left_out_of_custom_set_never_fires():
    c = GestureController(debounce_frames=N, trigger_gestures=THUMB_TRIGGERS)
    assert feed(c, ["OPEN_PALM"] * 10) == []
    assert c.state == IDLE


def test_left_out_gesture_resets_detecting():
    # With OPEN_PALM no longer a trigger, it interrupts a thumbs-up like NONE does.
    c = GestureController(debounce_frames=N, trigger_gestures=THUMB_TRIGGERS)
    assert feed(c, ["THUMBS_UP"] * (N - 1) + ["OPEN_PALM"] + ["THUMBS_UP"] * (N - 1)) == []


def test_left_out_gesture_counts_as_a_release():
    c = GestureController(debounce_frames=N, require_release=True, trigger_gestures=THUMB_TRIGGERS)
    first = feed(c, ["THUMBS_UP"] * N)
    # Cooldown passes while an open palm (now a non-trigger) is shown: that's a release.
    feed(c, ["OPEN_PALM"] * 60, start=N / FPS)
    second = feed(c, ["THUMBS_UP"] * N, start=N / FPS + 2.0)
    assert first == ["THUMBS_UP"] and second == ["THUMBS_UP"]


def test_custom_set_is_not_shared_between_controllers():
    a = GestureController(trigger_gestures=THUMB_TRIGGERS)
    b = GestureController()
    assert a.trigger_gestures != b.trigger_gestures

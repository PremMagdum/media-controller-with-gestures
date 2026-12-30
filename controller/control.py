"""
Control logic: turn a flickering per-frame gesture into stable, intentional actions.

The classifier answers ~30 times a second and is sometimes wrong for a frame or
two. This state machine sits between it and the keyboard:

    IDLE       waiting for a trigger gesture.
    DETECTING  a trigger gesture has been seen; it must stay the same, without
               a break, for the debounce (220 ms live, or N frames).
    COOLDOWN   an action just fired; ignore gestures for 1.5 s and, with
               require_release, until the hand shows a non-trigger.

Settings were chosen on the fixed test set and live runs: see results.md.
"""

# Chosen from the test-set replay (results.md, Control logic): 8 frames had the fewest
# false triggers (16.2/min vs 21.6 at 5) with no extra misses, for ~110 ms
# more delay.
DEBOUNCE_FRAMES = 8
# Time-based debounce used by the live app (chosen after the live tests). Live, 8 frames
# took 234 ms at 30 FPS but 687 ms at 10 FPS (desk lamp only). 220 ms is between
# 6 gaps (200 ms) and 7 gaps (233 ms) at 30 FPS, so in good light it still fires
# on the 8th frame; in low light the control-logic delay fell to 297 ms.
DEBOUNCE_MS = 220
COOLDOWN_SECONDS = 1.5
# Re-arm rule (b) release. With (a) re-fire, a held palm re-toggled play/pause
# every ~1.7 s (20 fires vs 3 on the held clip).
REQUIRE_RELEASE = True

# Default gestures that can trigger an action. FIST is deliberately NOT here: it's the
# neutral "reset" pose. "NONE" and "NO HAND" aren't here either.
# Pass trigger_gestures=... to GestureController to use a different set (e.g.
# THUMBS_UP with the ML classifier) without changing this default.
TRIGGER_GESTURES = frozenset({"OPEN_PALM", "INDEX_POINT"})

IDLE = "IDLE"
DETECTING = "DETECTING"
COOLDOWN = "COOLDOWN"


class GestureController:
    """A state machine that decides when a gesture has *really* happened.

    Usage, once per frame:
        action = controller.update(gesture, time.monotonic())
        if action is not None:
            ...do something...

    The class defaults count frames (debounce_ms=None) so the logic tests stay
    simple; the live app passes debounce_ms=DEBOUNCE_MS and require_release=True.
    """

    def __init__(
        self,
        debounce_frames: int = DEBOUNCE_FRAMES,
        cooldown_seconds: float = COOLDOWN_SECONDS,
        require_release: bool = False,
        debounce_ms: float | None = None,
        trigger_gestures: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.debounce_frames = debounce_frames
        self.cooldown_seconds = cooldown_seconds
        # Debounce rule. None = count FRAMES (debounce_frames in a row).
        # A number = count TIME: the candidate must be held continuously for
        # this many milliseconds; debounce_frames is then ignored.
        self.debounce_ms = debounce_ms
        # Re-arm rule. False = (a) "re-fire": after the cooldown, a gesture still
        # held can fire again. True = (b) "release": after firing, the hand must
        # show a non-trigger (NONE, FIST, NO HAND) before it can fire again, so
        # holding a gesture gives exactly one action, like a physical button.
        self.require_release = require_release
        # Which gestures can fire. None = the default TRIGGER_GESTURES. Anything
        # not in this set (e.g. FIST, NONE, NO HAND) is a non-trigger: it resets
        # DETECTING and counts as a release.
        self.trigger_gestures = frozenset(trigger_gestures) if trigger_gestures is not None else TRIGGER_GESTURES

        # The machine's memory:
        self.state: str = IDLE
        self.candidate: str | None = None  # gesture being counted in DETECTING
        self.count: int = 0  # frames in a row we've seen `candidate`
        self.detect_start: float = 0.0  # time (s) of the first frame of the current candidate
        self.cooldown_until: float = 0.0  # time (s) when COOLDOWN ends
        self.released: bool = True  # non-trigger seen since the last action? (require_release only)

    def update(self, gesture: str, now: float) -> str | None:
        """Feed in one frame's gesture; return the gesture on the ONE frame it's confirmed.

        Args:
            gesture: this frame's label from classify_gesture(), or "NO HAND".
            now: the current time in seconds. The live loop passes
                 time.monotonic(); tests pass made-up numbers ("injected clock").

        IDLE:      a trigger -> DETECTING (candidate = gesture, count = 1).
        DETECTING: same gesture -> count up; held long enough -> FIRE (COOLDOWN).
                   other trigger -> restart counting that one.
                   anything else (NONE, FIST, NO HAND) -> IDLE.
        COOLDOWN:  back to IDLE when the time is up (and, with require_release,
                   a non-trigger has been seen since firing). Palm -> point is
                   NOT a release.
        """
        # idle: what happens when gesture first appears
        if self.state == IDLE:
            if gesture in self.trigger_gestures:
                self.state = DETECTING
                self.candidate = gesture
                self.count = 1
                self.detect_start = now
            # else: stay in IDLE

        # Detecting: count how many frames in a row have the same gesture.
        elif self.state == DETECTING:
            if gesture == self.candidate:
                self.count += 1

                if self.debounce_ms is not None:
                    held_enough = (now - self.detect_start) * 1000 >= self.debounce_ms
                else:
                    held_enough = self.count >= self.debounce_frames

                if held_enough:
                    self.state = COOLDOWN
                    self.cooldown_until = now + self.cooldown_seconds
                    self.released = False
                    return self.candidate
            elif gesture in self.trigger_gestures:
                self.candidate = gesture
                self.count = 1
                self.detect_start = now
            else:
                self.state = IDLE
                self.candidate = None
                self.count = 0

        # cooldown: wait for the timer (and, with require_release, for the hand to drop)
        elif self.state == COOLDOWN:
            if gesture not in self.trigger_gestures:
                self.released = True
            if now >= self.cooldown_until and (not self.require_release or self.released):
                self.state = IDLE
                self.candidate = None
                self.count = 0

        return None  # no action this frame

    def status_text(self, now: float) -> str:
        """E.g. 'IDLE', 'DETECTING OPEN_PALM 3/8', 'DETECTING OPEN_PALM 120/220 ms'
        or 'COOLDOWN 0.8s'."""
        if self.state == DETECTING:
            if self.debounce_ms is not None:
                held_ms = (now - self.detect_start) * 1000
                return f"DETECTING {self.candidate} {held_ms:.0f}/{self.debounce_ms:.0f} ms"
            return f"DETECTING {self.candidate} {self.count}/{self.debounce_frames}"
        if self.state == COOLDOWN:
            remaining = self.cooldown_until - now
            if remaining <= 0 and self.require_release and not self.released:
                return "COOLDOWN: lower your hand to re-arm"
            return f"COOLDOWN {max(0.0, remaining):.1f}s"
        return self.state

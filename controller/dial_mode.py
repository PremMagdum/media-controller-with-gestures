"""
Dial mode: decide WHEN the hand is a volume dial and when it's for gestures.

The problem: the dial reads the thumb-index distance on every frame, and the gesture
controller reads the hand pose on every frame. If both run together, turning the volume
can fire play/pause, and a gesture can change the volume. So the app is in ONE mode at a time:

    GESTURES  normal: gestures can fire, the volume is untouched.
    ENTERING  a pinch (distance < pinch_enter) has started; it must be held, without a
              break, for enter_ms. Gestures are already ignored here, because the gesture
              debounce (220 ms) is shorter than enter_ms and could fire first.
    DIAL      the pinch distance controls the volume. Gestures are ignored.
              Leave when the hand (or the dial pose) has been gone for more than lost_ms,
              or when the pinch distance hasn't moved by more than idle_move for idle_seconds.

The DIAL POSE (redesign, results.md "Dial mode redesign"): a pinch distance alone isn't
enough, because in a fist or a relaxed hand the thumb tip rests on the curled index tip
(42-66% of fist frames are "pinch-close"). So the pose also needs the middle, ring and pinky
fingers EXTENDED, like an "OK" sign: is_dial_pose(). The caller passes the result to
update() as pose_ok. pose_ok defaults to True, which gives the original distance-only design.

Re-arm ("release", the same idea as REQUIRE_RELEASE in control.py): after leaving DIAL,
a new pinch can't start ENTERING until the fingers have opened past pinch_release (or
the hand has left). Otherwise a hand that is still pinched would re-enter straight away.
pinch_release > pinch_enter is HYSTERESIS: two thresholds, so a distance wobbling around
one value can't flip the state back and forth. Analogy: a thermostat that turns the heating
on at 19 °C but off only at 21 °C.

Why not exit with a gesture (fist, open hand)? A pinch with the other fingers curled can be
classified as FIST, and opening the hand is "volume up". The exits here only use hand
present/absent, the dial pose (a geometry rule, not the classifier), the distance and time.

Tests:   pytest -v tests/test_dial_mode.py

How the settings were chosen is logged in results.md (the "Dial mode" sections).
"""

from controller.gestures import FINGERS, is_finger_extended

GESTURES = "GESTURES"
ENTERING = "ENTERING"
DIAL = "DIAL"

# Events returned by update() on the ONE frame the mode changes (None otherwise).
ENTER_DIAL = "ENTER_DIAL"
EXIT_DIAL = "EXIT_DIAL"

# Pinch distances are in hand sizes (pinch_distance() in volume.py). The calibrated
# PINCH_CLOSED (fingers touching) is 0.2.
PINCH_ENTER = 0.3  # closer than this counts as "pinching"
PINCH_RELEASE = 0.5  # must open past this before a new pinch can start ENTERING
ENTER_MS = 300  # hold the dial pose this long to enter DIAL. Chosen by the pre-registered rule
# (results.md, "Dial mode redesign: results"): shortest hold with 0 accidental entries and no
# gesture lost. Margin is thin in dim light (longest accidental pinch ~280 ms); 500 ms is the fallback.
LOST_MS = 300  # hand or dial pose gone this long -> leave DIAL (rides over short dropouts)
IDLE_SECONDS = 1.2  # pinch hasn't moved for this long -> leave DIAL (was 2.0 in the logged live test)
IDLE_MOVE = 0.05  # a change in distance bigger than this counts as "moving"


class DialMode:
    """A small state machine: GESTURES -> ENTERING -> DIAL -> GESTURES.

    Usage, once per frame:
        event = dial_mode.update(distance, time.monotonic(), pose_ok)   # distance None = no hand
        if dial_mode.mode == GESTURES: ...run the gesture controller...
        if dial_mode.mode == DIAL:     ...run the volume dial...
    """

    def __init__(
        self,
        pinch_enter: float = PINCH_ENTER,
        pinch_release: float = PINCH_RELEASE,
        enter_ms: float = ENTER_MS,
        lost_ms: float = LOST_MS,
        idle_seconds: float = IDLE_SECONDS,
        idle_move: float = IDLE_MOVE,
    ) -> None:
        self.pinch_enter = pinch_enter
        self.pinch_release = pinch_release
        self.enter_ms = enter_ms
        self.lost_ms = lost_ms
        self.idle_seconds = idle_seconds
        self.idle_move = idle_move

        # The machine's memory:
        self.mode: str = GESTURES
        self.armed: bool = True  # may a pinch start ENTERING? False after leaving DIAL, until released
        self.enter_start: float = 0.0  # time (s) the current pinch started (ENTERING)
        self.last_seen: float = 0.0  # time (s) of the last frame with a hand IN THE DIAL POSE (DIAL)
        self.last_move: float = 0.0  # time (s) the distance last moved more than idle_move (DIAL)
        self.anchor: float = 0.0  # the distance at last_move; "moved" means |distance - anchor| > idle_move

    def update(self, distance: float | None, now: float, pose_ok: bool = True) -> str | None:
        """Feed one frame; return ENTER_DIAL or EXIT_DIAL on the frame the mode changes, else None.

        Args:
            distance: this frame's pinch_distance(), or None if no hand is visible.
            now: the current time in seconds (time.monotonic() live, made-up numbers in tests).
            pose_ok: is_dial_pose() for this frame (ignored when there's no hand). The default
                True keeps the original distance-only behaviour.

        Rules:
          Re-arm (check first, in every mode): no hand, or distance > pinch_release
              -> armed = True.
          GESTURES: armed, pose_ok and distance < pinch_enter -> ENTERING (enter_start = now).
          ENTERING: no hand, pose lost, or distance >= pinch_enter -> back to GESTURES.
                    still pinching and held for >= enter_ms -> DIAL, return ENTER_DIAL
                    (also set last_seen, last_move = now and anchor = distance).
          DIAL:     hand visible and pose_ok -> last_seen = now; if |distance - anchor| > idle_move,
                    then anchor = distance and last_move = now.
                    Leave (-> GESTURES, armed = False, return EXIT_DIAL) when
                    no hand or no dial pose for MORE than lost_ms (now - last_seen), or
                    no movement for at least idle_seconds (now - last_move).
          Order: do the re-arm check first, then the mode rules, so a frame that
          leaves DIAL ends with armed = False.
        """

        if distance is None or distance > self.pinch_release:
            self.armed = True

        hand = distance is not None  # True if a hand is visible

        if self.armed and self.mode == GESTURES and hand and distance < self.pinch_enter and pose_ok:
            self.mode = ENTERING
            self.enter_start = now
            return None

        elif self.mode == ENTERING:
            if not hand or distance >= self.pinch_enter or not pose_ok:
                self.mode = GESTURES
                return None
            elif now - self.enter_start >= self.enter_ms / 1000:
                self.mode = DIAL
                self.last_seen = now
                self.last_move = now
                self.anchor = distance
                return ENTER_DIAL

        elif self.mode == DIAL:
            if hand and pose_ok:
                self.last_seen = now
                if abs(distance - self.anchor) > self.idle_move:
                    self.anchor = distance
                    self.last_move = now

            if (now - self.last_seen > self.lost_ms / 1000) or (now - self.last_move >= self.idle_seconds):
                self.mode = GESTURES
                self.armed = False
                return EXIT_DIAL

        return None

    def status_text(self, now: float) -> str:
        """Short text for the overlay, e.g. 'ENTERING 0.3s', 'DIAL (idle 1.2s)'."""
        if self.mode == ENTERING:
            return f"ENTERING {now - self.enter_start:.1f}s / {self.enter_ms / 1000:.1f}s"
        if self.mode == DIAL:
            return f"DIAL (idle {now - self.last_move:.1f}s)"
        return GESTURES if self.armed else "GESTURES (open fingers to re-arm)"


def gesture_for_controller(gesture: str, mode: str) -> str:
    """What the gesture controller should see this frame, given the dial mode.

    The gate between the two state machines. In GESTURES mode the controller sees the real
    label. In ENTERING and DIAL it must not be able to fire, AND whatever it was counting
    (DETECTING) must be reset, so a gesture can't finish its debounce the moment dial mode ends.

    Args:
        gesture: this frame's label from the classifier (or "NO HAND").
        mode: DialMode.mode AFTER this frame's update().

    Returns:
        `gesture` in GESTURES mode, otherwise a NON-trigger label.
    """
    if mode == GESTURES:
        return gesture

    else:
        return "NONE"



def is_dial_pose(landmarks: list) -> bool:
    """True if the middle, ring and pinky fingers are all extended (the "OK sign" shape).

    The pinch itself (thumb tip close to index tip) is checked separately, by DialMode with
    the pinch distance. This only rules out the curled hands that look like a pinch: a fist
    or a relaxed hand, where those three fingers are folded.

    Uses the same rule as the gesture classifier: is_finger_extended(landmarks, tip, pip), with the
    (tip, pip) pairs from FINGERS in controller/gestures.py.
    """
    fingers_to_check = ["middle", "ring", "pinky"]
    for finger in fingers_to_check:
        tip, pip = FINGERS[finger]
        if not is_finger_extended(landmarks, tip, pip):
            return False
    return True

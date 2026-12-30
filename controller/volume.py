"""
Volume dial: thumb-index distance -> volume, smoothed.

    landmarks --pinch_distance()--> d (hand-size units)
              --distance_to_volume()--> target volume 0..1 (jumpy)
              --VolumeSmoother.update()--> volume to set (steady)

Ideas from control engineering:
  - Proportional mapping: the volume is proportional to how far apart your
    fingers are, between a "closed" and an "open" distance, clamped at 0 and 1.
  - Smoothing (exponential moving average, EMA): each frame the output moves only
    a FRACTION (alpha) of the way towards the target:
        output = output + alpha * (target - output)
    alpha = 1 -> no smoothing (follows every wobble); small alpha -> smooth but laggy.
    Analogy: a heavy door. A light push doesn't swing it; a steady push does.
  - Dead zone: ignore changes smaller than a threshold, so tiny wobbles while you hold
    still don't keep nudging the volume. Like the slack in an old steering wheel.

Tests:   pytest -v tests/test_volume.py tests/test_pickup.py tests/test_volume_dial_path.py
"""

import math

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9  # base knuckle of the middle finger

# Calibrated live with tools/volume_dial.py --dry-run (2026-12-10, see results.md),
# in hand-size units. Re-calibrate if the dial feels off for a different hand.
PINCH_CLOSED = 0.2  # distance treated as "fully closed" -> volume 0
PINCH_OPEN = 1.42  # distance treated as "fully open"   -> volume 1

ASPECT = 640/480  # width/height of the camera image, used to scale x vs y distances

def pinch_distance(landmarks: list) -> float:
    """Distance between thumb tip and index tip, divided by hand size.

    Args:
        landmarks: 21 points with .x .y (.z), e.g. MediaPipe's.

    Returns:
        A number that doesn't change when the hand moves closer to or further from the
        camera: about 0 when the tips touch, around 1-1.5 when spread wide.
    """

    thumb_to_index = math.hypot(
        ASPECT * (landmarks[THUMB_TIP].x - landmarks[INDEX_TIP].x),
        landmarks[THUMB_TIP].y - landmarks[INDEX_TIP].y
    )
    hand_size = math.hypot(
        ASPECT * (landmarks[MIDDLE_MCP].x - landmarks[WRIST].x),
        landmarks[MIDDLE_MCP].y - landmarks[WRIST].y
    )

    ratio = thumb_to_index / hand_size if hand_size > 0 else 0.0
    return ratio


def distance_to_volume(distance: float, closed: float = PINCH_CLOSED, open_: float = PINCH_OPEN) -> float:
    """Map a pinch distance to a volume from 0.0 to 1.0.

    closed or less -> 0.0, open_ or more -> 1.0, straight line in between.
    """

    if distance <= closed:
        return 0.0
    if distance >= open_:
        return 1.0

    return (distance - closed) / (open_ - closed)


class VolumeSmoother:
    """Exponential moving average plus a dead zone.

    Args:
        alpha: fraction of the gap to close each frame, 0 < alpha <= 1 (1 = no smoothing).
        dead_zone: ignore output changes smaller than this (0 = no dead zone).
    """

    def __init__(self, alpha: float = 0.3, dead_zone: float = 0.0) -> None:
        self.alpha = alpha
        self.dead_zone = dead_zone
        self.value: float | None = None  # the smoothed value; None until the first update
        self.output: float | None = None  # the last value actually SENT (only changes past the dead zone)

    def update(self, target: float) -> float:
        """Feed this frame's target volume; return the volume to set.

        Rules:
          - The FIRST call returns `target` itself (no slow ramp up from 0 when the hand
            appears: that would be a nasty surprise at start-up).
          - Otherwise move self.value a fraction alpha of the way towards target.
          - Only change self.output if the smoothed value has moved more than
            dead_zone away from it; return self.output.
        """

        if self.value is None:
            self.value = target
            self.output = target
            return target

        self.value += self.alpha * (target - self.value)
        if abs(self.value - self.output) > self.dead_zone:
            self.output = self.value

        return self.output

    def reset(self) -> None:
        """Forget the history (e.g. when the hand leaves the frame)."""
        self.value = None
        self.output = None


# ---------------------------------------------------------------------------
# Soft pickup: no volume jump when dial mode starts
# ---------------------------------------------------------------------------
# You ENTER dial mode with a pinch, so the raw target (distance_to_volume) is about 0 at
# that moment. Following it straight away would drop the volume to 0. A relative "clutch"
# (only changes in distance count) doesn't work either: from a pinch you can only open,
# so you could never turn the volume DOWN.
#
# Soft pickup (used by MIDI controllers, "pickup mode"): on entry the volume HOLDS where it
# is. It starts following the fingers only once the raw target reaches the current volume
# ("picks it up"): within PICKUP_TOLERANCE of it, or CROSSING it between two frames (a fast
# move can jump right over the tolerance band). After that it follows normally, up and down.
# Analogy: a dial whose pointer you must "catch" before it moves with your hand.
#
#   pinch -> DIAL:  target 0.05 ... 0.30 ... 0.48 [picked up at 0.50] ... 0.70 ... 0.35
#   volume:         0.50    0.50     0.50          0.50                    0.70     0.35

PICKUP_TOLERANCE = 0.05  # checked in the live test (results.md)


class SoftPickup:
    """Holds the volume on entry until the fingers "catch" it, then passes the target through.

    Usage (in DIAL mode, before the VolumeSmoother):
        pickup.engage(system_volume.get())      # on ENTER_DIAL
        aim = pickup.update(distance_to_volume(d))   # every DIAL frame
        out = smoother.update(aim)
    """

    def __init__(self, tolerance: float = PICKUP_TOLERANCE) -> None:
        self.tolerance = tolerance
        self.held: float = 0.0  # the volume when dial mode started
        self.picked_up: bool = False  # has the target caught the held volume yet?
        self.side: int = 0  # before pickup: +1 if the target was above `held`, -1 below, 0 = not seen yet

    def engage(self, current_volume: float) -> None:
        """Start a new dial session at the current system volume (call on ENTER_DIAL)."""
        self.held = current_volume
        self.picked_up = False
        self.side = 0

    def update(self, target: float) -> float:
        """Feed this frame's raw target (0..1); return the volume to aim for.

        Rules:
          - Already picked up -> return target.
          - |target - held| <= tolerance -> picked up; return target.
          - Otherwise work out which side the target is on: +1 above held, -1 below.
            If an earlier frame was on the OTHER side (self.side != 0 and different),
            the target jumped across held -> picked up; return target.
            If not, remember the side and return held.
        """

        if self.picked_up:
            return target
        elif abs(target - self.held) <= self.tolerance:
            self.picked_up = True
            return target

        elif self.side != 0 and self.side != (1 if target > self.held else -1):
            self.picked_up = True
            return target
        else:
            self.side = 1 if target > self.held else -1
            return self.held



# ---------------------------------------------------------------------------
# The volume path in DIAL mode
# ---------------------------------------------------------------------------
# Settings chosen in the live feel test (results.md, 2026-12-11).
DIAL_ALPHA = 0.5
DIAL_DEAD_ZONE = 0.02


class VolumeDial:
    """Pinch distance -> volume, for ONE dial session at a time.

        distance --distance_to_volume--> target --SoftPickup--> aim --VolumeSmoother--> volume.set()

    Usage (controller/main.py, with DialMode deciding WHEN this runs):
        dial.start()              # on ENTER_DIAL: hold the current volume, forget old smoothing
        dial.update(distance)     # every DIAL frame with the dial pose
    The volume object is SystemVolume (real) or FakeVolume (dry run, tests): anything with get() / set().
    """

    def __init__(
        self,
        volume,
        alpha: float = DIAL_ALPHA,
        dead_zone: float = DIAL_DEAD_ZONE,
        tolerance: float = PICKUP_TOLERANCE,
    ) -> None:
        self.volume = volume
        self.pickup = SoftPickup(tolerance)
        self.smoother = VolumeSmoother(alpha=alpha, dead_zone=dead_zone)
        self.target: float | None = None  # this frame's raw target (for the overlay)

    def start(self) -> None:
        """Begin a dial session: hold the volume where it is now."""
        self.pickup.engage(self.volume.get())
        # Without the reset, the smoother would start from the LAST session's value and
        # glide from there: a volume change nobody asked for.
        self.smoother.reset()
        self.target = None

    def update(self, distance: float) -> bool:
        """Feed one frame's pinch distance; set the volume. Returns True on the frame it picks up."""
        was_picked_up = self.pickup.picked_up
        self.target = distance_to_volume(distance)
        out = self.smoother.update(self.pickup.update(self.target))
        # Only call Windows when the value really changes (each set() is a system call).
        if abs(out - self.volume.get()) > 1e-4:
            self.volume.set(out)
        return self.pickup.picked_up and not was_picked_up

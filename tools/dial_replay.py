"""
Replay a recorded dial clip through different smoothing settings: jitter vs lag.

Smoothing is a trade-off. More smoothing (smaller alpha, bigger dead zone) means
less wobble while you hold still (JITTER), but the volume follows your fingers
more slowly when you move (LAG). This script measures both, for a grid of
settings, on the SAME recorded frames, so the comparison is fair.

Per setting it prints:
    jitter     std-dev of the output volume while holding still (SPACE segments),
               skipping the first SETTLE_MS of each hold; mean and worst hold
               (mostly slow drift of the hand: see results.md)
    step mean  mean frame-to-frame change of the output during holds (the fast
               flicker that smoothing removes); mean over holds
    added lag  how much later than the RAW signal the output gets 90% of the way
               through each quick move between holds; median and worst move
    changes/s  how often the output changed while holding still (each change is
               a call to Windows; the dead zone should cut these)

alpha = 1.0 with dead zone 0 is the raw signal (no smoothing): the "before".

Tests: pytest -v tests/test_dial_replay.py

Run from the project root (with the venv active):
    python tools/dial_replay.py                                   # data/dial/dial_s1.csv
    python tools/dial_replay.py data/dial/dial_s1.csv --alphas 1 0.5 0.3 --dead-zones 0 0.02
"""

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from controller.volume import VolumeSmoother, distance_to_volume, pinch_distance  # noqa: E402
from replay import Frame, find_attempts, load_clip  # noqa: E402

SETTLE_MS = 500  # skip this much at the start of each hold (the hand is still settling; results.md)
LAG_FRACTION = 0.9  # a move counts as "done" once the output covers 90% of the step
MIN_STEP = 0.1  # ignore "moves" smaller than this (e.g. low -> low between the two rounds)

DEFAULT_ALPHAS = [1.0, 0.7, 0.5, 0.3, 0.2, 0.1]
DEFAULT_DEAD_ZONES = [0.0, 0.01, 0.02, 0.03]


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------
def raw_targets(frames: list[Frame]) -> list[float | None]:
    """The unsmoothed dial volume of every frame (None where there's no hand)."""
    return [distance_to_volume(pinch_distance(f.landmarks)) if f.hand_present else None for f in frames]


def run_smoother(targets: list[float | None], alpha: float, dead_zone: float) -> list[float | None]:
    """Feed the targets through a fresh VolumeSmoother, frame by frame, like the live
    script does (no hand -> reset, output None)."""
    smoother = VolumeSmoother(alpha=alpha, dead_zone=dead_zone)
    outputs: list[float | None] = []
    for target in targets:
        if target is None:
            smoother.reset()
            outputs.append(None)
        else:
            outputs.append(smoother.update(target))
    return outputs


def trimmed(frames: list[Frame], hold: tuple[int, int], settle_ms: float = SETTLE_MS) -> list[int]:
    """Frame indexes of a hold, without its first settle_ms."""
    start, end = hold
    t0 = frames[start].timestamp_ms
    return [i for i in range(start, end + 1) if frames[i].timestamp_ms - t0 >= settle_ms]


# ---------------------------------------------------------------------------
# Jitter
# ---------------------------------------------------------------------------
def hold_jitter(
    frames: list[Frame], outputs: list[float | None], holds: list[tuple[int, int]], settle_ms: float = SETTLE_MS
) -> list[float]:
    """Jitter of each hold: the standard deviation of the output volume while holding still.

    Args:
        frames: the clip's frames (each has .timestamp_ms).
        outputs: the output volume of every frame (None = no hand).
        holds: (start_index, end_index) of each SPACE segment, both INCLUSIVE.
        settle_ms: skip frames less than this many ms after the hold's first frame.

    Returns:
        One std-dev per hold, in hold order. Skip a hold (leave it out) if fewer than
        2 usable values remain after trimming and dropping None.

    Example: a hold whose kept outputs are 0.50, 0.52, 0.48, 0.50 -> pstdev = 0.0141.

    Uses the "population" std-dev (pstdev): we want the spread of THESE frames, not an
    estimate for other frames.
    """
    stdevs = []
    for hold in holds:
        kept_indexes = trimmed(frames, hold, settle_ms)
        kept_values = [outputs[i] for i in kept_indexes if outputs[i] is not None]
        if len(kept_values) >= 2:
            stdevs.append(statistics.pstdev(kept_values))
    return stdevs


def hold_step_jitter(
    frames: list[Frame], outputs: list[float | None], holds: list[tuple[int, int]], settle_ms: float = SETTLE_MS
) -> list[float]:
    """Flicker of each hold: the mean size of the frame-to-frame change in output volume.

    hold_jitter() (std-dev) mostly measures the hand slowly DRIFTING during a hold,
    which smoothing is meant to follow. This measures the FAST wobble that smoothing
    is meant to remove: how much the output jumps from one frame to the next.

    Args: same as hold_jitter().

    Returns:
        One value per hold, in hold order: the mean of abs(outputs[i] - outputs[i - 1])
        over pairs of NEIGHBOURING kept frames (i - 1 and i both kept by trimmed()) where
        both values are not None. Skip a hold (leave it out) if it has no such pair.

    Example: kept outputs 0.50, 0.52, 0.48, 0.50 -> steps 0.02, 0.04, 0.02 -> mean 0.0267.
             kept outputs 0.50, None, 0.52, 0.53 -> only the pair (0.52, 0.53) counts -> 0.01
             (no step across the missing frame: we don't know what happened there).
    """
    means = []
    for hold in holds:
        kept_indexes = trimmed(frames, hold, settle_ms)
        kept_values = [outputs[i] for i in kept_indexes]
        steps = [abs(b - a) for a, b in zip(kept_values, kept_values[1:]) if a is not None and b is not None]
        if steps:
            means.append(statistics.mean(steps))
    return means


# ---------------------------------------------------------------------------
# Lag and change counting
# ---------------------------------------------------------------------------
def hold_levels(frames: list[Frame], targets: list[float | None], holds: list[tuple[int, int]]) -> list[float]:
    """The volume each hold was 'at': median of the RAW targets after the settle trim.
    Computed from the raw signal once, so every setting is judged against the same levels."""
    levels = []
    for hold in holds:
        values = [targets[i] for i in trimmed(frames, hold) if targets[i] is not None]
        levels.append(statistics.median(values) if values else float("nan"))
    return levels


def move_times(
    frames: list[Frame], outputs: list[float | None], holds: list[tuple[int, int]], levels: list[float]
) -> list[float | None]:
    """For each move between consecutive holds: ms from the end of the first hold until
    the output has covered LAG_FRACTION of the step to the next hold's level.

    None for a move smaller than MIN_STEP (not a real move) or if the output never got
    there before the next hold ended.
    """
    times: list[float | None] = []
    for k in range(len(holds) - 1):
        start_level, end_level = levels[k], levels[k + 1]
        step = end_level - start_level
        if abs(step) < MIN_STEP:
            times.append(None)
            continue
        threshold = start_level + LAG_FRACTION * step
        move_start = holds[k][1] + 1  # first frame after SPACE was released
        t0 = frames[move_start].timestamp_ms
        done = None
        for i in range(move_start, holds[k + 1][1] + 1):
            value = outputs[i]
            if value is not None and (value >= threshold if step > 0 else value <= threshold):
                done = frames[i].timestamp_ms - t0
                break
        times.append(done)
    return times


def changes_per_second(frames: list[Frame], outputs: list[float | None], holds: list[tuple[int, int]]) -> float:
    """How often the output changed between consecutive frames inside holds, per second
    of hold time. Each change would be one SetMasterVolume call to Windows."""
    changes, seconds = 0, 0.0
    for start, end in holds:
        seconds += (frames[end].timestamp_ms - frames[start].timestamp_ms) / 1000
        for i in range(start + 1, end + 1):
            a, b = outputs[i - 1], outputs[i]
            if a is not None and b is not None and abs(b - a) > 1e-9:
                changes += 1
    return changes / seconds if seconds else 0.0


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Dial clip -> jitter vs lag per smoothing setting.")
    parser.add_argument("clip", nargs="?", default="data/dial/dial_s1.csv")
    parser.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    parser.add_argument("--dead-zones", type=float, nargs="+", default=DEFAULT_DEAD_ZONES)
    args = parser.parse_args()

    _, frames = load_clip(Path(args.clip))
    holds = find_attempts(frames)  # SPACE segments = holds (same helper as replay.py)
    targets = raw_targets(frames)
    levels = hold_levels(frames, targets, holds)
    raw_times = move_times(frames, targets, holds, levels)
    fps = len(frames) / (frames[-1].timestamp_ms / 1000)

    print(f"Clip {args.clip}: {len(frames)} frames, {fps:.1f} FPS, {len(holds)} holds, "
          f"settle trim {SETTLE_MS} ms, lag = time to {LAG_FRACTION:.0%} of each move (step >= {MIN_STEP})")
    print("Hold levels (raw median): " + ", ".join(f"{v:.2f}" for v in levels))
    real_moves = [t for t in raw_times if t is not None]
    print(f"Raw signal reaches 90% of a move in median {statistics.median(real_moves):.0f} ms "
          f"({len(real_moves)} moves); 'added lag' below is on top of that.")
    print()
    print(f"{'alpha':>5} {'dead zone':>9} | {'jitter mean':>11} {'worst':>7} | {'step mean':>9} | "
          f"{'added lag median':>16} {'worst':>6} | {'changes/s':>9}")

    for alpha in args.alphas:
        for dead_zone in args.dead_zones:
            outputs = run_smoother(targets, alpha, dead_zone)
            jitters = hold_jitter(frames, outputs, holds)
            jitter_text = f"{statistics.mean(jitters):11.4f} {max(jitters):7.4f}" if jitters else f"{'-':>11} {'-':>7}"
            steps = hold_step_jitter(frames, outputs, holds)
            step_text = f"{statistics.mean(steps):9.4f}" if steps else f"{'-':>9}"
            times = move_times(frames, outputs, holds, levels)
            added = [t - r for t, r in zip(times, raw_times) if t is not None and r is not None]
            missed = sum(1 for t, r in zip(times, raw_times) if r is not None and t is None)
            lag_text = f"{statistics.median(added):13.0f} ms {max(added):6.0f}" if added else f"{'-':>16} {'-':>6}"
            if missed:
                lag_text += f" ({missed} never reached)"
            print(f"{alpha:5.2f} {dead_zone:9.3f} | {jitter_text} | {step_text} | {lag_text} | "
                  f"{changes_per_second(frames, outputs, holds):9.1f}")


if __name__ == "__main__":
    main()

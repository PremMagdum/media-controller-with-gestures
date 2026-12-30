"""
Live, cued trials with Spotify. Correct / wrong / missed actions
and gesture-to-action time, about 20 tries per gesture.

How one trial works (like a reaction-time test):

    REST  "Lower your hand". Waits until your hand has been DOWN (no hand,
          NONE or FIST) and the controller is back in IDLE for a random
          1.5-2.5 s. The random part stops you anticipating the cue.
          Any action that fires during REST = a false trigger.
    GO    A big prompt, e.g. "OPEN PALM!". The trial ends at the FIRST action:
            right gesture  -> correct
            other gesture  -> wrong
            nothing in 4 s -> missed

Times recorded per trial (all from time.monotonic()):
    cue_to_seen_ms     GO shown -> the classifier first sees the target gesture
                       (your reaction time + forming the shape + perception)
    seen_to_action_ms  first seen -> key pressed (what the control logic adds;
                       expect about 7 frame gaps ~ 233 ms at 30 FPS)
    cue_to_action_ms   the whole thing, GO -> key pressed

The program can't see Spotify. If an action fired but Spotify did NOT react,
press  x  during the next REST: that marks the previous trial spotify_ok = 0.

Setup: Spotify open and playing (a playlist, so "next track" has somewhere to
go), same conditions as the test set (about 50 cm, normal light, plain wall).

Run from the project root (with the venv active):
    python tools/measure_live.py --dry-run --per-gesture 3   # practice, no keys
    python tools/measure_live.py                              # the real run (20 each)
    python tools/measure_live.py --classifier ml              # ML model, cues THUMBS UP / INDEX POINT

Keys:  x = Spotify didn't react to the last action,  q = stop early.
The CSV is saved to results/ even if you stop early; the summary is printed.
"""

import argparse
import csv
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

import cv2

# The controller package lives in the project root, so tell Python where to find it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controller.actions import perform_action  # noqa: E402
from controller.control import (  # noqa: E402
    DEBOUNCE_MS,
    IDLE,
    REQUIRE_RELEASE,
    GestureController,
)
from controller.main import make_classifier  # noqa: E402
from controller.perception import (  # noqa: E402
    CYAN,
    GREEN,
    RED,
    WHITE,
    YELLOW,
    HandTracker,
    create_window,
    draw_hand,
    open_camera,
    read_mirrored,
)

TARGETS = ["OPEN_PALM", "INDEX_POINT"]  # cued gestures with the rules
# Cued gestures per classifier: the ML model's trigger is THUMBS_UP instead of OPEN_PALM.
TARGETS_BY_CLASSIFIER = {"rules": TARGETS, "ml": ["THUMBS_UP", "INDEX_POINT"]}
TRIAL_TIMEOUT_S = 4.0  # GO -> nothing fired for this long = missed
REST_MIN_S, REST_MAX_S = 1.5, 2.5  # hand-down time needed before the next GO
RESULTS_DIR = Path("results")
WINDOW_NAME = "Live measurement (x = Spotify didn't react, q = stop)"

# Outcomes
CORRECT = "correct"
WRONG = "wrong"
MISSED = "missed"
REST_FALSE = "rest_false_trigger"  # fired while you were resting, not trying


@dataclass
class TrialResult:
    """One row of the CSV. Times are None when they don't apply."""

    trial: int  # 1, 2, 3, ... (rest false triggers get the number of the NEXT trial)
    target: str  # "OPEN_PALM", "INDEX_POINT", or "REST" for a rest false trigger
    outcome: str  # CORRECT, WRONG, MISSED or REST_FALSE
    fired: str | None = None  # the gesture that fired, if any
    key: str | None = None  # the key that was pressed (or would be, in dry run)
    cue_to_seen_ms: float | None = None
    seen_to_action_ms: float | None = None
    cue_to_action_ms: float | None = None
    spotify_ok: bool = True  # set False with the x key


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def summarise_group(group: list[TrialResult]) -> dict:
    """
    Summarise ONE list of cued trials (e.g. all the palm trials).
    Medians use correct trials only.
    """

    correct = [r for r in group if r.outcome == CORRECT]
    cue_times = [r.cue_to_action_ms for r in correct if r.cue_to_action_ms is not None]
    seen_times = [r.seen_to_action_ms for r in correct if r.seen_to_action_ms is not None]

    return {
        "tries": len(group),
        "correct": len(correct),
        "wrong": sum(1 for r in group if r.outcome == WRONG),
        "missed": sum(1 for r in group if r.outcome == MISSED),
        "spotify_fail": sum(1 for r in correct if not r.spotify_ok),
        "median_cue_to_action_ms": statistics.median(cue_times) if cue_times else None,
        "median_seen_to_action_ms": statistics.median(seen_times) if seen_times else None,
    }

def summarise(results: list[TrialResult], targets: list[str] = TARGETS) -> dict[str, dict]:
    """Count outcomes and summarise the delays, per target gesture and overall.

    Args:
        results: every TrialResult from the run, INCLUDING rest false triggers
                 (target "REST"). Those must be IGNORED here: they're counted
                 separately in the report.

        targets: the cued gestures to report (default TARGETS; the ML run passes
                 ["THUMBS_UP", "INDEX_POINT"]).

    Returns:
        A dict with one entry per target that appears ("OPEN_PALM",
        "INDEX_POINT") plus "ALL" (all cued trials together). Each entry is
        itself a dict with these keys:

            "tries"        number of cued trials
            "correct"      how many had outcome CORRECT
            "wrong"        how many had outcome WRONG
            "missed"       how many had outcome MISSED
            "spotify_fail" how many CORRECT trials have spotify_ok == False
            "median_cue_to_action_ms"   median over CORRECT trials, or None
            "median_seen_to_action_ms"  median over CORRECT trials, or None

        Example:  summary["OPEN_PALM"]["correct"] -> 19

    Why only CORRECT trials for the delays? A wrong action's delay isn't the
    delay of the gesture you were asked for, and a miss has no delay at all.
    """
    
    trials = [r for r in results if r.outcome != REST_FALSE]
    summary: dict[str, dict] = {}
    for target in targets:
        group = [r for r in trials if r.target == target]
        if group:
            summary[target] = summarise_group(group)
    summary["ALL"] = summarise_group(trials)
    return summary



# ---------------------------------------------------------------------------
# Report, saving, and the live trial loop
# ---------------------------------------------------------------------------
def print_report(
    results: list[TrialResult],
    summary: dict[str, dict],
    elapsed_s: float,
    dry_run: bool,
    targets: list[str] = TARGETS,
    classifier: str = "rules",
) -> None:
    """Print the summary and a row you can paste into results.md."""
    rest_false = sum(1 for r in results if r.outcome == REST_FALSE)
    print()
    print(f"=== Live measurement, {classifier} classifier{' (DRY RUN)' if dry_run else ''}: "
          f"{elapsed_s / 60:.1f} min ===")

    def fmt(ms: float | None) -> str:
        return "-" if ms is None else f"{ms:.0f}"

    print("| Gesture | Tries | Correct | Wrong | Missed | Spotify didn't react | Median cue→action (ms) | Median seen→action (ms) |")
    print("|---|---|---|---|---|---|---|---|")
    for name in targets + ["ALL"]:
        s = summary.get(name)
        if s is None:
            continue
        print(
            f"| {name} | {s['tries']} | {s['correct']} | {s['wrong']} | {s['missed']} | {s['spotify_fail']} "
            f"| {fmt(s['median_cue_to_action_ms'])} | {fmt(s['median_seen_to_action_ms'])} |"
        )
    print(f"Rest false triggers: {rest_false} in {elapsed_s / 60:.1f} min (hand lowered between trials)")


def save_csv(results: list[TrialResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[fl.name for fl in fields(TrialResult)])
        writer.writeheader()
        for r in results:
            row = asdict(r)
            row["spotify_ok"] = int(r.spotify_ok)
            for k in ("cue_to_seen_ms", "seen_to_action_ms", "cue_to_action_ms"):
                if row[k] is not None:
                    row[k] = round(row[k], 1)
            writer.writerow(row)


def ms_between(start: float | None, end: float | None) -> float | None:
    if start is None or end is None:
        return None
    return (end - start) * 1000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live measurement with cued trials.")
    parser.add_argument("--per-gesture", type=int, default=20, help="trials per gesture (default 20)")
    parser.add_argument("--seed", type=int, default=None, help="shuffle seed (default: random)")
    parser.add_argument("--dry-run", action="store_true", help="don't press keys (practice)")
    parser.add_argument("--classifier", choices=["rules", "ml"], default="rules",
                        help="rules = hand-written rules; ml = trained model, cues THUMBS_UP instead of OPEN_PALM")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    classify, triggers = make_classifier(args.classifier)  # same choice as the live app
    targets = TARGETS_BY_CLASSIFIER[args.classifier]

    # Shuffled trial order: equal numbers of each gesture, random order.
    order = targets * args.per_gesture
    random.Random(args.seed).shuffle(order)

    camera = open_camera()
    if camera is None:
        return
    tracker = HandTracker()
    create_window(WINDOW_NAME, camera)

    controller = GestureController(require_release=REQUIRE_RELEASE, debounce_ms=DEBOUNCE_MS, trigger_gestures=triggers)
    results: list[TrialResult] = []

    # Protocol state
    trial_index = 0  # index into `order`
    phase = "REST"
    rest_needed = random.uniform(REST_MIN_S, REST_MAX_S)
    rest_since: float | None = None  # when the hand went down (and stayed down)
    cue_time: float | None = None
    seen_time: float | None = None
    last_action_text = "-"

    start_time = time.monotonic()
    tag = ("_ml" if args.classifier == "ml" else "") + ("_dryrun" if args.dry_run else "")
    out_path = RESULTS_DIR / f"m4_live_{datetime.now():%Y-%m-%d_%H%M}{tag}.csv"
    print(f"{len(order)} trials ({', '.join(targets)}), {args.classifier} classifier. "
          f"{'DRY RUN: no keys pressed.' if args.dry_run else 'LIVE: Spotify should be playing.'}")
    print(f"Controller: debounce {controller.debounce_ms} ms (frames ignored), "
          f"cooldown {controller.cooldown_seconds} s, require_release={controller.require_release}")
    print("Fail-safe: move the mouse to a screen corner to stop PyAutoGUI.")

    try:
        while trial_index < len(order):
            frame = read_mirrored(camera)
            if frame is None:
                break

            # Same pipeline as the live app (controller/main.py).
            landmarks = tracker.detect(frame)
            if landmarks is not None:
                draw_hand(frame, landmarks)
                gesture = classify(landmarks)
            else:
                gesture = "NO HAND"

            now = time.monotonic()
            confirmed = controller.update(gesture, now)
            key = perform_action(confirmed, args.dry_run) if confirmed is not None else None
            if confirmed is not None:
                last_action_text = f"{confirmed} -> {key}"

            target = order[trial_index]

            if phase == "REST":
                if confirmed is not None:
                    # Fired while you weren't being asked to do anything.
                    results.append(TrialResult(trial_index + 1, "REST", REST_FALSE, confirmed, key))
                    print(f"  rest false trigger: {confirmed}")
                # The rest clock runs only while the hand is down AND the
                # controller has re-armed; any trigger pose restarts it.
                if gesture not in triggers and controller.state == IDLE:
                    if rest_since is None:
                        rest_since = now
                    if now - rest_since >= rest_needed:
                        phase = "GO"
                        cue_time = now
                        seen_time = None
                else:
                    rest_since = None

            elif phase == "GO":
                if seen_time is None and gesture == target:
                    seen_time = now
                outcome = None
                if confirmed is not None:
                    outcome = CORRECT if confirmed == target else WRONG
                elif now - cue_time >= TRIAL_TIMEOUT_S:
                    outcome = MISSED
                if outcome is not None:
                    action_time = now if confirmed is not None else None
                    r = TrialResult(
                        trial=trial_index + 1,
                        target=target,
                        outcome=outcome,
                        fired=confirmed,
                        key=key,
                        cue_to_seen_ms=ms_between(cue_time, seen_time),
                        seen_to_action_ms=ms_between(seen_time, action_time),
                        cue_to_action_ms=ms_between(cue_time, action_time),
                    )
                    results.append(r)
                    print(
                        f"Trial {r.trial}/{len(order)} {target}: {outcome.upper()}"
                        + (f" (fired {confirmed}, cue->action {r.cue_to_action_ms:.0f} ms)" if confirmed else "")
                    )
                    trial_index += 1
                    phase = "REST"
                    rest_since = None
                    rest_needed = random.uniform(REST_MIN_S, REST_MAX_S)

            # ---- overlay ----
            h, w = frame.shape[:2]
            if phase == "REST":
                cv2.putText(frame, "Lower your hand...", (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, WHITE, 3)
            else:
                prompt = target.replace("_", " ") + "!"
                cv2.putText(frame, prompt, (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.8, RED, 4)
            done = sum(1 for r in results if r.outcome != REST_FALSE)
            cv2.putText(frame, f"Trial {min(done + 1, len(order))}/{len(order)}", (w - 190, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)
            cv2.putText(frame, gesture, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, YELLOW, 2)
            cv2.putText(frame, controller.status_text(now), (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN, 2)
            cv2.putText(frame, f"Last: {last_action_text}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, CYAN, 2)
            if args.dry_run:
                cv2.putText(frame, "DRY RUN", (w - 160, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, RED, 2)
            cv2.putText(frame, "x = Spotify didn't react   q = stop", (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)

            cv2.imshow(WINDOW_NAME, frame)
            pressed = cv2.waitKey(1) & 0xFF
            if pressed == ord("q"):
                break
            if pressed == ord("x"):
                # Mark the most recent trial that actually pressed a key.
                for r in reversed(results):
                    if r.key is not None:
                        r.spotify_ok = False
                        print(f"  marked trial {r.trial} ({r.target}): Spotify didn't react")
                        break
    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()

    elapsed_s = time.monotonic() - start_time
    save_csv(results, out_path)
    print(f"Saved {len(results)} rows to {out_path}")
    print_report(results, summarise(results, targets), elapsed_s, args.dry_run, targets, args.classifier)


if __name__ == "__main__":
    main()

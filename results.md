# Results & Design Decisions Log

A running record of **measurements** and **design decisions**, filled in as each stage
was completed. The README's results section is a summary of this file.

Rule: only real, measured numbers go here, each with the method used to get it.

---

## Test setup
- Laptop: Windows 11, built-in webcam (camera index 0), CPU only (no GPU)
- Python 3.12.10, MediaPipe 1.3.0 (Tasks API, `hand_landmarker.task`; 1.4.0 from 2026-12-12, see end), OpenCV
- Lighting / background: indoor, daylight, plain wall

## Fixed test set
Every offline comparison in this file (rules accuracy, raw vs debounced, 3/5/8 frames,
ML vs rules) is computed on the **same saved landmark recordings** in `data/test/`, so the
numbers are directly comparable. The test set is never used to train or tune the ML model.

| File | Purpose | Length | Conditions |
|---|---|---|---|
| `held.csv` | Classifier accuracy | 68 s, 2040 frames | normal setup; hand visible 100% |
| `not_trying.csv` | False triggers per minute | 122 s, 3681 frames | normal setup, natural movement; hand visible 93% |
| `intended.csv` | Hits, misses, delay (19 attempts: 10 palm, 9 point) | 112 s, 3361 frames | normal setup; hand visible 98%; attempts 1.1–1.8 s long, ≥3.4 s apart |
| `hard_tilted.csv` | Robustness: hand rotated ~45° | 36 s, 1078 frames | hand visible 100% |
| `hard_other_hand.csv` | Robustness: non-usual hand | 31 s, 929 frames | hand visible 100% |
| `hard_far.csv` | Robustness: ~1.5–2 m from camera | 43 s, 1304 frames | hand visible 100% |
| `hard_dim.csv` | Robustness: main lights off | 35 s, **385 frames (~11 FPS)** | hand visible 100%; see finding below |

Normal setup: roughly 50cm distance, normal well-lit lighting at midday, plain background with some reflections on the wall from window light, right hand used. Recorded on: 2026-12-09.
Format: one CSV row per frame (21 landmarks × x, y, z plus a true label and an "intended"
flag). Landmarks only, no video.

Recording protocol (decided before recording)
- Labels describe what the hand is really doing, not what the classifier shows.
- A bad take may be redone immediately; once a clip's results have been looked at, it is frozen.
- `not_trying` is ~2 min rather than 1, because false triggers are rare and a longer clip
  gives a more reliable per-minute rate.
- `intended`: SPACE is pressed as the hand starts forming the gesture (start of the delay
  measurement), held ~1 s, released when the hand drops; ≥3 s between attempts so cooldown
  and grace windows never overlap.
- **The rules' accuracy keeps every frame**, including the few just after a label change (where the
  hand and the key press are briefly out of step). Simplest rule, and it can only make
  accuracy look slightly worse, never better. Decided before any accuracy was computed.
- `intended` was recorded twice. The first take was discarded **before any results were
  looked at** (structure check only): it contained a 0.17 s accidental SPACE press with no
  gesture label, and 5 attempts started less than 2 s after the previous one, so the
  controller could still have been in cooldown. The retake has 19 clean attempts.

Finding: dim light lowers the camera's frame rate
- `hard_dim.csv` ran at **~10.9 FPS** (385 frames in 35.2 s, median gap between frames
  94 ms), against **~30.1 FPS** in every other clip (median gap 31 ms). Measured from the
  CSV timestamps.
- It isn't our code: processing takes ~7 ms per frame (see Perception). The likely cause is the
  webcam's automatic exposure: in low light it exposes each frame for longer to collect
  enough light, so it delivers fewer frames per second.
- Consequences:
  1. Fewer frames to score in that clip (74–120 per label instead of 200+), so its accuracy
     figures are less precise.
  2. **A debounce counted in frames gets slower in real time when the light drops:**
     5 frames ≈ 167 ms at 30 FPS but ≈ 460 ms at 11 FPS (8 frames: ≈ 267 ms vs ≈ 730 ms).
     To weigh when choosing between 3, 5 and 8 frames, and a possible case for a debounce
     measured in milliseconds instead of frames.

---

## Summary table (headline numbers)

"Test set" in the Method column = replayed on the fixed `data/test/` recordings.

| Metric | Value | Stage | Method |
|---|---|---|---|
| Frame rate, full pipeline | 30.1 FPS (camera-limited) | Perception + control | Live, 30 s, 904 frames, `tools/measure_fps.py` |
| MediaPipe hand tracking per frame | 6.8 ms mean | Perception | Same run |
| All processing per frame | 7.1 ms mean, 7.6 ms p95 | Perception + control | Same run |
| Cost of classifier + state machine | ~0.1 ms/frame (7.0 → 7.1 ms) | Classification + control | m1 vs full runs |
| Rule classifier accuracy, held poses | 99.3% (2026/2040); hard cases 98.9–99.7% | Classification | Test set |
| False triggers / min, naive (no debounce) | 58.4 (119 in 122 s) | Control logic | Test set, `not_trying` |
| False triggers / min, chosen controller (8 frames or 220 ms, + release) | 16.2 (33 in 122 s): **−72%** | Control logic | Test set, `not_trying` |
| Intended attempts answered, chosen controller | 18/19 (the 19th fired 62 ms before SPACE was pressed; see Control logic) | Control logic | Test set, `intended` |
| Wrong-gesture actions | naive 4/19 → 0/19 at 5 and 8 frames | Control logic | Test set, `intended` |
| Delay, start of gesture → action (median) | naive 93 ms; 3 / 5 / 8 frames: 156 / 219 / 328 ms | Control logic | Test set, `intended` |
| Delay added by debouncing (median, vs naive) | +63 / +126 / +235 ms = 1.9 / 3.8 / 7.1 frames (theory: 2 / 4 / 7) | Control logic | Test set, `intended` |
| End-to-end success, live with Spotify | 40/40 correct, 0 wrong, 0 missed, Spotify reacted every time (two runs: 80/80) | Live test | Live cued trials, `tools/measure_live.py` |
| Cue → action, live (median) | 797 ms well lit (30 FPS); 1282 ms desk lamp only (10 FPS) | Live test | Same runs |
| Delay added by control logic, live (median) | 234 ms at 30 FPS (theory 233); 687 ms at 10 FPS | Live test | Same runs, first seen → key press |
| Low-light fix: 8 frames → 220 ms debounce | control-logic delay 687 → 297 ms (−57%), total 1282 → 906 ms (−29%); unchanged at 30 FPS | Live test | Live run 1 vs run 3 (desk lamp); test-set replay |
| ML classifier accuracy vs rules (final model) | held 99.2% vs 99.3%; hard cases, mean of 4: 99.1% vs 99.4%; thumbs-up clip 97.2% vs 22.5% | ML classifier | Test set |
| False triggers / min, ML with thumbs-up + point | 2.94 (6 in 122 s): **−82%** vs the rules | ML classifier | Test set, `not_trying` |
| Volume flicker (frame-to-frame step), raw vs alpha 0.5 | 0.0037 → 0.0018 (−51%) for 31 ms added lag | Volume dial | `dial_s1` clip, `tools/dial_replay.py` |
| Volume dial, live | 21/21 deliberate entries, 0 accidental entries in 5 min | Volume dial | Live test (idle exit 2 s at the time) |

---

## Perception
**Status:** done.

Measurements
- Live timing, `python tools/measure_fps.py --mode <m1|full>` (30 s after a 2 s warm-up,
  hand in view and moving normally). Times are per frame; "processing" = all our work per
  frame (flip → MediaPipe → draw/classify/update), excluding waiting for the camera and
  showing the window.

| Mode | Avg FPS | MediaPipe mean (ms) | Processing mean (ms) | Processing p95 (ms) | Conditions |
|---|---|---|---|---|---|
| m1 | 30.1 | 6.7 | 7.0 | 7.4 | 904 frames, 30 s, 640x480, hand 100% |
| full | 30.1 | 6.8 | 7.1 | 7.6 | 904 frames, 30 s, 640x480, hand 100% |
| full, desk lamp only (2026-12-09 evening) | 10.2 | 7.1 | 7.5 | 8.1 | 306 frames, 30 s, 640x480, hand 98%; camera read wait mean 88.6 ms |
| full, well lit (2026-12-09 evening, before live run 2) | 30.1 | 6.8 | 7.1 | 7.7 | 904 frames, 30 s, 640x480, hand 100%; camera read wait mean 23.8 ms |

Low light (added with the live tests): the camera alone slows to 10.2 FPS (it waits ~89 ms per frame
for exposure), while our processing stays at ~7.5 ms. The slowdown is entirely the camera.
With the room well lit again it is back to 30.1 FPS (camera wait 23.8 ms), the same as the
original daylight measurement.

What the numbers show
- **The camera is the bottleneck, not the code.** FPS is 30.1 in both modes, matching the
  webcam's ~30 FPS limit. Our processing takes ~7 ms of each ~33 ms frame, so the code alone
  could run at ~140 FPS; the rest of each frame is spent waiting for the camera.
- **MediaPipe is ~95% of our processing time** (6.8 of 7.1 ms).
- **The classifier + state machine are almost free:** +0.1 ms per frame (m1 → full), which
  is within run-to-run noise. The state machine costs no frame rate.
- **Frame times are steady:** p95 is within 0.5 ms of the mean, so no visible stutter.
- Limits: one 30 s run per mode, hand always in view (timing with no hand not measured),
  drawing always on (not measured without it, but it is part of the ~0.3 ms non-MediaPipe work).

Design decisions
- **Camera index 0** (built-in camera). Of the two cameras, index 0 worked.
- **Mirror the image** (`cv2.flip`) so moving your hand right moves it right on screen.
- **MediaPipe Tasks API, `RunningMode.VIDEO`**: the old `mp.solutions` API no longer
  exists in MediaPipe 1.3.0. VIDEO mode is synchronous (one frame in, one result out),
  which keeps the loop simple. Timestamps are forced to always increase, because the
  model requires that.
- **One hand (`num_hands=1`)**: simpler, and enough for media control.

## Classification
**Status:** done (11 unit tests pass; works live; accuracy measured on the test set).

Measurements: accuracy on the fixed test set (`python tools/replay.py`, all frames with a
hand, including those just after a label change). Raw output: `results/replay_2026-12-09.txt`.

| Clip | FIST | INDEX_POINT | NONE | OPEN_PALM | Overall | Most common mistake |
|---|---|---|---|---|---|---|
| held | 99.1% | 98.3% | 100% | 99.6% | **99.3%** (2026/2040) | INDEX_POINT→FIST ×6 |
| hard: tilted | 100% | 100% | 99.7% | 98.9% | **99.6%** (1074/1078) | OPEN_PALM→INDEX_POINT ×2 |
| hard: other hand | 99.1% | 100% | 100% | 99.6% | **99.7%** (926/929) | FIST→INDEX_POINT ×2 |
| hard: far (~1.5–2 m) | 98.4% | 100% | 98.5% | 98.3% | **98.9%** (1290/1304) | NONE→OPEN_PALM ×5 |
| hard: dim | 100% | 98.8% | 99.2% | 99.1% | **99.2%** (382/385) | 3 single errors |

(Accuracy on `intended` and `not_trying` is not meaningful and not reported: in those clips
the label records whether I was trying, not the hand shape.)

What the numbers show
- **The rules are accurate on deliberate poses: 99.3% overall.** INDEX_POINT is the weakest
  gesture (98.3%); its main error is being read as a FIST (×6), i.e. the index finger is
  judged curled. Likely cause (not tested): when the index points towards the camera, its
  tip and middle joint overlap in the 2D image, so the tip doesn't look further from the
  wrist. The distance check uses only x and y.
- **The known thumb flicker barely shows:** OPEN_PALM, the only gesture that uses the thumb,
  scored 99.6%.
- **The hard conditions made no meaningful difference** (98.9–99.7% vs 99.3%). Far was the
  lowest, mostly NONE→OPEN_PALM. This supports the design choice of distance-from-wrist rules,
  which don't depend on hand size, position or rotation (tilted: 99.6%).
- Caveats: differences under ~1% here are a handful of frames and within noise; dim light
  had only 385 frames (1 error = 0.26%); all of these are *held* poses, so they measure how
  well deliberate gestures are recognised, not natural movement (see Control logic).

Design decisions
- **Rules based on distance from the wrist** (is the fingertip further from the wrist than
  the middle joint?) rather than "tip above knuckle". This keeps working when the hand is
  tilted.
- The **thumb gets its own rule**, because it swings sideways across the palm rather than
  curling towards the wrist. The rule: the thumb is extended if its tip is further from the
  pinky knuckle (landmark 17) than its middle joint (IP, landmark 3).
- The thumb only matters for `OPEN_PALM`. `FIST` and `INDEX_POINT` accept the thumb in
  or out, which makes them more forgiving.
- Output labels: `OPEN_PALM`, `FIST`, `INDEX_POINT`, `NONE`.

## Control logic
**Status:** measured, decided and applied: `DEBOUNCE_FRAMES = 8`, live script uses `require_release=True` (53 tests pass).

Design decisions
- States: `IDLE` → `DETECTING` → `COOLDOWN` → `IDLE`.
- **Debounce: 8 consecutive frames** (was 5 during development). Justified by the
  comparison below.
- **Re-arm rule: (b) release.** After an action, the hand must show a non-trigger (NONE,
  FIST, or leave the frame) before another action can fire (`require_release=True`).
- **Cooldown: 1.5 s**, using `time.monotonic()` (a clock that never jumps backwards).
- **The fist is a neutral pose**, not a trigger, so it gives a safe "reset" gesture.
- **Time is passed in as an argument** (`update(gesture, now)`), so the tests can use fake
  times and run instantly without a webcam.
- **How replay scores triggers** (`tools/replay.py`): each run of frames marked `intended`
  (SPACE held while recording) is one attempt. The first action between the attempt's start
  and **500 ms after it ends** answers it: right gesture = hit (delay measured from the
  attempt's first frame), other gesture = wrong, none = missed. Any action outside every
  attempt window is a false trigger. The 500 ms grace period allows for letting go of SPACE
  just before the controller fires. The naive baseline fires whenever the raw label changes
  to a trigger.

Measurements: replayed on the fixed test set (`python tools/replay.py`, cooldown 1.5 s,
grace 500 ms). Raw output: `results/replay_2026-12-09.txt`.

**False triggers per minute on `not_trying`** (122 s of natural movement, hand visible 93%):

| Controller | 3 frames | 5 frames | 8 frames |
|---|---|---|---|
| naive (no debounce) | 58.4 (119 events) | | |
| (a) re-fire | 27.0 (55) | 25.0 (51) | 19.1 (39) |
| (b) release | 24.5 (50) | 21.6 (44) | **16.2 (33)** |

**`intended` clip, 19 deliberate attempts** (10 palm, 9 point):

| Controller | Hits | Wrong | Missed | Delay mean / median | False triggers |
|---|---|---|---|---|---|
| naive | 14 | 4 | 1 | 84 / 93 ms | 21 |
| (a) re-fire, 3 fr | 18 | 1 | 0 | 223 / 156 ms | 7 |
| (a) re-fire, 5 fr | 19 | 0 | 0 | 289 / 219 ms | 7 |
| (a) re-fire, 8 fr | 18 | 0 | 1 | 321 / 328 ms | 7 |
| (b) release, 3 fr | 17 | 1 | 1 | 154 / 156 ms | 9 |
| (b) release, 5 fr | 18 | 0 | 1 | 220 / 219 ms | 9 |
| **(b) release, 8 fr** | **18** | **0** | **1** | **321 / 328 ms** | **7** |

**Hold-repeat** (`held` clip: gestures deliberately held ~7 s each, no attempts marked):
(a) re-fire fired 19–20 times, (b) release 3 times, naive 4.

What the numbers show
- **Debouncing cuts false triggers by 54–72%** (58.4/min → 27.0 at 3 frames, 16.2 at 8
  frames with release). It also removes wrong-gesture actions (naive 4/19 → 0 at 5 and 8
  frames): while a hand is forming one gesture, it briefly passes through the other.
- **The delay matches theory.** Naive's median (93 ms) is the time for the hand to form the
  shape. 3 / 5 / 8 frames add 63 / 126 / 235 ms on top = 1.9 / 3.8 / 7.1 frames, against
  2 / 4 / 7 predicted (the action fires on the Nth frame, N−1 frame gaps after the first).
- **The remaining false triggers are real poses, not noise.** In `not_trying` the
  classifier saw a trigger shape on 50% of hand frames (OPEN_PALM 997, INDEX_POINT 713 of
  3428). 88% of those frames were in runs of 8+ frames: the hand really was open or pointing
  for a moment (gesturing while talking, reaching). Only 4% were 1–2-frame flickers; runs
  shorter than 8 frames (12%) are all an 8-frame debounce can remove. **Even the best setting gives ~16 false triggers a minute,
  too many for real use.** The limit is the gesture vocabulary (open palm and pointing are
  common in natural movement), not the control logic. Possible fixes: a less natural trigger
  gesture (the custom gesture added later), an "arming" gesture, or a longer deliberate hold.
- **(a) and (b) are equal on deliberate attempts; (b) stops hold-repeat.** The one attempt
  (b) "misses" (#3 at 14.3 s) wasn't a detection failure: the classifier saw the point
  296 ms before SPACE was pressed, so **every** debounced controller fired *just before*
  the attempt window (scored as a false trigger). (b) and the 8-frame controllers then
  scored a miss. (a) at 3 and 5 frames scored a "hit" only because it **fired a second
  time** ~1.6 s later while the point was still held: a double action (two track skips). Excluding attempt #3, (a) and (b) give
  identical results on the other 18 attempts (median delay 156 / 219 / 328 ms). (a)'s
  higher mean delay (223, 289 ms) comes entirely from that late re-fire. The scoring rules
  were not changed after the fact; this note explains the scored numbers.
- **How sure are these numbers?** For counts of rare events the uncertainty is roughly
  ±√count. Naive vs debounced (119 vs 33–55) is clearly real. 8 vs 5 frames with release
  (33 vs 44, difference 11 ± 9) is suggestive but not conclusive; 3 vs 5 frames is within
  noise. (b) beats (a) at every frame count, by amounts within noise each time, but in the
  same direction all three times. On `intended`, one attempt = 5%, so 18/19 vs 19/19 is
  not a meaningful difference. One session, one person, one room.

Decision: **(b) release, 8 frames**
- **(b) over (a):** with `playpause`, (a) re-toggles every ~1.7 s while a palm is held
  (20 actions vs 3 on `held`), and it double-fired on attempt #3. (b) is never worse on
  false triggers and equal on deliberate attempts once attempt #3 is understood.
- **8 over 5 frames:** the lowest false-trigger rate (16.2 vs 21.6/min, −25%, though not
  statistically conclusive), with no extra misses or wrong actions. The cost is +109 ms
  median delay (328 vs 219 ms from the start of the gesture), still about a third of a
  second.
- **Known downside:** in dim light the camera drops to ~11 FPS, so 8 frames ≈ 730 ms
  instead of ≈ 267 ms. A debounce measured in milliseconds (≈ 270 ms) would keep the delay
  the same in any light; noted as a possible improvement.

### Follow-up: would a longer debounce help? (11 / 14 / 20 frames)
Run **after** the decision above, to answer "why not just confirm for longer?". Same test
set, same scoring, `python tools/replay.py --frames 8 11 14 20`; raw output in
`results/replay_2026-12-09_longer_debounce.txt`. Rows for (b) release:

| Frames | not_trying false/min (count) | intended hits / wrong / missed | intended false | median delay |
|---|---|---|---|---|
| 8 (chosen) | 16.2 (33) | 18 / 0 / 1 | 7 | 328 ms |
| 11 | 15.2 (31) | 19 / 0 / 0 | 4 | 421 ms |
| 14 | 12.3 (25) | 19 / 0 / 0 | 4 | 517 ms |
| 20 | 10.3 (21) | 19 / 0 / 0 | 3 | 719 ms |

- **Diminishing returns:** 8 → 20 frames multiplies the added delay by ~2.7× (235 → 626 ms
  over naive) but only cuts false triggers from 16 to 10/min. Even 20 frames is far from
  zero, which supports the interpretation above: most false triggers are real, sustained poses.
- **8 vs 14:** 33 vs 25 false triggers, difference 8 ± 8: not conclusive.
- **11 frames answers all 19 attempts** only because attempt #3's point (seen 296 ms before
  space was pressed) now fires inside the window instead of just before it: the same
  artefact as before, not a real gain.
- **Dim light:** at ~11 FPS, 14 frames ≈ 1.2 s and 20 frames ≈ 1.7 s.
- **Caveat:** choosing a value after looking at the test-set results is tuning on the test
  set, which flatters the chosen number. Numbers logged for honesty; not used to re-decide.

Decision: **keep 8 frames for now.** Revisit with the live measurement (how often
false triggers actually happen and how the delay feels with Spotify). If a longer
confirmation is wanted, do it as a **millisecond** debounce, so dim light doesn't make it
much slower.

## Actuation
**Status:** code works live with Spotify (dry run and real keys). Measured live in two
lighting conditions (runs 1 and 2, below).

Mapping: `OPEN_PALM` → `playpause`, `INDEX_POINT` → `nexttrack`, `FIST` → nothing (neutral).
Controller as decided above: 8 frames, 1.5 s cooldown, (b) release (runs 1–2). Switched to a
220 ms debounce afterwards (runs 3 and the incomplete 18:47 run; see "Change" below).

### Live end-to-end measurement
**Method:** `tools/measure_live.py`, cued trials, 20 per gesture in shuffled order, Spotify
playing a playlist, real media keys. Each trial: hand lowered and controller re-armed for a
random 1.5–2.5 s, then a GO prompt naming the gesture. First action within 4 s → correct
or wrong; nothing → missed. Times from `time.monotonic()`: cue → classifier first sees the
gesture, first seen → key press, cue → key press. Spotify reactions checked by eye
(`x` key marks a key press Spotify ignored). Actions during the rest periods are logged as
false triggers. Raw CSV in `results/`.

#### Run 1: 2026-12-09, 18:15 (evening), `results/m4_live_2026-12-09_1815.csv`
**Conditions:** dim-ish light (evening, desk lamp only), right hand, ~50 cm, plain
background. So the same as the test set except the light; the timings show the camera ran
at ~10 FPS (see below).

| Gesture | Tries | Correct | Wrong | Missed | Spotify didn't react | Median cue→action (ms) | Median seen→action (ms) |
|---|---|---|---|---|---|---|---|
| OPEN_PALM | 20 | 20 | 0 | 0 | 0 | 1281 | 687 |
| INDEX_POINT | 20 | 20 | 0 | 0 | 0 | 1329 | 687 |
| ALL | 40 | 40 | 0 | 0 | 0 | 1282 | 687 |

Rest false triggers: 0 in 3.2 min (hand lowered between trials).
Spread over all 40: cue → seen 484–891 ms (median 594); seen → action 687–703 ms;
cue → action 1187–1578 ms (median 1282).

**Interpretation:**
- **Reliability:** 40/40 correct, no wrong actions, no misses, Spotify reacted every time.
  With 0 failures in 40, the true failure rate is likely below ~7.5% ("rule of three":
  3/40). The 0 rest false triggers are not comparable with the 16/min on `not_trying`:
  here the hand was deliberately lowered between trials.
- **Delay, split in two:** of the 1.28 s median, ~0.6 s is the person (reacting to the cue
  and forming the shape) and ~0.69 s is the control logic.
- **The control-logic part is ~3× the expected 233 ms.** Seen → action was 687 ms in every
  trial = 7 frame gaps of ~98 ms, i.e. the camera ran at **~10 FPS**, not 30. This matches
  the dim-light finding from the test set (`hard_dim`, ~11 FPS): in lower light the camera's
  auto-exposure lengthens each frame, and a debounce counted in frames gets slower in
  real time. At 30 FPS the same debounce would add ≈ 233 ms (estimate, not measured).
- **Timer resolution:** `time.monotonic()` ticks every ~15.6 ms on Windows, so the times
  come in steps of ~16 ms (e.g. 1187.5, 1281.25). Small compared with the effects above.
- **FPS confirmed directly:** `measure_fps.py --mode full` in the same light straight
  after: **10.2 FPS**, camera read wait 88.6 ms/frame, our processing unchanged at 7.5 ms
  (see the Perception table). 7 gaps × 98 ms ≈ 687 ms matches the measured seen → action exactly.
- **Consequence:** live evidence that the frame-count debounce depends on lighting.

#### Run 2: 2026-12-09, 18:28 (evening), `results/m4_live_2026-12-09_1828.csv`
**Conditions:** well lit (ceiling light), right hand, ~50 cm, plain background: the same as
run 1 except the light. `measure_fps.py --mode full` just before: 30.1 FPS (Perception table).

| Gesture | Tries | Correct | Wrong | Missed | Spotify didn't react | Median cue→action (ms) | Median seen→action (ms) |
|---|---|---|---|---|---|---|---|
| OPEN_PALM | 20 | 20 | 0 | 0 | 0 | 828 | 234 |
| INDEX_POINT | 20 | 20 | 0 | 0 | 0 | 796 | 234 |
| ALL | 40 | 40 | 0 | 0 | 0 | 797 | 234 |

Rest false triggers: 0 in 2.9 min (hand lowered between trials).
Spread over all 40: cue → seen 438–797 ms (median 562); seen → action 218–453 ms
(median 234); cue → action 656–1031 ms (median 797).

#### Run 1 vs run 2: only the light changed
| | Run 1: desk lamp | Run 2: ceiling light |
|---|---|---|
| Camera FPS (`measure_fps.py`) | 10.2 | 30.1 |
| Correct / wrong / missed | 40 / 0 / 0 | 40 / 0 / 0 |
| Median cue → seen (person + perception) | 594 ms | 562 ms |
| Median seen → action (control logic) | 687 ms | **234 ms** |
| Median cue → action (total) | 1282 ms | **797 ms** |

**Interpretation:**
- **Reliability holds in both lights:** 80/80 correct over the two runs, no wrong actions,
  no misses, Spotify reacted every time. With 0 failures in 80, the true failure rate is
  likely below ~4% (rule of three: 3/80). Caveats: one person, one session, deliberate
  gestures on cue, hand lowered between trials.
- **The prediction held:** seen → action 234 ms matches the theory (7 gaps × 33 ms ≈ 233 ms)
  and the test-set replay (+235 ms over naive). The 1.28 s → 0.80 s improvement is almost
  all the control logic (687 → 234 ms); the person's part barely changed (594 → 562 ms).
  So the slow run 1 was caused by the camera's frame rate, not by the gestures or the code.
- **One slower trial:** trial 3 (point) took 453 ms from first seen to action, about
  6 frames more than the rest. Probably the label flickered once and the count restarted;
  the debounce working as designed, at the cost of a little delay.
- **Total ≈ 0.8 s in good light:** about 0.56 s is human reaction and forming the shape,
  which no software change can remove; the control logic adds about a quarter of a second.
- **Decision prompt:** with a frame-count debounce the delay triples in dim light. A
  time-based debounce (≈ 233 ms, equal to 8 frames at 30 FPS) would keep the good-light
  behaviour and make dim light ≈ 0.69 → ~0.3 s for the control logic. → Done below.

### Change: debounce in milliseconds instead of frames
**Decision:** confirm a gesture after it has been held continuously for **220 ms**
(`DEBOUNCE_MS`), instead of for 8 frames. 220 ms was derived from the existing choice, not
tuned on the test set: at 30 FPS, 6 gaps = 200 ms and 7 gaps = 233 ms, so 220 ms fires on
the 8th frame exactly like before, with margin for frame-time jitter. Cooldown (1.5 s) and
the release rule are unchanged. 13 new unit tests (82 in total pass).

**Offline check, test set** (`python tools/replay.py`; raw output in
`results/replay_2026-12-09_ms.txt`). (b) release, 8 frames vs 220 ms:

| Clip | 8 frames | 220 ms |
|---|---|---|
| `not_trying` false/min | 16.19 (33) | 16.19 (33) |
| `intended` hits / wrong / missed | 18 / 0 / 1 | 18 / 0 / 1 |
| `intended` false triggers | 7 | 7 |
| `intended` delay mean / median | 321 / 328 ms | 330 / 329 ms |
| `held` fires | 3 | 3 |
| hard clips fires (tilted / other hand / far / dim) | 2 / 1 / 2 / 2 | 2 / 1 / 2 / 2 |

At 30 FPS the two rules behave the same, as designed (the +9 ms mean comes from a few
frames arriving slightly early, so 220 ms needed one more frame). The test set can't show
the dim-light benefit: `hard_dim` contains only held poses, so it has no delays to compare.
That needs the live run below.

**Live check, low light: Run 3, 2026-12-09 18:50, `results/m4_live_2026-12-09_1850.csv`**
Conditions: as run 1 (desk lamp only, right hand, ~50 cm, plain background). A well-lit repeat with the ms debounce was skipped: the replay already
shows 220 ms behaves identically to 8 frames at 30 FPS.
FPS not measured separately; seen → action = 297 ms = 3 gaps of ~99 ms, consistent with
~10 FPS as in run 1.

| Gesture | Tries | Correct | Wrong | Missed | Spotify didn't react | Median cue→action (ms) | Median seen→action (ms) |
|---|---|---|---|---|---|---|---|
| OPEN_PALM | 20 | 20 | 0 | 0 | 0 | 891 | 297 |
| INDEX_POINT | 20 | 20 | 0 | 0 | 0 | 906 | 297 |
| ALL | 40 | 40 | 0 | 0 | 0 | 906 | 297 |

Rest false triggers: 0 in 3.0 min. Spread: cue → seen 500–797 ms (median 594); seen →
action 281–313 ms; cue → action 782–1094 ms.

**Incomplete run, 18:47** (`results/m4_live_2026-12-09_1847.csv`, same settings, stopped
after 27 of 40 trials): 26 correct, **1 wrong**. Trial 26 asked for INDEX_POINT and
`playpause` fired 781 ms after the cue; the classifier never reported INDEX_POINT in that
trial. **Cause (confirmed): operator error.** The cue was misread and
an open palm was shown, so the system correctly did what the hand showed. The run
was stopped and run 3 started fresh. Kept for honesty: with the ms debounce, live
trials total 66/67 correct; the 1 wrong action was a human mistake, so 0 errors were
caused by the system. Lesson: a cued test also measures the tester; a bigger, colour-coded
cue would reduce this.

**Before vs after, low light (desk lamp, ~10 FPS)**

| | Run 1: 8 frames | Run 3: 220 ms |
|---|---|---|
| Correct / wrong / missed | 40 / 0 / 0 | 40 / 0 / 0 |
| Median cue → seen (person + perception) | 594 ms | 594 ms |
| Median seen → action (control logic) | 687 ms | **297 ms (−57%)** |
| Median cue → action (total) | 1282 ms | **906 ms (−29%)** |

**Interpretation:**
- **The fix worked as predicted:** the control-logic delay in low light fell from 687 to
  297 ms (prediction: ~300 ms). It's now 297 ms at ~10 FPS vs 234 ms at 30 FPS: about
  60 ms of difference left, instead of 450 ms, because the decision can only happen when
  a frame arrives (220 ms is first passed on the frame at ~297 ms).
- **The person's part was identical** (594 ms both times), so the improvement is entirely
  the control logic: a like-for-like comparison.
- **No cost at 30 FPS** (replay: identical false triggers, hits and misses).
- **Trade-off:** at 10 FPS the decision now rests on 4 frames instead of 8, so it has less
  evidence per decision. Not measurable with the current test set (no `not_trying` clip in
  dim light). The one wrong action (trial 26 of the incomplete run) was a tester error (the
  wrong gesture was shown), not evidence about this trade-off.

## Refactor into `controller/` (2026-12-09)

The code moved from one script per stage into a `controller/` package (perception, gestures,
control, actions, main). The logic was copied unchanged. The repeated "BGR → RGB, increasing
timestamp, detect" block became `HandTracker` in `perception.py`. Tests and tools now
import from `controller/`.
`tools/measure_fps.py` keeps calling MediaPipe directly, so its "MediaPipe only" timing
means the same as before.

**Check that nothing changed:** 82/82 tests pass before and after, and
`python tools/replay.py` output is byte-identical before and after (diffed).

## ML classifier
**Status:** done (final model: fix 1, augmented; live in the app since 2026-12-10).

Design decisions (made before recording anything)
- **Custom gesture: `THUMBS_UP`** (key `4` in `record_landmarks.py`). Chosen because the
  rules can't detect it (four curled fingers read as `FIST`, and the thumb rule flickers)
  and it should be rare in natural movement, which targets the ~16/min false-trigger limit.
  Known risk: it differs from the neutral `FIST` only by the thumb, so fist ↔ thumbs-up
  confusion is the key thing to measure.
- **Definition:** thumb extended and pointing roughly up (within ~45° of vertical), other
  four fingers curled. Sideways thumbs are not recorded in any clip, to keep labels clean.
- **New test clips, recorded before any training data**, in the normal test-set setup
  (~50 cm, well lit, plain background, right hand). They are added to `data/test/`; the
  existing seven clips are not changed.
  - `held_thumbs_up.csv` (~60 s): thumbs up ~20 s, fist ~15 s, alternating thumbs up ↔
    fist every ~2 s for ~20 s (label switched at each change), other shapes (`NONE`) ~5 s.
  - `intended_thumbs_up.csv`: ~10 deliberate thumbs-up attempts with SPACE, ≥3 s apart,
    hand lowered in between (same protocol as `intended.csv`).
- **Training data: `data/train/train_s1.csv`, `_s2`, `_s3`**, three separate sittings,
  none in the same sitting as the test recordings. Each ~2.5 min: ~25 s per label
  (`OPEN_PALM`, `INDEX_POINT`, `FIST`, `THUMBS_UP`, `NONE`), varying wrist rotation,
  distance (~40–80 cm) and position in the frame. `NONE` covers varied other shapes (peace
  sign, half-curled, relaxed hand, three fingers, horns, OK). Sessions should differ in light
  and/or position, so validation across sessions reflects new conditions.
- **No test data is ever used for training, feature choices or tuning.** Tuning uses
  validation split by session (train on two sessions, validate on the third), so frames from
  one sitting never appear on both sides. A random frame split would leak: neighbouring
  frames are nearly identical, so it would flatter the model.

### Thumbs-up test clips recorded (2026-12-10)
- Conditions (both clips): bright ceiling light, plain background, hand ~50 cm from the
  camera, right hand. Matches the planned test-set setup.
- `held_thumbs_up.csv`: 2507 frames, ~88 s, hand visible in 100%. Labelled time: THUMBS_UP
  45 s, FIST 25 s, NONE 17 s; 7 thumbs-up ↔ fist alternations.
- `intended_thumbs_up.csv`: 2116 frames, ~70 s, hand visible in 99%; 10 SPACE attempts
  (1.7–4.3 s each), 37% of frames intended. Labelled THUMBS_UP throughout, same convention
  as `intended.csv` (the label is the gesture being attempted).
- Sanity check (landmark geometry, not a result): in the SPACE frames the thumb points
  within 45° of up in 95% of frames.
- **Fist orientation decision:** about 43% of the FIST frames are a *vertical* fist (knuckles
  stacked, i.e. a thumbs-up with the thumb tucked in). Kept, not re-recorded: it is still a
  fist, it happens naturally when switching to and from thumbs-up, and it is the hardest
  negative for THUMBS_UP, so the test should include it. The rules read most of these
  fists as `NONE` (harmless for the controller: both are non-triggers). Training data
  should therefore include both fist orientations too.

### Training sessions recorded (2026-12-10)
| Session | Conditions | Frames (hand visible %) | FPS | Frames per label (palm / point / fist / thumb / none) |
|---|---|---|---|---|
| `train_s1` | ceiling light, plain background, normal seat, 40–80 cm, right hand | 4631 (93%) | 30 | 865 / 701 / 902 / 953 / 868 |
| `train_s2` | daylight + desk lamp (dimmer), sat to the left of the frame, 40–80 cm, right hand | 3162 (92%) | 20 | 588 / 515 / 564 / 617 / 635 |
| `train_s3` | dim (no lamp, little daylight), seated slightly right of the frame, 60+ cm, right hand | 1856 (91%) | 10 | 320 / 274 / 411 / 354 / 327 |

- Totals: 9649 frames, 8894 with a hand (palm 1773, point 1490, fist 1877, thumb 1924,
  none 1830): roughly balanced. s3 has fewer frames because low light dropped the camera to
  ~10 FPS, the same effect seen in the live tests. Its hand also looks smaller (further away).

- Labels are clean: one block per label, no stray switches. Vertical fists are 52–61% of
  FIST frames; the thumb is within 45° of up in 100% of THUMBS_UP frames.
- The rules confirm the custom gesture is needed: they read THUMBS_UP as `NONE` or `FIST`
  in almost every frame.
- **Caveat (honest note):** the three sessions were recorded about 6–7 minutes apart, not in clearly
  separate sittings. The conditions did change (light, position, distance, 30 → 20 → 10 FPS), so
  validating across sessions still tests new conditions, but it may be a little optimistic.

### ML validation: leave one session out (2026-12-10)
- **Method:** `python -m ml.train`. Features = 21 landmarks minus the wrist, divided by
  the wrist→middle-knuckle (9) distance in 3D, flattened to 63 numbers. RandomForest,
  100 trees, `random_state=0`, scikit-learn 1.9.1. Train on two sessions, predict the
  third, repeat for each. **No tuning**: default settings, so nothing was fitted to
  these scores either. Training data only; `data/test/` not used.

| Held out | Frames | Accuracy | Palm | Point | Fist | Thumb | None |
|---|---|---|---|---|---|---|---|
| s1 (bright) | 4289 | 99.8% | 99.7% | 99.6% | 100.0% | 100.0% | 99.8% |
| s2 (dimmer, left) | 2919 | 99.4% | 99.8% | 100.0% | 99.5% | 100.0% | 98.0% |
| s3 (dim, far) | 1686 | **94.0%** | 88.4% | 97.8% | 93.7% | 98.6% | 91.4% |
| **Mean** | | **97.7%** | | | | | |

- **Fist ↔ thumbs-up (the risk flagged above):** almost no confusion. Across all three folds,
  2 fists were called THUMBS_UP and 5 thumbs-ups were called FIST, out of 3801 frames of
  the two labels.
- **Main weakness: the far, dim session (s3).** Its errors are OPEN_PALM ↔ NONE (37 + 27)
  and FIST → INDEX_POINT / OPEN_PALM (15 + 10). Likely cause: s3 is the only session
  with a small hand (60+ cm) in low light, so the model trained on s1+s2 never saw that,
  and the landmarks themselves are noisier there. The final model is trained on all three.
- **Caveat:** these are validation numbers from the same person, same room, recorded on one
  day. The fair comparison with the rules is on the fixed test set (next step).

### ML vs rules on the fixed test set (2026-12-10)
- **Method:** `python tools/replay.py --classifier rules|ml --frames 8` on all 9 clips in
  `data/test/` (outputs: `results/replay_rules.txt`, `results/replay_ml.txt`). ML = the
  final model trained on s1+s2+s3, untuned. Triggers are still `OPEN_PALM` + `INDEX_POINT`,
  controller (b) release, 220 ms. For the intended clips, accuracy is given on the SPACE
  frames only, because the label stays on the attempted gesture while the hand is lowered
  between attempts (whole-clip accuracy is ~30% for *both* classifiers and means nothing).

| Clip | Rules | ML | Notes |
|---|---|---|---|
| held | 99.3% | 99.0% | tie |
| held_thumbs_up | 22.5% (THUMBS_UP 0%) | **97.2%** (THUMBS_UP 98.3%) | 14/333 vertical fists → THUMBS_UP (4.2%); 0/439 horizontal |
| intended_thumbs_up (SPACE frames) | 0% | **90.7%** | errors all → FIST; 0 hits for both, THUMBS_UP is not a trigger yet |
| intended (SPACE frames) | 94.2% (776/824) | 95.0% (783/824) | tie |
| intended: triggers | 18/19 hits, 1 missed, 7 false, 330 ms | **19/19 hits, 0 missed, 0 false**, 314 ms | |
| hard_dim | 99.2% | 99.5% | tie |
| hard_far | **98.9%** | 75.5% | ML OPEN_PALM **0/297** (→ NONE) |
| hard_other_hand | **99.7%** | 75.1% | ML OPEN_PALM **0/227** (→ NONE) |
| hard_tilted | **99.6%** | 78.2% | ML errors spread: palm/point → FIST, NONE → FIST/palm |
| not_trying: false triggers/min | 16.19 | **7.85** | ML calls far more poses FIST (1913 vs 889 frames) |

- **Why ML fails on far / other-hand palms: mirrored hands.** A geometric handedness sign
  (cross product of wrist→index knuckle and wrist→pinky knuckle) is the same in 100% of
  training OPEN_PALM frames and in 0% of the OPEN_PALM frames of these two clips: they show
  the mirror image (the other hand, or the back of the hand). The features keep left/right
  information (raw x offsets), and all training data had one orientation, so the model
  learned "an open palm has the thumb on this side". The rules only use distances, so they
  don't care about mirroring or rotation. Tilt is the same story: tilted palms barely
  appear in training (0–22% of OPEN_PALM frames by knuckle-line angle).
- **Why false triggers halved:** ML is stricter about what counts as a trigger, so ambiguous
  natural poses go to FIST (neutral). Part of that strictness is the same blind spot that
  hurts the hard clips, so it's a trade-off, not a free win.
- **Thumbs-up preview (not a result yet):** on `not_trying`, ML predicted THUMBS_UP in only
  18 frames, longest run 6 frames (~200 ms), which is shorter than the 220 ms debounce. To be
  measured properly once THUMBS_UP can be a trigger.
- **Test-set hygiene:** this is the first time the ML model has met the test set. Any fix
  for the mirror/tilt weakness is now *motivated by* the test set, so it must be checked on
  new data, not just re-scored here, and the before/after must be reported honestly.

### Validation set for the mirror/tilt fix (protocol decided 2026-12-10, before recording)
- **Purpose:** judge fixes (augmentation or invariant features) on data that is neither
  training nor test. `data/val/val_*.csv`, recorded with `--clip val`. Never trained on.
- **Four clips**, each ~75 s: all five labels, ~15 s each, hand out of view between labels,
  normal light, plain background, 40–80 cm (one variable changed per clip):
  - `val_normal`: right hand, palm towards the camera, upright. **Control:** a fix must not
    make this worse.
  - `val_left_hand`: left hand, palm towards the camera (mirror case 1).
  - `val_back_of_hand`: right hand, back of the hand towards the camera (mirror case 2).
  - `val_tilted`: right hand, palm towards the camera, whole hand rotated ~20–60° left and
    right in the image plane. THUMBS_UP stays within 45° of vertical (its definition).
- **Plan:** score the current model on these first (the "before"), then each fix, all on
  `data/val/`. Pick the fix on validation results only, then re-run `data/test/` once.
- **Known risk for rotation augmentation:** rotating a thumbs-up too far makes a sideways
  thumb, which is outside the THUMBS_UP definition, so any rotation range must stay well
  under 45°.

### Validation clips recorded + "before" scores (2026-12-10)
All four clips: ceiling light, plain background, 40–80 cm, 30 FPS, ~105 s, hand visible
88–91%, one clean block per label.

| Clip | Hand frames | Check (landmark geometry) |
|---|---|---|
| `val_normal` | 2768 | handedness sign same as training in 100% of frames; palm/point/none median tilt 5–8° |
| `val_left_hand` | 2836 | handedness sign **flipped in 100%** of frames, all labels |
| `val_back_of_hand` | 2777 | flipped in 100% of palm/point/none frames (fist/thumb mixed, since they show the side of the hand) |
| `val_tilted` | 2972 | palm/point/none median tilt 46–55°, about half left and half right |

THUMBS_UP thumb within 45° of vertical in 100% of frames in all four clips.

**Before (current model, `python -m ml.evaluate`, output `results/val_before.txt`):**

| Clip | ML | Rules (all frames) | Rules (excluding THUMBS_UP frames) | ML's main failure |
|---|---|---|---|---|
| val_normal | **99.2%** | 71.4% | 92.6% | none (NONE → palm 19) |
| val_left_hand | 77.0% | 77.2% | 94.2% | OPEN_PALM **0%** (all → NONE); THUMBS_UP 74.5% (130 → FIST) |
| val_back_of_hand | 81.6% | 73.1% | 93.5% | OPEN_PALM **0%** (all → NONE) |
| val_tilted | 54.6% | 80.6% | 96.5% | palm 36.7%, point 25.0%, none 9.4%: mostly → FIST |
| **mean** | **78.1%** | | | |

- The test-set weakness reproduces on separate data: mirrored palms 0%, tilt worst.
  The rules column is for reference: the rules can't output THUMBS_UP, so the column without
  thumbs-up frames shows how robust distance-based rules are to mirroring and tilt.
- **Target for the fix:** raise left-hand, back-of-hand and tilted clearly, while keeping
  `val_normal` at ~99% (the control).

### Fix 1: data augmentation (2026-12-10)
- **Method:** `ml/augment.py`. Each training frame gets one mirrored copy (x → 1 − x) and
  one copy rotated around the wrist by a random angle in ±30° (per frame, aspect-ratio
  corrected for 640×480). Training set 8894 → 26682 frames. Augmentation is applied only to
  the training rows inside each fold, never to the held-out session. Same RandomForest
  (100 trees, seed 0), same features. Outputs: `results/val_fix1_augment.txt`.

| Validation clip | Before | After augmentation | Main remaining error |
|---|---|---|---|
| val_normal (control) | 99.2% | **99.3%** | none |
| val_left_hand | 77.0% (palm 0%) | **96.1%** (palm 99.8%) | NONE → palm 94 |
| val_back_of_hand | 81.6% (palm 0%) | **93.3%** (palm 74.6%) | palm → NONE 120, NONE → palm 61 |
| val_tilted | 54.6% | **81.5%** | NONE 39.5%: → palm 264, FIST 97, **THUMBS_UP 68** |
| **mean** | **78.1%** | **92.6%** | |

Leave-one-session-out (training data, augmented training folds): 97.7% → **98.6%**;
the far/dim session s3 94.0% → 96.7%.

- **The control didn't get worse** (99.2% → 99.3%), so augmentation added robustness at
  no cost on normal hands.
- **Remaining gaps, with likely causes (hypotheses, not yet tested):**
  - Tilted: the clip's tilt is a median ~50°, but augmentation only covers ±30°. Worst on
    NONE, and 68 tilted NONE frames became THUMBS_UP. That matters if THUMBS_UP becomes
    the trigger.
  - Back of hand: a real back-of-hand view isn't a perfect mirror. The depth (z) order of
    the fingers is reversed too, which flipping x alone doesn't copy.

### Fix 2 plan: label-aware rotation (decided before running it)
- **Change:** rotation range depends on the label. OPEN_PALM, INDEX_POINT, FIST, NONE:
  ±60° (a tilted fist is still a fist); THUMBS_UP: ±30° (further would make a sideways
  thumb, outside its definition). Mirrored copies are rotated too.
- **Rule set in advance:** this is the **last** validation iteration. Whatever it scores,
  it's logged; we keep whichever of fix 1 / fix 2 has the better validation mean, as long
  as `val_normal` stays ≥ 99%. Then `data/test/` is re-run once.

### Fix 2 result and decision (2026-12-10)
Training set 8894 → 35576 frames (original, mirrored, rotated, mirrored + rotated).
Output: `results/val_fix2_label_aware.txt`.

| Validation clip | Before | Fix 1 | Fix 2 |
|---|---|---|---|
| val_normal (control) | 99.2% | **99.3%** | 98.7% (NONE → palm 31, was 14) |
| val_left_hand | 77.0% | 96.1% | **97.4%** |
| val_back_of_hand | 81.6% | **93.3%** | 89.8% (palm 68.8%) |
| val_tilted | 54.6% | 81.5% | **89.6%** (tilted NONE → THUMBS_UP 68 → 13) |
| **mean** | 78.1% | 92.6% | **93.9%** |
| Leave-one-session-out | 97.7% | **98.6%** | 98.3% (s3 NONE 86.5%) |

- **Decision: keep fix 1**, by the rule set before running fix 2. Fix 2 has the higher
  mean, but `val_normal` fell to 98.7%, below the 99% bar. The rule is applied as written:
  changing a threshold after seeing the results would defeat the point of setting it first.
- **What fix 2 showed (kept as a finding, not used):** wider rotation clearly helps tilted
  hands (81.5 → 89.6%) and cut tilted-NONE → THUMBS_UP confusions from 68 to 13. The costs
  are more NONE frames called OPEN_PALM (normal, left, tilted, s3) and a worse back of hand.
  Heavier augmentation makes some relaxed NONE shapes look palm-like. So it's a trade-off,
  not a free gain.
- **Honest caveat:** the 99% bar is a judgement call; 98.7% vs 99.3% is 17 frames out
  of 2768. The bar was set in advance precisely so this call isn't made after seeing the results.
- **Reverted to fix 1 and retrained (reproducibility check):** `ml.train` again gives 26682
  frames and 98.6% leave-one-session-out; `results/val_final.txt` is **byte-for-byte identical**
  to `results/val_fix1_augment.txt` (fixed seed `default_rng(0)`, `random_state=0`). The saved
  model `models/gesture_rf.joblib` is now the fix 1 model.

### ML (fix 1, augmented) vs first ML vs rules on the fixed test set (2026-12-10)
- **Method:** `python tools/replay.py --classifier ml --frames 8`, output
  `results/replay_ml_augmented.txt`. Second and final ML run on `data/test/`; the fix was
  chosen on `data/val/` only. Same clips, same metric code, same controller ((b) release,
  220 ms, triggers OPEN_PALM + INDEX_POINT). Intended clips: SPACE frames only, as before.

| Clip | Rules | ML, first run | **ML, augmented (final)** |
|---|---|---|---|
| held | 99.3% | 99.0% | 99.2% |
| held_thumbs_up | 22.5% | 97.2% | **97.2%** (THUMBS_UP 98.5%) |
| intended_thumbs_up (SPACE) | 0% | 90.7% | **92.2%** |
| intended (SPACE) | 94.2% | 95.0% | 93.9% |
| intended: triggers | 18/19 hits, 1 missed, 7 false, 330 ms | 19/19, 0 missed, 0 false, 314 ms | **19/19, 0 missed, 0 false, 328 ms** |
| hard_dim | 99.2% | 99.5% | 99.5% |
| hard_far | 98.9% | 75.5% (palm 0%) | **98.7%** (palm 98.0%) |
| hard_other_hand | 99.7% | 75.1% (palm 0%) | **99.4%** (palm 99.1%) |
| hard_tilted | 99.6% | 78.2% | **98.6%** |
| hard clips, mean of 4 | 99.4% | 82.1% | **99.1%** |
| not_trying: false triggers/min | 16.19 | 7.85 | **6.87** |

- **The weakness is fixed on the test set:** mirrored palms 0% → 98–99%, tilted 78.2% →
  98.6%. ML is now level with the rules on the hard clips (99.1% vs 99.4%), and it also
  detects THUMBS_UP (rules: impossible).
- **False triggers** (same triggers as the rules): 16.19 → **6.87/min (−58%)**, with
  19/19 intended triggers hit and none missed. So the augmented model being more tolerant
  did NOT bring the false triggers back up.
- **Vertical fists:** 18/333 called THUMBS_UP (5.4%; first run 4.2%); horizontal 0/439.
- **Watch for the next step (preview, not yet a trigger metric):** on `not_trying`, THUMBS_UP
  is now predicted in 42 frames (first run 18), in 5 runs, 3 of them ≥ 220 ms (longest
  532 ms). Making THUMBS_UP the trigger would probably still give false triggers, but far
  fewer than the current ~7/min. To be measured properly.
- **Test-set use:** two ML runs in total (before fix, after fix). The fix was chosen
  on validation data by a rule fixed in advance. No further changes will be judged on `data/test/`.

### Decision: trigger gestures are a parameter (2026-12-10)
- `GestureController(trigger_gestures=...)` and `replay.py --triggers ...` choose which
  gestures can fire. The default stays `OPEN_PALM` + `INDEX_POINT`, so every earlier number
  can still be reproduced: re-running the replay with defaults gives metrics identical to
  `results/replay_rules.txt` and `results/replay_ml_augmented.txt` (checked).
- Why not just change the constant: the rules can never output THUMBS_UP, so making it the
  global trigger would break play/pause in the live app (still rules-based) and silently
  change what old commands measure. THUMBS_UP becomes the live trigger only when ML is
  plugged into the live app.

### THUMBS_UP as the trigger (replacing OPEN_PALM), ML classifier (2026-12-10)
- **Method:** `python tools/replay.py --classifier ml --frames 8 --triggers THUMBS_UP INDEX_POINT`,
  output `results/replay_ml_thumbs_trigger.txt`. Same final ML model (fix 1), same controller
  ((b) release, 220 ms). Compared with the same model using OPEN_PALM + INDEX_POINT
  (`results/replay_ml_augmented.txt`) and with the rules system.

| Metric (220 ms, (b) release) | Rules, palm + point | ML, palm + point | **ML, thumbs-up + point** |
|---|---|---|---|
| not_trying: false triggers/min | 16.19 (33) | 6.87 (14: 9 palm, 5 point) | **2.94 (6: 1 thumb, 5 point)** |
| intended_thumbs_up: hits / missed / false | 0/10 (impossible) | 0/10 (not a trigger) | **10/10, 0 missed, 0 false** |
| intended_thumbs_up: delay mean / median | – | – | 403 / 398 ms (range 329–469) |
| intended: index-point attempts | 9/9 | 9/9 | 9/9, 0 false |
| held_thumbs_up: fires | 1 | 0 | 7 = one per thumbs-up hold (7 holds), **0 during fists** |

- **Headline:** false triggers during natural movement **16.19 → 2.94/min (−82%)** vs the
  rules system, with 10/10 thumbs-up and 9/9 point attempts hit. Thumbs-up itself caused one
  false trigger in 122 s of natural movement (0.49/min).
- **Reading the table correctly:** `held_thumbs_up` has no SPACE marks, so replay counts
  every fire as "false". Checked: all 7 fire at the start of the 7 thumbs-up holds
  (true label THUMBS_UP), and none fire during the alternating vertical/horizontal fists.
  In `intended`, the 10 "missed" are exactly the 10 open-palm attempts, which can no longer
  fire by design.
- **Cost:** thumbs-up is slower to confirm. Median 398 ms from the start of the attempt, vs
  329 ms for palm/point attempts with the same controller. Likely cause (hypothesis): the
  hand passes through a fist-like shape on the way up, so the 220 ms timer starts later.
- **What's left:** INDEX_POINT is now 5 of the 6 remaining false triggers. A candidate
  for later (a different gesture for next track, or an arming gesture); not changed now.

### ML in the live app: setup + offline timing preview (2026-12-10)
- `python -m controller.main --classifier ml` uses the RandomForest, with triggers THUMBS_UP +
  INDEX_POINT; `--classifier rules` (default) is unchanged. `tools/measure_fps.py` has the same
  option and now times the classifier on its own ("Classifier (hand frames)").
- **Offline preview (not the live measurement):** one ML prediction on a single frame takes
  mean 2.68 ms, median 2.63, p95 3.12 ms (300 frames from `val_normal`, after warm-up;
  rules: < 0.01 ms). Expected to add ~2.7 ms to the 7.1 ms per-frame processing: well
  inside the 33 ms frame budget at 30 FPS. To be confirmed live with `measure_fps.py`.

### ML timing, live (2026-12-10)
- **Method:** `python tools/measure_fps.py --mode full --classifier rules`, then `--classifier ml`,
  back to back, same light, 30 s each after a 2 s warm-up, 640×480, hand in view and moving.

| Run | FPS | MediaPipe | Classifier (hand frames) | Our processing total mean / p95 | Notes |
|---|---|---|---|---|---|
| full-rules | 20.3 | 8.3 ms | 0.0 ms | 8.8 / 10.5 ms | 610 frames, hand 94% |
| full-ml | 20.3 | 8.4 ms | **2.9 ms** (median 2.8, p95 3.1) | **11.0 / 13.1 ms** | 609 frames, hand 74% |

- **The ML model costs ~2.9 ms per hand frame live**, matching the offline preview (2.7 ms).
  Processing per frame rose 8.8 → 11.0 ms mean (+2.2 ms; it's diluted because the hand was
  visible in fewer frames in the ML run) and 10.5 → 13.1 ms p95.
- **No effect on frame rate:** both 20.3 FPS, camera-limited (camera read wait 36–38 ms per
  frame). Processing alone would allow ~91 FPS with ML (~113 with rules), so there is plenty
  of headroom: 11 ms of a 33 ms budget at 30 FPS.
- **Conditions caveat:** 20 FPS rather than the usual 30, which points to dimmer light than
  the first timing runs (the camera exposes longer in low light, as found in the live tests). MediaPipe also took a little
  longer than in the first runs (8.3 vs 6.8 ms). Both runs had the same conditions, so the
  comparison between them is fair; the absolute FPS is not comparable with them.

### Live Spotify test with ML + thumbs-up (2026-12-10)
- **Method:** `tools/measure_live.py --classifier ml`, 20 cued trials per gesture (THUMBS_UP →
  playpause, INDEX_POINT → nexttrack), shuffled, real Spotify, right hand, ~50 cm, plain
  background, hand lowered between trials. Controller: 220 ms debounce, 1.5 s cooldown,
  (b) release. `measure_fps.py --mode full --classifier ml` just before each run.
  CSVs: `results/m4_live_2026-12-10_1631_ml.csv` (A), `results/m4_live_2026-12-10_1636_ml.csv` (B).

| Run | Light, FPS | Gesture | Correct | Wrong / missed | Median cue→seen | Median seen→action | Median cue→action |
|---|---|---|---|---|---|---|---|
| **A** | ceiling, 30.1 FPS (classifier 2.8 ms) | THUMBS_UP | 20/20 | 0 / 0 | 782 ms | 250 ms | 1031 ms |
| | | INDEX_POINT | 20/20 | 0 / 0 | 602 ms | 250 ms | 844 ms |
| | | ALL | **40/40** | 0 / 0 | | 250 ms | 906 ms |
| **B** | desk lamp only, 11.4 FPS (classifier 2.7 ms) | THUMBS_UP | 20/20 | 0 / 0 | 742 ms | 297 ms | 1031 ms |
| | | INDEX_POINT | 20/20 | 0 / 0 | 781 ms | 297 ms | 1086 ms |
| | | ALL | **40/40** | 0 / 0 | | 297 ms | 1070 ms |

Rest false triggers: 0 in 3.0 min (A), 0 in 3.1 min (B). Spotify reacted every time.

**Compared with the rules system:**

| | Rules, run 2 (ceiling) | **ML, run A (ceiling)** | Rules, run 3 (desk lamp, 220 ms) | **ML, run B (desk lamp)** |
|---|---|---|---|---|
| Correct | 40/40 | **40/40** | 40/40 | **40/40** |
| Median cue → action (all) | 797 ms | 906 ms | 906 ms | 1070 ms |
| Median seen → action | 234 ms (8 frames) | 250 ms | 297 ms | 297 ms |
| Median cue → seen, palm or thumbs / point | 586 / 555 ms | 782 / 602 ms | 594 / 594 ms | 742 / 781 ms |

- **Reliability unchanged:** 80/80 correct with ML and thumbs-up across both lights, no wrong
  actions, no misses, no rest false triggers (rules: 120/120).
- **Control logic unchanged:** seen → action is the same as with the rules (≈ the 220 ms debounce
  at the frame rate). The ML model's 2.8 ms didn't change the frame rate.
- **The cost is recognition time:** ML runs are ~110–160 ms slower overall, all of it in
  cue → seen. In bright light it's the thumbs-up (782 vs 602 ms for point), which matches the
  offline replay (thumbs-up confirms ~70 ms later than palm/point). The hand passes through a
  fist-like shape on the way up. In dim light both ML gestures were slower to be "seen" than
  with the rules (742/781 vs 594 ms); possible cause: the ML model was less sure in low light
  (validation s3 was the weakest session). Hypothesis, not tested.
- **One slow trial:** run A trial 6 (THUMBS_UP): seen at 1093 ms, but 1203 ms more before firing
  (the label must have flickered and restarted the 220 ms timer), total 2296 ms. Every other
  seen → action was 234–313 ms.
- **Trade-off, measured both ways:** ML + thumbs-up costs ~0.1–0.16 s per action, and buys
  16.19 → 2.94 false triggers/min in natural movement (replay). For a media controller that
  is always watching, fewer accidental play/pauses is worth the extra tenth of a second.

## Volume dial

### Plan and measurement protocol (decided 2026-12-10, before any code or data)
- **Signal:** thumb-tip to index-tip distance divided by hand size (wrist → middle knuckle),
  so moving closer to the camera doesn't change it. Mapped linearly to volume 0–1 between a
  "closed" and an "open" distance (calibrated live, values logged here), clamped.
- **Smoothing:** exponential moving average (alpha) plus a dead zone on the output.
  Implementation: `controller/volume.py`, live script `tools/volume_dial.py`,
  Windows volume via pycaw (`controller/system_volume.py`).
- **Measure:** (1) a log of each setting tried and how it felt; (2) **jitter** =
  standard deviation of the volume while holding the hand still, raw vs smoothed, computed from
  the *same* recorded frames so the comparison is fair; (3) **lag** of the smoothing (time to
  follow a quick change), because smoothing trades jitter for delay. Recorded landmarks will
  be replayed offline through each setting, like the gesture test set.

### Calibration (2026-12-10)
- `tools/volume_dial.py --dry-run`, watching the raw pinch distance `d` (thumb tip to index
  tip ÷ wrist-to-middle-knuckle, x/y only). Chosen: **PINCH_CLOSED = 0.2** (kept: fingertips
  touching read at or below it) and **PINCH_OPEN = 1.42** (raised from the 1.2 guess to fit a
  comfortable wide spread). Volume = (d − 0.2) / 1.22, clamped to 0–1.
- **Known subtlety (not yet measured):** x and y are fractions of a 640×480 image, so one x
  unit is 4/3 the length of a y unit. With a horizontal finger gap and an upright hand, the
  ratio reads ~25% lower than the true pixel ratio, and turning the hand changes it a little.
  The calibration absorbs the constant part; any effect of turning the hand would show up as
  jitter or drift in the measurements.

### Aspect-ratio fix in `pinch_distance()` (2026-12-10)
- x differences are now multiplied by `ASPECT = 640/480` in both distances (pinch gap and hand
  size), so both are in the same unit and the ratio is the true pixel ratio.
- **Effect, on a synthetic hand (geometry check, not a recording):** for the same finger gap
  (0.8 hand sizes), the old version read 0.60 upright and 1.07 turned 90° (a 78% swing from
  turning the hand alone); the fixed version reads 0.80 at every angle. Pinned by
  `test_pinch_distance_ignores_turning_the_hand`, which fails on the old version.
- Calibration re-checked live after the fix: PINCH_CLOSED 0.2 and
  PINCH_OPEN 1.42 kept. (With a horizontal gap the fixed reading is ~1/3 higher than before,
  so "full volume" is reached with a slightly smaller spread, which felt fine.)

### Dial recording protocol (decided before recording)
- `python tools/record_landmarks.py --clip dial --tag s1` → `data/dial/dial_s1.csv`. Landmarks
  only, so any version of `pinch_distance` and any smoothing setting can be replayed later.
- **Content (~90 s):** hold still for ~5 s at low (~0.2), middle (~0.5) and high (~0.8) dial
  volume, holding SPACE only while still, with a quick move (under ~0.5 s) between holds;
  go through low → middle → high → middle → low twice. Normal light, plain background, ~50 cm,
  right hand.
- **Metrics (offline, `tools/dial_replay.py`):** jitter = standard deviation of the output
  volume during each SPACE segment ; lag = time for the output to cover 90%
  of each quick move; raw (no smoothing) vs a grid of alpha / dead-zone values,
  all on the same frames.

### Dial clip recorded: `data/dial/dial_s1.csv` (2026-12-10)
- 1932 frames, 64 s, 30.1 FPS, hand visible 100%. Normal light, ~50 cm, right hand.
- **10 SPACE (holding-still) segments, 4.9–6.5 s each,** in the planned order
  low → mid → high → mid → low, twice. Mean dial volume per hold (fixed `pinch_distance`, no
  smoothing): 0.20, 0.54, 0.71, 0.49, 0.28 | 0.28, 0.56, 0.78, 0.45, 0.30.
- **Moves between holds: 0.22–0.75 s** with SPACE released, as planned. (92% of frames are
  SPACE because the holds were long and the moves quick, not because SPACE was held while moving.)
- **Analysis decision, made before computing any smoothed results:** some holds start before
  the hand has fully settled (e.g. the first high hold starts at 0.85 and settles to ~0.70). So
  jitter is computed on each SPACE segment **minus its first 0.5 s** (settling margin), the same
  for every setting. Raw-signal std per hold without the trim: 0.010–0.043.

### Smoothing grid on `dial_s1` (2026-12-10, `tools/dial_replay.py`)
Same frames for every setting; 10 holds (first 0.5 s trimmed), 8 real moves (step ≥ 0.1).
The raw signal reaches 90% of a move in a median 171 ms; "added lag" is on top of that.
Full table: `results/dial_replay_s1.txt`.

| alpha | dead zone | jitter (std) mean / worst | added lag median / worst | output changes/s in holds |
|---|---|---|---|---|
| 1.0 (raw) | 0 | 0.0138 / 0.0254 | 0 / 0 ms | 30.1 |
| 1.0 | 0.02 | 0.0159 / 0.0295 | 0 / 0 ms | 0.9 |
| 0.5 | 0 | 0.0136 / 0.0259 | 31 / 33 ms | 30.1 |
| 0.5 | 0.02 | 0.0148 / 0.0299 | 31 / 33 ms | 0.7 |
| 0.3 | 0 | 0.0137 / 0.0270 | 79 / 125 ms | 30.1 |
| 0.3 | 0.02 | 0.0148 / 0.0290 | 79 / 125 ms | 0.8 |
| 0.3 | 0.03 | 0.0133 / 0.0316 | 79 / 469 ms | 0.4 |
| 0.1 | 0 | 0.0125 / 0.0287 | 344 / 500 ms | 30.1 |
| 0.1 | 0.03 | 0.0093 / 0.0252 | 454 / 564 ms | 0.7 |

**Finding: the planned jitter metric (std-dev over a hold) barely responds to smoothing**
(0.0138 raw → 0.0137 at alpha 0.3 → 0.0125 at 0.1). Check of the cause (one-off script, same
holds and trim): the mean frame-to-frame step falls 0.0037 (raw) → 0.0012 (alpha 0.3) →
0.0006 (alpha 0.1), but the range within a hold barely falls (0.062 → 0.059 → 0.044). So the
std-dev mostly measures the hand **slowly drifting** during a 5 s hold (about ±1–2% volume),
which a smoothing filter is designed to follow, not frame-to-frame noise. Smoothing removes
the fast flicker (~3× smaller steps at alpha 0.3); the dead zone removes ~97% of the output
changes (30.1 → 0.8/s at 0.02) with no added lag. Setting not chosen at this point: that needed
a frame-to-frame metric and a live feel test (both below).

**Frame-to-frame metric added** (`hold_step_jitter()`: mean |output change| between
neighbouring kept frames in each hold, no step across a missing frame; same holds and trim).
This is the metric that responds to smoothing:

| alpha | dead zone 0: step mean | added lag median | dead zone 0.02: step mean | changes/s |
|---|---|---|---|---|
| 1.0 (raw) | 0.0037 | 0 ms | 0.0005 | 0.9 |
| 0.7 | 0.0025 | 0 ms | 0.0004 | 0.8 |
| 0.5 | 0.0018 (−51%) | 31 ms | 0.0004 | 0.7 |
| 0.3 | 0.0012 (−68%) | 79 ms | 0.0004 | 0.8 |
| 0.2 | 0.0009 (−76%) | 140 ms | 0.0003 | 0.8 |
| 0.1 | 0.0006 (−84%) | 344 ms | 0.0002 | 1.0 |

Reading: EMA alone cuts flicker roughly in proportion to how much lag it adds. The dead zone
(0.02) cuts it further (to 0.0004 or less) at no added lag, so with the dead zone on, extra
smoothing below alpha 0.5 buys almost nothing offline (0.0004 → 0.0003) but costs 50–300 ms more.
With a dead zone, the step mean = rare jumps ≥ 0.02 averaged over all frames, so changes/s is the
clearer description there. Candidate settings for the live feel test: alpha 0.5 or 0.3, dead zone 0.02.

### Live feel test: selection rule (decided 2026-12-10, before any live trial)
- **Rule:** choose the setting with the **least smoothing (highest alpha) that passes all three
  checks**, dead zone fixed at 0.02. Try in order alpha 1.0 → 0.7 → 0.5 → 0.3 and stop at the first
  pass. If none pass, try dead zone 0.03 next.
- **Conditions:** `python tools/volume_dial.py --alpha A --dead-zone 0.02` (live, real system
  volume), ~50 cm, normal light, right hand; read the "system" value on the overlay.
- **Checks (pass/fail):**
  1. **Steady:** hold still at ~0.50 for 5 s, three times → the system value changes at most once per hold.
  2. **Precise:** aim for 0.30 → 0.60 → 0.30 → land within ±0.02 of the target in under 2 s each
     time, without overshooting and correcting.
  3. **Responsive:** a quick big move (low → high) feels instant (no visible catching up), and a
     small 0.03–0.05 nudge registers (not sticky).
- **Why:** lag is the cost and flicker is the problem, so take the cheapest setting that solves it
  (same reasoning as the 220 ms debounce). Starting at alpha 1.0 tests whether the dead zone alone
  is enough (offline: 30.1 → 0.9 changes/s at 0 ms added lag). Check 3's nudge tests dead-zone
  stickiness, which the offline replay can't measure.

### Live feel test: results (2026-12-11, rule above applied as written)
Conditions as pre-registered: `tools/volume_dial.py`, live system volume, dead zone 0.02. One
user, one session; pass/fail is my own judgement against the three checks (no timing
instrument), so this is a qualitative test that backs up the offline grid, not a measurement.

| alpha | 1. Steady (hold ~0.50, 5 s ×3) | 2. Precise (0.30 → 0.60 → 0.30) | 3. Responsive (big move + nudge) | Result |
|---|---|---|---|---|
| 1.0 | **fail**: system value flickered at least once per hold | pass: no lag | pass: instant, nudge not sticky | fail |
| 0.7 | **fail**: still flickered sometimes on holds | pass: little overshoot, no lag | pass | fail |
| 0.5 | pass: almost no flicker | pass: precise, little overshoot | pass: no noticeable lag | **pass, chosen** |

**Chosen setting: alpha 0.5, dead zone 0.02** (first pass in the pre-set order; 0.3 not needed).
Now the defaults of `tools/volume_dial.py`. Agrees with the offline grid: 0.5 has −51%
frame-to-frame flicker vs raw for 31 ms median added lag, small enough not to be felt; at 1.0 and
0.7 the dead zone alone left visible flicker on holds, so the dead zone is not enough on its own.
Check 3 also shows the 0.02 dead zone is not sticky for 0.03–0.05 nudges, which the offline replay
could not test.

### Dial in the main app: mode design (decided 2026-12-11, before any code or measurement)
- **Entry: hold a pinch** (distance < 0.3 hand sizes) for **500 ms**. Longer than the 220 ms gesture
  debounce on purpose: entering the dial by accident is worse than a slightly slower entry. Options
  rejected: a learned dial gesture (most work: new test clips + retraining, and repeats the thumbs-up
  story; kept as the fallback if accidental entries turn out too high) and a keyboard toggle (not touchless).
- **All trigger gestures are ignored in ENTERING and DIAL.** ENTERING too, because the pinch could be
  misread as a trigger and fire after 220 ms, before the 500 ms entry finishes.
- **Exit without the classifier:** hand gone > 300 ms (main exit, like lifting a mouse; 300 ms rides
  over tracking dropouts) or pinch distance still (moved ≤ 0.05) for 2 s. Not a fist or open-hand exit:
  a pinch with curled fingers can read as FIST, and opening the hand means "volume up".
- **Re-arm with hysteresis:** after leaving, fingers must open past 0.5 (or the hand leave) before a new
  pinch can enter; same reason as the gesture release rule.
- **Clutch (next step):** on entry, the volume continues from where it was and only *changes* in
  pinch distance move it, so entering with a pinch (distance ≈ 0) doesn't drop the volume to 0.
- All values are starting points; the hold time is to be chosen by measurement (accidental entries
  per minute on the test set's "not trying" clips), with the rule pre-registered here first.

### Dial mode hold time: measurement plan and selection rule (pre-registered 2026-12-11, before any run)
- **Tool:** `python tools/dial_mode_replay.py` (fixed test set `data/test/`, CSV timestamps as the clock).
  Every clip is recorded without any intent to dial, so **every ENTER_DIAL is accidental**.
- **Settings compared:** enter hold 300 / 500 / 800 / 1000 ms; everything else at the `dial_mode.py`
  defaults (pinch_enter 0.3, release 0.5, lost 300 ms, idle 2 s).
- **Primary metric:** accidental entries per minute on `not_trying.csv` (natural movement).
- **Secondary:** accidental entries on every other clip (held gestures, hard cases); pinch starts
  (how often ENTERING begins: the safety margin); dial share (% of hand frames outside GESTURES, when
  gestures are blocked); and the gesture cost: intended triggers (hits/missed) and false triggers with
  the gate on vs off, using the app's ML setup (THUMBS_UP + INDEX_POINT, 220 ms, release).
- **Selection rule:** the **shortest hold with 0 accidental entries on `not_trying.csv` and no intended
  trigger lost to the gate**. If no hold reaches 0, take the one with the fewest, and the next step is a
  stricter pinch_enter (0.2), measured the same way, before considering a learned dial gesture.
- **Not measured here:** whether an intended pinch enters reliably and how fast (no clip has intended
  pinches); that's for the live test after the dial is wired into the app.

### Dial mode hold time: results (2026-12-11, `python tools/dial_mode_replay.py`, ML setup)
Accidental entries (every entry is accidental) and gesture cost (gate off → on), hold 300 / 500 / 800 / 1000 ms:

| clip | entries 300 / 500 / 800 / 1000 | dial share (500 ms) | gestures, gate off → on (500 ms) |
|---|---|---|---|
| not_trying (122 s) | 5 / 4 / 4 / 4 (1.96/min at 500) | 71.5% | 6 → 3 false |
| intended (palm + point, 112 s) | 5 / 5 / 5 / 5 | 81.6% | 9/19 → 3/19 hit (the 10 palm attempts can't hit with ML triggers) |
| intended_thumbs_up (70 s) | 3 / 2 / 2 / 2 | 97.3% | 10/10 → 1/10 hit |
| held, held_thumbs_up, 4 hard clips | 9 / 9 / 8 / 8 in total | 0.6–92.5% | n/a |
| **all clips (10.1 min)** | **22 / 20 / 19 / 19 (1.98/min at 500)** | | |

Dial share: the first run had a bug in `dial_share()` (hand frames paired with the wrong modes;
only clips with no-hand frames affected: not_trying 65.3 → 71.5%, intended 80.1 → 81.6%,
intended_thumbs_up 97.1 → 97.3%). Corrected values above; a test now catches it.

**Selection rule applied: fails.** No hold reaches 0 entries on not_trying (fewest: 4, from 500 ms
up), and the gate loses intended triggers at every hold. By the pre-set rule the next step would be
pinch_enter 0.2. **Hold time barely matters (22 → 19)**, so the diagnosis below was run first
(one-off script, 500 ms, all clips):
- **Entry: a curled hand looks like a pinch.** Share of hand frames with pinch distance < 0.3, on
  the clips where the label is reliable (held + hard): FIST 3–99% (42–66% typical), relaxed NONE
  0–24% (not_trying 24%), OPEN_PALM / INDEX_POINT / THUMBS_UP 0–1%. In a fist or relaxed hand the
  thumb tip rests on the curled index tip, and these poses are held for seconds, so a longer hold
  can't filter them. A stricter 0.2 only partly helps (all clips: FIST 45.7% → 9.4%, NONE 17.7% →
  7.5% of frames). Labels at the 20 entries: NONE 8, FIST 5, INDEX_POINT 3, OPEN_PALM 2,
  THUMBS_UP 2 (the last three from intended clips, where the label also covers the hand resting
  between attempts).
- **Exit: the idle exit doesn't work in normal movement.** Of 20 DIAL periods, 12 ended idle,
  5 hand gone, 3 were still in DIAL at the clip end; median length 9.6 s, longest 80.8 s. Moving
  the hand keeps changing the pinch distance, which resets the 2 s idle timer. This, not the entry
  rate, is why the dial share is 70–97% and the gate blocks most intended gestures.

### Dial mode redesign: plan and selection rule (pre-registered 2026-12-11, before any code or run)
- **Why:** the hold-time run showed (a) curled hands (fist, relaxed) are pinch-close and held for
  seconds, so hold time can't filter them, and (b) the idle exit doesn't fire during normal movement.
- **Design C (candidate), "dial pose":** entry needs pinch distance < 0.3 **and** middle, ring and pinky
  extended (`is_dial_pose()`, using the unchanged finger rule `is_finger_extended()`), like an "OK" sign.
  A fist or relaxed hand has those fingers curled. In DIAL, a frame without the dial pose counts like a
  frame without a hand, so **losing the pose for > 300 ms exits**; the idle exit stays.
- **Compared on the same test set and ML gate setup** (hold 300 / 500 / 800 / 1000 ms):
  A = distance only, 0.3 (the run above, the baseline); B = distance only, 0.2 (the step the earlier
  rule named, run for the record); C = dial pose, 0.3. Extra metric: length of each DIAL period.
- **Selection rule:** adopt **C at its shortest hold with 0 accidental entries on not_trying.csv and
  no intended trigger lost to the gate** (gate-on hits = gate-off hits on both intended clips). If no
  hold of C passes, take B if one of its holds passes the same test; if neither passes, the next step
  is a learned dial gesture.
- **No thresholds are tuned on the test set:** 0.3, 0.5, 300 ms and 2 s stay; the pose test is the
  existing finger rule. The redesign itself was prompted by the test set (like the ML augmentation
  fix), so the live test of intended entries afterwards is the independent check.

### Dial mode redesign: results (2026-12-11, `python tools/dial_mode_replay.py`, ML gate setup)
Accidental entries per design and hold (all clips, 10.1 min; every entry is accidental):

| design | 300 ms | 500 ms | 800 ms | 1000 ms | not_trying entries (500 ms) | intended hits lost to the gate (500 ms) | gestures blocked, not_trying (500 ms) |
|---|---|---|---|---|---|---|---|
| A distance 0.3 | 22 | 20 | 19 | 19 | 4 | 15 (6 point + 9 thumbs-up) | 71.5% |
| B distance 0.2 | 16 | 10 | 8 | 7 | 1 | 10 (3 point + 7 thumbs-up) | 15.8% |
| **C dial pose 0.3** | **0** | **0** | **0** | **0** | **0** | **0** (9/19 → 9/19, 10/10 → 10/10) | **0.6%** |

(intended.csv: the 10 open-palm attempts can't hit with the ML triggers, so 9/19 is the gate-off maximum.)
On not_trying, C leaves the false triggers unchanged (6 → 6); A and B "reduced" them only by blocking
gestures for 14–72% of the time. B shows the trade-off a threshold can't escape: fewer entries but
longer stuck periods (hard_dim: one entry lasting 14 s) and still 8–12 lost hits.

**Rule applied: C passes at every hold → adopted at the shortest, 300 ms** (`ENTER_MS = 300`).

**Margin (one-off check, after the run, design C with no entry):** 26 accidental pinch starts in all.
Measured from the first ENTERING frame to the first frame after it, the longest were 313 / 313 / 282 /
281 ms (all hard_dim, dim light, ~32 ms frames), so the longest accidental pinch was held for **about
280 ms, just under 300**. not_trying: longest 236 (held ≤ ~205 ms). So 300 ms passes the rule with a
**thin margin in dim light**; 500 ms would leave ~200 ms. Not changed (the rule was fixed in advance),
but noted as the main risk. **Pre-registered now, before the live test:** if the live test shows any
accidental entry, move to 500 ms (already measured: 0 entries, 0 hits lost) and re-test.

Caveats: no test clip contains an intended dial pose, so these numbers only show that C doesn't
trigger by accident; whether a deliberate OK-sign enters reliably (and how fast) is for the live test.
The redesign was prompted by the test set, but no threshold was tuned on it.

### Dial entry without a volume jump: soft pickup instead of a clutch (decided 2026-12-11)
- The planned **relative clutch** (on entry remember volume + distance; only changes in distance count)
  has a flaw found before coding: entry is a pinch, already the smallest distance, so from there the
  fingers can only open and the volume could **never go down**.
- **Chosen: soft pickup** (MIDI controllers' "pickup mode"): on entry the volume holds; it follows the
  absolute target only once the target reaches it (within 0.05, or crossing it between two frames, so a
  fast move can't skip the band). Then it follows up and down. Pipeline in DIAL:
  distance → `distance_to_volume` → `SoftPickup` → `VolumeSmoother` (alpha 0.5, dead zone 0.02) → Windows.
- Tolerance 0.05 is a starting value, to be checked in the live test (e.g. time from entry to pickup).

### Dial in the live app: wiring (2026-12-11)
- `python -m controller.main --dial` (with `--classifier ml`: the setup measured in replay). Per frame:
  pinch distance + `is_dial_pose()` → `DialMode` → gate (`gesture_for_controller`) → `GestureController`;
  in DIAL with the pose: `VolumeDial` = `distance_to_volume` → `SoftPickup` (0.05) → `VolumeSmoother`
  (alpha 0.5, dead zone 0.02) → Windows volume. Without `--dial` the app is unchanged.
- Volume only moves on frames WITH the dial pose (a half-dropped hand gives a meaningless distance during
  the 300 ms before the exit fires). Each entry resets the smoother, so a session never glides from the last one.
- Console log per session: `DIAL ON (pose held … ms)`, `PICKED UP after … ms`, `DIAL OFF after … s (reason)`.
- Tests: `tests/test_volume_dial_path.py` (6, FakeVolume). 239 tests pass.

### Dial live test: protocol (PRE-REGISTERED 2026-12-11, before any run)
Setup as the earlier live tests: Spotify playing, about 50 cm, normal light. Practise first with
`--dry-run`. Real run, console saved:
`python -u -m controller.main --classifier ml --dial | Tee-Object results\dial_live_s1.txt`
1. **Intended entries (20 tries):** hand down → OK sign → set the volume to the cued level (alternate
   about 30% / 70%, judged on the overlay bar) → drop the hand. Per try: entered on the first attempt?
   (`DIAL ON`), picked up? and entry → pickup time (`PICKED UP after`), any unwanted `DIAL OFF` while
   still dialling, and the exit reason.
2. **Normal use (5 min, timed):** music on, normal hand movement in view, plus 10 thumbs-up and 10
   index-point actions spread through it, no dialling. Count `DIAL ON` lines (all accidental) and the
   actions: correct / missed / wrong.
- **Pass rules (fixed before running):** entries ≥ 18/20 on the first attempt; pickup in every entered
  try; 0 unwanted exits; **0 accidental entries** (already pre-registered: any → `ENTER_MS` 500 and
  re-run both parts); gestures 20/20 correct.
- If entries or pickup fail, the run is logged as is and the cause diagnosed (pose not seen? tolerance
  too tight?) before any change; no setting is tuned during the run. Tolerance 0.05 is checked here
  with the entry → pickup times.
- **Unwanted exit (defined before running):** any `DIAL OFF` before the cued level is reached. An idle
  exit after reaching the level and holding still is a normal exit.

### Dial live test: results (2026-12-11, protocol above applied as written)
Real run with Spotify, ML classifier, `--dial`, REAL system volume. Console: `results/dial_live_s1.txt`
(written as UTF-16 by `Tee-Object`, converted to UTF-8 before committing; text unchanged). Tally kept during the run, plus numbers parsed from the
console. The console has no wall-clock timestamps, so the part 2 duration was timed by hand.

**Part 1, intended entries**
| Measure | Result | Rule | |
|---|---|---|---|
| Entered on the first attempt | 21/21 (my tally) | ≥ 18/20 | pass |
| Picked up | 21/21 `DIAL ON` sessions | every entered try | pass |
| Unwanted exits | 0; all 21 exits were "still for 2 s, picked up" | 0 | pass |
| Pose held at entry | 312–344 ms (median 328) | (ENTER_MS 300) | |
| Entry → pickup | median 437 ms, mean 451, range 94–687 ms | (tolerance check) | |
| Session length (entry → idle exit) | median 3.5 s (2.7–4.6), including the 2 s idle wait | | |
| Final volume, ~30% cue | 0.28–0.38 (11 sessions) | not a pass rule | |
| Final volume, ~70% cue | 0.64–0.70 (10 sessions) | not a pass rule | |

- **21 sessions, not 20:** one extra intended session was done on purpose. All 21
  are counted; the rules pass with 20 or 21.
- **Tolerance 0.05 looks right:** every session picked up, with no "NEVER picked up". 16/21 picked up with
  no visible step (the volume printed at pickup = the held volume). 5/21 showed a step of 0.02–0.07, which
  is where the fingers moved fast and the **crossing** rule fired instead of the tolerance band. The first
  smoothed frame halves that jump. No pickup took longer than 0.7 s.
- The pose-held times are 300 ms plus up to about one frame, rounded to Windows' ~15.6 ms
  `time.monotonic()` tick. Entry fires on the first frame past 300 ms, as designed.
- Final levels were judged by eye on the overlay bar. They show the dial is usable (about ±0.08 around the
  cue), not a precision measure.

**Part 2, normal use (5 min, no dialling)**
| Measure | Result | Rule | |
|---|---|---|---|
| Accidental entries | **0** (all 21 `DIAL ON` lines come before the first action, i.e. in part 1) | 0 | pass, ENTER_MS stays 300 |
| Actions logged | 21: 11 × THUMBS_UP → playpause, 10 × INDEX_POINT → nexttrack | | |
| Wrong actions | 0 (my tally) | | |
| Detection → action (console) | 234–266 ms (median 235) | (debounce 220 ms + 1 frame) | |
| Gestures correct | **21/21** (11 thumbs-ups were performed) | 20/20 | pass |

- One more thumbs-up than cued was performed, so 21 intended actions, 21 correct,
  0 missed, 0 wrong.
- **Verdict: PASS on every pre-registered rule.** Intended entries 21/21 first attempt, 21/21 picked up
  (median 437 ms), 0 unwanted exits, 0 accidental entries in 5 min of normal use, gestures 21/21 with the
  dial enabled. **ENTER_MS stays at 300 ms** and the pickup tolerance stays at 0.05. Caveat: one session,
  normal light only; the thin dim-light margin from the replay (longest accidental pinch ~280 ms) was not
  re-tested live.
- **Live false triggers (side result of part 2, not a pre-registered metric):** 0 unintended actions in
  ~5 min of normal movement with the ML + thumbs-up setup and the dial on (all 21 actions were intended).
  The offline replay of `not_trying.csv` gives 2.94/min for the same triggers (~15 expected in 5 min).
  Not a like-for-like comparison: one session, and I knew it was a test, so the movement was
  probably less varied than the recorded natural-movement clip. Report as "0 in one 5-minute live session",
  never as a rate or as replacing the replay figure.

### Default app settings (2026-12-11, after the live test)
- `python -m controller.main` now runs the measured final setup by default: **ML classifier + volume dial**.
  `--classifier rules` and `--no-dial` give the earlier configurations; `--dial` still works, so every
  logged command runs unchanged. Tools (`replay.py`, `measure_fps.py`, `measure_live.py`) keep their
  `rules` default so earlier results reproduce exactly. Tests: `tests/test_main.py` (3 new, 242 pass).

### Dial idle exit shortened: 2 s → 1.2 s (2026-12-12)
- `IDLE_SECONDS` in `controller/dial_mode.py` is now 1.2, so the dial lets go sooner once the fingers are
  still. Every dial result above, including the live test, was measured with **2 s**.
- **Replay re-run at 1.2 s** (`python tools/dial_mode_replay.py`, output
  `results/dial_mode_replay_idle_1.2s.txt`): the design in use (C, 300 ms) is unchanged, with 0 accidental
  entries and 0 intended gestures lost. The rejected designs still fail, but their counts differ from the
  2 s tables above (all clips at 500 ms: A 20 → 27 entries, B 10 → 12), because a shorter exit lets the
  same hand enter again.
- **Not re-tested live:** the shorter exit could end a session while the fingers are paused on purpose.
  The clips contain no intended dialling, so the replay can't show that.

### MediaPipe 1.3.0 → 1.4.0: forced by Smart App Control (2026-12-12)
- **Problem:** the app stopped starting with `OSError: [WinError 4551] An Application Control policy has
  blocked this file`. Windows Code Integrity log (event 3077, Smart App Control policy) shows the
  block happens when `mediapipe/tasks/c/libmediapipe.dll` loads. That DLL is unsigned, so SAC allows it
  only on cloud reputation. The file was unchanged since install (8 Dec) and worked on 11 Dec. The first
  block was 2026-12-12 11:34, after Windows update KB5143579 (installed 11 Dec). Cause not provable from
  the logs: the update or a changed cloud verdict.
- **Options:** turning SAC off was rejected (it can't be turned back on without resetting Windows).
- **Fix:** MediaPipe **1.4.0**. Its DLL loads (tested first in a throwaway venv). Same Tasks API, same
  `models/hand_landmarker.task`, no code changes. 242/242 tests pass. Now pinned in `requirements.txt`.
- **Effect on logged results:** none for replay results (the CSVs store landmarks, so they don't run
  MediaPipe). All live numbers above (FPS, timing, Spotify and dial tests) were measured on **1.3.0**.
- **Live check on 1.4.0 (2026-12-12):** `python -m controller.main --dry-run` works, then
  `python tools/measure_fps.py --mode full --classifier ml`, 30 s, 640×480, hand in view:

| Run | FPS | MediaPipe | Classifier (hand frames) | Our processing total mean / p95 | Notes |
|---|---|---|---|---|---|
| full-ml, MediaPipe 1.4.0 | 30.1 | 6.7 ms | 2.6 ms (median 2.6, p95 2.8) | 9.7 / 10.2 ms | 904 frames, hand 100% |

- **No slowdown on 1.4.0:** MediaPipe 6.7 ms vs 6.8 ms in the first runs (1.3.0, also 30 FPS). FPS is still
  camera-limited (camera wait 21 ms mean); processing alone would allow ~103 FPS. This is not a
  like-for-like A/B: different sessions and light, and 1.3.0 can't run on this machine any more.
  The 2026-12-10 ML run (20.3 FPS, 8.4 ms) was in dimmer light, so don't compare with it.

# Touchless Webcam Media Controller

Control Spotify (or any media player) with hand gestures through a laptop webcam: play/pause,
next track, and a pinch "volume dial". No extra hardware, no cloud, ~10 ms of processing per
frame on a CPU.

![Demo (rules mode): open palm pauses the music, pointing skips the track](docs/demo.gif)

| Gesture | Default (ML classifier) | Rules mode (`--classifier rules`) |
|---|---|---|
| 👍 Thumbs up | Play / pause | (can't be detected) |
| ✋ Open palm | Nothing | Play / pause |
| ☝️ Index point | Next track | Next track |
| ✊ Fist | Nothing (neutral "reset" pose) | Nothing |
| 👌 OK sign, held 0.3 s | **Volume dial:** the thumb–index gap sets the Windows volume | Same (`--no-dial` turns it off) |

**The core problem:** a hand-tracking model's answer flickers from frame to frame. Pressing a
key every time it says "open palm" would toggle the music constantly. Most of this project
is the control logic that turns that noise into deliberate actions, a trained classifier
that makes a rarer trigger gesture possible, a volume dial that shares the hand with the
gestures without stealing them, and the **measurements** that show all of it works.

## Results

All numbers are measured, with the method and conditions logged in [results.md](results.md).

**False triggers during natural hand movement, step by step** (same 122 s recording, replayed):

| Version | False triggers / min |
|---|---|
| Naive: fire whenever the label changes to a trigger | 58.4 |
| + state machine (220 ms debounce, cooldown, re-arm on release) | 16.2 |
| + trained ML classifier, same trigger gestures | 6.9 |
| **+ thumbs-up as the play/pause gesture instead of open palm** | **2.9** (−82% vs the rules) |

- **200/200 cued gestures performed correctly live with Spotify** (120 in rules mode, 80 in
  ML mode, in bright and dim light), with no wrong actions, no misses and Spotify reacting
  every time.
- **~0.8–0.9 s from cue to action** in good light (rules 797 ms, ML 906 ms median). About
  0.56 s of that is human reaction and forming the shape; the control logic adds ~234–250 ms.
- **Low-light fix:** dim light drops the webcam from 30 to ~10 FPS, which tripled the delay
  of a frame-counted debounce. A time-based debounce cut the control-logic delay from 687 to
  297 ms (−57%) with identical behaviour at 30 FPS.

| Metric | Rules | ML (RandomForest) | Method |
|---|---|---|---|
| Accuracy, held poses | 99.3% | 99.2% | Fixed test set |
| Accuracy, hard cases (tilted, other hand, far, dim) | 99.4% | 99.1% | Fixed test set, mean of 4 clips |
| Thumbs-up detected | impossible | 97.2% held, 10/10 intended | Fixed test set |
| Live end-to-end, cued trials | 120/120 | 80/80 | `tools/measure_live.py` with Spotify |
| Processing per frame | 7.1 ms | 9.7 ms (classifier 2.6 ms) | Live, 30 s, `tools/measure_fps.py`; rules on MediaPipe 1.3.0, ML on the current 1.4.0 |
| Frame rate | 30.1 FPS | 30.1 FPS | Camera-limited in both |

**Volume dial** (live, real Windows volume, ML mode, one session in normal light; rules fixed before the run; idle exit 2 s at the time, now 1.2 s):

| Metric | Result |
|---|---|
| Deliberate OK-sign entries | 21/21 on the first attempt, 0 unwanted exits |
| Entry → volume "picked up" | median 437 ms (94–687 ms), 21/21 |
| Accidental dial entries | 0 in 5 min of normal movement (replay: 0 in 10.1 min of test clips) |
| Gestures with the dial on | 21/21 correct, 0 wrong, 0 missed |
| Smoothing (alpha 0.5, dead zone 0.02) | −51% frame-to-frame flicker for 31 ms added lag (offline replay) |

## The ML upgrade: what went wrong and how it was fixed

The ML classifier (scikit-learn RandomForest on 63 wrist-relative, size-normalised landmark
coordinates) scored 97.7% when validated on unseen recording sessions. On the fixed test
set it then **failed completely on mirrored open palms (0%)** and scored 78% on tilted hands, cases the
rules handled at 99%. Every training palm was the same way round, so the model had learned
"a palm has its thumb on this side". The rules only compare distances, so mirroring and
rotation can't affect them.

The fix was done without tuning on the test set:

1. **A separate validation set** (normal, left hand, back of hand, tilted) was recorded
   *before* any fix. It reproduced the problem: 78.1% mean, mirrored palms 0%.
2. **Data augmentation:** each training frame also gets a mirrored copy and a copy rotated
   by a random ±30° (aspect-ratio corrected). Validation went to 92.6%, with no loss on
   normal hands (99.2% → 99.3%).
3. **A selection rule set in advance:** a second variant (±60° rotation) scored a higher
   mean (93.9%) but dropped normal hands to 98.7%, under the pre-set 99% bar, so it was
   **not** used, and it was logged as a finding.
4. **The test set was re-run once:** hard cases 82.1% → 99.1%, level with the rules. Retraining
   with fixed seeds reproduces the validation output byte-for-byte.

The trade-off is measured both ways: thumbs-up mode costs ~0.1–0.16 s per action (the hand
passes through a fist-like shape on the way up), and it gives 82% fewer false triggers.

## The volume dial: designed by measurement

Making an OK sign and holding it for 0.3 s turns the hand into a dial: the gap between the thumb
and index tips (divided by hand size, so distance to the camera doesn't matter) sets the
Windows volume through pycaw. Three problems had to be solved, each with a measurement:

1. **Flicker.** The raw gap wobbles from frame to frame. An offline replay of a recorded dial
   clip compared smoothing settings on the same frames. The first jitter metric (std-dev over a
   hold) barely moved with smoothing: it was measuring the hand slowly drifting, not flicker. A
   frame-to-frame metric did respond. A live feel test with a rule fixed in advance (least
   smoothing that is steady, precise and responsive) chose **alpha 0.5 + a 0.02 dead zone**:
   −51% flicker for 31 ms of lag. The dead zone alone was not enough.
2. **When is the hand a dial?** The first design ("hold a pinch") failed its test on the
   fixed test set: ~2 accidental entries per minute, and a longer hold barely helped (22 → 19).
   The diagnosis: in a fist or a relaxed hand the thumb rests on the curled index finger, so
   42–66% of fist frames look like a pinch. Worse, moving the hand kept the dial from timing
   out, so gestures were blocked 70–97% of the time. **The fix was a pose, not a threshold:**
   pinch *plus* the other three fingers straight (an OK sign). Result: **0 accidental entries
   and 0 gestures lost** (a stricter pinch threshold still had 10 entries and lost 10 gestures).
3. **No volume jump on entry.** You enter with a pinch, which maps to 0% volume. A relative
   "clutch" was planned, but it was rejected before coding: starting from a pinch the fingers can
   only open, so the volume could never go down. Instead, **soft pickup** (as on MIDI
   controllers): the volume holds until the fingers "catch" it, then follows them both ways.

The live test (protocol fixed before the run) was the independent check: 21/21 entries, every
session picked up (median 437 ms), 0 accidental entries and every gesture still correct.

## How it works

```mermaid
flowchart LR
    A[Webcam<br/>OpenCV] --> B[Perception<br/>MediaPipe: 21 landmarks]
    B --> C[Classification<br/>RandomForest or rules]
    C --> G{Gate:<br/>dial mode?}
    G -->|no| D[Control logic<br/>debounce + cooldown]
    D --> E[Actuation<br/>media key]
    B --> P[Pinch gap +<br/>OK-sign pose]
    P --> M[Dial mode<br/>state machine]
    M --> G
    M -->|in DIAL| V[Soft pickup +<br/>smoothing]
    V --> W[Windows volume<br/>pycaw]
```

1. **Perception** ([perception.py](controller/perception.py)): Google's MediaPipe
   HandLandmarker finds 21 points on the hand in each frame.
2. **Classification**, one of two:
   - **Rules** ([gestures.py](controller/gestures.py)): a finger counts as extended if its tip
     is further from the wrist than its middle knuckle. Distances, not "tip above knuckle",
     so it still works with the hand tilted.
   - **ML** ([ml/](ml/)): landmarks relative to the wrist, divided by the wrist-to-knuckle
     distance, into a 100-tree RandomForest trained on ~8,900 frames from three sessions
     (plus mirrored and rotated copies).
3. **Control logic** ([control.py](controller/control.py)): a small state machine. The set of
   trigger gestures is a parameter, so each classifier uses its own.

   ```mermaid
   stateDiagram-v2
       IDLE --> DETECTING: trigger gesture
       DETECTING --> DETECTING: same gesture, held < 220 ms
       DETECTING --> IDLE: fist / other / no hand
       DETECTING --> COOLDOWN: held 220 ms → FIRE
       COOLDOWN --> IDLE: 1.5 s passed AND hand released
   ```
4. **Actuation** ([actions.py](controller/actions.py)): PyAutoGUI presses a Windows media key.
   Windows routes it to whatever is playing, so Spotify reacts even in the background.
5. **Volume dial** ([dial_mode.py](controller/dial_mode.py), [volume.py](controller/volume.py)):
   a second state machine (GESTURES → ENTERING → DIAL) decides when the hand is a dial. While
   it is entering or dialling, the gesture controller is gated off. In DIAL: gap → target
   volume → soft pickup → smoother → Windows. It exits when the OK sign is gone for 0.3 s or
   the fingers are still for 1.2 s. The fingers must open before the next entry (hysteresis).

## Design decisions

Each decision is backed by a comparison in [results.md](results.md):

- **Debounce of 220 ms (originally 8 frames).** 3, 5 and 8 frames were compared on a fixed,
  pre-recorded test set; 8 gave the fewest false triggers with no extra misses. Live tests
  showed that a frame count gets slower in dim light, so it became the time equivalent,
  220 ms, derived rather than tuned.
- **Re-arm on release.** After firing, the hand must drop or change before it can fire again,
  so holding a palm gives one play/pause instead of toggling every ~1.7 s (3 vs 20 actions).
- **The fist is neutral.** A safe pose that always resets the state machine.
- **Thumbs-up replaces the open palm (ML mode).** Open palms happen naturally (talking,
  reaching); thumbs-up rarely does. The rules can't see a thumbs-up, which is why it needed ML.
- **Volume dial entry is a pose (OK sign), not a pinch distance.** A pinch threshold can't
  tell a pinch from a fist; three straight fingers can. Chosen over a stricter threshold and
  four hold times by a rule fixed before the run.
- **Soft pickup instead of a clutch** (see above), and **smoothing chosen as the least that
  passes a live feel test**, the same "cheapest fix that works" reasoning as the 220 ms debounce.
- **Gestures are ignored while dialling and while entering the dial.** The 220 ms gesture
  debounce is shorter than the 300 ms entry, so a dial pose could otherwise fire play/pause.
- **Validation split by recording session**, never by random frames: neighbouring frames are
  near-copies, so a random split would flatter the model.
- **Three separate datasets:** training (3 sessions), validation (4 clips, for choosing
  fixes) and the fixed test set (9 clips, for reporting). The test set is never trained on
  or tuned against.
- **An injected clock and an injected key press.** `update(gesture, now)` and
  `perform_action(..., press=...)` let the tests run instantly without a webcam or real keys.

## Limitations

- **One person, one room, recorded within a day or two.** The ML model has only seen one
  person's hands; it is not shown to work for other people.
- **Remaining false triggers (2.9/min in ML mode) come mostly from the index point** (5 of 6),
  which also happens naturally. A different next-track gesture or an "arming" gesture would be
  the next step.
- **Live trials were cued**, with the hand lowered between gestures. Both systems had 0 false
  triggers there; the per-minute figures come from replaying natural movement.
- The three training sessions were recorded minutes apart (different light and position), so
  the session-split validation may be slightly optimistic.
- **The volume dial was tested live in one session, in normal light**, with a 2 s idle exit. It was
  shortened to 1.2 s afterwards. The replay still gives 0 accidental entries and no lost gestures, but
  the live test hasn't been repeated with the new value. In dim light the
  longest accidental pinch in the replay lasted ~280 ms, just under the 300 ms entry hold, so
  the margin is thin there. The fallback (500 ms, already measured: 0 entries) is documented.
- **Windows only** (media keys through PyAutoGUI, volume through pycaw), one hand at a time.

## Install and run

Requires Windows and Python 3.12 (MediaPipe doesn't support 3.14 yet).

```powershell
git clone https://github.com/PremMagdum/media-controller-with-gestures.git
cd media-controller-with-gestures
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Download the hand-landmark model (~7.8 MB, not stored in the repo)
New-Item -ItemType Directory -Force models
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile models/hand_landmarker.task

# Train the ML model (a few seconds; the default mode needs it)
python -m ml.train
```

scikit-learn is pinned to 1.9.1: on Windows with Smart App Control, 1.10.0's compiled files
were blocked.

Then start Spotify and run:

```powershell
python -m controller.main --dry-run                   # ML + volume dial; shows what it WOULD do
python -m controller.main                             # ML + volume dial; real keys, real volume
python -m controller.main --no-dial                   # gestures only
python -m controller.main --classifier rules          # hand-written rules (open palm = play/pause)
```

Press `q` in the video window to quit. In dry-run mode the dial moves a pretend volume. PyAutoGUI's fail-safe is on: moving the mouse to a
screen corner stops it.

## Tests and reproducing the measurements

```powershell
pytest                                            # 242 tests, no webcam needed
python tools/replay.py                            # offline metrics, rules, on data/test/
python tools/replay.py --classifier ml --triggers THUMBS_UP INDEX_POINT
python -m ml.train                                # leave-one-session-out validation + final model
python -m ml.evaluate                             # model on the validation clips
python tools/measure_fps.py --mode full --classifier ml
python tools/measure_live.py --classifier ml      # cued live trials with Spotify
python tools/dial_replay.py                       # smoothing grid on the recorded dial clip
python tools/dial_mode_replay.py                  # accidental dial entries, designs A/B/C
```

The tests cover the gesture rules, every state-machine transition (with a fake clock at 10,
30 and 120 FPS), custom trigger sets, the key mapping (including a check that every trigger
has a key), the replay and live-trial metrics, the ML data loader, features and augmentation
(rotation keeps real pixel distances; thumbs-up is never rotated past 30°), and the volume
dial: pinch distance (unchanged when the hand turns), smoothing, flicker metrics, every dial-mode
transition, the OK-sign rule, soft pickup and the full dial path with a fake volume.

## Project structure

```
controller/    the app: perception, gestures, control, actions, dial mode, volume, main
ml/            ML classifier: data loading, features, augmentation, training, evaluation
tools/         measure_fps, record_landmarks, replay, measure_live, volume_dial, dial replays
data/test/     fixed test set (landmark CSVs only)
data/train/    ML training sessions          data/val/   validation clips
data/dial/     recorded dial clip (for the smoothing grid)
results/       raw outputs of every measurement run
results.md     every number, its method, and every design decision
tests/         pytest suite
```

## Roadmap

- **Dim-light check of the dial entry** (thin margin, see Limitations), and a second dial
  recording to confirm the smoothing grid on fresh data.
- **Fewer index-point false triggers:** a less common next-track gesture, or an arming gesture.

## Built with

Python · OpenCV · MediaPipe Tasks · scikit-learn · PyAutoGUI · pycaw · pytest

## Credit

I wrote the core logic (gesture rules, state machines, metrics, ML features and validation, volume dial). AI
assistance was used for boilerplate such as the webcam loop, tool and test scaffolding, and for help with
analysis and documentation.

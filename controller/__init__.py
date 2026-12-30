"""Touchless webcam media controller: hand gestures -> Windows media keys.

Pipeline, one module per stage:

    perception.py  webcam + MediaPipe -> 21 hand landmarks
    gestures.py    landmarks -> "OPEN_PALM" / "INDEX_POINT" / "FIST" / "NONE"
    control.py     noisy per-frame labels -> stable, intentional actions
    actions.py     confirmed gesture -> media key press
    dial_mode.py   decides when the hand is a volume dial instead of a gesture
    volume.py      pinch distance -> volume (mapping, soft pickup, smoothing)
    system_volume.py  read and set the Windows master volume
    main.py        the live app that wires them together

Run from the project root:  python -m controller.main [--dry-run] [--classifier rules] [--no-dial]
"""

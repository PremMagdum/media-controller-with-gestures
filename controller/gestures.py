"""
Classification: 21 hand landmarks -> a gesture label.

    "OPEN_PALM"   all four fingers extended AND thumb extended
    "FIST"        all four fingers curled (thumb can be in or out)
    "INDEX_POINT" index extended; middle, ring, pinky curled (thumb any)
    "NONE"        anything else (e.g. a peace sign)

Accuracy on the fixed test set: see results.md, Classification.
"""

import math

WRIST = 0

# For each of the four fingers: (tip, PIP). The PIP is the middle knuckle,
# the joint that bends most when you curl a finger.
FINGERS = {
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}

# Thumb: 2 = MCP (base knuckle), 3 = IP (joint below the tip), 4 = tip.
# Landmark 17 is the base of the pinky.
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
PINKY_MCP = 17


def distance(a, b) -> float:
    """Straight-line distance between two landmarks, using x and y only."""
    return math.hypot(a.x - b.x, a.y - b.y)


def is_finger_extended(landmarks: list, tip: int, pip: int) -> bool:
    """True if a finger (index, middle, ring or pinky) is straight.

    A straight finger's tip is further from the wrist than its middle knuckle;
    a curled one folds back in, closer than the knuckle.
    """
    tip_distance = distance(landmarks[tip], landmarks[WRIST])
    pip_distance = distance(landmarks[pip], landmarks[WRIST])
    return tip_distance > pip_distance


def is_thumb_extended(landmarks: list) -> bool:
    """True if the thumb is sticking out, False if tucked in.

    The thumb swings sideways across the palm rather than curling towards the
    wrist, so it's measured against the base of the pinky instead.
    Known weakness: it flickers (results.md, Classification).
    """
    thumb_tip_distance = distance(landmarks[THUMB_TIP], landmarks[PINKY_MCP])
    thumb_ip_distance = distance(landmarks[THUMB_IP], landmarks[PINKY_MCP])
    return thumb_tip_distance > thumb_ip_distance


def classify_gesture(landmarks: list) -> str:
    """Return "OPEN_PALM", "FIST", "INDEX_POINT" or "NONE" for one hand (21 landmarks)."""
    finger_states = {name: is_finger_extended(landmarks, tip, pip) for name, (tip, pip) in FINGERS.items()}
    thumb_state = is_thumb_extended(landmarks)

    if all(finger_states.values()) and thumb_state:
        return "OPEN_PALM"
    elif not any(finger_states.values()):
        return "FIST"
    elif finger_states["index"] and not any([finger_states["middle"], finger_states["ring"], finger_states["pinky"]]):
        return "INDEX_POINT"
    else:
        return "NONE"


def finger_states_text(landmarks: list) -> str:
    """Debug line like 'T:1 I:1 M:0 R:0 P:0' (1 = extended): shows WHICH rule is wrong."""
    states = [f"T:{int(is_thumb_extended(landmarks))}"]
    for name, (tip, pip) in FINGERS.items():
        states.append(f"{name[0].upper()}:{int(is_finger_extended(landmarks, tip, pip))}")
    return " ".join(states)

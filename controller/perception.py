"""
Perception: webcam frames -> 21 hand landmarks (MediaPipe HandLandmarker).

Also holds the drawing helpers and colours shared by the live app and tools.
"""

import time

import cv2  # OpenCV: webcam access, image conversion, drawing
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

CAMERA_INDEX = 0
MODEL_PATH = "models/hand_landmarker.task"  # downloaded model file (not in git; link in README)

# Landmark numbers MediaPipe uses for the 21 points:
#   0 = wrist
#   1-4   thumb  (4 = tip)      5-8   index  (8 = tip)
#   9-12  middle (12 = tip)     13-16 ring   (16 = tip)
#   17-20 pinky  (20 = tip)
FINGERTIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}

# Pairs of landmark numbers joined by a line when drawing, e.g. wrist -> thumb base.
HAND_CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS

# Colours in OpenCV are (Blue, Green, Red), "BGR", not RGB.
GREEN = (0, 255, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
YELLOW = (0, 255, 255)
CYAN = (255, 255, 0)

# The camera captures 640x480 and MediaPipe sees 640x480; this only makes the
# WINDOW bigger on screen, so FPS and accuracy are unchanged.
WINDOW_SCALE = 1.5


def create_landmarker() -> vision.HandLandmarker:
    """Load the pretrained hand-landmark model in VIDEO mode, one hand."""
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        # VIDEO mode: frames arrive one at a time, in order; the model uses the
        # previous frame to track the hand faster.
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    return vision.HandLandmarker.create_from_options(options)


class HandTracker:
    """Wraps the landmarker so callers don't repeat the per-frame boilerplate.

    VIDEO mode needs every frame converted BGR -> RGB and given a timestamp in
    milliseconds that always increases. This class does both.

    Usage:
        tracker = HandTracker()
        landmarks = tracker.detect(frame)   # 21 points, or None if no hand
        ...
        tracker.close()
    """

    def __init__(self) -> None:
        self.landmarker = create_landmarker()
        self.start_time = time.monotonic()
        self.last_timestamp_ms = -1

    def detect(self, frame) -> list | None:
        """Return the 21 landmarks of the hand in a (mirrored, BGR) frame, or None."""
        # OpenCV stores colours as BGR, MediaPipe expects RGB, so swap them.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # max(..., last + 1): two frames in the same millisecond still get increasing stamps.
        timestamp_ms = max(int((time.monotonic() - self.start_time) * 1000), self.last_timestamp_ms + 1)
        self.last_timestamp_ms = timestamp_ms
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        return result.hand_landmarks[0] if result.hand_landmarks else None

    def close(self) -> None:
        self.landmarker.close()


def open_camera(index: int = CAMERA_INDEX) -> cv2.VideoCapture | None:
    """Open the webcam (DirectShow starts faster on Windows). None if it fails."""
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        print(f"Could not open camera {index}. Try another CAMERA_INDEX.")
        return None
    return camera


def read_mirrored(camera: cv2.VideoCapture):
    """Read one frame, mirrored left-right (so it moves like a mirror). None on failure."""
    ok, frame = camera.read()
    if not ok:
        print("Couldn't read a frame from the camera.")
        return None
    return cv2.flip(frame, 1)


def create_window(name: str, camera: cv2.VideoCapture, scale: float = WINDOW_SCALE) -> None:
    """A resizable window, `scale` times the camera size, that keeps its shape when dragged."""
    width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH) * scale)
    height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT) * scale)
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(name, width, height)


def draw_hand(frame, landmarks) -> None:
    """Draw the hand skeleton (lines) and the 21 landmarks (dots) onto the frame.

    Landmark .x and .y are normalised (0-1), so multiply by the image size to get pixels.
    """
    height, width = frame.shape[:2]
    points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]

    for connection in HAND_CONNECTIONS:
        cv2.line(frame, points[connection.start], points[connection.end], GREEN, 2)

    for number, point in enumerate(points):
        colour = RED if number in FINGERTIPS.values() else WHITE
        cv2.circle(frame, point, 5, colour, -1)  # -1 = filled circle

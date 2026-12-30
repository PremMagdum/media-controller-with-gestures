"""
Tests for ml/data.py: loading the training CSVs. No webcam needed.

Each test writes a tiny fake CSV into a temporary folder (pytest's tmp_path),
so the expected answer is obvious.

Run from the project root:   pytest -v tests/test_ml_data.py
"""

from pathlib import Path

import pytest

from ml.data import TEST_DIR, landmarks_to_array, load_training_data, session_name

HEADER = "clip_type,frame,timestamp_ms,hand_present,true_label,intended," + ",".join(
    f"x{i},y{i},z{i}" for i in range(21)
)


def write_clip(path: Path, rows: list[tuple[str, bool]]) -> None:
    """Write a fake recorder CSV. rows = [(label, hand_present), ...].
    Landmark i of frame f gets x = f + i / 100, so values are easy to check."""
    lines = [HEADER]
    for f, (label, hand) in enumerate(rows):
        start = f"train,{f},{f * 33},{int(hand)},{label},0,"
        if hand:
            values = ",".join(f"{f + i / 100},0.5,0.0" for i in range(21))
        else:
            values = ",".join([""] * 63)
        lines.append(start + values)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_session_name():
    assert session_name(Path("data/train/train_s2.csv")) == "s2"


def test_loads_and_stacks_sessions(tmp_path):
    write_clip(tmp_path / "train_s1.csv", [("FIST", True), ("NONE", True)])
    write_clip(tmp_path / "train_s2.csv", [("THUMBS_UP", True)])

    landmarks, labels, sessions = load_training_data(tmp_path)

    assert landmarks.shape == (3, 21, 3)
    assert list(labels) == ["FIST", "NONE", "THUMBS_UP"]
    assert list(sessions) == ["s1", "s1", "s2"]


def test_skips_frames_without_a_hand(tmp_path):
    write_clip(tmp_path / "train_s1.csv", [("FIST", True), ("FIST", False), ("NONE", True)])

    landmarks, labels, _ = load_training_data(tmp_path)

    assert list(labels) == ["FIST", "NONE"]
    assert landmarks[1, 0, 0] == pytest.approx(2.0)  # the third CSV row (frame 2) is now row 1


def test_landmark_values_kept_in_order(tmp_path):
    write_clip(tmp_path / "train_s1.csv", [("FIST", True)])

    landmarks, _, _ = load_training_data(tmp_path)

    assert landmarks[0, 5].tolist() == pytest.approx([0.05, 0.5, 0.0])  # landmark 5: x = 0 + 5/100


def test_ignores_files_not_named_train(tmp_path):
    write_clip(tmp_path / "train_s1.csv", [("FIST", True)])
    write_clip(tmp_path / "notes.csv", [("NONE", True)])

    _, labels, _ = load_training_data(tmp_path)

    assert list(labels) == ["FIST"]


def test_refuses_the_test_set():
    with pytest.raises(ValueError):
        load_training_data(TEST_DIR)


def test_landmarks_to_array():
    class P:  # stands in for a MediaPipe landmark: anything with .x .y .z
        def __init__(self, x, y, z):
            self.x, self.y, self.z = x, y, z

    array = landmarks_to_array([P(i, 2 * i, 0.0) for i in range(21)])

    assert array.shape == (21, 3)
    assert array[3].tolist() == [3, 6, 0.0]

"""Unit tests for Phase 5 built-in laptop camera vision module (`vision/emma_vision.py`).

Note: These automated tests mock OpenCV's camera capture and display windows so
they run cleanly without requiring physical webcam hardware during pytest.
To test your physical laptop camera, run:
    python -m vision.emma_vision
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pytest

from config.settings import load_settings
from vision import emma_vision
from vision.emma_vision import (
    CameraInUseError,
    CameraPermissionError,
    CameraUnavailableError,
    EmmaVision,
    EmmaVisionError,
    annotate_frame,
    detect_faces,
    load_face_detector,
    start_camera,
    stop_camera,
)
from vision.face_recognition import FaceRecognizer


class FakeCapture:
    """In-memory stand-in for cv2.VideoCapture."""

    def __init__(
        self,
        opened: bool = True,
        frames: List[Tuple[bool, Any]] | None = None,
    ) -> None:
        self._opened = opened
        self._frames = list(frames) if frames is not None else [(True, np.zeros((120, 160, 3), dtype=np.uint8))]
        self.released = False
        self.read_calls = 0

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> Tuple[bool, Any]:
        self.read_calls += 1
        if self._frames:
            return self._frames.pop(0)
        return (True, np.zeros((120, 160, 3), dtype=np.uint8))

    def release(self) -> None:
        self.released = True
        self._opened = False


class FakeDetector:
    """In-memory stand-in for cv2.CascadeClassifier."""

    def __init__(self, faces: List[Tuple[int, int, int, int]] | None = None) -> None:
        self._faces = faces if faces is not None else [(10, 20, 50, 50)]
        self.calls = 0

    def empty(self) -> bool:
        return False

    def detectMultiScale(self, *args: Any, **kwargs: Any) -> List[Tuple[int, int, int, int]]:
        self.calls += 1
        return list(self._faces)


def test_camera_index_defaults_to_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CAMERA_INDEX", raising=False)
    settings = load_settings(env_path=tmp_path / "missing.env")
    assert settings.camera_index == 0


def test_load_face_detector_succeeds_with_opencv_4() -> None:
    detector = load_face_detector()
    assert detector is not None
    assert detector.empty() is False


def test_load_face_detector_missing_file_raises_vision_error(tmp_path: Path) -> None:
    with pytest.raises(EmmaVisionError):
        load_face_detector(cascade_path=tmp_path / "missing_cascade.xml")


def test_start_camera_handles_unavailable_permission_and_in_use(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Invalid negative index
    with pytest.raises(CameraUnavailableError):
        start_camera(-1)

    # 2. Camera not opened (unavailable)
    closed_cap = FakeCapture(opened=False)
    monkeypatch.setattr(emma_vision.cv2, "VideoCapture", lambda idx: closed_cap)
    with pytest.raises(CameraUnavailableError):
        start_camera(0)
    assert closed_cap.released is True

    # 3. Camera permission denied
    def raise_perm(_idx: int) -> Any:
        raise PermissionError("Windows privacy blocked access")

    monkeypatch.setattr(emma_vision.cv2, "VideoCapture", raise_perm)
    with pytest.raises(CameraPermissionError):
        start_camera(0)

    # 4. Camera opened but read() fails (in use / occupied)
    busy_cap = FakeCapture(opened=True, frames=[(False, None)])
    monkeypatch.setattr(emma_vision.cv2, "VideoCapture", lambda idx: busy_cap)
    with pytest.raises(CameraInUseError):
        start_camera(0)
    assert busy_cap.released is True


def test_stop_camera_releases_capture_and_destroys_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    cap = FakeCapture(opened=True)
    destroyed = {"called": False}

    monkeypatch.setattr(
        emma_vision.cv2,
        "destroyAllWindows",
        lambda: destroyed.__setitem__("called", True),
    )

    stop_camera(cap)
    assert cap.released is True
    assert destroyed["called"] is True


def test_detect_faces_and_annotate_frame() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detector = FakeDetector(faces=[(30, 40, 60, 60), (150, 50, 55, 55)])

    faces = detect_faces(frame, detector)
    assert faces == [(30, 40, 60, 60), (150, 50, 55, 55)]
    assert detector.calls == 1

    annotated = annotate_frame(frame, faces)
    assert annotated.shape == frame.shape
    # Drawing green bounding box & text changes pixels on the copy without mutating original.
    assert not np.array_equal(annotated, frame)
    assert np.all(frame == 0)


def test_emma_vision_run_closes_on_q_and_releases_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cap = FakeCapture(opened=True, frames=[(True, frame), (True, frame), (True, frame)])
    shown_frames: List[Any] = []
    destroyed = {"called": False}

    monkeypatch.setattr(emma_vision.cv2, "VideoCapture", lambda idx: cap)
    monkeypatch.setattr(emma_vision.cv2, "imshow", lambda win, img: shown_frames.append((win, img)))
    monkeypatch.setattr(emma_vision.cv2, "destroyAllWindows", lambda: destroyed.__setitem__("called", True))
    monkeypatch.setattr(emma_vision.cv2, "getWindowProperty", lambda win, prop: 1.0)

    # First waitKey returns no key, second returns 'q' to exit cleanly.
    keys = iter([255, ord("q")])
    monkeypatch.setattr(emma_vision.cv2, "waitKey", lambda delay: next(keys))

    vision = EmmaVision(camera_index=0, enable_recognition=False)
    vision._face_detector = FakeDetector(faces=[(20, 20, 50, 50)])

    processed = vision.run()

    assert processed == 2
    assert len(shown_frames) == 2
    assert cap.released is True
    assert vision.is_running is False
    assert destroyed["called"] is True


def test_emma_vision_integrates_face_recognition_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    # Place a recognizable pattern in box (40, 40, 80, 80)
    cv2 = emma_vision.cv2
    cv2.circle(frame, (80, 80), 25, (200, 200, 200), -1)
    cv2.circle(frame, (70, 70), 5, (20, 20, 20), -1)
    cv2.circle(frame, (90, 70), 5, (20, 20, 20), -1)

    recognizer = FaceRecognizer(known_faces_dir=tmp_path / "known_faces", threshold=0.78)
    recognizer.register_face(
        name="Vivek",
        consent_given=True,
        samples=[frame[40:120, 40:120]],
    )

    recorded_labels: List[Any] = []
    original_annotate = emma_vision.annotate_frame

    def spy_annotate(frm: Any, faces: Any, labels: Any = None) -> Any:
        recorded_labels.append(labels)
        return original_annotate(frm, faces, labels=labels)

    monkeypatch.setattr(emma_vision, "annotate_frame", spy_annotate)

    vision = EmmaVision(camera_index=0, recognizer=recognizer)
    vision._face_detector = FakeDetector(faces=[(40, 40, 80, 80), (180, 40, 80, 80)])

    annotated, faces = vision.process_frame(frame)
    assert len(faces) == 2
    assert annotated.shape == frame.shape
    assert len(recorded_labels) == 1
    assert recorded_labels[0][0].startswith("Vivek (")
    assert recorded_labels[0][1].startswith("Unknown (")


def test_vision_module_stays_separate_from_brain_and_voice() -> None:
    # vision/emma_vision.py must not import or depend on brain, voice, memory, or hardware.
    source_text = Path(emma_vision.__file__).read_text(encoding="utf-8")
    assert "emma_brain" not in source_text
    assert "emma_voice" not in source_text
    assert "emma_memory" not in source_text
    assert "arduino" not in source_text.lower()


def test_shoot_gesture_detector_upward_recoil_triggers_shoot() -> None:
    from vision.hand_gesture import ShootGestureDetector

    det = ShootGestureDetector(window_seconds=1.0, cooldown_seconds=2.0, min_motion_frames=3)
    # Build frames with a compact white hand block snapping sharply upward (recoil)
    y_positions = [160, 155, 130, 100, 75]
    results = []
    for idx, y_pos in enumerate(y_positions):
        frm = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2 = emma_vision.cv2
        cv2.rectangle(frm, (140, y_pos), (180, y_pos + 35), (255, 255, 255), -1)
        results.append(det.process_frame(frm, timestamp=10.0 + idx * 0.08))

    assert any(r.detected and r.gesture == "SHOOT" for r in results)


def test_hand_copy_tracker_masks_face_and_tracks_left_right_both() -> None:
    from vision.emma_vision import HandCopyTracker

    tracker = HandCopyTracker()
    cv2 = emma_vision.cv2
    face_boxes = [(120, 40, 80, 80)]

    # Frame 0 baseline
    f0 = np.zeros((240, 320, 3), dtype=np.uint8)
    assert tracker.process_frame(f0, faces=face_boxes) == (None, [])

    # Motion ONLY inside face region -> must NOT trigger hand motion
    f_face = f0.copy()
    cv2.rectangle(f_face, (130, 50), (190, 110), (255, 255, 255), -1)
    side_face, boxes_face = tracker.process_frame(f_face, faces=face_boxes)
    assert side_face is None
    assert boxes_face == []

    # 2 consecutive frames with left hand motion (x < 0.45 * 320) -> LEFT
    for x in (20, 40):
        frm = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frm, (x, 120), (x + 40, 175), (255, 255, 255), -1)
        side, boxes = tracker.process_frame(frm, faces=face_boxes)
    assert side == "LEFT"
    assert len(boxes) == 1

    # Transition to right hand motion (1 transition frame + 2 stable frames -> RIGHT)
    for x in (220, 240, 260):
        frm = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frm, (x, 120), (x + 40, 175), (255, 255, 255), -1)
        side, boxes = tracker.process_frame(frm, faces=face_boxes)
    assert side == "RIGHT"
    assert len(boxes) == 1

    # Transition to both hands moving -> BOTH
    for offset in (0, 15, 30):
        frm = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frm, (20 + offset, 120), (60 + offset, 175), (255, 255, 255), -1)
        cv2.rectangle(frm, (250 - offset, 120), (290 - offset, 175), (255, 255, 255), -1)
        side, boxes = tracker.process_frame(frm, faces=face_boxes)
    assert side == "BOTH"
    assert len(boxes) == 2

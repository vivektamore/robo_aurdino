"""Face detection helper and safe single-snapshot check for EMMA.

Reuses `vision.emma_vision` and `vision.face_recognition` without creating
a second continuous camera loop.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vision.emma_vision import (
    detect_faces,
    load_face_detector,
    start_camera,
    stop_camera,
)
from vision.face_recognition import FaceRecognizer

FaceBox = Tuple[int, int, int, int]


class FaceDetector:
    """Thin reusable wrapper around OpenCV's Haar Cascade detector."""

    def __init__(self, cascade_path: Optional[Path] = None) -> None:
        self.cascade_path = cascade_path
        self._detector: Optional[Any] = None

    def ensure_loaded(self) -> Any:
        """Load the Haar Cascade classifier lazily."""
        if self._detector is None:
            self._detector = load_face_detector(self.cascade_path)
        return self._detector

    def detect(self, frame: Any) -> List[FaceBox]:
        """Detect faces in a single BGR image frame."""
        detector = self.ensure_loaded()
        return detect_faces(frame, detector)


def recognize_single_snapshot(
    camera_index: int = 0,
    recognizer: Optional[FaceRecognizer] = None,
    detector: Optional[FaceDetector] = None,
) -> Dict[str, Any]:
    """Capture one frame from the built-in camera, detect/recognize faces, and release.

    Always releases the camera in a finally block and never triggers movement.
    """
    active_detector = detector if detector is not None else FaceDetector()
    active_recognizer = recognizer if recognizer is not None else FaceRecognizer()

    capture = start_camera(camera_index=camera_index)
    try:
        # Read a couple of warmup frames so auto-exposure settles, then inspect latest frame.
        frame = None
        for _ in range(3):
            ok, candidate = capture.read()
            if ok and candidate is not None:
                frame = candidate

        if frame is None:
            return {
                "face_count": 0,
                "recognized_names": [],
                "unknown_count": 0,
            }

        faces = active_detector.detect(frame)
        if not faces:
            return {
                "face_count": 0,
                "recognized_names": [],
                "unknown_count": 0,
            }

        matches = active_recognizer.recognize_faces_in_frame(frame, faces)
        recognized_names: List[str] = []
        unknown_count = 0
        for match in matches:
            if match.get("matched") and match.get("name") != "Unknown":
                recognized_names.append(str(match["name"]))
            else:
                unknown_count += 1

        return {
            "face_count": len(faces),
            "recognized_names": recognized_names,
            "unknown_count": unknown_count,
        }
    finally:
        stop_camera(capture, destroy_windows=False)

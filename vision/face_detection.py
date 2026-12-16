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
        # Read warmup frames so webcam auto-exposure settles, then check up to 3 face-bearing
        # frames so transient blur on frame 1 does not cause a false Unknown result.
        best_result: Optional[Dict[str, Any]] = None
        face_attempts = 0
        for idx in range(10):
            ok, candidate = capture.read()
            if not ok or candidate is None:
                continue
            mean_luma = (
                float(candidate.mean()) if hasattr(candidate, "mean") else 255.0
            )
            if idx < 2 and mean_luma <= 10.0:
                continue

            faces = active_detector.detect(candidate)
            if not faces:
                if best_result is None:
                    best_result = {
                        "face_count": 0,
                        "recognized_names": [],
                        "unknown_count": 0,
                        "primary_face_x_ratio": None,
                        "best_confidence": 0.0,
                    }
                continue

            matches = active_recognizer.recognize_faces_in_frame(candidate, faces)
            recognized_names: List[str] = []
            unknown_count = 0
            best_confidence = 0.0
            for match in matches:
                best_confidence = max(best_confidence, float(match.get("confidence", 0.0)))
                if match.get("matched") and match.get("name") != "Unknown":
                    recognized_names.append(str(match["name"]))
                else:
                    unknown_count += 1

            img_w = (
                int(candidate.shape[1])
                if hasattr(candidate, "shape") and len(candidate.shape) >= 2
                else 0
            )
            px, _py, pw, _ph = faces[0]
            x_ratio = ((float(px) + float(pw) / 2.0) / float(img_w)) if img_w > 0 else None

            current = {
                "face_count": len(faces),
                "recognized_names": recognized_names,
                "unknown_count": unknown_count,
                "primary_face_x_ratio": x_ratio,
                "best_confidence": round(best_confidence, 4),
            }
            if recognized_names:
                return current
            if best_result is None or float(current["best_confidence"]) >= float(
                best_result.get("best_confidence", 0.0)
            ):
                best_result = current
            face_attempts += 1
            if face_attempts >= 3:
                break

        if best_result is None:
            return {
                "face_count": 0,
                "recognized_names": [],
                "unknown_count": 0,
            }
        return best_result
    finally:
        stop_camera(capture, destroy_windows=False)

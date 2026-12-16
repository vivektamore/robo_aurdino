"""EMMA's initial vision system using the laptop's built-in camera.

Phase 5: Opens the built-in laptop camera via OpenCV, detects faces with
OpenCV's Haar Cascade classifier, draws bounding boxes, displays the live
feed with face count, and closes cleanly when 'Q' is pressed.

Note: Keeps camera processing strictly separate from AI brain, voice, and
hardware modules. Integrates local face recognition using `vision.face_recognition`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config.settings import EmmaSettings, load_settings
from vision.face_recognition import FaceRecognizer

FaceBox = Tuple[int, int, int, int]

DEFAULT_WINDOW_NAME = "EMMA Vision - Built-in Camera (Press Q to Quit)"
HAAR_CASCADE_FILENAME = "haarcascade_frontalface_default.xml"


class EmmaVisionError(Exception):
    """Base exception for EMMA vision and camera errors."""


class CameraPermissionError(EmmaVisionError):
    """Raised when Windows or the OS blocks camera access permissions."""


class CameraInUseError(EmmaVisionError):
    """Raised when the camera is already occupied by another application."""


class CameraUnavailableError(EmmaVisionError):
    """Raised when the built-in laptop camera cannot be opened or found."""


def get_default_cascade_path() -> Path:
    """Return the path to OpenCV's built-in Haar Cascade face detector XML."""
    data_module = getattr(cv2, "data", None)
    cascades_dir = getattr(data_module, "haarcascades", "") if data_module else ""
    if not cascades_dir:
        raise EmmaVisionError(
            "OpenCV Haar Cascade data directory is missing. "
            "Ensure 'opencv-python>=4.9.0,<5.0.0' is installed."
        )
    return Path(cascades_dir) / HAAR_CASCADE_FILENAME


def load_face_detector(cascade_path: Optional[Path] = None) -> Any:
    """Load and validate OpenCV's Haar Cascade frontal face detector."""
    target_path = cascade_path if cascade_path is not None else get_default_cascade_path()
    if not target_path.exists():
        raise EmmaVisionError(
            f"Haar Cascade file not found at '{target_path}'. "
            "Reinstall 'opencv-python>=4.9.0,<5.0.0'."
        )

    classifier_cls = getattr(cv2, "CascadeClassifier", None)
    if classifier_cls is None:
        raise EmmaVisionError(
            "cv2.CascadeClassifier is unavailable in the installed OpenCV build. "
            "Install 'opencv-python>=4.9.0,<5.0.0'."
        )

    detector = classifier_cls(str(target_path))
    if detector.empty():
        raise EmmaVisionError(
            f"Failed to load Haar Cascade classifier from '{target_path}'."
        )
    return detector


def _classify_camera_exception(exc: Exception, camera_index: int) -> EmmaVisionError:
    """Convert low-level OS/OpenCV exceptions into clear camera errors."""
    msg = str(exc).lower()
    if isinstance(exc, PermissionError) or any(
        token in msg for token in ("permission", "access denied", "not authorized", "privacy")
    ):
        return CameraPermissionError(
            f"Camera permission denied for built-in camera (index {camera_index}). "
            "Check Windows Settings -> Privacy & security -> Camera."
        )
    if any(token in msg for token in ("in use", "busy", "occupied", "resource")):
        return CameraInUseError(
            f"Built-in camera (index {camera_index}) appears to be in use by another app. "
            "Close apps like Camera, Zoom, or Teams and try again."
        )
    return CameraUnavailableError(
        f"Could not access built-in camera (index {camera_index}): {exc}"
    )


def start_camera(camera_index: int = 0) -> Any:
    """Open the laptop's built-in camera and verify a frame can be captured."""
    if camera_index < 0:
        raise CameraUnavailableError(
            f"Invalid camera index {camera_index}. Use 0 for the built-in laptop camera."
        )

    try:
        capture = cv2.VideoCapture(camera_index)
    except Exception as exc:
        raise _classify_camera_exception(exc, camera_index) from exc

    if capture is None or not capture.isOpened():
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass
        raise CameraUnavailableError(
            f"Built-in camera (index {camera_index}) could not be opened. "
            "Verify that the camera is enabled, not blocked by Windows privacy settings, "
            "and not currently in use by another application."
        )

    buf_prop = getattr(cv2, "CAP_PROP_BUFFERSIZE", None)
    if buf_prop is not None and hasattr(capture, "set"):
        try:
            capture.set(buf_prop, 1)
        except Exception:
            pass

    try:
        ok, frame = capture.read()
    except Exception as exc:
        stop_camera(capture, destroy_windows=False)
        raise _classify_camera_exception(exc, camera_index) from exc

    if not ok or frame is None:
        stop_camera(capture, destroy_windows=False)
        raise CameraInUseError(
            f"Built-in camera (index {camera_index}) opened but could not deliver frames. "
            "It may be in use by another application or blocked by camera privacy settings."
        )

    return capture


def stop_camera(capture: Optional[Any], destroy_windows: bool = True) -> None:
    """Safely release the camera capture handle and close OpenCV windows."""
    if capture is not None:
        try:
            capture.release()
        except Exception:
            pass

    if destroy_windows:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


def detect_faces(frame: Any, face_detector: Any) -> List[FaceBox]:
    """Detect faces in a BGR/grayscale video frame and return largest-first rectangles."""
    if frame is None:
        return []

    if hasattr(frame, "ndim") and frame.ndim == 2:
        gray = frame
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    enhanced = gray
    try:
        if hasattr(cv2, "createCLAHE") and hasattr(gray, "shape") and len(gray.shape) == 2:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
    except Exception:
        enhanced = gray

    raw_faces = face_detector.detectMultiScale(
        enhanced,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(36, 36),
    )
    if len(raw_faces) == 0 and enhanced is not gray:
        try:
            eq = cv2.equalizeHist(gray)
            raw_faces = face_detector.detectMultiScale(
                eq,
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(36, 36),
            )
        except Exception:
            pass

    boxes = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in raw_faces]
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes


def annotate_frame(
    frame: Any,
    faces: Sequence[FaceBox],
    labels: Optional[Sequence[str]] = None,
) -> Any:
    """Draw face rectangles, recognition labels, and face count onto a copy."""
    annotated = frame.copy()
    for idx, (x, y, w, h) in enumerate(faces):
        label = labels[idx] if labels is not None and idx < len(labels) else None
        is_unknown = label is None or label.startswith("Unknown")
        box_color = (0, 200, 255) if (label is not None and is_unknown) else (0, 255, 0)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 2)

        if label is not None:
            text_y = max(20, y - 10)
            cv2.putText(
                annotated,
                label,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                box_color,
                2,
                cv2.LINE_AA,
            )

    count_text = f"Faces detected: {len(faces)}"
    cv2.putText(
        annotated,
        count_text,
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        "Press Q to quit",
        (12, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated


class HandCopyTracker:
    """Detect left/right/both hand motion outside face regions for copy-me mode."""

    def __init__(self) -> None:
        self._prev_gray: Optional[np.ndarray] = None
        self._last_raw_side: Optional[str] = None
        self._stable_frames: int = 0

    def reset(self) -> None:
        self._prev_gray = None
        self._last_raw_side = None
        self._stable_frames = 0

    def process_frame(
        self,
        frame: Any,
        faces: Sequence[FaceBox] = (),
    ) -> Tuple[Optional[str], List[FaceBox]]:
        """Return confirmed side ('LEFT'/'RIGHT'/'BOTH'/None) and active motion boxes."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return None, []

        gray = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if frame.ndim == 3
            else frame.copy()
        )
        height, width = gray.shape[:2]
        frame_area = max(1, height * width)
        blurred = cv2.GaussianBlur(gray, (15, 15), 0)

        if self._prev_gray is None or self._prev_gray.shape != blurred.shape:
            self._prev_gray = blurred
            return None, []

        delta = cv2.absdiff(self._prev_gray, blurred)
        self._prev_gray = blurred

        _, thresh = cv2.threshold(delta, 24, 255, cv2.THRESH_BINARY)
        # Mask detected face regions (and neck margin) so head motion never triggers hand moves.
        for fx, fy, fw, fh in faces:
            pad_x = max(8, int(round(fw * 0.25)))
            pad_top = max(8, int(round(fh * 0.20)))
            pad_bot = max(12, int(round(fh * 0.40)))
            x1 = max(0, int(fx) - pad_x)
            y1 = max(0, int(fy) - pad_top)
            x2 = min(width, int(fx + fw) + pad_x)
            y2 = min(height, int(fy + fh) + pad_bot)
            if x2 > x1 and y2 > y1:
                thresh[y1:y2, x1:x2] = 0

        kernel = np.ones((3, 3), dtype=np.uint8)
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = max(240, int(frame_area * 0.010))
        max_area = int(frame_area * 0.40)

        left_best: Optional[Tuple[float, FaceBox]] = None
        right_best: Optional[Tuple[float, FaceBox]] = None
        total_motion_area = 0.0
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area or area > max_area:
                continue
            total_motion_area += area
            bx, by, bw, bh = (int(v) for v in cv2.boundingRect(contour))
            cx = bx + (bw // 2)
            box = (bx, by, bw, bh)
            if cx < width * 0.45:
                if left_best is None or area > left_best[0]:
                    left_best = (area, box)
            elif cx > width * 0.55:
                if right_best is None or area > right_best[0]:
                    right_best = (area, box)

        # Ignore full-frame lighting changes or camera shakes.
        if total_motion_area > frame_area * 0.45:
            self._last_raw_side = None
            self._stable_frames = 0
            return None, []

        boxes: List[FaceBox] = []
        raw_side: Optional[str] = None
        if left_best is not None and right_best is not None:
            raw_side = "BOTH"
            boxes = [left_best[1], right_best[1]]
        elif left_best is not None:
            raw_side = "LEFT"
            boxes = [left_best[1]]
        elif right_best is not None:
            raw_side = "RIGHT"
            boxes = [right_best[1]]

        if raw_side is not None and raw_side == self._last_raw_side:
            self._stable_frames += 1
        else:
            self._last_raw_side = raw_side
            self._stable_frames = 1 if raw_side is not None else 0

        confirmed = raw_side if (raw_side is not None and self._stable_frames >= 2) else None
        return confirmed, boxes


def _draw_hand_overlay(
    annotated: Any,
    hand_boxes: Sequence[FaceBox],
    hand_side: Optional[str],
) -> Any:
    """Draw tracked hand motion boxes onto an already-annotated preview frame."""
    for hx, hy, hw, hh in hand_boxes:
        cv2.rectangle(annotated, (hx, hy), (hx + hw, hy + hh), (255, 180, 0), 2)
    if hand_side:
        cv2.putText(
            annotated,
            f"Hand tracking: {hand_side}",
            (12, 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 220, 0),
            2,
            cv2.LINE_AA,
        )
    return annotated


class EmmaVision:
    """Manages EMMA's built-in laptop camera and Haar Cascade face detection."""

    def __init__(
        self,
        settings: Optional[EmmaSettings] = None,
        camera_index: Optional[int] = None,
        window_name: str = DEFAULT_WINDOW_NAME,
        cascade_path: Optional[Path] = None,
        recognizer: Optional[FaceRecognizer] = None,
        enable_recognition: bool = True,
        on_faces_detected: Optional[Callable[[List[str], int, Optional[float]], None]] = None,
        track_hands: bool = False,
        on_hand_motion: Optional[Callable[[Optional[str]], None]] = None,
    ) -> None:
        self.settings = settings if settings is not None else load_settings()
        self.camera_index = (
            camera_index if camera_index is not None else self.settings.camera_index
        )
        self.window_name = window_name
        self.cascade_path = cascade_path
        self._capture: Optional[Any] = None
        self._face_detector: Optional[Any] = None
        self._on_faces_detected = on_faces_detected
        self._on_hand_motion = on_hand_motion
        self._hand_tracker: Optional[HandCopyTracker] = (
            HandCopyTracker() if track_hands else None
        )
        self._last_recognized_names: List[str] = []
        self._last_unknown_count: int = 0
        self._last_primary_x_ratio: Optional[float] = None
        self._last_hand_side: Optional[str] = None
        self._last_hand_boxes: List[FaceBox] = []
        self._recognizer: Optional[FaceRecognizer] = (
            recognizer
            if recognizer is not None
            else (
                FaceRecognizer(threshold=self.settings.face_recognition_threshold)
                if enable_recognition
                else None
            )
        )

    @property
    def is_running(self) -> bool:
        """Return True if the camera capture handle is currently open."""
        return bool(self._capture is not None and self._capture.isOpened())

    def start_camera(self) -> Any:
        """Load the face detector and open the built-in laptop camera."""
        if self._face_detector is None:
            self._face_detector = load_face_detector(self.cascade_path)
        if self._capture is None or not self._capture.isOpened():
            self._capture = start_camera(self.camera_index)
        return self._capture

    def stop_camera(self) -> None:
        """Release the camera and close any open preview windows."""
        stop_camera(self._capture, destroy_windows=True)
        self._capture = None

    def process_frame(self, frame: Any) -> Tuple[Any, List[FaceBox]]:
        """Detect and optionally recognize faces in one frame."""
        if self._face_detector is None:
            self._face_detector = load_face_detector(self.cascade_path)
        faces = detect_faces(frame, self._face_detector)

        labels: Optional[List[str]] = None
        recognized_names: List[str] = []
        unknown_count = 0
        if self._recognizer is not None and faces:
            matches = self._recognizer.recognize_faces_in_frame(frame, faces)
            labels = []
            for match in matches:
                name = str(match.get("name", "Unknown"))
                conf = float(match.get("confidence", 0.0))
                labels.append(f"{name} ({conf:.2f})")
                if match.get("matched") and name != "Unknown":
                    recognized_names.append(name)
                else:
                    unknown_count += 1
        elif faces:
            unknown_count = len(faces)

        img_w = int(frame.shape[1]) if hasattr(frame, "shape") and len(frame.shape) >= 2 else 0
        if faces and img_w > 0:
            px, _py, pw, _ph = faces[0]
            self._last_primary_x_ratio = (float(px) + float(pw) / 2.0) / float(img_w)
        else:
            self._last_primary_x_ratio = None
        self._last_recognized_names = recognized_names
        self._last_unknown_count = unknown_count

        if self._hand_tracker is not None:
            hand_side, hand_boxes = self._hand_tracker.process_frame(frame, faces=faces)
            self._last_hand_side = hand_side
            self._last_hand_boxes = hand_boxes
        else:
            self._last_hand_side = None
            self._last_hand_boxes = []

        annotated = annotate_frame(frame, faces, labels=labels)
        if self._hand_tracker is not None:
            annotated = _draw_hand_overlay(
                annotated,
                self._last_hand_boxes,
                self._last_hand_side,
            )
        return annotated, faces

    def run(
        self,
        max_frames: Optional[int] = None,
        on_faces_detected: Optional[Callable[[List[str], int, Optional[float]], None]] = None,
        on_hand_motion: Optional[Callable[[Optional[str]], None]] = None,
    ) -> int:
        """Run the single live camera capture loop until 'Q' is pressed."""
        callback = on_faces_detected if on_faces_detected is not None else self._on_faces_detected
        hand_callback = on_hand_motion if on_hand_motion is not None else self._on_hand_motion
        frame_count = 0
        try:
            capture = self.start_camera()
            try:
                cv2.namedWindow(self.window_name)
                cv2.setWindowProperty(self.window_name, cv2.WND_PROP_TOPMOST, 1)
            except Exception:
                pass

            while True:
                if max_frames is not None and frame_count >= max_frames:
                    break

                ok, frame = capture.read()
                if not ok or frame is None:
                    raise CameraInUseError(
                        "Lost video stream from the built-in camera. "
                        "Another application may have taken control or the camera disconnected."
                    )

                annotated, _ = self.process_frame(frame)
                cv2.imshow(self.window_name, annotated)
                frame_count += 1

                if callable(callback):
                    try:
                        callback(
                            list(self._last_recognized_names),
                            self._last_unknown_count,
                            self._last_primary_x_ratio,
                        )
                    except Exception:
                        pass
                if callable(hand_callback) and self._last_hand_side is not None:
                    try:
                        hand_callback(self._last_hand_side)
                    except Exception:
                        pass

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break

                try:
                    if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    pass
        finally:
            self.stop_camera()

        return frame_count


def run_camera_feed(
    camera_index: Optional[int] = None,
    window_name: str = DEFAULT_WINDOW_NAME,
    max_frames: Optional[int] = None,
) -> int:
    """Convenience function to start, display, and safely close the camera feed."""
    vision = EmmaVision(camera_index=camera_index, window_name=window_name)
    return vision.run(max_frames=max_frames)


def main() -> int:
    """Run EMMA's live built-in camera face detection preview."""
    settings = load_settings()
    print(
        f"Starting EMMA Vision on built-in camera (index {settings.camera_index}). "
        "Press 'Q' in the video window to quit."
    )
    try:
        run_camera_feed(camera_index=settings.camera_index)
        return 0
    except EmmaVisionError as exc:
        print(f"[Vision Error] {exc}")
        return 1
    except KeyboardInterrupt:
        print("\nEMMA Vision: Interrupted by user. Camera released.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

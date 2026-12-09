"""OpenCV camera hand-wave gesture detector and live reaction runner for EMMA.

Uses only OpenCV + NumPy to detect a person waving their hand in front of the
laptop webcam, then triggers EMMA's validated hand-wave and spoken greeting
only when hardware/gesture-vision mode is explicitly enabled.
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config.settings import EmmaSettings, load_settings
from vision.emma_vision import (
    EmmaVisionError,
    detect_faces,
    load_face_detector,
    start_camera,
    stop_camera,
)
from vision.face_recognition import FaceRecognizer

GESTURE_WINDOW_NAME = "EMMA Gesture Vision - Wave to Say Hello (Q=Quit, S=STOP)"


@dataclass(frozen=True)
class GestureDetectionResult:
    """Result from analyzing a single camera frame for a hand wave."""

    detected: bool
    gesture: Optional[str] = None
    motion_box: Optional[Tuple[int, int, int, int]] = None
    centroid: Optional[Tuple[int, int]] = None
    reversals: int = 0
    cooldown_active: bool = False


class HandWaveDetector:
    """Detects oscillating lateral hand-wave motion across recent frames."""

    def __init__(
        self,
        window_seconds: float = 1.6,
        cooldown_seconds: float = 4.0,
        min_motion_frames: int = 5,
        min_reversals: int = 2,
        min_area_ratio: float = 0.005,
        max_area_ratio: float = 0.65,
        min_travel_ratio: float = 0.06,
        min_step_ratio: float = 0.015,
    ) -> None:
        self.window_seconds = window_seconds
        self.cooldown_seconds = cooldown_seconds
        self.min_motion_frames = min_motion_frames
        self.min_reversals = min_reversals
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.min_travel_ratio = min_travel_ratio
        self.min_step_ratio = min_step_ratio

        self._prev_gray: Optional[np.ndarray] = None
        self._history: Deque[Tuple[float, int, int]] = deque()
        self._last_trigger_time: float = -1e9

    def reset(self) -> None:
        """Clear motion history and previous frame state."""
        self._prev_gray = None
        self._history.clear()

    def mark_reaction_complete(self, timestamp: Optional[float] = None) -> None:
        """Reset frame diff buffer and start cooldown after EMMA finishes waving/speaking."""
        self.reset()
        self._last_trigger_time = time.monotonic() if timestamp is None else float(timestamp)

    def process_frame(
        self,
        frame: Any,
        timestamp: Optional[float] = None,
    ) -> GestureDetectionResult:
        """Analyze one frame and return whether a fresh hand-wave occurred."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return GestureDetectionResult(detected=False)

        now = time.monotonic() if timestamp is None else float(timestamp)
        cooldown_active = (now - self._last_trigger_time) < self.cooldown_seconds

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
            self._history.clear()
            return GestureDetectionResult(detected=False, cooldown_active=cooldown_active)

        delta = cv2.absdiff(self._prev_gray, blurred)
        self._prev_gray = blurred

        _, thresh = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), dtype=np.uint8)
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        min_area = max(100, int(frame_area * self.min_area_ratio))
        max_area = int(frame_area * self.max_area_ratio)

        best_box: Optional[Tuple[int, int, int, int]] = None
        best_area = 0.0
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if min_area <= area <= max_area and area > best_area:
                best_area = area
                x, y, w, h = cv2.boundingRect(contour)
                best_box = (int(x), int(y), int(w), int(h))

        # Prune stale motion samples outside sliding time window.
        while self._history and (now - self._history[0][0]) > self.window_seconds:
            self._history.popleft()

        if best_box is None:
            return GestureDetectionResult(detected=False, cooldown_active=cooldown_active)

        bx, by, bw, bh = best_box
        cx = bx + (bw // 2)
        cy = by + (bh // 2)
        self._history.append((now, cx, cy))

        if cooldown_active or len(self._history) < self.min_motion_frames:
            return GestureDetectionResult(
                detected=False,
                motion_box=best_box,
                centroid=(cx, cy),
                cooldown_active=cooldown_active,
            )

        xs = [item[1] for item in self._history]
        travel = max(xs) - min(xs)
        min_travel = max(18, int(width * self.min_travel_ratio))
        min_step = max(4, int(width * self.min_step_ratio))

        reversals = 0
        last_sign = 0
        for idx in range(len(xs) - 1):
            step = xs[idx + 1] - xs[idx]
            if abs(step) < min_step:
                continue
            sign = 1 if step > 0 else -1
            if last_sign != 0 and sign != last_sign:
                reversals += 1
            last_sign = sign

        if travel >= min_travel and reversals >= self.min_reversals:
            self._last_trigger_time = now
            self._history.clear()
            return GestureDetectionResult(
                detected=True,
                gesture="WAVE",
                motion_box=best_box,
                centroid=(cx, cy),
                reversals=reversals,
                cooldown_active=False,
            )

        return GestureDetectionResult(
            detected=False,
            motion_box=best_box,
            centroid=(cx, cy),
            reversals=reversals,
            cooldown_active=cooldown_active,
        )


class ShootGestureDetector:
    """Detects an upward finger-gun recoil flick across recent webcam frames."""

    def __init__(
        self,
        window_seconds: float = 0.85,
        cooldown_seconds: float = 4.5,
        min_motion_frames: int = 3,
        min_upward_ratio: float = 0.08,
        max_horizontal_ratio: float = 0.14,
        min_area_ratio: float = 0.004,
        max_area_ratio: float = 0.45,
    ) -> None:
        self.window_seconds = window_seconds
        self.cooldown_seconds = cooldown_seconds
        self.min_motion_frames = min_motion_frames
        self.min_upward_ratio = min_upward_ratio
        self.max_horizontal_ratio = max_horizontal_ratio
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio

        self._prev_gray: Optional[np.ndarray] = None
        self._history: Deque[Tuple[float, int, int]] = deque()
        self._last_trigger_time: float = -1e9

    def reset(self) -> None:
        """Clear previous frame and motion history."""
        self._prev_gray = None
        self._history.clear()

    def mark_reaction_complete(self, timestamp: Optional[float] = None) -> None:
        """Reset frame diff buffer and start cooldown after EMMA finishes the gag."""
        self.reset()
        self._last_trigger_time = time.monotonic() if timestamp is None else float(timestamp)

    def process_frame(
        self,
        frame: Any,
        timestamp: Optional[float] = None,
    ) -> GestureDetectionResult:
        """Detect a quick upward finger-gun recoil snap (dominant vertical lift)."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return GestureDetectionResult(detected=False)

        now = time.monotonic() if timestamp is None else float(timestamp)
        cooldown_active = (now - self._last_trigger_time) < self.cooldown_seconds

        gray = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if frame.ndim == 3
            else frame.copy()
        )
        height, width = gray.shape[:2]
        frame_area = max(1, height * width)
        blurred = cv2.GaussianBlur(gray, (13, 13), 0)

        if self._prev_gray is None or self._prev_gray.shape != blurred.shape:
            self._prev_gray = blurred
            self._history.clear()
            return GestureDetectionResult(detected=False, cooldown_active=cooldown_active)

        delta = cv2.absdiff(self._prev_gray, blurred)
        self._prev_gray = blurred
        _, thresh = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), dtype=np.uint8)
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = max(80, int(frame_area * self.min_area_ratio))
        max_area = int(frame_area * self.max_area_ratio)
        best_box: Optional[Tuple[int, int, int, int]] = None
        best_area = 0.0
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if min_area <= area <= max_area and area > best_area:
                best_area = area
                x, y, w, h = cv2.boundingRect(contour)
                best_box = (int(x), int(y), int(w), int(h))

        while self._history and (now - self._history[0][0]) > self.window_seconds:
            self._history.popleft()

        if best_box is None:
            return GestureDetectionResult(detected=False, cooldown_active=cooldown_active)

        bx, by, bw, bh = best_box
        cx = bx + (bw // 2)
        cy = by + (bh // 2)
        self._history.append((now, cx, cy))

        if cooldown_active or len(self._history) < self.min_motion_frames:
            return GestureDetectionResult(
                detected=False,
                motion_box=best_box,
                centroid=(cx, cy),
                cooldown_active=cooldown_active,
            )

        xs = [pt[1] for pt in self._history]
        ys = [pt[2] for pt in self._history]
        upward_jump = ys[0] - min(ys)
        horiz_span = max(xs) - min(xs)
        min_upward = max(14, int(height * self.min_upward_ratio))
        max_horiz = max(24, int(width * self.max_horizontal_ratio))

        if upward_jump >= min_upward and horiz_span <= max_horiz and upward_jump > horiz_span:
            self._last_trigger_time = now
            self._history.clear()
            return GestureDetectionResult(
                detected=True,
                gesture="SHOOT",
                motion_box=best_box,
                centroid=(cx, cy),
                reversals=0,
                cooldown_active=False,
            )

        return GestureDetectionResult(
            detected=False,
            motion_box=best_box,
            centroid=(cx, cy),
            cooldown_active=cooldown_active,
        )


def annotate_gesture_frame(
    frame: np.ndarray,
    result: GestureDetectionResult,
    status_text: str,
    face_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    face_labels: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Draw motion/wave bounding boxes, optional face labels, and status banner."""
    annotated = frame.copy()

    if face_boxes:
        for idx, (fx, fy, fw, fh) in enumerate(face_boxes):
            label = (
                face_labels[idx]
                if face_labels is not None and idx < len(face_labels)
                else "Face"
            )
            cv2.rectangle(annotated, (fx, fy), (fx + fw, fy + fh), (255, 200, 0), 2)
            cv2.putText(
                annotated,
                label,
                (fx, max(20, fy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 200, 0),
                2,
                cv2.LINE_AA,
            )

    if result.motion_box is not None:
        mx, my, mw, mh = result.motion_box
        box_color = (0, 255, 0) if result.detected else (0, 180, 255)
        cv2.rectangle(annotated, (mx, my), (mx + mw, my + mh), box_color, 2)

    banner_color = (0, 255, 0) if result.detected else (255, 255, 255)
    cv2.putText(
        annotated,
        status_text,
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        banner_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        "Wave or finger-gun flick | S = STOP | Q = Quit",
        (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return annotated


def run_gesture_vision_loop(
    dispatcher: Any,
    voice: Optional[Any] = None,
    settings: Optional[EmmaSettings] = None,
    wave_detector: Optional[HandWaveDetector] = None,
    shoot_detector: Optional[ShootGestureDetector] = None,
    face_detector: Optional[Any] = None,
    face_recognizer: Optional[FaceRecognizer] = None,
    enable_face_recognition: bool = True,
    camera_factory: Optional[Callable[[int], Any]] = None,
    show_window: bool = True,
    max_frames: Optional[int] = None,
) -> int:
    """Run live webcam hand-wave & finger-gun shoot loop for EMMA."""
    cfg = settings if settings is not None else load_settings()
    detector = wave_detector if wave_detector is not None else HandWaveDetector()
    gun_detector = (
        shoot_detector if shoot_detector is not None else ShootGestureDetector()
    )

    active_face_detector = face_detector
    if enable_face_recognition and active_face_detector is None:
        try:
            active_face_detector = load_face_detector()
        except EmmaVisionError:
            active_face_detector = None

    active_recognizer = face_recognizer
    if enable_face_recognition and active_recognizer is None and active_face_detector is not None:
        active_recognizer = FaceRecognizer(threshold=cfg.face_recognition_threshold)

    open_cam = camera_factory if camera_factory is not None else start_camera
    capture = open_cam(cfg.camera_index)
    frame_count = 0
    banner = "Watching for hand wave..."
    banner_until = 0.0

    try:
        while True:
            if max_frames is not None and frame_count >= max_frames:
                break

            ok, frame = capture.read()
            if not ok or frame is None:
                break

            now = time.monotonic()
            result = detector.process_frame(frame, timestamp=now)
            shoot_result = (
                gun_detector.process_frame(frame, timestamp=now)
                if not result.detected
                else GestureDetectionResult(detected=False)
            )

            face_boxes: List[Tuple[int, int, int, int]] = []
            face_labels: List[str] = []
            recognized_names: List[str] = []

            if result.detected:
                if active_face_detector is not None:
                    face_boxes = detect_faces(frame, active_face_detector)
                    if active_recognizer is not None and face_boxes:
                        matches = active_recognizer.recognize_faces_in_frame(frame, face_boxes)
                        for match in matches:
                            name = str(match.get("name", "Unknown"))
                            face_labels.append(name)
                            if match.get("matched") and name != "Unknown":
                                recognized_names.append(name)

                reply = dispatcher.react_to_hand_gesture(recognized_names=recognized_names)
                banner = "WAVE DETECTED -> WAVING BACK!"
                if voice is not None:
                    voice.speak(reply)
                # Flush stale frames and restart cooldown after physical wave + TTS finish
                # so EMMA's own motion does not re-trigger another wave loop.
                for _ in range(3):
                    capture.read()
                finished_at = time.monotonic()
                detector.mark_reaction_complete(timestamp=finished_at)
                gun_detector.mark_reaction_complete(timestamp=finished_at)
                banner_until = finished_at + 2.0
            elif shoot_result.detected:
                perform_gag = getattr(dispatcher, "perform_hands_up_gag", None)
                banner = "BANG! -> BULLET & CRACK GAG!"
                if perform_gag is not None and callable(perform_gag):
                    reply = str(
                        perform_gag(
                            include_hands_up=False,
                            speak_fn=voice.speak if voice is not None else None,
                        )
                        or ""
                    )
                    if voice is not None and reply:
                        voice.speak(reply)
                for _ in range(3):
                    capture.read()
                finished_at = time.monotonic()
                detector.mark_reaction_complete(timestamp=finished_at)
                gun_detector.mark_reaction_complete(timestamp=finished_at)
                banner_until = finished_at + 2.5
                result = shoot_result
            elif now > banner_until:
                banner = (
                    "Cooldown active..."
                    if (result.cooldown_active or shoot_result.cooldown_active)
                    else "Watching for wave or finger-gun..."
                )

            if show_window:
                annotated = annotate_gesture_frame(
                    frame,
                    result,
                    status_text=banner,
                    face_boxes=face_boxes,
                    face_labels=face_labels,
                )
                cv2.imshow(GESTURE_WINDOW_NAME, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("s"), ord("S")):
                    msg = dispatcher.emergency_stop()
                    banner = "EMERGENCY STOP ACTIVE"
                    banner_until = now + 3.0
                    if voice is not None:
                        voice.speak(msg)
                try:
                    if cv2.getWindowProperty(GESTURE_WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    pass

            frame_count += 1
    finally:
        stop_camera(capture, destroy_windows=show_window)

    return frame_count


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for live webcam hand-wave gesture reaction."""
    from emma_main import setup_hardware_dispatcher
    from voice.emma_voice import EmmaVoice

    parser = argparse.ArgumentParser(
        description="EMMA live camera hand-wave detector and physical hand reaction."
    )
    parser.add_argument(
        "--enable-hardware",
        action="store_true",
        help="Opt-in to move configured Arduino hand servos when a wave is detected.",
    )
    parser.add_argument(
        "--no-face-recognition",
        action="store_true",
        help="Skip face lookup when greeting a detected hand wave.",
    )
    args = parser.parse_args(argv)

    cfg = load_settings()
    voice = EmmaVoice(settings=cfg)
    dispatcher = setup_hardware_dispatcher(
        settings=cfg,
        enable_hardware=args.enable_hardware,
    )
    print("Starting EMMA Gesture Vision. Wave at the camera! Press Q to quit or S for STOP.")
    try:
        run_gesture_vision_loop(
            dispatcher=dispatcher,
            voice=voice,
            settings=cfg,
            enable_face_recognition=not args.no_face_recognition,
        )
        return 0
    except EmmaVisionError as exc:
        print(f"[Gesture Vision Error] {exc}")
        return 1
    except KeyboardInterrupt:
        print("\nEMMA Gesture Vision: Emergency stop triggered by user interrupt.")
        dispatcher.emergency_stop()
        return 0
    finally:
        if dispatcher.hardware is not None:
            dispatcher.emergency_stop()
            dispatcher.hardware.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())

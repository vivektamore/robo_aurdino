"""Unit and mocked integration tests for camera hand-wave gesture reaction."""

from __future__ import annotations

from typing import Any, List, Tuple

import cv2
import numpy as np

import emma_main
from config.settings import EmmaSettings
from tests.test_phase9_integration import FakeVoiceForIntegration
from tests.test_voice_movements import FakePhase9SerialPort, _make_3servo_setup
from vision.hand_gesture import (
    GestureDetectionResult,
    HandWaveDetector,
    annotate_gesture_frame,
    run_gesture_vision_loop,
)


def _make_wave_frames(width: int = 160, height: int = 120) -> List[np.ndarray]:
    """Generate synthetic frames simulating a hand waving left-right-left-right."""
    frames: List[np.ndarray] = []
    # Blank baseline + 7 sweeping hand box positions (oscillating horizontally)
    frames.append(np.zeros((height, width, 3), dtype=np.uint8))
    x_positions = [30, 55, 85, 60, 35, 65, 95]
    for x in x_positions:
        frm = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.rectangle(frm, (x, 30), (x + 28, 70), (220, 220, 220), -1)
        frames.append(frm)
    return frames


def test_hand_wave_detector_triggers_on_oscillating_wave_and_respects_cooldown() -> None:
    detector = HandWaveDetector(cooldown_seconds=5.0, min_motion_frames=5, min_reversals=2)
    frames = _make_wave_frames()

    triggered_indices: List[int] = []
    for idx, frm in enumerate(frames):
        res = detector.process_frame(frm, timestamp=idx * 0.12)
        if res.detected:
            assert res.gesture == "WAVE"
            assert res.reversals >= 2
            triggered_indices.append(idx)

    assert len(triggered_indices) == 1

    # Immediate second wave inside cooldown window must NOT re-trigger
    for offset, frm in enumerate(frames):
        res = detector.process_frame(frm, timestamp=1.5 + offset * 0.12)
        assert res.detected is False


def test_hand_wave_detector_ignores_static_frames_and_camera_shake() -> None:
    detector = HandWaveDetector()
    blank = np.zeros((120, 160, 3), dtype=np.uint8)
    for idx in range(6):
        assert detector.process_frame(blank, timestamp=idx * 0.1).detected is False

    # Whole-frame bright/dark flashing (>65% frame area) is ignored as camera shake
    bright = np.full((120, 160, 3), 240, dtype=np.uint8)
    for idx in range(6):
        frm = bright if idx % 2 == 0 else blank
        assert detector.process_frame(frm, timestamp=2.0 + idx * 0.1).detected is False


def test_annotate_gesture_frame_draws_box_and_text() -> None:
    frm = np.zeros((120, 160, 3), dtype=np.uint8)
    res = GestureDetectionResult(
        detected=True,
        gesture="WAVE",
        motion_box=(20, 20, 30, 40),
        centroid=(35, 40),
        reversals=2,
    )
    out = annotate_gesture_frame(
        frm,
        res,
        status_text="WAVE DETECTED",
        face_boxes=[(50, 20, 40, 40)],
        face_labels=["Vivek"],
    )
    assert out.shape == frm.shape
    assert np.any(out != frm)


def test_gesture_vision_loop_waves_hand_speaks_and_releases_camera() -> None:
    port = FakePhase9SerialPort()
    dispatcher, _ = _make_3servo_setup(port=port)
    voice = FakeVoiceForIntegration(utterances=[])
    frames = _make_wave_frames()

    class FakeCap:
        def __init__(self) -> None:
            self.idx = 0
            self.released = False

        def isOpened(self) -> bool:
            return True

        def read(self) -> Tuple[bool, Any]:
            if self.idx >= len(frames):
                return (False, None)
            frm = frames[self.idx]
            self.idx += 1
            return (True, frm)

        def release(self) -> None:
            self.released = True

    cap = FakeCap()
    processed = run_gesture_vision_loop(
        dispatcher=dispatcher,
        voice=voice,
        settings=EmmaSettings(camera_index=0),
        wave_detector=HandWaveDetector(cooldown_seconds=5.0, min_motion_frames=5, min_reversals=2),
        enable_face_recognition=False,
        camera_factory=lambda _idx: cap,
        show_window=False,
    )

    assert processed == len(frames)
    assert cap.released is True
    assert any(cmd == "SERVO_MOVE LEFT_HAND 125" for cmd in port.sent_commands)
    assert port.servos["LEFT_HAND"]["angle"] == 85
    assert any(cmd == "DISPLAY_FIELD MODE WAVE_HELLO" for cmd in port.sent_commands)
    assert any("wave" in msg.lower() for msg in voice.spoken)


def test_react_to_hand_gesture_respects_emergency_stop() -> None:
    dispatcher, port = _make_3servo_setup(port=FakePhase9SerialPort())
    dispatcher.emergency_stop()
    cmds_before = len(port.sent_commands)

    reply = dispatcher.react_to_hand_gesture(recognized_names=["Vivek"])
    assert "Hello, Vivek!" in reply
    assert "emergency stop" in reply.lower()
    assert len(port.sent_commands) == cmds_before

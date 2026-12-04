"""Unit and end-to-end integration tests for Phase 10 complete EMMA system."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import cv2
import numpy as np
import pytest

import emma_main
from config.settings import EmmaSettings
from emotion.emma_emotion import EmmaEmotion
from tests.test_phase9_integration import FakeBrainForIntegration, FakeVoiceForIntegration
from tests.test_voice_movements import FakePhase9SerialPort, _make_3servo_setup
from vision import face_detection
from vision.face_detection import FaceDetector, recognize_single_snapshot
from vision.face_recognition import FaceRecognizer


def test_emotion_transitions_and_validation() -> None:
    emo = EmmaEmotion()
    assert emo.current_emotion == "calm"

    emo.update_from_text("Thank you Emma!")
    assert emo.current_emotion == "happy"

    emo.update_from_text("What is the weather?")
    assert emo.current_emotion == "curious"

    emo.update_from_sensor(obstacle_detected=True, valid_reading=True)
    assert emo.current_emotion == "alert"

    emo.update_from_vision(recognized_names=["Vivek"], unknown_count=0)
    assert emo.current_emotion == "happy"

    emo.update_from_vision(recognized_names=[], unknown_count=1)
    assert emo.current_emotion == "curious"

    with pytest.raises(ValueError):
        emo.set_emotion("angry_robot")


def test_face_detection_single_snapshot_releases_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = np.zeros((160, 160, 3), dtype=np.uint8)
    cv2.circle(frame, (80, 80), 25, (200, 200, 200), -1)
    cv2.circle(frame, (70, 70), 5, (25, 25, 25), -1)
    cv2.circle(frame, (90, 70), 5, (25, 25, 25), -1)

    class FakeCap:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return True

        def read(self) -> Tuple[bool, Any]:
            return (True, frame)

        def release(self) -> None:
            self.released = True

    cap = FakeCap()
    monkeypatch.setattr(face_detection, "start_camera", lambda camera_index=0: cap)

    recognizer = FaceRecognizer(known_faces_dir=tmp_path / "known_faces", threshold=0.78)
    recognizer.register_face(name="Vivek", consent_given=True, samples=[frame[40:120, 40:120]])

    detector = FaceDetector()
    monkeypatch.setattr(detector, "detect", lambda frm: [(40, 40, 80, 80)])

    snap = recognize_single_snapshot(camera_index=0, recognizer=recognizer, detector=detector)
    assert cap.released is True
    assert snap["face_count"] == 1
    assert snap["recognized_names"] == ["Vivek"]
    assert snap["unknown_count"] == 0


def test_system_health_check_cli_runs_without_hardware(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = emma_main.main(["--check"])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "EMMA AI ROBOT — SYSTEM HEALTH CHECK (PHASE 10)" in out
    assert "[6/6] Arduino Hardware: SKIPPED" in out


def test_phase10_complete_integration_no_movement_on_unknown_face() -> None:
    dispatcher, port = _make_3servo_setup(port=FakePhase9SerialPort())
    initial_cmd_count = len(port.sent_commands)

    # Unknown person observed -> emotion updates safely, ZERO servo commands sent
    dispatcher.emotion.update_from_vision(recognized_names=[], unknown_count=1)
    assert dispatcher.emotion.current_emotion == "curious"
    assert len(port.sent_commands) == initial_cmd_count

    brain = FakeBrainForIntegration()
    voice = FakeVoiceForIntegration(
        [
            "Hello Emma!",
            "raise left hand",
            "check distance",
            "check status",
            "return to neutral",
            "stop Emma",
        ]
    )

    code = emma_main.run_conversation_loop(
        brain=brain,  # type: ignore[arg-type]
        voice=voice,  # type: ignore[arg-type]
        mode="text",
        dispatcher=dispatcher,
    )
    assert code == 0
    assert brain.summary_saved is True
    assert port.safe_stopped is True
    assert any("mood is" in msg for msg in voice.spoken)

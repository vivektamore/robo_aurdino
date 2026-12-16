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


def test_track_face_copy_me_pulses_continuous_head_servo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hardware.display_controller import DisplayController, initialize_display
    from hardware.emma_hardware import EmmaHardware
    from hardware.movement_controller import (
        JointMovementTargets,
        MovementController,
        build_joint_servo_configs,
    )
    from hardware.sensor_controller import SensorController, initialize_ultrasonic
    from hardware.servo_controller import ServoController, initialize_servos

    fake_port = FakePhase9SerialPort()
    settings = EmmaSettings(
        arduino_port="COM3",
        head_pin=9,
        head_min_angle=70,
        head_max_angle=110,
        head_neutral_angle=90,
        head_left_angle=110,
        head_right_angle=70,
        head_continuous=True,
        head_pulse_seconds=0.12,
        ultrasonic_trig_pin=6,
        ultrasonic_echo_pin=7,
    )
    hw = EmmaHardware(settings=settings, boot_wait=0.0, serial_factory=lambda **kw: fake_port)
    hw.connect()
    servo_ctrl = ServoController(hardware=hw, settings=settings, sleep_fn=lambda _d: None)
    initialize_servos(servo_ctrl, build_joint_servo_configs(settings))
    mover = MovementController(
        servo_controller=servo_ctrl,
        settings=settings,
        targets=JointMovementTargets.from_settings(settings),
    )
    sensor = SensorController(hardware=hw, settings=settings)
    initialize_ultrasonic(sensor)
    display = DisplayController(hardware=hw, settings=settings)
    initialize_display(display)

    dispatcher = emma_main.EmmaCommandDispatcher(
        hardware=hw,
        servo_controller=servo_ctrl,
        movement_controller=mover,
        sensor_controller=sensor,
        display_controller=display,
    )

    clock = {"t": 10.0}
    monkeypatch.setattr(emma_main.time, "monotonic", lambda: clock["t"])

    class FakeCopyVision:
        def __init__(self, **kwargs: Any) -> None:
            self.cb = kwargs.get("on_faces_detected")

        def run(self, max_frames: int | None = None) -> int:
            # Frame 1: face on left -> head pulses left (110) then stops
            self.cb([], 1, 0.15)
            # Frame 2 (after cooldown): face on right -> head pulses right (70) then stops
            clock["t"] += 1.0
            self.cb([], 1, 0.85)
            return 2

    monkeypatch.setattr(emma_main, "EmmaVision", FakeCopyVision)

    reply = dispatcher.track_face_copy_me(max_frames=2)
    assert reply == "Stopped copying your face movement."
    assert "SERVO_INIT HEAD 9 70 110 110" in fake_port.sent_commands
    assert "SERVO_INIT HEAD 9 70 110 70" in fake_port.sent_commands
    assert fake_port.sent_commands.count("SERVO_STOP HEAD") >= 2
    assert dispatcher.face_engine.get_snapshot().gaze == "CENTER"


def test_copy_me_tracks_hands_and_recognized_face_waves_automatically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispatcher, port = _make_3servo_setup(port=FakePhase9SerialPort())

    # 1. Registered face seen -> greets by name AND waves hand up automatically
    greet_msg = dispatcher.greet_recognized_faces(
        recognized_names=["Vivek"],
        unknown_count=0,
        allow_head_greeting=True,
    )
    assert greet_msg == "Hi Vivek! Welcome back!"
    assert any(c.startswith("SERVO_MOVE LEFT_HAND ") for c in port.sent_commands)

    # 2. Copy-me mode mirrors both head AND left/right/both hand movement
    port.sent_commands.clear()
    clock = {"t": 50.0}
    monkeypatch.setattr(emma_main.time, "monotonic", lambda: clock["t"])

    class FakeHeadAndHandVision:
        def __init__(self, **kwargs: Any) -> None:
            self.cb = kwargs.get("on_faces_detected")
            self.hand_cb = kwargs.get("on_hand_motion")
            assert kwargs.get("track_hands") is True
            assert callable(self.hand_cb)

        def run(self) -> int:
            # Face on left -> HEAD turns left
            self.cb(["Vivek"], 0, 0.20)
            # Advance past cooldowns and signal LEFT, RIGHT, BOTH hand motions
            clock["t"] += 1.5
            self.hand_cb("LEFT")
            clock["t"] += 1.5
            self.hand_cb("RIGHT")
            clock["t"] += 1.5
            self.hand_cb("BOTH")
            return 4

    monkeypatch.setattr(emma_main, "EmmaVision", FakeHeadAndHandVision)

    reply = dispatcher.track_face_copy_me()
    assert reply == "Stopped copying your face movement."
    assert any(c.startswith("SERVO_MOVE HEAD ") for c in port.sent_commands)
    assert any(c.startswith("SERVO_MOVE LEFT_HAND ") for c in port.sent_commands)
    assert any(c.startswith("SERVO_MOVE RIGHT_HAND ") for c in port.sent_commands)

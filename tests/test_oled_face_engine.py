"""Tests for EMMA OLED Animated Eyes Engine (`hardware/oled_face_engine.py`).

Covers all 15 required test areas without touching physical hardware unless run
explicitly against a connected Arduino.
"""

from __future__ import annotations

import time
from typing import Any, List

import pytest

import emma_main
from config.settings import EmmaSettings
from emotion.emma_emotion import EmmaEmotion
from hardware.display_controller import (
    DisplayController,
    initialize_display,
    set_face_expression,
    trigger_blink,
)
from hardware.emma_hardware import ArduinoCommandError, EmmaHardware
from hardware.oled_face_engine import (
    OledFaceEngine,
    emotion_to_expression,
    resolve_distance_display_state,
    voice_state_to_expression,
)
from tests.test_display_controller import FakePhase8SerialPort
from tests.test_phase9_integration import FakeBrainForIntegration, FakeVoiceForIntegration
from tests.test_voice_movements import FakePhase9SerialPort, _make_3servo_setup


class FakeClock:
    """Deterministic monotonic clock so animations/timers never block tests."""

    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def _make_initialized_oled() -> tuple[DisplayController, FakePhase8SerialPort, EmmaHardware]:
    port = FakePhase8SerialPort()
    cfg = EmmaSettings(arduino_port="COM5", oled_i2c_address="0x3C")
    hw = EmmaHardware(settings=cfg, boot_wait=0.0, serial_factory=lambda **kw: port)
    hw.connect()
    display = DisplayController(hardware=hw, settings=cfg)
    initialize_display(display)
    return display, port, hw


def test_oled_initialization_sets_normal_eyes() -> None:
    display, port, _ = _make_initialized_oled()
    status = display.get_display_status()
    assert status["initialized"] is True
    assert status["face_expression"] == "NORMAL"
    assert status["face_gaze"] == "CENTER"
    assert port.sent_commands == ["DISPLAY_INIT 0X3C"]


@pytest.mark.parametrize(
    "expr",
    [
        "NORMAL",
        "HAPPY",
        "CURIOUS",
        "LISTENING",
        "THINKING",
        "ALERT",
        "CONFUSED",
        "SLEEP",
    ],
)
def test_all_required_eye_expressions_and_differential_sync(expr: str) -> None:
    display, port, _ = _make_initialized_oled()
    sent = set_face_expression(display, expr)
    if expr == "NORMAL":
        # Already NORMAL right after DISPLAY_INIT unless forced
        assert sent is False
        assert set_face_expression(display, expr, force=True) is True
    else:
        assert sent is True
    assert display.get_display_status()["face_expression"] == expr
    assert f"DISPLAY_FACE {expr}" in port.sent_commands

    # Duplicate expression sends zero extra serial commands
    count_before = len(port.sent_commands)
    assert set_face_expression(display, expr) is False
    assert len(port.sent_commands) == count_before


def test_blink_command_and_sleep_skip() -> None:
    display, port, _ = _make_initialized_oled()
    clock = FakeClock()
    engine = OledFaceEngine(display_controller=display, clock_fn=clock)

    assert trigger_blink(display) == "OK:DISPLAY_BLINK"
    assert display.get_display_status()["blink_count"] == 1
    assert port.sent_commands[-1] == "DISPLAY_BLINK"

    # SLEEP skips blinking
    engine.set_sleep(True)
    assert engine.trigger_blink() is False


def test_emotion_to_expression_mapping() -> None:
    emo = EmmaEmotion()
    assert emotion_to_expression(emo.current_emotion) == "NORMAL"  # calm
    assert emotion_to_expression("happy") == "HAPPY"
    assert emotion_to_expression("curious") == "CURIOUS"
    assert emotion_to_expression("alert") == "ALERT"
    assert emotion_to_expression("helpful") == "NORMAL"


def test_voice_state_to_expression_mapping_and_stop_decay() -> None:
    display, port, _ = _make_initialized_oled()
    clock = FakeClock()
    engine = OledFaceEngine(
        display_controller=display,
        clock_fn=clock,
        stop_alert_seconds=2.0,
        confused_seconds=2.5,
    )

    assert voice_state_to_expression("WAITING") == "NORMAL"
    assert voice_state_to_expression("LISTENING") == "LISTENING"
    assert voice_state_to_expression("THINKING") == "THINKING"
    assert voice_state_to_expression("CONFUSED") == "CONFUSED"
    assert voice_state_to_expression("HELLO") == "HAPPY"
    assert voice_state_to_expression("SLEEP") == "SLEEP"
    assert voice_state_to_expression("SPEAKING", emotion="happy") == "HAPPY"
    assert voice_state_to_expression("SPEAKING", emotion="calm") == "NORMAL"

    engine.set_voice_state("LISTENING")
    assert display.get_display_status()["face_expression"] == "LISTENING"

    engine.set_voice_state("THINKING")
    assert display.get_display_status()["face_expression"] == "THINKING"

    engine.set_voice_state("CONFUSED")
    assert display.get_display_status()["face_expression"] == "CONFUSED"

    # STOP shows ALERT briefly, then returns automatically to NORMAL after timeout
    engine.set_voice_state("STOP")
    assert engine.get_snapshot().expression == "ALERT"
    assert display.get_display_status()["face_expression"] == "ALERT"

    clock.advance(2.5)
    changed = engine.tick()
    assert changed == "NORMAL"
    assert display.get_display_status()["face_expression"] == "NORMAL"


def test_obstacle_warning_override_and_sensor_timeout_display() -> None:
    # Distance zones preserve existing thresholds cleanly
    clear_zone = resolve_distance_display_state(65.0, valid_reading=True, warning_cm=25.0)
    assert clear_zone["expression"] == "NORMAL"
    assert clear_zone["warn_field"] == "CLEAR"

    aware_zone = resolve_distance_display_state(35.0, valid_reading=True, warning_cm=25.0)
    assert aware_zone["expression"] == "NORMAL"
    assert aware_zone["warn_field"] == "NEAR"

    warn_zone = resolve_distance_display_state(16.0, valid_reading=True, warning_cm=25.0)
    assert warn_zone["expression"] == "ALERT"
    assert warn_zone["obstacle_warning"] is True
    assert warn_zone["movement_blocked"] is False

    crit_zone = resolve_distance_display_state(7.5, valid_reading=True, warning_cm=25.0)
    assert crit_zone["expression"] == "ALERT"
    assert crit_zone["movement_blocked"] is True
    assert crit_zone["warn_field"] == "CRITICAL"

    err_zone = resolve_distance_display_state(None, valid_reading=False, warning_cm=25.0)
    assert err_zone["expression"] == "ALERT"
    assert err_zone["movement_blocked"] is True
    assert err_zone["warn_field"] == "SENSOR_ERR"

    # Obstacle safety overrides HAPPY / THINKING / SLEEP on live dispatcher
    display, port, _ = _make_initialized_oled()
    clock = FakeClock()
    engine = OledFaceEngine(display_controller=display, clock_fn=clock)
    engine.set_voice_state("HELLO", emotion="happy")
    assert display.get_display_status()["face_expression"] == "HAPPY"

    engine.update_safety_state(obstacle_alert=True, sensor_error=False)
    assert engine.get_snapshot().expression == "ALERT"
    assert display.get_display_status()["face_expression"] == "ALERT"

    # Clear obstacle -> restores happy/normal cleanly
    engine.update_safety_state(obstacle_alert=False, sensor_error=False)
    assert display.get_display_status()["face_expression"] in ("NORMAL", "HAPPY")


def test_dispatcher_sensor_timeout_sets_alert_and_sensor_err_on_oled() -> None:
    port = FakePhase9SerialPort(fail_sensor=True)
    dispatcher, _ = _make_3servo_setup(port=port)
    display = DisplayController(hardware=dispatcher.hardware, settings=EmmaSettings(oled_i2c_address="0x3C"))
    initialize_display(display)
    dispatcher.display_controller = display
    dispatcher.face_engine.display_controller = display

    reply = dispatcher.handle_user_input("check distance")
    assert reply is not None and "cannot confirm the area is clear" in reply.lower()
    st = display.get_display_status()
    assert st["face_expression"] == "ALERT"
    assert st["fields"]["WARN"] == "SENSOR_ERR"
    assert st["fields"]["MODE"] == "SENSOR_ERR"


def test_arduino_disconnection_handled_gracefully_by_face_engine() -> None:
    display, port, hw = _make_initialized_oled()
    engine = OledFaceEngine(display_controller=display)
    port.close()

    # Should NOT raise SerialException into voice/vision callers
    assert engine.set_voice_state("HELLO", emotion="happy").expression == "HAPPY"
    assert engine.sync(force=True) is False
    assert engine.trigger_blink() is False


def test_non_blocking_animation_ticks_and_face_greeting_cooldown() -> None:
    display, port, _ = _make_initialized_oled()
    clock = FakeClock(initial=10.0)
    engine = OledFaceEngine(
        display_controller=display,
        clock_fn=clock,
        idle_sleep_seconds=30.0,
        greeting_cooldown_seconds=20.0,
        auto_blink_seconds=4.0,
    )

    t0 = time.monotonic()
    engine.sync()
    clock.advance(4.1)
    assert engine.tick(allow_blink=True) == "BLINK"
    assert time.monotonic() - t0 < 0.2  # Strictly non-blocking

    # Idle sleep activates after 30s without blocking
    clock.advance(31.0)
    assert engine.tick(allow_blink=True) == "SLEEP"
    assert display.get_display_status()["face_expression"] == "SLEEP"

    # Voice activity wakes immediately to LISTENING
    engine.set_voice_state("LISTENING")
    assert display.get_display_status()["face_expression"] == "LISTENING"

    # Registered person greeting cooldown + safe head greeting
    port9 = FakePhase9SerialPort()
    dispatcher, _ = _make_3servo_setup(port=port9)
    display9 = DisplayController(hardware=dispatcher.hardware, settings=EmmaSettings(oled_i2c_address="0x3C"))
    initialize_display(display9)
    dispatcher.display_controller = display9
    dispatcher.face_engine = OledFaceEngine(
        display_controller=display9,
        clock_fn=clock,
        greeting_cooldown_seconds=20.0,
    )

    # Unknown face never triggers movement
    cmds_before = len(port9.sent_commands)
    assert dispatcher.greet_recognized_faces([], unknown_count=1, allow_head_greeting=True) is None
    assert dispatcher.emotion.current_emotion == "curious"
    assert len([c for c in port9.sent_commands[cmds_before:] if c.startswith("SERVO_MOVE")]) == 0

    # Recognized person -> HAPPY eyes + safe head greeting + spoken greeting
    msg1 = dispatcher.greet_recognized_faces(["Vivek"], unknown_count=0, allow_head_greeting=True)
    assert msg1 == "Hi Vivek! Welcome back!"
    assert dispatcher.emotion.current_emotion == "happy"
    assert display9.get_display_status()["face_expression"] == "HAPPY"
    assert any(c.startswith("SERVO_MOVE HEAD") for c in port9.sent_commands)

    # Repeated detection inside cooldown -> skipped
    assert dispatcher.greet_recognized_faces(["Vivek"], unknown_count=0, allow_head_greeting=True) is None

    # After cooldown expires -> greets again
    clock.advance(21.0)
    msg2 = dispatcher.greet_recognized_faces(["Vivek"], unknown_count=0, allow_head_greeting=True)
    assert msg2 == "Hi Vivek! Welcome back!"


def test_conversation_loop_updates_oled_expressions_automatically() -> None:
    display, port, _ = _make_initialized_oled()
    dispatcher = emma_main.EmmaCommandDispatcher(display_controller=display)
    brain = FakeBrainForIntegration()
    voice = FakeVoiceForIntegration(["Hello Emma", "What time is it?", "stop Emma"])

    code = emma_main.run_conversation_loop(
        brain=brain,  # type: ignore[arg-type]
        voice=voice,  # type: ignore[arg-type]
        mode="text",
        dispatcher=dispatcher,
    )
    assert code == 0
    face_cmds = [c for c in port.sent_commands if c.startswith("DISPLAY_FACE ")]
    assert "DISPLAY_FACE THINKING" in face_cmds
    assert "DISPLAY_FACE HAPPY" in face_cmds
    assert "DISPLAY_FACE CURIOUS" in face_cmds
    assert "DISPLAY_FACE SLEEP" in face_cmds


def test_auto_ultrasonic_refreshes_oled_and_blocks_movements_automatically() -> None:
    port = FakePhase9SerialPort(distance_reply=b"OK:DISTANCE:6.5\n")
    dispatcher, _ = _make_3servo_setup(port=port)
    display = DisplayController(
        hardware=dispatcher.hardware,
        settings=EmmaSettings(oled_i2c_address="0x3C"),
    )
    initialize_display(display)
    dispatcher.display_controller = display
    dispatcher.face_engine.display_controller = display
    dispatcher.auto_ultrasonic = True

    # Moving left hand while auto_ultrasonic=True checks READ_DISTANCE automatically -> blocked at 6.5 cm!
    cmd_start = len(port.sent_commands)
    reply_blocked = dispatcher.handle_user_input("wave left hand")
    assert reply_blocked is not None and "blocked" in reply_blocked.lower()
    assert "READ_DISTANCE" in port.sent_commands[cmd_start:]
    assert not any(c.startswith("SERVO_MOVE") for c in port.sent_commands[cmd_start:])
    assert display.get_display_status()["face_expression"] == "ALERT"
    assert display.get_display_status()["fields"]["DIST"] == "6.5 cm"
    assert display.get_display_status()["fields"]["WARN"] == "CRITICAL"

    # Once path clears -> loop/move refreshes READ_DISTANCE automatically -> OLED returns NORMAL & servo moves!
    port.distance_reply = b"OK:DISTANCE:55.0\n"
    brain = FakeBrainForIntegration()
    voice = FakeVoiceForIntegration(["wave left hand", "stop Emma"])
    code = emma_main.run_conversation_loop(
        brain=brain,  # type: ignore[arg-type]
        voice=voice,  # type: ignore[arg-type]
        mode="text",
        dispatcher=dispatcher,
    )
    assert code == 0
    assert any("Moved left hand to 125 degrees" in msg for msg in voice.spoken)
    assert display.get_display_status()["fields"]["DIST"] == "55.0 cm"
    assert display.get_display_status()["fields"]["WARN"] == "CLEAR"


def test_face_comeback_greeting_camera_check_and_registration_flow() -> None:
    from gestures.emma_gestures import extract_registration_name, recognize_voice_intent

    i_who = recognize_voice_intent("Who am I")
    i_who2 = recognize_voice_intent("Who i am ?")
    i_name = recognize_voice_intent("what is my name")
    i_cam = recognize_voice_intent("check camera")
    i_open = recognize_voice_intent("open camera")
    i_reg = recognize_voice_intent("register my face")
    assert i_who is not None and i_who.intent == "CHECK_CAMERA"
    assert i_who2 is not None and i_who2.intent == "CHECK_CAMERA"
    assert i_name is not None and i_name.intent == "CHECK_CAMERA"
    assert i_cam is not None and i_cam.intent == "CHECK_CAMERA"
    assert i_open is not None and i_open.intent == "OPEN_CAMERA"
    assert i_reg is not None and i_reg.intent == "REGISTER_FACE"
    assert extract_registration_name("register face Alice") == "Alice"
    assert extract_registration_name("register my face") is None

    clock = FakeClock(initial=50.0)
    port = FakePhase9SerialPort()
    dispatcher, _ = _make_3servo_setup(port=port)
    display = DisplayController(
        hardware=dispatcher.hardware,
        settings=EmmaSettings(oled_i2c_address="0x3C"),
    )
    initialize_display(display)
    dispatcher.display_controller = display
    dispatcher.face_engine = OledFaceEngine(
        display_controller=display,
        clock_fn=clock,
        greeting_cooldown_seconds=30.0,
        return_absence_seconds=5.0,
    )

    snaps = iter(
        [
            {"face_count": 1, "recognized_names": ["Alice"], "unknown_count": 0, "primary_face_x_ratio": 0.25},
            {"face_count": 0, "recognized_names": [], "unknown_count": 0, "primary_face_x_ratio": None},
            {"face_count": 0, "recognized_names": [], "unknown_count": 0, "primary_face_x_ratio": None},
            {"face_count": 1, "recognized_names": ["Alice"], "unknown_count": 0, "primary_face_x_ratio": 0.75},
        ]
    )
    dispatcher._snapshot_fn = lambda: next(snaps)

    # First appearance on left -> greets Alice + HAPPY + turns head
    r1 = dispatcher.check_camera_and_greet(allow_head_greeting=True)
    assert r1["greeting_message"] == "Hi Alice! Welcome back!"

    # Leaves frame for 6 seconds -> absence tracked
    dispatcher.check_camera_and_greet(allow_head_greeting=True)
    clock.advance(6.0)
    dispatcher.check_camera_and_greet(allow_head_greeting=True)

    # Comes back on right (within 30s cooldown, but after absence reset) -> welcomes back again!
    r4 = dispatcher.check_camera_and_greet(allow_head_greeting=True)
    assert r4["greeting_message"] == "Hi Alice! Welcome back!"

    # Explicit voice/text query "Who am I" greets immediately
    dispatcher._snapshot_fn = lambda: {
        "face_count": 1,
        "recognized_names": ["Bob"],
        "unknown_count": 0,
        "primary_face_x_ratio": 0.5,
    }
    who_reply = dispatcher.handle_user_input("Who am I?")
    assert who_reply == "Hi Bob! I can see you."

    # Open camera command uses valid EmmaVision(enable_recognition=True) constructor
    # and speaks + updates OLED HAPPY when a registered face appears on screen
    opened_args: List[dict[str, Any]] = []
    spoken_msgs: List[str] = []

    class FakeVisionWindow:
        def __init__(self, **kwargs: Any) -> None:
            opened_args.append(kwargs)

        def run(self) -> int:
            cb = opened_args[-1].get("on_faces_detected")
            assert callable(cb)
            # 1) Unknown face on screen -> silent, curious
            cb([], 1, 0.5)
            # 2) Registered face on screen -> speaks greeting + HAPPY OLED
            cb(["Guest Three"], 0, 0.25)
            # 3) Staying on screen -> does NOT repeat greeting every frame
            cb(["Guest Three"], 0, 0.25)
            return 3

    orig_emma_vision = emma_main.EmmaVision
    emma_main.EmmaVision = FakeVisionWindow  # type: ignore[misc]
    try:
        cam_reply = dispatcher.open_camera_with_greetings(
            speak_fn=spoken_msgs.append,
            brain=FakeBrainForIntegration(),  # type: ignore[arg-type]
        )
    finally:
        emma_main.EmmaVision = orig_emma_vision  # type: ignore[misc]
    assert cam_reply == "Closed the camera preview window."
    assert opened_args and opened_args[0].get("enable_recognition") is True
    assert spoken_msgs == ["Hi Guest Three! Welcome back!"]
    assert display.get_display_status()["face_expression"] == "HAPPY"

    # Interactive registration where user enters any name dynamically + gives consent
    reg_calls: List[dict[str, Any]] = []

    def fake_register(**kwargs: Any) -> dict[str, Any]:
        reg_calls.append(kwargs)
        return {"name": kwargs["name"], "profile_id": f"id_{len(reg_calls)}", "sample_count": 5}

    brain = FakeBrainForIntegration()
    setattr(brain, "set_active_user", lambda name: setattr(brain, "active_user", name))

    # Person 1 enters custom name when prompted
    voice1 = FakeVoiceForIntegration(["Guest One", "yes"])
    emma_main._handle_register_face_flow(
        brain=brain,  # type: ignore[arg-type]
        voice=voice1,  # type: ignore[arg-type]
        mode="text",
        dispatcher=dispatcher,
        user_text="register my face",
        register_fn=fake_register,
    )
    assert reg_calls[0]["name"] == "Guest One"
    assert reg_calls[0]["auto_capture"] is True
    assert reg_calls[0]["consent_given"] is True
    assert getattr(brain, "active_user", None) == "Guest One"
    assert any("Hi Guest One! Your face is registered" in m for m in voice1.spoken)

    # Person 2 can also register with another entered name
    voice2 = FakeVoiceForIntegration(["Guest Two", "yes"])
    emma_main._handle_register_face_flow(
        brain=brain,  # type: ignore[arg-type]
        voice=voice2,  # type: ignore[arg-type]
        mode="text",
        dispatcher=dispatcher,
        user_text="register my face",
        register_fn=fake_register,
    )
    assert len(reg_calls) == 2
    assert reg_calls[1]["name"] == "Guest Two"
    assert getattr(brain, "active_user", None) == "Guest Two"


def test_copy_me_face_tracking_scan_room_morning_routine_and_oled_task_modes() -> None:
    port = FakePhase9SerialPort(distance_reply=b"OK:DISTANCE:48.0\n")
    dispatcher, _ = _make_3servo_setup(port=port)
    display = dispatcher.display_controller
    assert display is not None

    # 1. Task labels appear on OLED bottom strip
    dispatcher.handle_user_input("move left hand")
    assert display.get_display_status()["fields"]["MODE"] == "LEFT_HAND"

    # 2. "scan room" sweeps HEAD Left/Center/Right, reads ultrasonic, updates OLED
    scan_reply = dispatcher.handle_user_input("scan room")
    assert scan_reply is not None and "Room scan complete" in scan_reply
    assert any(cmd == "SERVO_MOVE HEAD 120" for cmd in port.sent_commands)
    assert any(cmd == "SERVO_MOVE HEAD 60" for cmd in port.sent_commands)
    assert display.get_display_status()["fields"]["MODE"] == "SCAN_DONE"

    # 3. "good morning emma" wakes SLEEP -> HAPPY OLED + greets & waves
    dispatcher.face_engine.set_sleep(True)
    assert display.get_display_status()["face_expression"] == "SLEEP"
    dispatcher.last_recognized_names = ["Vivek"]
    morning_reply = dispatcher.handle_user_input("good morning emma")
    assert morning_reply is not None and "Good morning, Vivek!" in morning_reply
    assert display.get_display_status()["face_expression"] == "HAPPY"
    assert display.get_display_status()["fields"]["MODE"] == "MORNING"

    # 4. "copy me" opens live camera face tracking and moves HEAD toward face + gaze
    port.sent_commands.clear()
    head_before = dispatcher.movement_controller.get_movement_status()["servos"]["HEAD"]["current_angle"]  # type: ignore[union-attr]

    class FakeTrackVision:
        def __init__(self, **kwargs: Any) -> None:
            self.cb = kwargs.get("on_faces_detected")

        def run(self) -> int:
            assert callable(self.cb)
            # Face on left side -> head turns toward left & OLED gaze LEFT
            self.cb(["Vivek"], 0, 0.20)
            return 1

    orig_ev = emma_main.EmmaVision
    emma_main.EmmaVision = FakeTrackVision  # type: ignore[misc]
    try:
        track_reply = dispatcher.handle_user_input("copy me")
    finally:
        emma_main.EmmaVision = orig_ev  # type: ignore[misc]

    assert track_reply == "Stopped copying your face movement."
    head_after_msgs = [c for c in port.sent_commands if c.startswith("SERVO_MOVE HEAD ")]
    assert head_after_msgs, f"Expected HEAD tracking move from {head_before}"
    assert int(head_after_msgs[-1].split()[-1]) > int(head_before)


def test_hands_up_and_shoot_bullet_crack_gag_with_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice.emma_voice as ev
    from gestures.emma_gestures import recognize_voice_intent

    monkeypatch.setattr(ev, "play_sound_effect", lambda _eff: True)
    monkeypatch.setattr(emma_main, "play_sound_effect", lambda _eff: True)

    # Intent separation check
    def _intent(phrase: str) -> str:
        parsed = recognize_voice_intent(phrase)
        assert parsed is not None
        return parsed.intent

    assert _intent("hands up") == "HANDS_UP"
    assert _intent("dono hath upar karo") == "HANDS_UP"
    assert _intent("bang") == "SHOOT_GAG"
    assert _intent("pew pew") == "SHOOT_GAG"
    assert _intent("wave both hands") == "WAVE_BOTH_HANDS"
    assert _intent("freeze") == "STOP"

    port = FakePhase9SerialPort()
    dispatcher, _ = _make_3servo_setup(port=port)
    display = dispatcher.display_controller
    assert display is not None
    spoken: List[str] = []

    # Step 1: Saying "hands up" raises both hands, shows HANDS_UP on OLED, and WAITS for bang/shoot
    wait_reply = dispatcher.enter_hands_up_stance(speak_fn=spoken.append)
    assert "bang or shoot" in wait_reply.lower()
    assert dispatcher._awaiting_shoot_trigger is True
    assert any("Hands up!" in msg for msg in spoken)
    assert "DISPLAY_FACE HANDS_UP" in port.sent_commands
    assert "DISPLAY_FACE BULLET" not in port.sent_commands
    assert "DISPLAY_FACE CRACK" not in port.sent_commands
    assert any(cmd.startswith("SERVO_MOVE LEFT_HAND 125") for cmd in port.sent_commands)
    assert any(cmd.startswith("SERVO_MOVE RIGHT_HAND 60") for cmd in port.sent_commands)

    # Step 2: Confirming "bang" / "shoot" triggers 3D BULLET -> CRACK -> HAPPY & lowers hands
    shoot_confirm = dispatcher.handle_user_input("bang")
    assert shoot_confirm is not None and "Hands up!" in shoot_confirm
    assert dispatcher._awaiting_shoot_trigger is False
    assert "DISPLAY_FACE BULLET" in port.sent_commands
    assert "DISPLAY_FACE CRACK" in port.sent_commands
    assert "DISPLAY_FACE HAPPY" in port.sent_commands
    assert "DISPLAY_BLINK" in port.sent_commands
    assert port.servos["HEAD"]["angle"] == 90
    assert port.servos["LEFT_HAND"]["angle"] == 85
    assert port.servos["RIGHT_HAND"]["angle"] == 95

    # Step 2b: "hands up" followed by "hands down" lowers hands cleanly without shooting
    port.sent_commands.clear()
    dispatcher.handle_user_input("hands up")
    assert dispatcher._awaiting_shoot_trigger is True
    down_reply = dispatcher.handle_user_input("hands down")
    assert down_reply is not None and "Lowered hands" in down_reply
    assert dispatcher._awaiting_shoot_trigger is False
    assert "DISPLAY_FACE BULLET" not in port.sent_commands

    # Legacy un-reflashed firmware fallback: rejects HANDS_UP/BULLET/CRACK -> uses ALERT/CONFUSED
    orig_send = dispatcher.hardware.send_command  # type: ignore[union-attr]

    def legacy_send(cmd: str) -> str:
        if cmd in ("DISPLAY_FACE HANDS_UP", "DISPLAY_FACE BULLET", "DISPLAY_FACE CRACK"):
            raise ArduinoCommandError(f"Arduino rejected '{cmd}': ERR:UNKNOWN_FACE_EXPR")
        return orig_send(cmd)

    dispatcher.hardware.send_command = legacy_send  # type: ignore[method-assign,union-attr]
    port.sent_commands.clear()
    try:
        shoot_reply = dispatcher.perform_hands_up_gag(include_hands_up=False)
    finally:
        dispatcher.hardware.send_command = orig_send  # type: ignore[method-assign,union-attr]

    assert "cracked my screen" in shoot_reply.lower()
    assert "DISPLAY_FACE ALERT" in port.sent_commands
    assert "DISPLAY_FACE CONFUSED" in port.sent_commands

    # Critical proximity (<10cm) keeps servos still during gag
    port_crit = FakePhase9SerialPort(distance_reply=b"OK:DISTANCE:6.0\n")
    disp_crit, _ = _make_3servo_setup(port=port_crit)
    disp_crit.auto_ultrasonic = True
    port_crit.sent_commands.clear()
    crit_reply = disp_crit.handle_user_input("hands up")
    assert crit_reply is not None and "obstacle is too close" in crit_reply.lower()
    assert not any(c.startswith("SERVO_MOVE") for c in port_crit.sent_commands)


def test_voice_triggered_screen_activity_animations_and_zero_servos() -> None:
    port = FakePhase9SerialPort()
    dispatcher, _ = _make_3servo_setup(port=port)
    display = dispatcher.display_controller
    assert display is not None
    port.sent_commands.clear()

    cases = [
        ("do exercise", "EXERCISE", "EXERCISE"),
        ("tea time", "TEA_TIME", "TEA_TIME"),
        ("read newspaper", "READING", "READING"),
        ("lunch time", "EATING", "EATING"),
        ("painting", "PAINTING", "PAINTING"),
        ("watch tv", "WATCH_TV", "WATCH_TV"),
    ]
    for phrase, expected_expr, expected_mode in cases:
        reply = dispatcher.handle_user_input(phrase)
        assert reply is not None
        assert display.get_display_status()["face_expression"] == expected_expr
        assert display.get_display_status()["fields"]["MODE"] == expected_mode
        # Strictly screen-only animation: stays intact even through SPEAKING/LISTENING turns
        dispatcher.face_engine.set_voice_state("SPEAKING", sync_now=True)
        assert display.get_display_status()["face_expression"] == expected_expr

    # Must NEVER move physical servos for screen-only animations
    assert not any(c.startswith("SERVO_MOVE") for c in port.sent_commands)

    # Clear back to normal eyes cleanly
    clear_reply = dispatcher.handle_user_input("normal face")
    assert clear_reply == "Back to normal eyes."
    assert display.get_display_status()["face_expression"] == "NORMAL"


def test_sing_song_intent_music_oled_safe_dance_and_obstacle_guard() -> None:
    from gestures.emma_gestures import recognize_voice_intent

    parsed = recognize_voice_intent("sing for me")
    assert parsed is not None and parsed.intent == "SING_SONG"
    parsed_any = recognize_voice_intent("any song can sing for me")
    assert parsed_any is not None and parsed_any.intent == "SING_SONG"
    parsed_bday = recognize_voice_intent("sing happy birthday")
    assert parsed_bday is not None and parsed_bday.intent == "SING_SONG"
    parsed_play = recognize_voice_intent("play a Bollywood song")
    assert parsed_play is not None and parsed_play.intent == "SING_SONG"
    parsed_want_play = recognize_voice_intent("i want to play the any song")
    assert parsed_want_play is not None and parsed_want_play.intent == "SING_SONG"
    parsed_topic = recognize_voice_intent("sing a song about stars")
    assert parsed_topic is not None and parsed_topic.intent == "SING_SONG"

    # Built-in happy birthday fallback when brain is omitted
    offline_port = FakePhase9SerialPort()
    offline_disp, _ = _make_3servo_setup(port=offline_port)
    bday_reply = offline_disp.perform_sing_and_dance(user_text="sing happy birthday")
    assert "happy birthday" in bday_reply.lower()

    port = FakePhase9SerialPort()
    dispatcher, _ = _make_3servo_setup(port=port)
    display = dispatcher.display_controller
    assert display is not None
    port.sent_commands.clear()

    spoken: List[str] = []

    class FakeSongBrain:
        def ask(self, prompt: str) -> str:
            return "Twinkle stars shine so bright. EMMA dances in the night."

    reply = dispatcher.perform_sing_and_dance(
        user_text="sing a song about stars",
        speak_fn=spoken.append,
        brain=FakeSongBrain(),
    )
    assert len(spoken) == 2
    assert "Twinkle stars" in reply
    assert "DISPLAY_FACE MUSIC" in port.sent_commands
    assert any(cmd.startswith("SERVO_MOVE HEAD") for cmd in port.sent_commands)
    assert any(cmd.startswith("SERVO_MOVE LEFT_HAND") for cmd in port.sent_commands)
    assert display.get_display_status()["fields"]["MODE"] == "READY"

    # Continuous 360-degree hands must detach cleanly via SERVO_STOP during dance
    from hardware.servo_controller import ServoConfig

    assert dispatcher.servo_controller is not None
    dispatcher.servo_controller.initialize_servos(
        [
            ServoConfig(servo_id="HEAD", pin=9, min_angle=70, max_angle=110, neutral_angle=90),
            ServoConfig(
                servo_id="LEFT_HAND",
                pin=10,
                min_angle=60,
                max_angle=120,
                neutral_angle=90,
                continuous=True,
                pulse_seconds=0.01,
            ),
        ]
    )
    port.sent_commands.clear()
    dispatcher.movement_controller.dance_routine(beats=1)  # type: ignore[union-attr]
    assert "SERVO_STOP LEFT_HAND" in port.sent_commands

    # Legacy firmware without FACE_MUSIC falls back cleanly to HAPPY
    assert dispatcher.hardware is not None
    orig_send = dispatcher.hardware.send_command

    def legacy_send(command: str) -> str:
        if command == "DISPLAY_FACE MUSIC":
            raise ArduinoCommandError("Arduino rejected: ERR:UNKNOWN_FACE_EXPR")
        return orig_send(command)

    dispatcher.hardware.send_command = legacy_send  # type: ignore[method-assign,union-attr]
    port.sent_commands.clear()
    try:
        dispatcher.face_engine.set_activity("MUSIC", duration_seconds=5.0, sync_now=True)
    finally:
        dispatcher.hardware.send_command = orig_send  # type: ignore[method-assign,union-attr]
    assert "DISPLAY_FACE HAPPY" in port.sent_commands

    # Custom 4-line OpenAI MELODY + LYRICS song uses matched melody preset via sing_fn
    sing_calls: List[tuple[str, str]] = []

    class FakeStructuredSongBrain:
        def ask(self, prompt: str) -> str:
            return (
                "MELODY: RAP\n"
                "LYRICS: Beep on the beat | Dance on my feet | Spinning around | Best robot in town"
            )

    rap_port = FakePhase9SerialPort()
    rap_disp, _ = _make_3servo_setup(port=rap_port)
    rap_reply = rap_disp.perform_sing_and_dance(
        user_text="sing a rap about school",
        brain=FakeStructuredSongBrain(),
        sing_fn=lambda text, melody_name="happy_pop": sing_calls.append((text, melody_name)),
    )
    assert len(sing_calls) == 2
    assert sing_calls[0][1] == "rap"
    assert "Beep on the beat" in rap_reply

    # OpenAI copyrighted refusal must fall back cleanly rather than singing an apology
    class RefusalBrain:
        def ask(self, prompt: str) -> str:
            return "I'm sorry, I cannot reproduce copyrighted song lyrics."

    ref_port = FakePhase9SerialPort()
    ref_disp, _ = _make_3servo_setup(port=ref_port)
    ref_reply = ref_disp.perform_sing_and_dance(
        user_text="sing shape of you",
        brain=RefusalBrain(),
    )
    assert "copyright" not in ref_reply.lower()
    assert "sorry" not in ref_reply.lower()

    # Critical proximity (<10cm) still sings + shows MUSIC face but freezes all servos
    port_crit = FakePhase9SerialPort(distance_reply=b"OK:DISTANCE:6.0\n")
    disp_crit, _ = _make_3servo_setup(port=port_crit)
    disp_crit.auto_ultrasonic = True
    port_crit.sent_commands.clear()
    crit_spoken: List[str] = []
    crit_reply = disp_crit.perform_sing_and_dance(
        user_text="sing for me",
        speak_fn=crit_spoken.append,
    )
    assert len(crit_spoken) == 2
    assert "obstacle is too close" in crit_reply.lower()
    # Ultrasonic obstacle safety overrides OLED face with ALERT and blocks all servos
    assert "DISPLAY_FACE ALERT" in port_crit.sent_commands
    assert not any(c.startswith("SERVO_MOVE") for c in port_crit.sent_commands)


def test_local_songs_folder_and_robo_voice_singing_fallback_without_youtube(tmp_path) -> None:
    from pathlib import Path
    from gestures.emma_gestures import recognize_voice_intent
    from voice.music_player import extract_song_query, find_matching_song

    stop_intent = recognize_voice_intent("stop music")
    assert stop_intent is not None and stop_intent.intent == "STOP_MUSIC"
    play_intent = recognize_voice_intent("play believer song")
    assert play_intent is not None and play_intent.intent == "SING_SONG"
    assert extract_song_query("play shape of you song") == "shape of you"

    # Local songs/ MP3 matching
    songs_dir = tmp_path / "songs"
    songs_dir.mkdir()
    kesariya_file = songs_dir / "kesariya_remix.mp3"
    kesariya_file.write_bytes(b"ID3dummy")
    assert find_matching_song("play kesariya song", songs_dir=songs_dir) == kesariya_file

    class FakeAudioPlayer:
        def __init__(self) -> None:
            self.played: List[Path] = []
            self.stopped = 0

        def play_file(self, file_path: Path):
            self.played.append(file_path)
            return True, f"Playing '{file_path.stem}'."

        def stop(self) -> bool:
            self.stopped += 1
            return True

    fake_player = FakeAudioPlayer()
    port = FakePhase9SerialPort()
    disp, _ = _make_3servo_setup(port=port)
    disp.songs_dir = songs_dir
    disp.music_player = fake_player  # type: ignore[assignment]

    local_reply = disp.perform_sing_and_dance(user_text="play kesariya song")
    assert fake_player.played == [kesariya_file]
    assert "kesariya_remix" in local_reply
    assert "DISPLAY_FACE MUSIC" in port.sent_commands
    assert any(c.startswith("SERVO_MOVE") for c in port.sent_commands)

    stop_reply = disp.handle_user_input("stop music")
    assert stop_reply == "Music stopped."
    assert fake_player.stopped == 1

    # No local file match -> sings in EMMA's robo voice + dances (never opens browser/YouTube)
    robo_sung: List[tuple[str, str]] = []
    robo_reply = disp.perform_sing_and_dance(
        user_text="play shape of you song",
        sing_fn=lambda text, melody_name="happy_pop": robo_sung.append((text, melody_name)),
    )
    assert len(robo_sung) == 2
    assert robo_reply

    # Emergency STOP also halts any playing music immediately
    disp.emergency_stop()
    assert fake_player.stopped == 2


def test_spoken_hello_greeting_waves_hand_when_hardware_connected() -> None:
    port = FakePhase9SerialPort()
    dispatcher, _ = _make_3servo_setup(port=port)
    brain = FakeBrainForIntegration()
    voice = FakeVoiceForIntegration(["hello", "stop Emma"])
    port.sent_commands.clear()

    code = emma_main.run_conversation_loop(
        brain=brain,  # type: ignore[arg-type]
        voice=voice,  # type: ignore[arg-type]
        mode="text",
        dispatcher=dispatcher,
    )
    assert code == 0
    assert brain.calls == ["hello"]
    assert "DISPLAY_FACE HAPPY" in port.sent_commands
    assert any(cmd.startswith("SERVO_MOVE LEFT_HAND") for cmd in port.sent_commands)

    # Critical proximity (<10cm) blocks greeting hand wave safely
    port_crit = FakePhase9SerialPort(distance_reply=b"OK:DISTANCE:6.0\n")
    disp_crit, _ = _make_3servo_setup(port=port_crit)
    disp_crit.auto_ultrasonic = True
    port_crit.sent_commands.clear()
    assert disp_crit.maybe_wave_greeting() is False
    assert not any(cmd.startswith("SERVO_MOVE") for cmd in port_crit.sent_commands)


def test_live_weather_intent_city_parsing_and_oled_updates() -> None:
    from ai.weather import extract_weather_city
    from gestures.emma_gestures import recognize_voice_intent

    w1 = recognize_voice_intent("what is the weather now")
    assert w1 is not None and w1.intent == "CHECK_WEATHER"
    w2 = recognize_voice_intent("what is the weather in Pune")
    assert w2 is not None and w2.intent == "CHECK_WEATHER"
    w3 = recognize_voice_intent("mausam kaisa hai")
    assert w3 is not None and w3.intent == "CHECK_WEATHER"

    assert extract_weather_city("what is the weather now") is None
    assert extract_weather_city("what is the weather in Pune") == "Pune"

    def fake_fetcher(url: str):
        if "geocoding-api.open-meteo.com" in url:
            return {"results": [{"latitude": 18.52, "longitude": 73.85, "name": "Pune", "country": "India"}]}
        return {
            "current": {
                "temperature_2m": 27.4,
                "apparent_temperature": 28.0,
                "relative_humidity_2m": 52,
                "wind_speed_10m": 11.2,
                "weather_code": 0,
            }
        }

    port = FakePhase9SerialPort()
    dispatcher, _ = _make_3servo_setup(port=port)
    reply = dispatcher.perform_check_weather(
        user_text="what is the weather in Pune",
        fetcher_fn=fake_fetcher,
    )
    assert "Pune, India" in reply
    assert "27.4 degrees Celsius" in reply
    assert "clear sky" in reply
    assert dispatcher.display_controller is not None
    assert dispatcher.display_controller.get_display_status()["fields"]["MODE"] == "WEATHER"

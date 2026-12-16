"""Unit tests for Phase 9 voice intent recognition and 3-servo movement control."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest
import serial

import emma_main
from config.settings import EmmaSettings
from gestures.emma_gestures import (
    VoiceIntent,
    recognize_voice_intent,
    validate_voice_intent,
)
from hardware.display_controller import DisplayController, initialize_display
from hardware.emma_hardware import (
    ArduinoConnectionError,
    ArduinoHardwareError,
    EmmaHardware,
)
from hardware.movement_controller import (
    HEAD_ID,
    LEFT_HAND_ID,
    RIGHT_HAND_ID,
    JointMovementTargets,
    MovementConflictError,
    MovementController,
    build_joint_servo_configs,
    look_left,
    look_right,
    move_left_hand,
    move_right_hand,
    return_to_neutral,
    stop_all_movements,
)
from hardware.sensor_controller import SensorController, initialize_ultrasonic
from hardware.servo_controller import (
    ServoConfig,
    ServoController,
    ServoEmergencyStopError,
    ServoTimeoutError,
    ServoValidationError,
    initialize_servos,
)


class FakePhase9SerialPort:
    """Mock Arduino serial port supporting Phase 7 servos, Phase 8 sensor/OLED, and STOP."""

    def __init__(
        self,
        fail_sensor: bool = False,
        disconnect_on_next_write: bool = False,
        distance_reply: bytes = b"OK:DISTANCE:42.0\n",
    ) -> None:
        self.is_open = True
        self.timeout = 2.0
        self._rx_buffer: List[bytes] = [b"READY:EMMA_ARDUINO_V1\n"]
        self.sent_commands: List[str] = []
        self.servos: Dict[str, Dict[str, Any]] = {}
        self.safe_stopped = False
        self.fail_sensor = fail_sensor
        self.disconnect_on_next_write = disconnect_on_next_write
        self.distance_reply = distance_reply

    @property
    def in_waiting(self) -> int:
        return sum(len(c) for c in self._rx_buffer)

    def reset_input_buffer(self) -> None:
        self._rx_buffer.clear()

    def write(self, data: bytes) -> int:
        if not self.is_open or self.disconnect_on_next_write:
            self.is_open = False
            raise serial.SerialException("USB serial disconnected")

        cmd = data.decode("ascii").strip()
        self.sent_commands.append(cmd)
        upper = cmd.upper()
        parts = upper.split(" ")
        verb = parts[0]

        if verb == "PING":
            self._rx_buffer.append(b"PONG\n")
        elif verb == "STOP":
            self.safe_stopped = True
            for s in self.servos.values():
                s["attached"] = False
            self._rx_buffer.append(b"OK:STOP\n")
        elif verb == "SERVO_INIT" and len(parts) == 6:
            sid = parts[1]
            pin, min_a, max_a, start_a = (int(x) for x in parts[2:])
            self.safe_stopped = False
            self.servos[sid] = {
                "pin": pin,
                "min": min_a,
                "max": max_a,
                "angle": start_a,
                "attached": True,
            }
            self._rx_buffer.append(f"OK:SERVO_INIT:{sid}:{pin}:{start_a}\n".encode("ascii"))
        elif verb == "SERVO_MOVE" and len(parts) == 3:
            sid, angle = parts[1], int(parts[2])
            if self.safe_stopped:
                self._rx_buffer.append(b"ERR:STOPPED\n")
            elif sid not in self.servos:
                self._rx_buffer.append(b"ERR:UNKNOWN_SERVO\n")
            elif angle < self.servos[sid]["min"] or angle > self.servos[sid]["max"]:
                self._rx_buffer.append(b"ERR:ANGLE_OUT_OF_RANGE\n")
            else:
                self.servos[sid]["angle"] = angle
                self._rx_buffer.append(f"OK:SERVO_MOVE:{sid}:{angle}\n".encode("ascii"))
        elif verb == "SERVO_STOP" and len(parts) == 2:
            sid = parts[1]
            if sid in self.servos:
                self.servos[sid]["attached"] = False
                self._rx_buffer.append(f"OK:SERVO_STOP:{sid}\n".encode("ascii"))
            else:
                self._rx_buffer.append(b"ERR:UNKNOWN_SERVO\n")
        elif verb == "ULTRASONIC_INIT" and len(parts) == 3:
            self._rx_buffer.append(f"OK:ULTRASONIC_INIT:{parts[1]}:{parts[2]}\n".encode("ascii"))
        elif verb == "READ_DISTANCE":
            self._rx_buffer.append(b"ERR:SENSOR_TIMEOUT\n" if self.fail_sensor else self.distance_reply)
        elif verb == "I2C_SCAN":
            self._rx_buffer.append(b"OK:I2C_SCAN:0X3C\n")
        elif verb == "DISPLAY_INIT":
            self._rx_buffer.append(f"OK:DISPLAY_INIT:{parts[1]}\n".encode("ascii"))
        elif verb == "DISPLAY_FIELD":
            self._rx_buffer.append(f"OK:DISPLAY_FIELD:{parts[1]}\n".encode("ascii"))
        elif verb == "DISPLAY_FACE" and len(parts) in (2, 3):
            self._rx_buffer.append(f"OK:DISPLAY_FACE:{parts[1]}\n".encode("ascii"))
        elif verb == "DISPLAY_BLINK":
            self._rx_buffer.append(b"OK:DISPLAY_BLINK\n")
        else:
            self._rx_buffer.append(f"ERR:UNKNOWN_CMD:{upper}\n".encode("ascii"))
        return len(data)

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        return self._rx_buffer.pop(0) if self._rx_buffer else b""

    def close(self) -> None:
        self.is_open = False


def _make_3servo_setup(
    port: Optional[FakePhase9SerialPort] = None,
    time_fn: Any = None,
) -> tuple[emma_main.EmmaCommandDispatcher, FakePhase9SerialPort]:
    fake_port = port if port is not None else FakePhase9SerialPort()
    settings = EmmaSettings(
        arduino_port="COM3",
        left_hand_pin=9,
        left_hand_min_angle=50,
        left_hand_max_angle=140,
        left_hand_neutral_angle=85,
        left_hand_active_angle=125,
        right_hand_pin=10,
        right_hand_min_angle=40,
        right_hand_max_angle=130,
        right_hand_neutral_angle=95,
        right_hand_active_angle=60,
        head_pin=11,
        head_min_angle=45,
        head_max_angle=135,
        head_neutral_angle=90,
        head_left_angle=120,
        head_right_angle=60,
        ultrasonic_trig_pin=6,
        ultrasonic_echo_pin=7,
        ultrasonic_obstacle_cm=25.0,
    )
    hw = EmmaHardware(settings=settings, boot_wait=0.0, serial_factory=lambda **kw: fake_port)
    hw.connect()

    kwargs: Dict[str, Any] = {"hardware": hw, "settings": settings, "sleep_fn": lambda _d: None}
    if time_fn is not None:
        kwargs["time_fn"] = time_fn

    servo_ctrl = ServoController(**kwargs)
    configs = build_joint_servo_configs(settings)
    initialize_servos(servo_ctrl, configs)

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
    return dispatcher, fake_port


def test_voice_intent_recognition_all_intents_and_variations() -> None:
    cases = [
        ("Emma, please raise your left hand", "MOVE_LEFT_HAND"),
        ("move left hand", "MOVE_LEFT_HAND"),
        ("wave right arm!", "MOVE_RIGHT_HAND"),
        ("Emma turn your head left", "LOOK_LEFT"),
        ("look to the right", "LOOK_RIGHT"),
        ("return to neutral position", "RETURN_TO_NEUTRAL"),
        ("center yourself", "RETURN_TO_NEUTRAL"),
        ("what is the distance?", "CHECK_DISTANCE"),
        ("check obstacle", "CHECK_DISTANCE"),
        ("check system status", "CHECK_STATUS"),
        ("STOP", "STOP"),
        ("Hey Emma, emergency stop!", "STOP"),
        ("freeze", "STOP"),
    ]
    for phrase, expected in cases:
        intent = recognize_voice_intent(phrase)
        assert intent is not None, f"Expected intent for {phrase!r}"
        assert validate_voice_intent(intent) == expected

    # Normal chat and arbitrary phrases must NOT become hardware intents
    for chat in ("Tell me a story about robots", "What is 5 plus 5?", "Emma, remember this: I like tea"):
        assert recognize_voice_intent(chat) is None

    with pytest.raises(ValueError):
        validate_voice_intent(VoiceIntent(intent="DANCE_WILDLY", raw_text="dance", matched_phrase="dance"))


def test_movement_controller_3_servo_routing_and_return_to_neutral() -> None:
    dispatcher, port = _make_3servo_setup()
    mover = dispatcher.movement_controller
    assert mover is not None

    lh = move_left_hand(mover)
    assert lh["current_angle"] == 125
    assert port.servos[LEFT_HAND_ID]["angle"] == 125

    rh = move_right_hand(mover)
    assert rh["current_angle"] == 60
    assert port.servos[RIGHT_HAND_ID]["angle"] == 60

    hl = look_left(mover)
    assert hl["current_angle"] == 120
    assert port.servos[HEAD_ID]["angle"] == 120

    hr = look_right(mover)
    assert hr["current_angle"] == 60
    assert port.servos[HEAD_ID]["angle"] == 60

    neutral_res = return_to_neutral(mover)
    assert neutral_res[LEFT_HAND_ID]["current_angle"] == 85
    assert neutral_res[RIGHT_HAND_ID]["current_angle"] == 95
    assert neutral_res[HEAD_ID]["current_angle"] == 90

    # Reject invalid angles beyond joint limits
    with pytest.raises(ServoValidationError):
        mover.move_left_hand(angle=175)

    assert stop_all_movements(mover) == "OK:STOP"
    assert port.safe_stopped is True
    with pytest.raises(ServoEmergencyStopError):
        mover.move_left_hand()


def test_stop_bypasses_ai_and_prevents_simultaneous_conflict() -> None:
    dispatcher, port = _make_3servo_setup()
    mover = dispatcher.movement_controller
    assert mover is not None

    # STOP handled directly by dispatcher without needing AI
    reply = dispatcher.handle_user_input("Emergency stop!")
    assert reply is not None and "Emergency stop activated" in reply
    assert port.safe_stopped is True

    # Simulate an active movement lock -> simultaneous second movement rejected
    assert mover._move_lock.acquire(blocking=False) is True
    try:
        with pytest.raises(MovementConflictError):
            mover.look_left()
    finally:
        mover._move_lock.release()


def test_arduino_disconnection_and_movement_timeout() -> None:
    # 1. Disconnection stops movement commands and reports error
    dispatcher, port = _make_3servo_setup()
    port.disconnect_on_next_write = True
    reply = dispatcher.handle_user_input("turn head left")
    assert reply is not None and "disconnected" in reply.lower()
    assert dispatcher.hardware is not None and dispatcher.hardware.is_connected is False

    mover = dispatcher.movement_controller
    assert mover is not None
    with pytest.raises(ArduinoConnectionError):
        mover.look_right()

    # 2. Movement timeout raises ServoTimeoutError
    ticks = iter([0.0, 0.1, 9.9])
    dispatcher_t, _ = _make_3servo_setup(time_fn=lambda: next(ticks))
    assert dispatcher_t.movement_controller is not None
    with pytest.raises(ServoTimeoutError):
        dispatcher_t.movement_controller.move_left_hand(timeout_seconds=1.0)


def test_invalid_sensor_reading_is_never_treated_as_clear() -> None:
    port = FakePhase9SerialPort(fail_sensor=True)
    dispatcher, _ = _make_3servo_setup(port=port)

    reply = dispatcher.handle_user_input("check distance")
    assert reply is not None
    assert "cannot confirm the area is clear" in reply.lower()


def test_startup_never_enables_or_moves_servos_automatically() -> None:
    settings = EmmaSettings(left_hand_pin=9, right_hand_pin=10, head_pin=11)
    dispatcher = emma_main.setup_hardware_dispatcher(settings=settings, enable_hardware=False)
    assert dispatcher.hardware is None
    assert dispatcher.movement_controller is None


def test_wave_hello_intent_and_execution() -> None:
    for phrase in ("say hello", "Emma please wave hello", "wave your hand", "greet me"):
        intent = recognize_voice_intent(phrase)
        assert intent is not None, f"Expected WAVE_HELLO for {phrase!r}"
        assert validate_voice_intent(intent) == "WAVE_HELLO"

    # Normal conversational greeting still goes to EmmaBrain
    assert recognize_voice_intent("Hello Emma") is None

    dispatcher, port = _make_3servo_setup()
    reply = dispatcher.handle_user_input("wave hello")
    assert reply is not None and "hello" in reply.lower()
    assert dispatcher.emotion.current_emotion == "happy"
    # Left hand moved to active angle (125) and returned to neutral (85)
    assert any(cmd == "SERVO_MOVE LEFT_HAND 125" for cmd in port.sent_commands)
    assert port.servos["LEFT_HAND"]["angle"] == 85
    assert any(cmd == "DISPLAY_FIELD MODE WAVE_HELLO" for cmd in port.sent_commands)


def test_spec_intents_and_critical_proximity_blocking() -> None:
    port = FakePhase9SerialPort(distance_reply=b"OK:DISTANCE:6.5\n")
    dispatcher, _ = _make_3servo_setup(port=port)

    # New spec voice intents: LOOK_STRAIGHT, WAVE_BOTH_HANDS, CHECK_DISTANCE alias
    straight_reply = dispatcher.handle_user_input("look straight")
    assert straight_reply is not None and "straight" in straight_reply.lower()
    assert port.servos["HEAD"]["angle"] == 90

    both_reply = dispatcher.handle_user_input("wave both hands")
    assert both_reply is not None and "both hands" in both_reply.lower()
    assert any(cmd == "SERVO_MOVE LEFT_HAND 125" for cmd in port.sent_commands)
    assert any(cmd == "SERVO_MOVE RIGHT_HAND 60" for cmd in port.sent_commands)

    # Critical proximity (< 10 cm) blocks subsequent movement commands
    dist_reply = dispatcher.handle_user_input("What is in front of you?")
    assert dist_reply is not None and "critical proximity" in dist_reply.lower()
    cmd_count_before_block = len(port.sent_commands)
    blocked_reply = dispatcher.handle_user_input("move left hand")
    assert blocked_reply is not None and "blocked" in blocked_reply.lower()
    assert all(not cmd.startswith("SERVO_MOVE") for cmd in port.sent_commands[cmd_count_before_block:])

    # STOP still works during obstacle block
    stop_reply = dispatcher.handle_user_input("stop")
    assert stop_reply is not None and "emergency stop" in stop_reply.lower()

    # Valid clear reading >= 10 cm clears obstacle block
    port2 = FakePhase9SerialPort(distance_reply=b"OK:DISTANCE:6.5\n")
    dispatcher2, _ = _make_3servo_setup(port=port2)
    dispatcher2.handle_user_input("check distance")
    port2.distance_reply = b"OK:DISTANCE:35.0\n"
    clear_reply = dispatcher2.handle_user_input("check distance")
    assert clear_reply is not None and "35.0" in clear_reply
    moved = dispatcher2.handle_user_input("move left hand")
    assert moved is not None and "125 degrees" in moved


def test_continuous_360_servo_detaches_on_idle_and_waves_with_timed_pulses() -> None:
    port = FakePhase9SerialPort()
    settings = EmmaSettings(
        arduino_port="COM3",
        head_pin=9,
        head_min_angle=70,
        head_max_angle=110,
        head_neutral_angle=90,
        head_left_angle=110,
        head_right_angle=70,
        head_continuous=False,
        left_hand_pin=10,
        left_hand_min_angle=60,
        left_hand_max_angle=120,
        left_hand_neutral_angle=90,
        left_hand_active_angle=120,
        left_hand_continuous=True,
        left_hand_pulse_seconds=0.12,
        right_hand_pin=11,
        right_hand_min_angle=60,
        right_hand_max_angle=120,
        right_hand_neutral_angle=90,
        right_hand_active_angle=60,
        right_hand_continuous=True,
        right_hand_pulse_seconds=0.25,
    )
    hw = EmmaHardware(settings=settings, boot_wait=0.0, serial_factory=lambda **kw: port)
    hw.connect()

    servo_ctrl = ServoController(hardware=hw, settings=settings, sleep_fn=lambda _d: None)
    initialize_servos(servo_ctrl, build_joint_servo_configs(settings))

    # 360-deg hands detach immediately after init so they stay still; 180-deg head stays attached at 90
    assert port.servos["LEFT_HAND"]["attached"] is False
    assert port.servos["RIGHT_HAND"]["attached"] is False
    assert port.servos["HEAD"]["attached"] is True

    mover = MovementController(servo_controller=servo_ctrl, settings=settings)
    mover.wave_hello()  # continuous 360-deg defaults to 1 wave cycle (2 pulses), not continuous spinning
    init_left_pulses = [c for c in port.sent_commands if c.startswith("SERVO_INIT LEFT_HAND")]
    # 1 initial init + 1 active pulse + 1 reverse pulse = 3 total SERVO_INIT calls
    assert len(init_left_pulses) == 3
    assert port.servos["LEFT_HAND"]["attached"] is False
    assert "SERVO_STOP LEFT_HAND" in port.sent_commands
    assert any(cmd.startswith("SERVO_INIT LEFT_HAND 10 60 120 120") for cmd in port.sent_commands)
    assert any(cmd.startswith("SERVO_INIT LEFT_HAND 10 60 120 60") for cmd in port.sent_commands)

    # Pulse detach retries if a single SERVO_STOP glitch happens so 360 servo cannot stay spinning
    orig_send = servo_ctrl.hardware.send_command
    glitch_state = {"count": 0}

    def flaky_stop(cmd: str) -> str:
        if cmd == "SERVO_STOP RIGHT_HAND" and glitch_state["count"] == 0:
            glitch_state["count"] += 1
            raise ArduinoHardwareError("transient serial glitch")
        return orig_send(cmd)

    servo_ctrl.hardware.send_command = flaky_stop  # type: ignore[method-assign]
    try:
        mover.move_right_hand()
        assert port.servos["RIGHT_HAND"]["attached"] is False
        assert glitch_state["count"] == 1
    finally:
        servo_ctrl.hardware.send_command = orig_send  # type: ignore[method-assign]

    # Emergency STOP still blocks subsequent continuous pulses
    mover.stop_all_movements()
    with pytest.raises(ServoEmergencyStopError):
        mover.move_right_hand()


def test_hinglish_voice_intents_match_allowed_movements() -> None:
    assert recognize_voice_intent("left Hath ke upar karo").intent == "MOVE_LEFT_HAND"
    assert recognize_voice_intent("right haath upar karo").intent == "MOVE_RIGHT_HAND"
    assert recognize_voice_intent("left dekho").intent == "LOOK_LEFT"
    assert recognize_voice_intent("right dekho").intent == "LOOK_RIGHT"
    assert recognize_voice_intent("seedha dekho").intent == "LOOK_STRAIGHT"
    assert recognize_voice_intent("dono hath hilao").intent == "WAVE_BOTH_HANDS"
    assert recognize_voice_intent("hath hilao").intent == "WAVE_HELLO"
    assert recognize_voice_intent("ruko").intent == "STOP"
    # Natural word-order / STT variations
    assert recognize_voice_intent("wave hand both").intent == "WAVE_BOTH_HANDS"
    assert recognize_voice_intent("wave handle both").intent == "WAVE_BOTH_HANDS"
    assert recognize_voice_intent("wave left").intent == "MOVE_LEFT_HAND"
    assert recognize_voice_intent("wave right").intent == "MOVE_RIGHT_HAND"
    assert recognize_voice_intent("look center").intent == "LOOK_STRAIGHT"
    assert recognize_voice_intent("Sun head left").intent == "LOOK_LEFT"
    assert recognize_voice_intent("sun head right").intent == "LOOK_RIGHT"
    # Normal Hindi conversation must NOT trigger hardware movements
    assert recognize_voice_intent("Aap kaise ho EMMA") is None


def test_servo_init_retries_transient_timeout_and_allows_reinit() -> None:
    port = FakePhase9SerialPort()
    settings = EmmaSettings(
        arduino_port="COM3",
        head_pin=9,
        head_min_angle=70,
        head_max_angle=110,
        head_neutral_angle=90,
        left_hand_pin=10,
        left_hand_min_angle=60,
        left_hand_max_angle=120,
        left_hand_neutral_angle=90,
        left_hand_continuous=True,
    )
    hw = EmmaHardware(settings=settings, boot_wait=0.0, serial_factory=lambda **kw: port)
    hw.connect()
    servo_ctrl = ServoController(hardware=hw, settings=settings, sleep_fn=lambda _d: None)

    orig_send = hw.send_command
    attempts = {"head": 0}

    def flaky_init(cmd: str) -> str:
        if cmd.startswith("SERVO_INIT HEAD") and attempts["head"] == 0:
            attempts["head"] += 1
            raise ArduinoHardwareError("transient init timeout")
        return orig_send(cmd)

    hw.send_command = flaky_init  # type: ignore[method-assign]
    try:
        status = servo_ctrl.initialize_servos(build_joint_servo_configs(settings), partial_ok=True)
        assert "HEAD" in status["servos"]
        assert "LEFT_HAND" in status["servos"]
        assert attempts["head"] == 1
    finally:
        hw.send_command = orig_send  # type: ignore[method-assign]

    mover = MovementController(servo_controller=servo_ctrl, settings=settings)
    dispatcher = emma_main.EmmaCommandDispatcher(
        hardware=hw,
        servo_controller=servo_ctrl,
        movement_controller=mover,
    )
    dispatcher.emergency_stop()
    reply = dispatcher.handle_user_input("initialize servos")
    assert reply is not None and "Initialized servos:" in reply
    assert servo_ctrl.emergency_stopped is False


def test_wave_left_and_right_hand_on_360_servos_run_full_wave_cycle() -> None:
    port = FakePhase9SerialPort()
    settings = EmmaSettings(
        arduino_port="COM3",
        left_hand_pin=10,
        left_hand_min_angle=60,
        left_hand_max_angle=120,
        left_hand_neutral_angle=90,
        left_hand_active_angle=120,
        left_hand_continuous=True,
        left_hand_pulse_seconds=0.05,
        right_hand_pin=11,
        right_hand_min_angle=60,
        right_hand_max_angle=120,
        right_hand_neutral_angle=90,
        right_hand_active_angle=60,
        right_hand_continuous=True,
        right_hand_pulse_seconds=0.05,
    )
    hw = EmmaHardware(settings=settings, boot_wait=0.0, serial_factory=lambda **kw: port)
    hw.connect()
    servo_ctrl = ServoController(hardware=hw, settings=settings, sleep_fn=lambda _d: None)
    initialize_servos(servo_ctrl, build_joint_servo_configs(settings))
    mover = MovementController(servo_controller=servo_ctrl, settings=settings)
    dispatcher = emma_main.EmmaCommandDispatcher(
        hardware=hw,
        servo_controller=servo_ctrl,
        movement_controller=mover,
    )

    port.sent_commands.clear()
    left_wave_reply = dispatcher.handle_user_input("wave left hand")
    assert left_wave_reply == "Waved left hand!"
    assert "SERVO_INIT LEFT_HAND 10 60 120 120" in port.sent_commands
    assert "SERVO_INIT LEFT_HAND 10 60 120 60" in port.sent_commands

    port.sent_commands.clear()
    right_wave_reply = dispatcher.handle_user_input("wave hand right")
    assert right_wave_reply == "Waved right hand!"
    assert "SERVO_INIT RIGHT_HAND 11 60 120 60" in port.sent_commands
    assert "SERVO_INIT RIGHT_HAND 11 60 120 120" in port.sent_commands

    port.sent_commands.clear()
    move_reply = dispatcher.handle_user_input("move left hand")
    assert move_reply == "Moved left hand to 120 degrees."
    assert "SERVO_INIT LEFT_HAND 10 60 120 120" in port.sent_commands
    assert "SERVO_INIT LEFT_HAND 10 60 120 60" not in port.sent_commands

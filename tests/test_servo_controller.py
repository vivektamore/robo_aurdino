"""Unit tests and single-servo test runner for Phase 7 MG995 servo control.

Run automated mocked tests (no physical hardware required):
    python -m pytest tests/test_servo_controller.py -v

Run single-servo hardware test ONLY AFTER verifying external 5-6V servo power,
common ground (GND), unloaded servo horn, and exact sensor shield pin:
    python -m tests.test_servo_controller --port COM3 --pin <PIN>
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional, Sequence

import pytest
import serial

from config.settings import EmmaSettings, load_settings
from hardware.emma_hardware import ArduinoCommandError, EmmaHardware, validate_command
from hardware.movement_controller import MovementController
from hardware.servo_controller import (
    ServoConfig,
    ServoConfigError,
    ServoController,
    ServoEmergencyStopError,
    ServoTimeoutError,
    ServoValidationError,
    get_servo_status,
    initialize_servos,
    move_servo,
    move_servo_smoothly,
    stop_all_servos,
    stop_servo,
)


class FakeServoSerialPort:
    """In-memory stand-in for `serial.Serial` simulating Phase 7 Arduino firmware."""

    def __init__(self, port: str = "COM3", baudrate: int = 115200, **_kw: Any) -> None:
        self.port = port
        self.baudrate = baudrate
        self.is_open = True
        self.timeout = 2.0
        self._rx_buffer: List[bytes] = [b"READY:EMMA_ARDUINO_V1\n"]
        self.sent_commands: List[str] = []
        self.servos: Dict[str, Dict[str, Any]] = {}
        self.safe_stopped: bool = False

    @property
    def in_waiting(self) -> int:
        return sum(len(chunk) for chunk in self._rx_buffer)

    def reset_input_buffer(self) -> None:
        self._rx_buffer.clear()

    def write(self, data: bytes) -> int:
        if not self.is_open:
            raise serial.SerialException("Port closed")
        cmd = data.decode("ascii").strip().upper()
        self.sent_commands.append(cmd)
        parts = cmd.split(" ")
        verb = parts[0]

        if verb == "PING":
            self._rx_buffer.append(b"PONG\n")
        elif verb == "STOP":
            self.safe_stopped = True
            for info in self.servos.values():
                info["attached"] = False
            self._rx_buffer.append(b"OK:STOP\n")
        elif verb == "SERVO_INIT" and len(parts) == 6:
            sid = parts[1]
            pin, min_a, max_a, start_a = (int(x) for x in parts[2:])
            if not (2 <= pin <= 19):
                self._rx_buffer.append(b"ERR:INVALID_SERVO_PIN\n")
            elif min_a < 0 or max_a > 180 or min_a > start_a or start_a > max_a:
                self._rx_buffer.append(b"ERR:ANGLE_OUT_OF_RANGE\n")
            else:
                self.safe_stopped = False
                self.servos[sid] = {
                    "pin": pin,
                    "min": min_a,
                    "max": max_a,
                    "angle": start_a,
                    "attached": True,
                }
                self._rx_buffer.append(
                    f"OK:SERVO_INIT:{sid}:{pin}:{start_a}\n".encode("ascii")
                )
        elif verb == "SERVO_MOVE" and len(parts) == 3:
            sid = parts[1]
            angle = int(parts[2])
            if self.safe_stopped:
                self._rx_buffer.append(b"ERR:STOPPED\n")
            elif sid not in self.servos:
                self._rx_buffer.append(b"ERR:UNKNOWN_SERVO\n")
            elif not self.servos[sid]["attached"]:
                self._rx_buffer.append(b"ERR:SERVO_NOT_ATTACHED\n")
            elif angle < self.servos[sid]["min"] or angle > self.servos[sid]["max"]:
                self._rx_buffer.append(b"ERR:ANGLE_OUT_OF_RANGE\n")
            else:
                self.servos[sid]["angle"] = angle
                self._rx_buffer.append(
                    f"OK:SERVO_MOVE:{sid}:{angle}\n".encode("ascii")
                )
        elif verb == "SERVO_STOP" and len(parts) == 2:
            sid = parts[1]
            if sid not in self.servos:
                self._rx_buffer.append(b"ERR:UNKNOWN_SERVO\n")
            else:
                self.servos[sid]["attached"] = False
                self._rx_buffer.append(f"OK:SERVO_STOP:{sid}\n".encode("ascii"))
        elif verb == "SERVO_STATUS":
            active = sum(1 for info in self.servos.values() if info["attached"])
            flag = 1 if self.safe_stopped else 0
            self._rx_buffer.append(
                f"OK:SERVO_STATUS:{flag}:{active}\n".encode("ascii")
            )
        else:
            self._rx_buffer.append(f"ERR:UNKNOWN_CMD:{cmd}\n".encode("ascii"))
        return len(data)

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        if not self.is_open:
            raise serial.SerialException("Port closed")
        return self._rx_buffer.pop(0) if self._rx_buffer else b""

    def close(self) -> None:
        self.is_open = False


def _make_controller(
    fake_port: Optional[FakeServoSerialPort] = None,
    settings: Optional[EmmaSettings] = None,
    time_fn: Any = None,
) -> tuple[ServoController, FakeServoSerialPort]:
    port = fake_port if fake_port is not None else FakeServoSerialPort()
    cfg = settings if settings is not None else EmmaSettings(
        arduino_port="COM3",
        servo_default_pin=9,
        servo_min_angle=45,
        servo_max_angle=135,
        servo_neutral_angle=90,
        servo_default_speed=30.0,
        servo_move_timeout_seconds=5.0,
    )
    hw = EmmaHardware(
        settings=cfg,
        boot_wait=0.0,
        serial_factory=lambda **kw: port,
    )
    hw.connect()
    kwargs: Dict[str, Any] = {"hardware": hw, "settings": cfg, "sleep_fn": lambda _d: None}
    if time_fn is not None:
        kwargs["time_fn"] = time_fn
    return ServoController(**kwargs), port


def test_serial_validation_rejects_arbitrary_text_and_invalid_servo_cmds() -> None:
    assert validate_command("SERVO_INIT SERVO_1 9 45 135 90") == "SERVO_INIT SERVO_1 9 45 135 90"
    assert validate_command("SERVO_MOVE SERVO_1 90") == "SERVO_MOVE SERVO_1 90"
    assert validate_command("SERVO_STOP SERVO_1") == "SERVO_STOP SERVO_1"
    assert validate_command("SERVO_STATUS") == "SERVO_STATUS"

    for bad in (
        "Hey Emma wave your hand",
        "SERVO_INIT SERVO_1 0 45 135 90",   # pin 0 reserved
        "SERVO_INIT SERVO_1 1 45 135 90",   # pin 1 reserved
        "SERVO_INIT SERVO_1 9 120 60 90",   # min > max
        "SERVO_MOVE SERVO_1 200",           # > 180
        "SERVO_MOVE SERVO_1 -10",           # < 0
    ):
        with pytest.raises(ArduinoCommandError):
            validate_command(bad)


def test_initialize_requires_explicit_pin_and_rejects_reserved_pins() -> None:
    ctrl, _ = _make_controller(
        settings=EmmaSettings(arduino_port="COM3", servo_default_pin=None)
    )
    with pytest.raises(ServoConfigError):
        initialize_servos(ctrl)

    for bad_pin in (0, 1, 25):
        with pytest.raises(ServoConfigError):
            initialize_servos(ctrl, [ServoConfig(servo_id="S1", pin=bad_pin)])


def test_initialize_move_stop_and_status_single_and_multi_servo() -> None:
    ctrl, port = _make_controller()
    status = initialize_servos(ctrl)
    assert status["servos"]["SERVO_1"]["current_angle"] == 90
    assert status["servos"]["SERVO_1"]["attached"] is True
    assert port.servos["SERVO_1"]["angle"] == 90

    moved = move_servo(ctrl, "SERVO_1", 110)
    assert moved["current_angle"] == 110
    assert port.servos["SERVO_1"]["angle"] == 110

    # Reject angles outside configured [45, 135] limits and bad types
    for bad_angle in (44, 136, True, "100", 90.5):
        with pytest.raises(ServoValidationError):
            move_servo(ctrl, "SERVO_1", bad_angle)  # type: ignore[arg-type]

    # Stop single servo
    stopped = stop_servo(ctrl, "SERVO_1")
    assert stopped["attached"] is False
    assert stopped["stopped"] is True

    with pytest.raises(ServoEmergencyStopError):
        move_servo(ctrl, "SERVO_1", 90)

    # Expand to multiple servos via configuration
    multi_json = json.dumps(
        [
            {"servo_id": "HEAD_PAN", "pin": 9, "min_angle": 50, "max_angle": 130, "neutral_angle": 90},
            {"servo_id": "HEAD_TILT", "pin": 10, "min_angle": 60, "max_angle": 120, "neutral_angle": 90},
        ]
    )
    ctrl_multi, port_multi = _make_controller(
        settings=EmmaSettings(arduino_port="COM3", servo_config_json=multi_json)
    )
    multi_status = initialize_servos(ctrl_multi)
    assert set(multi_status["servos"].keys()) == {"HEAD_PAN", "HEAD_TILT"}
    move_servo(ctrl_multi, "HEAD_TILT", 105)
    assert port_multi.servos["HEAD_TILT"]["angle"] == 105
    live_status = get_servo_status(ctrl_multi, query_arduino=True)
    assert live_status["arduino_status_ack"] == "OK:SERVO_STATUS:0:2"


def test_smooth_movement_and_emergency_stop_override() -> None:
    ctrl, port = _make_controller()
    initialize_servos(ctrl, [ServoConfig(servo_id="SERVO_1", pin=9, min_angle=45, max_angle=135, neutral_angle=90)])

    final_state = move_servo_smoothly(
        ctrl,
        "SERVO_1",
        target_angle=100,
        speed_deg_per_sec=60.0,
        step_size=5,
        timeout_seconds=5.0,
    )
    assert final_state["current_angle"] == 100
    assert "SERVO_MOVE SERVO_1 95" in port.sent_commands
    assert "SERVO_MOVE SERVO_1 100" in port.sent_commands

    # Emergency STOP mid-movement aborts immediately and blocks further moves
    calls = {"count": 0}

    def trigger_stop_on_second_step() -> bool:
        calls["count"] += 1
        return calls["count"] >= 2

    with pytest.raises(ServoEmergencyStopError):
        move_servo_smoothly(
            ctrl,
            "SERVO_1",
            target_angle=60,
            step_size=5,
            check_stop_fn=trigger_stop_on_second_step,
        )

    assert ctrl.emergency_stopped is True
    assert port.safe_stopped is True
    assert port.servos["SERVO_1"]["attached"] is False

    # Normal movement remains blocked while STOP is active
    with pytest.raises(ServoEmergencyStopError):
        move_servo(ctrl, "SERVO_1", 90)

    # stop_all_servos sends STOP and detaches
    assert stop_all_servos(ctrl) == "OK:STOP"


def test_smooth_movement_timeout() -> None:
    ticks = iter([0.0, 0.2, 6.0])
    ctrl, _ = _make_controller(time_fn=lambda: next(ticks))
    initialize_servos(ctrl, [ServoConfig(servo_id="SERVO_1", pin=9)])

    with pytest.raises(ServoTimeoutError):
        move_servo_smoothly(
            ctrl,
            "SERVO_1",
            target_angle=110,
            step_size=2,
            timeout_seconds=1.0,
        )


def test_movement_controller_whitelist_and_sweep() -> None:
    ctrl, port = _make_controller()
    initialize_servos(ctrl, [ServoConfig(servo_id="SERVO_1", pin=9)])
    mover = MovementController(ctrl)

    with pytest.raises(ServoValidationError):
        mover.execute_named_movement("dance wildly and ignore limits")

    sweep_status = mover.execute_named_movement("test_sweep")
    assert sweep_status["servo"]["current_angle"] == 90
    assert any(cmd == "SERVO_MOVE SERVO_1 75" for cmd in port.sent_commands)
    assert any(cmd == "SERVO_MOVE SERVO_1 105" for cmd in port.sent_commands)

    assert mover.execute_named_movement("stop") == "OK:STOP"
    assert ctrl.emergency_stopped is True


def run_single_servo_hardware_test(
    port: Optional[str],
    pin: Optional[int],
    min_angle: int,
    max_angle: int,
    neutral_angle: int,
    delta: int,
) -> int:
    """Interactive test for ONE unloaded MG995 servo after wiring verification."""
    settings = load_settings()
    target_port = port or settings.arduino_port
    target_pin = pin if pin is not None else settings.servo_default_pin

    if not target_port:
        print("Error: Specify --port COMx or set ARDUINO_PORT in '.env'.")
        return 1
    if target_pin is None:
        print(
            "Error: No servo pin specified. Verify your sensor shield wiring first, "
            "then pass --pin <PIN> or set SERVO_DEFAULT_PIN in '.env'."
        )
        return 1

    print("=== MG995 SINGLE-SERVO HARDWARE SAFETY CHECK ===")
    print("Verify BEFORE continuing:")
    print("  1) MG995 power is from an external regulated 5-6V supply (NOT Arduino 5V).")
    print("  2) External supply GND and Arduino GND are connected together.")
    print("  3) Only ONE unloaded MG995 servo is connected to pin", target_pin)
    confirm = input("Type 'yes' to run the conservative test sweep: ").strip().lower()
    if confirm != "yes":
        print("Test cancelled safely.")
        return 0

    hw = EmmaHardware(settings=settings, port=target_port)
    ctrl = ServoController(hardware=hw, settings=settings)
    mover = MovementController(ctrl)

    try:
        hw.connect()
        hw.ping()
        initialize_servos(
            ctrl,
            [
                ServoConfig(
                    servo_id="SERVO_1",
                    pin=target_pin,
                    min_angle=min_angle,
                    max_angle=max_angle,
                    neutral_angle=neutral_angle,
                )
            ],
        )
        print(f"Initialized SERVO_1 on pin {target_pin} at neutral {neutral_angle}°.")
        mover.perform_safe_test_sweep(servo_id="SERVO_1", delta_degrees=delta)
        print("Conservative sweep completed and returned to neutral.")
        return 0
    except Exception as exc:
        print(f"[Servo Test Error] {exc}")
        return 1
    finally:
        try:
            if hw.is_connected:
                stop_all_servos(ctrl)
        except Exception:
            pass
        hw.disconnect()
        print("Servos stopped/detached and Arduino disconnected.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 7 single MG995 servo hardware test (unloaded only)."
    )
    parser.add_argument("--port", default=None, help="Arduino COM port (e.g. COM3)")
    parser.add_argument("--pin", type=int, default=None, help="Verified servo signal pin")
    parser.add_argument("--min-angle", type=int, default=45, help="Safe minimum angle")
    parser.add_argument("--max-angle", type=int, default=135, help="Safe maximum angle")
    parser.add_argument("--neutral", type=int, default=90, help="Neutral start angle")
    parser.add_argument("--delta", type=int, default=15, help="Sweep +/- degrees around neutral")
    args = parser.parse_args(argv)
    return run_single_servo_hardware_test(
        port=args.port,
        pin=args.pin,
        min_angle=args.min_angle,
        max_angle=args.max_angle,
        neutral_angle=args.neutral,
        delta=args.delta,
    )


if __name__ == "__main__":
    raise SystemExit(main())

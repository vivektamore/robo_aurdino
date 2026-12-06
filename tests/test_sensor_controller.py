"""Unit tests and standalone test runner for Phase 8 HC-SR04 ultrasonic sensor.

Run automated mocked tests (no physical hardware required):
    python -m pytest tests/test_sensor_controller.py -v

Run independent HC-SR04 hardware test ONLY AFTER verifying TRIG/ECHO pins:
    python -m tests.test_sensor_controller --port COM3 --trig <TRIG_PIN> --echo <ECHO_PIN>
"""

from __future__ import annotations

import argparse
import time
from typing import Any, List, Optional, Sequence

import pytest
import serial

from config.settings import EmmaSettings, load_settings
from hardware.emma_hardware import ArduinoCommandError, EmmaHardware, validate_command
from hardware.sensor_controller import (
    SensorConfigError,
    SensorController,
    SensorNotInitializedError,
    SensorReadError,
    SensorTimeoutError,
    classify_distance,
    get_sensor_status,
    initialize_ultrasonic,
    is_obstacle_detected,
    read_distance,
)


class FakeUltrasonicSerialPort:
    """In-memory stand-in simulating Phase 8 HC-SR04 + STOP Arduino commands."""

    def __init__(self, responses: Optional[List[bytes]] = None) -> None:
        self.is_open = True
        self.timeout = 2.0
        self._rx_buffer: List[bytes] = [b"READY:EMMA_ARDUINO_V1\n"]
        self.custom_responses: List[bytes] = list(responses or [])
        self.sent_commands: List[str] = []
        self.initialized = False
        self.trig_pin = -1
        self.echo_pin = -1

    @property
    def in_waiting(self) -> int:
        return sum(len(chunk) for chunk in self._rx_buffer)

    def reset_input_buffer(self) -> None:
        self._rx_buffer.clear()

    def write(self, data: bytes) -> int:
        if not self.is_open:
            raise serial.SerialException("Port closed")
        cmd = data.decode("ascii").strip()
        self.sent_commands.append(cmd)
        upper = cmd.upper()

        if self.custom_responses:
            self._rx_buffer.append(self.custom_responses.pop(0))
            return len(data)

        if upper.startswith("ULTRASONIC_INIT "):
            parts = upper.split(" ")
            self.trig_pin, self.echo_pin = int(parts[1]), int(parts[2])
            self.initialized = True
            self._rx_buffer.append(
                f"OK:ULTRASONIC_INIT:{self.trig_pin}:{self.echo_pin}\n".encode("ascii")
            )
        elif upper == "READ_DISTANCE":
            if not self.initialized:
                self._rx_buffer.append(b"ERR:ULTRASONIC_NOT_INIT\n")
            else:
                self._rx_buffer.append(b"OK:DISTANCE:18.5\n")
        elif upper == "SENSOR_STATUS":
            flag = 1 if self.initialized else 0
            self._rx_buffer.append(
                f"OK:SENSOR_STATUS:{flag}:{self.trig_pin}:{self.echo_pin}\n".encode("ascii")
            )
        elif upper == "STOP":
            self._rx_buffer.append(b"OK:STOP\n")
        else:
            self._rx_buffer.append(f"ERR:UNKNOWN_CMD:{upper}\n".encode("ascii"))
        return len(data)

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        return self._rx_buffer.pop(0) if self._rx_buffer else b""

    def close(self) -> None:
        self.is_open = False


def _make_sensor_controller(
    fake_port: Optional[FakeUltrasonicSerialPort] = None,
    settings: Optional[EmmaSettings] = None,
) -> tuple[SensorController, FakeUltrasonicSerialPort]:
    port = fake_port if fake_port is not None else FakeUltrasonicSerialPort()
    cfg = settings if settings is not None else EmmaSettings(
        arduino_port="COM3",
        ultrasonic_trig_pin=6,
        ultrasonic_echo_pin=7,
        ultrasonic_obstacle_cm=25.0,
    )
    hw = EmmaHardware(settings=cfg, boot_wait=0.0, serial_factory=lambda **kw: port)
    hw.connect()
    return SensorController(hardware=hw, settings=cfg), port


def test_ultrasonic_command_validation() -> None:
    assert validate_command("ULTRASONIC_INIT 6 7") == "ULTRASONIC_INIT 6 7"
    assert validate_command("read_distance") == "READ_DISTANCE"
    assert validate_command("sensor_status") == "SENSOR_STATUS"

    for bad in (
        "ULTRASONIC_INIT 0 7",   # pin 0 reserved
        "ULTRASONIC_INIT 6 1",   # pin 1 reserved
        "ULTRASONIC_INIT 6 6",   # trig == echo
        "ULTRASONIC_INIT 6",     # missing echo
    ):
        with pytest.raises(ArduinoCommandError):
            validate_command(bad)


def test_ultrasonic_requires_configured_pins() -> None:
    ctrl, _ = _make_sensor_controller(
        settings=EmmaSettings(arduino_port="COM3", ultrasonic_trig_pin=None, ultrasonic_echo_pin=None)
    )
    with pytest.raises(SensorConfigError):
        initialize_ultrasonic(ctrl)

    with pytest.raises(SensorConfigError):
        initialize_ultrasonic(ctrl, trig_pin=6, echo_pin=6)

    with pytest.raises(SensorNotInitializedError):
        read_distance(ctrl)


def test_ultrasonic_init_read_obstacle_and_status() -> None:
    ctrl, port = _make_sensor_controller()
    status = initialize_ultrasonic(ctrl, trig_pin=6, echo_pin=7, obstacle_threshold_cm=25.0)
    assert status["initialized"] is True
    assert status["trig_pin"] == 6
    assert status["echo_pin"] == 7

    distance = read_distance(ctrl)
    assert distance == 18.5
    assert is_obstacle_detected(ctrl, distance_cm=distance) is True
    assert is_obstacle_detected(ctrl, distance_cm=35.0) is False

    live_status = get_sensor_status(ctrl, query_arduino=True)
    assert live_status["arduino_sensor_ack"] == "OK:SENSOR_STATUS:1:6:7"
    assert port.sent_commands[-1] == "SENSOR_STATUS"


def test_ultrasonic_handles_timeout_out_of_range_and_stop_responsiveness() -> None:
    port = FakeUltrasonicSerialPort(
        responses=[
            b"OK:ULTRASONIC_INIT:6:7\n",
            b"ERR:SENSOR_TIMEOUT\n",
            b"ERR:OUT_OF_RANGE\n",
            b"OK:DISTANCE:999.0\n",
            b"OK:STOP\n",
        ]
    )
    ctrl, _ = _make_sensor_controller(fake_port=port)
    initialize_ultrasonic(ctrl, trig_pin=6, echo_pin=7)

    with pytest.raises(SensorTimeoutError):
        read_distance(ctrl)
    assert ctrl.read_distance_safe() is None  # ERR:OUT_OF_RANGE caught safely
    with pytest.raises(SensorReadError):
        read_distance(ctrl)  # 999.0 cm outside [2, 400]

    # Emergency STOP still responds immediately after sensor errors
    assert ctrl.hardware.stop() == "OK:STOP"


def test_classify_distance_bands() -> None:
    assert classify_distance(None)["zone"] == "SENSOR_ERROR"
    assert classify_distance(None)["movement_blocked"] is True
    assert classify_distance(5.0)["zone"] == "CRITICAL"
    assert classify_distance(5.0)["movement_blocked"] is True
    assert classify_distance(15.0)["zone"] == "VERY_CLOSE"
    assert classify_distance(15.0)["movement_blocked"] is False
    assert classify_distance(35.0)["zone"] == "NEARBY"
    assert classify_distance(100.0)["zone"] == "DETECTED"
    assert classify_distance(175.0)["zone"] == "FAR"
    assert classify_distance(250.0)["zone"] == "CLEAR"
    assert classify_distance(250.0)["obstacle_detected"] is False


def run_ultrasonic_hardware_test(
    port: Optional[str],
    trig_pin: Optional[int],
    echo_pin: Optional[int],
    samples: int,
) -> int:
    """Standalone test for HC-SR04 ultrasonic sensor on physical Arduino."""
    settings = load_settings()
    target_port = port or settings.arduino_port
    trig = trig_pin if trig_pin is not None else settings.ultrasonic_trig_pin
    echo = echo_pin if echo_pin is not None else settings.ultrasonic_echo_pin

    if not target_port:
        print("Error: Specify --port COMx or set ARDUINO_PORT in '.env'.")
        return 1
    if trig is None or echo is None:
        print(
            "Error: Specify --trig and --echo pins or set ULTRASONIC_TRIG_PIN / "
            "ULTRASONIC_ECHO_PIN in '.env'."
        )
        return 1

    hw = EmmaHardware(settings=settings, port=target_port)
    sensor = SensorController(hardware=hw, settings=settings)

    try:
        hw.connect()
        hw.ping()
        initialize_ultrasonic(sensor, trig_pin=trig, echo_pin=echo)
        print(f"HC-SR04 initialized on TRIG={trig}, ECHO={echo}. Taking {samples} readings:")
        for idx in range(1, samples + 1):
            dist = sensor.read_distance_safe()
            if dist is None:
                print(f"  [{idx}/{samples}] Sensor timeout / out of range")
            else:
                warn = "OBSTACLE!" if is_obstacle_detected(sensor, dist) else "CLEAR"
                print(f"  [{idx}/{samples}] Distance: {dist:.1f} cm ({warn})")
            time.sleep(0.4)
        return 0
    except Exception as exc:
        print(f"[Ultrasonic Test Error] {exc}")
        return 1
    finally:
        hw.disconnect()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 8 HC-SR04 ultrasonic sensor standalone test."
    )
    parser.add_argument("--port", default=None, help="Arduino COM port (e.g. COM3)")
    parser.add_argument("--trig", type=int, default=None, help="HC-SR04 TRIG digital pin")
    parser.add_argument("--echo", type=int, default=None, help="HC-SR04 ECHO digital pin")
    parser.add_argument("--samples", type=int, default=5, help="Number of readings to take")
    args = parser.parse_args(argv)
    return run_ultrasonic_hardware_test(
        port=args.port,
        trig_pin=args.trig,
        echo_pin=args.echo,
        samples=args.samples,
    )


if __name__ == "__main__":
    raise SystemExit(main())

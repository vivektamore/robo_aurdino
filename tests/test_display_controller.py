"""Unit tests and standalone runner for Phase 8 SSD1306 I2C OLED display.

Run automated mocked tests (no physical hardware required):
    python -m pytest tests/test_display_controller.py -v

Run independent 0.96" I2C SSD1306 OLED hardware test:
    python -m tests.test_display_controller --port COM3 --addr 0x3C
"""

from __future__ import annotations

import argparse
import time
from typing import List, Optional, Sequence

import pytest
import serial

from config.settings import EmmaSettings, load_settings
from hardware.display_controller import (
    DISPLAY_TITLE,
    DisplayController,
    DisplayControllerError,
    DisplayNotInitializedError,
    clear_display,
    get_display_status,
    initialize_display,
    update_display_field,
    update_display_status,
)
from hardware.emma_hardware import ArduinoCommandError, EmmaHardware, validate_command
from hardware.sensor_controller import SensorController, initialize_ultrasonic, read_distance
from hardware.servo_controller import ServoConfig, ServoController, initialize_servos


class FakePhase8SerialPort:
    """In-memory stand-in simulating Phase 7 + Phase 8 Arduino commands."""

    def __init__(self, i2c_scan_reply: bytes = b"OK:I2C_SCAN:0X3C\n") -> None:
        self.is_open = True
        self.timeout = 2.0
        self._rx_buffer: List[bytes] = [b"READY:EMMA_ARDUINO_V1\n"]
        self.sent_commands: List[str] = []
        self.i2c_scan_reply = i2c_scan_reply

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

        if upper == "PING":
            self._rx_buffer.append(b"PONG\n")
        elif upper == "STOP":
            self._rx_buffer.append(b"OK:STOP\n")
        elif upper == "I2C_SCAN":
            self._rx_buffer.append(self.i2c_scan_reply)
        elif upper.startswith("DISPLAY_INIT "):
            addr = upper.split(" ", 1)[1]
            self._rx_buffer.append(f"OK:DISPLAY_INIT:{addr}\n".encode("ascii"))
        elif upper.startswith("DISPLAY_FIELD "):
            key = upper.split(" ", 2)[1]
            self._rx_buffer.append(f"OK:DISPLAY_FIELD:{key}\n".encode("ascii"))
        elif upper.startswith("DISPLAY_FACE "):
            expr = upper.split(" ")[1]
            self._rx_buffer.append(f"OK:DISPLAY_FACE:{expr}\n".encode("ascii"))
        elif upper == "DISPLAY_BLINK":
            self._rx_buffer.append(b"OK:DISPLAY_BLINK\n")
        elif upper == "DISPLAY_CLEAR":
            self._rx_buffer.append(b"OK:DISPLAY_CLEAR\n")
        elif upper.startswith("ULTRASONIC_INIT "):
            parts = upper.split(" ")
            self._rx_buffer.append(
                f"OK:ULTRASONIC_INIT:{parts[1]}:{parts[2]}\n".encode("ascii")
            )
        elif upper == "READ_DISTANCE":
            self._rx_buffer.append(b"OK:DISTANCE:15.2\n")
        elif upper.startswith("SERVO_INIT "):
            parts = upper.split(" ")
            self._rx_buffer.append(
                f"OK:SERVO_INIT:{parts[1]}:{parts[2]}:{parts[5]}\n".encode("ascii")
            )
        else:
            self._rx_buffer.append(f"ERR:UNKNOWN_CMD:{upper}\n".encode("ascii"))
        return len(data)

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        return self._rx_buffer.pop(0) if self._rx_buffer else b""

    def close(self) -> None:
        self.is_open = False


def test_display_command_validation() -> None:
    assert validate_command("i2c_scan") == "I2C_SCAN"
    assert validate_command("display_init 0x3c") == "DISPLAY_INIT 0X3C"
    assert validate_command("display_field conn Online") == "DISPLAY_FIELD CONN Online"
    assert validate_command("display_face happy") == "DISPLAY_FACE HAPPY"
    assert validate_command("display_face thinking left") == "DISPLAY_FACE THINKING LEFT"
    assert validate_command("display_blink") == "DISPLAY_BLINK"
    assert validate_command("DISPLAY_CLEAR") == "DISPLAY_CLEAR"

    for bad in (
        "DISPLAY_INIT 0x99",
        "DISPLAY_FIELD BADKEY Hello",
        "DISPLAY_FIELD CONN " + ("X" * 25),
        "DISPLAY_FACE ANGRY",
        "DISPLAY_FACE HAPPY UP",
    ):
        with pytest.raises(ArduinoCommandError):
            validate_command(bad)


def test_display_differential_updates_only_send_changed_fields() -> None:
    port = FakePhase8SerialPort()
    cfg = EmmaSettings(arduino_port="COM3", oled_i2c_address="0x3C")
    hw = EmmaHardware(settings=cfg, boot_wait=0.0, serial_factory=lambda **kw: port)
    hw.connect()

    display = DisplayController(hardware=hw, settings=cfg)

    with pytest.raises(DisplayNotInitializedError):
        update_display_field(display, "CONN", "ONLINE")

    init_status = initialize_display(display)
    assert init_status["initialized"] is True
    assert init_status["title"] == DISPLAY_TITLE
    assert init_status["i2c_address"] == "0x3C"

    # Send initial state: CONN is already "ONLINE", so only DIST, WARN, SERVO, MODE send
    changed1 = update_display_status(
        display,
        connection_status="ONLINE",
        distance_cm=42.0,
        obstacle_warning=False,
        servo_status="OK 90d",
        operating_mode="ACTIVE",
    )
    assert changed1 == {
        "CONN": False,
        "DIST": True,
        "WARN": False,  # Already "CLEAR" from DISPLAY_INIT
        "SERVO": True,
        "MODE": True,
    }
    sent_after_first = len(port.sent_commands)

    # Repeat identical values -> ZERO new serial commands sent
    changed2 = update_display_status(
        display,
        connection_status="ONLINE",
        distance_cm=42.0,
        obstacle_warning=False,
        servo_status="OK 90d",
        operating_mode="ACTIVE",
    )
    assert all(v is False for v in changed2.values())
    assert len(port.sent_commands) == sent_after_first

    # Change ONLY distance -> ONLY DIST is sent
    changed3 = update_display_status(
        display,
        connection_status="ONLINE",
        distance_cm=19.3,
        obstacle_warning=False,
        servo_status="OK 90d",
        operating_mode="ACTIVE",
    )
    assert changed3["DIST"] is True
    assert port.sent_commands[-1] == "DISPLAY_FIELD DIST 19.3 cm"

    assert clear_display(display) == "OK:DISPLAY_CLEAR"
    assert get_display_status(display)["updates_sent"] == 4


def test_display_auto_discovers_i2c_address_without_assuming() -> None:
    port = FakePhase8SerialPort(i2c_scan_reply=b"OK:I2C_SCAN:0X3D\n")
    cfg = EmmaSettings(arduino_port="COM3", oled_i2c_address=None)
    hw = EmmaHardware(settings=cfg, boot_wait=0.0, serial_factory=lambda **kw: port)
    hw.connect()

    display = DisplayController(hardware=hw, settings=cfg)
    status = initialize_display(display)
    assert status["i2c_address"] == "0x3D"
    assert status["title"] == "EMMA AI"
    assert port.sent_commands == ["I2C_SCAN", "DISPLAY_INIT 0X3D"]

    # Missing I2C device raises clear error instead of guessing 0x3C
    port_none = FakePhase8SerialPort(i2c_scan_reply=b"OK:I2C_SCAN:NONE\n")
    hw_none = EmmaHardware(settings=cfg, boot_wait=0.0, serial_factory=lambda **kw: port_none)
    hw_none.connect()
    display_none = DisplayController(hardware=hw_none, settings=cfg)
    with pytest.raises(DisplayControllerError):
        initialize_display(display_none)


def test_display_rejects_invalid_i2c_address() -> None:
    with pytest.raises(DisplayControllerError):
        DisplayController(i2c_address="0x77")


def test_i2c_scan_parsing_and_error_handling() -> None:
    cfg = EmmaSettings(arduino_port="COM3", oled_i2c_address=None)

    # Single address (0x3C)
    port_single = FakePhase8SerialPort(i2c_scan_reply=b"OK:I2C_SCAN:0X3C\n")
    hw_single = EmmaHardware(settings=cfg, boot_wait=0.0, serial_factory=lambda **kw: port_single)
    hw_single.connect()
    display_single = DisplayController(hardware=hw_single, settings=cfg)
    assert display_single.scan_i2c_addresses() == ["0x3C"]
    assert port_single.sent_commands == ["I2C_SCAN"]
    assert hw_single.ping() is True
    assert hw_single.stop() == "OK:STOP"

    # Multiple addresses -> discover_i2c_address picks first SSD1306 address
    port_multi = FakePhase8SerialPort(i2c_scan_reply=b"OK:I2C_SCAN:0X27,0X3D\n")
    hw_multi = EmmaHardware(settings=cfg, boot_wait=0.0, serial_factory=lambda **kw: port_multi)
    hw_multi.connect()
    display_multi = DisplayController(hardware=hw_multi, settings=cfg)
    assert display_multi.scan_i2c_addresses() == ["0x27", "0x3D"]
    assert display_multi.discover_i2c_address() == "0x3D"

    # Non-OLED I2C device only -> fails cleanly instead of assuming 0x3C/0x3D
    port_other = FakePhase8SerialPort(i2c_scan_reply=b"OK:I2C_SCAN:0X68\n")
    hw_other = EmmaHardware(settings=cfg, boot_wait=0.0, serial_factory=lambda **kw: port_other)
    hw_other.connect()
    display_other = DisplayController(hardware=hw_other, settings=cfg)
    with pytest.raises(DisplayControllerError):
        display_other.discover_i2c_address()

    # No devices found -> returns empty list
    port_none = FakePhase8SerialPort(i2c_scan_reply=b"OK:I2C_SCAN:NONE\n")
    hw_none = EmmaHardware(settings=cfg, boot_wait=0.0, serial_factory=lambda **kw: port_none)
    hw_none.connect()
    assert hw_none.scan_i2c_addresses() == []

    # Simulated older firmware missing I2C_SCAN handler -> raises ArduinoCommandError
    port_stale = FakePhase8SerialPort(i2c_scan_reply=b"ERR:UNKNOWN_CMD:I2C_SCAN\n")
    hw_stale = EmmaHardware(settings=cfg, boot_wait=0.0, serial_factory=lambda **kw: port_stale)
    hw_stale.connect()
    with pytest.raises(ArduinoCommandError, match="ERR:UNKNOWN_CMD:I2C_SCAN"):
        hw_stale.scan_i2c_addresses()

    # Simulated I2C pins (A4/A5) conflict -> raises ArduinoCommandError
    port_conflict = FakePhase8SerialPort(i2c_scan_reply=b"ERR:I2C_PINS_IN_USE\n")
    hw_conflict = EmmaHardware(settings=cfg, boot_wait=0.0, serial_factory=lambda **kw: port_conflict)
    hw_conflict.connect()
    with pytest.raises(ArduinoCommandError, match="ERR:I2C_PINS_IN_USE"):
        hw_conflict.scan_i2c_addresses()

    # Unexpected non-I2C_SCAN reply -> raises ArduinoCommandError
    port_bad = FakePhase8SerialPort(i2c_scan_reply=b"PONG\n")
    hw_bad = EmmaHardware(settings=cfg, boot_wait=0.0, serial_factory=lambda **kw: port_bad)
    hw_bad.connect()
    with pytest.raises(ArduinoCommandError, match="Unexpected I2C_SCAN response"):
        hw_bad.scan_i2c_addresses()


def test_integrated_sensor_servo_and_display_pipeline() -> None:
    port = FakePhase8SerialPort()
    cfg = EmmaSettings(
        arduino_port="COM3",
        servo_default_pin=9,
        ultrasonic_trig_pin=6,
        ultrasonic_echo_pin=7,
        ultrasonic_obstacle_cm=25.0,
        oled_i2c_address="0x3C",
    )
    hw = EmmaHardware(settings=cfg, boot_wait=0.0, serial_factory=lambda **kw: port)
    hw.connect()

    servo_ctrl = ServoController(hardware=hw, settings=cfg, sleep_fn=lambda _d: None)
    sensor_ctrl = SensorController(hardware=hw, settings=cfg)
    display_ctrl = DisplayController(hardware=hw, settings=cfg)

    initialize_display(display_ctrl)
    initialize_servos(servo_ctrl, [ServoConfig(servo_id="SERVO_1", pin=9)])
    initialize_ultrasonic(sensor_ctrl, trig_pin=6, echo_pin=7)

    dist = read_distance(sensor_ctrl)
    assert dist == 15.2  # Within 25.0 cm threshold -> obstacle detected

    changed = display_ctrl.update_status(
        sensor_status=sensor_ctrl.get_sensor_status(),
        servo_controller_status=servo_ctrl.get_servo_status(),
        operating_mode="PATROL",
    )
    assert changed["DIST"] is True
    assert changed["WARN"] is True
    assert changed["SERVO"] is True
    assert changed["MODE"] is True

    state = display_ctrl.get_display_status()
    assert state["fields"]["DIST"] == "15.2 cm"
    assert state["fields"]["WARN"] == "OBSTACLE!"
    assert state["fields"]["SERVO"] == "OK 90d"
    assert state["fields"]["MODE"] == "PATROL"


def run_oled_hardware_test(
    port: Optional[str],
    i2c_address: Optional[str],
    scan_only: bool = False,
) -> int:
    """Standalone test for 0.96-inch I2C OLED on physical Arduino."""
    settings = load_settings()
    target_port = port or settings.arduino_port
    if not target_port:
        print("Error: Specify --port COMx or set ARDUINO_PORT in '.env'.")
        return 1

    hw = EmmaHardware(settings=settings, port=target_port)
    display = DisplayController(hardware=hw, settings=settings, i2c_address=i2c_address)

    try:
        hw.connect()
        hw.ping()
        if scan_only:
            found = display.scan_i2c_addresses()
            print("Detected I2C addresses:", found if found else "NONE")
            return 0

        status = initialize_display(display)
        print(f"OLED initialized at {status['i2c_address']}. Updating status fields...")
        display.update_status(
            connection_status="ONLINE",
            distance_cm=30.0,
            obstacle_warning=False,
            servo_status="READY 90d",
            operating_mode="TEST",
        )
        time.sleep(1.5)
        display.update_status(
            distance_cm=12.0,
            obstacle_warning=True,
            operating_mode="ALERT",
        )
        print("Check the 0.96\" OLED screen for 'EMMA AI ROBOT' and status rows.")
        return 0
    except Exception as exc:
        print(f"[OLED Test Error] {exc}")
        return 1
    finally:
        hw.disconnect()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 8 0.96-inch I2C SSD1306 OLED standalone test."
    )
    parser.add_argument("--port", default=None, help="Arduino COM port (e.g. COM3)")
    parser.add_argument("--addr", default=None, help="I2C address (0x3C or 0x3D; auto-scans if omitted)")
    parser.add_argument("--scan", action="store_true", help="Scan I2C bus and print detected addresses only")
    args = parser.parse_args(argv)
    return run_oled_hardware_test(port=args.port, i2c_address=args.addr, scan_only=args.scan)


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests and standalone verification script for Phase 6 Arduino USB serial.

Run automated mocked tests (no physical Arduino required):
    python -m pytest tests/test_arduino_connection.py -v

Run live hardware test once an Arduino Uno R3 is connected and flashed:
    python -m tests.test_arduino_connection --port COM3
"""

from __future__ import annotations

import argparse
import time
from typing import Any, List, Optional, Sequence

import pytest
import serial

from config.settings import EmmaSettings, load_settings
from hardware import emma_hardware
from hardware.emma_hardware import (
    ArduinoCommandError,
    ArduinoConnectionError,
    ArduinoTimeoutError,
    EmmaHardware,
    connect_arduino,
    disconnect_arduino,
    emergency_stop,
    list_available_ports,
    ping_arduino,
    read_response,
    send_command,
    validate_command,
)


class FakeSerialPort:
    """In-memory stand-in for `serial.Serial` simulating `emma_arduino.ino`."""

    def __init__(
        self,
        port: str = "COM3",
        baudrate: int = 115200,
        timeout: float = 2.0,
        write_timeout: float = 2.0,
        startup_banner: bytes = b"READY:EMMA_ARDUINO_V1\n",
        drop_responses: bool = False,
        fail_on_write: bool = False,
        fail_on_read: bool = False,
        override_reply: Optional[bytes] = None,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.write_timeout = write_timeout
        self.is_open = True
        self._rx_buffer: List[bytes] = [startup_banner] if startup_banner else []
        self.sent_bytes: List[bytes] = []
        self.drop_responses = drop_responses
        self.fail_on_write = fail_on_write
        self.fail_on_read = fail_on_read
        self.override_reply = override_reply
        self.led_on = False

    @property
    def in_waiting(self) -> int:
        return sum(len(chunk) for chunk in self._rx_buffer)

    def reset_input_buffer(self) -> None:
        self._rx_buffer.clear()

    def write(self, data: bytes) -> int:
        if not self.is_open:
            raise serial.SerialException("Port is closed")
        if self.fail_on_write:
            raise serial.SerialException("USB cable disconnected during write")

        self.sent_bytes.append(data)
        if self.drop_responses:
            return len(data)

        if self.override_reply is not None:
            self._rx_buffer.append(self.override_reply)
            return len(data)

        cmd = data.decode("ascii").strip().upper()
        if cmd == "PING":
            self._rx_buffer.append(b"PONG\n")
        elif cmd == "LED_ON":
            self.led_on = True
            self._rx_buffer.append(b"OK:LED_ON\n")
        elif cmd == "LED_OFF":
            self.led_on = False
            self._rx_buffer.append(b"OK:LED_OFF\n")
        elif cmd == "STOP":
            self.led_on = False
            self._rx_buffer.append(b"OK:STOP\n")
        else:
            self._rx_buffer.append(f"ERR:UNKNOWN_CMD:{cmd}\n".encode("ascii"))
        return len(data)

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        if not self.is_open:
            raise serial.SerialException("Port is closed")
        if self.fail_on_read:
            raise serial.SerialException("USB connection lost during read")
        if not self._rx_buffer:
            return b""
        return self._rx_buffer.pop(0)

    def close(self) -> None:
        self.is_open = False


def test_importing_hardware_module_does_not_open_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    called = {"opened": False}

    def fail_if_called(*args: Any, **kwargs: Any) -> None:
        called["opened"] = True
        raise AssertionError("Serial port must not open automatically on import or init")

    monkeypatch.setattr(emma_hardware.serial, "Serial", fail_if_called)
    hw = EmmaHardware(settings=EmmaSettings(arduino_port="COM3"))
    assert hw.is_connected is False
    assert called["opened"] is False


def test_validate_command_protocol() -> None:
    assert validate_command("ping") == "PING"
    assert validate_command("  led_on ") == "LED_ON"
    assert validate_command("LED_OFF") == "LED_OFF"
    assert validate_command("stop") == "STOP"

    for bad in ("", "   ", "SERVO 90", "PING\nLED_ON", "MOVE_ARM"):
        with pytest.raises(ArduinoCommandError):
            validate_command(bad)


def test_connect_ping_led_stop_and_disconnect() -> None:
    fake_port = FakeSerialPort(port="COM4", baudrate=115200)
    conn = connect_arduino(
        port="COM4",
        baud_rate=115200,
        boot_wait=0.0,
        serial_factory=lambda **kw: fake_port,
    )

    assert conn is fake_port
    assert ping_arduino(conn) is True
    assert send_command(conn, "LED_ON") == "OK:LED_ON"
    assert fake_port.led_on is True
    assert send_command(conn, "LED_OFF") == "OK:LED_OFF"
    assert fake_port.led_on is False
    assert emergency_stop(conn) == "OK:STOP"

    disconnect_arduino(conn)
    assert fake_port.is_open is False


def test_late_startup_banner_is_skipped_before_command_reply() -> None:
    fake_port = FakeSerialPort(startup_banner=b"")
    conn = connect_arduino(
        port="COM3",
        baud_rate=115200,
        boot_wait=0.0,
        serial_factory=lambda **kw: fake_port,
    )
    # Simulate READY banner arriving just before PONG
    fake_port._rx_buffer.append(b"READY:EMMA_ARDUINO_V1\n")
    assert ping_arduino(conn) is True


def test_handles_missing_port_timeout_connection_loss_and_arduino_err() -> None:
    # 1. Missing COM port
    with pytest.raises(ArduinoConnectionError):
        connect_arduino(
            port="",
            settings=EmmaSettings(arduino_port=None),
            boot_wait=0.0,
        )

    # 2. Port open failure
    def raise_serial_err(**_kw: Any) -> Any:
        raise serial.SerialException("Access denied or port missing")

    with pytest.raises(ArduinoConnectionError):
        connect_arduino(port="COM99", boot_wait=0.0, serial_factory=raise_serial_err)

    # 3. Timeout when Arduino sends no reply
    silent_port = FakeSerialPort(drop_responses=True)
    conn_silent = connect_arduino(
        port="COM3",
        boot_wait=0.0,
        serial_factory=lambda **kw: silent_port,
    )
    with pytest.raises(ArduinoTimeoutError):
        send_command(conn_silent, "PING")

    # 4. Connection loss mid-read
    lost_port = FakeSerialPort(fail_on_read=True)
    conn_lost = connect_arduino(
        port="COM3",
        boot_wait=0.0,
        serial_factory=lambda **kw: lost_port,
    )
    with pytest.raises(ArduinoConnectionError):
        read_response(conn_lost)

    # 5. Arduino ERR acknowledgement raises ArduinoCommandError
    err_port = FakeSerialPort(override_reply=b"ERR:UNKNOWN_CMD:BAD\n")
    conn_err = connect_arduino(
        port="COM3",
        boot_wait=0.0,
        serial_factory=lambda **kw: err_port,
    )
    with pytest.raises(ArduinoCommandError):
        send_command(conn_err, "PING")


def test_emma_hardware_wrapper_lifecycle() -> None:
    fake_port = FakeSerialPort(port="COM5")
    hw = EmmaHardware(
        settings=EmmaSettings(arduino_port="COM5", arduino_baud_rate=115200),
        boot_wait=0.0,
        serial_factory=lambda **kw: fake_port,
    )

    assert hw.is_connected is False
    hw.connect()
    assert hw.is_connected is True
    assert hw.ping() is True
    assert hw.send_command("LED_ON") == "OK:LED_ON"
    assert hw.stop() == "OK:STOP"
    hw.disconnect()
    assert hw.is_connected is False


def run_live_hardware_test(port: Optional[str] = None, baud_rate: Optional[int] = None) -> int:
    """Standalone interactive check against a physically connected Arduino Uno R3."""
    settings = load_settings()
    target_port = port or settings.arduino_port
    target_baud = baud_rate or settings.arduino_baud_rate

    if not target_port:
        print("No COM port provided and ARDUINO_PORT is not set in '.env'.")
        ports = list_available_ports()
        if ports:
            print("Detected serial ports:")
            for item in ports:
                print(f"  - {item['device']}: {item['description']}")
        else:
            print("No serial COM ports detected on this computer.")
        return 1

    print(f"Connecting to Arduino on {target_port} at {target_baud} baud...")
    hw = EmmaHardware(settings=settings, port=target_port, baud_rate=target_baud)
    try:
        hw.connect()
        print("1) Sending PING...")
        hw.ping()
        print("   Received: PONG")

        print("2) Sending LED_ON...")
        print(f"   Received: {hw.send_command('LED_ON')}")
        time.sleep(1.0)

        print("3) Sending LED_OFF...")
        print(f"   Received: {hw.send_command('LED_OFF')}")
        time.sleep(0.5)

        print("4) Sending STOP...")
        print(f"   Received: {hw.stop()}")
        print("Arduino Phase 6 serial communication test PASSED.")
        return 0
    except Exception as exc:
        print(f"[Arduino Test Error] {exc}")
        return 1
    finally:
        hw.disconnect()
        print("Disconnected from Arduino.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Standalone Phase 6 Arduino Uno R3 USB serial connection test."
    )
    parser.add_argument("--port", default=None, help="Arduino COM port (e.g. COM3)")
    parser.add_argument(
        "--baud",
        type=int,
        default=None,
        help="Serial baud rate (default: 115200)",
    )
    args = parser.parse_args(argv)
    return run_live_hardware_test(port=args.port, baud_rate=args.baud)


if __name__ == "__main__":
    raise SystemExit(main())

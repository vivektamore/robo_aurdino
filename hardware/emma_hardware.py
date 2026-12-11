"""USB serial communication layer between Python and Arduino Uno R3.

Phase 6: Uses `pyserial` for reliable two-way ASCII communication matching the
`115200` baud protocol in `arduino/emma_arduino/emma_arduino.ino`.

Important:
- Importing this module does NOT open any serial port automatically.
- No MG995 servo control or sensor shield pin assignments are implemented here.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional

import serial
from serial.tools import list_ports

from config.settings import EmmaSettings, load_settings

SUPPORTED_COMMANDS = frozenset(
    {
        "PING",
        "LED_ON",
        "LED_OFF",
        "STOP",
        "SERVO_STATUS",
        "ULTRASONIC_INIT",
        "READ_DISTANCE",
        "SENSOR_STATUS",
        "I2C_SCAN",
        "DISPLAY_CLEAR",
        "DISPLAY_BLINK",
    }
)
DISPLAY_FIELD_KEYS = frozenset({"CONN", "DIST", "WARN", "SERVO", "MODE"})
VALID_FACE_EXPRESSIONS = frozenset(
    {
        "NORMAL",
        "HAPPY",
        "CURIOUS",
        "LISTENING",
        "THINKING",
        "ALERT",
        "CONFUSED",
        "SLEEP",
        "HANDS_UP",
        "BULLET",
        "CRACK",
        "RPS_ROCK",
        "RPS_PAPER",
        "RPS_SCISSORS",
        "EXERCISE",
        "TEA_TIME",
        "READING",
        "EATING",
        "PAINTING",
        "WATCH_TV",
        "MUSIC",
    }
)
VALID_FACE_GAZES = frozenset({"CENTER", "LEFT", "RIGHT"})
_SERVO_ID_PATTERN = re.compile(r"^[A-Z0-9_]{1,15}$")
_DISPLAY_ADDR_PATTERN = re.compile(r"^0X(3C|3D)$")
READY_PREFIX = "READY:"


class ArduinoHardwareError(Exception):
    """Base exception for EMMA Arduino serial communication errors."""


class ArduinoConnectionError(ArduinoHardwareError):
    """Raised when the Arduino serial port cannot be opened or disconnects."""


class ArduinoTimeoutError(ArduinoHardwareError):
    """Raised when the Arduino does not respond within the serial timeout."""


class ArduinoCommandError(ArduinoHardwareError):
    """Raised when a command is invalid or Arduino returns an error acknowledgement."""


def list_available_ports() -> List[Dict[str, str]]:
    """List serial COM ports currently detected by Windows/pyserial."""
    ports: List[Dict[str, str]] = []
    for info in list_ports.comports():
        ports.append(
            {
                "device": str(getattr(info, "device", "")),
                "description": str(getattr(info, "description", "")),
                "hwid": str(getattr(info, "hwid", "")),
            }
        )
    return ports


def validate_command(command: str) -> str:
    """Validate and normalize a hardware command before sending over USB serial."""
    if not isinstance(command, str):
        raise ArduinoCommandError("Command must be a string.")
    if "\n" in command or "\r" in command:
        raise ArduinoCommandError(
            "Invalid command: newline characters are not allowed inside a command."
        )

    normalized = " ".join(command.strip().split()).upper()
    if not normalized:
        raise ArduinoCommandError("Command cannot be empty.")

    if normalized in SUPPORTED_COMMANDS:
        return normalized

    parts = normalized.split(" ")
    verb = parts[0]

    if verb == "SERVO_INIT" and len(parts) == 6:
        servo_id = parts[1]
        if not _SERVO_ID_PATTERN.match(servo_id):
            raise ArduinoCommandError(
                f"Invalid servo ID '{servo_id}'. Use 1-15 alphanumeric/underscore chars."
            )
        try:
            pin, min_a, max_a, start_a = (int(x) for x in parts[2:])
        except ValueError as exc:
            raise ArduinoCommandError("SERVO_INIT arguments must be integers.") from exc
        if not (2 <= pin <= 19):
            raise ArduinoCommandError(
                f"Invalid servo pin {pin}. Allowed Arduino Uno pins: 2-19 (0 and 1 are reserved for USB serial)."
            )
        if not (0 <= min_a <= start_a <= max_a <= 180):
            raise ArduinoCommandError(
                f"Invalid servo limits/start angle ({min_a}, {max_a}, {start_a})."
            )
        return normalized

    if verb == "SERVO_MOVE" and len(parts) == 3:
        servo_id = parts[1]
        if not _SERVO_ID_PATTERN.match(servo_id):
            raise ArduinoCommandError(
                f"Invalid servo ID '{servo_id}'. Use 1-15 alphanumeric/underscore chars."
            )
        try:
            angle = int(parts[2])
        except ValueError as exc:
            raise ArduinoCommandError("SERVO_MOVE angle must be an integer.") from exc
        if not (0 <= angle <= 180):
            raise ArduinoCommandError(
                f"Servo angle {angle} out of absolute bounds [0, 180]."
            )
        return normalized

    if verb == "SERVO_STOP" and len(parts) == 2:
        servo_id = parts[1]
        if not _SERVO_ID_PATTERN.match(servo_id):
            raise ArduinoCommandError(
                f"Invalid servo ID '{servo_id}'. Use 1-15 alphanumeric/underscore chars."
            )
        return normalized

    if verb == "ULTRASONIC_INIT" and len(parts) == 3:
        try:
            trig_pin, echo_pin = int(parts[1]), int(parts[2])
        except ValueError as exc:
            raise ArduinoCommandError("ULTRASONIC_INIT pins must be integers.") from exc
        if not (2 <= trig_pin <= 19) or not (2 <= echo_pin <= 19):
            raise ArduinoCommandError(
                "Ultrasonic pins must be between 2 and 19 (pins 0 and 1 are reserved for USB serial)."
            )
        if trig_pin == echo_pin:
            raise ArduinoCommandError("Ultrasonic TRIG and ECHO pins must be different.")
        return normalized

    if verb == "DISPLAY_INIT" and len(parts) == 2:
        addr = parts[1]
        if not _DISPLAY_ADDR_PATTERN.match(addr):
            raise ArduinoCommandError(
                f"Invalid I2C OLED address '{addr}'. Supported addresses: 0x3C, 0x3D."
            )
        return normalized

    if verb == "DISPLAY_FIELD" and len(parts) >= 3:
        field_key = parts[1]
        if field_key not in DISPLAY_FIELD_KEYS:
            keys_str = ", ".join(sorted(DISPLAY_FIELD_KEYS))
            raise ArduinoCommandError(
                f"Unsupported display field '{field_key}'. Allowed fields: {keys_str}."
            )
        # Preserve original case of value text after field key while sanitizing whitespace.
        raw_trimmed = " ".join(command.strip().split())
        raw_parts = raw_trimmed.split(" ", 2)
        value_text = raw_parts[2] if len(raw_parts) == 3 else ""
        if not value_text or len(value_text) > 20:
            raise ArduinoCommandError(
                "DISPLAY_FIELD value must be 1 to 20 printable characters."
            )
        if not all(32 <= ord(ch) <= 126 for ch in value_text):
            raise ArduinoCommandError(
                "DISPLAY_FIELD value must contain only printable ASCII characters."
            )
        return f"DISPLAY_FIELD {field_key} {value_text}"

    if verb == "DISPLAY_FACE" and len(parts) in (2, 3):
        expr = parts[1]
        if expr not in VALID_FACE_EXPRESSIONS:
            exprs_str = ", ".join(sorted(VALID_FACE_EXPRESSIONS))
            raise ArduinoCommandError(
                f"Unsupported face expression '{expr}'. Allowed expressions: {exprs_str}."
            )
        if len(parts) == 3:
            gaze = parts[2]
            if gaze not in VALID_FACE_GAZES:
                gazes_str = ", ".join(sorted(VALID_FACE_GAZES))
                raise ArduinoCommandError(
                    f"Unsupported face gaze '{gaze}'. Allowed gazes: {gazes_str}."
                )
            return f"DISPLAY_FACE {expr} {gaze}"
        return f"DISPLAY_FACE {expr}"

    supported_list = ", ".join(
        sorted(
            SUPPORTED_COMMANDS
            | {
                "SERVO_INIT",
                "SERVO_MOVE",
                "SERVO_STOP",
                "ULTRASONIC_INIT",
                "DISPLAY_INIT",
                "DISPLAY_FIELD",
                "DISPLAY_FACE",
            }
        )
    )
    raise ArduinoCommandError(
        f"Unsupported or malformed command '{normalized}'. Supported commands: {supported_list}."
    )


def _ensure_open_connection(connection: Any) -> None:
    """Verify the serial connection object exists and is currently open."""
    if connection is None or not getattr(connection, "is_open", False):
        raise ArduinoConnectionError(
            "Arduino is not connected. Call connect_arduino() first."
        )


def _drain_startup_banner(connection: Any) -> None:
    """Clear any initial READY banner or stale bytes left after Arduino reset."""
    try:
        in_waiting = getattr(connection, "in_waiting", 0)
        if isinstance(in_waiting, int) and in_waiting > 0:
            reset_input = getattr(connection, "reset_input_buffer", None)
            if callable(reset_input):
                reset_input()
    except (serial.SerialException, OSError):
        # Defer connection-loss reporting to actual read/write operations.
        pass


def connect_arduino(
    port: Optional[str] = None,
    baud_rate: Optional[int] = None,
    timeout: Optional[float] = None,
    boot_wait: Optional[float] = None,
    settings: Optional[EmmaSettings] = None,
    serial_factory: Optional[Callable[..., Any]] = None,
) -> Any:
    """Open a USB serial connection to the Arduino Uno R3."""
    cfg = settings if settings is not None else load_settings()
    target_port = (port if port is not None else (cfg.arduino_port or "")).strip()
    if not target_port:
        raise ArduinoConnectionError(
            "No Arduino COM port configured. Set ARDUINO_PORT in '.env' (e.g. COM3) "
            "or pass port='COM3' explicitly."
        )

    target_baud = baud_rate if baud_rate is not None else cfg.arduino_baud_rate
    if target_baud <= 0:
        raise ArduinoConnectionError(f"Invalid baud rate: {target_baud}.")

    target_timeout = timeout if timeout is not None else cfg.arduino_timeout_seconds
    wait_seconds = boot_wait if boot_wait is not None else cfg.arduino_boot_wait_seconds
    factory = serial_factory if serial_factory is not None else serial.Serial

    try:
        connection = factory(
            port=target_port,
            baudrate=target_baud,
            timeout=target_timeout,
            write_timeout=target_timeout,
        )
    except (serial.SerialException, OSError, ValueError) as exc:
        raise ArduinoConnectionError(
            f"Could not connect to Arduino on '{target_port}' at {target_baud} baud: {exc}"
        ) from exc

    if wait_seconds > 0:
        time.sleep(wait_seconds)

    _drain_startup_banner(connection)
    return connection


def disconnect_arduino(connection: Any) -> None:
    """Safely close the Arduino USB serial connection."""
    if connection is None:
        return
    try:
        if getattr(connection, "is_open", False):
            connection.close()
    except (serial.SerialException, OSError):
        pass


def read_response(connection: Any, timeout: Optional[float] = None) -> str:
    """Read one newline-terminated response from the Arduino."""
    _ensure_open_connection(connection)

    original_timeout = getattr(connection, "timeout", None)
    if timeout is not None and hasattr(connection, "timeout"):
        try:
            connection.timeout = timeout
        except Exception:
            pass

    try:
        for _ in range(2):
            raw_line = connection.readline()
            if not raw_line:
                raise ArduinoTimeoutError(
                    "Timed out waiting for a response from Arduino."
                )

            if isinstance(raw_line, (bytes, bytearray)):
                decoded = raw_line.decode("utf-8", errors="replace").strip()
            else:
                decoded = str(raw_line).strip()

            if not decoded:
                raise ArduinoTimeoutError(
                    "Received an empty response line from Arduino."
                )

            # Skip late startup banner if Arduino finished booting right before command.
            if decoded.startswith(READY_PREFIX):
                continue

            return decoded

        raise ArduinoTimeoutError("Arduino sent only startup banner without command reply.")
    except serial.SerialTimeoutException as exc:
        raise ArduinoTimeoutError(
            f"Serial read timed out while waiting for Arduino: {exc}"
        ) from exc
    except (serial.SerialException, OSError) as exc:
        raise ArduinoConnectionError(
            f"Lost serial connection while reading from Arduino: {exc}"
        ) from exc
    finally:
        if timeout is not None and original_timeout is not None and hasattr(connection, "timeout"):
            try:
                connection.timeout = original_timeout
            except Exception:
                pass


def send_command(
    connection: Any,
    command: str,
    timeout: Optional[float] = None,
) -> str:
    """Validate a command, send it to Arduino, and return its acknowledgement."""
    validated = validate_command(command)
    _ensure_open_connection(connection)

    payload = f"{validated}\n".encode("ascii")
    try:
        connection.write(payload)
        flush_fn = getattr(connection, "flush", None)
        if callable(flush_fn):
            flush_fn()
    except serial.SerialTimeoutException as exc:
        raise ArduinoTimeoutError(
            f"Timed out writing command '{validated}' to Arduino: {exc}"
        ) from exc
    except (serial.SerialException, OSError) as exc:
        raise ArduinoConnectionError(
            f"Lost serial connection while sending '{validated}' to Arduino: {exc}"
        ) from exc

    response = read_response(connection, timeout=timeout)
    if response.startswith("ERR:"):
        raise ArduinoCommandError(
            f"Arduino rejected command '{validated}' with error: {response}"
        )
    return response


def ping_arduino(connection: Any, timeout: Optional[float] = None) -> bool:
    """Send PING and verify Arduino responds with PONG."""
    reply = send_command(connection, "PING", timeout=timeout)
    if reply != "PONG":
        raise ArduinoCommandError(
            f"Unexpected PING response from Arduino: expected 'PONG', got '{reply}'."
        )
    return True


def emergency_stop(connection: Any, timeout: Optional[float] = None) -> str:
    """Send STOP to put Arduino into a safe idle state and verify acknowledgement."""
    reply = send_command(connection, "STOP", timeout=timeout)
    if reply != "OK:STOP":
        raise ArduinoCommandError(
            f"Unexpected STOP acknowledgement from Arduino: '{reply}'."
        )
    return reply


class EmmaHardware:
    """High-level wrapper managing an Arduino Uno R3 USB serial session."""

    def __init__(
        self,
        settings: Optional[EmmaSettings] = None,
        port: Optional[str] = None,
        baud_rate: Optional[int] = None,
        timeout: Optional[float] = None,
        boot_wait: Optional[float] = None,
        serial_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.settings = settings if settings is not None else load_settings()
        self.port = port if port is not None else self.settings.arduino_port
        self.baud_rate = baud_rate if baud_rate is not None else self.settings.arduino_baud_rate
        self.timeout = timeout if timeout is not None else self.settings.arduino_timeout_seconds
        self.boot_wait = boot_wait if boot_wait is not None else self.settings.arduino_boot_wait_seconds
        self._serial_factory = serial_factory
        self._connection: Optional[Any] = None

    @property
    def is_connected(self) -> bool:
        """Return True if the serial connection is currently open."""
        return bool(self._connection is not None and getattr(self._connection, "is_open", False))

    def connect(self) -> Any:
        """Open the Arduino serial connection if not already connected."""
        if not self.is_connected:
            self._connection = connect_arduino(
                port=self.port,
                baud_rate=self.baud_rate,
                timeout=self.timeout,
                boot_wait=self.boot_wait,
                settings=self.settings,
                serial_factory=self._serial_factory,
            )
        return self._connection

    def disconnect(self) -> None:
        """Close the Arduino serial connection safely."""
        disconnect_arduino(self._connection)
        self._connection = None

    def send_command(self, command: str) -> str:
        """Validate and send a command to the connected Arduino."""
        return send_command(self._connection, command, timeout=self.timeout)

    def read_response(self) -> str:
        """Read one response line from the connected Arduino."""
        return read_response(self._connection, timeout=self.timeout)

    def ping(self) -> bool:
        """Verify two-way communication via PING -> PONG."""
        return ping_arduino(self._connection, timeout=self.timeout)

    def stop(self) -> str:
        """Send emergency STOP to Arduino and enter safe idle state."""
        return emergency_stop(self._connection, timeout=self.timeout)

    def read_ultrasonic_distance(self) -> float:
        """Request one HC-SR04 distance reading (in cm) through USB serial."""
        reply = self.send_command("READ_DISTANCE")
        if not reply.startswith("OK:DISTANCE:"):
            raise ArduinoCommandError(
                f"Unexpected READ_DISTANCE response from Arduino: '{reply}'."
            )
        try:
            return float(reply.split(":", 2)[2])
        except (IndexError, ValueError) as exc:
            raise ArduinoCommandError(
                f"Malformed distance value in Arduino response: '{reply}'."
            ) from exc

    def update_display_field(self, key: str, value: str) -> str:
        """Send a single validated display field update to the OLED."""
        return self.send_command(f"DISPLAY_FIELD {key} {value}")

    def set_display_face(self, expression: str, gaze: Optional[str] = None) -> str:
        """Send a compact OLED animated eye expression command to Arduino."""
        if gaze is not None:
            return self.send_command(f"DISPLAY_FACE {expression} {gaze}")
        return self.send_command(f"DISPLAY_FACE {expression}")

    def trigger_display_blink(self) -> str:
        """Trigger a non-blocking eye blink animation on the Arduino OLED."""
        return self.send_command("DISPLAY_BLINK")

    def scan_i2c_addresses(self) -> List[str]:
        """Scan the Arduino I2C bus (A4/A5) and return detected hex addresses."""
        reply = self.send_command("I2C_SCAN")
        if not reply.startswith("OK:I2C_SCAN:"):
            raise ArduinoCommandError(
                f"Unexpected I2C_SCAN response from Arduino: '{reply}'."
            )
        payload = reply.split(":", 2)[2].strip().upper()
        if not payload or payload == "NONE":
            return []
        return ["0x" + item[2:] if item.startswith("0X") else item for item in payload.split(",") if item.strip()]

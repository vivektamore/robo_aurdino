"""0.96-inch 128x64 I2C OLED (SSD1306) display controller for EMMA AI Robot.

Phase 8 (Part B & C): Manages display initialization and differential field
updates over the Phase 6 USB serial link (`EmmaHardware`).

Hardware details (verified by user):
- Module: 0.96-inch I2C OLED (128x64 pixels), SSD1306 controller
- Arduino Uno R3 wiring: GND -> GND, VCC -> 5V* (check module rating),
  SCL -> A5, SDA -> A4, I2C address 0x3C (or 0x3D)

Differential rendering:
- Only fields whose displayed value actually changed are transmitted to Arduino,
  which updates only that single row without redrawing the entire screen.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from config.settings import EmmaSettings, load_settings
from hardware.emma_hardware import (
    ArduinoCommandError,
    ArduinoHardwareError,
    DISPLAY_FIELD_KEYS,
    EmmaHardware,
    VALID_FACE_EXPRESSIONS,
    VALID_FACE_GAZES,
)

DISPLAY_TITLE = "EMMA AI"
MAX_DISPLAY_VALUE_LEN = 14  # Fits "LABEL: " + value inside 21 chars (128px width)


class DisplayControllerError(ArduinoHardwareError):
    """Base exception for EMMA OLED display controller errors."""


class DisplayNotInitializedError(DisplayControllerError):
    """Raised when updating the OLED before initialize_display()."""


def _format_display_value(text: str, max_len: int = MAX_DISPLAY_VALUE_LEN) -> str:
    """Sanitize and truncate text so it fits cleanly on one 128px SSD1306 row."""
    cleaned = " ".join(str(text).strip().split())
    cleaned = "".join(ch for ch in cleaned if 32 <= ord(ch) <= 126)
    if not cleaned:
        return "--"
    if len(cleaned) > max_len:
        return cleaned[:max_len]
    return cleaned


def _normalize_i2c_address(address: str) -> str:
    """Validate and normalize I2C OLED address ('0x3C' or '0x3D')."""
    cleaned = address.strip().upper()
    if cleaned not in {"0X3C", "0X3D"}:
        raise DisplayControllerError(
            f"Unsupported SSD1306 I2C address '{address}'. Use '0x3C' or '0x3D'."
        )
    return "0x" + cleaned[2:]


class DisplayController:
    """Tracks OLED state and sends only changed fields over USB serial."""

    def __init__(
        self,
        hardware: Optional[EmmaHardware] = None,
        settings: Optional[EmmaSettings] = None,
        i2c_address: Optional[str] = None,
    ) -> None:
        self.settings = settings if settings is not None else load_settings()
        self.hardware = (
            hardware if hardware is not None else EmmaHardware(settings=self.settings)
        )
        raw_addr = i2c_address if i2c_address is not None else self.settings.oled_i2c_address
        self.i2c_address: Optional[str] = (
            _normalize_i2c_address(raw_addr) if raw_addr is not None else None
        )
        self._initialized: bool = False
        self._fields: Dict[str, str] = {
            "CONN": "OFFLINE",
            "DIST": "--",
            "WARN": "CLEAR",
            "SERVO": "IDLE",
            "MODE": "READY",
        }
        self._updates_sent: int = 0
        self._last_ack: str = ""
        self._face_expression: str = "NORMAL"
        self._face_gaze: str = "CENTER"
        self._blink_count: int = 0

    def scan_i2c_addresses(self) -> list[str]:
        """Scan the Arduino I2C bus to check connected module addresses."""
        return self.hardware.scan_i2c_addresses()

    def discover_i2c_address(self) -> str:
        """Check the actual I2C address on Arduino instead of assuming 0x3C."""
        found = self.scan_i2c_addresses()
        for addr in found:
            if addr.upper() in {"0X3C", "0X3D"}:
                return _normalize_i2c_address(addr)
        if found:
            raise DisplayControllerError(
                f"I2C devices found at {found}, but none match SSD1306 addresses 0x3C or 0x3D. "
                "Verify your OLED controller and wiring."
            )
        raise DisplayControllerError(
            "No I2C device detected on Arduino (A4=SDA, A5=SCL). "
            "Check OLED wiring, verified VCC voltage, and pull-ups before initializing."
        )

    def initialize_display(self, i2c_address: Optional[str] = None) -> Dict[str, Any]:
        """Initialize the 0.96-inch SSD1306 I2C OLED after checking its address."""
        if i2c_address is not None:
            self.i2c_address = _normalize_i2c_address(i2c_address)
        elif self.i2c_address is None:
            self.i2c_address = self.discover_i2c_address()

        ack = self.hardware.send_command(f"DISPLAY_INIT {self.i2c_address}")
        if not ack.startswith("OK:DISPLAY_INIT:"):
            raise ArduinoCommandError(
                f"Unexpected DISPLAY_INIT acknowledgement from Arduino: '{ack}'."
            )

        self._initialized = True
        self._fields = {
            "CONN": "ONLINE",
            "DIST": "--",
            "WARN": "CLEAR",
            "SERVO": "IDLE",
            "MODE": "READY",
        }
        self._face_expression = "NORMAL"
        self._face_gaze = "CENTER"
        self._last_ack = ack
        return self.get_display_status()

    def update_field(self, field_key: str, value: str, force: bool = False) -> bool:
        """Update one OLED row only if its value changed (or force=True).

        Returns True if a serial update was sent, False if skipped because unchanged.
        """
        if not self._initialized:
            raise DisplayNotInitializedError(
                "OLED display is not initialized. Call initialize_display() first."
            )

        norm_key = field_key.strip().upper()
        if norm_key not in DISPLAY_FIELD_KEYS:
            raise DisplayControllerError(
                f"Unknown display field '{field_key}'. Allowed: {sorted(DISPLAY_FIELD_KEYS)}."
            )

        formatted = _format_display_value(value)
        if not force and self._fields.get(norm_key) == formatted:
            return False

        ack = self.hardware.update_display_field(norm_key, formatted)
        expected = f"OK:DISPLAY_FIELD:{norm_key}"
        if ack != expected:
            raise ArduinoCommandError(
                f"Unexpected DISPLAY_FIELD acknowledgement: expected '{expected}', got '{ack}'."
            )

        self._fields[norm_key] = formatted
        self._updates_sent += 1
        self._last_ack = ack
        return True

    def update_status(
        self,
        connection_status: Optional[str] = None,
        distance_cm: Optional[float] = None,
        obstacle_warning: Optional[bool] = None,
        servo_status: Optional[str] = None,
        operating_mode: Optional[str] = None,
        sensor_status: Optional[Dict[str, Any]] = None,
        servo_controller_status: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, bool]:
        """Update multiple display fields differentially (sends only changed rows)."""
        if not self._initialized:
            raise DisplayNotInitializedError(
                "OLED display is not initialized. Call initialize_display() first."
            )

        desired: Dict[str, str] = {}

        if connection_status is not None:
            desired["CONN"] = connection_status
        elif servo_controller_status is not None and "connected" in servo_controller_status:
            desired["CONN"] = "ONLINE" if servo_controller_status["connected"] else "OFFLINE"

        if distance_cm is not None:
            desired["DIST"] = f"{distance_cm:.1f} cm"
        elif sensor_status is not None:
            last_dist = sensor_status.get("last_distance_cm")
            desired["DIST"] = f"{float(last_dist):.1f} cm" if last_dist is not None else "--"

        if obstacle_warning is not None:
            desired["WARN"] = "OBSTACLE!" if obstacle_warning else "CLEAR"
        elif sensor_status is not None and "obstacle_detected" in sensor_status:
            desired["WARN"] = "OBSTACLE!" if sensor_status["obstacle_detected"] else "CLEAR"

        if servo_status is not None:
            desired["SERVO"] = servo_status
        elif servo_controller_status is not None:
            if servo_controller_status.get("emergency_stopped"):
                desired["SERVO"] = "STOPPED"
            else:
                servos = servo_controller_status.get("servos", {})
                if not servos:
                    desired["SERVO"] = "IDLE"
                else:
                    first = next(iter(servos.values()))
                    if first.get("attached"):
                        desired["SERVO"] = f"OK {first.get('current_angle', '--')}d"
                    else:
                        desired["SERVO"] = "DETACHED"

        if operating_mode is not None:
            desired["MODE"] = operating_mode

        changed: Dict[str, bool] = {}
        for key in ("CONN", "DIST", "WARN", "SERVO", "MODE"):
            if key in desired:
                changed[key] = self.update_field(key, desired[key])
        return changed

    def clear_display(self) -> str:
        """Clear dynamic rows on the OLED while keeping the EMMA AI ROBOT header."""
        if not self._initialized:
            raise DisplayNotInitializedError(
                "OLED display is not initialized. Call initialize_display() first."
            )
        ack = self.hardware.send_command("DISPLAY_CLEAR")
        if ack != "OK:DISPLAY_CLEAR":
            raise ArduinoCommandError(
                f"Unexpected DISPLAY_CLEAR acknowledgement: '{ack}'."
            )
        self._fields = {k: "--" for k in self._fields}
        self._face_expression = "NORMAL"
        self._face_gaze = "CENTER"
        self._last_ack = ack
        return ack

    def set_face_expression(
        self,
        expression: str,
        gaze: Optional[str] = None,
        force: bool = False,
    ) -> bool:
        """Update the animated OLED eye expression differentially (only on change)."""
        if not self._initialized:
            raise DisplayNotInitializedError(
                "OLED display is not initialized. Call initialize_display() first."
            )

        norm_expr = str(expression).strip().upper()
        if norm_expr not in VALID_FACE_EXPRESSIONS:
            raise DisplayControllerError(
                f"Unsupported face expression '{expression}'. Allowed: {sorted(VALID_FACE_EXPRESSIONS)}."
            )

        norm_gaze = str(gaze).strip().upper() if gaze is not None else "CENTER"
        if norm_gaze not in VALID_FACE_GAZES:
            raise DisplayControllerError(
                f"Unsupported face gaze '{gaze}'. Allowed: {sorted(VALID_FACE_GAZES)}."
            )

        if (
            not force
            and self._face_expression == norm_expr
            and self._face_gaze == norm_gaze
        ):
            return False

        ack = self.hardware.set_display_face(
            norm_expr,
            gaze=norm_gaze if gaze is not None else None,
        )
        expected = f"OK:DISPLAY_FACE:{norm_expr}"
        if ack != expected:
            raise ArduinoCommandError(
                f"Unexpected DISPLAY_FACE acknowledgement: expected '{expected}', got '{ack}'."
            )

        self._face_expression = norm_expr
        self._face_gaze = norm_gaze
        self._updates_sent += 1
        self._last_ack = ack
        return True

    def trigger_blink(self) -> str:
        """Trigger a non-blocking blink cycle on the OLED eyes."""
        if not self._initialized:
            raise DisplayNotInitializedError(
                "OLED display is not initialized. Call initialize_display() first."
            )
        ack = self.hardware.trigger_display_blink()
        if ack != "OK:DISPLAY_BLINK":
            raise ArduinoCommandError(
                f"Unexpected DISPLAY_BLINK acknowledgement: '{ack}'."
            )
        self._blink_count += 1
        self._last_ack = ack
        return ack

    def get_display_status(self) -> Dict[str, Any]:
        """Return current cached OLED fields and update statistics."""
        return {
            "initialized": self._initialized,
            "title": DISPLAY_TITLE,
            "i2c_address": self.i2c_address,
            "fields": dict(self._fields),
            "face_expression": self._face_expression,
            "face_gaze": self._face_gaze,
            "blink_count": self._blink_count,
            "updates_sent": self._updates_sent,
            "last_ack": self._last_ack,
        }


# ---------------------------------------------------------------------------
# Module-level convenience functions (matching Phase 8 public API)
# ---------------------------------------------------------------------------


def initialize_display(
    controller: DisplayController,
    i2c_address: Optional[str] = None,
) -> Dict[str, Any]:
    """Initialize the SSD1306 OLED via DisplayController."""
    return controller.initialize_display(i2c_address=i2c_address)


def update_display_field(
    controller: DisplayController,
    field_key: str,
    value: str,
    force: bool = False,
) -> bool:
    """Update a single OLED row if changed."""
    return controller.update_field(field_key=field_key, value=value, force=force)


def update_display_status(
    controller: DisplayController,
    **kwargs: Any,
) -> Dict[str, bool]:
    """Differentially update multiple OLED status fields."""
    return controller.update_status(**kwargs)


def clear_display(controller: DisplayController) -> str:
    """Clear dynamic OLED fields."""
    return controller.clear_display()


def get_display_status(controller: DisplayController) -> Dict[str, Any]:
    """Return cached OLED display state."""
    return controller.get_display_status()


def set_face_expression(
    controller: DisplayController,
    expression: str,
    gaze: Optional[str] = None,
    force: bool = False,
) -> bool:
    """Update the OLED animated eye expression via DisplayController."""
    return controller.set_face_expression(
        expression=expression, gaze=gaze, force=force
    )


def trigger_blink(controller: DisplayController) -> str:
    """Trigger a non-blocking OLED eye blink via DisplayController."""
    return controller.trigger_blink()

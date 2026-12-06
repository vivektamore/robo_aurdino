"""HC-SR04 ultrasonic distance sensor controller for EMMA AI Humanoid Robot.

Phase 8 (Part A): Manages configurable TRIG/ECHO pins, distance measurement
in centimetres, obstacle warning detection, and timeout/error handling over
the Phase 6 USB serial link (`EmmaHardware`).

Safety notes:
- Never invents or assumes TRIG/ECHO pin assignments.
- Uses a short 25ms Arduino pulse timeout so emergency STOP and servo commands
  remain responsive.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

from config.settings import EmmaSettings, load_settings
from hardware.emma_hardware import (
    ArduinoCommandError,
    ArduinoHardwareError,
    EmmaHardware,
)

MIN_PIN = 2
MAX_PIN = 19
MIN_DISTANCE_CM = 2.0
MAX_DISTANCE_CM = 400.0

CRITICAL_PROXIMITY_CM = 10.0
VERY_CLOSE_CM = 20.0
NEARBY_CM = 50.0
DETECTED_CM = 150.0
FAR_CM = 200.0


def classify_distance(distance_cm: Optional[float]) -> Dict[str, Any]:
    """Classify HC-SR04 distance (or None on error) into safety/warning zones."""
    if distance_cm is None or isinstance(distance_cm, bool) or not math.isfinite(float(distance_cm)):
        return {
            "zone": "SENSOR_ERROR",
            "warning_label": "SENSOR_ERR",
            "movement_blocked": True,
            "obstacle_detected": True,
            "message": "Sensor timeout or invalid reading; area cannot be assumed clear.",
        }

    dist = float(distance_cm)
    if dist < CRITICAL_PROXIMITY_CM:
        return {
            "zone": "CRITICAL",
            "warning_label": "CRITICAL",
            "movement_blocked": True,
            "obstacle_detected": True,
            "message": f"Critical proximity at {dist:.1f} centimetres! Blocking movement.",
        }
    if dist < VERY_CLOSE_CM:
        return {
            "zone": "VERY_CLOSE",
            "warning_label": "VERY_CLOSE",
            "movement_blocked": False,
            "obstacle_detected": True,
            "message": f"Warning: object very close at {dist:.1f} centimetres.",
        }
    if dist < NEARBY_CM:
        return {
            "zone": "NEARBY",
            "warning_label": "NEAR",
            "movement_blocked": False,
            "obstacle_detected": True,
            "message": f"Object detected nearby at {dist:.1f} centimetres.",
        }
    if dist <= DETECTED_CM:
        return {
            "zone": "DETECTED",
            "warning_label": "CLEAR",
            "movement_blocked": False,
            "obstacle_detected": False,
            "message": f"Object detected at {dist:.1f} centimetres.",
        }
    if dist <= FAR_CM:
        return {
            "zone": "FAR",
            "warning_label": "CLEAR",
            "movement_blocked": False,
            "obstacle_detected": False,
            "message": f"Distant object at {dist:.1f} centimetres.",
        }
    return {
        "zone": "CLEAR",
        "warning_label": "CLEAR",
        "movement_blocked": False,
        "obstacle_detected": False,
        "message": f"Path clear ({dist:.1f} centimetres).",
    }


class SensorControllerError(ArduinoHardwareError):
    """Base exception for EMMA ultrasonic sensor errors."""


class SensorConfigError(SensorControllerError):
    """Raised when ultrasonic TRIG/ECHO pins or thresholds are invalid/missing."""


class SensorNotInitializedError(SensorControllerError):
    """Raised when distance reading is requested before initialize_ultrasonic()."""


class SensorTimeoutError(SensorControllerError):
    """Raised when the HC-SR04 sensor times out without an echo pulse."""


class SensorReadError(SensorControllerError):
    """Raised when the HC-SR04 returns an out-of-range or invalid reading."""


def _validate_pin(pin: Optional[int], label: str) -> int:
    """Ensure a sensor pin is explicitly configured and within Uno pins 2..19."""
    if pin is None or isinstance(pin, bool) or not isinstance(pin, int):
        raise SensorConfigError(
            f"No valid {label} pin configured. Verify your HC-SR04 wiring first, "
            "then set ULTRASONIC_TRIG_PIN / ULTRASONIC_ECHO_PIN in '.env' or pass pins explicitly."
        )
    if not (MIN_PIN <= pin <= MAX_PIN):
        raise SensorConfigError(
            f"Invalid {label} pin {pin}. Allowed Arduino Uno pins: 2-19 "
            "(pins 0 and 1 are reserved for USB serial)."
        )
    return pin


class SensorController:
    """Controls HC-SR04 ultrasonic initialization and single-shot distance reads."""

    def __init__(
        self,
        hardware: Optional[EmmaHardware] = None,
        settings: Optional[EmmaSettings] = None,
        obstacle_threshold_cm: Optional[float] = None,
    ) -> None:
        self.settings = settings if settings is not None else load_settings()
        self.hardware = (
            hardware if hardware is not None else EmmaHardware(settings=self.settings)
        )
        raw_thresh = (
            obstacle_threshold_cm
            if obstacle_threshold_cm is not None
            else self.settings.ultrasonic_obstacle_cm
        )
        if isinstance(raw_thresh, bool) or not isinstance(raw_thresh, (int, float)) or not math.isfinite(raw_thresh) or raw_thresh <= 0:
            raise SensorConfigError("obstacle_threshold_cm must be a positive number.")
        self.obstacle_threshold_cm: float = float(raw_thresh)

        self._initialized: bool = False
        self._trig_pin: Optional[int] = None
        self._echo_pin: Optional[int] = None
        self._last_distance_cm: Optional[float] = None
        self._obstacle_detected: bool = False
        self._last_error: Optional[str] = None
        self._last_ack: str = ""

    def initialize_ultrasonic(
        self,
        trig_pin: Optional[int] = None,
        echo_pin: Optional[int] = None,
        obstacle_threshold_cm: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Configure and initialize the HC-SR04 sensor on Arduino."""
        clean_trig = _validate_pin(
            trig_pin if trig_pin is not None else self.settings.ultrasonic_trig_pin,
            "TRIG",
        )
        clean_echo = _validate_pin(
            echo_pin if echo_pin is not None else self.settings.ultrasonic_echo_pin,
            "ECHO",
        )
        if clean_trig == clean_echo:
            raise SensorConfigError("TRIG and ECHO pins must be different.")

        if obstacle_threshold_cm is not None:
            if (
                isinstance(obstacle_threshold_cm, bool)
                or not isinstance(obstacle_threshold_cm, (int, float))
                or not math.isfinite(obstacle_threshold_cm)
                or obstacle_threshold_cm <= 0
            ):
                raise SensorConfigError("obstacle_threshold_cm must be a positive number.")
            self.obstacle_threshold_cm = float(obstacle_threshold_cm)

        ack = self.hardware.send_command(f"ULTRASONIC_INIT {clean_trig} {clean_echo}")
        expected = f"OK:ULTRASONIC_INIT:{clean_trig}:{clean_echo}"
        if ack != expected:
            raise ArduinoCommandError(
                f"Unexpected ULTRASONIC_INIT acknowledgement: expected '{expected}', got '{ack}'."
            )

        self._initialized = True
        self._trig_pin = clean_trig
        self._echo_pin = clean_echo
        self._last_distance_cm = None
        self._obstacle_detected = False
        self._last_error = None
        self._last_ack = ack
        return self.get_sensor_status()

    def read_distance(self) -> float:
        """Read one distance measurement in centimetres from HC-SR04."""
        if not self._initialized:
            raise SensorNotInitializedError(
                "Ultrasonic sensor is not initialized. Call initialize_ultrasonic() first."
            )

        try:
            reply = self.hardware.send_command("READ_DISTANCE")
        except ArduinoCommandError as exc:
            msg = str(exc)
            self._last_error = msg
            if "ERR:SENSOR_TIMEOUT" in msg:
                raise SensorTimeoutError(
                    "HC-SR04 timed out waiting for echo (check wiring or target angle)."
                ) from exc
            if "ERR:OUT_OF_RANGE" in msg:
                raise SensorReadError(
                    "HC-SR04 reading out of valid 2-400 cm range."
                ) from exc
            if "ERR:ULTRASONIC_NOT_INIT" in msg:
                self._initialized = False
                raise SensorNotInitializedError(
                    "Arduino reported ultrasonic sensor is not initialized."
                ) from exc
            raise SensorReadError(msg) from exc

        if not reply.startswith("OK:DISTANCE:"):
            self._last_error = f"Unexpected response: {reply}"
            raise SensorReadError(
                f"Unexpected READ_DISTANCE response from Arduino: '{reply}'."
            )

        raw_value = reply.split(":", 2)[2].strip()
        try:
            distance_cm = float(raw_value)
        except ValueError as exc:
            self._last_error = f"Invalid number: {raw_value}"
            raise SensorReadError(
                f"Malformed distance value '{raw_value}' from Arduino."
            ) from exc

        if not math.isfinite(distance_cm) or not (MIN_DISTANCE_CM <= distance_cm <= MAX_DISTANCE_CM):
            self._last_error = f"Out of range: {distance_cm}"
            raise SensorReadError(
                f"Distance reading {distance_cm} cm is outside valid [2, 400] cm range."
            )

        self._last_distance_cm = round(distance_cm, 1)
        self._obstacle_detected = self._last_distance_cm <= self.obstacle_threshold_cm
        self._last_error = None
        self._last_ack = reply
        return self._last_distance_cm

    def read_distance_safe(self) -> Optional[float]:
        """Attempt a distance read without raising on transient sensor timeout/range errors."""
        try:
            return self.read_distance()
        except (SensorTimeoutError, SensorReadError):
            return None

    def is_obstacle_detected(self, distance_cm: Optional[float] = None) -> bool:
        """Return True if measured (or provided) distance is within warning threshold."""
        target_distance = (
            float(distance_cm) if distance_cm is not None else self.read_distance()
        )
        detected = target_distance <= self.obstacle_threshold_cm
        self._obstacle_detected = detected
        return detected

    def get_sensor_status(self, query_arduino: bool = False) -> Dict[str, Any]:
        """Return structured ultrasonic sensor status."""
        if self._last_error:
            zone_info = classify_distance(None)
        elif self._last_distance_cm is not None:
            zone_info = classify_distance(self._last_distance_cm)
        else:
            zone_info = {
                "zone": "UNREAD",
                "warning_label": "CLEAR",
                "movement_blocked": False,
            }
        status: Dict[str, Any] = {
            "initialized": self._initialized,
            "trig_pin": self._trig_pin,
            "echo_pin": self._echo_pin,
            "obstacle_threshold_cm": self.obstacle_threshold_cm,
            "last_distance_cm": self._last_distance_cm,
            "obstacle_detected": self._obstacle_detected,
            "proximity_zone": zone_info["zone"],
            "movement_blocked": zone_info["movement_blocked"],
            "last_error": self._last_error,
            "last_ack": self._last_ack,
        }
        if query_arduino and self.hardware.is_connected:
            status["arduino_sensor_ack"] = self.hardware.send_command("SENSOR_STATUS")
        return status


# ---------------------------------------------------------------------------
# Module-level convenience functions (matching Phase 8 public API)
# ---------------------------------------------------------------------------


def initialize_ultrasonic(
    controller: SensorController,
    trig_pin: Optional[int] = None,
    echo_pin: Optional[int] = None,
    obstacle_threshold_cm: Optional[float] = None,
) -> Dict[str, Any]:
    """Initialize HC-SR04 ultrasonic sensor via the given SensorController."""
    return controller.initialize_ultrasonic(
        trig_pin=trig_pin,
        echo_pin=echo_pin,
        obstacle_threshold_cm=obstacle_threshold_cm,
    )


def read_distance(controller: SensorController) -> float:
    """Read distance in cm via the given SensorController."""
    return controller.read_distance()


def is_obstacle_detected(
    controller: SensorController,
    distance_cm: Optional[float] = None,
) -> bool:
    """Check whether an obstacle is within the configured warning distance."""
    return controller.is_obstacle_detected(distance_cm=distance_cm)


def get_sensor_status(
    controller: SensorController,
    query_arduino: bool = False,
) -> Dict[str, Any]:
    """Return current HC-SR04 sensor status."""
    return controller.get_sensor_status(query_arduino=query_arduino)

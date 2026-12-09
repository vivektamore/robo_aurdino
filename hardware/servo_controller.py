"""Safe, configurable MG995 servo motor controller for EMMA AI Humanoid Robot.

Phase 7: Controls one MG995 servo initially (and supports expansion to multiple
servos via configuration) over the Phase 6 USB serial link (`EmmaHardware`).

Safety guarantees:
- Never invents or assumes servo pin numbers; pins must be explicitly configured.
- Validates every servo ID, pin (rejecting serial pins 0 and 1), and angle limit.
- Supports gradual smooth movement with configurable speed and timeout.
- Emergency STOP detaches all servos on Arduino and blocks further movement until
  servos are explicitly re-initialized.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from config.settings import EmmaSettings, load_settings
from hardware.emma_hardware import (
    ArduinoCommandError,
    ArduinoHardwareError,
    EmmaHardware,
)

MIN_PHYSICAL_PIN = 2
MAX_PHYSICAL_PIN = 19
ABSOLUTE_MIN_ANGLE = 0
ABSOLUTE_MAX_ANGLE = 180


class ServoControllerError(ArduinoHardwareError):
    """Base exception for EMMA servo controller errors."""


class ServoConfigError(ServoControllerError):
    """Raised when servo configuration or pin assignment is missing or invalid."""


class ServoValidationError(ServoControllerError):
    """Raised when an invalid servo ID, angle, speed, or command is requested."""


class ServoEmergencyStopError(ServoControllerError):
    """Raised when movement is attempted while emergency STOP is active."""


class ServoTimeoutError(ServoControllerError):
    """Raised when a gradual servo movement exceeds its configured timeout."""


@dataclass(frozen=True)
class ServoConfig:
    """Configuration and mechanical safety limits for a single servo."""

    servo_id: str
    pin: Optional[int] = None
    min_angle: int = 45
    max_angle: int = 135
    neutral_angle: int = 90
    default_speed_deg_per_sec: float = 30.0
    continuous: bool = False
    pulse_seconds: float = 0.2


@dataclass
class ServoState:
    """Runtime status tracked for an initialized servo."""

    servo_id: str
    pin: int
    min_angle: int
    max_angle: int
    neutral_angle: int
    current_angle: int
    attached: bool
    stopped: bool
    last_ack: str = ""
    continuous: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable copy of this servo's state."""
        return {
            "servo_id": self.servo_id,
            "pin": self.pin,
            "min_angle": self.min_angle,
            "max_angle": self.max_angle,
            "neutral_angle": self.neutral_angle,
            "current_angle": self.current_angle,
            "attached": self.attached,
            "stopped": self.stopped,
            "last_ack": self.last_ack,
            "continuous": self.continuous,
        }


def _normalize_servo_id(servo_id: str) -> str:
    """Validate and normalize a servo identifier."""
    if not isinstance(servo_id, str):
        raise ServoValidationError("Servo ID must be a string.")
    cleaned = servo_id.strip().upper()
    if not cleaned or not cleaned.replace("_", "").isalnum() or len(cleaned) > 15:
        raise ServoValidationError(
            f"Invalid servo ID '{servo_id}'. Use 1-15 alphanumeric/underscore characters."
        )
    return cleaned


def _validate_angle_value(angle: Any) -> int:
    """Ensure an angle is a finite integer within absolute [0, 180] bounds."""
    if isinstance(angle, bool) or not isinstance(angle, (int, float)):
        raise ServoValidationError(f"Angle must be a number, got {angle!r}.")
    if not math.isfinite(angle):
        raise ServoValidationError(f"Angle must be finite, got {angle!r}.")
    int_angle = int(round(angle))
    if abs(angle - int_angle) > 1e-6:
        raise ServoValidationError(f"Angle must be a whole integer degree, got {angle!r}.")
    if not (ABSOLUTE_MIN_ANGLE <= int_angle <= ABSOLUTE_MAX_ANGLE):
        raise ServoValidationError(
            f"Angle {int_angle} is outside absolute servo bounds [0, 180]."
        )
    return int_angle


def _validate_servo_config(config: ServoConfig) -> ServoConfig:
    """Validate pin assignment and mechanical angle bounds for one servo."""
    norm_id = _normalize_servo_id(config.servo_id)
    if config.pin is None or isinstance(config.pin, bool) or not isinstance(config.pin, int):
        raise ServoConfigError(
            f"No valid Arduino pin configured for servo '{norm_id}'. "
            "Verify your sensor shield wiring first, then set SERVO_DEFAULT_PIN in '.env' "
            "or pass ServoConfig(servo_id=..., pin=<pin>)."
        )
    if not (MIN_PHYSICAL_PIN <= config.pin <= MAX_PHYSICAL_PIN):
        raise ServoConfigError(
            f"Invalid pin {config.pin} for '{norm_id}'. "
            "Allowed Arduino Uno pins are 2-19 (pins 0 and 1 are reserved for USB serial)."
        )

    min_a = _validate_angle_value(config.min_angle)
    max_a = _validate_angle_value(config.max_angle)
    neutral_a = _validate_angle_value(config.neutral_angle)

    if min_a > max_a:
        raise ServoConfigError(
            f"Invalid limits for '{norm_id}': min_angle ({min_a}) > max_angle ({max_a})."
        )
    if not (min_a <= neutral_a <= max_a):
        raise ServoConfigError(
            f"Neutral angle ({neutral_a}) for '{norm_id}' must lie within "
            f"[{min_a}, {max_a}]."
        )
    if config.default_speed_deg_per_sec <= 0:
        raise ServoConfigError("default_speed_deg_per_sec must be greater than 0.")
    if isinstance(config.pulse_seconds, bool) or config.pulse_seconds <= 0:
        raise ServoConfigError("pulse_seconds must be greater than 0.")

    return ServoConfig(
        servo_id=norm_id,
        pin=config.pin,
        min_angle=min_a,
        max_angle=max_a,
        neutral_angle=neutral_a,
        default_speed_deg_per_sec=float(config.default_speed_deg_per_sec),
        continuous=bool(config.continuous),
        pulse_seconds=float(config.pulse_seconds),
    )


def build_servo_configs_from_settings(settings: EmmaSettings) -> List[ServoConfig]:
    """Build ServoConfig list from settings without inventing missing pins."""
    if settings.servo_config_json:
        try:
            raw_list = json.loads(settings.servo_config_json)
        except json.JSONDecodeError as exc:
            raise ServoConfigError(
                f"SERVO_CONFIG_JSON is not valid JSON: {exc}"
            ) from exc

        if not isinstance(raw_list, list) or not raw_list:
            raise ServoConfigError(
                "SERVO_CONFIG_JSON must be a non-empty JSON array of servo objects."
            )

        configs: List[ServoConfig] = []
        for item in raw_list:
            if not isinstance(item, dict):
                raise ServoConfigError("Each entry in SERVO_CONFIG_JSON must be an object.")
            configs.append(
                ServoConfig(
                    servo_id=str(item.get("servo_id", "")),
                    pin=item.get("pin"),
                    min_angle=item.get("min_angle", settings.servo_min_angle),
                    max_angle=item.get("max_angle", settings.servo_max_angle),
                    neutral_angle=item.get("neutral_angle", settings.servo_neutral_angle),
                    default_speed_deg_per_sec=item.get(
                        "default_speed_deg_per_sec", settings.servo_default_speed
                    ),
                )
            )
        return configs

    return [
        ServoConfig(
            servo_id="SERVO_1",
            pin=settings.servo_default_pin,
            min_angle=settings.servo_min_angle,
            max_angle=settings.servo_max_angle,
            neutral_angle=settings.servo_neutral_angle,
            default_speed_deg_per_sec=settings.servo_default_speed,
        )
    ]


class ServoController:
    """High-level validated servo controller backed by Phase 6 USB serial."""

    def __init__(
        self,
        hardware: Optional[EmmaHardware] = None,
        settings: Optional[EmmaSettings] = None,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings if settings is not None else load_settings()
        self.hardware = (
            hardware if hardware is not None else EmmaHardware(settings=self.settings)
        )
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn
        self._configs: Dict[str, ServoConfig] = {}
        self._states: Dict[str, ServoState] = {}
        self._emergency_stopped: bool = False

    @property
    def emergency_stopped(self) -> bool:
        """Return True if emergency STOP is currently active."""
        return self._emergency_stopped

    def initialize_servos(
        self,
        servo_configs: Optional[Sequence[ServoConfig]] = None,
        partial_ok: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        """Validate servo configs and attach each servo on the connected Arduino."""
        raw_configs = (
            list(servo_configs)
            if servo_configs is not None
            else build_servo_configs_from_settings(self.settings)
        )
        if not raw_configs:
            raise ServoConfigError("At least one ServoConfig is required.")

        validated_list: List[ServoConfig] = []
        seen_ids = set()
        seen_pins = set()
        for cfg in raw_configs:
            clean_cfg = _validate_servo_config(cfg)
            if clean_cfg.servo_id in seen_ids:
                raise ServoConfigError(f"Duplicate servo_id '{clean_cfg.servo_id}'.")
            if clean_cfg.pin in seen_pins:
                raise ServoConfigError(
                    f"Duplicate pin {clean_cfg.pin} assigned to multiple servos."
                )
            seen_ids.add(clean_cfg.servo_id)
            seen_pins.add(clean_cfg.pin)
            validated_list.append(clean_cfg)

        new_configs: Dict[str, ServoConfig] = {}
        new_states: Dict[str, ServoState] = {}

        for idx, cfg in enumerate(validated_list):
            if idx > 0:
                # Stagger servo attach calls slightly to reduce MG995 power-rail inrush dips.
                self._sleep_fn(0.12)

            cmd = (
                f"SERVO_INIT {cfg.servo_id} {cfg.pin} "
                f"{cfg.min_angle} {cfg.max_angle} {cfg.neutral_angle}"
            )
            ack = ""
            attached_now = True
            last_exc: Optional[Exception] = None

            for attempt in range(2):
                try:
                    ack = self.hardware.send_command(cmd)
                    expected_prefix = f"OK:SERVO_INIT:{cfg.servo_id}:"
                    if not ack.startswith(expected_prefix):
                        raise ArduinoCommandError(
                            f"Unexpected SERVO_INIT acknowledgement from Arduino: '{ack}'."
                        )

                    if cfg.continuous:
                        stop_ack = self.hardware.send_command(f"SERVO_STOP {cfg.servo_id}")
                        if stop_ack != f"OK:SERVO_STOP:{cfg.servo_id}":
                            raise ArduinoCommandError(
                                f"Unexpected SERVO_STOP acknowledgement from Arduino: '{stop_ack}'."
                            )
                        ack = stop_ack
                        attached_now = False
                    last_exc = None
                    break
                except ArduinoHardwareError as exc:
                    last_exc = exc
                    if not self.hardware.is_connected or attempt >= 1:
                        break
                    self._sleep_fn(0.25)

            if last_exc is not None:
                if partial_ok and self.hardware.is_connected:
                    print(f"[Hardware Warning] Skipping servo '{cfg.servo_id}': {last_exc}")
                    continue
                raise last_exc

            new_configs[cfg.servo_id] = cfg
            new_states[cfg.servo_id] = ServoState(
                servo_id=cfg.servo_id,
                pin=int(cfg.pin),
                min_angle=cfg.min_angle,
                max_angle=cfg.max_angle,
                neutral_angle=cfg.neutral_angle,
                current_angle=cfg.neutral_angle,
                attached=attached_now,
                stopped=False,
                last_ack=ack,
                continuous=cfg.continuous,
            )

        self._configs = new_configs
        self._states = new_states
        self._emergency_stopped = False
        return self.get_servo_status()

    def _get_active_servo(self, servo_id: str) -> tuple[ServoConfig, ServoState]:
        """Verify servo is initialized, attached, and not under emergency STOP."""
        if self._emergency_stopped:
            raise ServoEmergencyStopError(
                "Servo movement blocked because emergency STOP is active. "
                "Call initialize_servos() to resume safely."
            )

        norm_id = _normalize_servo_id(servo_id)
        if norm_id not in self._configs or norm_id not in self._states:
            raise ServoValidationError(
                f"Servo '{norm_id}' is not initialized. Call initialize_servos() first."
            )

        state = self._states[norm_id]
        cfg = self._configs[norm_id]
        if state.stopped or (not state.attached and not cfg.continuous):
            raise ServoEmergencyStopError(
                f"Servo '{norm_id}' is stopped/detached. Call initialize_servos() first."
            )

        return cfg, state

    def move_servo(self, servo_id: str, angle: int) -> Dict[str, Any]:
        """Validate angle bounds and move one servo immediately."""
        cfg, state = self._get_active_servo(servo_id)
        validated_angle = _validate_angle_value(angle)

        if not (cfg.min_angle <= validated_angle <= cfg.max_angle):
            raise ServoValidationError(
                f"Angle {validated_angle} for '{cfg.servo_id}' is outside safe limits "
                f"[{cfg.min_angle}, {cfg.max_angle}]."
            )

        cmd = f"SERVO_MOVE {cfg.servo_id} {validated_angle}"
        ack = self.hardware.send_command(cmd)
        expected = f"OK:SERVO_MOVE:{cfg.servo_id}:{validated_angle}"
        if ack != expected:
            raise ArduinoCommandError(
                f"Unexpected SERVO_MOVE acknowledgement: expected '{expected}', got '{ack}'."
            )

        state.current_angle = validated_angle
        state.last_ack = ack
        return state.to_dict()

    def pulse_servo(
        self,
        servo_id: str,
        target_angle: int,
        duration_seconds: Optional[float] = None,
        check_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Run one bounded timed pulse on a 360-deg servo, then detach so it stops."""
        cfg, state = self._get_active_servo(servo_id)
        validated_target = _validate_angle_value(target_angle)
        if not (cfg.min_angle <= validated_target <= cfg.max_angle):
            raise ServoValidationError(
                f"Target angle {validated_target} for '{cfg.servo_id}' is outside safe limits "
                f"[{cfg.min_angle}, {cfg.max_angle}]."
            )

        duration = float(duration_seconds) if duration_seconds is not None else cfg.pulse_seconds
        if duration <= 0 or not math.isfinite(duration):
            raise ServoValidationError("duration_seconds must be a positive finite number.")

        init_cmd = (
            f"SERVO_INIT {cfg.servo_id} {cfg.pin} "
            f"{cfg.min_angle} {cfg.max_angle} {validated_target}"
        )
        ack = self.hardware.send_command(init_cmd)
        if not ack.startswith(f"OK:SERVO_INIT:{cfg.servo_id}:"):
            raise ArduinoCommandError(
                f"Unexpected SERVO_INIT acknowledgement from Arduino: '{ack}'."
            )
        state.attached = True
        state.current_angle = validated_target
        state.last_ack = ack

        start_time = self._time_fn()
        try:
            remaining = duration
            while remaining > 0:
                if self._emergency_stopped or (check_stop_fn is not None and check_stop_fn()):
                    self.stop_all_servos()
                    raise ServoEmergencyStopError(
                        f"Timed pulse of '{cfg.servo_id}' aborted by emergency STOP."
                    )
                if (self._time_fn() - start_time) > max(duration * 3.0, 2.0):
                    break
                chunk = min(0.05, remaining)
                self._sleep_fn(chunk)
                remaining -= chunk
        finally:
            if not self._emergency_stopped and self.hardware.is_connected:
                detached = False
                for attempt in range(3):
                    try:
                        stop_ack = self.hardware.send_command(f"SERVO_STOP {cfg.servo_id}")
                        state.attached = False
                        state.stopped = False
                        state.last_ack = stop_ack
                        detached = True
                        break
                    except ArduinoHardwareError:
                        if attempt < 2:
                            self._sleep_fn(0.03)
                if not detached:
                    # Last-resort fail-safe so a 360-deg continuous servo cannot keep spinning.
                    try:
                        stop_ack = self.hardware.stop()
                        state.attached = False
                        state.stopped = True
                        state.last_ack = stop_ack
                        self._emergency_stopped = True
                    except ArduinoHardwareError:
                        pass

        return state.to_dict()

    def move_servo_smoothly(
        self,
        servo_id: str,
        target_angle: int,
        speed_deg_per_sec: Optional[float] = None,
        step_size: int = 1,
        timeout_seconds: Optional[float] = None,
        check_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Move one servo gradually in small increments with timeout and STOP checks."""
        cfg, state = self._get_active_servo(servo_id)
        if cfg.continuous:
            return self.pulse_servo(
                servo_id=cfg.servo_id,
                target_angle=target_angle,
                check_stop_fn=check_stop_fn,
            )
        validated_target = _validate_angle_value(target_angle)
        if not (cfg.min_angle <= validated_target <= cfg.max_angle):
            raise ServoValidationError(
                f"Target angle {validated_target} for '{cfg.servo_id}' is outside safe limits "
                f"[{cfg.min_angle}, {cfg.max_angle}]."
            )

        speed = (
            float(speed_deg_per_sec)
            if speed_deg_per_sec is not None
            else cfg.default_speed_deg_per_sec
        )
        if speed <= 0 or not math.isfinite(speed):
            raise ServoValidationError("speed_deg_per_sec must be a positive finite number.")

        if isinstance(step_size, bool) or not isinstance(step_size, int) or step_size < 1:
            raise ServoValidationError("step_size must be an integer >= 1.")

        timeout = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else self.settings.servo_move_timeout_seconds
        )
        if timeout <= 0 or not math.isfinite(timeout):
            raise ServoValidationError("timeout_seconds must be a positive finite number.")

        current = state.current_angle
        if current == validated_target:
            return self.move_servo(cfg.servo_id, validated_target)

        direction = 1 if validated_target > current else -1
        step_delay = step_size / speed
        start_time = self._time_fn()

        pos = current
        while pos != validated_target:
            if self._emergency_stopped or (check_stop_fn is not None and check_stop_fn()):
                self.stop_all_servos()
                raise ServoEmergencyStopError(
                    f"Smooth movement of '{cfg.servo_id}' aborted by emergency STOP."
                )

            if (self._time_fn() - start_time) > timeout:
                raise ServoTimeoutError(
                    f"Smooth movement of '{cfg.servo_id}' to {validated_target}° "
                    f"exceeded timeout of {timeout:.2f}s."
                )

            next_pos = pos + (direction * step_size)
            if (direction > 0 and next_pos > validated_target) or (
                direction < 0 and next_pos < validated_target
            ):
                next_pos = validated_target

            self.move_servo(cfg.servo_id, next_pos)
            pos = next_pos

            if pos != validated_target and step_delay > 0:
                self._sleep_fn(step_delay)

        return state.to_dict()

    def stop_servo(self, servo_id: str) -> Dict[str, Any]:
        """Safely detach and stop a single initialized servo."""
        norm_id = _normalize_servo_id(servo_id)
        if norm_id not in self._states:
            raise ServoValidationError(
                f"Servo '{norm_id}' is not initialized."
            )

        ack = self.hardware.send_command(f"SERVO_STOP {norm_id}")
        expected = f"OK:SERVO_STOP:{norm_id}"
        if ack != expected:
            raise ArduinoCommandError(
                f"Unexpected SERVO_STOP acknowledgement: expected '{expected}', got '{ack}'."
            )

        state = self._states[norm_id]
        state.attached = False
        state.stopped = True
        state.last_ack = ack
        return state.to_dict()

    def stop_all_servos(self) -> str:
        """Immediately trigger emergency STOP on Arduino and detach all servos."""
        self._emergency_stopped = True
        for state in self._states.values():
            state.attached = False
            state.stopped = True

        ack = self.hardware.stop()
        for state in self._states.values():
            state.last_ack = ack
        return ack

    def get_servo_status(
        self,
        servo_id: Optional[str] = None,
        query_arduino: bool = False,
    ) -> Dict[str, Any]:
        """Return tracked status for one or all servos (and optionally query Arduino)."""
        arduino_ack: Optional[str] = None
        if query_arduino and self.hardware.is_connected:
            arduino_ack = self.hardware.send_command("SERVO_STATUS")

        if servo_id is not None:
            norm_id = _normalize_servo_id(servo_id)
            if norm_id not in self._states:
                raise ServoValidationError(f"Servo '{norm_id}' is not initialized.")
            result: Dict[str, Any] = {
                "emergency_stopped": self._emergency_stopped,
                "servo": self._states[norm_id].to_dict(),
            }
            if arduino_ack is not None:
                result["arduino_status_ack"] = arduino_ack
            return result

        result = {
            "emergency_stopped": self._emergency_stopped,
            "connected": self.hardware.is_connected,
            "servos": {
                sid: state.to_dict() for sid, state in self._states.items()
            },
        }
        if arduino_ack is not None:
            result["arduino_status_ack"] = arduino_ack
        return result


# ---------------------------------------------------------------------------
# Module-level convenience functions (matching Phase 7 public API)
# ---------------------------------------------------------------------------


def initialize_servos(
    controller: ServoController,
    servo_configs: Optional[Sequence[ServoConfig]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Initialize configured servos on the given ServoController."""
    return controller.initialize_servos(servo_configs=servo_configs)


def move_servo(
    controller: ServoController,
    servo_id: str,
    angle: int,
) -> Dict[str, Any]:
    """Move a servo immediately within its configured safe limits."""
    return controller.move_servo(servo_id=servo_id, angle=angle)


def move_servo_smoothly(
    controller: ServoController,
    servo_id: str,
    target_angle: int,
    speed_deg_per_sec: Optional[float] = None,
    step_size: int = 1,
    timeout_seconds: Optional[float] = None,
    check_stop_fn: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Move a servo smoothly at a configurable speed with timeout/STOP checks."""
    return controller.move_servo_smoothly(
        servo_id=servo_id,
        target_angle=target_angle,
        speed_deg_per_sec=speed_deg_per_sec,
        step_size=step_size,
        timeout_seconds=timeout_seconds,
        check_stop_fn=check_stop_fn,
    )


def stop_servo(controller: ServoController, servo_id: str) -> Dict[str, Any]:
    """Stop and detach one servo."""
    return controller.stop_servo(servo_id=servo_id)


def stop_all_servos(controller: ServoController) -> str:
    """Emergency STOP: detach all servos and enter safe idle state."""
    return controller.stop_all_servos()


def get_servo_status(
    controller: ServoController,
    servo_id: Optional[str] = None,
    query_arduino: bool = False,
) -> Dict[str, Any]:
    """Return status for one or all servos."""
    return controller.get_servo_status(servo_id=servo_id, query_arduino=query_arduino)

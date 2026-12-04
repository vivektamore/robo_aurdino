"""High-level validated movement coordinator for EMMA AI Humanoid Robot.

Phase 7: Wraps `ServoController` with strictly whitelisted safe movements
(for example, centering to neutral or running a small unloaded test sweep).
Never accepts arbitrary free-form or AI-generated text as hardware commands.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from hardware.servo_controller import (
    ServoController,
    ServoValidationError,
    get_servo_status,
    move_servo_smoothly,
    stop_all_servos,
)

SUPPORTED_MOVEMENTS = frozenset({"neutral", "test_sweep", "stop"})


class MovementController:
    """Coordinates safe, named servo movement sequences."""

    def __init__(self, servo_controller: ServoController) -> None:
        self.servo_controller = servo_controller

    def _resolve_servo_id(self, servo_id: Optional[str] = None) -> str:
        """Select the explicit servo_id or the single configured servo."""
        if servo_id is not None:
            return servo_id
        status = get_servo_status(self.servo_controller)
        servos = status.get("servos", {})
        if not servos:
            raise ServoValidationError(
                "No servos are initialized. Call initialize_servos() first."
            )
        return next(iter(servos.keys()))

    def move_to_neutral(
        self,
        servo_id: Optional[str] = None,
        speed_deg_per_sec: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Smoothly return the target servo to its configured neutral angle."""
        target_id = self._resolve_servo_id(servo_id)
        info = get_servo_status(self.servo_controller, servo_id=target_id)["servo"]
        return move_servo_smoothly(
            self.servo_controller,
            servo_id=target_id,
            target_angle=int(info["neutral_angle"]),
            speed_deg_per_sec=speed_deg_per_sec,
            timeout_seconds=timeout_seconds,
        )

    def perform_safe_test_sweep(
        self,
        servo_id: Optional[str] = None,
        delta_degrees: int = 15,
        speed_deg_per_sec: Optional[float] = None,
        step_size: int = 2,
        timeout_seconds: Optional[float] = None,
        check_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Perform a small, unloaded test sweep around the neutral angle."""
        if isinstance(delta_degrees, bool) or not isinstance(delta_degrees, int) or delta_degrees <= 0:
            raise ServoValidationError("delta_degrees must be a positive integer.")

        target_id = self._resolve_servo_id(servo_id)
        info = get_servo_status(self.servo_controller, servo_id=target_id)["servo"]
        min_a = int(info["min_angle"])
        max_a = int(info["max_angle"])
        neutral = int(info["neutral_angle"])

        low_target = max(min_a, neutral - delta_degrees)
        high_target = min(max_a, neutral + delta_degrees)

        for angle in (low_target, high_target, neutral):
            move_servo_smoothly(
                self.servo_controller,
                servo_id=target_id,
                target_angle=angle,
                speed_deg_per_sec=speed_deg_per_sec,
                step_size=step_size,
                timeout_seconds=timeout_seconds,
                check_stop_fn=check_stop_fn,
            )

        return get_servo_status(self.servo_controller, servo_id=target_id)

    def emergency_stop(self) -> str:
        """Immediately halt and detach all servos."""
        return stop_all_servos(self.servo_controller)

    def execute_named_movement(
        self,
        movement_name: str,
        servo_id: Optional[str] = None,
    ) -> Any:
        """Execute only a strictly whitelisted movement name (never arbitrary text)."""
        if not isinstance(movement_name, str):
            raise ServoValidationError("Movement name must be a string.")
        cleaned = movement_name.strip().lower()
        if cleaned not in SUPPORTED_MOVEMENTS:
            allowed = ", ".join(sorted(SUPPORTED_MOVEMENTS))
            raise ServoValidationError(
                f"Rejected movement '{movement_name}'. Allowed movements: {allowed}."
            )

        if cleaned == "stop":
            return self.emergency_stop()
        if cleaned == "neutral":
            return self.move_to_neutral(servo_id=servo_id)
        return self.perform_safe_test_sweep(servo_id=servo_id)

    def get_movement_status(self) -> Dict[str, Any]:
        """Return current servo and emergency-stop status."""
        return get_servo_status(self.servo_controller)

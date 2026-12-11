"""High-level validated movement coordinator for EMMA AI Humanoid Robot.

Phase 7: Wraps `ServoController` with strictly whitelisted safe movements
(centering to neutral or running a small unloaded test sweep).

Phase 9 (Part B & D): Adds configurable multi-servo humanoid actions
(`move_left_hand`, `move_right_hand`, `look_left`, `look_right`,
`return_to_neutral`, `stop_all_movements`), prevents conflicting simultaneous
movements, verifies Arduino connection before moving, and ensures STOP
immediately overrides any active movement.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from config.settings import EmmaSettings, load_settings
from hardware.emma_hardware import ArduinoConnectionError
from hardware.servo_controller import (
    ServoConfig,
    ServoController,
    ServoControllerError,
    ServoValidationError,
    get_servo_status,
    move_servo_smoothly,
    stop_all_servos,
)

LEFT_HAND_ID = "LEFT_HAND"
RIGHT_HAND_ID = "RIGHT_HAND"
HEAD_ID = "HEAD"

SUPPORTED_MOVEMENTS = frozenset(
    {
        "neutral",
        "test_sweep",
        "stop",
        "move_left_hand",
        "move_right_hand",
        "look_left",
        "look_right",
        "look_straight",
        "return_to_neutral",
        "wave_hello",
        "wave_both_hands",
        "raise_both_hands",
        "lower_both_hands",
        "dance",
    }
)


class MovementConflictError(ServoControllerError):
    """Raised when a movement is requested while another movement is in progress."""


@dataclass(frozen=True)
class JointMovementTargets:
    """Configurable target angles and speed for EMMA's 3-servo setup."""

    left_hand_angle: int = 120
    right_hand_angle: int = 60
    head_left_angle: int = 120
    head_right_angle: int = 60
    speed_deg_per_sec: float = 30.0
    timeout_seconds: float = 5.0
    step_size: int = 2

    @classmethod
    def from_settings(cls, settings: EmmaSettings) -> "JointMovementTargets":
        """Build configurable joint targets from `EmmaSettings`."""
        return cls(
            left_hand_angle=settings.left_hand_active_angle,
            right_hand_angle=settings.right_hand_active_angle,
            head_left_angle=settings.head_left_angle,
            head_right_angle=settings.head_right_angle,
            speed_deg_per_sec=settings.servo_default_speed,
            timeout_seconds=settings.servo_move_timeout_seconds,
        )


def build_joint_servo_configs(settings: Optional[EmmaSettings] = None) -> List[ServoConfig]:
    """Build ServoConfig entries only for joints with explicitly configured pins."""
    cfg = settings if settings is not None else load_settings()
    configs: List[ServoConfig] = []

    if cfg.left_hand_pin is not None:
        configs.append(
            ServoConfig(
                servo_id=LEFT_HAND_ID,
                pin=cfg.left_hand_pin,
                min_angle=cfg.left_hand_min_angle,
                max_angle=cfg.left_hand_max_angle,
                neutral_angle=cfg.left_hand_neutral_angle,
                default_speed_deg_per_sec=cfg.servo_default_speed,
                continuous=cfg.left_hand_continuous,
                pulse_seconds=cfg.left_hand_pulse_seconds,
            )
        )
    if cfg.right_hand_pin is not None:
        configs.append(
            ServoConfig(
                servo_id=RIGHT_HAND_ID,
                pin=cfg.right_hand_pin,
                min_angle=cfg.right_hand_min_angle,
                max_angle=cfg.right_hand_max_angle,
                neutral_angle=cfg.right_hand_neutral_angle,
                default_speed_deg_per_sec=cfg.servo_default_speed,
                continuous=cfg.right_hand_continuous,
                pulse_seconds=cfg.right_hand_pulse_seconds,
            )
        )
    if cfg.head_pin is not None:
        configs.append(
            ServoConfig(
                servo_id=HEAD_ID,
                pin=cfg.head_pin,
                min_angle=cfg.head_min_angle,
                max_angle=cfg.head_max_angle,
                neutral_angle=cfg.head_neutral_angle,
                default_speed_deg_per_sec=cfg.servo_default_speed,
                continuous=cfg.head_continuous,
                pulse_seconds=cfg.head_pulse_seconds,
            )
        )
    return configs


class MovementController:
    """Coordinates safe, named servo movement sequences."""

    def __init__(
        self,
        servo_controller: ServoController,
        settings: Optional[EmmaSettings] = None,
        targets: Optional[JointMovementTargets] = None,
    ) -> None:
        self.servo_controller = servo_controller
        self.settings = settings if settings is not None else servo_controller.settings
        self.targets = (
            targets
            if targets is not None
            else JointMovementTargets.from_settings(self.settings)
        )
        self._move_lock = threading.Lock()
        self._stop_requested = False

    def _ensure_connected(self) -> None:
        """Stop immediately and raise if Arduino USB serial is disconnected."""
        if not self.servo_controller.hardware.is_connected:
            raise ArduinoConnectionError(
                "Arduino is disconnected. Movement commands cannot be sent."
            )

    def _acquire_movement_lock(self) -> None:
        """Prevent conflicting movements from running simultaneously."""
        if not self._move_lock.acquire(blocking=False):
            raise MovementConflictError(
                "Another movement is already in progress. Wait or issue STOP first."
            )

    def _should_abort(self, extra_check: Optional[Callable[[], bool]] = None) -> bool:
        """Return True if STOP was requested or caller abort check triggered."""
        if self._stop_requested or self.servo_controller.emergency_stopped:
            return True
        if extra_check is not None and extra_check():
            return True
        return False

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

    def _move_joint(
        self,
        servo_id: str,
        target_angle: int,
        speed_deg_per_sec: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        check_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Safely move one named joint within configured bounds under lock."""
        self._ensure_connected()
        self._acquire_movement_lock()
        try:
            self._stop_requested = False
            return move_servo_smoothly(
                self.servo_controller,
                servo_id=servo_id,
                target_angle=target_angle,
                speed_deg_per_sec=(
                    speed_deg_per_sec
                    if speed_deg_per_sec is not None
                    else self.targets.speed_deg_per_sec
                ),
                step_size=self.targets.step_size,
                timeout_seconds=(
                    timeout_seconds
                    if timeout_seconds is not None
                    else self.targets.timeout_seconds
                ),
                check_stop_fn=lambda: self._should_abort(check_stop_fn),
            )
        finally:
            self._move_lock.release()

    def move_left_hand(
        self,
        angle: Optional[int] = None,
        speed_deg_per_sec: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        check_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Move EMMA's left-hand servo to the configured or requested angle."""
        target = angle if angle is not None else self.targets.left_hand_angle
        return self._move_joint(
            LEFT_HAND_ID,
            target_angle=target,
            speed_deg_per_sec=speed_deg_per_sec,
            timeout_seconds=timeout_seconds,
            check_stop_fn=check_stop_fn,
        )

    def move_right_hand(
        self,
        angle: Optional[int] = None,
        speed_deg_per_sec: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        check_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Move EMMA's right-hand servo to the configured or requested angle."""
        target = angle if angle is not None else self.targets.right_hand_angle
        return self._move_joint(
            RIGHT_HAND_ID,
            target_angle=target,
            speed_deg_per_sec=speed_deg_per_sec,
            timeout_seconds=timeout_seconds,
            check_stop_fn=check_stop_fn,
        )

    def look_left(
        self,
        angle: Optional[int] = None,
        speed_deg_per_sec: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        check_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Turn EMMA's head servo to the configured left angle."""
        target = angle if angle is not None else self.targets.head_left_angle
        return self._move_joint(
            HEAD_ID,
            target_angle=target,
            speed_deg_per_sec=speed_deg_per_sec,
            timeout_seconds=timeout_seconds,
            check_stop_fn=check_stop_fn,
        )

    def look_right(
        self,
        angle: Optional[int] = None,
        speed_deg_per_sec: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        check_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Turn EMMA's head servo to the configured right angle."""
        target = angle if angle is not None else self.targets.head_right_angle
        return self._move_joint(
            HEAD_ID,
            target_angle=target,
            speed_deg_per_sec=speed_deg_per_sec,
            timeout_seconds=timeout_seconds,
            check_stop_fn=check_stop_fn,
        )

    def look_straight(
        self,
        speed_deg_per_sec: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        check_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Return EMMA's head servo to its configured straight/neutral angle."""
        self._ensure_connected()
        status = get_servo_status(self.servo_controller)
        servos = status.get("servos", {})
        target_id = HEAD_ID if HEAD_ID in servos else self._resolve_servo_id(None)
        neutral = int(servos[target_id]["neutral_angle"])
        return self._move_joint(
            target_id,
            target_angle=neutral,
            speed_deg_per_sec=speed_deg_per_sec,
            timeout_seconds=timeout_seconds,
            check_stop_fn=check_stop_fn,
        )

    def return_to_neutral(
        self,
        speed_deg_per_sec: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        check_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Smoothly return all initialized servos to their configured neutral angles."""
        self._ensure_connected()
        status = get_servo_status(self.servo_controller)
        servos = status.get("servos", {})
        if not servos:
            raise ServoValidationError(
                "No servos are initialized. Call initialize_servos() first."
            )

        self._acquire_movement_lock()
        try:
            self._stop_requested = False
            results: Dict[str, Any] = {}
            for sid, info in servos.items():
                if info.get("continuous"):
                    if info.get("attached"):
                        self.servo_controller.hardware.send_command(f"SERVO_STOP {sid}")
                    results[sid] = get_servo_status(self.servo_controller, servo_id=sid)["servo"]
                    continue
                results[sid] = move_servo_smoothly(
                    self.servo_controller,
                    servo_id=sid,
                    target_angle=int(info["neutral_angle"]),
                    speed_deg_per_sec=(
                        speed_deg_per_sec
                        if speed_deg_per_sec is not None
                        else self.targets.speed_deg_per_sec
                    ),
                    step_size=self.targets.step_size,
                    timeout_seconds=(
                        timeout_seconds
                        if timeout_seconds is not None
                        else self.targets.timeout_seconds
                    ),
                    check_stop_fn=lambda: self._should_abort(check_stop_fn),
                )
            return results
        finally:
            self._move_lock.release()

    def stop_all_movements(self) -> str:
        """Emergency STOP: interrupt any movement and detach all servos immediately."""
        self._stop_requested = True
        return stop_all_servos(self.servo_controller)

    def move_to_neutral(
        self,
        servo_id: Optional[str] = None,
        speed_deg_per_sec: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Smoothly return one target servo to its configured neutral angle."""
        target_id = self._resolve_servo_id(servo_id)
        info = get_servo_status(self.servo_controller, servo_id=target_id)["servo"]
        return self._move_joint(
            target_id,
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

        self._ensure_connected()
        target_id = self._resolve_servo_id(servo_id)
        info = get_servo_status(self.servo_controller, servo_id=target_id)["servo"]
        min_a = int(info["min_angle"])
        max_a = int(info["max_angle"])
        neutral = int(info["neutral_angle"])

        low_target = max(min_a, neutral - delta_degrees)
        high_target = min(max_a, neutral + delta_degrees)

        self._acquire_movement_lock()
        try:
            self._stop_requested = False
            for angle in (low_target, high_target, neutral):
                move_servo_smoothly(
                    self.servo_controller,
                    servo_id=target_id,
                    target_angle=angle,
                    speed_deg_per_sec=speed_deg_per_sec,
                    step_size=step_size,
                    timeout_seconds=timeout_seconds,
                    check_stop_fn=lambda: self._should_abort(check_stop_fn),
                )
        finally:
            self._move_lock.release()

        return get_servo_status(self.servo_controller, servo_id=target_id)

    def wave_hello(
        self,
        servo_id: Optional[str] = None,
        waves: Optional[int] = None,
        speed_deg_per_sec: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        check_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Perform a friendly hand wave within safe limits and stop cleanly."""
        if waves is not None and (
            isinstance(waves, bool) or not isinstance(waves, int) or waves < 1 or waves > 4
        ):
            raise ServoValidationError("waves must be an integer between 1 and 4.")

        self._ensure_connected()
        status = get_servo_status(self.servo_controller)
        servos = status.get("servos", {})
        if not servos:
            raise ServoValidationError(
                "No servos are initialized. Call initialize_servos() first."
            )

        if servo_id is not None:
            target_id = servo_id
        elif LEFT_HAND_ID in servos:
            target_id = LEFT_HAND_ID
        elif RIGHT_HAND_ID in servos:
            target_id = RIGHT_HAND_ID
        else:
            target_id = self._resolve_servo_id(None)

        info = get_servo_status(self.servo_controller, servo_id=target_id)["servo"]
        min_a = int(info["min_angle"])
        max_a = int(info["max_angle"])
        neutral = int(info["neutral_angle"])
        is_continuous = bool(info.get("continuous"))
        wave_cycles = waves if waves is not None else (1 if is_continuous else 2)

        if target_id == LEFT_HAND_ID:
            active = max(min_a, min(max_a, self.targets.left_hand_angle))
        elif target_id == RIGHT_HAND_ID:
            active = max(min_a, min(max_a, self.targets.right_hand_angle))
        else:
            active = min(max_a, neutral + 20)
            if active == neutral:
                active = max(min_a, neutral - 20)

        move_speed = (
            speed_deg_per_sec
            if speed_deg_per_sec is not None
            else max(self.targets.speed_deg_per_sec, 45.0)
        )
        move_timeout = (
            timeout_seconds if timeout_seconds is not None else self.targets.timeout_seconds
        )

        self._acquire_movement_lock()
        try:
            self._stop_requested = False
            if is_continuous:
                reverse = max(min_a, min(max_a, (2 * neutral) - active))
                for _ in range(wave_cycles):
                    for angle in (active, reverse):
                        self.servo_controller.pulse_servo(
                            servo_id=target_id,
                            target_angle=angle,
                            check_stop_fn=lambda: self._should_abort(check_stop_fn),
                        )
                        self.servo_controller._sleep_fn(0.08)
            else:
                for _ in range(wave_cycles):
                    for angle in (active, neutral):
                        move_servo_smoothly(
                            self.servo_controller,
                            servo_id=target_id,
                            target_angle=angle,
                            speed_deg_per_sec=move_speed,
                            step_size=self.targets.step_size,
                            timeout_seconds=move_timeout,
                            check_stop_fn=lambda: self._should_abort(check_stop_fn),
                        )
        finally:
            self._move_lock.release()

        return get_servo_status(self.servo_controller, servo_id=target_id)

    def wave_both_hands(
        self,
        waves: Optional[int] = None,
        speed_deg_per_sec: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        check_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Wave both initialized hand servos within safe bounds and stop cleanly."""
        if waves is not None and (
            isinstance(waves, bool) or not isinstance(waves, int) or waves < 1 or waves > 4
        ):
            raise ServoValidationError("waves must be an integer between 1 and 4.")

        self._ensure_connected()
        servos = get_servo_status(self.servo_controller).get("servos", {})
        hand_ids = [sid for sid in (LEFT_HAND_ID, RIGHT_HAND_ID) if sid in servos]
        if not hand_ids:
            hand_ids = [self._resolve_servo_id(None)]

        move_speed = (
            speed_deg_per_sec
            if speed_deg_per_sec is not None
            else max(self.targets.speed_deg_per_sec, 45.0)
        )
        move_timeout = (
            timeout_seconds if timeout_seconds is not None else self.targets.timeout_seconds
        )

        self._acquire_movement_lock()
        try:
            self._stop_requested = False
            for sid in hand_ids:
                info = servos[sid]
                min_a = int(info["min_angle"])
                max_a = int(info["max_angle"])
                neutral = int(info["neutral_angle"])
                is_continuous = bool(info.get("continuous"))
                wave_cycles = waves if waves is not None else (1 if is_continuous else 2)
                active = (
                    self.targets.left_hand_angle
                    if sid == LEFT_HAND_ID
                    else self.targets.right_hand_angle
                )
                active = max(min_a, min(max_a, active))
                for _ in range(wave_cycles):
                    if is_continuous:
                        reverse = max(min_a, min(max_a, (2 * neutral) - active))
                        for angle in (active, reverse):
                            self.servo_controller.pulse_servo(
                                servo_id=sid,
                                target_angle=angle,
                                check_stop_fn=lambda: self._should_abort(check_stop_fn),
                            )
                            self.servo_controller._sleep_fn(0.08)
                    else:
                        for angle in (active, neutral):
                            move_servo_smoothly(
                                self.servo_controller,
                                servo_id=sid,
                                target_angle=angle,
                                speed_deg_per_sec=move_speed,
                                step_size=self.targets.step_size,
                                timeout_seconds=move_timeout,
                                check_stop_fn=lambda: self._should_abort(check_stop_fn),
                            )
        finally:
            self._move_lock.release()

        return get_servo_status(self.servo_controller)

    def set_both_hands_pose(
        self,
        raised: bool = True,
        speed_deg_per_sec: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        check_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Raise (`raised=True`) or lower (`raised=False`) both hands safely and stop."""
        self._ensure_connected()
        servos = get_servo_status(self.servo_controller).get("servos", {})
        hand_ids = [sid for sid in (LEFT_HAND_ID, RIGHT_HAND_ID) if sid in servos]
        if not hand_ids:
            hand_ids = [self._resolve_servo_id(None)]

        move_speed = (
            speed_deg_per_sec
            if speed_deg_per_sec is not None
            else max(self.targets.speed_deg_per_sec, 45.0)
        )
        move_timeout = (
            timeout_seconds if timeout_seconds is not None else self.targets.timeout_seconds
        )

        self._acquire_movement_lock()
        try:
            self._stop_requested = False
            for sid in hand_ids:
                info = servos[sid]
                min_a = int(info["min_angle"])
                max_a = int(info["max_angle"])
                neutral = int(info["neutral_angle"])
                active = (
                    self.targets.left_hand_angle
                    if sid == LEFT_HAND_ID
                    else self.targets.right_hand_angle
                )
                active = max(min_a, min(max_a, active))
                if info.get("continuous"):
                    target = active if raised else max(min_a, min(max_a, (2 * neutral) - active))
                    self.servo_controller.pulse_servo(
                        servo_id=sid,
                        target_angle=target,
                        check_stop_fn=lambda: self._should_abort(check_stop_fn),
                    )
                    self.servo_controller._sleep_fn(0.06)
                else:
                    target = active if raised else neutral
                    move_servo_smoothly(
                        self.servo_controller,
                        servo_id=sid,
                        target_angle=target,
                        speed_deg_per_sec=move_speed,
                        step_size=self.targets.step_size,
                        timeout_seconds=move_timeout,
                        check_stop_fn=lambda: self._should_abort(check_stop_fn),
                    )
        finally:
            self._move_lock.release()

        return get_servo_status(self.servo_controller)

    def dance_routine(
        self,
        beats: int = 2,
        speed_deg_per_sec: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        check_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Perform a gentle bounded head+hand dance inside calibrated limits."""
        self._ensure_connected()
        total_beats = max(1, min(3, int(beats)))
        servos = get_servo_status(self.servo_controller).get("servos", {})
        hand_ids = [sid for sid in (LEFT_HAND_ID, RIGHT_HAND_ID) if sid in servos]
        has_head = HEAD_ID in servos
        if not hand_ids and not has_head:
            return servos

        move_speed = (
            speed_deg_per_sec
            if speed_deg_per_sec is not None
            else max(self.targets.speed_deg_per_sec, 48.0)
        )
        move_timeout = (
            timeout_seconds if timeout_seconds is not None else self.targets.timeout_seconds
        )

        self._acquire_movement_lock()
        try:
            self._stop_requested = False
            head_info = servos.get(HEAD_ID) if has_head else None
            head_neutral = int(head_info["neutral_angle"]) if head_info else 90
            head_min = int(head_info["min_angle"]) if head_info else head_neutral
            head_max = int(head_info["max_angle"]) if head_info else head_neutral
            sway_left = max(head_min, min(head_max, head_neutral + 12))
            sway_right = max(head_min, min(head_max, head_neutral - 12))

            for beat_idx in range(total_beats):
                if self._should_abort(check_stop_fn):
                    break

                if head_info is not None and not head_info.get("continuous"):
                    head_target = sway_left if (beat_idx % 2 == 0) else sway_right
                    move_servo_smoothly(
                        self.servo_controller,
                        servo_id=HEAD_ID,
                        target_angle=head_target,
                        speed_deg_per_sec=move_speed,
                        step_size=self.targets.step_size,
                        timeout_seconds=move_timeout,
                        check_stop_fn=lambda: self._should_abort(check_stop_fn),
                    )

                for sid in hand_ids:
                    if self._should_abort(check_stop_fn):
                        break
                    info = servos[sid]
                    min_a = int(info["min_angle"])
                    max_a = int(info["max_angle"])
                    neutral = int(info["neutral_angle"])
                    active = (
                        self.targets.left_hand_angle
                        if sid == LEFT_HAND_ID
                        else self.targets.right_hand_angle
                    )
                    active = max(min_a, min(max_a, active))
                    reverse = max(min_a, min(max_a, (2 * neutral) - active))
                    if info.get("continuous"):
                        step_angle = active if (beat_idx % 2 == 0) else reverse
                        self.servo_controller.pulse_servo(
                            servo_id=sid,
                            target_angle=step_angle,
                            check_stop_fn=lambda: self._should_abort(check_stop_fn),
                        )
                        self.servo_controller._sleep_fn(0.06)
                    else:
                        step_angle = active if (beat_idx % 2 == 0) else neutral
                        move_servo_smoothly(
                            self.servo_controller,
                            servo_id=sid,
                            target_angle=step_angle,
                            speed_deg_per_sec=move_speed,
                            step_size=self.targets.step_size,
                            timeout_seconds=move_timeout,
                            check_stop_fn=lambda: self._should_abort(check_stop_fn),
                        )

            if head_info is not None and not head_info.get("continuous") and not self._should_abort(check_stop_fn):
                move_servo_smoothly(
                    self.servo_controller,
                    servo_id=HEAD_ID,
                    target_angle=head_neutral,
                    speed_deg_per_sec=move_speed,
                    step_size=self.targets.step_size,
                    timeout_seconds=move_timeout,
                    check_stop_fn=lambda: self._should_abort(check_stop_fn),
                )
        finally:
            self._move_lock.release()

        return get_servo_status(self.servo_controller)

    def emergency_stop(self) -> str:
        """Immediately halt and detach all servos."""
        return self.stop_all_movements()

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
            return self.stop_all_movements()
        if cleaned == "neutral":
            return self.move_to_neutral(servo_id=servo_id)
        if cleaned == "return_to_neutral":
            return self.return_to_neutral()
        if cleaned == "move_left_hand":
            return self.move_left_hand()
        if cleaned == "move_right_hand":
            return self.move_right_hand()
        if cleaned == "look_left":
            return self.look_left()
        if cleaned == "look_right":
            return self.look_right()
        if cleaned == "look_straight":
            return self.look_straight()
        if cleaned == "wave_hello":
            return self.wave_hello(servo_id=servo_id)
        if cleaned == "wave_both_hands":
            return self.wave_both_hands()
        if cleaned == "raise_both_hands":
            return self.set_both_hands_pose(raised=True)
        if cleaned == "lower_both_hands":
            return self.set_both_hands_pose(raised=False)
        if cleaned == "dance":
            return self.dance_routine()
        return self.perform_safe_test_sweep(servo_id=servo_id)

    def get_movement_status(self) -> Dict[str, Any]:
        """Return current servo and emergency-stop status."""
        return get_servo_status(self.servo_controller)


# ---------------------------------------------------------------------------
# Module-level convenience functions (matching Phase 9 public API)
# ---------------------------------------------------------------------------


def move_left_hand(
    controller: MovementController,
    angle: Optional[int] = None,
) -> Dict[str, Any]:
    """Move EMMA's left hand via the given MovementController."""
    return controller.move_left_hand(angle=angle)


def move_right_hand(
    controller: MovementController,
    angle: Optional[int] = None,
) -> Dict[str, Any]:
    """Move EMMA's right hand via the given MovementController."""
    return controller.move_right_hand(angle=angle)


def look_left(
    controller: MovementController,
    angle: Optional[int] = None,
) -> Dict[str, Any]:
    """Turn EMMA's head left via the given MovementController."""
    return controller.look_left(angle=angle)


def look_right(
    controller: MovementController,
    angle: Optional[int] = None,
) -> Dict[str, Any]:
    """Turn EMMA's head right via the given MovementController."""
    return controller.look_right(angle=angle)


def return_to_neutral(controller: MovementController) -> Dict[str, Any]:
    """Return all initialized joints to their configured neutral angles."""
    return controller.return_to_neutral()


def stop_all_movements(controller: MovementController) -> str:
    """Emergency STOP all movements immediately."""
    return controller.stop_all_movements()


def wave_hello(
    controller: MovementController,
    servo_id: Optional[str] = None,
    waves: Optional[int] = None,
) -> Dict[str, Any]:
    """Perform a friendly hand wave via the given MovementController."""
    return controller.wave_hello(servo_id=servo_id, waves=waves)


def look_straight(controller: MovementController) -> Dict[str, Any]:
    """Center EMMA's head servo to look straight ahead."""
    return controller.look_straight()


def wave_both_hands(controller: MovementController, waves: Optional[int] = None) -> Dict[str, Any]:
    """Wave both hands via the given MovementController."""
    return controller.wave_both_hands(waves=waves)

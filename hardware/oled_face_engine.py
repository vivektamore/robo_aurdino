"""Animated OLED facial expression, state mapping, and safety override engine.

Coordinates EMMA's 128x64 SSD1306 eye expressions (`NORMAL`, `HAPPY`, `CURIOUS`,
`LISTENING`, `THINKING`, `ALERT`, `CONFUSED`, `SLEEP`) on top of `DisplayController`
without blocking voice recognition, vision loops, or emergency STOP handling.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from hardware.display_controller import DisplayController, DisplayControllerError
from hardware.emma_hardware import ArduinoHardwareError
from hardware.sensor_controller import CRITICAL_PROXIMITY_CM, NEARBY_CM, classify_distance

EMOTION_TO_EXPRESSION: Dict[str, str] = {
    "calm": "NORMAL",
    "happy": "HAPPY",
    "curious": "CURIOUS",
    "alert": "ALERT",
    "helpful": "NORMAL",
}

VOICE_STATE_TO_EXPRESSION: Dict[str, str] = {
    "WAITING": "NORMAL",
    "LISTENING": "LISTENING",
    "THINKING": "THINKING",
    "SPEAKING": "NORMAL",
    "CONFUSED": "CONFUSED",
    "HELLO": "HAPPY",
    "STOP": "ALERT",
    "SLEEP": "SLEEP",
    "HANDS_UP": "HANDS_UP",
    "BULLET": "BULLET",
    "CRACK": "CRACK",
    "RPS_ROCK": "RPS_ROCK",
    "RPS_PAPER": "RPS_PAPER",
    "RPS_SCISSORS": "RPS_SCISSORS",
    "EXERCISE": "EXERCISE",
    "TEA_TIME": "TEA_TIME",
    "READING": "READING",
    "EATING": "EATING",
    "PAINTING": "PAINTING",
    "WATCH_TV": "WATCH_TV",
    "MUSIC": "MUSIC",
}

LEGACY_EXPR_FALLBACK: Dict[str, str] = {
    "HANDS_UP": "ALERT",
    "BULLET": "ALERT",
    "CRACK": "CONFUSED",
    "RPS_ROCK": "CURIOUS",
    "RPS_PAPER": "HAPPY",
    "RPS_SCISSORS": "CURIOUS",
    "EXERCISE": "CURIOUS",
    "TEA_TIME": "HAPPY",
    "READING": "THINKING",
    "EATING": "HAPPY",
    "PAINTING": "HAPPY",
    "WATCH_TV": "CURIOUS",
    "MUSIC": "HAPPY",
}


def emotion_to_expression(emotion: str) -> str:
    """Map an `EmmaEmotion` state label to an OLED eye expression."""
    cleaned = str(emotion).strip().lower()
    return EMOTION_TO_EXPRESSION.get(cleaned, "NORMAL")


def voice_state_to_expression(voice_state: str, emotion: str = "calm") -> str:
    """Map a voice pipeline state + active emotion to an OLED eye expression."""
    state_key = str(voice_state).strip().upper()
    if state_key == "SPEAKING":
        emo = str(emotion).strip().lower()
        if emo == "happy":
            return "HAPPY"
        if emo == "curious":
            return "CURIOUS"
        if emo == "alert":
            return "ALERT"
        return "NORMAL"
    if state_key == "WAITING":
        emo = str(emotion).strip().lower()
        if emo in ("happy", "curious", "alert"):
            return emotion_to_expression(emo)
        return "NORMAL"
    return VOICE_STATE_TO_EXPRESSION.get(state_key, emotion_to_expression(emotion))


def resolve_distance_display_state(
    distance_cm: Optional[float],
    valid_reading: bool = True,
    warning_cm: float = 25.0,
) -> Dict[str, Any]:
    """Resolve OLED expression and safety strip indicators from HC-SR04 distance."""
    if not valid_reading or distance_cm is None:
        return {
            "zone": "SENSOR_ERROR",
            "expression": "ALERT",
            "obstacle_warning": True,
            "movement_blocked": True,
            "warn_field": "SENSOR_ERR",
            "mode_field": "SENSOR_ERR",
            "dist_text": "--",
        }

    zone_info = classify_distance(distance_cm)
    if zone_info["zone"] == "SENSOR_ERROR":
        return {
            "zone": "SENSOR_ERROR",
            "expression": "ALERT",
            "obstacle_warning": True,
            "movement_blocked": True,
            "warn_field": "SENSOR_ERR",
            "mode_field": "SENSOR_ERR",
            "dist_text": "--",
        }

    dist = float(distance_cm)
    if dist < CRITICAL_PROXIMITY_CM:
        return {
            "zone": "CRITICAL",
            "expression": "ALERT",
            "obstacle_warning": True,
            "movement_blocked": True,
            "warn_field": "CRITICAL",
            "mode_field": "OBSTACLE",
            "dist_text": f"{dist:.1f} cm",
        }
    if dist <= float(warning_cm):
        return {
            "zone": zone_info["zone"],
            "expression": "ALERT",
            "obstacle_warning": True,
            "movement_blocked": False,
            "warn_field": "OBSTACLE!",
            "mode_field": "OBSTACLE",
            "dist_text": f"{dist:.1f} cm",
        }
    if dist <= NEARBY_CM:
        return {
            "zone": "NEARBY",
            "expression": "NORMAL",
            "obstacle_warning": False,
            "movement_blocked": False,
            "warn_field": "NEAR",
            "mode_field": None,
            "dist_text": f"{dist:.1f} cm",
        }
    return {
        "zone": zone_info["zone"],
        "expression": "NORMAL",
        "obstacle_warning": False,
        "movement_blocked": False,
        "warn_field": "CLEAR",
        "mode_field": None,
        "dist_text": f"{dist:.1f} cm",
    }


@dataclass(frozen=True)
class FaceSnapshot:
    """Resolved face expression state produced by `OledFaceEngine`."""

    expression: str
    gaze: str
    voice_state: str
    emotion: str
    safety_override: bool
    sleeping: bool


class OledFaceEngine:
    """Non-blocking manager syncing emotion, voice, vision, and safety to the OLED."""

    def __init__(
        self,
        display_controller: Optional[DisplayController] = None,
        clock_fn: Callable[[], float] = time.monotonic,
        stop_alert_seconds: float = 2.0,
        confused_seconds: float = 2.5,
        idle_sleep_seconds: Optional[float] = None,
        greeting_cooldown_seconds: float = 30.0,
        return_absence_seconds: float = 5.0,
        auto_blink_seconds: float = 4.0,
    ) -> None:
        self.display_controller = display_controller
        self._clock_fn = clock_fn
        self.stop_alert_seconds = max(0.2, float(stop_alert_seconds))
        self.confused_seconds = max(0.2, float(confused_seconds))
        self.idle_sleep_seconds = idle_sleep_seconds
        self.greeting_cooldown_seconds = max(0.0, float(greeting_cooldown_seconds))
        self.return_absence_seconds = max(0.0, float(return_absence_seconds))
        self.auto_blink_seconds = max(0.5, float(auto_blink_seconds))

        now = self._clock_fn()
        self._voice_state: str = "WAITING"
        self._emotion: str = "calm"
        self._gaze: str = "CENTER"
        self._safety_alert: bool = False
        self._sensor_error: bool = False
        self._sleeping: bool = False
        self._stop_alert_until: float = 0.0
        self._temp_expression: Optional[str] = None
        self._temp_until: float = 0.0
        self._activity_expression: Optional[str] = None
        self._activity_until: float = 0.0
        self._last_activity_at: float = now
        self._next_blink_at: float = now + self.auto_blink_seconds
        self._last_greeted: Dict[str, float] = {}
        self._absent_since: Dict[str, float] = {}
        self._last_synced_face: Optional[Tuple[str, str]] = None
        self._last_error: str = ""

    def _mark_activity(self) -> None:
        self._last_activity_at = self._clock_fn()
        self._sleeping = False

    def set_emotion(self, emotion: str, sync_now: bool = True) -> FaceSnapshot:
        """Update tracked emotion state and refresh OLED eyes when appropriate."""
        self._emotion = str(emotion).strip().lower() or "calm"
        if sync_now:
            self.sync()
        return self.get_snapshot()

    def set_voice_state(
        self,
        voice_state: str,
        emotion: Optional[str] = None,
        gaze: Optional[str] = None,
        sync_now: bool = True,
    ) -> FaceSnapshot:
        """Update active voice interaction state without blocking."""
        self._mark_activity()
        norm_state = str(voice_state).strip().upper() or "WAITING"
        self._voice_state = norm_state
        if emotion is not None:
            self._emotion = str(emotion).strip().lower() or "calm"
        if gaze is not None:
            self._gaze = str(gaze).strip().upper()
        elif norm_state in ("WAITING", "LISTENING"):
            self._gaze = "CENTER"

        now = self._clock_fn()
        if norm_state == "STOP":
            self._stop_alert_until = now + self.stop_alert_seconds
            self._temp_expression = None
            self._temp_until = 0.0
            self._activity_expression = None
            self._activity_until = 0.0
        elif norm_state == "CONFUSED":
            self._temp_expression = "CONFUSED"
            self._temp_until = now + self.confused_seconds
        elif norm_state == "HELLO":
            self._temp_expression = "HAPPY"
            self._temp_until = now + self.confused_seconds
        elif norm_state == "SLEEP":
            self._sleeping = True
            self._temp_expression = None
            self._temp_until = 0.0
        else:
            self._temp_expression = None
            self._temp_until = 0.0

        if sync_now:
            self.sync()
        return self.get_snapshot()

    def set_gaze(self, gaze: str, sync_now: bool = True) -> FaceSnapshot:
        """Align OLED gaze ('LEFT', 'RIGHT', 'CENTER') with head motion."""
        self._gaze = str(gaze).strip().upper() or "CENTER"
        if sync_now:
            self.sync()
        return self.get_snapshot()

    def set_sleep(self, sleeping: bool = True, sync_now: bool = True) -> FaceSnapshot:
        """Enter or wake from closed-eye SLEEP expression."""
        self._sleeping = bool(sleeping)
        if self._sleeping:
            self._stop_alert_until = 0.0
            self._temp_expression = None
            self._temp_until = 0.0
            self._activity_expression = None
            self._activity_until = 0.0
        else:
            self._last_activity_at = self._clock_fn()
        if sync_now:
            self.sync()
        return self.get_snapshot()

    def set_activity(
        self,
        expression: str,
        duration_seconds: float = 12.0,
        sync_now: bool = True,
    ) -> FaceSnapshot:
        """Show a voice-triggered OLED screen animation across SPEAKING/LISTENING turns."""
        self._mark_activity()
        norm_expr = str(expression).strip().upper()
        self._activity_expression = norm_expr
        self._activity_until = self._clock_fn() + max(0.5, float(duration_seconds))
        self._temp_expression = None
        self._temp_until = 0.0
        if sync_now:
            self.sync()
        return self.get_snapshot()

    def clear_activity(self, sync_now: bool = False) -> None:
        """Clear any active voice-triggered activity animation."""
        self._activity_expression = None
        self._activity_until = 0.0
        if sync_now:
            self.sync()

    def has_active_activity(self) -> bool:
        """Return True while a voice-triggered OLED activity animation is active."""
        if self._activity_expression is None:
            return False
        if self._clock_fn() < self._activity_until:
            return True
        self._activity_expression = None
        self._activity_until = 0.0
        return False

    def update_safety_state(
        self,
        obstacle_alert: bool = False,
        sensor_error: bool = False,
        sync_now: bool = True,
    ) -> FaceSnapshot:
        """Apply or clear high-priority ultrasonic safety override."""
        self._sensor_error = bool(sensor_error)
        self._safety_alert = bool(obstacle_alert) or self._sensor_error
        if sync_now:
            self.sync()
        return self.get_snapshot()

    def update_present_faces(self, present_names: Sequence[str]) -> None:
        """Reset greeting cooldown once a previously greeted person leaves and stays away."""
        now = self._clock_fn()
        present_keys = {
            str(n).strip().lower()
            for n in present_names
            if str(n).strip() and str(n).strip().lower() != "unknown"
        }
        for key in present_keys:
            self._absent_since.pop(key, None)

        for key in list(self._last_greeted.keys()):
            if key in present_keys:
                continue
            absent_at = self._absent_since.get(key)
            if absent_at is None:
                self._absent_since[key] = now
            elif (now - absent_at) >= self.return_absence_seconds:
                self._last_greeted.pop(key, None)
                self._absent_since.pop(key, None)

    def should_greet_person(self, name: str) -> bool:
        """Return True if a recognized person has passed the greeting cooldown."""
        clean = str(name).strip()
        if not clean or clean.lower() == "unknown":
            return False
        now = self._clock_fn()
        key = clean.lower()
        self._absent_since.pop(key, None)
        last = self._last_greeted.get(key)
        if last is not None and (now - last) < self.greeting_cooldown_seconds:
            return False
        self._last_greeted[key] = now
        return True

    def resolve_desired_face(self) -> Tuple[str, str]:
        """Compute `(expression, gaze)` according to strict safety/state priority."""
        now = self._clock_fn()

        if self._safety_alert or self._sensor_error:
            return ("ALERT", "CENTER")

        if self._stop_alert_until > 0.0:
            if now < self._stop_alert_until:
                return ("ALERT", "CENTER")
            self._stop_alert_until = 0.0
            if self._voice_state == "STOP":
                self._voice_state = "WAITING"

        if self._sleeping:
            return ("SLEEP", "CENTER")

        if (
            self.idle_sleep_seconds is not None
            and self._voice_state == "WAITING"
            and (now - self._last_activity_at) >= self.idle_sleep_seconds
        ):
            self._sleeping = True
            return ("SLEEP", "CENTER")

        if self._temp_expression is not None:
            if now < self._temp_until:
                return (self._temp_expression, self._gaze)
            self._temp_expression = None
            self._temp_until = 0.0
            if self._voice_state in ("CONFUSED", "HELLO"):
                self._voice_state = "WAITING"

        if self._activity_expression is not None:
            if now < self._activity_until:
                return (self._activity_expression, "CENTER")
            self._activity_expression = None
            self._activity_until = 0.0

        expr = voice_state_to_expression(self._voice_state, emotion=self._emotion)
        return (expr, self._gaze)

    def sync(self, force: bool = False) -> bool:
        """Send `DISPLAY_FACE` only when initialized and expression/gaze changed."""
        desired = self.resolve_desired_face()
        ctrl = self.display_controller
        if ctrl is None or not ctrl.get_display_status().get("initialized"):
            return False
        if not force and self._last_synced_face == desired:
            return False

        try:
            sent = ctrl.set_face_expression(
                expression=desired[0],
                gaze=desired[1] if desired[1] != "CENTER" else None,
                force=force,
            )
            self._last_synced_face = desired
            self._last_error = ""
            return sent
        except (DisplayControllerError, ArduinoHardwareError) as exc:
            fallback_expr = LEGACY_EXPR_FALLBACK.get(desired[0])
            if fallback_expr and "UNKNOWN_FACE_EXPR" in str(exc):
                try:
                    sent = ctrl.set_face_expression(
                        expression=fallback_expr,
                        gaze=desired[1] if desired[1] != "CENTER" else None,
                        force=True,
                    )
                    self._last_synced_face = desired
                    self._last_error = ""
                    return sent
                except (DisplayControllerError, ArduinoHardwareError) as exc2:
                    self._last_error = str(exc2)
                    return False
            self._last_error = str(exc)
            return False

    def trigger_blink(self) -> bool:
        """Trigger a non-blocking eye blink on the OLED safely."""
        desired_expr, _ = self.resolve_desired_face()
        if desired_expr == "SLEEP":
            return False
        ctrl = self.display_controller
        if ctrl is None or not ctrl.get_display_status().get("initialized"):
            return False
        try:
            ctrl.trigger_blink()
            self._next_blink_at = self._clock_fn() + self.auto_blink_seconds
            self._last_error = ""
            return True
        except (DisplayControllerError, ArduinoHardwareError) as exc:
            self._last_error = str(exc)
            return False

    def tick(self, allow_blink: bool = False) -> Optional[str]:
        """Advance timers (STOP alert expiry, idle sleep, optional blink) non-blockingly."""
        before = self._last_synced_face
        self.sync()
        desired_expr, _ = self.resolve_desired_face()
        if self._last_synced_face != before:
            return desired_expr

        if allow_blink and desired_expr in ("NORMAL", "CURIOUS", "LISTENING"):
            now = self._clock_fn()
            if now >= self._next_blink_at and self.trigger_blink():
                return "BLINK"
        return None

    def get_snapshot(self) -> FaceSnapshot:
        """Return the currently resolved OLED face snapshot."""
        expr, gaze = self.resolve_desired_face()
        return FaceSnapshot(
            expression=expr,
            gaze=gaze,
            voice_state=self._voice_state,
            emotion=self._emotion,
            safety_override=self._safety_alert or self._sensor_error,
            sleeping=expr == "SLEEP",
        )

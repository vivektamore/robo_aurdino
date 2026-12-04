"""Local emotion state processing for EMMA AI Humanoid Robot.

Phase 10: Tracks EMMA's conversational and situational emotional state
locally without external API calls. Never triggers physical servo motion
automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

VALID_EMOTIONS = frozenset({"calm", "happy", "curious", "alert", "helpful"})

_HAPPY_KEYWORDS = (
    "thank",
    "thanks",
    "awesome",
    "great",
    "good job",
    "nice",
    "love",
    "happy",
    "hello",
    "hi emma",
)
_ALERT_KEYWORDS = (
    "stop",
    "emergency",
    "danger",
    "warning",
    "obstacle",
    "error",
    "disconnect",
)


@dataclass(frozen=True)
class EmotionState:
    """Snapshot of EMMA's current emotional state and reason."""

    emotion: str
    reason: str


class EmmaEmotion:
    """Deterministic local emotion tracker for EMMA."""

    def __init__(self, initial_emotion: str = "calm") -> None:
        clean = initial_emotion.strip().lower()
        self._emotion = clean if clean in VALID_EMOTIONS else "calm"
        self._reason = "Initial state"

    @property
    def current_emotion(self) -> str:
        """Return EMMA's current emotion label."""
        return self._emotion

    def set_emotion(self, emotion: str, reason: str = "") -> EmotionState:
        """Update EMMA's emotion state safely."""
        clean = emotion.strip().lower()
        if clean not in VALID_EMOTIONS:
            raise ValueError(
                f"Unsupported emotion '{emotion}'. Valid options: {sorted(VALID_EMOTIONS)}."
            )
        self._emotion = clean
        self._reason = reason.strip() or f"Set to {clean}"
        return self.get_state()

    def update_from_text(self, user_text: str) -> EmotionState:
        """Infer a conversational emotion update from user text."""
        lowered = " ".join(user_text.strip().lower().split())
        if not lowered:
            return self.get_state()

        if any(word in lowered for word in _ALERT_KEYWORDS):
            return self.set_emotion("alert", "Safety or stop keyword detected")
        if any(word in lowered for word in _HAPPY_KEYWORDS):
            return self.set_emotion("happy", "Friendly greeting or positive feedback")
        if "?" in user_text or lowered.startswith(("what ", "who ", "how ", "why ", "where ")):
            return self.set_emotion("curious", "User asked a question")
        return self.set_emotion("helpful", "Active conversation")

    def update_from_sensor(self, obstacle_detected: bool, valid_reading: bool = True) -> EmotionState:
        """Update emotion from ultrasonic sensor status."""
        if not valid_reading:
            return self.set_emotion("alert", "Invalid or timed-out sensor reading")
        if obstacle_detected:
            return self.set_emotion("alert", "Obstacle detected within warning distance")
        return self.set_emotion("calm", "Path clear")

    def update_from_vision(self, recognized_names: list[str], unknown_count: int = 0) -> EmotionState:
        """Update emotion from face recognition results without triggering movement."""
        if recognized_names:
            return self.set_emotion("happy", f"Recognized {', '.join(recognized_names)}")
        if unknown_count > 0:
            # Stay calm/observant and never trigger automatic movement for unknown faces.
            return self.set_emotion("curious", "Unknown face observed (no movement)")
        return self.get_state()

    def get_state(self) -> EmotionState:
        """Return the current EmotionState."""
        return EmotionState(emotion=self._emotion, reason=self._reason)

    def to_dict(self) -> Dict[str, str]:
        """Return emotion status as a plain dictionary."""
        return {"emotion": self._emotion, "reason": self._reason}

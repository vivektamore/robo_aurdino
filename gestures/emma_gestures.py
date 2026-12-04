"""Structured voice command intent recognition for EMMA AI Humanoid Robot.

Phase 9 (Part A): Maps natural spoken or typed phrases to a strictly
allowlisted set of hardware/status intents. Arbitrary text and AI replies
are never converted into hardware commands.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from typing import Optional

ALLOWED_VOICE_INTENTS = frozenset(
    {
        "STOP",
        "MOVE_LEFT_HAND",
        "MOVE_RIGHT_HAND",
        "LOOK_LEFT",
        "LOOK_RIGHT",
        "RETURN_TO_NEUTRAL",
        "CHECK_DISTANCE",
        "CHECK_STATUS",
        "WAVE_HELLO",
    }
)


@dataclass(frozen=True)
class VoiceIntent:
    """Validated structured intent parsed from user speech or text."""

    intent: str
    raw_text: str
    matched_phrase: str


def normalize_phrase(text: str) -> str:
    """Normalize punctuation, casing, and filler spaces for intent matching."""
    if not isinstance(text, str):
        return ""
    table = str.maketrans("", "", string.punctuation)
    cleaned = text.strip().lower().translate(table)
    return " ".join(cleaned.split())


def _strip_polite_prefix(normalized: str) -> str:
    """Remove optional leading 'emma' / 'hey emma' / 'please' prefixes."""
    patterns = (
        r"^(?:hey\s+emma|hi\s+emma|ok\s+emma|okay\s+emma|emma)\s+",
        r"^please\s+",
        r"^can\s+you\s+",
        r"^could\s+you\s+",
    )
    current = normalized
    changed = True
    while changed:
        changed = False
        for pat in patterns:
            updated = re.sub(pat, "", current).strip()
            if updated != current:
                current = updated
                changed = True
    return current


# Priority-ordered intent patterns. STOP is always evaluated FIRST.
_STOP_PATTERNS = (
    r"^stop$",
    r"^stop\s+emma$",
    r"^emma\s+stop$",
    r"^emergency\s+stop$",
    r"^halt$",
    r"^freeze$",
    r"^abort$",
    r"^stop\s+(?:moving|all\s+movements?|movements?|servos?|motors?|everything|now)$",
    r"^(?:halt|freeze)\s+(?:moving|servos?|motors?|everything|now)$",
)

_INTENT_PATTERNS = (
    (
        "MOVE_LEFT_HAND",
        (
            r"^(?:move|raise|lift|wave|extend|put\s+up)\s+(?:your\s+)?left\s+(?:hand|arm)$",
            r"^left\s+(?:hand|arm)(?:\s+(?:up|move|wave))?$",
        ),
    ),
    (
        "MOVE_RIGHT_HAND",
        (
            r"^(?:move|raise|lift|wave|extend|put\s+up)\s+(?:your\s+)?right\s+(?:hand|arm)$",
            r"^right\s+(?:hand|arm)(?:\s+(?:up|move|wave))?$",
        ),
    ),
    (
        "LOOK_LEFT",
        (
            r"^(?:look|turn(?:\s+(?:your\s+)?head)?|rotate(?:\s+(?:your\s+)?head)?|face)(?:\s+to\s+the|\s+to)?\s+left$",
            r"^head\s+(?:to\s+the\s+)?left$",
        ),
    ),
    (
        "LOOK_RIGHT",
        (
            r"^(?:look|turn(?:\s+(?:your\s+)?head)?|rotate(?:\s+(?:your\s+)?head)?|face)(?:\s+to\s+the|\s+to)?\s+right$",
            r"^head\s+(?:to\s+the\s+)?right$",
        ),
    ),
    (
        "RETURN_TO_NEUTRAL",
        (
            r"^(?:return|go|move|reset|center)(?:\s+(?:back|yourself|head|hands|arms|all))?\s*(?:to\s+)?(?:neutral|center|home|rest)(?:\s+position)?$",
            r"^center\s+(?:yourself|head|hands|arms|all)$",
            r"^(?:neutral|center)\s+position$",
            r"^reset\s+(?:position|servos?|posture)$",
        ),
    ),
    (
        "CHECK_DISTANCE",
        (
            r"^(?:check|measure|read|scan|get|what\s+is|whats)\s+(?:the\s+)?(?:ultrasonic\s+)?(?:distance|range|obstacle)$",
            r"^(?:is\s+there\s+)?(?:any\s+)?obstacle(?:\s+ahead|\s+in\s+front)?$",
            r"^how\s+far(?:\s+is\s+(?:the\s+)?(?:object|obstacle|wall))?$",
        ),
    ),
    (
        "CHECK_STATUS",
        (
            r"^(?:check|show|report|give\s+me|what\s+is|whats)\s+(?:the\s+|your\s+)?(?:system|robot|hardware|servo|servos|connection)?\s*status$",
            r"^status(?:\s+report)?$",
            r"^are\s+you\s+connected$",
        ),
    ),
    (
        "WAVE_HELLO",
        (
            r"^(?:say|give|do)\s+(?:hello|hi|a\s+wave|a\s+hand\s+wave)$",
            r"^wave(?:\s+(?:hello|hi|back|your\s+hands?|hands?|at\s+me))?$",
            r"^(?:greet\s+me|hello\s+wave)$",
        ),
    ),
)


def recognize_voice_intent(text: str) -> Optional[VoiceIntent]:
    """Parse user speech/text into an allowlisted VoiceIntent, or None.

    STOP is always checked first so emergency stop bypasses normal processing.
    """
    normalized = normalize_phrase(text)
    if not normalized:
        return None

    stripped = _strip_polite_prefix(normalized)

    for candidate in (normalized, stripped):
        if not candidate:
            continue
        for pat in _STOP_PATTERNS:
            if re.match(pat, candidate):
                return VoiceIntent(
                    intent="STOP",
                    raw_text=text,
                    matched_phrase=candidate,
                )

    for intent_name, patterns in _INTENT_PATTERNS:
        for pat in patterns:
            if re.match(pat, stripped):
                return VoiceIntent(
                    intent=intent_name,
                    raw_text=text,
                    matched_phrase=stripped,
                )

    return None


def validate_voice_intent(intent: VoiceIntent) -> str:
    """Verify an intent belongs strictly to the allowlisted structured commands."""
    if not isinstance(intent, VoiceIntent) or intent.intent not in ALLOWED_VOICE_INTENTS:
        raise ValueError(f"Unsupported or unvalidated voice intent: {intent!r}")
    return intent.intent

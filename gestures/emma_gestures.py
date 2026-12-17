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
        "LOOK_STRAIGHT",
        "RETURN_TO_NEUTRAL",
        "CHECK_DISTANCE",
        "CHECK_STATUS",
        "CHECK_WEATHER",
        "WAVE_HELLO",
        "WAVE_BOTH_HANDS",
        "CHECK_CAMERA",
        "OPEN_CAMERA",
        "REGISTER_FACE",
        "INITIALIZE_SERVOS",
        "TRACK_FACE",
        "SCAN_ROOM",
        "MORNING_ROUTINE",
        "HANDS_UP",
        "SHOOT_GAG",
        "PLAY_RPS",
        "PLAY_REFLEX",
        "PLAY_QUIZ",
        "PLAY_GAME",
        "ACTIVITY_EXERCISE",
        "ACTIVITY_TEA",
        "ACTIVITY_READING",
        "ACTIVITY_EATING",
        "ACTIVITY_PAINTING",
        "ACTIVITY_TV",
        "STOP_MUSIC",
        "SING_SONG",
        "NORMAL_FACE",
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
    r"^(?:ruko|ruk\s+jao|band\s+karo|sab\s+(?:band\s+karo|roko))$",
    r"^(?:hath|haath|motor|motors|servo|servos)\s+(?:roko|band\s+karo)$",
)

_INTENT_PATTERNS = (
    (
        "MOVE_LEFT_HAND",
        (
            r"^(?:move|raise|lift|wave|extend|put\s+up)\s+(?:your\s+)?left(?:\s+(?:hand|hands|arm|arms|handle))?$",
            r"^(?:move|raise|lift|wave|extend|put\s+up)\s+(?:your\s+)?(?:hand|hands|arm|arms)\s+left$",
            r"^left\s+(?:hand|hands|arm|arms)(?:\s+(?:up|move|wave))?$",
            r"^(?:apna\s+|apni\s+)?(?:left|baya|bayan)\s+(?:hath|haath|hand|arm)(?:\s+(?:ko|ke))?\s+(?:upar|up|uthao|uthhao)(?:\s+(?:ki\s+taraf\s+)?(?:karo|kar|kardo|karna|uthao|uthhao))?$",
            r"^(?:left|baya|bayan)\s+(?:hath|haath)\s+(?:hilao|hila|move\s+karo)$",
        ),
    ),
    (
        "MOVE_RIGHT_HAND",
        (
            r"^(?:move|raise|lift|wave|extend|put\s+up)\s+(?:your\s+)?right(?:\s+(?:hand|hands|arm|arms|handle))?$",
            r"^(?:move|raise|lift|wave|extend|put\s+up)\s+(?:your\s+)?(?:hand|hands|arm|arms)\s+right$",
            r"^right\s+(?:hand|hands|arm|arms)(?:\s+(?:up|move|wave))?$",
            r"^(?:apna\s+|apni\s+)?(?:right|daya|dayan)\s+(?:hath|haath|hand|arm)(?:\s+(?:ko|ke))?\s+(?:upar|up|uthao|uthhao)(?:\s+(?:ki\s+taraf\s+)?(?:karo|kar|kardo|karna|uthao|uthhao))?$",
            r"^(?:right|daya|dayan)\s+(?:hath|haath)\s+(?:hilao|hila|move\s+karo)$",
        ),
    ),
    (
        "LOOK_LEFT",
        (
            r"^(?:look|turn(?:\s+(?:your\s+)?head)?|sun(?:\s+(?:your\s+)?head)?|rotate(?:\s+(?:your\s+)?head)?|face)(?:\s+to\s+the|\s+to)?\s+left$",
            r"^head\s+(?:to\s+the\s+)?left$",
            r"^(?:left|baye|bayen|left\s+side)\s+dekho$",
            r"^(?:apna\s+)?(?:sar|head)\s+(?:left|baye|bayen)\s+(?:ghumao|karo|turn\s+karo)$",
        ),
    ),
    (
        "LOOK_RIGHT",
        (
            r"^(?:look|turn(?:\s+(?:your\s+)?head)?|sun(?:\s+(?:your\s+)?head)?|rotate(?:\s+(?:your\s+)?head)?|face)(?:\s+to\s+the|\s+to)?\s+right$",
            r"^head\s+(?:to\s+the\s+)?right$",
            r"^(?:right|daye|dayen|right\s+side)\s+dekho$",
            r"^(?:apna\s+)?(?:sar|head)\s+(?:right|daye|dayen)\s+(?:ghumao|karo|turn\s+karo)$",
        ),
    ),
    (
        "LOOK_STRAIGHT",
        (
            r"^(?:look|face)\s+(?:straight(?:\s+ahead)?|forward|ahead|center)$",
            r"^(?:center|straighten)\s+(?:your\s+)?head$",
            r"^(?:turn\s+)?head\s+straight(?:\s+ahead)?$",
            r"^(?:seedha|sidha|samne|saamne|aage)\s+dekho$",
            r"^(?:apna\s+)?(?:sar|head)\s+(?:seedha|sidha)\s+karo$",
        ),
    ),
    (
        "RETURN_TO_NEUTRAL",
        (
            r"^(?:return|go|move|reset|center)(?:\s+(?:back|yourself|head|hands|arms|all))?\s*(?:to\s+)?(?:neutral|center|home|rest)(?:\s+position)?$",
            r"^center\s+(?:yourself|head|hands|arms|all)$",
            r"^(?:neutral|center)\s+position$",
            r"^reset\s+(?:position|servos?|posture)$",
            r"^(?:wapas|vapas)\s+(?:aao|jao)$",
            r"^(?:neutral|normal)\s+(?:karo|position(?:\s+par\s+jao)?)$",
        ),
    ),
    (
        "CHECK_DISTANCE",
        (
            r"^(?:check|measure|read|scan|get|what\s+is|whats)\s+(?:the\s+)?(?:ultrasonic\s+)?(?:distance|range|obstacle)$",
            r"^(?:is\s+there\s+)?(?:any\s+)?obstacle(?:\s+ahead|\s+in\s+front)?$",
            r"^how\s+far(?:\s+is\s+(?:the\s+)?(?:object|obstacle|wall))?$",
            r"^(?:what\s+is|whats|anything)\s+in\s+front(?:\s+of\s+you)?$",
            r"^(?:distance|duri)\s+check\s+karo$",
            r"^(?:aage|samne|saamne)\s+(?:kya\s+hai|kitni\s+door\s+hai|koi\s+hai)$",
        ),
    ),
    (
        "CHECK_STATUS",
        (
            r"^(?:check|show|report|give\s+me|what\s+is|whats)\s+(?:the\s+|your\s+)?(?:system|robot|hardware|servo|servos|connection)?\s*status$",
            r"^status(?:\s+report)?$",
            r"^are\s+you\s+connected$",
            r"^status\s+(?:batao|dikhao|check\s+karo)$",
        ),
    ),
    (
        "WAVE_BOTH_HANDS",
        (
            r"^(?:wave|raise|lift|move)\s+(?:your\s+)?both(?:\s+(?:hands?|arms?|handles?))?$",
            r"^(?:wave|raise|lift|move)\s+(?:your\s+)?(?:hands?|arms?|handles?)\s+both$",
            r"^both\s+(?:hands?|arms?)(?:\s+(?:wave|up|move|raise|lift))?$",
            r"^dono\s+(?:hath|haath|hands?|arms?)(?:\s+(?:ko|ke))?\s+(?:hilao|hila|uthao|uthhao)$",
        ),
    ),
    (
        "WAVE_HELLO",
        (
            r"^(?:say|give|do)\s+(?:hello|hi|a\s+wave|a\s+hand\s+wave)$",
            r"^wave(?:\s+(?:hello|hi|back|your\s+hands?|hands?|at\s+me))?$",
            r"^(?:greet\s+me|hello\s+wave)$",
            r"^(?:hath|haath)\s+(?:hilao|hila)$",
            r"^(?:hello\s+|hi\s+)?wave\s+karo$",
        ),
    ),
    (
        "CHECK_CAMERA",
        (
            r"^(?:who\s+am\s+i|who\s+i\s+am|who\s+is\s+(?:here|there|in\s+front(?:\s+of\s+you)?)|whos\s+(?:here|there))$",
            r"^(?:do\s+you\s+know\s+me|what\s+is\s+my\s+name|whats\s+my\s+name|tell\s+(?:me\s+)?my\s+name)$",
            r"^(?:recognize|identify)\s+(?:me|my\s+face|face|who\s+i\s+am)$",
            r"^(?:check|scan)\s+(?:the\s+)?(?:camera|my\s+face|face)$",
            r"^(?:can\s+you\s+)?see\s+me$",
            r"^(?:main\s+kaun\s+hoon|kaun\s+hai\s+samne|chehra\s+pehchano|camera\s+check\s+karo)$",
        ),
    ),
    (
        "OPEN_CAMERA",
        (
            r"^(?:open|show|start|launch)\s+(?:the\s+)?(?:camera|webcam|video|face\s+preview)$",
            r"^camera\s+(?:kholo|dikhao|on\s+karo)$",
        ),
    ),
    (
        "REGISTER_FACE",
        (
            r"^(?:register|save|capture|learn|remember)\s+(?:my\s+|new\s+|a\s+)?face(?:\s+(?:for|as|of|name))?(?:\s+[a-z][a-z\s]{0,30})?$",
            r"^(?:mera\s+)?(?:chehra|face)\s+(?:save|register)\s+karo(?:\s+[a-z][a-z\s]{0,30})?$",
        ),
    ),
    (
        "INITIALIZE_SERVOS",
        (
            r"^(?:initialize|init|reinitialize|resume|reconnect|recover|start)\s+(?:all\s+)?(?:the\s+)?(?:servos?|motors?|hardware)$",
            r"^(?:servos?|motors?)\s+(?:initialize|init|start|on)\s+karo$",
        ),
    ),
    (
        "TRACK_FACE",
        (
            r"^(?:copy\s+me|copy\s+my\s+movements?|follow\s+me|follow\s+my\s+face|track\s+me|track\s+my\s+face|start\s+face\s+tracking|face\s+tracking)$",
            r"^(?:copy\s+karo|mujhe\s+(?:copy|follow)\s+karo|chehra\s+follow\s+karo)$",
        ),
    ),
    (
        "SCAN_ROOM",
        (
            r"^(?:scan|check)\s+(?:the\s+)?(?:room|surroundings|area)$",
            r"^look\s+around$",
            r"^(?:charo\s+taraf|aas\s+paas)\s+dekho$",
        ),
    ),
    (
        "MORNING_ROUTINE",
        (
            r"^(?:good\s+morning(?:\s+emma)?|morning\s+routine|wake\s+up\s+emma)$",
        ),
    ),
    (
        "HANDS_UP",
        (
            r"^(?:hands?\s+up|put\s+your\s+hands?\s+up|raise\s+(?:your\s+)?both\s+hands?\s+up|both\s+hands?\s+up|surrender|stick\s+em\s+up|dont\s+shoot)$",
            r"^(?:apne\s+)?(?:dono\s+)?(?:hath|haath)\s+upar(?:\s+karo)?$",
        ),
    ),
    (
        "SHOOT_GAG",
        (
            r"^(?:bang(?:\s+bang)?|pew(?:\s+pew)?|shoot(?:\s+emma|\s+me)?|fire|dishoom|goli\s+maro)$",
        ),
    ),
    (
        "PLAY_RPS",
        (
            r"^(?:lets?\s+play\s+|play\s+)?(?:stone|rock)\s+paper\s+scissors?(?:\s+with\s+me)?$",
            r"^(?:play\s+)?rps$",
            r"^(?:patthar|pathar)\s+(?:kagaz|kaagaz)\s+(?:kainchi|kaichi)$",
        ),
    ),
    (
        "PLAY_REFLEX",
        (
            r"^(?:lets?\s+play\s+|play\s+)?(?:the\s+)?(?:reflex(?:\s+duel|\s+game)?|quick\s+draw(?:\s+game)?|speed\s+game)$",
        ),
    ),
    (
        "PLAY_QUIZ",
        (
            r"^(?:lets?\s+play\s+|play\s+)?(?:a\s+|the\s+)?(?:trivia\s+quiz|quiz(?:\s+game)?|trivia(?:\s+game)?)$",
            r"^ask\s+me\s+(?:a\s+)?(?:quiz|trivia)(?:\s+questions?)?$",
        ),
    ),
    (
        "PLAY_GAME",
        (
            r"^(?:lets?\s+play(?:\s+a\s+game)?|play\s+a\s+game|play\s+game|game\s+khelte\s+hain)$",
        ),
    ),
    (
        "ACTIVITY_EXERCISE",
        (
            r"^(?:do\s+)?(?:exercise|workout|work\s+out|lift\s+weights?|gym|dumbbell)$",
            r"^(?:kasrat|exercise|workout)\s+karo$",
        ),
    ),
    (
        "ACTIVITY_TEA",
        (
            r"^(?:tea\s+time|coffee\s+time|(?:drink|have)\s+(?:some\s+)?(?:tea|coffee|breakfast)|breakfast\s+time|afternoon\s+tea)$",
            r"^(?:chai|coffee)\s+(?:piyo|time)$",
        ),
    ),
    (
        "ACTIVITY_READING",
        (
            r"^(?:read(?:\s+a|\s+the)?\s+(?:newspaper|book|news)|reading\s+time|newspaper)$",
            r"^(?:akhbar|book|kitab)\s+padho$",
        ),
    ),
    (
        "ACTIVITY_EATING",
        (
            r"^(?:eat(?:\s+lunch|\s+dinner|\s+food|\s+snacks?)?|lunch\s+time|dinner\s+time|eating(?:\s+time)?)$",
            r"^(?:khana|lunch|dinner)\s+(?:khao|time)$",
        ),
    ),
    (
        "ACTIVITY_PAINTING",
        (
            r"^(?:paint|painting(?:\s+time)?|draw(?:\s+something)?|drawing(?:\s+time)?)$",
            r"^(?:painting|drawing)\s+karo$",
        ),
    ),
    (
        "ACTIVITY_TV",
        (
            r"^(?:watch(?:\s+the)?\s+(?:tv|television|movie|cartoon)|tv\s+time)$",
            r"^(?:tv|movie)\s+dekho$",
        ),
    ),
    (
        "STOP_MUSIC",
        (
            r"^(?:stop|pause)\s+(?:the\s+)?(?:song|songs|music|audio|track)$",
            r"^(?:gana|gaana|song|music)\s+(?:band|roko|pause)\s+karo$",
        ),
    ),
    (
        "SING_SONG",
        (
            r"^(?:(?:please|can\s+you|could\s+you|will\s+you|i\s+want\s+(?:you\s+)?to|i\s+would\s+like\s+to)\s+)*sing\b.*$",
            r"^(?:any|some|another|one\s+more|new)\s+song\b.*$",
            r"^(?:(?:please|can\s+you|could\s+you|will\s+you|i\s+want\s+(?:you\s+)?to|i\s+would\s+like\s+to|let(?:'s|\s+us))\s+)*play(?:\s+me)?\s+(?:(?:the|a|an|any|some|another)\s+)*(?:.+?\s+)?(?:song|songs|music)\b.*$",
            r"^dance(?:\s+for\s+me|\s+and\s+sing)?$",
            r"^(?:koi\s+bhi\s+|ek\s+|aur\s+)?(?:gana|gaana|song|music)\s+(?:gao|gaao|sunao|sunaao|bajao|play\s+karo)\b.*$",
            r"^(?:nach\s+ke\s+dikhao|dance\s+karo)$",
        ),
    ),
    (
        "NORMAL_FACE",
        (
            r"^(?:normal\s+(?:face|eyes?)|stop\s+animation|clear\s+(?:face|animation))$",
            r"^(?:lower|put\s+down)\s+(?:your\s+)?hands?$",
            r"^hands?\s+down$",
            r"^(?:dono\s+)?(?:hath|haath)\s+niche(?:\s+karo)?$",
        ),
    ),
    (
        "CHECK_WEATHER",
        (
            r"^(?:what(?:\s+is|\s*s)?|how(?:\s+is|\s*s)?|tell\s+me|check|show|get)\s+(?:the\s+)?(?:live\s+|current\s+)?(?:weather|temperature|forecast)(?:\s+.+)?$",
            r"^(?:weather|temperature|forecast)(?:\s+(?:now|today|report|batao|check\s+karo|in\s+.+|at\s+.+))?$",
            r"^(?:is\s+it\s+(?:raining|cold|hot|sunny|cloudy))(?:\s+.+)?$",
            r"^(?:aaj\s+ka\s+)?mausam\s+(?:kaisa\s+hai|batao)(?:\s+.+)?$",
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


def extract_registration_name(text: str) -> Optional[str]:
    """Extract an optional person name from a REGISTER_FACE voice/text command."""
    stripped = _strip_polite_prefix(normalize_phrase(text))
    for pat in (
        r"^(?:register|save|capture|learn|remember)\s+(?:my\s+|new\s+|a\s+)?face(?:\s+(?:for|as|of|name))?\s+([a-z][a-z\s]{0,30})$",
        r"^(?:mera\s+)?(?:chehra|face)\s+(?:save|register)\s+karo\s+([a-z][a-z\s]{0,30})$",
    ):
        match = re.match(pat, stripped)
        if match:
            candidate = " ".join(match.group(1).strip().split())
            if candidate:
                return candidate.title()
    return None

"""Central configuration loader for EMMA AI Humanoid Robot.

Reads optional environment variables from a local `.env` file without ever
exposing API keys in logs or string representations, and without assuming
any hardware is connected at startup.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

VALID_INPUT_MODES = {"auto", "voice", "text"}


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    """Convert an environment string like 'true'/'1' into a boolean."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: Optional[str], default: int) -> int:
    """Convert an environment string to an integer, falling back to default."""
    if value is None or not value.strip():
        return default
    try:
        return int(value.strip())
    except ValueError:
        return default


def _parse_float(
    value: Optional[str],
    default: float,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> float:
    """Convert an environment string to a bounded float."""
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value.strip())
    except ValueError:
        return default
    if min_value is not None:
        parsed = max(min_value, parsed)
    if max_value is not None:
        parsed = min(max_value, parsed)
    return parsed


def _parse_input_mode(value: Optional[str], default: str = "auto") -> str:
    """Validate VOICE_INPUT_MODE ('auto', 'voice', or 'text')."""
    if value is None:
        return default
    cleaned = value.strip().lower()
    return cleaned if cleaned in VALID_INPUT_MODES else default


@dataclass(frozen=True)
class EmmaSettings:
    """Immutable application settings loaded from environment variables."""

    project_root: Path = PROJECT_ROOT
    openai_api_key: str = field(default="", repr=False)
    openai_model: str = "gpt-4o-mini"
    openai_timeout_seconds: int = 30
    voice_tts_rate: int = 170
    voice_tts_volume: float = 1.0
    voice_listen_timeout: int = 5
    voice_phrase_limit: int = 10
    voice_language: str = "en-US"
    voice_input_mode: str = "auto"
    arduino_port: Optional[str] = None
    arduino_baud_rate: int = 115200
    arduino_timeout_seconds: float = 2.0
    arduino_boot_wait_seconds: float = 2.0
    servo_default_pin: Optional[int] = None
    servo_min_angle: int = 45
    servo_max_angle: int = 135
    servo_neutral_angle: int = 90
    servo_default_speed: float = 30.0
    servo_move_timeout_seconds: float = 5.0
    servo_config_json: Optional[str] = None
    camera_index: int = 0
    face_recognition_threshold: float = 0.78
    debug: bool = False

    def has_openai_api_key(self) -> bool:
        """Return True if a non-placeholder OpenAI API key is configured."""
        key = self.openai_api_key.strip()
        return bool(key) and key != "your_openai_api_key_here"


def load_settings(env_path: Optional[Path] = None) -> EmmaSettings:
    """Load EMMA settings from the given `.env` file (if present) and OS env."""
    target_env = env_path if env_path is not None else DEFAULT_ENV_PATH
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=True)

    raw_port = os.getenv("ARDUINO_PORT", "").strip()
    arduino_port = raw_port if raw_port else None

    raw_servo_pin = os.getenv("SERVO_DEFAULT_PIN", "").strip()
    servo_default_pin: Optional[int] = None
    if raw_servo_pin:
        try:
            servo_default_pin = int(raw_servo_pin)
        except ValueError:
            servo_default_pin = None

    servo_min = max(0, min(180, _parse_int(os.getenv("SERVO_MIN_ANGLE"), 45)))
    servo_max = max(servo_min, min(180, _parse_int(os.getenv("SERVO_MAX_ANGLE"), 135)))
    servo_neutral = max(
        servo_min, min(servo_max, _parse_int(os.getenv("SERVO_NEUTRAL_ANGLE"), 90))
    )
    raw_servo_json = os.getenv("SERVO_CONFIG_JSON", "").strip()
    servo_config_json = raw_servo_json if raw_servo_json else None

    return EmmaSettings(
        project_root=PROJECT_ROOT,
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        openai_timeout_seconds=_parse_int(os.getenv("OPENAI_TIMEOUT_SECONDS"), 30),
        voice_tts_rate=_parse_int(os.getenv("VOICE_TTS_RATE"), 170),
        voice_tts_volume=_parse_float(
            os.getenv("VOICE_TTS_VOLUME"), 1.0, min_value=0.0, max_value=1.0
        ),
        voice_listen_timeout=_parse_int(os.getenv("VOICE_LISTEN_TIMEOUT"), 5),
        voice_phrase_limit=_parse_int(os.getenv("VOICE_PHRASE_LIMIT"), 10),
        voice_language=os.getenv("VOICE_LANGUAGE", "en-US").strip() or "en-US",
        voice_input_mode=_parse_input_mode(os.getenv("VOICE_INPUT_MODE"), "auto"),
        arduino_port=arduino_port,
        arduino_baud_rate=max(1, _parse_int(os.getenv("ARDUINO_BAUD_RATE"), 115200)),
        arduino_timeout_seconds=_parse_float(
            os.getenv("ARDUINO_TIMEOUT_SECONDS"), 2.0, min_value=0.1, max_value=30.0
        ),
        arduino_boot_wait_seconds=_parse_float(
            os.getenv("ARDUINO_BOOT_WAIT_SECONDS"), 2.0, min_value=0.0, max_value=10.0
        ),
        servo_default_pin=servo_default_pin,
        servo_min_angle=servo_min,
        servo_max_angle=servo_max,
        servo_neutral_angle=servo_neutral,
        servo_default_speed=_parse_float(
            os.getenv("SERVO_DEFAULT_SPEED"), 30.0, min_value=1.0, max_value=180.0
        ),
        servo_move_timeout_seconds=_parse_float(
            os.getenv("SERVO_MOVE_TIMEOUT_SECONDS"), 5.0, min_value=0.5, max_value=60.0
        ),
        servo_config_json=servo_config_json,
        camera_index=max(0, _parse_int(os.getenv("CAMERA_INDEX"), 0)),
        face_recognition_threshold=_parse_float(
            os.getenv("FACE_RECOGNITION_THRESHOLD"), 0.78, min_value=0.0, max_value=1.0
        ),
        debug=_parse_bool(os.getenv("EMMA_DEBUG"), False),
    )

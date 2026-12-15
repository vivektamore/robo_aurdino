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
    voice_style: str = "robo_child"
    voice_pitch_factor: float = 1.28
    voice_listen_timeout: int = 5
    voice_phrase_limit: int = 10
    voice_language: str = "en-US"
    voice_input_mode: str = "auto"
    voice_mic_index: Optional[int] = None
    voice_energy_threshold: Optional[float] = None
    weather_city: Optional[str] = None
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
    left_hand_pin: Optional[int] = None
    left_hand_min_angle: int = 45
    left_hand_max_angle: int = 135
    left_hand_neutral_angle: int = 90
    left_hand_active_angle: int = 120
    left_hand_continuous: bool = False
    left_hand_pulse_seconds: float = 0.15
    right_hand_pin: Optional[int] = None
    right_hand_min_angle: int = 45
    right_hand_max_angle: int = 135
    right_hand_neutral_angle: int = 90
    right_hand_active_angle: int = 60
    right_hand_continuous: bool = False
    right_hand_pulse_seconds: float = 0.25
    head_pin: Optional[int] = None
    head_min_angle: int = 45
    head_max_angle: int = 135
    head_neutral_angle: int = 90
    head_left_angle: int = 120
    head_right_angle: int = 60
    head_continuous: bool = False
    head_pulse_seconds: float = 0.20
    ultrasonic_trig_pin: Optional[int] = None
    ultrasonic_echo_pin: Optional[int] = None
    ultrasonic_obstacle_cm: float = 25.0
    ultrasonic_timeout_ms: int = 25
    auto_ultrasonic: bool = False
    oled_i2c_address: Optional[str] = None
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

    def _optional_pin(env_name: str) -> Optional[int]:
        raw = os.getenv(env_name, "").strip()
        if not raw:
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    ultrasonic_trig_pin = _optional_pin("ULTRASONIC_TRIG_PIN")
    ultrasonic_echo_pin = _optional_pin("ULTRASONIC_ECHO_PIN")

    def _bounded_joint_angles(prefix: str, default_target: int) -> tuple[int, int, int, int]:
        j_min = max(0, min(180, _parse_int(os.getenv(f"{prefix}_MIN_ANGLE"), servo_min)))
        j_max = max(j_min, min(180, _parse_int(os.getenv(f"{prefix}_MAX_ANGLE"), servo_max)))
        j_neutral = max(j_min, min(j_max, _parse_int(os.getenv(f"{prefix}_NEUTRAL_ANGLE"), servo_neutral)))
        j_target = max(j_min, min(j_max, _parse_int(os.getenv(f"{prefix}_ACTIVE_ANGLE"), default_target)))
        return j_min, j_max, j_neutral, j_target

    lh_min, lh_max, lh_neutral, lh_active = _bounded_joint_angles("LEFT_HAND", 120)
    rh_min, rh_max, rh_neutral, rh_active = _bounded_joint_angles("RIGHT_HAND", 60)
    hd_min = max(0, min(180, _parse_int(os.getenv("HEAD_MIN_ANGLE"), servo_min)))
    hd_max = max(hd_min, min(180, _parse_int(os.getenv("HEAD_MAX_ANGLE"), servo_max)))
    hd_neutral = max(hd_min, min(hd_max, _parse_int(os.getenv("HEAD_NEUTRAL_ANGLE"), servo_neutral)))
    hd_left = max(hd_min, min(hd_max, _parse_int(os.getenv("HEAD_LEFT_ANGLE"), 120)))
    hd_right = max(hd_min, min(hd_max, _parse_int(os.getenv("HEAD_RIGHT_ANGLE"), 60)))

    def _is_continuous(prefix: str) -> bool:
        mode = os.getenv(f"{prefix}_MODE", "").strip().lower()
        if mode in {"360", "continuous", "cont"}:
            return True
        if mode == "180":
            return False
        return _parse_bool(os.getenv(f"{prefix}_CONTINUOUS"), False)

    lh_continuous = _is_continuous("LEFT_HAND")
    rh_continuous = _is_continuous("RIGHT_HAND")
    hd_continuous = _is_continuous("HEAD")
    lh_pulse = _parse_float(os.getenv("LEFT_HAND_PULSE_SECONDS"), 0.15, min_value=0.05, max_value=2.0)
    rh_pulse = _parse_float(os.getenv("RIGHT_HAND_PULSE_SECONDS"), 0.25, min_value=0.05, max_value=2.0)
    hd_pulse = _parse_float(os.getenv("HEAD_PULSE_SECONDS"), 0.20, min_value=0.05, max_value=2.0)
    oled_raw = os.getenv("OLED_I2C_ADDRESS", "").strip().upper()
    oled_i2c_address: Optional[str] = None
    if oled_raw in {"0X3C", "0X3D"}:
        oled_i2c_address = "0x" + oled_raw[2:]

    return EmmaSettings(
        project_root=PROJECT_ROOT,
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        openai_timeout_seconds=_parse_int(os.getenv("OPENAI_TIMEOUT_SECONDS"), 30),
        voice_tts_rate=_parse_int(os.getenv("VOICE_TTS_RATE"), 170),
        voice_tts_volume=_parse_float(
            os.getenv("VOICE_TTS_VOLUME"), 1.0, min_value=0.0, max_value=1.0
        ),
        voice_style=(os.getenv("VOICE_STYLE", "robo_child").strip().lower() or "robo_child"),
        voice_pitch_factor=_parse_float(
            os.getenv("VOICE_PITCH_FACTOR"), 1.28, min_value=0.8, max_value=1.8
        ),
        voice_listen_timeout=_parse_int(os.getenv("VOICE_LISTEN_TIMEOUT"), 5),
        voice_phrase_limit=_parse_int(os.getenv("VOICE_PHRASE_LIMIT"), 10),
        voice_language=os.getenv("VOICE_LANGUAGE", "en-US").strip() or "en-US",
        voice_input_mode=_parse_input_mode(os.getenv("VOICE_INPUT_MODE"), "auto"),
        voice_mic_index=_optional_pin("VOICE_MIC_INDEX"),
        voice_energy_threshold=(
            _parse_float(raw_thresh, 300.0, min_value=50.0, max_value=2000.0)
            if (raw_thresh := os.getenv("VOICE_ENERGY_THRESHOLD", "").strip())
            else None
        ),
        weather_city=(os.getenv("WEATHER_CITY", "").strip() or None),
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
        left_hand_pin=_optional_pin("LEFT_HAND_PIN"),
        left_hand_min_angle=lh_min,
        left_hand_max_angle=lh_max,
        left_hand_neutral_angle=lh_neutral,
        left_hand_active_angle=lh_active,
        left_hand_continuous=lh_continuous,
        left_hand_pulse_seconds=lh_pulse,
        right_hand_pin=_optional_pin("RIGHT_HAND_PIN"),
        right_hand_min_angle=rh_min,
        right_hand_max_angle=rh_max,
        right_hand_neutral_angle=rh_neutral,
        right_hand_active_angle=rh_active,
        right_hand_continuous=rh_continuous,
        right_hand_pulse_seconds=rh_pulse,
        head_pin=_optional_pin("HEAD_PIN"),
        head_min_angle=hd_min,
        head_max_angle=hd_max,
        head_neutral_angle=hd_neutral,
        head_left_angle=hd_left,
        head_right_angle=hd_right,
        head_continuous=hd_continuous,
        head_pulse_seconds=hd_pulse,
        ultrasonic_trig_pin=ultrasonic_trig_pin,
        ultrasonic_echo_pin=ultrasonic_echo_pin,
        ultrasonic_obstacle_cm=_parse_float(
            os.getenv("ULTRASONIC_OBSTACLE_CM"), 25.0, min_value=2.0, max_value=400.0
        ),
        ultrasonic_timeout_ms=max(
            5, min(100, _parse_int(os.getenv("ULTRASONIC_TIMEOUT_MS"), 25))
        ),
        auto_ultrasonic=_parse_bool(os.getenv("AUTO_ULTRASONIC"), False),
        oled_i2c_address=oled_i2c_address,
        camera_index=max(0, _parse_int(os.getenv("CAMERA_INDEX"), 0)),
        face_recognition_threshold=_parse_float(
            os.getenv("FACE_RECOGNITION_THRESHOLD"), 0.78, min_value=0.0, max_value=1.0
        ),
        debug=_parse_bool(os.getenv("EMMA_DEBUG"), False),
    )

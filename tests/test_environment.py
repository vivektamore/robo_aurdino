"""Phase 2 verification tests for Python environment and configuration."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from config.settings import EmmaSettings, load_settings


REQUIRED_MODULES = [
    "dotenv",
    "openai",
    "speech_recognition",
    "pyttsx3",
    "pyaudio",
    "cv2",
    "numpy",
    "serial",
    "pytest",
]


@pytest.mark.parametrize("module_name", REQUIRED_MODULES)
def test_required_dependency_imports(module_name: str) -> None:
    """Ensure every Phase 2 dependency is installed and importable."""
    module = importlib.import_module(module_name)
    assert module is not None


def test_load_settings_defaults_without_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings should load safely even when no `.env` file exists yet."""
    for key in (
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "ARDUINO_PORT",
        "ARDUINO_BAUD_RATE",
        "CAMERA_INDEX",
        "FACE_RECOGNITION_THRESHOLD",
        "EMMA_DEBUG",
        "SERVO_DEFAULT_PIN",
        "LEFT_HAND_PIN",
        "LEFT_HAND_MODE",
        "LEFT_HAND_CONTINUOUS",
        "LEFT_HAND_PULSE_SECONDS",
        "RIGHT_HAND_PIN",
        "RIGHT_HAND_MODE",
        "RIGHT_HAND_CONTINUOUS",
        "RIGHT_HAND_PULSE_SECONDS",
        "HEAD_PIN",
        "HEAD_MODE",
        "HEAD_CONTINUOUS",
        "HEAD_PULSE_SECONDS",
        "VOICE_INPUT_MODE",
        "VOICE_LANGUAGE",
        "VOICE_LISTEN_TIMEOUT",
        "VOICE_PHRASE_LIMIT",
        "VOICE_MIC_INDEX",
        "ULTRASONIC_TRIG_PIN",
        "ULTRASONIC_ECHO_PIN",
        "AUTO_ULTRASONIC",
        "OLED_I2C_ADDRESS",
    ):
        monkeypatch.delenv(key, raising=False)

    missing_env = tmp_path / ".env"
    settings = load_settings(env_path=missing_env)

    assert isinstance(settings, EmmaSettings)
    assert settings.openai_model == "gpt-4o-mini"
    assert settings.openai_timeout_seconds == 30
    assert settings.voice_input_mode == "auto"
    assert settings.voice_language == "en-US"
    assert settings.voice_tts_rate == 170
    assert settings.voice_tts_volume == 1.0
    assert settings.arduino_port is None
    assert settings.arduino_baud_rate == 115200
    assert settings.arduino_timeout_seconds == 2.0
    assert settings.arduino_boot_wait_seconds == 2.0
    assert settings.servo_default_pin is None
    assert settings.servo_min_angle == 45
    assert settings.servo_max_angle == 135
    assert settings.servo_neutral_angle == 90
    assert settings.servo_default_speed == 30.0
    assert settings.servo_move_timeout_seconds == 5.0
    assert settings.left_hand_pin is None
    assert settings.right_hand_pin is None
    assert settings.head_pin is None
    assert settings.ultrasonic_trig_pin is None
    assert settings.ultrasonic_echo_pin is None
    assert settings.ultrasonic_obstacle_cm == 25.0
    assert settings.ultrasonic_timeout_ms == 25
    assert settings.auto_ultrasonic is False
    assert settings.oled_i2c_address is None
    assert settings.camera_index == 0
    assert settings.face_recognition_threshold == 0.78
    assert settings.debug is False
    assert settings.has_openai_api_key() is False


def test_load_settings_from_env_and_hides_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Settings should parse `.env` values and never expose the API key in repr()."""
    secret_value = "sk-test-secret-value-12345"
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                f"OPENAI_API_KEY={secret_value}",
                "OPENAI_MODEL=gpt-4o",
                "ARDUINO_PORT=COM5",
                "ARDUINO_BAUD_RATE=9600",
                "CAMERA_INDEX=1",
                "EMMA_DEBUG=true",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(env_path=env_file)

    assert settings.has_openai_api_key() is True
    assert settings.openai_model == "gpt-4o"
    assert settings.arduino_port == "COM5"
    assert settings.arduino_baud_rate == 9600
    assert settings.camera_index == 1
    assert settings.debug is True
    assert secret_value not in repr(settings)

    # Clean up environment variables polluted by load_dotenv(override=True)
    for key in (
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "ARDUINO_PORT",
        "ARDUINO_BAUD_RATE",
        "CAMERA_INDEX",
        "FACE_RECOGNITION_THRESHOLD",
        "EMMA_DEBUG",
        "SERVO_DEFAULT_PIN",
        "LEFT_HAND_PIN",
        "LEFT_HAND_MODE",
        "LEFT_HAND_CONTINUOUS",
        "LEFT_HAND_PULSE_SECONDS",
        "RIGHT_HAND_PIN",
        "RIGHT_HAND_MODE",
        "RIGHT_HAND_CONTINUOUS",
        "RIGHT_HAND_PULSE_SECONDS",
        "HEAD_PIN",
        "HEAD_MODE",
        "HEAD_CONTINUOUS",
        "HEAD_PULSE_SECONDS",
        "VOICE_INPUT_MODE",
        "VOICE_LANGUAGE",
        "VOICE_LISTEN_TIMEOUT",
        "VOICE_PHRASE_LIMIT",
        "VOICE_MIC_INDEX",
        "ULTRASONIC_TRIG_PIN",
        "ULTRASONIC_ECHO_PIN",
        "AUTO_ULTRASONIC",
        "OLED_I2C_ADDRESS",
    ):
        monkeypatch.delenv(key, raising=False)

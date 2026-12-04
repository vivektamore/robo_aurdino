"""Unit tests for Phase 3 voice module (`voice/emma_voice.py`)."""

from __future__ import annotations

from typing import List

from config.settings import EmmaSettings
from voice.emma_voice import (
    EmmaMicrophoneUnavailableError,
    EmmaVoice,
    is_exit_command,
    normalize_command,
)


class FakeTTSEngine:
    """In-memory stand-in for pyttsx3 engine."""

    def __init__(self, fail_on_run: bool = False) -> None:
        self.spoken: List[str] = []
        self.fail_on_run = fail_on_run

    def say(self, text: str) -> None:
        self.spoken.append(text)

    def runAndWait(self) -> None:
        if self.fail_on_run:
            raise RuntimeError("Audio driver error")


def test_exit_command_matching() -> None:
    assert normalize_command("  Stop Emma!! ") == "stop emma"
    assert is_exit_command("stop emma") is True
    assert is_exit_command("Stop, Emma!") is True
    assert is_exit_command("EXIT") is True
    assert is_exit_command("quit") is True
    assert is_exit_command("please do not stop") is False
    assert is_exit_command("hello emma") is False


def test_speak_uses_tts_engine_and_prints() -> None:
    printed: List[str] = []
    tts = FakeTTSEngine()
    voice = EmmaVoice(
        settings=EmmaSettings(),
        tts_engine=tts,
        print_fn=printed.append,
    )

    spoke = voice.speak("Hello there")
    assert spoke is True
    assert tts.spoken == ["Hello there"]
    assert printed == ["EMMA: Hello there"]


def test_speak_handles_tts_failure_gracefully() -> None:
    printed: List[str] = []
    tts = FakeTTSEngine(fail_on_run=True)
    voice = EmmaVoice(
        settings=EmmaSettings(),
        tts_engine=tts,
        print_fn=printed.append,
    )

    spoke = voice.speak("Fallback text check")
    assert spoke is False
    assert printed[0] == "EMMA: Fallback text check"
    assert "Voice Warning" in printed[1]


def test_listen_text_mode_and_eof_exit() -> None:
    inputs = iter(["  hello emma  ", ""])
    voice = EmmaVoice(
        settings=EmmaSettings(voice_input_mode="text"),
        tts_engine=FakeTTSEngine(),
        input_fn=lambda _: next(inputs),
        print_fn=lambda _: None,
    )

    assert voice.listen(mode="text") == "hello emma"
    assert voice.listen(mode="text") is None

    def raise_eof(_: str) -> str:
        raise EOFError

    eof_voice = EmmaVoice(
        settings=EmmaSettings(),
        tts_engine=FakeTTSEngine(),
        input_fn=raise_eof,
        print_fn=lambda _: None,
    )
    assert eof_voice.listen_text() == "stop emma"


def test_auto_mode_falls_back_to_text_when_microphone_unavailable(monkeypatch) -> None:
    printed: List[str] = []
    voice = EmmaVoice(
        settings=EmmaSettings(voice_input_mode="auto"),
        tts_engine=FakeTTSEngine(),
        input_fn=lambda _: "typed fallback message",
        print_fn=printed.append,
    )

    def no_mic() -> str:
        raise EmmaMicrophoneUnavailableError("No microphone detected")

    monkeypatch.setattr(voice, "listen_microphone", no_mic)

    result = voice.listen(mode="auto")
    assert result == "typed fallback message"
    assert any("Switching to text input" in line for line in printed)

"""Unit tests for Phase 3 main conversation loop (`emma_main.py`)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pytest

import emma_main
from ai.emma_brain import EmmaBrainConnectionError


class FakeBrain:
    def __init__(self, replies: List[str] | None = None, fail_once: bool = False) -> None:
        self.replies = list(replies or ["I am doing well!"])
        self.fail_once = fail_once
        self.received: List[str] = []
        self.summary_saved: bool = False

    def save_session_summary(self) -> None:
        self.summary_saved = True

    def ask(self, text: str) -> str:
        self.received.append(text)
        if self.fail_once:
            self.fail_once = False
            raise EmmaBrainConnectionError("Temporary network issue")
        return self.replies.pop(0)


class FakeVoice:
    def __init__(self, inputs: List[Optional[str]]) -> None:
        self.inputs = list(inputs)
        self.spoken: List[str] = []

    def listen(self, mode: str = "auto") -> Optional[str]:
        return self.inputs.pop(0)

    def listen_text(self) -> Optional[str]:
        return "stop emma"

    def speak(self, text: str) -> bool:
        self.spoken.append(text)
        return True


def test_run_conversation_loop_handles_turns_errors_and_exit() -> None:
    brain = FakeBrain(replies=["Nice to meet you!"], fail_once=True)
    voice = FakeVoice(inputs=[None, "Hello Emma", "How are you?", "stop Emma"])

    exit_code = emma_main.run_conversation_loop(brain=brain, voice=voice, mode="text")

    assert exit_code == 0
    assert brain.summary_saved is True
    assert brain.received == ["Hello Emma", "How are you?"]
    assert "Nice to meet you!" in voice.spoken
    assert any("trouble reaching my AI service" in msg for msg in voice.spoken)
    assert any("Goodbye" in msg for msg in voice.spoken)


def test_main_returns_nonzero_when_api_key_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("OPENAI_API_KEY",):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setattr(
        emma_main,
        "load_settings",
        lambda: emma_main.EmmaSettings(project_root=tmp_path, openai_api_key=""),
    )

    assert emma_main.main(["--mode", "text"]) == 1

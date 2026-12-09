"""Unit tests for Phase 3 AI brain module (`ai/emma_brain.py`)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

try:
    import httpx2 as httpx
except ImportError:  # pragma: no cover - older openai versions use httpx
    import httpx
import pytest
from openai import APIConnectionError, APITimeoutError, AuthenticationError, RateLimitError

from ai.emma_brain import (
    EmmaBrain,
    EmmaBrainAPIError,
    EmmaBrainConfigError,
    EmmaBrainConnectionError,
)
from config.settings import EmmaSettings
from memory.emma_memory import EmmaMemory


class FakeCompletions:
    """Mock OpenAI chat.completions endpoint."""

    def __init__(self, reply_text: str = "Hello! I am EMMA.", error: Exception | None = None) -> None:
        self.reply_text = reply_text
        self.error = error
        self.calls: List[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply_text))]
        )


def _make_fake_client(completions: FakeCompletions) -> Any:
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def test_brain_raises_config_error_when_api_key_missing() -> None:
    settings = EmmaSettings(openai_api_key="")
    with pytest.raises(EmmaBrainConfigError):
        EmmaBrain(settings=settings)


def test_brain_raises_config_error_for_placeholder_key() -> None:
    settings = EmmaSettings(openai_api_key="your_openai_api_key_here")
    with pytest.raises(EmmaBrainConfigError):
        EmmaBrain(settings=settings)


def test_brain_ask_returns_reply_and_tracks_history() -> None:
    completions = FakeCompletions(reply_text="  Hi Vivek! How can I help?  ")
    brain = EmmaBrain(
        settings=EmmaSettings(openai_api_key="sk-test"),
        max_history_turns=2,
        client=_make_fake_client(completions),
    )

    reply1 = brain.ask("Hello Emma")
    assert reply1 == "Hi Vivek! How can I help?"
    assert len(completions.calls[0]["messages"]) == 2  # system + user

    brain.ask("Second question")
    # system + turn1 (2 msgs) + turn2 user
    assert len(completions.calls[1]["messages"]) == 4

    brain.ask("Third question")
    # max_history_turns=2 caps prior history to 4 msgs + system + current user = 6
    assert len(completions.calls[2]["messages"]) == 6

    brain.reset_history()
    brain.ask("After reset")
    assert len(completions.calls[3]["messages"]) == 2


def test_brain_rejects_blank_input() -> None:
    brain = EmmaBrain(
        settings=EmmaSettings(openai_api_key="sk-test"),
        client=_make_fake_client(FakeCompletions()),
    )
    with pytest.raises(ValueError):
        brain.ask("   ")


def test_brain_handles_blank_api_reply() -> None:
    brain = EmmaBrain(
        settings=EmmaSettings(openai_api_key="sk-test"),
        client=_make_fake_client(FakeCompletions(reply_text="   ")),
    )
    with pytest.raises(EmmaBrainAPIError):
        brain.ask("Hello")


def test_brain_handles_network_and_timeout_errors() -> None:
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    for err in (APIConnectionError(request=request), APITimeoutError(request=request)):
        brain = EmmaBrain(
            settings=EmmaSettings(openai_api_key="sk-test"),
            client=_make_fake_client(FakeCompletions(error=err)),
        )
        with pytest.raises(EmmaBrainConnectionError):
            brain.ask("Hello")


def test_brain_handles_auth_and_rate_limit_errors() -> None:
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response_401 = httpx.Response(401, request=request)
    response_429 = httpx.Response(429, request=request)

    for err in (
        AuthenticationError("bad key", response=response_401, body=None),
        RateLimitError("rate limited", response=response_429, body=None),
    ):
        brain = EmmaBrain(
            settings=EmmaSettings(openai_api_key="sk-test"),
            client=_make_fake_client(FakeCompletions(error=err)),
        )
        with pytest.raises(EmmaBrainAPIError):
            brain.ask("Hello")


def test_brain_retrieves_relevant_memories_for_context(tmp_path: Path) -> None:
    mem = EmmaMemory(file_path=tmp_path / "emma_memory.json")
    mem.save_memory("User's preferred name is Vivek", category="name")
    mem.save_memory("User likes building humanoid robots", category="preference")
    mem.save_memory("User drinks black coffee", category="fact")

    completions = FakeCompletions(reply_text="Hi Vivek! Robotics is awesome.")
    brain = EmmaBrain(
        settings=EmmaSettings(openai_api_key="sk-test"),
        client=_make_fake_client(completions),
        memory=mem,
    )

    reply = brain.ask("What do you think about humanoid robots?")
    assert reply == "Hi Vivek! Robotics is awesome."
    system_prompt_sent = completions.calls[0]["messages"][0]["content"]
    assert "Vivek" in system_prompt_sent
    assert "humanoid robots" in system_prompt_sent
    assert "black coffee" not in system_prompt_sent


def test_brain_memory_commands_and_clear_confirmation(tmp_path: Path) -> None:
    mem = EmmaMemory(file_path=tmp_path / "emma_memory.json")
    completions = FakeCompletions(reply_text="Normal OpenAI reply")
    brain = EmmaBrain(
        settings=EmmaSettings(openai_api_key="sk-test"),
        client=_make_fake_client(completions),
        memory=mem,
    )

    # Remember command stays local (does not call OpenAI)
    resp1 = brain.ask("Emma, remember this: I live in Pune")
    assert "I live in Pune" in resp1
    assert len(completions.calls) == 0

    # Casual question calls OpenAI and is NOT saved as a permanent memory
    resp_chat = brain.ask("What is 2 plus 2?")
    assert resp_chat == "Normal OpenAI reply"
    assert len(completions.calls) == 1
    assert len(mem.retrieve_memories()) == 1

    # Recall command reads local memory without calling OpenAI
    resp2 = brain.ask("Emma, what do you remember about me?")
    assert "I live in Pune" in resp2
    assert len(completions.calls) == 1

    # Clear all requires confirmation: 'no' cancels safely
    ask_confirm = brain.ask("Emma, clear all memories.")
    assert "Are you sure" in ask_confirm
    cancel_resp = brain.ask("no")
    assert "kept your memories safe" in cancel_resp
    assert len(mem.retrieve_memories()) == 1

    # Forget specific memory
    forget_resp = brain.ask("Emma, forget this: Pune")
    assert "forgot" in forget_resp.lower()
    assert mem.retrieve_memories() == []

    # Save again, then confirm clear all with 'yes'
    brain.ask("Emma, remember this: My favorite language is Python")
    assert len(mem.retrieve_memories()) == 1
    brain.ask("Emma, clear all memories.")
    confirm_resp = brain.ask("yes")
    assert "cleared" in confirm_resp.lower()
    assert mem.retrieve_memories() == []
    assert len(completions.calls) == 1


def test_brain_personalized_memory_per_recognized_face(tmp_path: Path) -> None:
    mem = EmmaMemory(file_path=tmp_path / "emma_memory.json")
    completions = FakeCompletions(reply_text="Sure Dhurvin, cricket it is!")
    client = _make_fake_client(completions)
    brain = EmmaBrain(
        settings=EmmaSettings(openai_api_key="sk-test-valid"),
        client=client,
        memory=mem,
    )

    brain.set_active_user("Dhurvin")
    r1 = brain.ask("Emma, remember this: favorite sport is cricket")
    assert "favorite sport is cricket" in r1

    brain.set_active_user("Vivek")
    r2 = brain.ask("Emma, remember this: favorite language is Python")
    assert "favorite language is Python" in r2

    # Active user summary prioritizes Dhurvin's saved memories when Dhurvin returns
    brain.set_active_user("Dhurvin")
    recall = brain.ask("Emma, what do you remember about me?")
    assert "Dhurvin" in recall
    assert "cricket" in recall

    brain.ask("What sport should we watch?")
    sys_prompt = completions.calls[-1]["messages"][0]["content"]
    assert "Person currently in front of EMMA: Dhurvin" in sys_prompt
    assert "favorite sport is cricket" in sys_prompt

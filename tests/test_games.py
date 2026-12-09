"""Unit tests for EMMA interactive games (`games/emma_games.py`)."""

from __future__ import annotations

from typing import List, Optional

import pytest

import emma_main
import games.emma_games as eg
from games.emma_games import (
    decide_rps_winner,
    parse_rps_choice,
    play_reflex_duel,
    play_stone_paper_scissors,
    play_trivia_quiz,
)
from gestures.emma_gestures import recognize_voice_intent
from tests.test_oled_face_engine import FakeBrainForIntegration, FakeVoiceForIntegration
from tests.test_voice_movements import FakePhase9SerialPort, _make_3servo_setup


def _intent_of(text: str) -> str:
    parsed = recognize_voice_intent(text)
    assert parsed is not None
    return parsed.intent


def test_game_voice_intents_and_rps_rules() -> None:
    assert _intent_of("play stone paper scissors") == "PLAY_RPS"
    assert _intent_of("rock paper scissors") == "PLAY_RPS"
    assert _intent_of("play reflex game") == "PLAY_REFLEX"
    assert _intent_of("play trivia quiz") == "PLAY_QUIZ"
    assert _intent_of("play a game") == "PLAY_GAME"

    assert parse_rps_choice("I pick stone!") == "stone"
    assert parse_rps_choice("rock") == "stone"
    assert parse_rps_choice("paper") == "paper"
    assert parse_rps_choice("scissor") == "scissors"
    assert parse_rps_choice("random chatter") is None

    assert decide_rps_winner("stone", "scissors") == "player"
    assert decide_rps_winner("stone", "paper") == "emma"
    assert decide_rps_winner("paper", "paper") == "draw"


def test_stone_paper_scissors_full_match_with_servos_and_oled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(eg, "play_sound_effect", lambda _eff: True)
    port = FakePhase9SerialPort()
    dispatcher, _ = _make_3servo_setup(port=port)
    display = dispatcher.display_controller
    assert display is not None

    # Round 1: stone vs scissors (Player 1-0); Round 2: stone vs paper (1-1); Round 3: paper vs stone (Player 2-1)
    voice = FakeVoiceForIntegration(["stone", "stone", "paper"])
    emma_picks = iter(["scissors", "paper", "stone"])

    result = play_stone_paper_scissors(
        voice=voice,
        dispatcher=dispatcher,
        mode="text",
        rounds=3,
        choice_fn=lambda _choices: next(emma_picks),
        sleep_fn=lambda _d: None,
    )
    assert "you won 2 to 1" in result.lower()
    assert any("SERVO_MOVE LEFT_HAND 125" in c for c in port.sent_commands)
    assert any(c == "DISPLAY_FACE RPS_ROCK" for c in port.sent_commands)
    assert any(c == "DISPLAY_FACE RPS_PAPER" for c in port.sent_commands)
    assert any(c == "DISPLAY_FACE RPS_SCISSORS" for c in port.sent_commands)
    assert any(c == "DISPLAY_FIELD MODE RPS_SCIS" for c in port.sent_commands)
    assert any(c == "DISPLAY_FIELD MODE RPS_PAPER" for c in port.sent_commands)
    assert any(c == "DISPLAY_FIELD MODE RPS_STONE" for c in port.sent_commands)


def test_conversation_loop_launches_rps_reflex_and_quiz(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(eg, "play_sound_effect", lambda _eff: True)
    port = FakePhase9SerialPort(distance_reply=b"OK:DISTANCE:18.0\n")
    dispatcher, _ = _make_3servo_setup(port=port)

    # 1. Reflex duel directly
    ticks = iter([10.0, 10.05, 10.35])
    reflex_voice = FakeVoiceForIntegration([])
    reflex_msg = play_reflex_duel(
        voice=reflex_voice,
        dispatcher=dispatcher,
        sleep_fn=lambda _d: None,
        clock_fn=lambda: next(ticks),
        delay_seconds=0.0,
    )
    assert "350 milliseconds" in reflex_msg

    # 2. Trivia quiz
    quiz_voice = FakeVoiceForIntegration(["Mars", "wrong guess", "90"])
    questions = eg.DEFAULT_TRIVIA_QUESTIONS[:3]
    quiz_msg = play_trivia_quiz(
        voice=quiz_voice,
        dispatcher=dispatcher,
        mode="text",
        num_questions=3,
        questions=questions,
        active_user_name="Vivek",
    )
    assert "2 out of 3" in quiz_msg
    assert any("Okay Vivek" in msg for msg in quiz_voice.spoken)

    # 3. Conversation loop "play a game" -> "stone paper scissors" -> quit game cleanly -> exit
    brain = FakeBrainForIntegration()
    loop_voice = FakeVoiceForIntegration(
        [
            "play a game",
            "stone paper scissors",
            "stop game",
            "stop Emma",
        ]
    )
    exit_code = emma_main.run_conversation_loop(
        brain=brain,  # type: ignore[arg-type]
        voice=loop_voice,  # type: ignore[arg-type]
        mode="text",
        dispatcher=dispatcher,
    )
    assert exit_code == 0
    assert any("Stopped the game!" in m for m in loop_voice.spoken)

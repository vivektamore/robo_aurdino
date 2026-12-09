"""Interactive robot mini-games for EMMA using OLED, servos, sensor, and voice.

Includes:
- Stone / Rock – Paper – Scissors (voice/text + OLED + safe celebration/countdown)
- Quick-Draw Reflex Duel (HC-SR04 ultrasonic hand-swipe reaction timer)
- EMMA Trivia Quiz (multi-question quiz with personalized greeting & OLED mood)
"""

from __future__ import annotations

import random
import re
import string
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from voice.emma_voice import EmmaVoiceError, is_exit_command, play_sound_effect

RPS_CHOICES: Tuple[str, ...] = ("stone", "paper", "scissors")

_RPS_SYNONYMS: Dict[str, str] = {
    "stone": "stone",
    "rock": "stone",
    "patthar": "stone",
    "pathar": "stone",
    "paper": "paper",
    "kagaz": "paper",
    "kaagaz": "paper",
    "scissors": "scissors",
    "scissor": "scissors",
    "sissor": "scissors",
    "sissors": "scissors",
    "kainchi": "scissors",
    "kaichi": "scissors",
}

_GAME_QUIT_PHRASES = {
    "quit game",
    "stop game",
    "exit game",
    "stop playing",
    "quit",
    "exit",
    "cancel",
}

DEFAULT_TRIVIA_QUESTIONS: Tuple[Dict[str, Any], ...] = (
    {
        "question": "Which planet is known as the Red Planet?",
        "answers": ("mars",),
        "display_answer": "Mars",
    },
    {
        "question": "What does CPU stand for in a computer?",
        "answers": ("central processing unit",),
        "display_answer": "Central Processing Unit",
    },
    {
        "question": "How many degrees are in a right angle?",
        "answers": ("90", "ninety"),
        "display_answer": "90",
    },
    {
        "question": "What gas do plants primarily absorb to make food?",
        "answers": ("carbon dioxide", "co2"),
        "display_answer": "Carbon dioxide",
    },
    {
        "question": "Which organ pumps blood through the human body?",
        "answers": ("heart", "the heart"),
        "display_answer": "Heart",
    },
    {
        "question": "In robotics, which sensor measures distance using sound waves?",
        "answers": ("ultrasonic", "ultrasonic sensor", "sonar", "hcsr04", "hc sr04"),
        "display_answer": "Ultrasonic sensor",
    },
)


def _clean_text(text: Optional[str]) -> str:
    if not isinstance(text, str):
        return ""
    table = str.maketrans("", "", string.punctuation)
    return " ".join(text.strip().lower().translate(table).split())


def _is_game_quit(text: Optional[str]) -> bool:
    cleaned = _clean_text(text)
    if not cleaned:
        return False
    return is_exit_command(cleaned) or cleaned in _GAME_QUIT_PHRASES or cleaned == "stop"


def _listen_once(voice: Any, mode: str) -> Optional[str]:
    try:
        return voice.listen(mode=mode)
    except EmmaVoiceError:
        listen_text = getattr(voice, "listen_text", None)
        if callable(listen_text):
            return listen_text()
        return None


def parse_rps_choice(text: Optional[str]) -> Optional[str]:
    """Extract 'stone', 'paper', or 'scissors' from user speech or text."""
    cleaned = _clean_text(text)
    if not cleaned:
        return None
    if cleaned in _RPS_SYNONYMS:
        return _RPS_SYNONYMS[cleaned]
    for token in cleaned.split():
        if token in _RPS_SYNONYMS:
            return _RPS_SYNONYMS[token]
    return None


def decide_rps_winner(player_choice: str, emma_choice: str) -> str:
    """Return 'player', 'emma', or 'draw' for normalized RPS choices."""
    p = parse_rps_choice(player_choice)
    e = parse_rps_choice(emma_choice)
    if p is None or e is None:
        raise ValueError(f"Invalid RPS choice: player={player_choice!r}, emma={emma_choice!r}")
    if p == e:
        return "draw"
    wins = {
        ("stone", "scissors"),
        ("paper", "stone"),
        ("scissors", "paper"),
    }
    return "player" if (p, e) in wins else "emma"


def _safe_update_oled(dispatcher: Any, mode_label: str, voice_state: str, emotion: str) -> None:
    face_engine = getattr(dispatcher, "face_engine", None)
    emo = getattr(dispatcher, "emotion", None)
    if emo is not None:
        try:
            emo.set_emotion(emotion, f"Game mode {mode_label}")
        except Exception:
            pass
    if face_engine is not None:
        face_engine.set_voice_state(voice_state, emotion=emotion, sync_now=False)
    updater = getattr(dispatcher, "_safe_update_display", None)
    if callable(updater):
        updater(operating_mode=mode_label)


def _safe_celebration_wave(dispatcher: Any) -> None:
    mover = getattr(dispatcher, "movement_controller", None)
    is_conn = getattr(dispatcher, "_is_connected", None)
    servo_ctrl = getattr(dispatcher, "servo_controller", None)
    if (
        mover is None
        or not (callable(is_conn) and is_conn())
        or getattr(dispatcher, "_obstacle_blocked", False)
        or (servo_ctrl is not None and getattr(servo_ctrl, "emergency_stopped", False))
    ):
        return
    try:
        servos = mover.get_movement_status().get("servos", {})
        if servos:
            mover.wave_hello(waves=1)
    except Exception:
        pass


def play_stone_paper_scissors(
    voice: Any,
    dispatcher: Any,
    mode: str = "auto",
    rounds: int = 3,
    choice_fn: Optional[Callable[[Sequence[str]], str]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    """Play an interactive Stone-Paper-Scissors match using voice/text + OLED + servos."""
    pick = choice_fn if choice_fn is not None else random.choice
    max_rounds = max(1, min(5, int(rounds)))
    needed_wins = (max_rounds // 2) + 1

    player_score = 0
    emma_score = 0
    draws = 0

    _safe_update_oled(dispatcher, "GAME_RPS", "HELLO", "happy")
    play_sound_effect("hands_up")
    voice.speak(
        f"Let's play Stone, Paper, Scissors! Best of {max_rounds}. "
        "Say stone, paper, or scissors — or say stop game anytime."
    )

    rounds_played = 0
    for round_idx in range(1, max_rounds + 1):
        # Animate pumping closed fist on OLED during countdown ("Stone, Paper, Scissors!")
        _safe_update_oled(dispatcher, f"RPS_R{round_idx}", "RPS_ROCK", "curious")
        play_sound_effect("hands_up")
        voice.speak(f"Round {round_idx}: Stone, Paper, Scissors, Shoot! Tell me your move.")

        user_input: Optional[str] = None
        player_move: Optional[str] = None
        for attempt in range(2):
            user_input = _listen_once(voice, mode)
            if _is_game_quit(user_input):
                _safe_update_oled(dispatcher, "READY", "WAITING", "calm")
                summary = (
                    f"Stopped the game! Final score — You: {player_score}, "
                    f"EMMA: {emma_score}, Draws: {draws}."
                )
                voice.speak(summary)
                return summary
            player_move = parse_rps_choice(user_input)
            if player_move is not None:
                break
            if attempt == 0:
                _safe_update_oled(dispatcher, f"RPS_R{round_idx}", "CONFUSED", "curious")
                voice.speak("Please say stone, paper, or scissors.")

        if player_move is None:
            _safe_update_oled(dispatcher, "READY", "WAITING", "calm")
            msg = "I did not catch your move cleanly, so let's pause Stone Paper Scissors for now."
            voice.speak(msg)
            return msg

        emma_move = str(pick(RPS_CHOICES))
        mode_tag = {
            "stone": "RPS_STONE",
            "paper": "RPS_PAPER",
            "scissors": "RPS_SCIS",
        }.get(emma_move, "GAME_RPS")
        face_expr = {
            "stone": "RPS_ROCK",
            "paper": "RPS_PAPER",
            "scissors": "RPS_SCISSORS",
        }.get(emma_move, "CURIOUS")
        outcome = decide_rps_winner(player_move, emma_move)
        rounds_played += 1

        if outcome == "player":
            player_score += 1
            _safe_update_oled(dispatcher, mode_tag, face_expr, "curious")
            play_sound_effect("recover")
            round_msg = (
                f"You chose {player_move}, I picked {emma_move}. "
                f"You win this round! Score: You {player_score}, EMMA {emma_score}."
            )
        elif outcome == "emma":
            emma_score += 1
            _safe_update_oled(dispatcher, mode_tag, face_expr, "happy")
            play_sound_effect("recover")
            _safe_celebration_wave(dispatcher)
            round_msg = (
                f"You chose {player_move}, I picked {emma_move}. "
                f"I win this round! Score: You {player_score}, EMMA {emma_score}."
            )
        else:
            draws += 1
            _safe_update_oled(dispatcher, mode_tag, face_expr, "calm")
            play_sound_effect("pew")
            round_msg = (
                f"We both chose {emma_move}! That's a tie. "
                f"Score: You {player_score}, EMMA {emma_score}."
            )

        voice.speak(round_msg)
        sleep_fn(0.2)

        if player_score >= needed_wins or emma_score >= needed_wins:
            break

    if player_score > emma_score:
        _safe_update_oled(dispatcher, "YOU_WIN!", "HELLO", "happy")
        play_sound_effect("recover")
        _safe_celebration_wave(dispatcher)
        final_msg = f"Congrats, you won {player_score} to {emma_score}! Great game!"
    elif emma_score > player_score:
        _safe_update_oled(dispatcher, "EMMA_WINS", "HELLO", "happy")
        play_sound_effect("recover")
        _safe_celebration_wave(dispatcher)
        final_msg = f"I won {emma_score} to {player_score}! Want a rematch?"
    else:
        _safe_update_oled(dispatcher, "TIE_GAME", "WAITING", "happy")
        final_msg = f"It's a {player_score} to {emma_score} draw after {rounds_played} rounds!"

    voice.speak(final_msg)
    _safe_update_oled(dispatcher, "READY", "WAITING", "calm")
    return final_msg


def play_reflex_duel(
    voice: Any,
    dispatcher: Any,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    delay_seconds: Optional[float] = None,
) -> str:
    """Measure user reaction speed by swiping a hand across HC-SR04 after beep."""
    sensor = getattr(dispatcher, "sensor_controller", None)
    is_conn = getattr(dispatcher, "_is_connected", None)
    sensor_ready = bool(
        callable(is_conn)
        and is_conn()
        and sensor is not None
        and sensor.get_sensor_status().get("initialized")
    )

    if not sensor_ready:
        msg = (
            "Reflex duel needs the HC-SR04 ultrasonic sensor connected on Arduino. "
            "Try Stone, Paper, Scissors or Trivia Quiz instead!"
        )
        voice.speak(msg)
        return msg

    wait_delay = float(delay_seconds) if delay_seconds is not None else random.uniform(1.2, 2.6)
    _safe_update_oled(dispatcher, "REFLEX_WAIT", "THINKING", "curious")
    voice.speak("Quick-draw reflex game! Keep your hand away, then wave right in front of my sensor when you hear the beep!")

    if wait_delay > 0:
        sleep_fn(wait_delay)

    _safe_update_oled(dispatcher, "REFLEX_GO!", "HANDS_UP", "alert")
    play_sound_effect("pew")
    voice.speak("GO!")
    start = clock_fn()
    deadline = start + 3.0
    reaction_ms: Optional[int] = None

    while clock_fn() < deadline:
        try:
            dist = float(sensor.read_distance())
            if 2.0 <= dist <= 25.0:
                reaction_ms = max(1, int(round((clock_fn() - start) * 1000.0)))
                break
        except Exception:
            pass
        sleep_fn(0.05)

    if reaction_ms is None:
        _safe_update_oled(dispatcher, "TOO_SLOW", "CONFUSED", "curious")
        msg = "Too slow! I didn't detect a hand within 3 seconds."
    else:
        _safe_update_oled(dispatcher, f"MS:{reaction_ms}", "HELLO", "happy")
        play_sound_effect("recover")
        _safe_celebration_wave(dispatcher)
        msg = f"Awesome reflexes! Your reaction time was {reaction_ms} milliseconds!"

    voice.speak(msg)
    _safe_update_oled(dispatcher, "READY", "WAITING", "calm")
    return msg


def play_trivia_quiz(
    voice: Any,
    dispatcher: Any,
    mode: str = "auto",
    num_questions: int = 3,
    questions: Optional[Sequence[Dict[str, Any]]] = None,
    active_user_name: Optional[str] = None,
) -> str:
    """Host a multi-question spoken trivia quiz with score tracking and OLED mood."""
    pool = list(questions) if questions is not None else list(DEFAULT_TRIVIA_QUESTIONS)
    if questions is None:
        random.shuffle(pool)
    count = max(1, min(len(pool), int(num_questions)))
    selected = pool[:count]

    greet_prefix = f"Okay {active_user_name}, " if active_user_name else ""
    _safe_update_oled(dispatcher, "QUIZ_START", "CURIOUS", "curious")
    voice.speak(f"{greet_prefix}let's play a {count}-question trivia quiz! Say stop game anytime to quit.")

    score = 0
    for idx, item in enumerate(selected, start=1):
        _safe_update_oled(dispatcher, f"QUIZ_Q{idx}", "CURIOUS", "curious")
        voice.speak(f"Question {idx}: {item['question']}")
        user_ans = _listen_once(voice, mode)
        if _is_game_quit(user_input := user_ans):
            _safe_update_oled(dispatcher, "READY", "WAITING", "calm")
            msg = f"Quiz ended early. Your score was {score} out of {idx - 1}."
            voice.speak(msg)
            return msg

        norm_ans = _clean_text(user_input)
        accepted = {_clean_text(a) for a in item["answers"]}
        matched = bool(norm_ans) and (
            norm_ans in accepted
            or any(re.search(rf"\b{re.escape(ans)}\b", norm_ans) for ans in accepted if ans)
        )
        if matched:
            score += 1
            _safe_update_oled(dispatcher, f"QUIZ_OK_{score}", "HELLO", "happy")
            play_sound_effect("recover")
            voice.speak(f"Correct! It's {item['display_answer']}. Score: {score}.")
        else:
            _safe_update_oled(dispatcher, f"QUIZ_Q{idx}", "CONFUSED", "curious")
            play_sound_effect("crack")
            voice.speak(f"Good try! The answer is {item['display_answer']}.")

    if score >= max(1, count - 1):
        _safe_update_oled(dispatcher, "QUIZ_WIN", "HELLO", "happy")
        _safe_celebration_wave(dispatcher)
        final_msg = f"Quiz complete! You scored {score} out of {count}. Well done!"
    else:
        _safe_update_oled(dispatcher, "QUIZ_DONE", "WAITING", "calm")
        final_msg = f"Quiz complete! You scored {score} out of {count}. Nice effort!"

    voice.speak(final_msg)
    _safe_update_oled(dispatcher, "READY", "WAITING", "calm")
    return final_msg

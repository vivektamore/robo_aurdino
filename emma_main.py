"""Main entry point for EMMA AI Humanoid Robot (Phase 3 + Phase 4).

Runs a modular conversation loop:
1. Listen to the user (microphone speech-to-text, or typed text fallback).
2. Check for an exit command such as "stop Emma".
3. Send the user's message to EMMA's brain (with local memory context/commands).
4. Speak EMMA's response through the laptop speakers (and print to console).
5. Save a concise local conversation summary when exiting.
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from ai.emma_brain import (
    EmmaBrain,
    EmmaBrainConfigError,
    EmmaBrainError,
)
from config.settings import EmmaSettings, load_settings
from memory.emma_memory import EmmaMemory
from voice.emma_voice import (
    EmmaVoice,
    EmmaVoiceError,
    is_exit_command,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line flags for selecting voice or text conversation mode."""
    parser = argparse.ArgumentParser(
        description="Run EMMA AI conversational voice assistant (Phase 3)."
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "voice", "text"),
        default=None,
        help=(
            "Input mode: 'auto' uses microphone and falls back to typing on errors, "
            "'voice' requires microphone, 'text' uses keyboard input only."
        ),
    )
    return parser.parse_args(argv)


def run_conversation_loop(
    brain: EmmaBrain,
    voice: EmmaVoice,
    mode: str = "auto",
) -> int:
    """Run the interactive listen -> think -> speak loop until 'stop Emma'."""
    voice.speak("Hello! I am EMMA. Say or type 'stop Emma' whenever you want to exit.")

    while True:
        try:
            user_text = voice.listen(mode=mode)
        except EmmaVoiceError as exc:
            print(f"[Voice Error] {exc}")
            print("[Voice Error] Falling back to text input for this turn.")
            user_text = voice.listen_text()

        if user_text is None:
            continue

        if is_exit_command(user_text):
            save_summary = getattr(brain, "save_session_summary", None)
            if callable(save_summary):
                save_summary()
            voice.speak("Goodbye! Shutting down conversation mode.")
            return 0

        try:
            reply = brain.ask(user_text)
        except EmmaBrainError as exc:
            print(f"[AI Error] {exc}")
            voice.speak("I had trouble reaching my AI service. Please check the error message.")
            continue

        voice.speak(reply)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Load configuration, initialize EMMA's brain and voice, and start loop."""
    args = parse_args(argv)
    settings: EmmaSettings = load_settings()
    active_mode = args.mode if args.mode is not None else settings.voice_input_mode

    memory = EmmaMemory()

    try:
        brain = EmmaBrain(settings=settings, memory=memory)
    except EmmaBrainConfigError as exc:
        print(f"[Configuration Error] {exc}")
        return 1

    voice = EmmaVoice(settings=settings)

    try:
        return run_conversation_loop(brain=brain, voice=voice, mode=active_mode)
    except KeyboardInterrupt:
        brain.save_session_summary()
        print("\nEMMA: Interrupted by user. Exiting safely.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

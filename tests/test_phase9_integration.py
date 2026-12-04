"""Standalone Phase 9 integration test (runs with mocked or disabled hardware).

Run via pytest:
    python -m pytest tests/test_phase9_integration.py -v

Run as a standalone integration test script:
    python -m tests.test_phase9_integration --mode mocked
    python -m tests.test_phase9_integration --mode disabled
"""

from __future__ import annotations

import argparse
from typing import List, Optional, Sequence

import emma_main
from tests.test_voice_movements import FakePhase9SerialPort, _make_3servo_setup


class FakeBrainForIntegration:
    """Mock OpenAI brain verifying AI replies never trigger hardware."""

    def __init__(self) -> None:
        self.calls: List[str] = []
        self.summary_saved = False

    def ask(self, text: str) -> str:
        self.calls.append(text)
        return "AI reply: Let's execute SERVO_MOVE HEAD 180 and STOP!"

    def save_session_summary(self) -> None:
        self.summary_saved = True


class FakeVoiceForIntegration:
    """Mock microphone/speaker loop for deterministic integration testing."""

    def __init__(self, utterances: List[str]) -> None:
        self._utterances = list(utterances)
        self.spoken: List[str] = []

    def listen(self, mode: str = "auto") -> Optional[str]:
        return self._utterances.pop(0) if self._utterances else "stop Emma"

    def listen_text(self) -> Optional[str]:
        return "stop Emma"

    def speak(self, text: str) -> bool:
        self.spoken.append(text)
        return True


def test_end_to_end_voice_to_hardware_mocked_integration() -> None:
    dispatcher, port = _make_3servo_setup(port=FakePhase9SerialPort())
    brain = FakeBrainForIntegration()
    voice = FakeVoiceForIntegration(
        [
            "Hey Emma raise your left hand",
            "look right",
            "check distance",
            "check status",
            "return to neutral",
            "Tell me something funny",  # AI reply contains fake SERVO_MOVE text, must NOT execute
            "emergency stop",
            "stop Emma",
        ]
    )

    exit_code = emma_main.run_conversation_loop(
        brain=brain,  # type: ignore[arg-type]
        voice=voice,  # type: ignore[arg-type]
        mode="text",
        dispatcher=dispatcher,
    )

    assert exit_code == 0
    assert brain.calls == ["Tell me something funny"]
    assert brain.summary_saved is True
    assert not any("180" in cmd for cmd in port.sent_commands)
    assert port.safe_stopped is True
    assert any("Moved left hand to 125 degrees" in msg for msg in voice.spoken)
    assert any("Turned head right to 60 degrees" in msg for msg in voice.spoken)
    assert any("42.0 centimetres" in msg for msg in voice.spoken)
    assert any("Returned 3 joint(s) to neutral" in msg for msg in voice.spoken)
    assert any("Emergency stop activated" in msg for msg in voice.spoken)

    display_state = dispatcher.display_controller.get_display_status()  # type: ignore[union-attr]
    assert display_state["fields"]["SERVO"] == "STOPPED"
    assert display_state["fields"]["MODE"] == "SAFE_STOP"


def test_end_to_end_with_hardware_disabled() -> None:
    dispatcher = emma_main.EmmaCommandDispatcher()
    brain = FakeBrainForIntegration()
    voice = FakeVoiceForIntegration(
        [
            "move right hand",
            "check distance",
            "check status",
            "Hello Emma",
            "stop Emma",
        ]
    )

    exit_code = emma_main.run_conversation_loop(
        brain=brain,  # type: ignore[arg-type]
        voice=voice,  # type: ignore[arg-type]
        mode="text",
        dispatcher=dispatcher,
    )

    assert exit_code == 0
    assert brain.calls == ["Hello Emma"]
    assert any("Arduino is not connected" in msg for msg in voice.spoken)
    assert any("cannot confirm the area is clear" in msg for msg in voice.spoken)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Standalone Phase 9 voice-to-hardware integration test."
    )
    parser.add_argument(
        "--mode",
        choices=("mocked", "disabled"),
        default="mocked",
        help="Run with mocked Arduino serial ('mocked') or hardware disabled ('disabled').",
    )
    args = parser.parse_args(argv)

    if args.mode == "mocked":
        test_end_to_end_voice_to_hardware_mocked_integration()
        print("Phase 9 mocked end-to-end integration test PASSED.")
    else:
        test_end_to_end_with_hardware_disabled()
        print("Phase 9 hardware-disabled integration test PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

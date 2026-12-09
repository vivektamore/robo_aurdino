"""EMMA's voice input (speech-to-text) and voice output (text-to-speech) module.

Phase 3: Uses SpeechRecognition + PyAudio for microphone listening,
pyttsx3 for speaking responses through laptop speakers, and provides
a reliable text-input fallback when no microphone is available.
"""

from __future__ import annotations

import string
import time
from typing import Any, Callable, Optional

import pyttsx3
import speech_recognition as sr

from config.settings import EmmaSettings, load_settings

EXIT_PHRASES = {
    "stop emma",
    "emma stop",
    "exit",
    "quit",
    "goodbye emma",
    "bye emma",
}

_SOUND_EFFECT_SEQUENCES = {
    "hands_up": ((520, 70), (880, 110)),
    "pew": ((1300, 55), (900, 55), (480, 80)),
    "crack": ((260, 60), (980, 55), (210, 95)),
    "recover": ((523, 70), (659, 70), (784, 110)),
}


def play_sound_effect(effect: str) -> bool:
    """Play a short retro beep sequence on Windows speakers; safe no-op otherwise."""
    seq = _SOUND_EFFECT_SEQUENCES.get(str(effect).strip().lower())
    if not seq:
        return False
    try:
        import winsound

        for freq, dur_ms in seq:
            winsound.Beep(int(freq), int(dur_ms))
        return True
    except Exception:
        return False


class EmmaVoiceError(Exception):
    """Base exception for voice input/output errors."""


class EmmaMicrophoneUnavailableError(EmmaVoiceError):
    """Raised when no working microphone or PyAudio device is available."""


def normalize_command(text: str) -> str:
    """Lowercase and strip punctuation/extra whitespace for command matching."""
    stripped = text.strip().lower()
    table = str.maketrans("", "", string.punctuation)
    return " ".join(stripped.translate(table).split())


def is_exit_command(text: str) -> bool:
    """Return True if the user spoke or typed an exit phrase like 'stop Emma'."""
    return normalize_command(text) in EXIT_PHRASES


class EmmaVoice:
    """Handles listening via microphone (with text fallback) and speaking via TTS."""

    def __init__(
        self,
        settings: Optional[EmmaSettings] = None,
        recognizer: Optional[sr.Recognizer] = None,
        tts_engine: Optional[Any] = None,
        input_fn: Callable[[str], str] = input,
        print_fn: Callable[[str], None] = print,
        on_state_change: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.settings = settings if settings is not None else load_settings()
        self._recognizer: Any = recognizer if recognizer is not None else sr.Recognizer()
        self._tts_engine = tts_engine
        self._tts_initialized = tts_engine is not None
        self._tts_failed = False
        self._mic_calibrated = False
        self._last_spoke_at = 0.0
        self._input_fn = input_fn
        self._print_fn = print_fn
        self._on_state_change = on_state_change

        if recognizer is None:
            self._recognizer.pause_threshold = 0.8
            self._recognizer.phrase_threshold = 0.35
            self._recognizer.non_speaking_duration = 0.45
            self._recognizer.dynamic_energy_threshold = False

    def _notify_state(self, state: str) -> None:
        """Emit non-blocking voice pipeline state notifications if subscribed."""
        if callable(self._on_state_change):
            try:
                self._on_state_change(state)
            except Exception:
                pass

    def _ensure_tts_engine(self) -> Optional[Any]:
        """Initialize pyttsx3 lazily so missing audio drivers do not crash startup."""
        if self._tts_initialized:
            return self._tts_engine
        if self._tts_failed:
            return None

        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self.settings.voice_tts_rate)
            engine.setProperty("volume", self.settings.voice_tts_volume)
            self._tts_engine = engine
            self._tts_initialized = True
            return self._tts_engine
        except Exception as exc:
            self._tts_failed = True
            self._print_fn(
                f"[Voice Warning] Text-to-speech unavailable ({exc}). "
                "Continuing with text output only."
            )
            return None

    def speak(self, text: str) -> bool:
        """Speak text through speakers. Returns True if spoken, False if fallback only."""
        cleaned = text.strip()
        if not cleaned:
            return False

        self._print_fn(f"EMMA: {cleaned}")

        engine = self._ensure_tts_engine()
        if engine is None:
            return False

        try:
            engine.say(cleaned)
            engine.runAndWait()
            self._last_spoke_at = time.monotonic()
            return True
        except Exception as exc:
            self._print_fn(
                f"[Voice Warning] Could not play audio response ({exc})."
            )
            return False

    def is_microphone_available(self) -> bool:
        """Check whether at least one microphone input device can be opened."""
        try:
            with sr.Microphone(device_index=self.settings.voice_mic_index) as _:
                return True
        except Exception:
            return False

    def listen_microphone(self) -> Optional[str]:
        """Listen once on the default microphone and transcribe speech to text.

        Returns the recognized text, or None if no speech was understood/heard.
        Raises EmmaMicrophoneUnavailableError if the microphone cannot be opened.
        Raises EmmaVoiceError on speech recognition service/network failures.
        """
        if self._last_spoke_at > 0.0:
            settle_remaining = 0.35 - (time.monotonic() - self._last_spoke_at)
            if settle_remaining > 0.0:
                time.sleep(settle_remaining)

        try:
            with sr.Microphone(device_index=self.settings.voice_mic_index) as source:
                current_threshold = getattr(self._recognizer, "energy_threshold", 300)
                if not self._mic_calibrated or current_threshold > 1200:
                    self._print_fn("EMMA: Adjusting for background noise... please wait.")
                    self._recognizer.adjust_for_ambient_noise(source, duration=0.6)
                    calibrated = getattr(self._recognizer, "energy_threshold", 300)
                    if isinstance(calibrated, (int, float)):
                        self._recognizer.energy_threshold = int(
                            max(250.0, min(750.0, float(calibrated)))
                        )
                    self._mic_calibrated = True

                self._print_fn("EMMA: Listening... (speak now)")
                self._notify_state("LISTENING")
                audio = self._recognizer.listen(
                    source,
                    timeout=self.settings.voice_listen_timeout,
                    phrase_time_limit=self.settings.voice_phrase_limit,
                )
        except sr.WaitTimeoutError:
            if getattr(self._recognizer, "energy_threshold", 300) > 1200:
                self._mic_calibrated = False
            self._notify_state("WAITING")
            self._print_fn("[Voice] No speech detected before timeout.")
            return None
        except (OSError, AttributeError) as exc:
            raise EmmaMicrophoneUnavailableError(
                f"Microphone is unavailable or PyAudio could not open an audio device: {exc}"
            ) from exc
        except Exception as exc:
            raise EmmaMicrophoneUnavailableError(
                f"Failed to capture audio from microphone: {exc}"
            ) from exc

        raw_fn = getattr(audio, "get_raw_data", None)
        sr_rate = getattr(audio, "sample_rate", None)
        sr_width = getattr(audio, "sample_width", None)
        if (
            callable(raw_fn)
            and isinstance(sr_rate, int)
            and isinstance(sr_width, int)
            and sr_rate > 0
            and sr_width > 0
        ):
            clip_seconds = len(raw_fn()) / float(sr_rate * sr_width)
            if clip_seconds < 0.30:
                return None

        try:
            recognize_google = getattr(self._recognizer, "recognize_google")
            transcript = str(
                recognize_google(
                    audio,
                    language=self.settings.voice_language,
                )
            )
            cleaned = transcript.strip()
            if cleaned:
                self._print_fn(f"You (voice): {cleaned}")
            return cleaned or None
        except sr.UnknownValueError:
            if getattr(self._recognizer, "energy_threshold", 300) > 1200:
                self._mic_calibrated = False
            self._notify_state("CONFUSED")
            self._print_fn("[Voice] Sorry, I could not understand what was said.")
            return None
        except sr.RequestError as exc:
            raise EmmaVoiceError(
                f"Speech recognition service failed (check internet connection): {exc}"
            ) from exc

    def listen_text(self, prompt: str = "You (type): ") -> Optional[str]:
        """Read a line of text input as a microphone-free fallback."""
        try:
            entered = self._input_fn(prompt)
        except (EOFError, KeyboardInterrupt):
            return "stop emma"
        cleaned = entered.strip()
        return cleaned if cleaned else None

    def listen(self, mode: Optional[str] = None) -> Optional[str]:
        """Capture user input using 'voice', 'text', or 'auto' (voice with text fallback)."""
        active_mode = (mode or self.settings.voice_input_mode).strip().lower()
        if active_mode == "text":
            return self.listen_text()

        if active_mode == "voice":
            return self.listen_microphone()

        # 'auto' mode: try microphone, fall back cleanly to typed input if unavailable.
        try:
            return self.listen_microphone()
        except EmmaMicrophoneUnavailableError as exc:
            self._print_fn(f"[Voice Fallback] {exc}")
            self._print_fn("[Voice Fallback] Switching to text input for this turn.")
            return self.listen_text()
        except EmmaVoiceError as exc:
            self._print_fn(f"[Voice Fallback] {exc}")
            self._print_fn("[Voice Fallback] Switching to text input for this turn.")
            return self.listen_text()

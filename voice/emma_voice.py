"""EMMA's voice input (speech-to-text) and voice output (text-to-speech) module.

Phase 3: Uses SpeechRecognition + PyAudio for microphone listening,
pyttsx3 for speaking responses through laptop speakers, and provides
a reliable text-input fallback when no microphone is available.
"""

from __future__ import annotations

import io
import os
import string
import tempfile
import time
import wave
from typing import Any, Callable, Optional

import numpy as np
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
    "sing_melody": (
        (523, 120),
        (659, 120),
        (784, 120),
        (1046, 180),
        (784, 110),
        (880, 120),
        (1046, 220),
    ),
    "sing_verse": ((659, 110), (784, 110), (880, 130), (1046, 200)),
}


def transform_pcm_to_robo_child(
    pcm_samples: np.ndarray,
    sample_rate: int,
    pitch_factor: float = 1.28,
    ring_hz: float = 38.0,
) -> np.ndarray:
    """Shift pitch up into a cute childish register and add light EMO robo timbre."""
    if pcm_samples.size == 0 or sample_rate <= 0:
        return pcm_samples

    mono = pcm_samples.astype(np.float32)
    # Trim excessive leading/trailing silence so EMMA replies snap cleanly.
    non_silent = np.where(np.abs(mono) > 120.0)[0]
    if non_silent.size > 0:
        pad = int(sample_rate * 0.025)
        start = max(0, int(non_silent[0]) - pad)
        end = min(len(mono), int(non_silent[-1]) + pad)
        mono = mono[start:end]

    factor = max(0.8, min(1.8, float(pitch_factor)))
    if abs(factor - 1.0) > 1e-3 and len(mono) > 8:
        new_len = max(4, int(round(len(mono) / factor)))
        old_idx = np.arange(len(mono), dtype=np.float32)
        new_idx = np.linspace(0.0, float(len(mono) - 1), num=new_len, dtype=np.float32)
        pitched = np.interp(new_idx, old_idx, mono)
    else:
        pitched = mono

    t = np.arange(len(pitched), dtype=np.float32) / float(sample_rate)
    ring_wave = np.sin(2.0 * np.pi * float(ring_hz) * t)
    # Subtle EMO-like robotic harmonic blend + tiny crisp metallic echo (12ms)
    blended = (pitched * 0.82) + (pitched * ring_wave * 0.18)
    echo_shift = max(1, int(sample_rate * 0.012))
    if len(blended) > echo_shift:
        blended[echo_shift:] += pitched[:-echo_shift] * 0.12

    clipped = np.clip(np.round(blended), -32767.0, 32767.0)
    return clipped.astype(np.int16)


def synthesize_robo_child_wav(
    text: str,
    pitch_factor: float = 1.28,
    volume: float = 1.0,
) -> Optional[bytes]:
    """Render SAPI5 TTS to WAV in memory and transform into a childish EMO robot voice."""
    try:
        import win32com.client
    except Exception:
        return None

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = tmp.name
    tmp.close()
    try:
        speaker = win32com.client.Dispatch("SAPI.SpVoice")
        try:
            voices = speaker.GetVoices()
            for idx in range(voices.Count):
                v = voices.Item(idx)
                desc = str(v.GetDescription()).lower()
                if any(tok in desc for tok in ("zira", "hazel", "eva", "heera", "female")):
                    speaker.Voice = v
                    break
        except Exception:
            pass

        # Slightly slower SAPI rate offsets the pitch-up speedup so speech stays crisp.
        speaker.Rate = -2 if pitch_factor >= 1.15 else 0
        speaker.Volume = max(0, min(100, int(round(float(volume) * 100.0))))

        stream = win32com.client.Dispatch("SAPI.SpFileStream")
        stream.Open(tmp_path, 3)  # SSFMCreateForWrite
        try:
            speaker.AudioOutputStream = stream
            speaker.Speak(text)
        finally:
            stream.Close()

        with wave.open(tmp_path, "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            raw_frames = wf.readframes(wf.getnframes())

        if sampwidth != 2 or not raw_frames:
            return None

        arr = np.frombuffer(raw_frames, dtype=np.int16)
        if n_channels > 1:
            arr = arr[::n_channels]

        processed = transform_pcm_to_robo_child(
            arr,
            sample_rate=framerate,
            pitch_factor=pitch_factor,
        )
        out_buf = io.BytesIO()
        with wave.open(out_buf, "wb") as out_wf:
            out_wf.setnchannels(1)
            out_wf.setsampwidth(2)
            out_wf.setframerate(framerate)
            out_wf.writeframes(processed.tobytes())
        return out_buf.getvalue()
    except Exception:
        return None
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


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
        self._tts_custom_injected = tts_engine is not None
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
            try:
                voices = engine.getProperty("voices") or []
                for v in voices:
                    name = f"{getattr(v, 'name', '')} {getattr(v, 'id', '')}".lower()
                    if any(tok in name for tok in ("zira", "hazel", "heera", "female")):
                        engine.setProperty("voice", v.id)
                        break
            except Exception:
                pass
            base_rate = self.settings.voice_tts_rate
            if getattr(self.settings, "voice_style", "robo_child") == "robo_child":
                base_rate = max(base_rate, 190)
            engine.setProperty("rate", base_rate)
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

    def _speak_robo_child_windows(self, text: str) -> bool:
        """Synthesize & play childish robotic EMO voice on Windows via SAPI5 + numpy."""
        wav_bytes = synthesize_robo_child_wav(
            text=text,
            pitch_factor=getattr(self.settings, "voice_pitch_factor", 1.28),
            volume=self.settings.voice_tts_volume,
        )
        if not wav_bytes:
            return False
        try:
            import winsound

            winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
            return True
        except Exception:
            return False

    def speak(self, text: str) -> bool:
        """Speak text through speakers. Returns True if spoken, False if fallback only."""
        cleaned = text.strip()
        if not cleaned:
            return False

        self._print_fn(f"EMMA: {cleaned}")

        if (
            not self._tts_custom_injected
            and getattr(self.settings, "voice_style", "robo_child") == "robo_child"
            and self._speak_robo_child_windows(cleaned)
        ):
            self._last_spoke_at = time.monotonic()
            return True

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

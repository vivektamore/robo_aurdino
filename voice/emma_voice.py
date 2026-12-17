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


MELODY_PRESETS: dict[str, tuple[float, tuple[int, ...]]] = {
    "happy_pop": (118.0, (0, 4, 7, 9, 7, 4, 5, 9, 7, 4, 2, 0)),
    "birthday": (104.0, (0, 0, 2, 0, 5, 4, 0, 0, 2, 0, 7, 5)),
    "twinkle": (102.0, (0, 0, 7, 7, 9, 9, 7, 5, 5, 4, 4, 2, 2, 0)),
    "jingle": (124.0, (4, 4, 4, 4, 4, 4, 4, 7, 0, 2, 4, 4)),
    "bollywood": (116.0, (0, 2, 4, 7, 9, 12, 9, 7, 4, 2, 0)),
    "lullaby": (84.0, (4, 7, 4, 7, 4, 7, 9, 7, 5, 2)),
    "rap": (105.0, (0, 0, 3, 0, 0, 5, 3, 0)),
}


def _pitch_shift_preserve_duration(
    segment: np.ndarray,
    sample_rate: int,
    pitch_ratio: float,
) -> np.ndarray:
    """Time-preserving pitch shift via Hann-windowed OLA + resampling."""
    n = len(segment)
    if n < 32 or abs(pitch_ratio - 1.0) <= 1e-3:
        return segment.astype(np.float32)

    ratio = max(0.75, min(1.85, float(pitch_ratio)))
    win = min(640, max(128, (n // 4) * 2))
    hop_in = max(32, win // 4)
    hop_out = max(16, int(round(hop_in * ratio)))
    if n <= win:
        new_len = max(8, int(round(n / ratio)))
        resamp = np.interp(
            np.linspace(0.0, float(n - 1), num=new_len, dtype=np.float32),
            np.arange(n, dtype=np.float32),
            segment.astype(np.float32),
        )
        return np.interp(
            np.linspace(0.0, float(len(resamp) - 1), num=n, dtype=np.float32),
            np.arange(len(resamp), dtype=np.float32),
            resamp,
        ).astype(np.float32)

    hann = np.hanning(win).astype(np.float32)
    n_frames = (n - win) // hop_in + 1
    out_len = (n_frames - 1) * hop_out + win
    stretched = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)
    src = segment.astype(np.float32)
    hann_sq = hann * hann
    for idx in range(n_frames):
        i_in = idx * hop_in
        i_out = idx * hop_out
        stretched[i_out : i_out + win] += src[i_in : i_in + win] * hann
        norm[i_out : i_out + win] += hann_sq
    safe_norm = np.where(norm > 1e-4, norm, 1.0)
    stretched = stretched / safe_norm

    return np.interp(
        np.linspace(0.0, float(len(stretched) - 1), num=n, dtype=np.float32),
        np.arange(len(stretched), dtype=np.float32),
        stretched,
    ).astype(np.float32)


def _synthesize_backing_track(
    total_samples: int,
    sample_rate: int,
    semitones: tuple[int, ...],
    bpm: float,
    root_hz: float = 523.25,
) -> np.ndarray:
    """Synthesize soft EMO music-box melody + rhythmic beat pulse."""
    if total_samples <= 0 or sample_rate <= 0:
        return np.zeros(0, dtype=np.float32)

    t = np.arange(total_samples, dtype=np.float32) / float(sample_rate)
    notes = semitones if semitones else (0,)
    beat_sec = 60.0 / max(60.0, min(160.0, float(bpm)))
    note_len = max(1, total_samples // len(notes))

    melody = np.zeros(total_samples, dtype=np.float32)
    for idx, semi in enumerate(notes):
        start = idx * note_len
        end = total_samples if idx == len(notes) - 1 else min(total_samples, (idx + 1) * note_len)
        if end <= start:
            continue
        seg_t = np.arange(end - start, dtype=np.float32) / float(sample_rate)
        freq = float(root_hz) * (2.0 ** (float(semi) / 12.0))
        env = np.exp(-3.6 * seg_t) * np.minimum(1.0, seg_t / 0.015)
        tone = (
            0.70 * np.sin(2.0 * np.pi * freq * seg_t)
            + 0.22 * np.sin(2.0 * np.pi * (2.0 * freq) * seg_t)
            + 0.08 * np.sin(2.0 * np.pi * (3.0 * freq) * seg_t)
        )
        melody[start:end] += tone * env * 4200.0

    # Soft kick on main beats + crisp hat pulse on half-beats for rhythm
    drums = np.zeros(total_samples, dtype=np.float32)
    step_samples = max(1, int(round(sample_rate * (beat_sec / 2.0))))
    rng = np.random.default_rng(seed=7)
    for beat_idx, b_start in enumerate(range(0, total_samples, step_samples)):
        if beat_idx % 2 == 0:
            k_len = min(total_samples - b_start, int(sample_rate * 0.09))
            kt = np.arange(k_len, dtype=np.float32) / float(sample_rate)
            k_freq = 115.0 * np.exp(-18.0 * kt) + 46.0
            k_env = np.exp(-26.0 * kt)
            drums[b_start : b_start + k_len] += np.sin(2.0 * np.pi * k_freq * kt) * k_env * 3400.0
        else:
            h_len = min(total_samples - b_start, int(sample_rate * 0.035))
            ht = np.arange(h_len, dtype=np.float32) / float(sample_rate)
            hat = rng.standard_normal(h_len).astype(np.float32) * np.exp(-75.0 * ht)
            drums[b_start : b_start + h_len] += hat * 1500.0

    return melody + drums + 0.0 * t


def transform_pcm_to_singing(
    pcm_samples: np.ndarray,
    sample_rate: int,
    melody_name: str = "happy_pop",
    base_pitch: float = 1.24,
    add_backing: bool = True,
) -> np.ndarray:
    """Bend speech across musical scale intervals and mix rhythmic accompaniment."""
    if pcm_samples.size == 0 or sample_rate <= 0:
        return pcm_samples

    mono = pcm_samples.astype(np.float32)
    non_silent = np.where(np.abs(mono) > 120.0)[0]
    if non_silent.size > 0:
        pad = int(sample_rate * 0.025)
        start = max(0, int(non_silent[0]) - pad)
        end = min(len(mono), int(non_silent[-1]) + pad)
        mono = mono[start:end]

    preset_key = str(melody_name).strip().lower()
    bpm, semitones = MELODY_PRESETS.get(preset_key, MELODY_PRESETS["happy_pop"])
    total = len(mono)
    if total < 64:
        return transform_pcm_to_robo_child(pcm_samples, sample_rate, pitch_factor=base_pitch)

    n_notes = min(len(semitones), max(4, total // max(1, int(sample_rate * 0.16))))
    notes = semitones[:n_notes]
    chunk_len = max(1, total // n_notes)
    fade = min(int(sample_rate * 0.015), max(1, chunk_len // 6))

    sung = np.zeros(total, dtype=np.float32)
    for idx, semi in enumerate(notes):
        s_idx = idx * chunk_len
        e_idx = total if idx == n_notes - 1 else min(total, (idx + 1) * chunk_len)
        ratio = max(0.85, min(1.75, float(base_pitch) * (2.0 ** (float(semi) / 12.0))))
        shifted = _pitch_shift_preserve_duration(mono[s_idx:e_idx], sample_rate, ratio)
        if len(shifted) > 2 * fade and fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            shifted[:fade] *= ramp
            shifted[-fade:] *= (1.0 - ramp)
        sung[s_idx:e_idx] += shifted

    # Add gentle singing vibrato + cute EMO robot shimmer
    t = np.arange(total, dtype=np.float32) / float(sample_rate)
    vibrato = 1.0 + 0.03 * np.sin(2.0 * np.pi * 5.5 * t)
    robo_shimmer = np.sin(2.0 * np.pi * 34.0 * t)
    voice_mix = (sung * vibrato * 0.88) + (sung * robo_shimmer * 0.10)

    tail = int(sample_rate * 0.18) if add_backing else 0
    full_len = total + tail
    combined = np.zeros(full_len, dtype=np.float32)
    combined[:total] = voice_mix

    if add_backing:
        backing = _synthesize_backing_track(
            total_samples=full_len,
            sample_rate=sample_rate,
            semitones=semitones,
            bpm=bpm,
        )
        combined += backing * 0.72

    peak = float(np.max(np.abs(combined))) if combined.size else 0.0
    if peak > 30000.0:
        combined *= 30000.0 / peak
    return np.clip(np.round(combined), -32767.0, 32767.0).astype(np.int16)


def synthesize_singing_wav(
    text: str,
    melody_name: str = "happy_pop",
    base_pitch: float = 1.24,
    volume: float = 1.0,
) -> Optional[bytes]:
    """Render a lyrical line via SAPI5 and transform it into musical singing WAV."""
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

        speaker.Rate = -2
        speaker.Volume = max(0, min(100, int(round(float(volume) * 100.0))))

        stream = win32com.client.Dispatch("SAPI.SpFileStream")
        stream.Open(tmp_path, 3)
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

        sung_pcm = transform_pcm_to_singing(
            arr,
            sample_rate=framerate,
            melody_name=melody_name,
            base_pitch=base_pitch,
            add_backing=True,
        )
        out_buf = io.BytesIO()
        with wave.open(out_buf, "wb") as out_wf:
            out_wf.setnchannels(1)
            out_wf.setsampwidth(2)
            out_wf.setframerate(framerate)
            out_wf.writeframes(sung_pcm.tobytes())
        return out_buf.getvalue()
    except Exception:
        return None
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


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


def list_microphones() -> list[dict[str, Any]]:
    """Return available PyAudio input microphones with their device indices."""
    try:
        import pyaudio

        pa = pyaudio.PyAudio()
        devices: list[dict[str, Any]] = []
        try:
            count = pa.get_device_count()
            for idx in range(count):
                info = pa.get_device_info_by_index(idx)
                if int(info.get("maxInputChannels", 0)) > 0:
                    devices.append(
                        {
                            "index": idx,
                            "name": str(info.get("name", f"Device {idx}")),
                            "sample_rate": int(float(info.get("defaultSampleRate", 16000))),
                        }
                    )
        finally:
            pa.terminate()
        return devices
    except Exception:
        return []


class EmmaVoice:
    """Handles listening via microphone (with text fallback) and speaking via TTS."""

    def __init__(
        self,
        settings: Optional[EmmaSettings] = None,
        recognizer: Optional[Any] = None,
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
        self._validated_mic_index: Optional[int] = None
        self._stt_client: Optional[Any] = None
        self._last_spoke_at = 0.0
        self._input_fn = input_fn
        self._print_fn = print_fn
        self._on_state_change = on_state_change

        if recognizer is None:
            self._recognizer.pause_threshold = 0.55
            self._recognizer.phrase_threshold = 0.20
            self._recognizer.non_speaking_duration = 0.35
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
            engine: Any = pyttsx3.init()
            try:
                voices: Any = engine.getProperty("voices") or []
                if isinstance(voices, (list, tuple)):
                    for v in voices:
                        name = f"{getattr(v, 'name', '')} {getattr(v, 'id', '')}".lower()
                        if any(tok in name for tok in ("zira", "hazel", "heera", "female")):
                            voice_id = getattr(v, "id", None)
                            if voice_id is not None:
                                engine.setProperty("voice", voice_id)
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

    def sing(
        self,
        text: str,
        melody_name: str = "happy_pop",
        base_pitch: Optional[float] = None,
    ) -> bool:
        """Sing lyrical text with musical note contours & rhythmic accompaniment."""
        cleaned = text.strip()
        if not cleaned:
            return False

        self._print_fn(f"EMMA (singing ♪): {cleaned}")

        pitch_val = (
            float(base_pitch)
            if base_pitch is not None
            else min(1.32, float(getattr(self.settings, "voice_pitch_factor", 1.24)))
        )
        if not self._tts_custom_injected:
            wav_bytes = synthesize_singing_wav(
                text=cleaned,
                melody_name=melody_name,
                base_pitch=pitch_val,
                volume=self.settings.voice_tts_volume,
            )
            if wav_bytes:
                try:
                    import winsound

                    winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
                    self._last_spoke_at = time.monotonic()
                    return True
                except Exception:
                    pass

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
                f"[Voice Warning] Could not sing audio response ({exc})."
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
            settle_remaining = 0.55 - (time.monotonic() - self._last_spoke_at)
            if settle_remaining > 0.0:
                time.sleep(settle_remaining)

        if (
            self.settings.voice_mic_index is not None
            and isinstance(self._recognizer, sr.Recognizer)
            and self._validated_mic_index != self.settings.voice_mic_index
        ):
            input_mics = list_microphones()
            if input_mics and self.settings.voice_mic_index not in {
                m["index"] for m in input_mics
            }:
                choices = ", ".join(f"{m['index']}={m['name']}" for m in input_mics[:6])
                raise EmmaMicrophoneUnavailableError(
                    f"VOICE_MIC_INDEX={self.settings.voice_mic_index} is an output or "
                    f"unavailable device. Pick a valid input mic index: {choices}"
                )
            self._validated_mic_index = self.settings.voice_mic_index

        try:
            with sr.Microphone(device_index=self.settings.voice_mic_index) as source:
                fixed_threshold = getattr(self.settings, "voice_energy_threshold", None)
                current_threshold = getattr(self._recognizer, "energy_threshold", 300)
                if fixed_threshold is not None:
                    if not self._mic_calibrated:
                        self._recognizer.energy_threshold = int(fixed_threshold)
                        self._mic_calibrated = True
                elif not self._mic_calibrated or current_threshold > 1200:
                    self._print_fn("EMMA: Adjusting for background noise... please wait.")
                    self._recognizer.adjust_for_ambient_noise(source, duration=0.4)
                    calibrated = getattr(self._recognizer, "energy_threshold", 300)
                    if isinstance(calibrated, (int, float)):
                        self._recognizer.energy_threshold = int(
                            max(140.0, min(650.0, float(calibrated)))
                        )
                    self._print_fn(
                        f"[Voice] Mic ready (index={self.settings.voice_mic_index}, "
                        f"threshold={self._recognizer.energy_threshold})."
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

        clip_seconds = 0.0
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
            if clip_seconds < 0.16:
                self._print_fn(
                    f"[Voice] Ignored brief noise burst ({clip_seconds:.2f}s); "
                    "if repeating, increase VOICE_ENERGY_THRESHOLD (e.g. 320)."
                )
                time.sleep(0.2)
                return None

        prepared_audio = self._prepare_audio_for_stt(audio)
        if prepared_audio is None:
            self._notify_state("WAITING")
            self._print_fn("[Voice] Audio too quiet to recognize; check microphone gain/index.")
            return None

        if isinstance(self._recognizer, sr.Recognizer) and self.settings.has_openai_api_key():
            openai_text = self._transcribe_with_openai(prepared_audio)
            if openai_text is not None:
                cleaned = openai_text.strip()
                if cleaned:
                    self._print_fn(f"You (voice): {cleaned}")
                    return cleaned
                self._adapt_threshold_on_noise_hang(clip_seconds, audio)
                self._notify_state("WAITING")
                self._print_fn("[Voice] Ignored background noise; listening again when quiet.")
                time.sleep(0.25)
                return None

        try:
            recognize_google = getattr(self._recognizer, "recognize_google")
            transcript = str(
                recognize_google(
                    prepared_audio,
                    language=self.settings.voice_language,
                )
            )
            cleaned = transcript.strip()
            if cleaned:
                self._print_fn(f"You (voice): {cleaned}")
            return cleaned or None
        except sr.UnknownValueError:
            cur_th = getattr(self._recognizer, "energy_threshold", 300)
            if cur_th > 1200 and not getattr(self.settings, "voice_energy_threshold", None):
                self._mic_calibrated = False
            else:
                self._adapt_threshold_on_noise_hang(clip_seconds, audio)
            self._notify_state("CONFUSED")
            self._print_fn("[Voice] Sorry, I could not understand what was said.")
            return None
        except sr.RequestError as exc:
            raise EmmaVoiceError(
                f"Speech recognition service failed (check internet connection): {exc}"
            ) from exc

    def _adapt_threshold_on_noise_hang(self, clip_seconds: float, audio: Any) -> None:
        """Raise energy_threshold when continuous ambient hum holds listen() open too long."""
        if clip_seconds < max(4.0, float(self.settings.voice_phrase_limit) - 0.8):
            return
        cur_th = getattr(self._recognizer, "energy_threshold", 300)
        if not isinstance(cur_th, (int, float)):
            return

        clip_rms = 0.0
        raw_fn = getattr(audio, "get_raw_data", None)
        if callable(raw_fn) and getattr(audio, "sample_width", None) == 2:
            try:
                pcm = np.frombuffer(raw_fn(), dtype=np.int16)
                if pcm.size > 0:
                    clip_rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))
            except Exception:
                clip_rms = 0.0

        # Jump safely past steady room/USB-hum RMS so the next turn does not spin continuously.
        bumped = int(cur_th) + 120
        if clip_rms > float(cur_th):
            bumped = max(bumped, int(round(clip_rms * 1.35)))
        new_th = min(2500, bumped)
        if new_th > int(cur_th):
            self._recognizer.energy_threshold = new_th
            self._print_fn(
                f"[Voice] Ambient noise held recording open ({clip_seconds:.1f}s); "
                f"raised threshold to {new_th}."
            )

    def _prepare_audio_for_stt(self, audio: Any) -> Any:
        """Reject dead silence and gently boost quiet microphone clips before STT."""
        raw_fn = getattr(audio, "get_raw_data", None)
        sr_rate = getattr(audio, "sample_rate", None)
        sr_width = getattr(audio, "sample_width", None)
        if not callable(raw_fn) or not isinstance(sr_rate, int) or sr_width != 2:
            return audio

        try:
            pcm = np.frombuffer(raw_fn(), dtype=np.int16)
        except Exception:
            return audio
        if pcm.size == 0:
            return None

        peak = int(np.max(np.abs(pcm)))
        rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))
        if peak < 200 or rms < 40.0:
            return None

        if peak < 6000:
            gain = min(10.0, 12000.0 / float(peak))
            boosted = np.clip(np.round(pcm.astype(np.float32) * gain), -32767.0, 32767.0)
            return sr.AudioData(boosted.astype(np.int16).tobytes(), sr_rate, 2)
        return audio

    def _transcribe_with_openai(self, audio: Any) -> Optional[str]:
        """Use OpenAI Whisper transcription with non-speech hallucination filtering."""
        wav_fn = getattr(audio, "get_wav_data", None)
        if not callable(wav_fn):
            return None
        try:
            from openai import OpenAI

            if self._stt_client is None:
                self._stt_client = OpenAI(
                    api_key=self.settings.openai_api_key,
                    timeout=8.0,
                )
            wav_bytes = wav_fn(convert_rate=16000, convert_width=2)
            lang_raw = (self.settings.voice_language or "en").strip().lower()
            lang_iso = lang_raw.split("-")[0] if lang_raw else "en"
            try:
                resp = self._stt_client.audio.transcriptions.create(
                    model="whisper-1",
                    file=("speech.wav", wav_bytes, "audio/wav"),
                    language=lang_iso,
                    response_format="verbose_json",
                    temperature=0.0,
                )
                segments = (
                    resp.get("segments")
                    if isinstance(resp, dict)
                    else getattr(resp, "segments", None)
                )
                if segments:
                    no_speech_probs = [
                        float(
                            seg.get("no_speech_prob", 0.0)
                            if isinstance(seg, dict)
                            else getattr(seg, "no_speech_prob", 0.0)
                        )
                        for seg in segments
                    ]
                    avg_logprobs = [
                        float(
                            seg.get("avg_logprob", 0.0)
                            if isinstance(seg, dict)
                            else getattr(seg, "avg_logprob", 0.0)
                        )
                        for seg in segments
                    ]
                    if all(p > 0.85 for p in no_speech_probs):
                        return ""

                raw_text = (
                    resp.get("text", "")
                    if isinstance(resp, dict)
                    else getattr(resp, "text", resp)
                )
                text = str(raw_text or "").strip()
                lowered = text.lower().strip(".!?, ")
                if lowered in (
                    "",
                    "thanks for watching",
                    "thank you for watching",
                    "subtitles by",
                    "you",
                ):
                    return ""
                return text
            except Exception:
                return None
        except Exception:
            return None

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

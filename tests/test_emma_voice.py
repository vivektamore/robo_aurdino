"""Unit tests for Phase 3 voice module (`voice/emma_voice.py`)."""

from __future__ import annotations

from typing import List

from config.settings import EmmaSettings
from voice.emma_voice import (
    EmmaMicrophoneUnavailableError,
    EmmaVoice,
    is_exit_command,
    normalize_command,
    transform_pcm_to_robo_child,
    transform_pcm_to_singing,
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


def test_voice_recalibrates_when_energy_threshold_drifts_high(monkeypatch) -> None:
    import speech_recognition as sr

    class FakeSource:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeRecognizer:
        def __init__(self) -> None:
            self.energy_threshold = 2400.0
            self.adjust_calls = 0

        def adjust_for_ambient_noise(self, source, duration=0.5) -> None:
            self.adjust_calls += 1
            self.energy_threshold = 1800.0

        def listen(self, source, timeout=None, phrase_time_limit=None):
            return "audio-chunk"

        def recognize_google(self, audio, language="en-US"):
            return "wave hello"

    monkeypatch.setattr(sr, "Microphone", lambda device_index=None: FakeSource())
    rec = FakeRecognizer()
    printed: List[str] = []
    voice = EmmaVoice(
        settings=EmmaSettings(voice_input_mode="voice", voice_language="en-IN"),
        recognizer=rec,
        tts_engine=FakeTTSEngine(),
        print_fn=printed.append,
    )
    voice._mic_calibrated = True  # Even if already calibrated, >1200 triggers re-calibration + clamp

    transcript = voice.listen_microphone()
    assert transcript == "wave hello"
    assert rec.adjust_calls == 1
    assert rec.energy_threshold <= 900.0


def test_transform_pcm_to_robo_child_shifts_pitch_and_preserves_int16() -> None:
    import numpy as np

    defaults = EmmaSettings()
    assert defaults.voice_style == "robo_child"
    assert 1.1 <= defaults.voice_pitch_factor <= 1.5

    sr = 22050
    t = np.linspace(0.0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    sine = (np.sin(2.0 * np.pi * 440.0 * t) * 12000.0).astype(np.int16)

    transformed = transform_pcm_to_robo_child(sine, sample_rate=sr, pitch_factor=1.28)
    assert transformed.dtype == np.int16
    # Pitching up by 1.28x compresses waveform duration cleanly (~78% length)
    assert 0 < len(transformed) < len(sine)
    assert int(np.max(np.abs(transformed))) > 1000


def test_transform_pcm_to_singing_and_voice_sing_melody() -> None:
    import numpy as np

    sr = 22050
    t = np.linspace(0.0, 0.8, int(sr * 0.8), endpoint=False, dtype=np.float32)
    voice_wave = (np.sin(2.0 * np.pi * 240.0 * t) * 10000.0).astype(np.int16)

    sung = transform_pcm_to_singing(
        voice_wave,
        sample_rate=sr,
        melody_name="birthday",
        base_pitch=1.24,
        add_backing=True,
    )
    assert sung.dtype == np.int16
    # Rhythm + backing tail extends cleanly past voice end without distortion
    assert len(sung) > len(voice_wave)
    assert int(np.max(np.abs(sung))) > 2000

    fake_tts = FakeTTSEngine()
    v = EmmaVoice(tts_engine=fake_tts, print_fn=lambda _: None)
    assert v.sing("Happy birthday to you!", melody_name="birthday") is True
    assert fake_tts.spoken == ["Happy birthday to you!"]


def test_fixed_voice_energy_threshold_skips_ambient_noise_hang(monkeypatch) -> None:
    import speech_recognition as sr

    class FakeSource:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeRecognizer:
        def __init__(self) -> None:
            self.energy_threshold = 300.0
            self.adjust_calls = 0

        def adjust_for_ambient_noise(self, source, duration=0.5) -> None:
            self.adjust_calls += 1

        def listen(self, source, timeout=None, phrase_time_limit=None):
            return "audio"

        def recognize_google(self, audio, language="en-IN"):
            return "what is the weather now"

    monkeypatch.setattr(sr, "Microphone", lambda device_index=None: FakeSource())
    rec = FakeRecognizer()
    v = EmmaVoice(
        settings=EmmaSettings(
            voice_input_mode="voice",
            voice_language="en-IN",
            voice_energy_threshold=220.0,
        ),
        recognizer=rec,
        tts_engine=FakeTTSEngine(),
        print_fn=lambda _: None,
    )
    transcript = v.listen_microphone()
    assert transcript == "what is the weather now"
    assert rec.adjust_calls == 0
    assert rec.energy_threshold == 220


def test_brief_mic_noise_burst_logs_warning_and_returns_none(monkeypatch) -> None:
    import speech_recognition as sr

    class FakeSource:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeShortAudio:
        sample_rate = 16000
        sample_width = 2

        def get_raw_data(self) -> bytes:
            return b"\x00\x00" * 800  # 0.05s clip

    class FakeRecognizer:
        energy_threshold = 220

        def listen(self, source, timeout=None, phrase_time_limit=None):
            return FakeShortAudio()

    monkeypatch.setattr(sr, "Microphone", lambda device_index=None: FakeSource())
    printed: List[str] = []
    v = EmmaVoice(
        settings=EmmaSettings(voice_input_mode="voice", voice_energy_threshold=220.0),
        recognizer=FakeRecognizer(),
        tts_engine=FakeTTSEngine(),
        print_fn=printed.append,
    )
    assert v.listen_microphone() is None
    assert any("Ignored brief noise burst" in line for line in printed)


def test_prepare_audio_for_stt_rejects_silence_and_boosts_quiet_clips() -> None:
    import numpy as np
    import speech_recognition as sr

    v = EmmaVoice(
        settings=EmmaSettings(),
        tts_engine=FakeTTSEngine(),
        print_fn=lambda _: None,
    )

    # Dead silence (peak < 70) -> skipped immediately without calling STT API
    silent_pcm = np.full(4000, 10, dtype=np.int16).tobytes()
    assert v._prepare_audio_for_stt(sr.AudioData(silent_pcm, 16000, 2)) is None

    # Quiet USB mic speech (peak = 500) -> amplified cleanly without clipping
    quiet_pcm = (np.sin(np.linspace(0.0, 20.0, 4000)) * 500.0).astype(np.int16).tobytes()
    boosted = v._prepare_audio_for_stt(sr.AudioData(quiet_pcm, 16000, 2))
    assert boosted is not None
    boosted_pcm = np.frombuffer(boosted.get_raw_data(), dtype=np.int16)
    assert int(np.max(np.abs(boosted_pcm))) >= 4500


def test_ambient_noise_phrase_limit_hang_raises_threshold_and_openai_stt(
    monkeypatch,
) -> None:
    import numpy as np
    import speech_recognition as sr

    class FakeSource:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeTranscriptions:
        def __init__(self, reply_text: str = "wave left hand", no_speech_prob: float = 0.05) -> None:
            self.calls = 0
            self.reply_text = reply_text
            self.no_speech_prob = no_speech_prob
            self.last_kwargs = {}

        def create(self, **kwargs):
            self.calls += 1
            self.last_kwargs = kwargs
            return {
                "text": self.reply_text,
                "segments": [{"no_speech_prob": self.no_speech_prob, "avg_logprob": -0.2}],
            }

    class FakeAudioClient:
        def __init__(self, reply_text: str = "wave left hand", no_speech_prob: float = 0.05) -> None:
            self.audio = type(
                "Audio",
                (),
                {"transcriptions": FakeTranscriptions(reply_text, no_speech_prob)},
            )()

    monkeypatch.setattr(sr, "Microphone", lambda device_index=None: FakeSource())

    # 1. OpenAI STT fast path uses whisper-1 without prompt echo
    rec = sr.Recognizer()
    audible_pcm = (np.sin(np.linspace(0.0, 30.0, 16000)) * 1200.0).astype(np.int16).tobytes()
    monkeypatch.setattr(
        rec,
        "listen",
        lambda source, timeout=None, phrase_time_limit=None: sr.AudioData(audible_pcm, 16000, 2),
    )
    v = EmmaVoice(
        settings=EmmaSettings(
            openai_api_key="sk-test-1234567890",
            voice_input_mode="voice",
            voice_energy_threshold=300.0,
            voice_phrase_limit=7,
        ),
        recognizer=rec,
        tts_engine=FakeTTSEngine(),
        print_fn=lambda _: None,
    )
    v._stt_client = FakeAudioClient()
    assert v.listen_microphone() == "wave left hand"
    assert v._stt_client.audio.transcriptions.calls == 1
    assert "prompt" not in v._stt_client.audio.transcriptions.last_kwargs

    # 1b. High no_speech_prob hallucination is rejected cleanly instead of sending fake text
    v._stt_client = FakeAudioClient(reply_text="Don't hide love", no_speech_prob=0.82)
    monkeypatch.setattr(
        rec,
        "recognize_google",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should not fall back on rejected noise")),
    )
    assert v.listen_microphone() is None

    # 2. If full phrase_limit clip fails with UnknownValueError, threshold increases automatically
    long_noisy_pcm = (np.sin(np.linspace(0.0, 60.0, 16000 * 7)) * 400.0).astype(np.int16).tobytes()
    rec_hang = sr.Recognizer()
    rec_hang.energy_threshold = 300
    monkeypatch.setattr(
        rec_hang,
        "listen",
        lambda source, timeout=None, phrase_time_limit=None: sr.AudioData(long_noisy_pcm, 16000, 2),
    )

    def raise_unknown(*args, **kwargs):
        raise sr.UnknownValueError()

    monkeypatch.setattr(rec_hang, "recognize_google", raise_unknown)
    v_hang = EmmaVoice(
        settings=EmmaSettings(
            voice_input_mode="voice",
            voice_energy_threshold=300.0,
            voice_phrase_limit=7,
        ),
        recognizer=rec_hang,
        tts_engine=FakeTTSEngine(),
        print_fn=lambda _: None,
    )
    assert v_hang.listen_microphone() is None
    assert rec_hang.energy_threshold == 420

    # 3. Full phrase_limit hum rejected by Whisper also jumps threshold above hum RMS
    hum_pcm = np.full(16000 * 7, 900, dtype=np.int16).tobytes()
    rec_hum = sr.Recognizer()
    rec_hum.energy_threshold = 300
    monkeypatch.setattr(
        rec_hum,
        "listen",
        lambda source, timeout=None, phrase_time_limit=None: sr.AudioData(hum_pcm, 16000, 2),
    )
    v_hum = EmmaVoice(
        settings=EmmaSettings(
            openai_api_key="sk-test-1234567890",
            voice_input_mode="voice",
            voice_energy_threshold=300.0,
            voice_phrase_limit=7,
        ),
        recognizer=rec_hum,
        tts_engine=FakeTTSEngine(),
        print_fn=lambda _: None,
    )
    v_hum._stt_client = FakeAudioClient(reply_text="", no_speech_prob=0.9)
    assert v_hum.listen_microphone() is None
    assert rec_hum.energy_threshold > 900

import io
import threading
import wave
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from solarian_voice import VoiceConfig
from solarian_voice.backends import LocalAudioBackend, SilentBackend, load_backend
from solarian_voice.speech import OpenAISpeechToText, OpenAITextToSpeech, to_wav


@pytest.fixture
def api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


def test_wav_round_trips_the_samples():
    pcm = np.sin(np.linspace(0, 20, 1600)).astype(np.float32) * 0.5

    with wave.open(io.BytesIO(to_wav(pcm, 16_000))) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16_000)
        back = np.frombuffer(wav.readframes(wav.getnframes()), "<i2") / 32767

    np.testing.assert_allclose(back, pcm, atol=1e-4)


def test_transcription_sends_the_language_and_vocabulary(api_key):
    stt = OpenAISpeechToText(VoiceConfig(language="es", stt_prompt="Tienda Inglesa"))
    calls = []

    def create(**request):
        calls.append(request)
        return SimpleNamespace(text="  hola  ")

    stt.client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))

    assert stt.transcribe(np.zeros(1600, np.float32), 16_000) == "hola"
    request = calls[0]
    assert (request["model"], request["language"], request["prompt"]) == (
        "gpt-4o-mini-transcribe",
        "es",
        "Tienda Inglesa",
    )
    name, data, mime = request["file"]
    assert data[:4] == b"RIFF" and mime == "audio/wav"


def test_speech_is_streamed_across_chunks_that_split_a_sample(api_key):
    tts = OpenAITextToSpeech(VoiceConfig(tts_instructions="Rioplatense"))
    samples = np.array([1000, -2000, 3000, -4000, 5000], "<i2").tobytes()
    calls = []

    @contextmanager
    def create(**request):
        calls.append(request)
        yield SimpleNamespace(iter_bytes=lambda size: iter([samples[:3], samples[3:7], samples[7:]]))

    tts.client = SimpleNamespace(
        audio=SimpleNamespace(speech=SimpleNamespace(with_streaming_response=SimpleNamespace(create=create)))
    )

    chunks = list(tts.synthesize("hola"))

    np.testing.assert_allclose(np.concatenate(chunks) * 32768, [1000, -2000, 3000, -4000, 5000])
    assert calls[0]["response_format"] == "pcm"
    assert calls[0]["instructions"] == "Rioplatense"


def test_a_missing_key_says_which_variable_to_set(monkeypatch):
    monkeypatch.delenv("VOICE_KEY", raising=False)

    with pytest.raises(RuntimeError, match="VOICE_KEY"):
        OpenAISpeechToText(VoiceConfig(api_key_env="VOICE_KEY"))


def test_backends_are_found_by_name():
    assert load_backend("local") is LocalAudioBackend
    assert load_backend("none") is SilentBackend
    with pytest.raises(ValueError, match="installed: .*local"):
        load_backend("nope")


def test_the_silent_backend_consumes_speech_without_playing():
    spoken = []

    def chunks():
        for i in range(3):
            spoken.append(i)
            yield np.zeros(4)

    SilentBackend(VoiceConfig()).play(chunks(), 24_000, threading.Event())

    assert spoken == [0, 1, 2]

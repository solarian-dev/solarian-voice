"""Speech to text and text to speech.

Both talk to a cloud provider, so they are called from the voice module's own
threads and never from its control tick.
"""

from __future__ import annotations

import io
import logging
import os
import wave
from abc import ABC, abstractmethod
from collections.abc import Iterator

import numpy as np

from solarian_voice.config import VoiceConfig


class SpeechToText(ABC):
    def __init__(self, cfg: VoiceConfig):
        self.cfg = cfg

    @abstractmethod
    def transcribe(self, pcm: np.ndarray, sample_rate: int) -> str:
        """Mono float samples in [-1, 1] to the text said, empty when nothing was."""


class TextToSpeech(ABC):
    #: Rate of the samples :meth:`synthesize` yields.
    sample_rate: int

    def __init__(self, cfg: VoiceConfig):
        self.cfg = cfg

    @abstractmethod
    def synthesize(self, text: str) -> Iterator[np.ndarray]:
        """Mono float samples in [-1, 1], yielded as they arrive so playback starts early."""


def to_wav(pcm: np.ndarray, sample_rate: int) -> bytes:
    samples = (np.clip(pcm, -1.0, 1.0) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())
    return buffer.getvalue()


def _openai_client(cfg: VoiceConfig):
    from openai import OpenAI

    # Their debug records carry every request body, which here is audio.
    for name in ("openai", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.INFO)

    api_key = os.environ.get(cfg.api_key_env)
    if not api_key:
        raise RuntimeError(
            f"Voice: set {cfg.api_key_env} (e.g. in the project's .env) to transcribe and speak."
        )
    return OpenAI(api_key=api_key)


class OpenAISpeechToText(SpeechToText):
    def __init__(self, cfg: VoiceConfig):
        super().__init__(cfg)
        self.client = _openai_client(cfg)

    def transcribe(self, pcm: np.ndarray, sample_rate: int) -> str:
        result = self.client.audio.transcriptions.create(
            model=self.cfg.stt_model,
            file=("speech.wav", to_wav(pcm, sample_rate), "audio/wav"),
            language=self.cfg.language,
            prompt=self.cfg.stt_prompt or None,
        )
        return result.text.strip()


class OpenAITextToSpeech(TextToSpeech):
    #: The ``pcm`` response format is 24 kHz, 16-bit, mono.
    sample_rate = 24_000

    def __init__(self, cfg: VoiceConfig):
        super().__init__(cfg)
        self.client = _openai_client(cfg)

    def synthesize(self, text: str) -> Iterator[np.ndarray]:
        request = dict(
            model=self.cfg.tts_model,
            voice=self.cfg.tts_voice,
            input=text,
            response_format="pcm",
        )
        if self.cfg.tts_instructions:
            request["instructions"] = self.cfg.tts_instructions
        with self.client.audio.speech.with_streaming_response.create(**request) as response:
            carry = b""
            # 0.1 s per chunk: small enough to start playing at once.
            for data in response.iter_bytes(4_800):
                data = carry + data
                # A chunk can end mid-sample.
                carry = data[len(data) & ~1:]
                data = data[: len(data) & ~1]
                if data:
                    yield np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0

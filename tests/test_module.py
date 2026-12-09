import threading
import time

import numpy as np
import pytest
from solarian.core.action import ModuleAction

from solarian_voice import module as voice_module
from solarian_voice import AudioBackend, SpeechToText, TextToSpeech, VoiceAction, VoiceConfig, VoiceEvent, VoiceModule


class FakeBackend(AudioBackend):
    """Utterances are handed in by the test; playback records what it was given."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.played: list[np.ndarray] = []
        #: Whether the microphone was open during each played chunk.
        self.listening_while_playing: list[bool] = []
        self.chunk_s = 0.0
        self.closed = False

    def start(self, on_speech_start, on_utterance):
        self.on_speech_start = on_speech_start
        self.on_utterance = on_utterance

    def hear(self, seconds: float = 1.0):
        self.on_speech_start()
        self.on_utterance(np.zeros(round(seconds * 16_000), np.float32), 16_000)

    def play(self, chunks, sample_rate, stop):
        for chunk in chunks:
            if stop.is_set():
                return
            self.played.append(chunk)
            self.listening_while_playing.append(self.listening)
            time.sleep(self.chunk_s)

    def close(self):
        self.closed = True


class FakeSpeechToText(SpeechToText):
    replies: list = []

    def transcribe(self, pcm, sample_rate):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeTextToSpeech(TextToSpeech):
    sample_rate = 24_000

    def synthesize(self, text):
        for word in text.split():
            yield np.full(10, len(word), np.float32)


class FakeVoiceModule(VoiceModule):
    speech_to_text_class = FakeSpeechToText
    text_to_speech_class = FakeTextToSpeech


@pytest.fixture
def voice(monkeypatch):
    monkeypatch.setattr(voice_module, "load_backend", lambda name: FakeBackend)
    module = FakeVoiceModule(cfg=VoiceConfig(echo_holdoff_s=0.0), name="voice")
    module.connect()
    yield module
    module.disconnect()


def wait_for_events(module, count, timeout=2.0):
    events = []
    deadline = time.monotonic() + timeout
    while len(events) < count and time.monotonic() < deadline:
        events += module.drain_events()
        time.sleep(0.005)
    return events


def act(module, action_type, **params):
    module._dispatch_action(ModuleAction(action_type=action_type, params=params), time.monotonic())


def test_what_is_heard_is_emitted_as_text(voice):
    FakeSpeechToText.replies = ["¿Cuánto sale la yerba?"]

    voice.backend.hear(seconds=1.5)
    events = wait_for_events(voice, 2)

    assert [e.type for e in events] == [VoiceEvent.SPEECH_STARTED, VoiceEvent.SPEECH_HEARD]
    assert events[1].source == "voice"
    assert events[1].data == {"text": "¿Cuánto sale la yerba?", "language": "es", "duration_s": 1.5}


def test_silence_and_failed_transcriptions_emit_nothing(voice):
    FakeSpeechToText.replies = ["", RuntimeError("network down"), "hola"]

    for _ in range(3):
        voice.backend.hear()
    events = wait_for_events(voice, 4)

    heard = [e.data["text"] for e in events if e.type == VoiceEvent.SPEECH_HEARD]
    assert heard == ["hola"]


def test_say_speaks_with_the_microphone_closed(voice):
    act(voice, VoiceAction.SAY, text="hola che")
    events = wait_for_events(voice, 2)

    assert [e.type for e in events] == [VoiceEvent.SPEAKING_STARTED, VoiceEvent.SPEAKING_ENDED]
    assert events[1].data == {"text": "hola che", "interrupted": False}
    assert [chunk[0] for chunk in voice.backend.played] == [4, 3]
    assert voice.backend.listening_while_playing == [False, False]
    assert voice.backend.listening and not voice.speaking


def test_sentences_are_said_in_order(voice):
    for text in ("uno", "dos", "tres"):
        act(voice, VoiceAction.SAY, text=text)
    events = wait_for_events(voice, 6)

    said = [e.data["text"] for e in events if e.type == VoiceEvent.SPEAKING_ENDED]
    assert said == ["uno", "dos", "tres"]


def test_blank_text_is_not_said(voice):
    act(voice, VoiceAction.SAY, text="  ")
    act(voice, VoiceAction.SAY)

    assert wait_for_events(voice, 1, timeout=0.2) == []


def test_stop_speaking_cuts_the_sentence_and_drops_the_queue(voice):
    voice.backend.chunk_s = 0.05
    act(voice, VoiceAction.SAY, text="una frase bastante larga para cortar")
    act(voice, VoiceAction.SAY, text="esta no se dice")
    assert wait_for_events(voice, 1)[0].type == VoiceEvent.SPEAKING_STARTED

    act(voice, VoiceAction.STOP_SPEAKING)
    events = wait_for_events(voice, 1)

    assert events[0].type == VoiceEvent.SPEAKING_ENDED
    assert events[0].data["interrupted"] is True
    assert len(voice.backend.played) < 6
    assert wait_for_events(voice, 1, timeout=0.3) == []
    assert voice.backend.listening


def test_mute_closes_the_microphone_until_unmuted(voice):
    act(voice, VoiceAction.MUTE)
    assert not voice.backend.listening

    act(voice, VoiceAction.SAY, text="hola")
    wait_for_events(voice, 2)
    assert not voice.backend.listening, "speaking ends without reopening a muted microphone"

    act(voice, VoiceAction.MUTE, muted=False)
    assert voice.backend.listening


def test_it_can_start_muted(monkeypatch):
    monkeypatch.setattr(voice_module, "load_backend", lambda name: FakeBackend)
    module = FakeVoiceModule(cfg=VoiceConfig(start_muted=True), name="voice")
    module.connect()
    try:
        assert module.muted and not module.backend.listening
    finally:
        module.disconnect()


def test_disconnect_stops_the_workers(voice):
    threads = list(voice._threads)

    voice.disconnect()

    assert voice.backend.closed
    assert not any(thread.is_alive() for thread in threads)
    assert not voice.is_connected


def test_it_runs_in_its_own_process_with_no_yaml():
    assert VoiceModule.execution_mode.value == "process", "away from the GIL of a busy robot process"
    assert VoiceConfig(**VoiceModule.default_config).backend == "local"

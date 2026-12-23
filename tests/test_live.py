import asyncio
import base64
import json
import logging
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from solarian.core.action import ModuleAction
from solarian.utils.configs import ConfigError

from solarian_voice import module as voice_module
from solarian_voice import VoiceAction, VoiceConfig, VoiceEvent, VoiceModule
from solarian_voice.backends import AudioBackend, AudioPlayer, LocalAudioBackend, QueuedPlayer
from solarian_voice.config import GestureTrigger, LiveCommands, LiveConfig, LiveGestures
from solarian_voice.live import LiveSession

RATE = 16_000


class FakeSocket:
    """One WebSocket: records what the session sends, delivers what the test pushes."""

    def __init__(self):
        self.sent: list[dict] = []
        self.entered = threading.Event()
        self.loop = None
        self.incoming = None

    async def __aenter__(self):
        self.loop = asyncio.get_running_loop()
        self.incoming = asyncio.Queue()
        self.entered.set()
        return self

    async def __aexit__(self, *exc):
        return False

    async def send(self, raw):
        event = json.loads(raw)
        self.sent.append(event)
        if event["type"] == "session.close":
            self.incoming.put_nowait({"type": "session.closed", "reason": "close_requested"})

    def __aiter__(self):
        return self

    async def __anext__(self):
        event = await self.incoming.get()
        if event is None:
            raise StopAsyncIteration
        return json.dumps(event)

    async def close(self):
        self.incoming.put_nowait(None)

    def push(self, event):
        self.loop.call_soon_threadsafe(self.incoming.put_nowait, event)

    def drop(self):
        self.loop.call_soon_threadsafe(self.incoming.put_nowait, None)

    def of_type(self, kind):
        return [event for event in self.sent if event["type"] == kind]


class FakePlayer(AudioPlayer):
    def __init__(self, rate=RATE, delay_s=0.0):
        super().__init__(rate, delay_s)
        self.written: list[bytes] = []
        self.cleared = 0
        self.buffered = 0.0

    def write(self, pcm, silent=False):
        self.written.append(pcm)
        return 0.0

    def clear(self):
        self.cleared += 1

    @property
    def buffered_s(self):
        return self.buffered


def live_config(**overrides) -> VoiceConfig:
    live = dict(
        voice="compas",
        instructions="Sos un robot.",
        reconnect_s=0.01,
        gestures=LiveGestures(
            speaking=GestureTrigger(instructions="Fits the words.", choices={"nod": "Agreeing.", "wave": "Hello."}),
            listening=GestureTrigger(instructions="Listening.", choices={"nod": "Following along."}),
            max_late_s=0.5,
        ),
    )
    live.update(overrides)
    return VoiceConfig(engine="live", echo_holdoff_s=0.0, live=LiveConfig(**live))


def wait_until(condition, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return False


class Harness:
    def __init__(self, cfg, muted=False):
        self.sockets: list[FakeSocket] = []
        self.events: list[tuple[int, dict]] = []
        self.player = FakePlayer()

        def connect(url, api_key):
            socket = FakeSocket()
            self.sockets.append(socket)
            return socket

        session_class = type("FakeLiveSession", (LiveSession,), {"connect": staticmethod(connect)})
        self.session = session_class(cfg, self.player, lambda kind, **data: self.events.append((kind, data)), muted)

    @property
    def socket(self) -> FakeSocket:
        return self.sockets[-1]

    def start(self):
        self.session.start()
        assert wait_until(lambda: self.sockets and self.socket.entered.is_set())
        self.socket.push({"type": "session.started", "session": {}})
        assert wait_until(lambda: self.session._started.is_set())

    def of(self, kind):
        return [data for event_kind, data in self.events if event_kind == kind]

    def audio(self, seconds, voiced=True):
        samples = np.full(round(seconds * RATE), 3000 if voiced else 0, dtype="<i2")
        self.socket.push({"type": "session.output_audio.delta", "delta": base64.b64encode(samples.tobytes()).decode()})

    def said(self, event_id, text, start_ms):
        self.socket.push(
            {
                "type": "session.output_transcript.delta",
                "event_id": event_id,
                "delta": text,
                "start_ms": start_ms,
                "end_ms": start_ms + 200,
            }
        )

    def heard(self, text, start_ms):
        self.socket.push(
            {
                "type": "session.input_transcript.delta",
                "event_id": f"in_{start_ms}",
                "delta": text,
                "start_ms": start_ms,
                "end_ms": start_ms + 200,
            }
        )

    def decide(self, choice, source_event_id, source="session.output_transcript.delta", question="gesture"):
        self.socket.push(
            {
                "type": "decision.event",
                "trigger_id": "trig",
                "source_event_type": source,
                "source_event_id": source_event_id,
                "delegation_id": None,
                "event": {
                    "type": "decision.completed",
                    "decision": {"answers": [{"type": "choice", "name": question, "choice": choice}]},
                },
            }
        )


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    made = []

    def make(cfg=None, muted=False):
        h = Harness(cfg or live_config(), muted)
        made.append(h)
        h.start()
        return h

    yield make
    for h in made:
        h.session.close()


def test_the_session_starts_with_client_delegation_and_gesture_triggers(harness):
    h = harness()

    start = h.socket.sent[0]
    assert start["type"] == "session.start"
    session = start["session"]
    assert session["model"] == "gpt-live-1.1"
    assert session["audio"] == {"format": {"type": "audio/pcm", "rate": 16000}, "output": {"voice": "compas"}}
    assert session["delegation"] == {"type": "client"}
    assert "input" not in session
    speaking, listening = session["triggers"]
    assert speaking["event_type"] == "session.output_transcript.delta"
    assert listening["event_type"] == "session.input_transcript.delta"
    question = speaking["decisions"]["questions"][0]
    assert question["name"] == "gesture" and question["instructions"] == "Fits the words."
    assert [choice["value"] for choice in question["choices"]] == ["none", "nod", "wave"]


def test_a_session_without_gestures_has_no_triggers(harness):
    h = harness(live_config(gestures=LiveGestures(), acknowledgement_delay_ms=800))

    session = h.socket.sent[0]["session"]
    assert "triggers" not in session
    assert session["delegation"] == {"type": "client", "acknowledgement_delay_ms": 800}


APP_MODE = LiveCommands(
    instructions="Only staff, and only for their latest words.",
    choices={"hand_over": "Staff ask to drive the robot with the app."},
    repeat_after_s=0.3,
)


def test_commands_are_asked_about_the_persons_words(harness):
    h = harness(live_config(commands=APP_MODE))

    speaking, listening = h.socket.sent[0]["session"]["triggers"]
    assert [q["name"] for q in speaking["decisions"]["questions"]] == ["gesture"]
    gesture, command = listening["decisions"]["questions"]
    assert gesture["name"] == "gesture"
    assert command["name"] == "command" and command["instructions"] == APP_MODE.instructions
    assert [choice["value"] for choice in command["choices"]] == ["none", "hand_over"]


def test_commands_alone_make_one_listening_trigger(harness):
    h = harness(live_config(gestures=LiveGestures(), commands=APP_MODE))

    (listening,) = h.socket.sent[0]["session"]["triggers"]
    assert listening["event_type"] == "session.input_transcript.delta"
    assert [q["name"] for q in listening["decisions"]["questions"]] == ["command"]


def test_a_command_is_emitted_once_per_request(harness):
    h = harness(live_config(commands=APP_MODE))
    h.heard("Pasá a", 0)
    h.heard(" modo app.", 200)
    for piece in ("in_0", "in_200"):
        h.decide("hand_over", piece, source="session.input_transcript.delta", question="command")
    h.decide("none", "in_200", source="session.input_transcript.delta", question="command")
    h.decide("self_destruct", "in_200", source="session.input_transcript.delta", question="command")
    assert wait_until(lambda: h.of(VoiceEvent.COMMAND))
    time.sleep(0.05)

    assert h.of(VoiceEvent.COMMAND) == [{"command": "hand_over", "heard": "Pasá a modo app."}]
    assert h.of(VoiceEvent.GESTURE) == [], "a command answer is not a gesture"

    time.sleep(APP_MODE.repeat_after_s)
    h.decide("hand_over", "in_200", source="session.input_transcript.delta", question="command")
    assert wait_until(lambda: len(h.of(VoiceEvent.COMMAND)) == 2), "asked again later, it is a new request"


def test_a_phrase_heard_chooses_its_command_once_a_turn_without_the_decision_model(harness):
    commands = APP_MODE.model_copy(update={"phrases": {"hand_over": ["modo app", "app mode"]}})
    h = harness(live_config(commands=commands))
    h.heard("Ponete en MODO", 0)
    h.heard(" Ápp, dale.", 200)
    assert wait_until(lambda: h.of(VoiceEvent.COMMAND))
    h.heard(" Modo app te dije.", 400)
    h.decide("hand_over", "in_400", source="session.input_transcript.delta", question="command")
    time.sleep(0.05)

    assert h.of(VoiceEvent.COMMAND) == [{"command": "hand_over", "heard": "Ponete en MODO Ápp, dale."}]

    h.said("out_0", "Dale.", 600)
    h.heard("La aplicación modo apple", 800)
    time.sleep(0.05)
    assert len(h.of(VoiceEvent.COMMAND)) == 1, "whole words only"


STOP = LiveCommands(
    instructions="Only their latest words.",
    choices={"stop": "They want it still.", "autonomous": "Staff want it moving again."},
    phrases={"autonomous": ["modo autónomo"], "stop": ["detenete", "frená"]},
    repeat_after_s=60.0,
    urgent=["stop"],
)


def commanded(h):
    return [data["command"] for data in h.of(VoiceEvent.COMMAND)]


def test_an_urgent_command_fires_each_time_it_is_said_in_one_turn(harness):
    h = harness(live_config(commands=STOP))
    h.heard("Detenete.", 0)
    h.heard(" Dale, por favor", 200)
    h.heard(", detenete!", 400)
    assert wait_until(lambda: len(commanded(h)) == 2)
    h.heard(" Gracias", 600)
    time.sleep(0.05)

    assert commanded(h) == ["stop", "stop"], "repeat_after_s does not hold it back, nor do later pieces repeat it"


def test_an_urgent_command_is_looked_for_after_another_command_in_the_turn(harness):
    h = harness(live_config(commands=STOP))
    h.heard("Modo autónomo.", 0)
    h.heard(" No, frená!", 200)
    assert wait_until(lambda: len(commanded(h)) == 2)
    assert commanded(h) == ["autonomous", "stop"]


def test_words_said_before_an_urgent_command_do_not_undo_it(harness):
    h = harness(live_config(commands=STOP))
    h.heard("Modo autónomo no, detenete", 0)
    h.heard(" ya", 200)
    h.decide("autonomous", "in_0", source="session.input_transcript.delta", question="command")
    time.sleep(0.05)
    assert commanded(h) == ["stop"]

    h.heard(". Ahora sí, modo autónomo", 400)
    assert wait_until(lambda: len(commanded(h)) == 2)
    assert commanded(h) == ["stop", "autonomous"], "said after it, it counts"


def test_the_decision_models_urgent_answers_are_one_request_until_it_answers_otherwise(harness):
    h = harness(live_config(commands=STOP))
    for start, words in enumerate(("Pará", " un poco", " gracias", " pará")):
        h.heard(words, start * 200)
    ask = dict(source="session.input_transcript.delta", question="command")
    h.decide("stop", "in_0", **ask)
    h.decide("stop", "in_200", **ask)
    assert wait_until(lambda: commanded(h))
    h.heard(" bueno", 800)
    h.decide("none", "in_800", **ask)
    h.decide("stop", "in_800", **ask)
    assert wait_until(lambda: len(commanded(h)) == 2)
    assert commanded(h) == ["stop", "stop"]


def test_the_decision_model_agreeing_with_a_phrase_is_not_a_second_request(harness):
    h = harness(live_config(commands=STOP))
    h.heard("Detenete", 0)
    h.decide("stop", "in_0", source="session.input_transcript.delta", question="command")
    time.sleep(0.1)
    assert commanded(h) == ["stop"]


def test_microphone_audio_is_appended_once_started(harness):
    h = harness()

    h.session.feed(b"\x01\x02\x03")
    h.session.feed(b"\x04")
    assert wait_until(lambda: len(h.socket.of_type("session.input_audio.append")) == 2)

    sent = b"".join(base64.b64decode(e["audio"]) for e in h.socket.of_type("session.input_audio.append"))
    assert sent == b"\x01\x02\x03\x04", "an odd byte waits for the next chunk"


def test_a_delegation_carries_what_was_heard_and_said(harness):
    h = harness()
    h.said("o1", "Hola, ¿en qué te ayudo?", 0)
    h.heard("¿Cuánto sale", 1000)
    h.socket.push(
        {
            "type": "session.delegation.created",
            "delegation": {"id": "del_1", "type": "delegation", "target": "client"},
            "offset_ms": 1400,
        }
    )
    time.sleep(0.1)
    assert h.of(VoiceEvent.DELEGATION_REQUESTED) == [], "waits for the words that caused it"

    h.heard(" la yerba?", 1200)
    assert wait_until(lambda: h.of(VoiceEvent.DELEGATION_REQUESTED))

    assert h.of(VoiceEvent.DELEGATION_REQUESTED) == [
        {"delegation_id": "del_1", "heard": "¿Cuánto sale la yerba?", "said": "Hola, ¿en qué te ayudo?"}
    ]


def test_a_delegation_does_not_wait_forever_for_its_words(harness):
    h = harness()
    h.socket.push({"type": "session.delegation.created", "delegation": {"id": "del_1"}, "offset_ms": 5000})

    assert wait_until(lambda: h.of(VoiceEvent.DELEGATION_REQUESTED), timeout=1.5)


def test_answers_and_context_become_commentary_and_thinking(harness):
    h = harness()
    h.socket.push({"type": "session.delegation.created", "delegation": {"id": "del_1"}, "offset_ms": 0})
    assert wait_until(lambda: h.of(VoiceEvent.DELEGATION_REQUESTED))

    h.session.answer("del_1", "Yerba Canarias 1 kg: $289.", spoken=True)
    h.session.answer("del_1", "Pasillo 3.", spoken=False)
    h.session.answer("from_an_old_session", "Stale.", spoken=True)
    h.session.context("El cliente es de Salto.")
    h.session.say("Saludá.")
    assert wait_until(lambda: len(h.socket.sent) >= 6)

    sent = [(e["type"], e["content"], e["delegation_id"]) for e in h.socket.sent[1:]]
    assert sent == [
        ("session.commentary.append", "Yerba Canarias 1 kg: $289.", "del_1"),
        ("session.thinking.append", "Pasillo 3.", "del_1"),
        ("session.commentary.append", "Stale.", None),
        ("session.thinking.append", "El cliente es de Salto.", None),
        ("session.commentary.append", "Saludá.", None),
    ]


def test_speaking_follows_the_audio_as_it_is_heard(harness):
    h = harness()
    h.audio(0.2, voiced=False)
    time.sleep(0.05)
    assert h.of(VoiceEvent.SPEAKING_STARTED) == [], "silence is not speech"

    h.audio(0.1)
    h.said("o1", "Buenas.", 200)
    assert wait_until(lambda: h.of(VoiceEvent.SPEAKING_STARTED))
    assert wait_until(lambda: h.of(VoiceEvent.SPEAKING_ENDED), timeout=1.5)

    assert h.of(VoiceEvent.SPEAKING_ENDED) == [{"text": "Buenas.", "interrupted": False}]
    assert len(h.player.written) == 2


def test_a_spoken_gesture_plays_when_its_words_are_heard(harness):
    h = harness()
    h.player.buffered = 0.5
    h.audio(1.0)
    h.said("o1", "Hola", 400)
    time.sleep(0.05)
    received = time.monotonic()
    h.decide("wave", "o1")
    assert wait_until(lambda: h.of(VoiceEvent.GESTURE))

    gesture = h.of(VoiceEvent.GESTURE)[0]
    assert gesture["gesture"] == "wave" and gesture["while"] == "speaking"
    # The chunk went in behind 0.5 s of audio; "Hola" starts 0.4 s into it.
    assert gesture["plays_at"] == pytest.approx(received - 0.05 + 0.9, abs=0.05)


def test_a_gesture_whose_words_were_heard_long_ago_is_dropped(harness):
    h = harness()
    h.audio(2.0)
    h.said("o1", "Hola", 0)
    time.sleep(0.6)
    h.decide("wave", "o1")
    h.decide("none", "o1")
    h.decide("nod", "in_0", source="session.input_transcript.delta")
    assert wait_until(lambda: h.of(VoiceEvent.GESTURE))
    time.sleep(0.05)

    gestures = h.of(VoiceEvent.GESTURE)
    assert [(g["gesture"], g["while"]) for g in gestures] == [("nod", "listening")]
    assert gestures[0]["plays_at"] == pytest.approx(time.monotonic(), abs=0.1)


def test_stop_speaking_clears_the_player_and_drops_the_rest_of_the_turn(harness):
    h = harness()
    h.audio(0.5)
    h.said("o1", "Una frase larga", 0)
    assert wait_until(lambda: h.of(VoiceEvent.SPEAKING_STARTED))

    h.session.stop_speaking()
    assert wait_until(lambda: h.of(VoiceEvent.SPEAKING_ENDED))
    h.audio(0.1)
    h.said("o2", "que sigue", 500)
    h.decide("wave", "o2")
    time.sleep(0.1)

    assert h.player.cleared == 1
    assert h.of(VoiceEvent.SPEAKING_ENDED)[0]["interrupted"] is True
    assert not any(np.frombuffer(h.player.written[-1], "<i2")), "the rest of the turn is written as silence"
    assert h.of(VoiceEvent.GESTURE) == []
    assert len(h.of(VoiceEvent.SPEAKING_STARTED)) == 1


def test_being_talked_over_marks_the_turn_interrupted(harness):
    h = harness()
    h.audio(0.3)
    assert wait_until(lambda: h.of(VoiceEvent.SPEAKING_STARTED))
    h.heard("Esperá", 100)

    assert wait_until(lambda: h.of(VoiceEvent.SPEAKING_ENDED), timeout=1.5)
    assert h.of(VoiceEvent.SPEAKING_ENDED)[0]["interrupted"] is True


def test_words_said_before_the_robot_began_do_not_interrupt_it(harness):
    h = harness()
    h.audio(1.0, voiced=False)
    h.audio(0.3)
    assert wait_until(lambda: h.of(VoiceEvent.SPEAKING_STARTED))
    h.heard("¿Cómo andás?", 700)

    assert wait_until(lambda: h.of(VoiceEvent.SPEAKING_ENDED), timeout=1.5)
    assert h.of(VoiceEvent.SPEAKING_ENDED)[0]["interrupted"] is False


def test_a_delegation_leaves_out_words_the_robot_already_answered(harness):
    h = harness()
    h.heard("Hola, ¿cómo andás?", 0)
    h.audio(2.0)
    h.said("o1", "Muy bien, ¿y vos?", 200)
    assert wait_until(lambda: h.of(VoiceEvent.SPEAKING_ENDED), timeout=4.0)

    h.audio(1.0, voiced=False)
    h.heard("¿Tienen yerba?", 2500)
    h.socket.push({"type": "session.delegation.created", "delegation": {"id": "del_1"}, "offset_ms": 2700})
    assert wait_until(lambda: h.of(VoiceEvent.DELEGATION_REQUESTED))

    assert h.of(VoiceEvent.DELEGATION_REQUESTED)[0]["heard"] == "¿Tienen yerba?"


def test_each_reply_logs_how_long_the_person_waited(harness, caplog):
    caplog.set_level(logging.INFO, logger="solarian_voice.live")
    h = harness()
    for _ in range(10):
        h.session.feed(bytes(RATE // 10 * 2))
    h.heard("Hola", 0)
    h.audio(0.5, voiced=False)
    h.audio(0.3)
    assert wait_until(lambda: h.of(VoiceEvent.SPEAKING_ENDED), timeout=1.5)

    timing = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Voice reply")]
    assert len(timing) == 1
    assert "the model waited 0.30 s" in timing[0], "its audio starts 300 ms after the word ended"
    assert timing[0].endswith("0 playback gaps, 0 microphone stalls")


def test_the_queued_player_counts_running_dry_mid_stream():
    player = QueuedPlayer(rate=1000, delay_s=0.0)
    out = np.empty(50, dtype=np.int16)
    player.pull(out)
    assert player.gaps == 0, "nothing was playing"

    player.write(bytes(60 * 2))
    player.pull(out)
    player.pull(out)
    assert player.gaps == 1


def test_the_queued_player_recentres_on_its_delay_in_silence():
    player = QueuedPlayer(rate=1000, delay_s=0.1)
    out = np.empty(50, dtype=np.int16)
    player.write(bytes(100 * 2))
    player.pull(out)

    assert player.write(bytes(20 * 2), silent=True) == pytest.approx(0.02), "50 ms short: the pause doubles, no more"
    assert player.buffered_s == pytest.approx(0.09)
    assert player.write(bytes(20 * 2), silent=True) == pytest.approx(0.01), "the rest of the shortfall"
    assert player.buffered_s == pytest.approx(0.12)
    assert player.write(bytes(20 * 2), silent=True) == 0.0, "close enough to the delay"
    assert player.write(bytes(20 * 2)) == 0.0, "speech is never stretched"
    assert player.write(bytes(20 * 2), silent=True) == pytest.approx(-0.02), "too much queued: dropped"
    assert player.buffered_s == pytest.approx(0.16)


def test_half_duplex_sends_silence_while_the_robot_talks(harness):
    h = harness(live_config(duplex="half"))
    h.audio(0.3)
    assert wait_until(lambda: h.of(VoiceEvent.SPEAKING_STARTED))

    h.session.feed(b"\x10\x00" * 4)
    assert wait_until(lambda: h.socket.of_type("session.input_audio.append"))
    assert base64.b64decode(h.socket.of_type("session.input_audio.append")[0]["audio"]) == bytes(8)

    assert wait_until(lambda: h.of(VoiceEvent.SPEAKING_ENDED), timeout=1.5)
    h.session.feed(b"\x10\x00" * 4)
    assert wait_until(lambda: len(h.socket.of_type("session.input_audio.append")) == 2)
    assert base64.b64decode(h.socket.of_type("session.input_audio.append")[1]["audio"]) == b"\x10\x00" * 4


def test_mute_reaches_the_session_and_survives_the_start(harness):
    h = harness(muted=True)
    assert wait_until(lambda: h.socket.of_type("session.input_audio.mute"))

    h.session.mute(False)
    assert wait_until(lambda: h.socket.of_type("session.input_audio.unmute"))


def test_a_dropped_session_reconnects_with_the_conversation_so_far(harness):
    h = harness()
    h.heard("Hola", 0)
    h.said("o1", "Buenas, ", 300)
    h.said("o2", "¿qué buscás?", 500)
    time.sleep(0.05)

    h.socket.drop()
    assert wait_until(lambda: len(h.sockets) == 2 and h.socket.entered.is_set())
    assert wait_until(lambda: h.socket.sent)

    assert h.socket.sent[0]["session"]["input"] == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hola"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Buenas, ¿qué buscás?"}]},
    ]


def test_closing_ends_the_session_politely(harness):
    h = harness()
    socket = h.socket

    h.session.close()

    assert socket.of_type("session.close")
    assert not h.session._thread.is_alive()


def test_the_queued_player_holds_its_delay_then_plays_in_order():
    player = QueuedPlayer(rate=1000, delay_s=0.1)
    out = np.empty(50, dtype=np.int16)

    player.write(np.arange(60, dtype="<i2").tobytes())
    player.pull(out)
    assert not out.any(), "60 ms queued is less than the 100 ms delay"
    assert player.buffered_s == pytest.approx(0.1)

    player.write(np.arange(60, 120, dtype="<i2").tobytes())
    player.pull(out)
    assert list(out) == list(range(50))
    assert player.buffered_s == pytest.approx(0.07)

    player.clear()
    player.pull(out)
    assert not out.any() and player.buffered_s == pytest.approx(0.1)


class StreamingBackend(AudioBackend):
    streams = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.closed = False

    def start(self, on_speech_start, on_utterance):
        pass

    def play(self, chunks, sample_rate, stop):
        pass

    def start_stream(self, rate, on_audio):
        self.on_audio = on_audio

    def open_player(self, rate, delay_s):
        self.player = FakePlayer(rate, delay_s)
        return self.player

    def close(self):
        self.closed = True


class RecordingSession:
    def __init__(self, cfg, player, emit, muted=False):
        self.calls = []
        self.muted = muted

    def start(self):
        self.calls.append(("start",))

    def feed(self, pcm):
        pass

    def close(self):
        self.calls.append(("close",))

    def __getattr__(self, name):
        return lambda *args: self.calls.append((name, *args))


def act(module, action_type, **params):
    module._dispatch_action(ModuleAction(action_type=action_type, params=params), time.monotonic())


def test_the_live_engine_routes_actions_to_the_session(monkeypatch):
    monkeypatch.setattr(voice_module, "load_backend", lambda name: StreamingBackend)
    module = type("LiveVoice", (VoiceModule,), {"live_session_class": RecordingSession})(
        cfg=live_config(), name="voice"
    )
    module.connect()
    try:
        act(module, VoiceAction.SAY, text="hola")
        act(module, VoiceAction.ANSWER, delegation_id="d1", text="$289")
        act(module, VoiceAction.ANSWER, delegation_id="d1", text="pasillo 3", spoken=False)
        act(module, VoiceAction.CONTEXT, text="es de Salto")
        act(module, VoiceAction.MUTE)
        act(module, VoiceAction.STOP_SPEAKING)
        assert module.session.calls == [
            ("start",),
            ("say", "hola"),
            ("answer", "d1", "$289", True),
            ("answer", "d1", "pasillo 3", False),
            ("context", "es de Salto"),
            ("mute", True),
            ("stop_speaking",),
        ]
        assert module.backend.on_audio == module.session.feed
        assert module.backend.player.delay_s == 0.2
    finally:
        session, backend = module.session, module.backend
        module.disconnect()
    assert backend.closed and session.calls[-1] == ("close",)


def test_the_live_engine_needs_a_streaming_backend(monkeypatch):
    class UtteranceOnly(StreamingBackend):
        streams = False

    monkeypatch.setattr(voice_module, "load_backend", lambda name: UtteranceOnly)
    module = VoiceModule(cfg=live_config(), name="voice")

    with pytest.raises(ConfigError, match="cannot stream"):
        module.connect()


@pytest.mark.parametrize("rate", [16_000, 24_000])
def test_local_player_asks_for_20_ms_at_a_time(monkeypatch, rate):
    """Left to the device, blocks can be under 1 ms, which Python cannot keep up with."""
    opened = {}

    def output_stream(**kwargs):
        opened.update(kwargs)
        return SimpleNamespace(latency=0.07, start=lambda: None, stop=lambda: None, close=lambda: None)

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(OutputStream=output_stream))
    player = LocalAudioBackend(VoiceConfig()).open_player(rate, 0.2)
    assert opened["blocksize"] == rate // 50
    player.close()

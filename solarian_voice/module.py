"""The robot's ears and mouth.

The module hears people through an :class:`~solarian_voice.backends.AudioBackend`.
With the ``chained`` engine it transcribes each utterance and emits it as
:attr:`VoiceEvent.SPEECH_HEARD`, and speaks the text of each
:attr:`VoiceAction.SAY`. With the ``live`` engine a GPT-Live session converses
by itself, emits :attr:`VoiceEvent.DELEGATION_REQUESTED` for what needs real
work and takes the result as :attr:`VoiceAction.ANSWER`.

It has no sensors or actuators: what it hears travels as events, not
observations, because a sentence happens once and must not be resampled or
dropped by a reader that only keeps the latest value.
"""

from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np
from solarian.core.action import ModuleAction, action_handler
from solarian.core.execution import ExecutionMode
from solarian.core.module import Module
from solarian.utils.configs import ConfigError

from solarian_voice.action import VoiceAction
from solarian_voice.backends import AudioBackend, load_backend
from solarian_voice.config import VoiceConfig
from solarian_voice.event import VoiceEvent
from solarian_voice.live import LiveSession
from solarian_voice.speech import OpenAISpeechToText, OpenAITextToSpeech

logger = logging.getLogger(__name__)


class VoiceModule(Module):
    kind = "voice"
    config_class = VoiceConfig
    default_config = {"frequency": 20.0}
    #: Its own process: the sound device calls the player and the microphone
    #: from a real-time thread, which must take the GIL every few
    #: milliseconds. In a robot process busy with other modules it misses
    #: calls, and each missed call is a click in the robot's voice.
    execution_mode = ExecutionMode.PROCESS
    events = (
        VoiceEvent.SPEECH_STARTED,
        VoiceEvent.SPEECH_HEARD,
        VoiceEvent.SPEAKING_STARTED,
        VoiceEvent.SPEAKING_ENDED,
        VoiceEvent.DELEGATION_REQUESTED,
        VoiceEvent.GESTURE,
        VoiceEvent.COMMAND,
    )

    #: Providers, overridable by a subclass that uses another vendor.
    speech_to_text_class = OpenAISpeechToText
    text_to_speech_class = OpenAITextToSpeech
    live_session_class = LiveSession

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.backend: AudioBackend | None = None
        self.session: LiveSession | None = None
        self.muted = False
        #: True from the first word of a queue of sentences until after the last.
        self.speaking = False
        self._threads: list[threading.Thread] = []

    def connect(self, calibration: dict | None = None):
        if self.is_connected:
            return
        super().connect(calibration)
        self.muted = self.cfg.start_muted
        if self.cfg.engine == "live":
            self._connect_live()
            return
        self._utterances: queue.Queue[tuple[np.ndarray, int] | None] = queue.Queue()
        self._to_say: queue.Queue[str | None] = queue.Queue()
        self._stop_speaking = threading.Event()
        self.stt = self.speech_to_text_class(self.cfg)
        self.tts = self.text_to_speech_class(self.cfg)
        self.backend = load_backend(self.cfg.backend)(self.cfg)
        self.backend.listening = not self.muted
        self._threads = [
            threading.Thread(target=self._transcribe_loop, name=f"{self.name}-stt", daemon=True),
            threading.Thread(target=self._speak_loop, name=f"{self.name}-tts", daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        self.backend.start(
            on_speech_start=lambda: self.emit(VoiceEvent.SPEECH_STARTED),
            on_utterance=lambda pcm, rate: self._utterances.put((pcm, rate)),
        )

    def _connect_live(self) -> None:
        backend_class = load_backend(self.cfg.backend)
        if not backend_class.streams:
            raise ConfigError(
                message=f"Voice '{self.name}': backend '{self.cfg.backend}' cannot stream audio, "
                "which engine: live needs; use engine: chained or another backend."
            )
        live = self.cfg.live
        self.backend = backend_class(self.cfg)
        player = self.backend.open_player(live.audio_rate, live.playback_delay_s)
        self.session = self.live_session_class(self.cfg, player, self.emit, muted=self.muted)
        self.session.start()
        self.backend.start_stream(live.audio_rate, self.session.feed)

    def disconnect(self):
        if not self.is_connected:
            return
        if self.cfg.engine == "live":
            # A connect that failed partway leaves no session, and maybe no backend.
            if self.backend is not None:
                self.backend.close()
            if self.session is not None:
                self.session.close()
                self.session = None
            super().disconnect()
            return
        self._stop_speaking.set()
        self.backend.close()
        self._utterances.put(None)
        self._to_say.put(None)
        for thread in self._threads:
            thread.join(timeout=5.0)
        self._threads = []
        super().disconnect()

    def control_step(self):
        pass

    def _transcribe_loop(self) -> None:
        while (item := self._utterances.get()) is not None:
            pcm, rate = item
            try:
                text = self.stt.transcribe(pcm, rate)
            except Exception:  # noqa: BLE001 - one failed request must not deafen the robot
                logger.exception("Voice '%s': transcription failed", self.name)
                continue
            logger.info("Voice '%s' heard %.1f s: %r", self.name, len(pcm) / rate, text)
            if text:
                self.emit(
                    VoiceEvent.SPEECH_HEARD,
                    text=text,
                    language=self.cfg.language,
                    duration_s=round(len(pcm) / rate, 2),
                )

    def _speak_loop(self) -> None:
        while (text := self._to_say.get()) is not None:
            self._stop_speaking.clear()
            self.speaking = True
            self.backend.listening = False
            self.emit(VoiceEvent.SPEAKING_STARTED, text=text)
            try:
                self.backend.play(self.tts.synthesize(text), self.tts.sample_rate, self._stop_speaking)
            except Exception:  # noqa: BLE001
                logger.exception("Voice '%s': speaking failed", self.name)
            interrupted = self._stop_speaking.is_set()
            if self._to_say.empty():
                time.sleep(self.cfg.echo_holdoff_s)
                self.speaking = False
                self.backend.listening = not self.muted
            self.emit(VoiceEvent.SPEAKING_ENDED, text=text, interrupted=interrupted)

    @action_handler(VoiceAction.SAY)
    def say(self, action: ModuleAction, t_now: float) -> bool:
        text = str(action.params.get("text") or "").strip()
        if not text:
            return True
        if self.session is not None:
            self.session.say(text)
        else:
            self._to_say.put(text)
        return True

    @action_handler(VoiceAction.ANSWER)
    def answer(self, action: ModuleAction, t_now: float) -> bool:
        """A delegation's result. The chained engine has no session to inform, so it says it."""
        text = str(action.params.get("text") or "").strip()
        spoken = bool(action.params.get("spoken", True))
        if not text:
            return True
        if self.session is not None:
            self.session.answer(action.params.get("delegation_id"), text, spoken)
        elif spoken:
            self._to_say.put(text)
        return True

    @action_handler(VoiceAction.CONTEXT)
    def context(self, action: ModuleAction, t_now: float) -> bool:
        text = str(action.params.get("text") or "").strip()
        if text and self.session is not None:
            self.session.context(text)
        return True

    @action_handler(VoiceAction.STOP_SPEAKING)
    def stop_speaking(self, action: ModuleAction, t_now: float) -> bool:
        if self.session is not None:
            self.session.stop_speaking()
            return True
        while True:
            try:
                self._to_say.get_nowait()
            except queue.Empty:
                break
        self._stop_speaking.set()
        return True

    @action_handler(VoiceAction.MUTE)
    def mute(self, action: ModuleAction, t_now: float) -> bool:
        self.muted = bool(action.params.get("muted", True))
        if self.session is not None:
            self.session.mute(self.muted)
        elif not self.speaking:
            self.backend.listening = not self.muted
        return True

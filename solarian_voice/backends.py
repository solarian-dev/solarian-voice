"""Where the voice module's sound comes from and goes to.

A backend either hands over each utterance a person said and plays what the
robot says (the chained engine), or streams the microphone continuously and
plays into an :class:`AudioPlayer` (the live engine). ``local`` uses this
computer's microphone and speakers, which is how a project talks in sim; a
robot plugin registers its own under the ``solarian.voice_backends`` entry
point for the robot's microphones and speakers.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable
from importlib.metadata import entry_points

import numpy as np

from solarian_voice.config import VoiceConfig
from solarian_voice.vad import UtteranceCutter

logger = logging.getLogger(__name__)

#: ``on_utterance(samples, sample_rate)``: mono float samples in [-1, 1].
OnUtterance = Callable[[np.ndarray, int], None]
#: ``on_audio(pcm)``: mono 16-bit little-endian PCM at the stream's rate.
OnAudio = Callable[[bytes], None]


class AudioPlayer(ABC):
    """Plays a continuous stream of mono PCM16 as it is written.

    Holds the first ``delay_s`` of audio before playing, and again after
    running dry, so that network jitter does not break the sound. The stream
    drifts against the speaker's clock, so silence is stretched or dropped to
    keep ``delay_s`` queued when each turn starts.
    """

    def __init__(self, rate: int, delay_s: float):
        self.rate = rate
        self.delay_s = delay_s
        #: Times the sound broke: the stream ran dry, or the device was not
        #: fed in time. Each is heard as a click or a stutter.
        self.gaps = 0

    @abstractmethod
    def write(self, pcm: bytes, silent: bool = False) -> float:
        """Queue audio after what is queued. Must not block.

        A ``silent`` chunk may be stretched or dropped, see :meth:`_recentre`.
        Returns how much later it is heard than :attr:`buffered_s` said
        before the write: the silence added in front of it, or minus its
        length when it was dropped.
        """

    def _recentre(self, ahead_s: float, duration_s: float) -> float:
        """Silence to add before a silent chunk of ``duration_s`` when
        ``ahead_s`` is still to play, or ``-duration_s`` to drop the chunk.

        At most ``duration_s`` is added, so a pause inside speech at most
        doubles and the queue refills over several pauses. Refilled in one
        go, a pause on an A3 grew by 290 ms mid-sentence (2026-12-22).
        """
        if ahead_s < self.delay_s:
            return min(self.delay_s - ahead_s, duration_s)
        if ahead_s > self.delay_s + duration_s:
            return -duration_s
        return 0.0

    @abstractmethod
    def clear(self) -> None:
        """Drop everything queued, so the robot goes quiet now."""

    @property
    @abstractmethod
    def buffered_s(self) -> float:
        """Seconds of written audio not yet heard."""

    def close(self) -> None:
        pass


class AudioBackend(ABC):
    #: Whether :meth:`start_stream` and :meth:`open_player` are implemented,
    #: which the live engine needs.
    streams = False

    def __init__(self, cfg: VoiceConfig):
        self.cfg = cfg
        #: While False, what the microphone picks up is dropped. Closed while
        #: the robot talks, so it does not answer itself.
        self.listening = True

    @abstractmethod
    def start(self, on_speech_start: Callable[[], None], on_utterance: OnUtterance) -> None:
        """Open the devices. Both callbacks may run on any thread and must not block."""

    @abstractmethod
    def play(self, chunks: Iterable[np.ndarray], sample_rate: int, stop: threading.Event) -> None:
        """Play mono float chunks as they come, blocking until done or ``stop`` is set."""

    def start_stream(self, rate: int, on_audio: OnAudio) -> None:
        """Open the microphone and hand over everything it hears, silence included.

        GPT-Live keeps its own clock from the input, so the stream must not
        pause. ``on_audio`` may run on any thread and must not block.
        """
        raise NotImplementedError(f"{type(self).__name__} does not stream")

    def open_player(self, rate: int, delay_s: float) -> AudioPlayer:
        raise NotImplementedError(f"{type(self).__name__} does not stream")

    @abstractmethod
    def close(self) -> None:
        """Release the devices; :meth:`start` may be called again after."""


class NullPlayer(AudioPlayer):
    def write(self, pcm: bytes, silent: bool = False) -> float:
        return 0.0

    def clear(self) -> None:
        pass

    @property
    def buffered_s(self) -> float:
        return 0.0


class SilentBackend(AudioBackend):
    """No microphone and no speakers, for a robot that only talks by text.

    Streaming, it still sends silence: a live session's clock runs on its input.
    """

    streams = True

    def __init__(self, cfg: VoiceConfig):
        super().__init__(cfg)
        self._quiet = threading.Event()
        self._silence: threading.Thread | None = None

    def start(self, on_speech_start, on_utterance) -> None:
        pass

    def play(self, chunks, sample_rate, stop) -> None:
        for _ in chunks:
            if stop.is_set():
                return

    def start_stream(self, rate, on_audio) -> None:
        frame = bytes(2 * rate // 50)

        def feed() -> None:
            next_at = time.monotonic()
            while not self._quiet.is_set():
                on_audio(frame)
                next_at += 0.02
                self._quiet.wait(max(0.0, next_at - time.monotonic()))

        self._quiet.clear()
        self._silence = threading.Thread(target=feed, name="voice-silence", daemon=True)
        self._silence.start()

    def open_player(self, rate, delay_s) -> AudioPlayer:
        return NullPlayer(rate, delay_s)

    def close(self) -> None:
        if self._silence is not None:
            self._quiet.set()
            self._silence.join(timeout=1.0)
            self._silence = None


class QueuedPlayer(AudioPlayer):
    """The queue behind a player whose device pulls samples (a callback).

    :meth:`pull` is the device side: it fills a buffer from what was written,
    holding back until ``delay_s`` is queued. Lock-protected, because the
    device pulls on its own thread while the session writes on another.
    """

    def __init__(self, rate: int, delay_s: float, device_latency_s: float = 0.0):
        super().__init__(rate, delay_s)
        self.device_latency_s = device_latency_s
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._offset = 0
        self._queued = 0
        self._playing = False

    def write(self, pcm: bytes, silent: bool = False) -> float:
        samples = np.frombuffer(pcm, dtype="<i2")
        if not samples.size:
            return 0.0
        with self._lock:
            shift = 0.0
            if silent and self._playing:
                shift = self._recentre(self._queued / self.rate, samples.size / self.rate)
                if shift < 0:
                    return shift
                if shift:
                    samples = np.concatenate([np.zeros(round(shift * self.rate), dtype=np.int16), samples])
            self._chunks.append(samples)
            self._queued += samples.size
        return shift

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._offset = self._queued = 0
            self._playing = False

    @property
    def buffered_s(self) -> float:
        with self._lock:
            held = 0.0 if self._playing else max(0.0, self.delay_s - self._queued / self.rate)
            return held + self._queued / self.rate + self.device_latency_s

    def pull(self, out: np.ndarray) -> None:
        """Fill ``out`` (int16) with the next samples, silence where there are none."""
        filled = 0
        with self._lock:
            if not self._playing and self._queued and self._queued >= self.delay_s * self.rate:
                self._playing = True
            while self._playing and filled < out.size and self._chunks:
                chunk = self._chunks[0]
                take = min(out.size - filled, chunk.size - self._offset)
                out[filled : filled + take] = chunk[self._offset : self._offset + take]
                filled += take
                self._offset += take
                if self._offset == chunk.size:
                    self._chunks.popleft()
                    self._offset = 0
            self._queued -= filled
            if self._playing and filled < out.size:
                self._playing = False
                self.gaps += 1
        out[filled:] = 0


class _LocalPlayer(QueuedPlayer):
    def __init__(self, rate: int, delay_s: float, device):
        import sounddevice as sd

        super().__init__(rate, delay_s)
        self._stream = sd.OutputStream(
            samplerate=rate,
            # 20 ms. Left to the device, a MacBook asks for 15 samples at a
            # time, a thousand callbacks a second at 16 kHz: Python misses
            # some, and the sound bubbles with no underflow reported.
            blocksize=rate // 50,
            channels=1,
            dtype="int16",
            device=device,
            callback=self._fill,
        )
        self.device_latency_s = float(self._stream.latency)
        self._stream.start()

    def _fill(self, outdata, frames, time_info, status) -> None:
        if status.output_underflow:
            self.gaps += 1
        self.pull(outdata[:, 0])

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


class LocalAudioBackend(AudioBackend):
    """This computer's default (or configured) microphone and speakers."""

    streams = True
    sample_rate = 16_000
    #: 30 ms frames for the utterance cutter.
    frame_size = 480

    def __init__(self, cfg: VoiceConfig):
        super().__init__(cfg)
        self._stream = None
        self._frames: queue.Queue[np.ndarray | None] = queue.Queue()
        self._cutter_thread: threading.Thread | None = None
        self._player: _LocalPlayer | None = None

    def start_stream(self, rate, on_audio) -> None:
        import sounddevice as sd

        self._stream = sd.InputStream(
            samplerate=rate,
            blocksize=rate // 50,
            channels=1,
            dtype="int16",
            device=self.cfg.input_device,
            callback=lambda indata, frames, time_info, status: on_audio(indata[:, 0].tobytes()),
        )
        self._stream.start()

    def open_player(self, rate, delay_s) -> AudioPlayer:
        self._player = _LocalPlayer(rate, delay_s, self.cfg.output_device)
        return self._player

    def start(self, on_speech_start, on_utterance) -> None:
        import sounddevice as sd

        cutter = UtteranceCutter(self.sample_rate, self.frame_size, self.cfg.vad)

        def cut() -> None:
            was_listening = True
            while (frame := self._frames.get()) is not None:
                if not self.listening:
                    if was_listening:
                        cutter.reset()
                    was_listening = False
                    continue
                was_listening = True
                started, utterance = cutter.push(frame)
                if started:
                    on_speech_start()
                if utterance is not None:
                    on_utterance(utterance, self.sample_rate)

        def on_audio(indata, frames, time_info, status) -> None:
            # PortAudio's thread: copy and return, the cutting happens elsewhere.
            self._frames.put(indata[:, 0].copy())

        self._cutter_thread = threading.Thread(target=cut, name="voice-vad", daemon=True)
        self._cutter_thread.start()
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.frame_size,
            channels=1,
            dtype="float32",
            device=self.cfg.input_device,
            callback=on_audio,
        )
        self._stream.start()

    def play(self, chunks, sample_rate, stop) -> None:
        import sounddevice as sd

        with sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=self.cfg.output_device,
        ) as stream:
            for chunk in chunks:
                if stop.is_set():
                    stream.abort()
                    return
                stream.write(chunk.reshape(-1, 1))
            # write() returns once the device buffer holds the samples, not once they are heard.
            time.sleep(stream.latency)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._player is not None:
            self._player.close()
            self._player = None
        if self._cutter_thread is not None:
            self._frames.put(None)
            self._cutter_thread.join(timeout=2.0)
            self._cutter_thread = None


def load_backend(name: str) -> type[AudioBackend]:
    for entry in entry_points(group="solarian.voice_backends"):
        if entry.name == name:
            return entry.load()
    names = sorted(entry.name for entry in entry_points(group="solarian.voice_backends"))
    raise ValueError(f"Voice: no audio backend '{name}'; installed: {', '.join(names) or 'none'}")

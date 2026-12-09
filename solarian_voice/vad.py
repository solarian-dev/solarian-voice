"""Cut a microphone stream into utterances by loudness.

A loudness detector over a noise floor it keeps learning, which is enough for a
laptop or a robot's microphone in a quiet room. Robots whose audio stack marks
utterances itself (the Agibot X2's does) hand them over directly and never use
this.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from pydantic import BaseModel


class VadConfig(BaseModel):
    """When a sound counts as speech, and when an utterance is over."""

    #: Speech is this many times louder (RMS) than the noise floor.
    start_ratio: float = 3.0
    #: And at least this loud, so a silent room's floor does not make a
    #: breath count. RMS of samples in [-1, 1].
    min_rms: float = 0.006
    #: Consecutive loud frames before an utterance starts; one click is not speech.
    start_frames: int = 3
    #: Seconds of quiet that end an utterance. Shorter answers faster but cuts
    #: people off mid-sentence.
    end_silence_s: float = 0.8
    #: Audio kept from before the start was detected, so the first syllable is not lost.
    preroll_s: float = 0.3
    #: Utterances shorter than this are dropped as noise.
    min_speech_s: float = 0.35
    #: An utterance is cut here even if the person keeps talking.
    max_utterance_s: float = 15.0


class UtteranceCutter:
    """Feed it fixed-size frames; it says when speech starts and hands back each utterance."""

    def __init__(self, sample_rate: int, frame_size: int, cfg: VadConfig | None = None):
        self.cfg = cfg or VadConfig()
        self.sample_rate = sample_rate
        self.frame_s = frame_size / sample_rate
        self._preroll: deque[np.ndarray] = deque(maxlen=max(1, round(self.cfg.preroll_s / self.frame_s)))
        self._floor: float | None = None
        self.reset()

    def reset(self) -> None:
        """Forget any utterance in progress, keeping the learned noise floor."""
        self._loud_run = 0
        self._quiet_s = 0.0
        self._frames: list[np.ndarray] | None = None
        self._preroll.clear()

    @property
    def in_speech(self) -> bool:
        return self._frames is not None

    def push(self, frame: np.ndarray) -> tuple[bool, np.ndarray | None]:
        """One frame of mono float samples: ``(speech_started, finished_utterance)``."""
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(frame * frame))) if frame.size else 0.0
        if self._floor is None:
            self._floor = rms
        threshold = max(self.cfg.min_rms, self._floor * self.cfg.start_ratio)
        loud = rms > threshold

        if self._frames is None:
            self._preroll.append(frame)
            # Only quiet frames teach the floor, or a long sentence would
            # raise it until the speech itself counted as background.
            if not loud:
                self._floor = 0.95 * self._floor + 0.05 * rms
                self._loud_run = 0
                return False, None
            self._loud_run += 1
            if self._loud_run < self.cfg.start_frames:
                return False, None
            self._frames = list(self._preroll)
            self._quiet_s = 0.0
            return True, None

        self._frames.append(frame)
        self._quiet_s = 0.0 if loud else self._quiet_s + self.frame_s
        length_s = len(self._frames) * self.frame_s
        if self._quiet_s < self.cfg.end_silence_s and length_s < self.cfg.max_utterance_s:
            return False, None

        frames = self._frames
        speech_s = length_s - self._quiet_s
        self.reset()
        if speech_s < self.cfg.min_speech_s:
            return False, None
        return False, np.concatenate(frames)

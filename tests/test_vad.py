import numpy as np
import pytest

from solarian_voice.vad import UtteranceCutter, VadConfig

RATE = 16_000
FRAME = 480  # 30 ms


def frames(seconds: float, amplitude: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    for _ in range(round(seconds * RATE / FRAME)):
        yield (amplitude * rng.standard_normal(FRAME)).astype(np.float32)


def feed(cutter, *segments):
    started, utterances = 0, []
    for segment in segments:
        for frame in segment:
            start, utterance = cutter.push(frame)
            started += start
            if utterance is not None:
                utterances.append(utterance)
    return started, utterances


def test_an_utterance_is_cut_when_the_speaker_goes_quiet():
    cutter = UtteranceCutter(RATE, FRAME)

    started, utterances = feed(
        cutter, frames(1.0, 0.001), frames(1.2, 0.1, seed=1), frames(1.0, 0.001, seed=2)
    )

    assert started == 1
    assert len(utterances) == 1
    # The speech, the preroll before it was detected, and the quiet that ended it.
    assert 1.2 <= len(utterances[0]) / RATE <= 1.2 + 0.3 + 0.8 + 0.1


def test_the_first_syllable_is_kept():
    cutter = UtteranceCutter(RATE, FRAME)

    _, (utterance,) = feed(cutter, frames(1.0, 0.001), frames(0.6, 0.1, seed=1), frames(1.0, 0.001))

    head = utterance[: round(0.2 * RATE)]
    assert np.sqrt(np.mean(head**2)) < 0.01, "audio from before the detection is kept"
    loud = np.flatnonzero(np.abs(utterance) > 0.05)
    assert loud[0] < round(0.35 * RATE), "and the speech starts within the preroll"


def test_a_click_is_not_speech():
    cutter = UtteranceCutter(RATE, FRAME)

    started, utterances = feed(cutter, frames(1.0, 0.001), frames(0.06, 0.2), frames(1.0, 0.001))

    assert (started, utterances) == (0, [])


def test_too_short_an_utterance_is_dropped():
    cutter = UtteranceCutter(RATE, FRAME, VadConfig(min_speech_s=0.5))

    started, utterances = feed(cutter, frames(1.0, 0.001), frames(0.2, 0.1), frames(1.5, 0.001))

    assert started == 1
    assert utterances == []


def test_a_long_utterance_is_cut_at_the_limit():
    cutter = UtteranceCutter(RATE, FRAME, VadConfig(max_utterance_s=2.0))

    _, utterances = feed(cutter, frames(0.5, 0.001), frames(5.0, 0.1, seed=1))

    assert len(utterances) == 2
    assert len(utterances[0]) / RATE == pytest.approx(2.0, abs=0.05)


def test_steady_background_noise_is_learned():
    cutter = UtteranceCutter(RATE, FRAME)

    # A fan louder than min_rms, then speech well above it.
    started, utterances = feed(
        cutter, frames(3.0, 0.01), frames(1.0, 0.1, seed=1), frames(1.5, 0.01, seed=2)
    )

    assert started == 1
    assert len(utterances) == 1


def test_reset_drops_the_utterance_in_progress():
    cutter = UtteranceCutter(RATE, FRAME)
    feed(cutter, frames(1.0, 0.001), frames(0.5, 0.1))
    assert cutter.in_speech

    cutter.reset()
    _, utterances = feed(cutter, frames(1.5, 0.001))

    assert not cutter.in_speech
    assert utterances == []

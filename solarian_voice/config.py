from typing import Any, Literal

from pydantic import BaseModel
from solarian.core.configs import ModuleConfig

from solarian_voice.vad import VadConfig


class GestureTrigger(BaseModel):
    """One question GPT-Live's decision model answers on every transcript piece."""

    #: What to choose and when; the transcript so far is the context.
    instructions: str = ""
    #: Gesture name to when it fits. ``none`` is always a choice.
    choices: dict[str, str] = {}


class LiveGestures(BaseModel):
    #: Asked about the robot's own words, timed to when they are heard.
    speaking: GestureTrigger | None = None
    #: Asked about the person's words, played at once (nods while listening).
    listening: GestureTrigger | None = None
    #: A choice arriving later than this after its words were heard is
    #: dropped: a gesture that late reads as a reaction to something else.
    max_late_s: float = 1.0


class LiveCommands(BaseModel):
    """Requests the robot carries out by itself, chosen from the person's words.

    Answered on the robot, so a command works with no controller connected:
    what sets one apart from a request delegated to the agent.
    """

    #: When to choose a command; the transcript so far is the context.
    instructions: str = ""
    #: Command name to when the person is asking for it. ``none`` is always a choice.
    choices: dict[str, str] = {}
    #: Command name to phrases that choose it outright when the person's
    #: transcribed words contain one, whole words, case and accents aside.
    #: The decision model misses some requests the voice still answers.
    phrases: dict[str, list[str]] = {}
    #: The same command chosen again within this many seconds is the same
    #: request: it spans several transcript pieces, and each one is asked about.
    repeat_after_s: float = 10.0
    #: Commands that must never wait, such as ``stop``: their phrases are
    #: looked for before any other, and each time the person says one again it
    #: is a new request, whatever ``repeat_after_s`` and however long the turn.
    #: What was said before one no longer chooses another command.
    urgent: list[str] = []


class LiveConfig(BaseModel):
    """A GPT-Live session: one model that listens, talks and delegates."""

    url: str = "wss://api.openai.com/v1/live/sessions"
    model: str = "gpt-live-1.1"
    #: ``calandria`` (feminine), ``compas`` and ``hornero`` (masculine) are
    #: Argentine Spanish.
    voice: str = "calandria"
    #: Persona, plus when to backchannel, yield to interruptions and delegate.
    instructions: str = ""
    #: PCM sample rate both ways: 16000 or 24000.
    audio_rate: Literal[16000, 24000] = 16000
    #: ``half`` sends silence while the robot talks, for speakers whose echo
    #: the microphone is not cleaned of; ``full`` lets people interrupt.
    duplex: Literal["full", "half"] = "full"
    #: Audio held before playing. GPT-Live streams in real time, so this is
    #: the only headroom against network jitter, and what lets a gesture
    #: chosen for a word start before the word is heard.
    playback_delay_s: float = 0.2
    #: Milliseconds before GPT-Live acknowledges a delegation by itself
    #: ("dejame fijarme"); unset keeps its default.
    acknowledgement_delay_ms: int | None = None
    gestures: LiveGestures = LiveGestures()
    commands: LiveCommands = LiveCommands()
    #: Transcript turns given to a new session after a reconnect.
    history_turns: int = 8
    #: First and longest wait before reconnecting a dropped session.
    reconnect_s: float = 1.0
    max_reconnect_s: float = 30.0


class VoiceConfig(ModuleConfig):
    #: How often actions are drained (Hz). Audio runs on its own threads.
    frequency: float = 20.0
    #: ``chained`` transcribes each utterance, waits for ``SAY`` and speaks it;
    #: ``live`` holds a GPT-Live session that converses by itself and delegates.
    engine: Literal["chained", "live"] = "chained"
    live: LiveConfig = LiveConfig()
    #: Name in the ``solarian.voice_backends`` entry points: ``local`` for this
    #: computer's microphone and speakers, ``none`` for no audio at all.
    backend: str = "local"
    #: Settings of that backend, which validates them; see its docs.
    backend_options: dict[str, Any] = {}
    #: ISO-639-1 code of the language people speak to the robot.
    language: str = "es"
    #: Environment variable holding the speech provider's API key.
    api_key_env: str = "OPENAI_API_KEY"
    stt_model: str = "gpt-4o-mini-transcribe"
    #: Words the transcriber should expect (product names, the robot's name).
    stt_prompt: str = ""
    tts_model: str = "gpt-4o-mini-tts"
    tts_voice: str = "coral"
    #: How to speak: accent, tone, pace.
    tts_instructions: str = ""
    #: Device name or index for the ``local`` backend; unset uses the system default.
    input_device: str | int | None = None
    output_device: str | int | None = None
    vad: VadConfig = VadConfig()
    #: Seconds the microphone stays closed after the robot stops talking, so
    #: the room's echo of its last word is not heard as a reply.
    echo_holdoff_s: float = 0.3
    start_muted: bool = False

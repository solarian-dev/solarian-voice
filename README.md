# solarian-voice

Speech in and out for Solarian robots. `VoiceModule` cuts what the microphone
hears into utterances, transcribes each one and emits it as an event; it speaks
the text of each `SAY` action. Wired to the agentic controller, people talk to
the robot and it answers out loud, in sim with the computer's own microphone
and speakers. Or, with the live engine, GPT-Live converses by itself, asks the
agent for what it does not know, and chooses gestures for what it says.

## Installation

```bash
solarian install voice          # from a project: installs it and seeds conf/modules/voice.yaml
pip install -e .                # or from source
```

Set `OPENAI_API_KEY` in the project's `.env`.

## Usage

```python
# robot.py
from solarian_voice import VoiceModule

class MyRobot(Robot):
    voice = VoiceModule()
```

```python
# controller.py
from solarian.core.action import Action, ActionType
from solarian.core.event import Event, event_handler
from solarian_voice import VoiceAction, VoiceEvent

class MyController(Controller):
    @event_handler(VoiceEvent.SPEECH_HEARD)
    def answer_speech(self, event: Event) -> None:
        self.agent.send_user_message(event.data["text"])

    def on_agent_text(self, text: str) -> None:
        self.send_action(Action(
            action_type=ActionType.MODULE_ACTION,
            data={"voice": {"action_type": VoiceAction.SAY, "data": {}, "params": {"text": text}}},
        ))
```

The project's `Observation` and `Action` each need a `voice` entry; a
`ModuleObs` and a `ModuleAction` subclass with no fields are enough.

## The live engine

With `engine: live`, an OpenAI GPT-Live session holds the conversation. It
listens while it talks, so people can interrupt it, and it answers small
talk by itself. For anything it cannot answer, it acknowledges ("dejame
fijarme"), emits `DELEGATION_REQUESTED`, and says the `ANSWER` it gets back
in its own words. That makes the agent its backend:

```python
class MyController(Controller):
    def on_start(self):
        self.delegation_id = None

    @event_handler(VoiceEvent.DELEGATION_REQUESTED)
    def delegate(self, event: Event) -> None:
        self.delegation_id = event.data["delegation_id"]
        self.agent.send_user_message(event.data["heard"])

    def on_agent_idle(self) -> None:
        self.delegation_id = None

    def on_agent_text(self, text: str) -> None:
        self.send_action(Action(
            action_type=ActionType.MODULE_ACTION,
            data={"voice": {"action_type": VoiceAction.ANSWER, "data": {},
                            "params": {"delegation_id": self.delegation_id, "text": text}}},
        ))
```

`live.instructions` holds the persona and what to delegate. `live.gestures`
lists gestures GPT-Live's decision model may choose, by name, for the robot's
words and for the person's; each choice is a `GESTURE` event timed to when
its words are heard (`plays_at`). A skill on the robot plays them: going
through the controller would make them late.

`BodyLanguageSkill` is that skill. It plays the keyframes of solarian-move's
`GestureSkill`, from `conf/skills/gesture.yaml` (seeded by the robot's
plugin), on whichever modules no other skill holds, and
`conf/skills/body_language.yaml` says which modules each gesture plays on
and how early it starts. Start it from the controller:

```python
from solarian_voice import BodyLanguageSkill

def on_start(self):
    # `odometry` is optional: it keeps the arms still while the base walks.
    self.start_skill(BodyLanguageSkill(params={"voice": "voice", "odometry": "base"}))
```

`live.commands` names requests the robot carries out by itself, with when
each applies. The decision model answers on the person's words, and each
request is one `COMMAND` event (`command`, `heard`). The decision model
misses some requests, and the voice may still answer as if it obeyed: list
`live.commands.phrases` (command name to phrases) and a phrase found in the
person's transcribed words, as whole words with case and accents aside,
chooses its command outright. Confirm a command by sending `SAY` from the
handler rather than letting the voice's instructions promise it. List in
`live.commands.urgent` the commands that must never wait, such as `stop`:
their phrases are looked for first, saying one again is a new request at once
(others wait `repeat_after_s`), and words said before one no longer choose
another command. It is a convenience, not an emergency stop: it needs the
network and a transcript, so it can come late or not at all. Handle a command
on the robot, where it keeps working when the controller is gone:

```python
class MyRobot(Robot):
    @event_handler(VoiceEvent.COMMAND)
    def obey(self, event: Event) -> None:
        if event.data["command"] == "stop":
            self.action_queues["base"].put(ModuleAction(action_type=ActionType.HOLD_SAFE))
```

`live.playback_delay_s` is audio held before playing: it absorbs network
jitter and gives a gesture time to start before its word. `live.duplex:
half` sends silence while the robot talks, for a microphone that hears the
speaker (a laptop without headphones). The session reconnects by itself and
gives the new one the last turns of the conversation.

## Audio backends

A backend opens the microphone and speakers. `local` uses this computer's
(PortAudio, through `sounddevice`) and cuts utterances by loudness; `none` has
no audio. A robot plugin registers its own under the `solarian.voice_backends`
entry point, subclassing `solarian_voice.AudioBackend`.

The live engine needs a backend that streams (`streams = True`): one that
hands over the microphone continuously, silence included, from
`start_stream(rate, on_audio)`, and plays from `open_player(rate, delay_s)`.
The player returns an `AudioPlayer` that queues PCM16 as it is written,
drops it on `clear()`, and reports `buffered_s`, how long until what was
written last is heard. Gestures are timed from `buffered_s`.

## Development

```bash
pip install -e ".[dev]"
pytest
```

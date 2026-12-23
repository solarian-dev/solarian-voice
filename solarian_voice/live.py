"""A GPT-Live session: the voice module's live engine.

One WebSocket carries the microphone up and the robot's voice down. GPT-Live
converses by itself; what needs real work it delegates to the client, which
answers with ``ANSWER``. Transcript triggers choose gestures, timed here to
when their words are heard, and commands the robot carries out by itself.

Every piece of session state lives on the session's own asyncio thread.
The public methods hand work over to it, so they are safe from any thread.
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
import logging
import os
import re
import threading
import time
import unicodedata
from collections import OrderedDict, deque
from collections.abc import Callable

import numpy as np

from solarian_voice.backends import AudioPlayer
from solarian_voice.config import GestureTrigger, LiveCommands, VoiceConfig
from solarian_voice.event import VoiceEvent

logger = logging.getLogger(__name__)
#: The socket's own log. Audio crosses it every 20 ms each way, so at debug
#: it would log every frame.
socket_logger = logging.getLogger(f"{__name__}.socket")
socket_logger.setLevel(logging.INFO)

#: Peak (PCM16) above which output audio is speech. Between turns GPT-Live
#: sends exact zeros; inside speech, pauses stay well above this.
VOICED_PEAK = 200
#: Quiet heard before a turn of speech counts as over; bridges the pauses
#: between phrases.
SPEAKING_HANGOVER_S = 0.6
#: How long a delegation waits for the transcript of the words that caused it.
DELEGATION_WAIT_S = 0.5
#: The person's words count as answered once the robot talked this long
#: (ms) after them. Words that stopped it (an interruption) are not.
ANSWERED_MS = 1500
#: Output transcript pieces remembered for timing their gestures.
TIMED_PIECES = 256
#: Input chunks remembered for timing replies: a minute of 20 ms chunks.
SENT_CHUNKS = 3000
#: A turn starting this long (ms) after the person's last word is not a reply.
REPLY_WINDOW_MS = 10_000
#: A gap between microphone chunks longer than this (s) is a stall: the
#: process was too busy to read the microphone.
INPUT_STALL_S = 0.1
#: How often (s) broken-up audio is reported.
HEALTH_S = 10.0
#: Characters of the robot's recent words a delegation carries.
SAID_CHARS = 400
#: Appended content is limited to 500 tokens; Spanish runs about 4 characters a token.
MAX_CONTENT_CHARS = 1800
TICK_S = 0.02

SPEAKING_TRIGGER = "session.output_transcript.delta"
LISTENING_TRIGGER = "session.input_transcript.delta"

#: ``emit(event_type, **data)``, the module's.
Emit = Callable[..., None]


def _connect(url: str, api_key: str):
    import websockets

    return websockets.connect(
        url,
        additional_headers={"Authorization": f"Bearer {api_key}"},
        max_size=None,
        logger=socket_logger,
        # The default 10 s outlasts close()'s join: the robot would wait on
        # the server's reply to a socket it is abandoning anyway.
        close_timeout=1.0,
    )


def _question(name: str, asked: GestureTrigger | LiveCommands, nothing: str) -> dict:
    choices = [{"value": "none", "description": nothing}]
    choices += [{"value": value, "description": when} for value, when in asked.choices.items() if value != "none"]
    return {"type": "choice", "name": name, "instructions": asked.instructions, "choices": choices}


def _history_item(role: str, text: str) -> dict:
    kind = "output_text" if role == "assistant" else "input_text"
    return {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}


def _fold(text: str) -> str:
    """Lowercase words without accents, one space apart."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", text))


class LiveSession:
    #: ``connect(url, api_key)``: an async context manager yielding a
    #: WebSocket with ``send`` and async iteration. Replaced in tests.
    connect = staticmethod(_connect)

    def __init__(self, cfg: VoiceConfig, player: AudioPlayer, emit: Emit, muted: bool = False):
        self.cfg = cfg
        self.live = cfg.live
        self.player = player
        self.emit = emit
        self.muted = muted
        self.api_key = os.environ.get(cfg.api_key_env)
        if not self.api_key:
            raise RuntimeError(f"Voice: set {cfg.api_key_env} (e.g. in the project's .env) to talk live.")
        self._ids = itertools.count(1)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._main: asyncio.Task | None = None
        self._ws = None
        self._closing = False
        #: Created on the session's loop, in :meth:`start`.
        self._started: asyncio.Event
        self._closed: asyncio.Event
        self._wake: asyncio.Event
        #: Client events waiting for a started session, in order.
        self._outbox: deque[dict] = deque()
        self._pending_byte = b""

        #: Conversation so far, as ``[role, text]``, for a reconnect.
        self._turns: deque[list[str]] = deque(maxlen=self.live.history_turns)
        #: The person's words not yet answered, as ``(end_ms, text)``.
        self._heard: deque[tuple[int, str]] = deque(maxlen=TIMED_PIECES)
        #: Words that ended before this (session ms) were answered.
        self._answered_ms = 0
        self._said = ""
        self._turn_text = ""
        #: Delegation ids of the current session; an answer to an older one
        #: is sent as plain commentary.
        self._delegations: set[str] = set()
        #: ``(delegation_id, offset_ms, received_at)`` waiting for its words.
        self._waiting: list[tuple[str, int, float]] = []
        self._heard_until_ms = 0
        #: Output transcript ``event_id`` to its ``start_ms``.
        self._piece_ms: OrderedDict[str, int] = OrderedDict()
        #: Command name to when (monotonic) it was last emitted.
        self._commanded_at: dict[str, float] = {}
        #: The person's turn a phrase last chose a command in.
        self._phrase_turn: list[str] | None = None
        #: The person's turn the three below are about.
        self._urgent_turn: list[str] | None = None
        #: Urgent command to how many of its phrases that turn holds.
        self._urgent_said: dict[str, int] = {}
        #: Characters of that turn an urgent command has overtaken.
        self._overtaken_chars = 0
        #: The urgent command the decision model's last answer repeats, if any.
        self._urgent_answer: str | None = None
        #: The person's transcript pieces, and those an urgent command overtook:
        #: the model's answers arrive late, and one about words said before
        #: "stop" must not undo it.
        self._user_pieces: deque[str] = deque(maxlen=TIMED_PIECES)
        self._overtaken_pieces: frozenset[str] = frozenset()

        #: Output samples received this session, the session's clock, and
        #: the monotonic time the last of them will be heard.
        self._out_samples = 0
        self._out_heard_at = 0.0
        #: Speech queued in the player: when its first sample is heard, and
        #: when its last is.
        self._voiced_from: float | None = None
        self._voiced_until = 0.0
        #: The same two on the session's timeline (ms).
        self._voiced_from_ms = 0
        self._voiced_until_ms = 0
        self.speaking = False
        self._interrupted = False
        #: What the session heard while the robot talked: the person, or the robot's own echo.
        self._heard_over = ""
        #: After ``STOP_SPEAKING``, the rest of the model's turn is dropped.
        self._dropping_turn = False

        #: Input sent this session, and when: ``(session ms at the chunk's
        #: end, monotonic)``. Puts the person's last word on the clock.
        self._in_samples = 0
        self._sent_at: deque[tuple[int, float]] = deque(maxlen=SENT_CHUNKS)
        self._user_ends: deque[int] = deque(maxlen=TIMED_PIECES)
        #: The turn being timed: its audio's session ms, when it arrived and
        #: when it is heard; the player's gaps and the input stalls before it.
        self._timing: tuple[int, float, float, int, int] | None = None
        self._last_input_at: float | None = None
        self._input_stalls = 0
        self._health_since = time.monotonic()
        self._health_counts = (0, 0, 0)

    # ------------------------------------------------------------------
    # Any thread
    # ------------------------------------------------------------------

    def start(self) -> None:
        ready = threading.Event()

        def run() -> None:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._started, self._closed, self._wake = asyncio.Event(), asyncio.Event(), asyncio.Event()
            self._main = self._loop.create_task(self._run())
            ready.set()
            try:
                self._loop.run_until_complete(self._main)
            except asyncio.CancelledError:
                pass
            finally:
                # The session can end while _shutdown still has the socket to close.
                left = asyncio.all_tasks(self._loop)
                if left:
                    self._loop.run_until_complete(asyncio.gather(*left, return_exceptions=True))
                self._loop.close()

        self._thread = threading.Thread(target=run, name="voice-live", daemon=True)
        self._thread.start()
        ready.wait()

    def close(self, timeout: float = 5.0) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        # Joined rather than awaited: the loop stops with the session, before
        # it could resolve a future handed back to this thread.
        asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)
        self._thread.join(timeout)

    def feed(self, pcm: bytes) -> None:
        """Microphone audio, mono PCM16 at ``audio_rate``; the backend calls it continuously."""
        self._call(self._on_input, pcm)

    def say(self, text: str) -> None:
        self._call(self._send, {"type": "session.commentary.append", "content": text, "delegation_id": None})

    def answer(self, delegation_id: str | None, text: str, spoken: bool = True) -> None:
        self._call(self._answer, delegation_id, text, spoken)

    def context(self, text: str) -> None:
        self._call(self._send, {"type": "session.thinking.append", "content": text, "delegation_id": None})

    def mute(self, muted: bool) -> None:
        self._call(self._mute, muted)

    def stop_speaking(self) -> None:
        self._call(self._stop_speaking)

    def _call(self, fn, *args) -> None:
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(fn, *args)

    # ------------------------------------------------------------------
    # The session's thread
    # ------------------------------------------------------------------

    async def _run(self) -> None:
        ticker = asyncio.ensure_future(self._tick_forever())
        delay = self.live.reconnect_s
        try:
            while not self._closing:
                try:
                    async with self.connect(self.live.url, self.api_key) as ws:
                        self._ws = ws
                        await self._converse(ws)
                    delay = self.live.reconnect_s
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - a dropped session is retried, never fatal
                    logger.warning("Voice live session failed: %s", exc)
                finally:
                    self._ws = None
                    self._started.clear()
                if self._closing:
                    break
                logger.info("Voice live session reconnecting in %.0f s", delay)
                await asyncio.sleep(delay)
                delay = min(delay * 2, self.live.max_reconnect_s)
        finally:
            ticker.cancel()

    async def _converse(self, ws) -> None:
        # Each session's timeline starts at zero.
        self._closed.clear()
        self._out_samples = 0
        self._heard_until_ms = 0
        self._heard.clear()
        self._answered_ms = 0
        self._in_samples = 0
        self._sent_at.clear()
        self._user_ends.clear()
        self._timing = None
        self._delegations.clear()
        self._waiting.clear()
        self._piece_ms.clear()
        await ws.send(json.dumps(self._start_event()))
        sender = asyncio.ensure_future(self._send_forever(ws))
        try:
            async for raw in ws:
                event = json.loads(raw)
                self._handle(event)
                if event.get("type") == "session.closed":
                    self._closed.set()
                    logger.info("Voice live session closed: %s", event.get("reason"))
                    return
        finally:
            sender.cancel()

    async def _send_forever(self, ws) -> None:
        await self._started.wait()
        while True:
            while self._outbox:
                await ws.send(json.dumps(self._outbox.popleft()))
            self._wake.clear()
            await self._wake.wait()

    async def _shutdown(self) -> None:
        self._closing = True
        ws = self._ws
        if ws is None:
            self._main.cancel()
            return
        if self._started.is_set():
            await ws.send(json.dumps({"type": "session.close"}))
            try:
                await asyncio.wait_for(self._closed.wait(), 3.0)
            except asyncio.TimeoutError:
                logger.warning("Voice live session: no session.closed after closing")
        await ws.close()

    async def _tick_forever(self) -> None:
        while True:
            self._tick(time.monotonic())
            await asyncio.sleep(TICK_S)

    def _start_event(self) -> dict:
        delegation: dict = {"type": "client"}
        if self.live.acknowledgement_delay_ms is not None:
            delegation["acknowledgement_delay_ms"] = self.live.acknowledgement_delay_ms
        session: dict = {
            "model": self.live.model,
            "instructions": self.live.instructions,
            "audio": {
                "format": {"type": "audio/pcm", "rate": self.live.audio_rate},
                "output": {"voice": self.live.voice},
            },
            "delegation": delegation,
        }
        gestures = self.live.gestures
        questions: dict[str, list[dict]] = {SPEAKING_TRIGGER: [], LISTENING_TRIGGER: []}
        for event_type, trigger in ((SPEAKING_TRIGGER, gestures.speaking), (LISTENING_TRIGGER, gestures.listening)):
            if trigger is not None and trigger.choices:
                questions[event_type].append(_question("gesture", trigger, "No gesture."))
        commands = self.live.commands
        if commands.choices:
            questions[LISTENING_TRIGGER].append(_question("command", commands, "Not asking for any of these."))
        triggers = [
            {"type": "decisions", "event_type": event_type, "decisions": {"questions": asked}}
            for event_type, asked in questions.items()
            if asked
        ]
        if triggers:
            session["triggers"] = triggers
        if self._turns:
            session["input"] = [_history_item(role, text.strip()) for role, text in self._turns if text.strip()]
        return {"type": "session.start", "event_id": f"start_{next(self._ids)}", "session": session}

    def _send(self, event: dict) -> None:
        if "content" in event:
            event["content"] = event["content"][:MAX_CONTENT_CHARS]
        event.setdefault("event_id", f"client_{next(self._ids)}")
        self._outbox.append(event)
        self._wake.set()

    def _on_input(self, pcm: bytes) -> None:
        now = time.monotonic()
        if self._last_input_at is not None and now - self._last_input_at > INPUT_STALL_S:
            self._input_stalls += 1
        self._last_input_at = now
        if not self._started.is_set():
            return
        pcm = self._pending_byte + pcm
        whole = len(pcm) & ~1
        self._pending_byte = pcm[whole:]
        if not whole:
            return
        pcm = pcm[:whole]
        if self.live.duplex == "half" and self._robot_audible(now):
            pcm = bytes(whole)
        self._outbox.append({"type": "session.input_audio.append", "audio": base64.b64encode(pcm).decode("ascii")})
        self._wake.set()
        self._in_samples += whole // 2
        self._sent_at.append((self._in_samples * 1000 // self.live.audio_rate, now))

    def _robot_audible(self, now: float) -> bool:
        return self._voiced_from is not None or now < self._voiced_until + self.cfg.echo_holdoff_s

    def _answer(self, delegation_id: str | None, text: str, spoken: bool) -> None:
        if delegation_id not in self._delegations:
            delegation_id = None
        kind = "session.commentary.append" if spoken else "session.thinking.append"
        self._send({"type": kind, "content": text, "delegation_id": delegation_id})

    def _mute(self, muted: bool) -> None:
        self.muted = muted
        if self._started.is_set():
            self._send({"type": "session.input_audio.mute" if muted else "session.input_audio.unmute"})

    def _stop_speaking(self) -> None:
        self.player.clear()
        if self._voiced_from is None:
            return
        self._dropping_turn = True
        if self.speaking:
            self._interrupted = True
            self._voiced_until = time.monotonic() - SPEAKING_HANGOVER_S
        else:
            self._voiced_from = None

    # ------------------------------------------------------------------
    # Server events
    # ------------------------------------------------------------------

    def _handle(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "session.output_audio.delta":
            self._on_output(base64.b64decode(event["delta"]))
        elif kind == "session.output_transcript.delta":
            self._on_transcript("assistant", event)
        elif kind == "session.input_transcript.delta":
            self._on_transcript("user", event)
        elif kind == "decision.event":
            self._on_decision(event)
        elif kind == "session.delegation.created":
            delegation_id = event["delegation"]["id"]
            self._delegations.add(delegation_id)
            self._waiting.append((delegation_id, int(event.get("offset_ms", 0)), time.monotonic()))
        elif kind == "session.started":
            logger.info("Voice live session started (%s, voice %s)", self.live.model, self.live.voice)
            self._started.set()
            if self.muted:
                self._send({"type": "session.input_audio.mute"})
        elif kind == "error":
            error = event.get("error") or {}
            logger.warning("Voice live session error: %s", error.get("message") or error)

    def _on_output(self, pcm: bytes) -> None:
        samples = np.frombuffer(pcm, dtype="<i2")
        now = time.monotonic()
        voiced = bool(samples.size) and int(np.abs(samples.astype(np.int32)).max()) > VOICED_PEAK
        if self._dropping_turn:
            if voiced:
                pcm = bytes(len(pcm))
                voiced = False
            else:
                self._dropping_turn = False
        heard_at = now + self.player.buffered_s
        heard_at += self.player.write(pcm, silent=not voiced)
        duration = samples.size / self.live.audio_rate
        from_ms = self._out_samples * 1000 // self.live.audio_rate
        self._out_samples += samples.size
        self._out_heard_at = heard_at + duration
        if voiced:
            if self._voiced_from is None:
                self._voiced_from = heard_at
                self._voiced_from_ms = from_ms
                self._timing = (from_ms, now, heard_at, self.player.gaps, self._input_stalls)
            self._voiced_until = heard_at + duration
            self._voiced_until_ms = self._out_samples * 1000 // self.live.audio_rate

    def heard_at(self, session_ms: int) -> float:
        """When the output sample at ``session_ms`` is (or was) heard, on ``time.monotonic()``."""
        received_ms = self._out_samples * 1000 / self.live.audio_rate
        return self._out_heard_at - (received_ms - session_ms) / 1000

    def _on_transcript(self, role: str, event: dict) -> None:
        text = event.get("delta") or ""
        if self._turns and self._turns[-1][0] == role:
            self._turns[-1][1] += text
        else:
            self._turns.append([role, text])
        if role == "user":
            self._user_pieces.append(event.get("event_id"))
            self._match_phrases(self._turns[-1])
            end_ms = int(event.get("end_ms", 0))
            self._heard.append((end_ms, text))
            if text.strip():
                self._user_ends.append(end_ms)
            self._heard_until_ms = max(self._heard_until_ms, end_ms)
            # Transcripts lag their audio by most of a second: words said just
            # before the robot began arrive while it talks.
            talked_over = int(event.get("start_ms", 0)) >= self._voiced_from_ms
            if self.speaking and text.strip() and talked_over:
                self._heard_over += text
                if self.live.duplex == "full":
                    self._interrupted = True
        else:
            self._said = (self._said + text)[-SAID_CHARS:]
            self._turn_text += text
            self._piece_ms[event["event_id"]] = int(event["start_ms"])
            while len(self._piece_ms) > TIMED_PIECES:
                self._piece_ms.popitem(last=False)

    def _on_decision(self, event: dict) -> None:
        if event.get("trigger_id") is None:
            return
        decision = (event.get("event") or {}).get("decision") or {}
        answers = {answer.get("name"): answer.get("choice") for answer in decision.get("answers", [])}
        now = time.monotonic()
        self._on_command_answer(answers.get("command"), event.get("source_event_id"), now)
        choice = answers.get("gesture")
        if not choice or choice == "none":
            return
        speaking = event.get("source_event_type") == SPEAKING_TRIGGER
        plays_at = now
        if speaking:
            start_ms = self._piece_ms.get(event.get("source_event_id"))
            if start_ms is not None:
                plays_at = self.heard_at(start_ms)
            if self._dropping_turn or plays_at < now - self.live.gestures.max_late_s:
                return
        during = "speaking" if speaking else "listening"
        self.emit(VoiceEvent.GESTURE, **{"gesture": choice, "while": during, "plays_at": plays_at})

    def _match_phrases(self, turn: list[str]) -> None:
        """Emit a command whose phrase the person's turn so far contains.

        An urgent one for each time it is said, any other once a turn.
        """
        commands = self.live.commands
        if turn is not self._urgent_turn:
            self._urgent_turn = turn
            self._urgent_said = {}
            self._overtaken_chars = 0
            self._urgent_answer = None
        heard = f" {_fold(turn[1])} "
        for command in commands.urgent:
            said = sum(heard.count(f" {_fold(phrase)} ") for phrase in commands.phrases.get(command, []))
            again = said > self._urgent_said.get(command, 0)
            # Kept even when it drops: a word cut across pieces ("frena", "da") matches only for a while.
            self._urgent_said[command] = said
            if again:
                self._on_urgent(command, time.monotonic())
                return
        if turn is self._phrase_turn:
            return
        heard = f" {_fold(turn[1][self._overtaken_chars :])} "
        for command, phrases in commands.phrases.items():
            if command not in commands.urgent and any(f" {_fold(phrase)} " in heard for phrase in phrases):
                self._phrase_turn = turn
                self._on_command(command, time.monotonic())
                return

    def _on_command_answer(self, command: str | None, piece: str | None, now: float) -> None:
        """The decision model's answer about one transcript piece."""
        if command in self.live.commands.urgent:
            # Every piece of one request is answered; another answer in between makes it a new one.
            if command != self._urgent_answer:
                self._on_urgent(command, now)
            return
        if piece in self._overtaken_pieces:
            return
        self._urgent_answer = None
        self._on_command(command, now)

    def _on_urgent(self, command: str, now: float) -> None:
        self._urgent_answer = command
        self._overtaken_pieces = frozenset(self._user_pieces)
        if self._urgent_turn is not None:
            self._overtaken_chars = len(self._urgent_turn[1])
        self._commanded_at.pop(command, None)
        self._on_command(command, now)

    def _on_command(self, command: str | None, now: float) -> None:
        commands = self.live.commands
        # Off the wire: the model may answer with a name it was not offered.
        if command == "none" or (command not in commands.choices and command not in commands.phrases):
            return
        last = self._commanded_at.get(command)
        if last is not None and now - last < commands.repeat_after_s:
            return
        self._commanded_at[command] = now
        heard = next((text for role, text in reversed(self._turns) if role == "user"), "").strip()
        logger.info("Voice command %s, heard %r", command, heard)
        self.emit(VoiceEvent.COMMAND, command=command, heard=heard)

    def _log_timing(self) -> None:
        """How long the person waited for the turn that just ended, and where the time went."""
        if self._timing is None:
            return
        from_ms, received_at, heard_at, gaps, stalls = self._timing
        self._timing = None
        gaps = self.player.gaps - gaps
        stalls = self._input_stalls - stalls
        health = f"{gaps} playback gaps, {stalls} microphone stalls"
        ends = [ms for ms in self._user_ends if from_ms - REPLY_WINDOW_MS <= ms <= from_ms]
        stopped_at = next((at for ms, at in self._sent_at if ends and ms >= max(ends)), None)
        if stopped_at is None:
            logger.info("Voice turn, not a reply: %s", health)
            return
        model_s = (from_ms - max(ends)) / 1000
        logger.info(
            "Voice reply heard %.2f s after the person stopped: the model waited %.2f s, its audio "
            "arrived %.2f s later, the player held it %.2f s; %s",
            heard_at - stopped_at,
            model_s,
            received_at - stopped_at - model_s,
            heard_at - received_at,
            health,
        )

    def _tick(self, now: float) -> None:
        if self._voiced_from is not None and not self.speaking and now >= self._voiced_from:
            self.speaking = True
            self.emit(VoiceEvent.SPEAKING_STARTED, text="")
        if self.speaking and now > self._voiced_until + SPEAKING_HANGOVER_S:
            self.speaking = False
            self._voiced_from = None
            self.emit(VoiceEvent.SPEAKING_ENDED, text=self._turn_text.strip(), interrupted=self._interrupted)
            self._log_timing()
            logger.info(
                "Voice turn ended after %r; heard over it: %r",
                self._turn_text.strip()[-80:],
                self._heard_over.strip(),
            )
            self._turn_text = ""
            self._heard_over = ""
            self._interrupted = False
            self._answered_ms = max(self._answered_ms, self._voiced_until_ms - ANSWERED_MS)
        if now - self._health_since >= HEALTH_S:
            broken = (self.player.gaps - self._health_counts[0], self._input_stalls - self._health_counts[1])
            heard_s = (self._in_samples - self._health_counts[2]) / self.live.audio_rate
            if any(broken):
                logger.warning(
                    "Voice audio broke up %d times on the speaker and %d on the microphone in the last %.0f s, "
                    "which sent %.1f s of sound: the network or this process was too slow to keep it flowing",
                    *broken,
                    now - self._health_since,
                    heard_s,
                )
            self._health_since = now
            self._health_counts = (self.player.gaps, self._input_stalls, self._in_samples)
        for waiting in list(self._waiting):
            delegation_id, offset_ms, received_at = waiting
            if self._heard_until_ms >= offset_ms or now - received_at >= DELEGATION_WAIT_S:
                self._waiting.remove(waiting)
                heard = "".join(text for end_ms, text in self._heard if end_ms > self._answered_ms)
                logger.info("Voice delegates: %s", heard.strip())
                self.emit(
                    VoiceEvent.DELEGATION_REQUESTED,
                    delegation_id=delegation_id,
                    heard=heard.strip(),
                    said=self._said.strip(),
                )
                self._heard.clear()

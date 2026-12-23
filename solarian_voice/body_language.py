"""Reflexive body language: the gestures the voice chooses, in time with its words."""

from __future__ import annotations

import logging
import math
import random
import time
from collections import deque
from typing import Any, Mapping

from solarian.core.action import Action, ActionType
from solarian.core.execution import ExecutionMode, ExecutionPlace
from solarian.core.skill import Skill
from solarian_move import GestureSkill
from solarian_move.keyframes import KeyframePlayer

from solarian_voice.event import VoiceEvent

logger = logging.getLogger(__name__)

#: Seconds of odometry the walking check looks back over.
_WALKING_WINDOW_S = 0.5


class BodyLanguageSkill(Skill):
    """Play each ``GESTURE`` the voice module emits on whichever of its modules is free.

    It claims no module (``params`` holds no writer key), so it preempts
    nothing and nothing has to stop it: before each keyframe it leaves out
    the modules another skill holds (:attr:`held_modules`), and the arms
    while the base walks. A module another skill lets go of while the robot
    talks, or up to its ``gap_s`` before it starts, stays where it was put
    until the robot has been quiet for ``gap_s``: a pose that goes with a
    sentence lasts the sentence.

    Runs on the robot, beside the voice module, so a gesture's ``plays_at``
    is on this process's clock and its keyframes go straight to the module
    queues.

    The keyframes are :class:`GestureSkill`'s, from ``conf/skills/gesture.yaml``.
    ``conf/skills/body_language.yaml`` says which modules each gesture plays
    on, how long before its words it starts (``lead_s``: the time from
    sending a keyframe to the pose being seen), and how long a module rests
    between gestures, since the voice suggests one on nearly every word.

    A gesture may list ``variants``, gestures in ``gesture.yaml`` of which
    one is played at random, never the same one twice in a row when there is
    a choice. A variant moves only the gesture's modules its keyframes name,
    so ``explain_both`` takes both arms; ``{gesture: explain, modules:
    [right_arm]}`` narrows them further and leaves the left arm free. ``while_speaking`` lists
    modules that, while the robot talks and nothing else moves them, play
    one of its small gestures every ``interval_s``; a chosen gesture takes
    such a module at once, and these gestures leave no rest behind them.
    """

    execution_place = ExecutionPlace.ROBOT
    execution_mode = ExecutionMode.THREAD
    config_name = "body_language"
    config_filename = "body_language.yaml"
    ends_by_itself = False
    description = (
        "Reflexive body language: nods, head movements and hand movements in time with what the "
        "robot says and hears. Runs in the background and leaves alone whatever another action "
        "moves; stop it only to keep the robot completely still."
    )

    @classmethod
    def tool_spec(cls, params: Mapping[str, Any]) -> dict[str, Any]:
        spec = super().tool_spec(params)
        spec["parameters"] = {"type": "object", "properties": {}}
        return spec

    def setup(self):
        cfg = self.load_config()
        self.frequency = float(cfg["frequency"])
        self._gestures: dict[str, dict] = cfg.get("gestures") or {}
        gap_s = cfg["gap_s"]
        #: Seconds each module rests between gestures; a module a mapping leaves out does not rest.
        self._gap_s: Mapping[str, float] | float = (
            {module: float(s) for module, s in gap_s.items()} if isinstance(gap_s, Mapping) else float(gap_s)
        )
        self._max_late_s = float(cfg["max_late_s"])
        self._still_while_walking = set(cfg.get("still_while_walking") or ())
        self._walking_speed = float(cfg["walking_speed"])
        self._walking_turn_speed = float(cfg["walking_turn_speed"])
        self._walking_hold_s = float(cfg["walking_hold_s"])
        gesture_cfg = GestureSkill.load_config()
        self._keyframes: dict[str, list] = {}
        self._speeds: dict[str, float | None] = {}
        for name, entry in (gesture_cfg.get("gestures") or {}).items():
            self._keyframes[name] = entry["keyframes"]
            self._speeds[name] = entry.get("speed", gesture_cfg.get("speed"))
        self._streamed = gesture_cfg.get("streamed") or ()
        self._follow_through_s = gesture_cfg.get("follow_through_s") or {}
        idle = cfg["while_speaking"]
        self._idle_modules = list(idle.get("modules") or ())
        self._idle_gestures = [name for name in idle.get("gestures") or () if name in self._keyframes]
        interval_s = idle["interval_s"]
        #: Seconds between one module's talking gestures (a random value between the two), by module.
        self._idle_interval: dict[str, tuple[float, float]] = {
            module: tuple(float(s) for s in (interval_s[module] if isinstance(interval_s, Mapping) else interval_s))
            for module in self._idle_modules
        }
        self._random = random.Random()
        #: Chosen gestures not yet started: their event data.
        self._pending: list[dict] = []
        #: The chosen gestures playing, each with the choice it plays.
        self._playing: dict[KeyframePlayer, str] = {}
        #: The ``while_speaking`` gestures playing; a chosen gesture takes their modules.
        self._idle: list[KeyframePlayer] = []
        #: When each ``while_speaking`` module starts its next gesture.
        self._idle_at: dict[str, float] = {}
        #: The variant last played, by gesture, and the idle gesture, by module.
        self._last: dict[str, str] = {}
        #: When each module may start its next gesture.
        self._rest_until: dict[str, float] = {}
        self._poses: deque[tuple[float, tuple[float, float, float]]] = deque()
        self._walked_at = -math.inf
        self._speaking = False
        #: Modules another skill held at the last step.
        self._was_held: set[str] = set()
        #: Modules another skill let go of. If the robot speaks before their
        #: rest is over, they stay put until it has been quiet for ``gap_s``.
        self._kept: set[str] = set()

    def control_step(self, dt):
        now = time.monotonic()
        walking = self._walking(now)
        voice = self.params["voice"]
        for event in self.events:
            if event.source != voice:
                continue
            if int(event.type) == VoiceEvent.GESTURE:
                self._pending.append(dict(event.data))
            elif int(event.type) == VoiceEvent.SPEAKING_STARTED:
                self._speaking = True
                # Speech within the rest goes with the pose, or is the same speech going on.
                for module in list(self._kept):
                    if now < self._rest_until.get(module, -math.inf):
                        self._rest_until[module] = math.inf
                    else:
                        self._kept.discard(module)
            elif int(event.type) == VoiceEvent.SPEAKING_ENDED:
                self._speaking = False
                self._idle_at.clear()
                for module in self._kept:
                    self._rest_until[module] = now + self._gap(module)
                # Not on a plain end: a pause in the speaker's audio ends speaking
                # too, and the gestures still to come go with the words after it.
                if event.data.get("interrupted"):
                    self._pending = [g for g in self._pending if g.get("while") != "speaking"]

        for module in self._was_held - self.held_modules:
            self._kept.add(module)
            self._rest_until[module] = math.inf if self._speaking else now + self._gap(module)
        self._was_held = set(self.held_modules)

        for gesture in sorted(self._pending, key=lambda g: float(g["plays_at"])):
            plays_at = float(gesture["plays_at"])
            spec = self._gestures.get(gesture["gesture"]) or {}
            if now < plays_at - float(spec.get("lead_s", 0.0)):
                continue
            self._pending.remove(gesture)
            if now > plays_at + self._max_late_s:
                logger.info("Body language: %s dropped, %.2f s after its words", gesture["gesture"], now - plays_at)
                continue
            logger.info("Body language: %s, %+.2f s from its words", gesture["gesture"], now - plays_at)
            self._start(gesture["gesture"], spec, now, walking)

        if self._speaking:
            self._start_idle(now, walking)

        moves: dict[str, dict] = {}
        for player in list(self._idle):
            for module in list(player.modules):
                if module in self.held_modules or (walking and module in self._still_while_walking):
                    player.release(module)
            moves.update(player.step(now))
            if player.finished(now) or not player.modules:
                self._idle.remove(player)
        for player in list(self._playing):
            for module in list(player.modules):
                if module in self.held_modules or (walking and module in self._still_while_walking):
                    logger.debug("Body language: %s left %s", "held" if module in self.held_modules else "walking", module)
                    player.release(module)
                    self._rest_until[module] = now + self._gap(module)
            moves.update(player.step(now))
            if player.finished(now) or not player.modules:
                del self._playing[player]
                for module in player.modules:
                    self._rest_until[module] = now + self._gap(module)
        if not moves:
            return None
        return Action(action_type=ActionType.MODULE_ACTION, data=moves)

    def _start(self, choice: str, spec: Mapping[str, Any], now: float, walking: bool) -> None:
        """Play a variant of ``choice`` on its free modules, preferring one that has them all."""
        # The customer's goodbye and the robot's own each choose a wave; one is enough.
        if choice in self._playing.values():
            return
        wanted = set(spec.get("modules") or ())
        #: By label (a variant's gesture and modules): its gesture and free modules.
        options: dict[str, tuple[str, list[str]]] = {}
        whole: list[str] = []
        for variant in spec.get("variants") or [choice]:
            if isinstance(variant, Mapping):
                name, allowed = variant["gesture"], wanted.intersection(variant["modules"])
            else:
                name, allowed = variant, wanted
            keyframes = self._keyframes.get(name)
            if not keyframes:
                continue
            named = allowed.intersection(module for frame in keyframes for module in frame)
            free = [module for module in sorted(named) if self._free(module, now, walking)]
            if free:
                label = f"{name} on {', '.join(sorted(named))}"
                options[label] = (name, free)
                if len(free) == len(named):
                    whole.append(label)
        label = self._pick(choice, whole or list(options))
        if label is None:
            return
        name, modules = options[label]
        logger.debug("Body language: %s as %s on %s", choice, name, modules)
        for player in self._idle:
            for module in modules:
                player.release(module)
        self._playing[self._player(name, modules, now)] = choice
        for module in modules:
            self._rest_until[module] = math.inf
            self._idle_at.pop(module, None)

    def _start_idle(self, now: float, walking: bool) -> None:
        """Start a ``while_speaking`` gesture on each of its modules whose time has come."""
        for module in self._idle_modules:
            if any(module in player.modules for player in self._idle) or not self._free(module, now, walking):
                continue
            at = self._idle_at.setdefault(module, now + self._random.uniform(*self._idle_interval[module]))
            if now < at:
                continue
            del self._idle_at[module]
            names = [name for name in self._idle_gestures if any(module in frame for frame in self._keyframes[name])]
            name = self._pick(module, names)
            if name is not None:
                self._idle.append(self._player(name, [module], now))

    def _player(self, name: str, modules: list[str], now: float) -> KeyframePlayer:
        return KeyframePlayer(
            self._keyframes[name], modules, self._speeds[name], now,
            streamed=self._streamed, follow_through_s=self._follow_through_s, observations=self.observations,
        )

    def _pick(self, key: str, names: list[str]) -> str | None:
        """One of ``names`` at random, not the one last played for ``key`` when there is a choice."""
        fresh = [name for name in names if name != self._last.get(key)] or names
        if not fresh:
            return None
        name = self._random.choice(fresh)
        self._last[key] = name
        return name

    def _gap(self, module: str) -> float:
        if isinstance(self._gap_s, Mapping):
            return self._gap_s.get(module, 0.0)
        return self._gap_s

    def _free(self, module: str, now: float, walking: bool) -> bool:
        return (
            module in self.action_queues
            and module not in self.held_modules
            and not (walking and module in self._still_while_walking)
            and now >= self._rest_until.get(module, -math.inf)
        )

    def _walking(self, now: float) -> bool:
        """Whether the base moved over the last half second, or stopped too recently to tell."""
        buffer = self.observations.get(self.params.get("odometry"))
        obs = None if buffer is None else buffer.latest()
        if obs is not None:
            try:
                pose = tuple(float(obs[axis].value) for axis in ("x", "y", "yaw"))
            except (KeyError, AttributeError, TypeError, ValueError):
                pose = None
            if pose is not None:
                self._poses.append((now, pose))
                while self._poses and now - self._poses[0][0] > _WALKING_WINDOW_S:
                    self._poses.popleft()
                (t0, (x0, y0, yaw0)), (t1, (x1, y1, yaw1)) = self._poses[0], self._poses[-1]
                if t1 - t0 >= _WALKING_WINDOW_S / 2:
                    speed = math.hypot(x1 - x0, y1 - y0) / (t1 - t0)
                    turn = abs(math.remainder(yaw1 - yaw0, math.tau)) / (t1 - t0)
                    if speed > self._walking_speed or turn > self._walking_turn_speed:
                        self._walked_at = now
        return now - self._walked_at < self._walking_hold_s

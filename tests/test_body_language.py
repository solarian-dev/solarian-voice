from types import SimpleNamespace

import pytest
from solarian.core.action import ActionType
from solarian.core.event import Event
from solarian_voice import VoiceEvent

import solarian_voice.body_language as body_language_module
from solarian_voice import BodyLanguageSkill

GESTURES = """
speed: 2.0
gestures:
  nod:
    keyframes:
      - {duration_s: 0.4, head: {pitch: 30.0}}
      - {duration_s: 0.4, head: {pitch: 0.0}}
  explain:
    keyframes:
      - {duration_s: 1.0, right_arm: {elbow: -10.0}, left_arm: {elbow: -10.0}}
      - {duration_s: 1.0, right_arm: {elbow: 70.0}, left_arm: {elbow: 70.0}}
"""

BODY_LANGUAGE = """
gestures:
  nod: {modules: [head], lead_s: 0.2}
  explain: {modules: [right_arm, left_arm], lead_s: 0.5}
"""


class Clock:
    def __init__(self):
        self.t = 100.0

    def monotonic(self):
        return self.t


class Base:
    def __init__(self):
        self.pose = [0.0, 0.0, 0.0]

    def latest(self):
        return {axis: SimpleNamespace(value=v) for axis, v in zip(("x", "y", "yaw"), self.pose)}


@pytest.fixture
def clock(bundled_skill_config, monkeypatch):
    (bundled_skill_config / "gesture.yaml").write_text(GESTURES, encoding="utf-8")
    (bundled_skill_config / "body_language.yaml").write_text(BODY_LANGUAGE, encoding="utf-8")
    clock = Clock()
    monkeypatch.setattr(body_language_module, "time", clock)
    return clock


@pytest.fixture
def skill(clock):
    return build()


def build():
    base = Base()
    skill = BodyLanguageSkill(
        params={"voice": "voice", "odometry": "base"},
        observations={"base": base},
        action_queues={"head": object(), "right_arm": object(), "left_arm": object()},
    )
    skill.base = base
    skill.setup()
    return skill


def gesture(name, plays_at, during="speaking", source="voice"):
    return Event(type=VoiceEvent.GESTURE, source=source, data={"gesture": name, "while": during, "plays_at": plays_at})


def step(skill, clock, seconds=0.0, events=()):
    clock.t += seconds
    skill.events = list(events)
    action = skill.control_step(0.02)
    return {} if action is None else dict(action.data)


def wait(skill, clock, seconds):
    for _ in range(round(seconds / 0.1)):
        step(skill, clock, 0.1)


def test_it_claims_no_module_so_it_preempts_nothing(skill):
    assert skill.commanded_module_names() == set()
    assert BodyLanguageSkill.execution_place.value == "robot"
    assert BodyLanguageSkill.tool_spec({"voice": "voice"})["parameters"] == {"type": "object", "properties": {}}


def test_a_gesture_starts_its_lead_before_its_words(skill, clock):
    assert step(skill, clock, events=[gesture("nod", clock.t + 1.0)]) == {}
    assert step(skill, clock, 0.75) == {}

    moves = step(skill, clock, 0.05)

    assert set(moves) == {"head"}
    assert moves["head"]["data"] == {"pitch": {"value": 30.0}}
    assert moves["head"]["params"] == {"speed": 2.0}
    assert step(skill, clock, 0.2) == {}
    assert step(skill, clock, 0.2)["head"]["data"] == {"pitch": {"value": 0.0}}


def test_a_gesture_past_its_moment_is_dropped(skill, clock):
    assert step(skill, clock, events=[gesture("nod", clock.t - 1.5)]) == {}
    assert step(skill, clock, 1.0) == {}


def test_unknown_and_other_sources_gestures_are_ignored(skill, clock):
    events = [gesture("shrug", clock.t), gesture("nod", clock.t, source="other_voice")]
    assert step(skill, clock, events=events) == {}


def test_a_held_module_is_left_to_its_holder(skill, clock):
    skill.held_modules = {"right_arm"}

    moves = step(skill, clock, events=[gesture("explain", clock.t + 0.5)])

    assert set(moves) == {"left_arm"}


def test_a_module_taken_mid_gesture_is_released(skill, clock):
    assert set(step(skill, clock, events=[gesture("explain", clock.t + 0.5)])) == {"right_arm", "left_arm"}

    skill.held_modules = {"left_arm"}

    assert set(step(skill, clock, 1.0)) == {"right_arm"}


def speaking(started):
    kind = VoiceEvent.SPEAKING_STARTED if started else VoiceEvent.SPEAKING_ENDED
    return Event(type=kind, source="voice", data={"text": "", "interrupted": False})


def test_a_pose_lasts_until_the_robot_has_said_its_words(skill, clock):
    skill.held_modules = {"right_arm"}
    step(skill, clock)
    skill.held_modules = set()
    step(skill, clock, 0.1)

    step(skill, clock, 0.5, events=[speaking(True)])
    step(skill, clock, 3.0)
    assert set(step(skill, clock, events=[gesture("explain", clock.t + 0.5)])) == {"left_arm"}

    step(skill, clock, 0.1, events=[speaking(False)])
    step(skill, clock, 1.0, events=[speaking(True)])
    step(skill, clock, 2.5)
    assert "right_arm" not in step(skill, clock, events=[gesture("explain", clock.t + 0.5)]), "a pause is not the end"

    step(skill, clock, 0.1, events=[speaking(False)])
    step(skill, clock, 2.5, events=[speaking(True)])
    step(skill, clock, 1.0)
    assert "right_arm" in step(skill, clock, events=[gesture("explain", clock.t + 0.5)])


def test_a_pose_long_before_the_words_only_rests(skill, clock):
    skill.held_modules = {"right_arm", "left_arm"}
    step(skill, clock)
    skill.held_modules = set()
    step(skill, clock, 0.1)

    step(skill, clock, 2.5, events=[speaking(True)])
    step(skill, clock, 0.5)
    assert set(step(skill, clock, events=[gesture("explain", clock.t + 0.5)])) == {"right_arm", "left_arm"}


def test_the_arms_keep_still_while_the_base_walks(skill, clock):
    for _ in range(30):
        skill.base.pose[0] += 0.004
        step(skill, clock, 0.02)

    moves = step(skill, clock, events=[gesture("explain", clock.t + 0.5), gesture("nod", clock.t + 0.2)])

    assert set(moves) == {"head"}


def test_walking_counts_a_moment_after_the_base_stops(skill, clock):
    for _ in range(30):
        skill.base.pose[2] += 0.02
        step(skill, clock, 0.02)
    for _ in range(25):
        step(skill, clock, 0.02)
    assert step(skill, clock, events=[gesture("explain", clock.t + 0.5)]) == {}

    for _ in range(50):
        step(skill, clock, 0.02)
    assert set(step(skill, clock, events=[gesture("explain", clock.t + 0.5)])) == {"right_arm", "left_arm"}


def test_a_module_rests_between_gestures(skill, clock):
    assert step(skill, clock, events=[gesture("nod", clock.t + 0.2)])
    assert step(skill, clock, 0.4)
    step(skill, clock, 0.4)

    assert step(skill, clock, 0.5, events=[gesture("nod", clock.t + 0.7)]) == {}, "the head is resting"
    assert step(skill, clock, 1.6, events=[gesture("nod", clock.t + 1.6)])


def test_a_new_gesture_waits_for_the_one_playing(skill, clock):
    assert step(skill, clock, events=[gesture("nod", clock.t + 0.2)])

    assert step(skill, clock, 0.1, events=[gesture("nod", clock.t + 0.3)]) == {}


def test_an_interruption_drops_the_gestures_for_words_not_said(skill, clock):
    cut = Event(type=VoiceEvent.SPEAKING_ENDED, source="voice", data={"text": "", "interrupted": True})
    events = [gesture("nod", clock.t + 1.0), gesture("explain", clock.t + 1.0, during="listening"), cut]

    step(skill, clock, events=events)
    moves = step(skill, clock, 0.6)

    assert set(moves) == {"right_arm", "left_arm"}, "a listening gesture is not the robot's words"


def test_a_pause_in_the_speech_keeps_the_gestures_for_the_words_after_it(skill, clock):
    step(skill, clock, events=[speaking(True), gesture("nod", clock.t + 1.0)])

    step(skill, clock, 0.1, events=[speaking(False)])

    assert set(step(skill, clock, 0.9)) == {"head"}


VARIANT_GESTURES = GESTURES + """
  point_right:
    keyframes:
      - {duration_s: 0.5, right_arm: {elbow: 11.0}}
  point_left:
    keyframes:
      - {duration_s: 0.5, left_arm: {elbow: 22.0}}
  point_both:
    keyframes:
      - {duration_s: 0.5, right_arm: {elbow: 33.0}, left_arm: {elbow: 33.0}}
  talk:
    keyframes:
      - {duration_s: 1.0, head: {yaw: 5.0}}
      - {duration_s: 1.0, head: {yaw: 0.0}}
"""


@pytest.fixture
def configure(bundled_skill_config, clock):
    def configure(body_language):
        (bundled_skill_config / "gesture.yaml").write_text(VARIANT_GESTURES, encoding="utf-8")
        (bundled_skill_config / "body_language.yaml").write_text(body_language, encoding="utf-8")
        return build()

    return configure


def test_a_variant_moves_only_its_own_modules_and_never_twice_in_a_row(configure, clock):
    skill = configure("""
gestures:
  point: {modules: [right_arm, left_arm], variants: [point_right, point_left]}
""")
    played = []
    for _ in range(6):
        wait(skill, clock, 3.0)
        moves = step(skill, clock, events=[gesture("point", clock.t)])
        assert len(moves) == 1
        played.append(next(iter(moves)))

    assert all(a != b for a, b in zip(played, played[1:]))


def test_a_variant_with_all_its_modules_free_wins(configure, clock):
    skill = configure("""
gestures:
  point: {modules: [right_arm, left_arm], variants: [point_both, point_left]}
""")
    skill.held_modules = {"right_arm"}

    moves = step(skill, clock, events=[gesture("point", clock.t)])

    assert moves == {"left_arm": moves["left_arm"]}
    assert moves["left_arm"]["data"] == {"elbow": {"value": 22.0}}


def test_a_variant_can_play_a_gesture_on_some_of_its_modules(configure, clock):
    skill = configure("""
gestures:
  explain:
    modules: [right_arm, left_arm]
    variants: [{gesture: explain, modules: [right_arm]}, {gesture: explain, modules: [left_arm]}]
""")
    played = []
    for _ in range(4):
        wait(skill, clock, 5.0)
        moves = step(skill, clock, events=[gesture("explain", clock.t)])
        assert len(moves) == 1
        played.append(next(iter(moves)))

    assert played in (["right_arm", "left_arm"] * 2, ["left_arm", "right_arm"] * 2)


def test_a_gesture_already_playing_is_not_started_on_the_other_arm(configure, clock):
    """The customer's goodbye and the robot's each choose a wave."""
    skill = configure("""
gestures:
  explain:
    modules: [right_arm, left_arm]
    variants: [{gesture: explain, modules: [right_arm]}, {gesture: explain, modules: [left_arm]}]
""")
    first = step(skill, clock, events=[gesture("explain", clock.t, during="listening")])

    again = step(skill, clock, 0.1, events=[gesture("explain", clock.t)])

    assert len(first) == 1
    assert set(again) <= set(first), "the other arm stays still"


def test_each_module_rests_its_own_gap(configure, clock):
    skill = configure("""
gestures:
  nod: {modules: [head]}
  point: {modules: [right_arm], variants: [point_right]}
gap_s: {head: 0.5, right_arm: 2.0}
""")
    step(skill, clock, events=[gesture("nod", clock.t), gesture("point", clock.t)])
    step(skill, clock, 0.4)
    step(skill, clock, 0.4)

    moves = step(skill, clock, 0.6, events=[gesture("nod", clock.t), gesture("point", clock.t)])

    assert set(moves) == {"head"}


IDLE = """
gestures:
  nod: {modules: [head]}
gap_s: 2.0
while_speaking: {modules: [head], gestures: [talk], interval_s: [0.1, 0.1]}
"""


def test_the_head_moves_by_itself_only_while_the_robot_talks(configure, clock):
    skill = configure(IDLE)
    for _ in range(10):
        assert step(skill, clock, 0.1) == {}

    step(skill, clock, events=[speaking(True)])
    assert step(skill, clock, 0.1)["head"]["data"] == {"yaw": {"value": 5.0}}
    assert step(skill, clock, 1.0)["head"]["data"] == {"yaw": {"value": 0.0}}

    step(skill, clock, 0.1, events=[speaking(False)])
    for _ in range(20):
        assert step(skill, clock, 0.1) == {}


def test_a_chosen_gesture_takes_the_head_from_its_talking_motion(configure, clock):
    skill = configure(IDLE)
    step(skill, clock, events=[speaking(True)])
    assert step(skill, clock, 0.1)

    moves = step(skill, clock, 0.2, events=[gesture("nod", clock.t)])
    assert moves["head"]["data"] == {"pitch": {"value": 30.0}}

    assert step(skill, clock, 0.4)["head"]["data"] == {"pitch": {"value": 0.0}}
    assert step(skill, clock, 0.4) == {}, "the talking motion does not come back for its last keyframe"


def test_each_module_waits_its_own_interval_between_talking_motions(configure, clock):
    skill = configure("""
gestures:
  nod: {modules: [head]}
while_speaking: {modules: [head, right_arm], gestures: [talk, point_right], interval_s: {head: [0.1, 0.1], right_arm: [1.5, 1.5]}}
""")
    step(skill, clock, events=[speaking(True)])

    assert set(step(skill, clock, 0.1)) == {"head"}
    assert "right_arm" not in step(skill, clock, 1.0)
    assert "right_arm" in step(skill, clock, 0.5)


def test_a_streamed_arm_follows_a_path_from_where_it_stands(bundled_skill_config, clock):
    (bundled_skill_config / "gesture.yaml").write_text(GESTURES + "streamed: [right_arm, left_arm]\n", encoding="utf-8")
    skill = build()
    skill.observations["right_arm"] = SimpleNamespace(latest=lambda: {"elbow": SimpleNamespace(value=0.0)})

    moves = step(skill, clock, events=[gesture("explain", clock.t + 0.5)])

    assert moves["right_arm"]["action_type"] == ActionType.SERVO_J
    assert moves["left_arm"]["action_type"] == ActionType.MOVE_J
    assert moves["right_arm"]["data"] == {"elbow": {"value": 0.0}}
    assert moves["left_arm"]["data"] == {"elbow": {"value": -10.0}}, "no reading: joint moves"
    assert step(skill, clock, 1.0)["right_arm"]["data"]["elbow"]["value"] == pytest.approx(-10.0)


def test_talking_motion_leaves_no_rest_and_skips_a_held_head(configure, clock):
    skill = configure(IDLE)
    skill.held_modules = {"head"}
    step(skill, clock, events=[speaking(True)])
    assert step(skill, clock, 0.5) == {}

    skill.held_modules = set()
    step(skill, clock, 0.1, events=[speaking(False)])
    step(skill, clock, 2.5, events=[speaking(True)])
    assert step(skill, clock, 0.1)["head"]["data"] == {"yaw": {"value": 5.0}}
    step(skill, clock, 1.0)
    step(skill, clock, 1.0, events=[speaking(False)])

    assert step(skill, clock, events=[gesture("nod", clock.t)])["head"]["data"] == {"pitch": {"value": 30.0}}

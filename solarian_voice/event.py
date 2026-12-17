from solarian.core.event import EventType


class VoiceEvent(EventType):
    """What the voice module emits, with ``data``:

    - ``SPEECH_STARTED``: someone started talking; nothing yet.
    - ``SPEECH_HEARD``: ``text`` they said, ``language``, ``duration_s`` of the audio.
      Chained engine only: a live session answers by itself.
    - ``SPEAKING_STARTED`` / ``SPEAKING_ENDED``: ``text`` the robot says;
      ``interrupted`` on the end, when ``STOP_SPEAKING`` or the person cut it
      short. Live, they follow the audio as it is heard, and the text is only
      known at the end.
    - ``DELEGATION_REQUESTED``: the live session hands over work it cannot do
      by talking. ``delegation_id`` to answer with ``ANSWER``, ``heard`` (what
      the person said since the previous request) and ``said`` (the robot's
      recent words).
    - ``GESTURE``: a body gesture that fits the words. ``gesture``, ``while``
      (``speaking`` or ``listening``) and ``plays_at``, the ``time.monotonic()``
      at which its words are heard. Same-process readers only: another
      machine's clock differs.
    - ``COMMAND``: the person asked for one of ``live.commands``. ``command``
      (its name) and ``heard`` (their words this turn). Once per request,
      however many transcript pieces it spans. Handled on the robot, it works
      with no controller connected.
    """

    SPEECH_STARTED = 170
    SPEECH_HEARD = 171
    SPEAKING_STARTED = 172
    SPEAKING_ENDED = 173
    DELEGATION_REQUESTED = 174
    GESTURE = 175
    COMMAND = 176

from solarian.core.action import ActionType


class VoiceAction(ActionType):
    """What a controller or skill asks the voice module to do, with ``params``:

    - ``SAY``: ``text``, said after whatever is already being said. Live, the
      session says it in its own words.
    - ``STOP_SPEAKING``: stop now and drop what is queued.
    - ``MUTE``: ``muted`` (default ``True``); a muted module hears nothing.
    - ``ANSWER``: live only. ``delegation_id`` from ``DELEGATION_REQUESTED``
      and ``text``, the result; ``spoken`` (default ``True``) has the session
      say it, ``False`` only informs it.
    - ``CONTEXT``: live only. ``text`` the session should know but not say.
    """

    SAY = 170
    STOP_SPEAKING = 171
    MUTE = 172
    ANSWER = 173
    CONTEXT = 174

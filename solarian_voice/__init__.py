"""
solarian-voice

Speech in and out for Solarian robots: hear people, say things, and gesture
in time with the words.
"""

from solarian_voice.action import VoiceAction
from solarian_voice.backends import AudioBackend
from solarian_voice.body_language import BodyLanguageSkill
from solarian_voice.config import VoiceConfig
from solarian_voice.event import VoiceEvent
from solarian_voice.module import VoiceModule
from solarian_voice.speech import SpeechToText, TextToSpeech

__version__ = "0.3.0"

__all__ = [
    "AudioBackend",
    "BodyLanguageSkill",
    "SpeechToText",
    "TextToSpeech",
    "VoiceAction",
    "VoiceConfig",
    "VoiceEvent",
    "VoiceModule",
]

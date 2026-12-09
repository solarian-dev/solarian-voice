"""
solarian-voice

Speech in and out for Solarian robots: hear people, say things.
"""

from solarian_voice.action import VoiceAction
from solarian_voice.backends import AudioBackend
from solarian_voice.config import VoiceConfig
from solarian_voice.event import VoiceEvent
from solarian_voice.module import VoiceModule
from solarian_voice.speech import SpeechToText, TextToSpeech

__version__ = "0.1.0"

__all__ = [
    "AudioBackend",
    "SpeechToText",
    "TextToSpeech",
    "VoiceAction",
    "VoiceConfig",
    "VoiceEvent",
    "VoiceModule",
]

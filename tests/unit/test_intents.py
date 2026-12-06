<<<<<<< Updated upstream
"""Unit tests for deterministic intent routing (:mod:`app.intents`).

Fixed device actions must match on the raw (ITN-normalized) transcript with
zero LLM involvement; conversational utterances containing command words must
fall through to the LLM path.
"""

from __future__ import annotations

import pytest

from app.config import settings
from app.intents import (
    SHUTDOWN_RESPONSE_TEXT,
    SUPPORTED_INTENTS,
    is_youtube_music_stop,
    route_command,
)


def route(text: str, confidence: float | None = 0.95):
    return route_command(text, confidence)


@pytest.mark.parametrize(
    ("utterance", "intent", "slots"),
    [
        # playback control
        ("stop", "stop", {}),
        ("stop it", "stop", {}),
        ("stop the music", "stop", {}),
        ("shut up", "stop", {}),
        ("pause", "pause", {}),
        ("resume", "resume", {}),
        # mic control (audio gating)
        ("mute", "mute_mic", {}),
        ("mute the mic", "mute_mic", {}),
        ("mute the microphone", "mute_mic", {}),
        ("alvin mute", "mute_mic", {}),
        ("alvin mute the microphone", "mute_mic", {}),
        ("unmute", "unmute_mic", {}),
        ("unmute the mic", "unmute_mic", {}),
        ("alvin unmute the microphone", "unmute_mic", {}),
        # device (speaker) mute — qualified forms fall through
        ("mute the speaker", "mute", {}),
        ("mute the music", "mute", {}),
        ("unmute the speaker", "unmute", {}),
        # volume
        ("volume up", "volume_up", {}),
        ("louder", "volume_up", {}),
        ("turn the volume up", "volume_up", {}),
        ("turn the volume up a bit", "volume_up", {}),
        ("volume down", "volume_down", {}),
        ("quieter", "volume_down", {}),
        ("turn the music down a little", "volume_down", {}),
        ("set the volume to 50", "set_volume", {"volume": 50}),
        ("set the volume to fifty", "set_volume", {"volume": 50}),  # via ITN
        ("volume to forty", "set_volume", {"volume": 40}),
        ("volume 60 percent", "set_volume", {"volume": 60}),
        # lights
        ("turn on the lights", "lights_on", {}),
        ("lights on", "lights_on", {}),
        ("switch on the lights", "lights_on", {}),
        ("turn off the lights", "lights_off", {}),
        ("lights off", "lights_off", {}),
        ("please turn off the lights", "lights_off", {}),
        ("alvin turn off the lights", "lights_off", {}),
        ("alvin please stop the music", "stop", {}),
        # media
        ("next track", "next", {}),
        ("skip to the next", "next", {}),
        ("previous song", "previous", {}),
        ("play the music", "play", {}),
         # device query
         ("what time is it", "query_time", {}),
         ("what's the time", "query_time", {}),
        # HUD reveal (launcher starts the UI hidden)
        ("wake up", "wake_up", {}),
        ("alvin wake up", "wake_up", {}),
        ("wake up now", "wake_up", {}),
        ("alvin time to wake up", "wake_up", {}),
        ("wake up alvin", "wake_up", {}),
        ("I think you should wake up", "wake_up", {}),
        # return to the assistant's main window
        ("go back to homepage", "show_home", {}),
        ("go back to the home page", "show_home", {}),
        ("go home", "show_home", {}),
        ("get me back home", "show_home", {}),
        ("return to the home screen", "show_home", {}),
        ("back to the homepage", "show_home", {}),
        ("show homepage", "show_home", {}),
        ("open the main window", "show_home", {}),
        ("focus the app", "show_home", {}),
        ("alvin go back to homepage", "show_home", {}),
        # system settings window (dashboard embedded in the HUD)
        ("open your system", "open_system", {}),
        ("alvin open your system", "open_system", {}),
        ("open system", "open_system", {}),
        ("open system settings", "open_system", {}),
        ("open the system settings", "open_system", {}),
        ("open your settings", "open_system", {}),
        ("show settings", "open_system", {}),
        ("settings", "open_system", {}),
        ("system settings", "open_system", {}),
        ("open control panel", "open_system", {}),
        # app launching still routes through open_apps
        ("open chrome", "open_apps", {"app": "chrome"}),
        ("alvin open notepad", "open_apps", {"app": "notepad"}),
        # laptop power-off (OS shutdown, distinct from the AI server stop)
        ("turn off my laptop", "shutdown_laptop", {}),
        ("alvin turn off my laptop", "shutdown_laptop", {}),
        ("alvin, please turn off my laptop", "shutdown_laptop", {}),
        ("shut down my laptop", "shutdown_laptop", {}),
        ("shut down the computer", "shutdown_laptop", {}),
        ("shutdown my laptop", "shutdown_laptop", {}),
        ("power off my laptop", "shutdown_laptop", {}),
        ("turn my laptop off", "shutdown_laptop", {}),
        ("turn off my laptop now", "shutdown_laptop", {}),
         # shutdown
         ("goodbye", "shutdown", {}),
         ("alvin goodbye", "shutdown", {}),
         ("hey alvin, goodbye", "shutdown", {}),
         ("okay goodbye", "shutdown", {}),
         ("ok goodbye", "shutdown", {}),
         ("thank you alvin goodbye", "shutdown", {}),
         ("thank you goodbye", "shutdown", {}),
        # STT engines append sentence punctuation to short commands
        ("mute.", "mute_mic", {}),
        ("Alvin Mute.", "mute_mic", {}),
        ("alvin, mute", "mute_mic", {}),
        ("Mute the mic.", "mute_mic", {}),
        ("Unmute the mic.", "unmute_mic", {}),
        ("stop it!", "stop", {}),
        ("turn off the lights.", "lights_off", {}),
        ("what's the time?", "query_time", {}),
        # weather
        ("what is the weather", "weather", {}),
        ("what's the weather", "weather", {}),
        ("tell me the weather", "weather", {}),
        ("current weather", "weather", {}),
        # email
        ("what is my latest email", "email", {}),
        ("what's my latest email", "email", {}),
        ("check my email", "email", {}),
        ("read my email", "email", {}),
        ("latest email", "email", {}),
        ("any new email", "email", {}),
        ("do i have any email", "email", {}),
        # email reply (search inbox by name, LLM drafts reply, send via SMTP)
        ("write a reply to alwen", "email_reply", {"name": "alwen"}),
        ("write reply to alwen", "email_reply", {"name": "alwen"}),
        ("reply to alwen", "email_reply", {"name": "alwen"}),
        ("send a reply to alwen", "email_reply", {"name": "alwen"}),
        ("write an email reply to alwen", "email_reply", {"name": "alwen"}),
        ("write a reply to John Smith", "email_reply", {"name": "john smith"}),
        # task
        ("what is my task", "task", {}),
        ("what is my latest task", "task", {}),
        ("what's my latest task", "task", {}),
        ("what are my tasks", "task", {}),
        ("what are my latest tasks", "task", {}),
        ("my tasks", "task", {}),
        ("list my tasks", "task", {}),
        ("open tasks", "task", {}),
        ("do i have any tasks", "task", {}),
        # mark task complete
        ("make my task complete", "mark_task_complete", {}),
        ("mark my task as complete", "mark_task_complete", {}),
        ("complete my task", "mark_task_complete", {}),
        ("mark the latest task complete", "mark_task_complete", {}),
    ],
)
def test_command_recognized(utterance: str, intent: str, slots: dict) -> None:
    match = route(utterance)
    assert match is not None, f"{utterance!r} should route to {intent}"
    assert match.intent == intent
    assert match.slots == slots
    assert match.raw == utterance


@pytest.mark.parametrize(
    "text,expected",
    [
        # stop verbs + media words close the YouTube tab
        ("stop the music", True),
        ("alvin stop the music", True),
        ("please stop the music", True),
        ("stop the song", True),
        ("stop the music on youtube", True),
        ("shut up the music", True),
        # bare stops / non-stop media intents do not close anything
        ("stop", False),
        ("stop it", False),
        ("close youtube", True),
        ("pause the music", False),
        ("mute the music", False),
        ("turn off the music", False),
    ],
)
def test_is_youtube_music_stop(text: str, expected: bool) -> None:
    assert is_youtube_music_stop(text) is expected, text


def test_stop_with_music_reference_flags_youtube_close() -> None:
    """A music-referencing stop flags a YouTube tab close; a bare stop does not."""
    match = route("stop the music")
    assert match is not None
    assert match.intent == "stop"
    assert is_youtube_music_stop(match.raw) is True

    match = route("stop it")
    assert match is not None
    assert match.intent == "stop"
    assert is_youtube_music_stop(match.raw) is False


@pytest.mark.parametrize(
    "utterance",
    [
        # command word embedded in a longer sentence
        "how do I stop my car from rolling",
        "don't stop the music",
        "stop the music and play jazz",
        "turn the lights off when you leave the room",
        "how loud is the volume right now",
        "what time did the game start",
        "I would like to turn off the lights at the party tonight",
        # open-ended questions
        "tell me a joke",
        "what is the difference between volume and loudness",
        "set a timer for the pasta",
        # laptop power-off must be a whole utterance, never embedded in prose
        "turn off my laptop screen",
        "how do I turn off my laptop",
        "shut down my laptop after the movie",
        # homepage focus must be a whole utterance too
        "how do I go back to the homepage",
        "go home later",
    ],
)
def test_conversational_utterance_is_not_a_command(utterance: str) -> None:
    assert route(utterance) is None, f"{utterance!r} must fall through to the LLM"


def test_set_volume_slot_is_an_int() -> None:
    match = route("set the volume to 42")
    assert match is not None
    assert match.slots["volume"] == 42
    assert isinstance(match.slots["volume"], int)


def test_min_confidence_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "intent_min_confidence", 0.5)
    assert route("stop", 0.3) is None, "below the floor the LLM decides"
    assert route("stop", 0.5) is not None
    assert route("stop", 0.9) is not None
    # confidence=None means "unknown": the gate is skipped, not applied.
    assert route("stop", None) is not None


def test_disabled_router_never_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "intent_enabled", False)
    assert route("stop") is None
    assert route("turn off the lights") is None


def test_mic_control_intents_carry_the_stt_action() -> None:
    mute = route("mute the mic")
    assert mute is not None and mute.intent == "mute_mic"
    assert mute.action == "disable_stt"
    assert mute.confirmation  # the hardcoded confirmation is always spoken

    unmute = route("alvin unmute")
    assert unmute is not None and unmute.intent == "unmute_mic"
    assert unmute.action == "enable_stt"
    assert unmute.confirmation


def test_supported_intents_cover_the_registry() -> None:
    for intent in (
        "stop",
        "pause",
        "mute",
        "mute_mic",
        "unmute_mic",
        "set_volume",
        "lights_on",
        "lights_off",
        "weather",
        "email",
        "email_reply",
        "task",
        "mark_task_complete",
    ):
        assert intent in SUPPORTED_INTENTS


# --------------------------------------------------------------------------- #
# Natural phrasing (regression battery)
#
# Every phrase here failed against the first implementation: only a leading
# "please"/"Alvin" prefix was stripped, polite request wrappers and trailing
# "please" were not handled, and bare/short commands such as "next" or "make
# it louder" were absent from the word lists.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "text,expected",
    [
        # trailing politeness
        ("turn the lights off please", "lights_off"),
        ("turn on the lights please", "lights_on"),
        ("next song please", "next"),
        # polite request wrappers
        ("can you turn on the lights", "lights_on"),
        ("could you turn off the lights please", "lights_off"),
        ("would you play the music", "play"),
        # greetings + wake word
        ("hey alvin turn on the lights", "lights_on"),
        ("ok alvin stop", "stop"),
        ("alvin please stop", "stop"),
        # relative volume, short forms
        ("turn up the volume", "volume_up"),
        ("turn down the volume", "volume_down"),
        ("make it louder", "volume_up"),
        ("make it quieter", "volume_down"),
        ("turn it all the way up", "volume_up"),
        ("turn the volume up a bit", "volume_up"),
        ("turn the music up", "volume_up"),
        ("turn the music down", "volume_down"),
        # bare media commands
        ("next", "next"),
        ("skip this track", "next"),
        ("play some music", "play"),
        ("previous", "previous"),
    ],
)
def test_natural_phrasings_are_recognized(text: str, expected: str) -> None:
    match = route(text)
    assert match is not None, f"{text!r} was not recognized"
    assert match.intent == expected


@pytest.mark.parametrize(
    "text,volume",
    [
        ("set the volume to 50", 50),
        ("volume 70", 70),
        ("set the volume to 30 percent", 30),
        ("set volume to max", 100),
        ("set the volume to full", 100),
        ("set volume to half", 50),
        ("set the volume to minimum", 0),
        ("set volume to mute", 0),
    ],
)
def test_named_and_numeric_volume_levels(text: str, volume: int) -> None:
    match = route(text)
    assert match is not None, f"{text!r} was not recognized"
    assert match.intent == "set_volume"
    assert match.slots["volume"] == volume


def test_relative_volume_with_target_is_a_set() -> None:
    """'turn the volume up to 50' carries a number, so it is not a nudge."""
    match = route("turn the volume up to 50")
    assert match is not None
    assert match.intent == "set_volume"
    assert match.slots["volume"] == 50
    assert match.slots["direction"] == "up"


# --------------------------------------------------------------------------- #
# Wake word
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "text,wake,rest",
    [
        ("alvin turn on the lights", "alvin", "turn on the lights"),
        ("Alvin, stop.", "alvin", "stop"),
        ("hey alvin, please turn off the lights", "alvin", "turn off the lights"),
        ("ok alvin stop", "alvin", "stop"),
        ("turn on the lights", "", "turn on the lights"),
    ],
)
def test_detect_wake_word(text: str, wake: str, rest: str) -> None:
    from app.intents import detect_wake_word

    assert detect_wake_word(text) == (wake, rest)


def test_wake_word_required_gates_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "wake_word_required", True)
    # Without the wake word the utterance falls through to the LLM.
    assert route("turn on the lights") is None
    assert route("volume up") is None
    # With it, the command executes.
    assert route("alvin turn on the lights").intent == "lights_on"
    assert route("hey alvin, please turn off the lights").intent == "lights_off"


def test_wake_word_reported_on_match(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "wake_word_required", True)
    match = route("alvin stop")
    assert match.wake_word == "alvin"
    # No wake word needed -> the field is empty, not None.
    monkeypatch.setattr(settings, "wake_word_required", False)
    assert route("stop").wake_word == ""


def test_custom_wake_words(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "wake_words", "jarvis, computer")
    monkeypatch.setattr(settings, "wake_word_required", True)
    assert route("jarvis stop").intent == "stop"
    assert route("computer stop").intent == "stop"
    assert route("alvin stop") is None


def test_wake_word_required_still_falls_through_for_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wake word alone must not execute anything."""
    monkeypatch.setattr(settings, "wake_word_required", True)
    for text in ("alvin how are you", "alvin what is the capital of france"):
        assert route(text) is None


def test_wake_word_ok_bypasses_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """An armed connection may run a command with no wake word in the text."""
    monkeypatch.setattr(settings, "wake_word_required", True)
    assert route_command("turn on the lights", 0.9) is None
    assert route_command("turn on the lights", 0.9, wake_word_ok=True).intent == (
        "lights_on"
    )


# --------------------------------------------------------------------------- #
# Bare wake word
#
# Regression: "hey alvin" with no command used to fall through to the LLM,
# which answered "Hello, how can I assist you today?" -- a full round-trip
# spent on a greeting, before the user had asked anything.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "text",
    [
        "hey alvin",
        "alvin",
        "hey alvin?",
        "alvin?",
        "ok alvin",
        "alvin are you there",
        "alvin you there",
        "alvin still there",
        "alvin yes",
        "alvin ready",
        "alvin listening",
    ],
)
def test_bare_wake_word_is_not_an_llm_turn(text: str) -> None:
    match = route(text)
    assert match is not None, f"{text!r} should be handled locally"
    assert match.intent == "wake"
    # A short acknowledgement, not a conversational reply.
    assert match.confirmation == "Yes?"
    assert match.wake_word


def test_wake_ack_is_short_enough_to_speak() -> None:
    """Long greetings defeat the point -- it should be one short syllable."""
    match = route("hey alvin")
    assert len(match.confirmation.split()) <= 3


@pytest.mark.parametrize(
    "text,expected",
    [
        # A wake word plus an actual command is still a command.
        ("alvin turn on the lights", "lights_on"),
        ("alvin stop", "stop"),
        ("alvin set the volume to 30", "set_volume"),
        # A wake word plus a real question still reaches the LLM.
        ("alvin how are you", None),
        ("alvin what is the capital of france", None),
        ("alvin tell me a joke", None),
    ],
)
def test_wake_word_plus_content_is_not_swallowed(text: str, expected) -> None:
    match = route(text)
    assert (match.intent if match else None) == expected


def test_wake_word_is_a_registered_intent() -> None:
    assert "wake" in SUPPORTED_INTENTS


def test_bare_wake_word_respects_confidence_gate() -> None:
    """A low-confidence 'alvin' must not trigger the ack."""
    assert route_command("hey alvin", 0.1) is None


# --------------------------------------------------------------------------- #
# Shutdown command
# --------------------------------------------------------------------------- #
def test_shutdown_carries_response_and_action() -> None:
    match = route("alvin goodbye")
    assert match is not None
    assert match.intent == "shutdown"
    assert match.action == "shutdown"
    assert match.confirmation == SHUTDOWN_RESPONSE_TEXT


@pytest.mark.parametrize(
    "utterance",
    [
        "goodbye",
        "alvin goodbye",
        "alvin, goodbye.",
        "hey alvin goodbye",
        "okay goodbye",
        "ok goodbye",
        "thank you alvin goodbye",
        "thank you goodbye",
        "alvin thank you goodbye",
        "thank you, alvin goodbye",
    ],
)
def test_shutdown_recognized(utterance: str) -> None:
    match = route(utterance)
    assert match is not None, f"{utterance!r} should route to shutdown"
    assert match.intent == "shutdown"
    assert match.action == "shutdown"


@pytest.mark.parametrize(
    "utterance",
    [
        # "goodbye" anywhere in the sentence triggers shutdown, not just a
        # whole-utterance "goodbye".
        "goodbye my friend",
        "okay goodbye i will call you later",
        "thank you alvin goodbye i appreciate it",
        "what time is it goodbye",
        "goodbye to you too",
        "I think it is time to say goodbye",
        "alvin I think we should say goodbye for now",
        "well, good bye then",
    ],
)
def test_shutdown_triggered_by_goodbye_anywhere(utterance: str) -> None:
    match = route(utterance)
    assert match is not None, f"{utterance!r} should route to shutdown"
    assert match.intent == "shutdown"
    assert match.action == "shutdown"
    assert match.confirmation == SHUTDOWN_RESPONSE_TEXT


def test_goodbye_fallback_does_not_match_the_plural() -> None:
    """Only the word "goodbye" -- "goodbyes" stays an LLM turn."""
    assert route("goodbyes are always hard to say") is None


def test_whole_utterance_command_wins_over_goodbye_fallback() -> None:
    """A real command in the same sentence still executes (song named Goodbye)."""
    match = route("play goodbye on youtube")
    assert match is not None
    assert match.intent == "play_youtube"
    assert match.slots["query"].lower() == "goodbye"


def test_home_phrase_does_not_hijack_youtube_playback() -> None:
    """'play go home on youtube' is a song request, not a window focus."""
    match = route("play go home on youtube")
    assert match is not None
    assert match.intent == "play_youtube"


def test_goodbye_fallback_respects_allowed_subset() -> None:
    """The muted-mode mic-control pass must not shut the assistant down."""
    from app.intents import MIC_CONTROL_INTENTS

    assert (
        route_command(
            "I think it is time to say goodbye",
            0.95,
            allowed=MIC_CONTROL_INTENTS,
        )
        is None
    )
=======
"""Unit tests for deterministic intent routing (:mod:`app.intents`).

Fixed device actions must match on the raw (ITN-normalized) transcript with
zero LLM involvement; conversational utterances containing command words must
fall through to the LLM path.
"""

from __future__ import annotations

import pytest

from app.config import settings
from app.intents import (
    SHUTDOWN_RESPONSE_TEXT,
    SUPPORTED_INTENTS,
    is_youtube_music_stop,
    route_command,
)


def route(text: str, confidence: float | None = 0.95):
    return route_command(text, confidence)


@pytest.mark.parametrize(
    ("utterance", "intent", "slots"),
    [
        # playback control
        ("stop", "stop", {}),
        ("stop it", "stop", {}),
        ("stop the music", "stop", {}),
        ("shut up", "stop", {}),
        ("pause", "pause", {}),
        ("resume", "resume", {}),
        # mic control (audio gating)
        ("mute", "mute_mic", {}),
        ("mute the mic", "mute_mic", {}),
        ("mute the microphone", "mute_mic", {}),
        ("alvin mute", "mute_mic", {}),
        ("alvin mute the microphone", "mute_mic", {}),
        ("unmute", "unmute_mic", {}),
        ("unmute the mic", "unmute_mic", {}),
        ("alvin unmute the microphone", "unmute_mic", {}),
        # device (speaker) mute — qualified forms fall through
        ("mute the speaker", "mute", {}),
        ("mute the music", "mute", {}),
        ("unmute the speaker", "unmute", {}),
        # volume
        ("volume up", "volume_up", {}),
        ("louder", "volume_up", {}),
        ("turn the volume up", "volume_up", {}),
        ("turn the volume up a bit", "volume_up", {}),
        ("volume down", "volume_down", {}),
        ("quieter", "volume_down", {}),
        ("turn the music down a little", "volume_down", {}),
        ("set the volume to 50", "set_volume", {"volume": 50}),
        ("set the volume to fifty", "set_volume", {"volume": 50}),  # via ITN
        ("volume to forty", "set_volume", {"volume": 40}),
        ("volume 60 percent", "set_volume", {"volume": 60}),
        # lights
        ("turn on the lights", "lights_on", {}),
        ("lights on", "lights_on", {}),
        ("switch on the lights", "lights_on", {}),
        ("turn off the lights", "lights_off", {}),
        ("lights off", "lights_off", {}),
        ("please turn off the lights", "lights_off", {}),
        ("alvin turn off the lights", "lights_off", {}),
        ("alvin please stop the music", "stop", {}),
        # media
        ("next track", "next", {}),
        ("skip to the next", "next", {}),
        ("previous song", "previous", {}),
        ("play the music", "play", {}),
         # device query
         ("what time is it", "query_time", {}),
         ("what's the time", "query_time", {}),
        # HUD reveal (start.bat starts the UI hidden)
        ("wake up", "wake_up", {}),
        ("alvin wake up", "wake_up", {}),
        ("wake up now", "wake_up", {}),
        ("alvin time to wake up", "wake_up", {}),
        ("wake up alvin", "wake_up", {}),
        ("I think you should wake up", "wake_up", {}),
        # return to the assistant's main window
        ("go back to homepage", "show_home", {}),
        ("go back to the home page", "show_home", {}),
        ("go home", "show_home", {}),
        ("get me back home", "show_home", {}),
        ("return to the home screen", "show_home", {}),
        ("back to the homepage", "show_home", {}),
        ("show homepage", "show_home", {}),
        ("open the main window", "show_home", {}),
        ("focus the app", "show_home", {}),
        ("alvin go back to homepage", "show_home", {}),
        # system settings window (dashboard embedded in the HUD)
        ("open your system", "open_system", {}),
        ("alvin open your system", "open_system", {}),
        ("open system", "open_system", {}),
        ("open system settings", "open_system", {}),
        ("open the system settings", "open_system", {}),
        ("open your settings", "open_system", {}),
        ("show settings", "open_system", {}),
        ("settings", "open_system", {}),
        ("system settings", "open_system", {}),
        ("open control panel", "open_system", {}),
        # app launching still routes through open_apps
        ("open chrome", "open_apps", {"app": "chrome"}),
        ("alvin open notepad", "open_apps", {"app": "notepad"}),
        # laptop power-off (OS shutdown, distinct from the AI server stop)
        ("turn off my laptop", "shutdown_laptop", {}),
        ("alvin turn off my laptop", "shutdown_laptop", {}),
        ("alvin, please turn off my laptop", "shutdown_laptop", {}),
        ("shut down my laptop", "shutdown_laptop", {}),
        ("shut down the computer", "shutdown_laptop", {}),
        ("shutdown my laptop", "shutdown_laptop", {}),
        ("power off my laptop", "shutdown_laptop", {}),
        ("turn my laptop off", "shutdown_laptop", {}),
        ("turn off my laptop now", "shutdown_laptop", {}),
         # shutdown
         ("goodbye", "shutdown", {}),
         ("alvin goodbye", "shutdown", {}),
         ("hey alvin, goodbye", "shutdown", {}),
         ("okay goodbye", "shutdown", {}),
         ("ok goodbye", "shutdown", {}),
         ("thank you alvin goodbye", "shutdown", {}),
         ("thank you goodbye", "shutdown", {}),
        # STT engines append sentence punctuation to short commands
        ("mute.", "mute_mic", {}),
        ("Alvin Mute.", "mute_mic", {}),
        ("alvin, mute", "mute_mic", {}),
        ("Mute the mic.", "mute_mic", {}),
        ("Unmute the mic.", "unmute_mic", {}),
        ("stop it!", "stop", {}),
        ("turn off the lights.", "lights_off", {}),
        ("what's the time?", "query_time", {}),
        # weather
        ("what is the weather", "weather", {}),
        ("what's the weather", "weather", {}),
        ("tell me the weather", "weather", {}),
        ("current weather", "weather", {}),
        # email
        ("what is my latest email", "email", {}),
        ("what's my latest email", "email", {}),
        ("check my email", "email", {}),
        ("read my email", "email", {}),
        ("latest email", "email", {}),
        ("any new email", "email", {}),
        ("do i have any email", "email", {}),
        # email reply (search inbox by name, LLM drafts reply, send via SMTP)
        ("write a reply to alwen", "email_reply", {"name": "alwen"}),
        ("write reply to alwen", "email_reply", {"name": "alwen"}),
        ("reply to alwen", "email_reply", {"name": "alwen"}),
        ("send a reply to alwen", "email_reply", {"name": "alwen"}),
        ("write an email reply to alwen", "email_reply", {"name": "alwen"}),
        ("write a reply to John Smith", "email_reply", {"name": "john smith"}),
        # task
        ("what is my task", "task", {}),
        ("what is my latest task", "task", {}),
        ("what's my latest task", "task", {}),
        ("what are my tasks", "task", {}),
        ("what are my latest tasks", "task", {}),
        ("my tasks", "task", {}),
        ("list my tasks", "task", {}),
        ("open tasks", "task", {}),
        ("do i have any tasks", "task", {}),
        # mark task complete
        ("make my task complete", "mark_task_complete", {}),
        ("mark my task as complete", "mark_task_complete", {}),
        ("complete my task", "mark_task_complete", {}),
        ("mark the latest task complete", "mark_task_complete", {}),
    ],
)
def test_command_recognized(utterance: str, intent: str, slots: dict) -> None:
    match = route(utterance)
    assert match is not None, f"{utterance!r} should route to {intent}"
    assert match.intent == intent
    assert match.slots == slots
    assert match.raw == utterance


@pytest.mark.parametrize(
    "text,expected",
    [
        # stop verbs + media words close the YouTube tab
        ("stop the music", True),
        ("alvin stop the music", True),
        ("please stop the music", True),
        ("stop the song", True),
        ("stop the music on youtube", True),
        ("shut up the music", True),
        # bare stops / non-stop media intents do not close anything
        ("stop", False),
        ("stop it", False),
        ("close youtube", True),
        ("pause the music", False),
        ("mute the music", False),
        ("turn off the music", False),
    ],
)
def test_is_youtube_music_stop(text: str, expected: bool) -> None:
    assert is_youtube_music_stop(text) is expected, text


def test_stop_with_music_reference_flags_youtube_close() -> None:
    """A music-referencing stop flags a YouTube tab close; a bare stop does not."""
    match = route("stop the music")
    assert match is not None
    assert match.intent == "stop"
    assert is_youtube_music_stop(match.raw) is True

    match = route("stop it")
    assert match is not None
    assert match.intent == "stop"
    assert is_youtube_music_stop(match.raw) is False


@pytest.mark.parametrize(
    "utterance",
    [
        # command word embedded in a longer sentence
        "how do I stop my car from rolling",
        "don't stop the music",
        "stop the music and play jazz",
        "turn the lights off when you leave the room",
        "how loud is the volume right now",
        "what time did the game start",
        "I would like to turn off the lights at the party tonight",
        # open-ended questions
        "tell me a joke",
        "what is the difference between volume and loudness",
        "set a timer for the pasta",
        # laptop power-off must be a whole utterance, never embedded in prose
        "turn off my laptop screen",
        "how do I turn off my laptop",
        "shut down my laptop after the movie",
        # homepage focus must be a whole utterance too
        "how do I go back to the homepage",
        "go home later",
    ],
)
def test_conversational_utterance_is_not_a_command(utterance: str) -> None:
    assert route(utterance) is None, f"{utterance!r} must fall through to the LLM"


def test_set_volume_slot_is_an_int() -> None:
    match = route("set the volume to 42")
    assert match is not None
    assert match.slots["volume"] == 42
    assert isinstance(match.slots["volume"], int)


def test_min_confidence_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "intent_min_confidence", 0.5)
    assert route("stop", 0.3) is None, "below the floor the LLM decides"
    assert route("stop", 0.5) is not None
    assert route("stop", 0.9) is not None
    # confidence=None means "unknown": the gate is skipped, not applied.
    assert route("stop", None) is not None


def test_disabled_router_never_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "intent_enabled", False)
    assert route("stop") is None
    assert route("turn off the lights") is None


def test_mic_control_intents_carry_the_stt_action() -> None:
    mute = route("mute the mic")
    assert mute is not None and mute.intent == "mute_mic"
    assert mute.action == "disable_stt"
    assert mute.confirmation  # the hardcoded confirmation is always spoken

    unmute = route("alvin unmute")
    assert unmute is not None and unmute.intent == "unmute_mic"
    assert unmute.action == "enable_stt"
    assert unmute.confirmation


def test_supported_intents_cover_the_registry() -> None:
    for intent in (
        "stop",
        "pause",
        "mute",
        "mute_mic",
        "unmute_mic",
        "set_volume",
        "lights_on",
        "lights_off",
        "weather",
        "email",
        "email_reply",
        "task",
        "mark_task_complete",
    ):
        assert intent in SUPPORTED_INTENTS


# --------------------------------------------------------------------------- #
# Natural phrasing (regression battery)
#
# Every phrase here failed against the first implementation: only a leading
# "please"/"Alvin" prefix was stripped, polite request wrappers and trailing
# "please" were not handled, and bare/short commands such as "next" or "make
# it louder" were absent from the word lists.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "text,expected",
    [
        # trailing politeness
        ("turn the lights off please", "lights_off"),
        ("turn on the lights please", "lights_on"),
        ("next song please", "next"),
        # polite request wrappers
        ("can you turn on the lights", "lights_on"),
        ("could you turn off the lights please", "lights_off"),
        ("would you play the music", "play"),
        # greetings + wake word
        ("hey alvin turn on the lights", "lights_on"),
        ("ok alvin stop", "stop"),
        ("alvin please stop", "stop"),
        # relative volume, short forms
        ("turn up the volume", "volume_up"),
        ("turn down the volume", "volume_down"),
        ("make it louder", "volume_up"),
        ("make it quieter", "volume_down"),
        ("turn it all the way up", "volume_up"),
        ("turn the volume up a bit", "volume_up"),
        ("turn the music up", "volume_up"),
        ("turn the music down", "volume_down"),
        # bare media commands
        ("next", "next"),
        ("skip this track", "next"),
        ("play some music", "play"),
        ("previous", "previous"),
    ],
)
def test_natural_phrasings_are_recognized(text: str, expected: str) -> None:
    match = route(text)
    assert match is not None, f"{text!r} was not recognized"
    assert match.intent == expected


@pytest.mark.parametrize(
    "text,volume",
    [
        ("set the volume to 50", 50),
        ("volume 70", 70),
        ("set the volume to 30 percent", 30),
        ("set volume to max", 100),
        ("set the volume to full", 100),
        ("set volume to half", 50),
        ("set the volume to minimum", 0),
        ("set volume to mute", 0),
    ],
)
def test_named_and_numeric_volume_levels(text: str, volume: int) -> None:
    match = route(text)
    assert match is not None, f"{text!r} was not recognized"
    assert match.intent == "set_volume"
    assert match.slots["volume"] == volume


def test_relative_volume_with_target_is_a_set() -> None:
    """'turn the volume up to 50' carries a number, so it is not a nudge."""
    match = route("turn the volume up to 50")
    assert match is not None
    assert match.intent == "set_volume"
    assert match.slots["volume"] == 50
    assert match.slots["direction"] == "up"


# --------------------------------------------------------------------------- #
# Wake word
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "text,wake,rest",
    [
        ("alvin turn on the lights", "alvin", "turn on the lights"),
        ("Alvin, stop.", "alvin", "stop"),
        ("hey alvin, please turn off the lights", "alvin", "turn off the lights"),
        ("ok alvin stop", "alvin", "stop"),
        ("turn on the lights", "", "turn on the lights"),
    ],
)
def test_detect_wake_word(text: str, wake: str, rest: str) -> None:
    from app.intents import detect_wake_word

    assert detect_wake_word(text) == (wake, rest)


def test_wake_word_required_gates_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "wake_word_required", True)
    # Without the wake word the utterance falls through to the LLM.
    assert route("turn on the lights") is None
    assert route("volume up") is None
    # With it, the command executes.
    assert route("alvin turn on the lights").intent == "lights_on"
    assert route("hey alvin, please turn off the lights").intent == "lights_off"


def test_wake_word_reported_on_match(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "wake_word_required", True)
    match = route("alvin stop")
    assert match.wake_word == "alvin"
    # No wake word needed -> the field is empty, not None.
    monkeypatch.setattr(settings, "wake_word_required", False)
    assert route("stop").wake_word == ""


def test_custom_wake_words(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "wake_words", "jarvis, computer")
    monkeypatch.setattr(settings, "wake_word_required", True)
    assert route("jarvis stop").intent == "stop"
    assert route("computer stop").intent == "stop"
    assert route("alvin stop") is None


def test_wake_word_required_still_falls_through_for_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wake word alone must not execute anything."""
    monkeypatch.setattr(settings, "wake_word_required", True)
    for text in ("alvin how are you", "alvin what is the capital of france"):
        assert route(text) is None


def test_wake_word_ok_bypasses_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """An armed connection may run a command with no wake word in the text."""
    monkeypatch.setattr(settings, "wake_word_required", True)
    assert route_command("turn on the lights", 0.9) is None
    assert route_command("turn on the lights", 0.9, wake_word_ok=True).intent == (
        "lights_on"
    )


# --------------------------------------------------------------------------- #
# Bare wake word
#
# Regression: "hey alvin" with no command used to fall through to the LLM,
# which answered "Hello, how can I assist you today?" -- a full round-trip
# spent on a greeting, before the user had asked anything.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "text",
    [
        "hey alvin",
        "alvin",
        "hey alvin?",
        "alvin?",
        "ok alvin",
        "alvin are you there",
        "alvin you there",
        "alvin still there",
        "alvin yes",
        "alvin ready",
        "alvin listening",
    ],
)
def test_bare_wake_word_is_not_an_llm_turn(text: str) -> None:
    match = route(text)
    assert match is not None, f"{text!r} should be handled locally"
    assert match.intent == "wake"
    # A short acknowledgement, not a conversational reply.
    assert match.confirmation == "Yes?"
    assert match.wake_word


def test_wake_ack_is_short_enough_to_speak() -> None:
    """Long greetings defeat the point -- it should be one short syllable."""
    match = route("hey alvin")
    assert len(match.confirmation.split()) <= 3


@pytest.mark.parametrize(
    "text,expected",
    [
        # A wake word plus an actual command is still a command.
        ("alvin turn on the lights", "lights_on"),
        ("alvin stop", "stop"),
        ("alvin set the volume to 30", "set_volume"),
        # A wake word plus a real question still reaches the LLM.
        ("alvin how are you", None),
        ("alvin what is the capital of france", None),
        ("alvin tell me a joke", None),
    ],
)
def test_wake_word_plus_content_is_not_swallowed(text: str, expected) -> None:
    match = route(text)
    assert (match.intent if match else None) == expected


def test_wake_word_is_a_registered_intent() -> None:
    assert "wake" in SUPPORTED_INTENTS


def test_bare_wake_word_respects_confidence_gate() -> None:
    """A low-confidence 'alvin' must not trigger the ack."""
    assert route_command("hey alvin", 0.1) is None


# --------------------------------------------------------------------------- #
# Shutdown command
# --------------------------------------------------------------------------- #
def test_shutdown_carries_response_and_action() -> None:
    match = route("alvin goodbye")
    assert match is not None
    assert match.intent == "shutdown"
    assert match.action == "shutdown"
    assert match.confirmation == SHUTDOWN_RESPONSE_TEXT


@pytest.mark.parametrize(
    "utterance",
    [
        "goodbye",
        "alvin goodbye",
        "alvin, goodbye.",
        "hey alvin goodbye",
        "okay goodbye",
        "ok goodbye",
        "thank you alvin goodbye",
        "thank you goodbye",
        "alvin thank you goodbye",
        "thank you, alvin goodbye",
    ],
)
def test_shutdown_recognized(utterance: str) -> None:
    match = route(utterance)
    assert match is not None, f"{utterance!r} should route to shutdown"
    assert match.intent == "shutdown"
    assert match.action == "shutdown"


@pytest.mark.parametrize(
    "utterance",
    [
        # "goodbye" anywhere in the sentence triggers shutdown, not just a
        # whole-utterance "goodbye".
        "goodbye my friend",
        "okay goodbye i will call you later",
        "thank you alvin goodbye i appreciate it",
        "what time is it goodbye",
        "goodbye to you too",
        "I think it is time to say goodbye",
        "alvin I think we should say goodbye for now",
        "well, good bye then",
    ],
)
def test_shutdown_triggered_by_goodbye_anywhere(utterance: str) -> None:
    match = route(utterance)
    assert match is not None, f"{utterance!r} should route to shutdown"
    assert match.intent == "shutdown"
    assert match.action == "shutdown"
    assert match.confirmation == SHUTDOWN_RESPONSE_TEXT


def test_goodbye_fallback_does_not_match_the_plural() -> None:
    """Only the word "goodbye" -- "goodbyes" stays an LLM turn."""
    assert route("goodbyes are always hard to say") is None


def test_whole_utterance_command_wins_over_goodbye_fallback() -> None:
    """A real command in the same sentence still executes (song named Goodbye)."""
    match = route("play goodbye on youtube")
    assert match is not None
    assert match.intent == "play_youtube"
    assert match.slots["query"].lower() == "goodbye"


def test_home_phrase_does_not_hijack_youtube_playback() -> None:
    """'play go home on youtube' is a song request, not a window focus."""
    match = route("play go home on youtube")
    assert match is not None
    assert match.intent == "play_youtube"


def test_goodbye_fallback_respects_allowed_subset() -> None:
    """The muted-mode mic-control pass must not shut the assistant down."""
    from app.intents import MIC_CONTROL_INTENTS

    assert (
        route_command(
            "I think it is time to say goodbye",
            0.95,
            allowed=MIC_CONTROL_INTENTS,
        )
        is None
    )
>>>>>>> Stashed changes

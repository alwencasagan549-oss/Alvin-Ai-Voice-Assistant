<<<<<<< Updated upstream
"""Connection-level wiring for deterministic intent routing.

Drives ``Connection._handle_final_utterance`` directly with a fake socket and
stubbed LLM/TTS, so no Whisper model, edge-tts, or network is needed. The
guards here:

* a recognized device command emits a ``command`` event and never reaches the
  LLM;
* an open-ended utterance is routed to the LLM exactly as before;
* ``stop`` cancels any in-progress LLM/TTS turn;
* low-confidence transcripts are not trusted enough to execute a command;
* ``mute the mic`` flips the connection's audio-gating state, signals the
  client with ``disable_stt``/``enable_stt``, and always speaks the
  hardcoded confirmation;
* while muted, final segments run the local-only keyword pass (never the
  cloud pipeline) and only mic-control matches are dispatched.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from app import connection as connection_mod
from app.config import settings
from app.connection import Connection, _PendingSegment
from app.intents import MUTE_RESPONSE_TEXT, UNMUTE_RESPONSE_TEXT
from app.llm import WEB_SEARCH_ACK, llm_service


class FakeWebSocket:
    """Records every outbound message instead of sending it anywhere."""

    def __init__(self) -> None:
        self.json: list[dict] = []
        self.binary: list[bytes] = []

    async def send_json(self, payload: dict) -> None:
        self.json.append(payload)

    async def send_bytes(self, payload: bytes) -> None:
        self.binary.append(payload)


class FakeDetector:
    """The routing path never feeds the VAD; only storage is exercised."""

    def reset(self) -> None:
        pass

    def process_frame(self, frame):
        return None


def _connection() -> tuple[FakeWebSocket, Connection]:
    ws = FakeWebSocket()
    conn = Connection(
        websocket=ws,
        stt=SimpleNamespace(),
        detector=FakeDetector(),
        language="en",
    )
    return ws, conn


def _disable_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "llm_api_key", "")
    monkeypatch.setattr(settings, "groq_api_key", "")
    monkeypatch.setattr(settings, "tts_auto_speak", False)


def _fake_tts() -> object:
    async def fake_tts(text, voice=None, prefetch=None):
        yield b"\x00\x00"

    return fake_tts


def test_command_emits_event_and_skips_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    ws, conn = _connection()

    async def _boom(*_args, **_kwargs):
        raise AssertionError("LLM path was taken for a deterministic command")

    monkeypatch.setattr(conn, "_spawn_llm_turn", _boom)

    asyncio.run(conn._handle_final_utterance("turn off the lights", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert len(commands) == 1, f"events={ws.json}"
    assert commands[0]["intent"] == "lights_off"
    assert commands[0]["slots"] == {}
    assert commands[0]["normalized"] == "turn off the lights"
    assert conn.llm_task is None
    assert conn.tts_task is None


def test_set_volume_carries_the_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    ws, conn = _connection()

    asyncio.run(conn._handle_final_utterance("set the volume to forty", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "set_volume"
    assert commands[0]["slots"] == {"volume": 40}


def test_query_time_speaks_surigao_city_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    ws, conn = _connection()
    spoken: list[str] = []

    async def fake_tts(text) -> None:
        spoken.append(text)

    monkeypatch.setattr(conn, "_start_tts", fake_tts)

    asyncio.run(conn._handle_final_utterance("what time is it", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "query_time"
    assert commands[0]["slots"]["timezone"] == "Asia/Manila"
    assert spoken, "should speak the time"
    assert "Surigao City" in spoken[0]


def test_hud_client_announces_itself_in_the_config_frame() -> None:
    _ws, conn = _connection()
    assert conn.is_hud_client is False
    asyncio.run(conn._on_text(json.dumps({"type": "config", "client": "hud"})))
    assert conn.is_hud_client is True

    _ws2, conn2 = _connection()
    asyncio.run(conn2._on_text(json.dumps({"type": "config", "language": "en"})))
    assert conn2.is_hud_client is False


def test_show_home_focuses_the_hud_without_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """'go back to homepage' focuses the HUD; it needs no spoken reply."""
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    conn.is_hud_client = True
    launched: list[bool] = []
    spoken: list[str] = []

    async def fake_launch() -> None:
        launched.append(True)

    async def fake_tts(text) -> None:
        spoken.append(text)

    monkeypatch.setattr(conn, "_launch_hud", fake_launch)
    monkeypatch.setattr(conn, "_start_tts", fake_tts)

    asyncio.run(conn._handle_final_utterance("go back to homepage", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "show_home"
    assert commands[0]["action"] == "focus_hud"
    assert launched == []
    assert spoken == []


def test_show_home_launches_the_hud_for_a_non_hud_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    conn.is_hud_client = False
    launched: list[bool] = []

    async def fake_launch() -> None:
        launched.append(True)

    async def fake_tts(_text) -> None:
        return None

    monkeypatch.setattr(conn, "_launch_hud", fake_launch)
    monkeypatch.setattr(conn, "_start_tts", fake_tts)

    asyncio.run(conn._handle_final_utterance("alvin go home", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "show_home"
    assert launched == [True]


def test_wake_up_reveals_the_hud_client_without_spawning_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hidden HUD hears "wake up" itself: reveal, do not launch a duplicate."""
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    conn.is_hud_client = True
    launched: list[bool] = []

    async def fake_launch() -> None:
        launched.append(True)

    async def fake_tts(_text) -> None:
        return None

    monkeypatch.setattr(conn, "_launch_hud", fake_launch)
    monkeypatch.setattr(conn, "_start_tts", fake_tts)

    asyncio.run(conn._handle_final_utterance("alvin wake up", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "wake_up"
    assert launched == [], "the HUD's own socket must not spawn a second HUD"


def test_wake_up_launches_the_hud_for_a_non_hud_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    conn.is_hud_client = False
    launched: list[bool] = []

    async def fake_launch() -> None:
        launched.append(True)

    async def fake_tts(_text) -> None:
        return None

    monkeypatch.setattr(conn, "_launch_hud", fake_launch)
    monkeypatch.setattr(conn, "_start_tts", fake_tts)

    asyncio.run(conn._handle_final_utterance("alvin wake up", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "wake_up"
    assert launched == [True]


def test_wake_up_spawns_the_briefing_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wake-up speaks the briefing instead of the generic confirmation."""
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    conn.is_hud_client = True
    spawned: list[bool] = []
    spoken: list[str] = []

    async def fake_launch() -> None:
        raise AssertionError("a HUD client must not launch another HUD")

    async def fake_tts(text) -> None:
        spoken.append(text)

    monkeypatch.setattr(conn, "_launch_hud", fake_launch)
    monkeypatch.setattr(conn, "_start_tts", fake_tts)
    monkeypatch.setattr(conn, "_spawn_briefing", lambda: spawned.append(True))
    monkeypatch.setattr(settings, "briefing_enabled", True)
    monkeypatch.setattr(settings, "briefing_on_wake_up", True)

    asyncio.run(conn._handle_final_utterance("alvin wake up", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "wake_up"
    assert spawned == [True]
    assert spoken == [], "the briefing task owns the spoken response"


def test_laptop_shutdown_powers_off_the_machine_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """'turn off my laptop' powers off the OS, not the AI server process."""
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    os_calls: list[float] = []
    server_stops: list[bool] = []

    async def fake_tts(_text) -> None:
        return None

    monkeypatch.setattr(conn, "_start_tts", fake_tts)
    monkeypatch.setattr(conn, "_schedule_shutdown", lambda: server_stops.append(True))
    monkeypatch.setattr(
        connection_mod,
        "_request_laptop_shutdown",
        lambda delay: os_calls.append(delay),
    )
    monkeypatch.setattr(settings, "laptop_shutdown_delay_sec", 10.0)

    asyncio.run(conn._handle_final_utterance("alvin turn off my laptop", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "shutdown_laptop"
    assert commands[0]["action"] == "laptop_shutdown"
    assert os_calls == [10.0], "the OS shutdown command must be invoked"
    assert server_stops == [], "the AI-server shutdown must not be involved"


def test_stop_cancels_in_progress_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    ws, conn = _connection()

    async def scenario() -> asyncio.Task:
        # The Connection is muted (no llm) in this test, so _spawn_llm_turn is never called.
        # Use a plain sync sleep for the task so we can cancel it.
        task = asyncio.create_task(asyncio.sleep(30))
        conn.llm_task = task
        await conn._handle_final_utterance("stop", 0.95)
        await asyncio.sleep(0.05)
        return task

    task = asyncio.run(scenario())

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "stop"
    assert task.cancelled(), "an in-progress turn must be aborted by 'stop'"


def test_stop_the_music_closes_youtube_and_emits_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    closed: list[bool] = []

    def fake_close() -> bool:
        closed.append(True)
        return True

    monkeypatch.setattr(connection_mod, "close_youtube_tab", fake_close)
    ws, conn = _connection()

    asyncio.run(conn._handle_final_utterance("stop the music", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "stop"
    assert commands[0]["closed_youtube_tab"] is True
    assert closed == [True], "the YouTube tab/player must be asked to close"


def test_youtube_playback_state_is_tracked() -> None:
    _ws, conn = _connection()

    asyncio.run(conn._on_text(json.dumps({"type": "youtube_playback", "local": True})))
    assert conn.youtube_local_playback is True

    asyncio.run(conn._on_text(json.dumps({"type": "youtube_playback", "local": False})))
    assert conn.youtube_local_playback is False


def test_stop_music_does_not_focus_browser_for_local_playback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    closed: list[bool] = []

    def fake_close() -> bool:
        closed.append(True)
        return True

    monkeypatch.setattr(connection_mod, "close_youtube_tab", fake_close)
    ws, conn = _connection()
    conn.youtube_local_playback = True

    asyncio.run(conn._handle_final_utterance("stop the music", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "stop"
    assert commands[0]["closed_youtube_tab"] is False
    assert closed == [], "local playback must not focus the browser"
    assert conn.youtube_local_playback is False


def test_open_ended_utterance_reaches_the_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    seen: list[object] = []

    async def fake_stream(
        messages,
        *,
        max_tokens=None,
        temperature=None,
        fallback_text=None,
        tools=None,
        tool_choice=None,
        camera_mode=False,
        model_override=None,
    ):
        seen.append(messages)
        yield ("Sure. I will check the weather for you.", "fake-model")

    # Temporarily disable the echo guard because the fake TTS doesn't invoke it.
    monkeypatch.setattr(settings, "echo_mode", "off")
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_enabled", True)
    monkeypatch.setattr(llm_service, "stream_response", fake_stream)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())

    ws, conn = _connection()

    async def scenario() -> None:
        await conn._handle_final_utterance("how is the weather today", 0.95)
        if conn.llm_task is not None:
            await conn.llm_task

    asyncio.run(scenario())

    assert seen, "the LLM must handle open-ended utterances"
    assert not [event for event in ws.json if event.get("type") == "command"]
    responses = [event for event in ws.json if event.get("type") == "llm_response"]
    assert responses, f"events={ws.json}"


def test_web_search_call_sends_fixed_acknowledgement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real web-search tool call is announced before its answer."""
    async def fake_stream(
        messages,
        *,
        max_tokens=None,
        temperature=None,
        fallback_text=None,
        tools=None,
        tool_choice=None,
        camera_mode=False,
        model_override=None,
    ):
        yield (None, "tool_call:web_search")
        yield ("Here is the information you requested.", "fake-model")

    monkeypatch.setattr(settings, "echo_mode", "off")
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_enabled", True)
    monkeypatch.setattr(llm_service, "stream_response", fake_stream)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())

    ws, conn = _connection()

    async def scenario() -> None:
        await conn._handle_final_utterance("how is the weather today", 0.95)
        if conn.llm_task is not None:
            await conn.llm_task

    asyncio.run(scenario())

    responses = [event for event in ws.json if event.get("type") == "llm_response"]
    assert responses[0]["text"] == WEB_SEARCH_ACK
    assert responses[1]["text"] == "Here is the information you requested."
    assert ws.binary, "the acknowledgement and answer must be spoken"


def test_email_reply_searches_inbox_and_sends_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    ws, conn = _connection()

    from app.email_source import EmailItem

    # No-op TTS so we don't try to synthesize audio.
    async def fake_start_tts(text: str, voice: str | None = None) -> None:
        return None

    monkeypatch.setattr(conn, "_start_tts", fake_start_tts)

    # Mock email search: one match from "Alwen Smith".
    async def fake_search(name: str, limit: int = 10) -> list[EmailItem]:
        return [
            EmailItem(
                sender="Alwen Smith",
                subject="Project update",
                body="Hi Alvin, can we meet tomorrow to discuss the project?",
                sender_email="alwen@example.com",
            )
        ]

    monkeypatch.setattr(connection_mod, "search_emails_by_name", fake_search)

    # Mock LLM reply generation.
    async def fake_generate(
        text: str, *, max_tokens=None, temperature=None, messages=None
    ) -> str:
        return "Sure, I can meet tomorrow at 2pm."

    monkeypatch.setattr(llm_service, "generate_response", fake_generate)

    # Mock SMTP send.
    async def fake_send(to_email: str, subject: str, body: str) -> bool:
        return True

    monkeypatch.setattr(connection_mod, "send_email_reply", fake_send)

    asyncio.run(conn._handle_final_utterance("write a reply to alwen", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert len(commands) == 1
    assert commands[0]["intent"] == "email_reply"
    assert commands[0]["slots"]["name"] == "alwen"
    assert commands[0]["slots"]["sender"] == "Alwen Smith"
    assert commands[0]["slots"]["sender_email"] == "alwen@example.com"
    assert commands[0]["slots"]["subject"] == "Project update"
    assert commands[0]["slots"]["matched"] == 1
    assert commands[0]["slots"]["reply_subject"] == "Re: Project update"


def test_email_reply_no_match(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    ws, conn = _connection()

    async def fake_start_tts(text: str, voice: str | None = None) -> None:
        return None

    monkeypatch.setattr(conn, "_start_tts", fake_start_tts)

    async def fake_search(name: str, limit: int = 10) -> list:
        return []

    monkeypatch.setattr(connection_mod, "search_emails_by_name", fake_search)

    asyncio.run(conn._handle_final_utterance("write a reply to alwen", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert len(commands) == 1
    assert commands[0]["intent"] == "email_reply"
    assert commands[0]["slots"]["name"] == "alwen"
    assert commands[0]["slots"]["matched"] == 0


def test_low_confidence_transcript_falls_back_to_the_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "intent_min_confidence", 0.5)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    seen: list[object] = []

    async def fake_stream(
        messages,
        *,
        max_tokens=None,
        temperature=None,
        fallback_text=None,
        tools=None,
        tool_choice=None,
        camera_mode=False,
        model_override=None,
    ):
        seen.append(messages)
        yield ("Sure.", "fake-model")

    # Temporarily disable the echo guard because the fake TTS doesn't invoke it.
    monkeypatch.setattr(settings, "echo_mode", "off")
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_enabled", True)
    monkeypatch.setattr(llm_service, "stream_response", fake_stream)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())

    ws, conn = _connection()

    async def scenario() -> None:
        await conn._handle_final_utterance("stop", 0.2)
        if conn.llm_task is not None:
            await conn.llm_task

    asyncio.run(scenario())

    assert seen, "a low-confidence transcript must not execute a device command"
    assert not [event for event in ws.json if event.get("type") == "command"]


def test_confirmation_is_spoken_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", True)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())
    ws, conn = _connection()

    async def scenario() -> None:
        await conn._handle_final_utterance("mute the speaker", 0.95)
        if conn.tts_task is not None:
            await conn.tts_task

    asyncio.run(scenario())

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "mute"
    assert ws.binary, "the confirmation must be spoken as PCM frames"
    assert [event for event in ws.json if event.get("type") == "tts_end"]


# --------------------------------------------------------------------------- #
# Shutdown command
# --------------------------------------------------------------------------- #
def test_shutdown_sends_command_speaks_and_schedules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())
    monkeypatch.setattr(connection_mod, "_request_shutdown", lambda: None)
    called = []
    monkeypatch.setattr(
        Connection, "_schedule_shutdown", lambda self: called.append(True)
    )
    ws, conn = _connection()

    async def scenario() -> None:
        await conn._handle_final_utterance("alvin goodbye", 0.95)
        if conn.tts_task is not None:
            await conn.tts_task

    asyncio.run(scenario())

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert len(commands) == 1, f"events={ws.json}"
    assert commands[0]["intent"] == "shutdown"
    assert commands[0]["action"] == "shutdown"
    assert called, "server shutdown must be scheduled"
    assert ws.binary, "the shutdown acknowledgement must be synthesized"
    assert [event for event in ws.json if event.get("type") == "tts_end"]


def test_shutdown_cancels_in_progress_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())
    monkeypatch.setattr(connection_mod, "_request_shutdown", lambda: None)
    monkeypatch.setattr(Connection, "_schedule_shutdown", lambda self: None)
    _ws, conn = _connection()

    async def scenario() -> asyncio.Task:
        task = asyncio.create_task(asyncio.sleep(30))
        conn.llm_task = task
        await conn._handle_final_utterance("goodbye", 0.95)
        await asyncio.sleep(0.05)
        return task

    task = asyncio.run(scenario())
    assert task.cancelled(), "an in-progress turn must be aborted by 'goodbye'"


# --------------------------------------------------------------------------- #
# Mic control / audio gating
# --------------------------------------------------------------------------- #
def test_mute_mic_flips_state_signals_client_and_spoke_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())
    ws, conn = _connection()

    async def _boom(*_args, **_kwargs):
        raise AssertionError("LLM path was taken for a mic-control command")

    monkeypatch.setattr(conn, "_spawn_llm_turn", _boom)

    async def scenario() -> None:
        await conn._handle_final_utterance("mute the mic", 0.95)
        if conn.tts_task is not None:
            await conn.tts_task

    asyncio.run(scenario())

    assert conn.is_muted is True
    commands = [event for event in ws.json if event.get("type") == "command"]
    assert len(commands) == 1, f"events={ws.json}"
    assert commands[0]["intent"] == "mute_mic"
    assert commands[0]["action"] == "disable_stt"
    # Always-confirmed: the hardcoded acknowledgement is spoken even with
    # INTENT_SPEAK_CONFIRMATION off, and shipped to the client in the event.
    assert commands[0]["speak"] == MUTE_RESPONSE_TEXT
    assert ws.binary, "the hardcoded confirmation must be synthesized"
    assert [event for event in ws.json if event.get("type") == "tts_end"]


def test_unmute_mic_restores_state(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())
    ws, conn = _connection()
    conn.is_muted = True

    async def scenario() -> None:
        await conn._handle_final_utterance("unmute", 0.95)
        if conn.tts_task is not None:
            await conn.tts_task

    asyncio.run(scenario())

    assert conn.is_muted is False
    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "unmute_mic"
    assert commands[0]["action"] == "enable_stt"
    assert commands[0]["speak"] == UNMUTE_RESPONSE_TEXT


def test_unmute_request_control_frame_resumes_stt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Option A: the client's local keyword spotter says the user unmuted."""
    _disable_llm(monkeypatch)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())
    ws, conn = _connection()
    conn.is_muted = True

    async def scenario() -> None:
        await conn._on_text(json.dumps({"type": "control", "action": "unmute_request"}))
        if conn.tts_task is not None:
            await conn.tts_task

    asyncio.run(scenario())

    assert conn.is_muted is False
    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "unmute_mic"
    assert commands[0]["action"] == "enable_stt"


def test_unmute_request_control_frame_is_ignored_when_not_muted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    ws, conn = _connection()

    asyncio.run(
        conn._on_text(json.dumps({"type": "control", "action": "unmute_request"}))
    )

    assert conn.is_muted is False
    assert not [event for event in ws.json if event.get("type") == "command"]


def _fake_muted_stt(text: str) -> SimpleNamespace:
    """STT stub whose cloud keyword pass answers ``text``; the full pipeline is
    armed to fail the moment the muted path touches it."""

    async def _cloud_for_muted(audio, language):
        return text, 0.9

    async def _boom(*_args, **_kwargs):
        raise AssertionError("the muted path must never run the full STT pipeline")

    return SimpleNamespace(transcribe_cloud_for_muted=_cloud_for_muted, transcribe_async=_boom)


def _muted_segment() -> _PendingSegment:
    return _PendingSegment(np.zeros(16000, dtype=np.float32), False, True, 7)


def test_muted_final_segment_runs_cloud_keyword_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())
    ws, conn = _connection()
    conn.stt = _fake_muted_stt("unmute")
    conn.is_muted = True

    async def scenario() -> None:
        await conn._handle_muted_segment(_muted_segment())
        if conn.tts_task is not None:
            await conn.tts_task

    asyncio.run(scenario())

    assert conn.is_muted is False
    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "unmute_mic"
    assert commands[0]["action"] == "enable_stt"


def test_muted_final_segment_drops_non_command_transcripts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anything that is not a mic-control command is dropped silently."""
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    conn.stt = _fake_muted_stt("what time is it")
    conn.is_muted = True

    asyncio.run(conn._handle_muted_segment(_muted_segment()))

    assert conn.is_muted is True
    assert not [event for event in ws.json if event.get("type") == "command"]


def test_muted_partial_segments_never_reach_the_cloud_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    conn.stt = _fake_muted_stt("unmute")
    conn.is_muted = True

    segment = _PendingSegment(np.zeros(16000, dtype=np.float32), True, False, 7)
    asyncio.run(conn._handle_muted_segment(segment))

    assert conn.is_muted is True
    assert not [event for event in ws.json if event.get("type") == "command"]


# --------------------------------------------------------------------------- #
# Wake window (connection-level state machine)
# --------------------------------------------------------------------------- #
def _wake_router(window_sec: float, required: bool = True):
    """A minimal stand-in for Connection._handle_final_utterance's wake logic."""
    import time

    from app.intents import route_command

    state = {"until": 0.0}

    def handle(text: str):
        match = route_command(text, 0.9)
        source = "direct"
        if match is None and state["until"] and time.monotonic() < state["until"]:
            match = route_command(text, 0.9, wake_word_ok=True)
            source = "window"
        if match is not None and match.wake_word and window_sec > 0:
            state["until"] = time.monotonic() + window_sec
        return (match.intent, source) if match else None

    return handle, state


def test_wake_window_allows_a_bare_follow_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "wake_word_required", True)
    monkeypatch.setattr(settings, "wake_word_window_sec", 6.0)
    handle, _state = _wake_router(6.0)

    assert handle("alvin turn on the lights") == ("lights_on", "direct")
    # Armed by the previous turn: no wake word needed now.
    assert handle("turn off the lights") == ("lights_off", "window")
    assert handle("set the volume to 30") == ("set_volume", "window")
    # A fresh wake word works too.
    assert handle("alvin stop") == ("stop", "direct")


def test_wake_window_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "wake_word_required", True)
    monkeypatch.setattr(settings, "wake_word_window_sec", 6.0)
    handle, state = _wake_router(6.0)

    handle("alvin stop")
    state["until"] = time_minus_one()  # window already elapsed
    assert handle("turn on the lights") is None


def test_no_wake_window_means_every_command_needs_the_word(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "wake_word_required", True)
    monkeypatch.setattr(settings, "wake_word_window_sec", 0.0)
    handle, _state = _wake_router(0.0)

    assert handle("alvin stop") == ("stop", "direct")
    assert handle("turn on the lights") is None


def time_minus_one() -> float:
    import time

    return time.monotonic() - 1.0
=======
"""Connection-level wiring for deterministic intent routing.

Drives ``Connection._handle_final_utterance`` directly with a fake socket and
stubbed LLM/TTS, so no Whisper model, edge-tts, or network is needed. The
guards here:

* a recognized device command emits a ``command`` event and never reaches the
  LLM;
* an open-ended utterance is routed to the LLM exactly as before;
* ``stop`` cancels any in-progress LLM/TTS turn;
* low-confidence transcripts are not trusted enough to execute a command;
* ``mute the mic`` flips the connection's audio-gating state, signals the
  client with ``disable_stt``/``enable_stt``, and always speaks the
  hardcoded confirmation;
* while muted, final segments run the local-only keyword pass (never the
  cloud pipeline) and only mic-control matches are dispatched.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from app import connection as connection_mod
from app.config import settings
from app.connection import Connection, _PendingSegment
from app.intents import MUTE_RESPONSE_TEXT, UNMUTE_RESPONSE_TEXT
from app.llm import WEB_SEARCH_ACK, llm_service


class FakeWebSocket:
    """Records every outbound message instead of sending it anywhere."""

    def __init__(self) -> None:
        self.json: list[dict] = []
        self.binary: list[bytes] = []

    async def send_json(self, payload: dict) -> None:
        self.json.append(payload)

    async def send_bytes(self, payload: bytes) -> None:
        self.binary.append(payload)


class FakeDetector:
    """The routing path never feeds the VAD; only storage is exercised."""

    def reset(self) -> None:
        pass

    def process_frame(self, frame):
        return None


def _connection() -> tuple[FakeWebSocket, Connection]:
    ws = FakeWebSocket()
    conn = Connection(
        websocket=ws,
        stt=SimpleNamespace(),
        detector=FakeDetector(),
        language="en",
    )
    return ws, conn


def _disable_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "llm_api_key", "")
    monkeypatch.setattr(settings, "groq_api_key", "")
    monkeypatch.setattr(settings, "tts_auto_speak", False)


def _fake_tts() -> object:
    async def fake_tts(text, voice=None, prefetch=None):
        yield b"\x00\x00"

    return fake_tts


def test_command_emits_event_and_skips_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    ws, conn = _connection()

    async def _boom(*_args, **_kwargs):
        raise AssertionError("LLM path was taken for a deterministic command")

    monkeypatch.setattr(conn, "_spawn_llm_turn", _boom)

    asyncio.run(conn._handle_final_utterance("turn off the lights", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert len(commands) == 1, f"events={ws.json}"
    assert commands[0]["intent"] == "lights_off"
    assert commands[0]["slots"] == {}
    assert commands[0]["normalized"] == "turn off the lights"
    assert conn.llm_task is None
    assert conn.tts_task is None


def test_set_volume_carries_the_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    ws, conn = _connection()

    asyncio.run(conn._handle_final_utterance("set the volume to forty", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "set_volume"
    assert commands[0]["slots"] == {"volume": 40}


def test_query_time_speaks_surigao_city_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    ws, conn = _connection()
    spoken: list[str] = []

    async def fake_tts(text) -> None:
        spoken.append(text)

    monkeypatch.setattr(conn, "_start_tts", fake_tts)

    asyncio.run(conn._handle_final_utterance("what time is it", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "query_time"
    assert commands[0]["slots"]["timezone"] == "Asia/Manila"
    assert spoken, "should speak the time"
    assert "Surigao City" in spoken[0]


def test_hud_client_announces_itself_in_the_config_frame() -> None:
    _ws, conn = _connection()
    assert conn.is_hud_client is False
    asyncio.run(conn._on_text(json.dumps({"type": "config", "client": "hud"})))
    assert conn.is_hud_client is True

    _ws2, conn2 = _connection()
    asyncio.run(conn2._on_text(json.dumps({"type": "config", "language": "en"})))
    assert conn2.is_hud_client is False


def test_show_home_focuses_the_hud_without_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """'go back to homepage' focuses the HUD; it needs no spoken reply."""
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    conn.is_hud_client = True
    launched: list[bool] = []
    spoken: list[str] = []

    async def fake_launch() -> None:
        launched.append(True)

    async def fake_tts(text) -> None:
        spoken.append(text)

    monkeypatch.setattr(conn, "_launch_hud", fake_launch)
    monkeypatch.setattr(conn, "_start_tts", fake_tts)

    asyncio.run(conn._handle_final_utterance("go back to homepage", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "show_home"
    assert commands[0]["action"] == "focus_hud"
    assert launched == []
    assert spoken == []


def test_show_home_launches_the_hud_for_a_non_hud_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    conn.is_hud_client = False
    launched: list[bool] = []

    async def fake_launch() -> None:
        launched.append(True)

    async def fake_tts(_text) -> None:
        return None

    monkeypatch.setattr(conn, "_launch_hud", fake_launch)
    monkeypatch.setattr(conn, "_start_tts", fake_tts)

    asyncio.run(conn._handle_final_utterance("alvin go home", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "show_home"
    assert launched == [True]


def test_wake_up_reveals_the_hud_client_without_spawning_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hidden HUD hears "wake up" itself: reveal, do not launch a duplicate."""
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    conn.is_hud_client = True
    launched: list[bool] = []

    async def fake_launch() -> None:
        launched.append(True)

    async def fake_tts(_text) -> None:
        return None

    monkeypatch.setattr(conn, "_launch_hud", fake_launch)
    monkeypatch.setattr(conn, "_start_tts", fake_tts)

    asyncio.run(conn._handle_final_utterance("alvin wake up", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "wake_up"
    assert launched == [], "the HUD's own socket must not spawn a second HUD"


def test_wake_up_launches_the_hud_for_a_non_hud_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    conn.is_hud_client = False
    launched: list[bool] = []

    async def fake_launch() -> None:
        launched.append(True)

    async def fake_tts(_text) -> None:
        return None

    monkeypatch.setattr(conn, "_launch_hud", fake_launch)
    monkeypatch.setattr(conn, "_start_tts", fake_tts)

    asyncio.run(conn._handle_final_utterance("alvin wake up", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "wake_up"
    assert launched == [True]


def test_wake_up_spawns_the_briefing_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wake-up speaks the briefing instead of the generic confirmation."""
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    conn.is_hud_client = True
    spawned: list[bool] = []
    spoken: list[str] = []

    async def fake_launch() -> None:
        raise AssertionError("a HUD client must not launch another HUD")

    async def fake_tts(text) -> None:
        spoken.append(text)

    monkeypatch.setattr(conn, "_launch_hud", fake_launch)
    monkeypatch.setattr(conn, "_start_tts", fake_tts)
    monkeypatch.setattr(conn, "_spawn_briefing", lambda: spawned.append(True))
    monkeypatch.setattr(settings, "briefing_enabled", True)
    monkeypatch.setattr(settings, "briefing_on_wake_up", True)

    asyncio.run(conn._handle_final_utterance("alvin wake up", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "wake_up"
    assert spawned == [True]
    assert spoken == [], "the briefing task owns the spoken response"


def test_laptop_shutdown_powers_off_the_machine_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """'turn off my laptop' powers off the OS, not the AI server process."""
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    os_calls: list[float] = []
    server_stops: list[bool] = []

    async def fake_tts(_text) -> None:
        return None

    monkeypatch.setattr(conn, "_start_tts", fake_tts)
    monkeypatch.setattr(conn, "_schedule_shutdown", lambda: server_stops.append(True))
    monkeypatch.setattr(
        connection_mod,
        "_request_laptop_shutdown",
        lambda delay: os_calls.append(delay),
    )
    monkeypatch.setattr(settings, "laptop_shutdown_delay_sec", 10.0)

    asyncio.run(conn._handle_final_utterance("alvin turn off my laptop", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "shutdown_laptop"
    assert commands[0]["action"] == "laptop_shutdown"
    assert os_calls == [10.0], "the OS shutdown command must be invoked"
    assert server_stops == [], "the AI-server shutdown must not be involved"


def test_stop_cancels_in_progress_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    ws, conn = _connection()

    async def scenario() -> asyncio.Task:
        # The Connection is muted (no llm) in this test, so _spawn_llm_turn is never called.
        # Use a plain sync sleep for the task so we can cancel it.
        task = asyncio.create_task(asyncio.sleep(30))
        conn.llm_task = task
        await conn._handle_final_utterance("stop", 0.95)
        await asyncio.sleep(0.05)
        return task

    task = asyncio.run(scenario())

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "stop"
    assert task.cancelled(), "an in-progress turn must be aborted by 'stop'"


def test_stop_the_music_closes_youtube_and_emits_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    closed: list[bool] = []

    def fake_close() -> bool:
        closed.append(True)
        return True

    monkeypatch.setattr(connection_mod, "close_youtube_tab", fake_close)
    ws, conn = _connection()

    asyncio.run(conn._handle_final_utterance("stop the music", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "stop"
    assert commands[0]["closed_youtube_tab"] is True
    assert closed == [True], "the YouTube tab/player must be asked to close"


def test_youtube_playback_state_is_tracked() -> None:
    _ws, conn = _connection()

    asyncio.run(conn._on_text(json.dumps({"type": "youtube_playback", "local": True})))
    assert conn.youtube_local_playback is True

    asyncio.run(conn._on_text(json.dumps({"type": "youtube_playback", "local": False})))
    assert conn.youtube_local_playback is False


def test_stop_music_does_not_focus_browser_for_local_playback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    closed: list[bool] = []

    def fake_close() -> bool:
        closed.append(True)
        return True

    monkeypatch.setattr(connection_mod, "close_youtube_tab", fake_close)
    ws, conn = _connection()
    conn.youtube_local_playback = True

    asyncio.run(conn._handle_final_utterance("stop the music", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "stop"
    assert commands[0]["closed_youtube_tab"] is False
    assert closed == [], "local playback must not focus the browser"
    assert conn.youtube_local_playback is False


def test_open_ended_utterance_reaches_the_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    seen: list[object] = []

    async def fake_stream(
        messages,
        *,
        max_tokens=None,
        temperature=None,
        fallback_text=None,
        tools=None,
        tool_choice=None,
        camera_mode=False,
        model_override=None,
    ):
        seen.append(messages)
        yield ("Sure. I will check the weather for you.", "fake-model")

    # Temporarily disable the echo guard because the fake TTS doesn't invoke it.
    monkeypatch.setattr(settings, "echo_mode", "off")
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_enabled", True)
    monkeypatch.setattr(llm_service, "stream_response", fake_stream)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())

    ws, conn = _connection()

    async def scenario() -> None:
        await conn._handle_final_utterance("how is the weather today", 0.95)
        if conn.llm_task is not None:
            await conn.llm_task

    asyncio.run(scenario())

    assert seen, "the LLM must handle open-ended utterances"
    assert not [event for event in ws.json if event.get("type") == "command"]
    responses = [event for event in ws.json if event.get("type") == "llm_response"]
    assert responses, f"events={ws.json}"


def test_web_search_call_sends_fixed_acknowledgement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real web-search tool call is announced before its answer."""
    async def fake_stream(
        messages,
        *,
        max_tokens=None,
        temperature=None,
        fallback_text=None,
        tools=None,
        tool_choice=None,
        camera_mode=False,
        model_override=None,
    ):
        yield (None, "tool_call:web_search")
        yield ("Here is the information you requested.", "fake-model")

    monkeypatch.setattr(settings, "echo_mode", "off")
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_enabled", True)
    monkeypatch.setattr(llm_service, "stream_response", fake_stream)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())

    ws, conn = _connection()

    async def scenario() -> None:
        await conn._handle_final_utterance("how is the weather today", 0.95)
        if conn.llm_task is not None:
            await conn.llm_task

    asyncio.run(scenario())

    responses = [event for event in ws.json if event.get("type") == "llm_response"]
    assert responses[0]["text"] == WEB_SEARCH_ACK
    assert responses[1]["text"] == "Here is the information you requested."
    assert ws.binary, "the acknowledgement and answer must be spoken"


def test_email_reply_searches_inbox_and_sends_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    ws, conn = _connection()

    from app.email_source import EmailItem

    # No-op TTS so we don't try to synthesize audio.
    async def fake_start_tts(text: str, voice: str | None = None) -> None:
        return None

    monkeypatch.setattr(conn, "_start_tts", fake_start_tts)

    # Mock email search: one match from "Alwen Smith".
    async def fake_search(name: str, limit: int = 10) -> list[EmailItem]:
        return [
            EmailItem(
                sender="Alwen Smith",
                subject="Project update",
                body="Hi Alvin, can we meet tomorrow to discuss the project?",
                sender_email="alwen@example.com",
            )
        ]

    monkeypatch.setattr(connection_mod, "search_emails_by_name", fake_search)

    # Mock LLM reply generation.
    async def fake_generate(
        text: str, *, max_tokens=None, temperature=None, messages=None
    ) -> str:
        return "Sure, I can meet tomorrow at 2pm."

    monkeypatch.setattr(llm_service, "generate_response", fake_generate)

    # Mock SMTP send.
    async def fake_send(to_email: str, subject: str, body: str) -> bool:
        return True

    monkeypatch.setattr(connection_mod, "send_email_reply", fake_send)

    asyncio.run(conn._handle_final_utterance("write a reply to alwen", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert len(commands) == 1
    assert commands[0]["intent"] == "email_reply"
    assert commands[0]["slots"]["name"] == "alwen"
    assert commands[0]["slots"]["sender"] == "Alwen Smith"
    assert commands[0]["slots"]["sender_email"] == "alwen@example.com"
    assert commands[0]["slots"]["subject"] == "Project update"
    assert commands[0]["slots"]["matched"] == 1
    assert commands[0]["slots"]["reply_subject"] == "Re: Project update"


def test_email_reply_no_match(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    ws, conn = _connection()

    async def fake_start_tts(text: str, voice: str | None = None) -> None:
        return None

    monkeypatch.setattr(conn, "_start_tts", fake_start_tts)

    async def fake_search(name: str, limit: int = 10) -> list:
        return []

    monkeypatch.setattr(connection_mod, "search_emails_by_name", fake_search)

    asyncio.run(conn._handle_final_utterance("write a reply to alwen", 0.95))

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert len(commands) == 1
    assert commands[0]["intent"] == "email_reply"
    assert commands[0]["slots"]["name"] == "alwen"
    assert commands[0]["slots"]["matched"] == 0


def test_low_confidence_transcript_falls_back_to_the_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "intent_min_confidence", 0.5)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    seen: list[object] = []

    async def fake_stream(
        messages,
        *,
        max_tokens=None,
        temperature=None,
        fallback_text=None,
        tools=None,
        tool_choice=None,
        camera_mode=False,
        model_override=None,
    ):
        seen.append(messages)
        yield ("Sure.", "fake-model")

    # Temporarily disable the echo guard because the fake TTS doesn't invoke it.
    monkeypatch.setattr(settings, "echo_mode", "off")
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_enabled", True)
    monkeypatch.setattr(llm_service, "stream_response", fake_stream)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())

    ws, conn = _connection()

    async def scenario() -> None:
        await conn._handle_final_utterance("stop", 0.2)
        if conn.llm_task is not None:
            await conn.llm_task

    asyncio.run(scenario())

    assert seen, "a low-confidence transcript must not execute a device command"
    assert not [event for event in ws.json if event.get("type") == "command"]


def test_confirmation_is_spoken_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", True)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())
    ws, conn = _connection()

    async def scenario() -> None:
        await conn._handle_final_utterance("mute the speaker", 0.95)
        if conn.tts_task is not None:
            await conn.tts_task

    asyncio.run(scenario())

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "mute"
    assert ws.binary, "the confirmation must be spoken as PCM frames"
    assert [event for event in ws.json if event.get("type") == "tts_end"]


# --------------------------------------------------------------------------- #
# Shutdown command
# --------------------------------------------------------------------------- #
def test_shutdown_sends_command_speaks_and_schedules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())
    monkeypatch.setattr(connection_mod, "_request_shutdown", lambda: None)
    called = []
    monkeypatch.setattr(
        Connection, "_schedule_shutdown", lambda self: called.append(True)
    )
    ws, conn = _connection()

    async def scenario() -> None:
        await conn._handle_final_utterance("alvin goodbye", 0.95)
        if conn.tts_task is not None:
            await conn.tts_task

    asyncio.run(scenario())

    commands = [event for event in ws.json if event.get("type") == "command"]
    assert len(commands) == 1, f"events={ws.json}"
    assert commands[0]["intent"] == "shutdown"
    assert commands[0]["action"] == "shutdown"
    assert called, "server shutdown must be scheduled"
    assert ws.binary, "the shutdown acknowledgement must be synthesized"
    assert [event for event in ws.json if event.get("type") == "tts_end"]


def test_shutdown_cancels_in_progress_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())
    monkeypatch.setattr(connection_mod, "_request_shutdown", lambda: None)
    monkeypatch.setattr(Connection, "_schedule_shutdown", lambda self: None)
    _ws, conn = _connection()

    async def scenario() -> asyncio.Task:
        task = asyncio.create_task(asyncio.sleep(30))
        conn.llm_task = task
        await conn._handle_final_utterance("goodbye", 0.95)
        await asyncio.sleep(0.05)
        return task

    task = asyncio.run(scenario())
    assert task.cancelled(), "an in-progress turn must be aborted by 'goodbye'"


# --------------------------------------------------------------------------- #
# Mic control / audio gating
# --------------------------------------------------------------------------- #
def test_mute_mic_flips_state_signals_client_and_spoke_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(settings, "intent_speak_confirmation", False)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())
    ws, conn = _connection()

    async def _boom(*_args, **_kwargs):
        raise AssertionError("LLM path was taken for a mic-control command")

    monkeypatch.setattr(conn, "_spawn_llm_turn", _boom)

    async def scenario() -> None:
        await conn._handle_final_utterance("mute the mic", 0.95)
        if conn.tts_task is not None:
            await conn.tts_task

    asyncio.run(scenario())

    assert conn.is_muted is True
    commands = [event for event in ws.json if event.get("type") == "command"]
    assert len(commands) == 1, f"events={ws.json}"
    assert commands[0]["intent"] == "mute_mic"
    assert commands[0]["action"] == "disable_stt"
    # Always-confirmed: the hardcoded acknowledgement is spoken even with
    # INTENT_SPEAK_CONFIRMATION off, and shipped to the client in the event.
    assert commands[0]["speak"] == MUTE_RESPONSE_TEXT
    assert ws.binary, "the hardcoded confirmation must be synthesized"
    assert [event for event in ws.json if event.get("type") == "tts_end"]


def test_unmute_mic_restores_state(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())
    ws, conn = _connection()
    conn.is_muted = True

    async def scenario() -> None:
        await conn._handle_final_utterance("unmute", 0.95)
        if conn.tts_task is not None:
            await conn.tts_task

    asyncio.run(scenario())

    assert conn.is_muted is False
    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "unmute_mic"
    assert commands[0]["action"] == "enable_stt"
    assert commands[0]["speak"] == UNMUTE_RESPONSE_TEXT


def test_unmute_request_control_frame_resumes_stt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Option A: the client's local keyword spotter says the user unmuted."""
    _disable_llm(monkeypatch)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())
    ws, conn = _connection()
    conn.is_muted = True

    async def scenario() -> None:
        await conn._on_text(json.dumps({"type": "control", "action": "unmute_request"}))
        if conn.tts_task is not None:
            await conn.tts_task

    asyncio.run(scenario())

    assert conn.is_muted is False
    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "unmute_mic"
    assert commands[0]["action"] == "enable_stt"


def test_unmute_request_control_frame_is_ignored_when_not_muted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    ws, conn = _connection()

    asyncio.run(
        conn._on_text(json.dumps({"type": "control", "action": "unmute_request"}))
    )

    assert conn.is_muted is False
    assert not [event for event in ws.json if event.get("type") == "command"]


def _fake_muted_stt(text: str) -> SimpleNamespace:
    """STT stub whose cloud keyword pass answers ``text``; the full pipeline is
    armed to fail the moment the muted path touches it."""

    async def _cloud_for_muted(audio, language):
        return text, 0.9

    async def _boom(*_args, **_kwargs):
        raise AssertionError("the muted path must never run the full STT pipeline")

    return SimpleNamespace(transcribe_cloud_for_muted=_cloud_for_muted, transcribe_async=_boom)


def _muted_segment() -> _PendingSegment:
    return _PendingSegment(np.zeros(16000, dtype=np.float32), False, True, 7)


def test_muted_final_segment_runs_cloud_keyword_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setattr(connection_mod, "synthesize_stream", _fake_tts())
    ws, conn = _connection()
    conn.stt = _fake_muted_stt("unmute")
    conn.is_muted = True

    async def scenario() -> None:
        await conn._handle_muted_segment(_muted_segment())
        if conn.tts_task is not None:
            await conn.tts_task

    asyncio.run(scenario())

    assert conn.is_muted is False
    commands = [event for event in ws.json if event.get("type") == "command"]
    assert commands and commands[0]["intent"] == "unmute_mic"
    assert commands[0]["action"] == "enable_stt"


def test_muted_final_segment_drops_non_command_transcripts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anything that is not a mic-control command is dropped silently."""
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    conn.stt = _fake_muted_stt("what time is it")
    conn.is_muted = True

    asyncio.run(conn._handle_muted_segment(_muted_segment()))

    assert conn.is_muted is True
    assert not [event for event in ws.json if event.get("type") == "command"]


def test_muted_partial_segments_never_reach_the_cloud_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    ws, conn = _connection()
    conn.stt = _fake_muted_stt("unmute")
    conn.is_muted = True

    segment = _PendingSegment(np.zeros(16000, dtype=np.float32), True, False, 7)
    asyncio.run(conn._handle_muted_segment(segment))

    assert conn.is_muted is True
    assert not [event for event in ws.json if event.get("type") == "command"]


# --------------------------------------------------------------------------- #
# Wake window (connection-level state machine)
# --------------------------------------------------------------------------- #
def _wake_router(window_sec: float, required: bool = True):
    """A minimal stand-in for Connection._handle_final_utterance's wake logic."""
    import time

    from app.intents import route_command

    state = {"until": 0.0}

    def handle(text: str):
        match = route_command(text, 0.9)
        source = "direct"
        if match is None and state["until"] and time.monotonic() < state["until"]:
            match = route_command(text, 0.9, wake_word_ok=True)
            source = "window"
        if match is not None and match.wake_word and window_sec > 0:
            state["until"] = time.monotonic() + window_sec
        return (match.intent, source) if match else None

    return handle, state


def test_wake_window_allows_a_bare_follow_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "wake_word_required", True)
    monkeypatch.setattr(settings, "wake_word_window_sec", 6.0)
    handle, _state = _wake_router(6.0)

    assert handle("alvin turn on the lights") == ("lights_on", "direct")
    # Armed by the previous turn: no wake word needed now.
    assert handle("turn off the lights") == ("lights_off", "window")
    assert handle("set the volume to 30") == ("set_volume", "window")
    # A fresh wake word works too.
    assert handle("alvin stop") == ("stop", "direct")


def test_wake_window_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "wake_word_required", True)
    monkeypatch.setattr(settings, "wake_word_window_sec", 6.0)
    handle, state = _wake_router(6.0)

    handle("alvin stop")
    state["until"] = time_minus_one()  # window already elapsed
    assert handle("turn on the lights") is None


def test_no_wake_window_means_every_command_needs_the_word(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "wake_word_required", True)
    monkeypatch.setattr(settings, "wake_word_window_sec", 0.0)
    handle, _state = _wake_router(0.0)

    assert handle("alvin stop") == ("stop", "direct")
    assert handle("turn on the lights") is None


def time_minus_one() -> float:
    import time

    return time.monotonic() - 1.0
>>>>>>> Stashed changes

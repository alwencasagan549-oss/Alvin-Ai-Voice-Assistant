"""Verification tests for web search tool calling integration."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest

from app.config import settings
from app.llm import LLMService, _check_voice_override, _should_search
from app.web_search import WEB_SEARCH_TOOL_SCHEMA, web_search

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeClient:
    def __init__(self, create) -> None:
        self.chat = NS(completions=NS(create=create))


def _service_with_fake_stream(create) -> LLMService:
    settings.llm_api_key = "fake-key"
    settings.llm_enabled = True
    settings.debug = True
    # Pin the provider chain to the fake Kilo client. Without this the test
    # would hit the configured Cloudflare/NVIDIA provider, which answers with
    # a real (and non-deterministic) reply.
    settings.llm_primary_provider = "kilo"
    settings.llm_use_cf_as_primary = False
    settings.cf_enabled = False
    settings.nvidia_enabled = False

    service = LLMService()
    service._client = _FakeClient(create)
    service._api_key = "fake-key"
    return service


def _chunk(content=None, tool_calls=None) -> NS:
    return NS(choices=[NS(delta=NS(content=content, tool_calls=tool_calls))])


# ---------------------------------------------------------------------------
# Voice override
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("search it for python", 1),
        ("look it up", 1),
        ("google it about AI", 1),
        ("check it out about stocks", 1),
        ("search for python", None),  # No longer triggers - requires "search it"
        ("look for python recipes", None),  # No longer triggers - requires "look it up"
        ("don't search for that", 0),
        ("no search please", 0),
        ("tell me a joke", None),
        ("what is the weather", None),  # No longer auto-search on live info
        ("latest news", None),  # No longer auto-search on live info
    ],
)
def test_voice_override_detection(text, expected):
    assert _check_voice_override(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "What is the weather?",  # No longer auto-search
        "Tell me the latest news",  # No longer auto-search
        "What is the price of bitcoin?",  # No longer auto-search
        "Search for the best pasta recipe",  # Now requires "search it"
    ],
)
def test_live_info_questions_do_not_enable_web_search(text):
    """Live-info questions no longer auto-trigger web search."""
    # These should NOT trigger search anymore - must say "search it" explicitly
    assert _should_search(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "Look it up",  # This is a voice override that SHOULD enable search
        "Google it",  # This is a voice override that SHOULD enable search
    ],
)
def test_voice_overrides_enable_web_search(text):
    """Voice overrides like 'look it up' and 'google it' enable the search tool."""
    assert _should_search(text) is True
    assert _check_voice_override(text) == 1


@pytest.mark.parametrize(
    "text",
    [
        "hello",
        "tell me a joke",
        "I am having a good day",
        "Please turn on the lights",
        "How do I make pasta?",
        "What is the capital of France?",
        "When is the meeting?",
        "What is the weather?",  # No longer auto-search on live info hints
        "Tell me the latest news",  # No longer auto-search on live info hints
    ],
)
def test_conversational_turns_do_not_enable_web_search(text):
    """No automatic triggers - users must say 'search it' explicitly."""
    assert _should_search(text) is False


# ---------------------------------------------------------------------------
# Tool call streaming
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_conversational_turn_does_not_offer_web_search():
    """Ordinary conversation must not expose the search tool to the model."""
    calls = []

    async def fake_create(**kwargs):
        calls.append(kwargs)
        return _stream([_chunk("Sure.")])

    service = _service_with_fake_stream(fake_create)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "tell me a joke"},
    ]

    result = [
        item
        async for item in service.stream_response(
            messages, tools=[WEB_SEARCH_TOOL_SCHEMA], tool_choice="auto"
        )
    ]

    assert result == [("Sure.", settings.llm_model)]
    assert calls[0].get("tools") is None
    assert calls[0].get("tool_choice") is None


@pytest.mark.asyncio
async def test_explicit_search_phrase_allows_web_search_tool():
    """When user says 'search it' explicitly, web-search tool is made available."""
    calls = []

    async def fake_create(messages, **kwargs):
        calls.append(kwargs)
        if messages[-1].get("role") == "tool":
            return _stream([_chunk("Here is the answer.")])
        # LLM decides to search when tool is offered
        tc = NS(
            index=0,
            id="call_question",
            function=NS(
                name="web_search",
                arguments='{"query":"question query","topic":"general"}',
            ),
        )
        return _stream([_chunk(tool_calls=[tc])])

    service = _service_with_fake_stream(fake_create)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "search it for the latest news"},
    ]

    with patch(
        "app.llm.web_search", new_callable=AsyncMock, return_value="Mock result"
    ) as mock_search:
        result = [
            item
            async for item in service.stream_response(
                messages, tools=[WEB_SEARCH_TOOL_SCHEMA], tool_choice="auto"
            )
        ]

    # Tool should be offered when "search it" is explicitly said
    assert calls[0].get("tools") is not None  # Tools are offered
    assert result[0] == (None, "tool_call:web_search")
    mock_search.assert_awaited_once_with("question query", "general")


@pytest.mark.asyncio
async def test_direct_answer_when_llm_does_not_call_tool():
    """LLM returns text without tool calls -> answer directly."""

    async def fake_create(**_kwargs):
        return _stream([_chunk("Paris is the capital of France.")])

    service = _service_with_fake_stream(fake_create)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "What is the capital of France?"},
    ]

    result = []
    async for sentence, model in service.stream_response(
        messages, tools=[WEB_SEARCH_TOOL_SCHEMA], tool_choice="auto"
    ):
        result.append((sentence, model))

    assert len(result) == 1
    assert result[0][0] == "Paris is the capital of France."


@pytest.mark.asyncio
async def test_look_it_up_phrase_allows_web_search():
    """When user says 'look it up' explicitly, web-search tool is made available."""

    async def fake_create(messages, **_kwargs):
        last_msg = messages[-1]
        if last_msg.get("role") == "tool":
            return _stream([_chunk("Here is what I found.")])
        tc = NS(
            index=0,
            id="call_123",
            function=NS(name="web_search", arguments='{"query":"test query","topic":"general"}'),
        )
        return _stream([_chunk(tool_calls=[tc])])

    service = _service_with_fake_stream(fake_create)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "look it up about Python"},
    ]

    with patch("app.llm.web_search", new_callable=AsyncMock, return_value="Mock result") as mock_search:
        result = []
        async for sentence, model in service.stream_response(
            messages, tools=[WEB_SEARCH_TOOL_SCHEMA], tool_choice="auto"
        ):
            result.append((sentence, model))

    # Should get: tool_call marker + final answer
    assert result[0][0] is None
    assert result[0][1] == "tool_call:web_search"
    mock_search.assert_called_once_with("test query", "general")


@pytest.mark.asyncio
async def test_google_it_phrase_allows_web_search():
    """When user says 'google it' explicitly, web-search tool is made available."""

    async def fake_create(messages, **_kwargs):
        last_msg = messages[-1]
        if last_msg.get("role") == "tool":
            return _stream([_chunk("Found it.")])
        tc = NS(
            index=0,
            id="call_456",
            function=NS(name="web_search", arguments='{"query":"another query","topic":"general"}'),
        )
        return _stream([_chunk(tool_calls=[tc])])

    service = _service_with_fake_stream(fake_create)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "google it about React"},
    ]

    with patch("app.llm.web_search", new_callable=AsyncMock, return_value="Mock result") as mock_search:
        result = []
        async for sentence, model in service.stream_response(
            messages, tools=[WEB_SEARCH_TOOL_SCHEMA], tool_choice="auto"
        ):
            result.append((sentence, model))

    # Should get: tool_call marker + final answer
    assert result[0][0] is None
    assert result[0][1] == "tool_call:web_search"
    mock_search.assert_called_once_with("another query", "general")


@pytest.mark.asyncio
async def test_disable_search_voice_override():
    """'don't search' disables tools for the first round."""

    call_count = 0

    async def fake_create(messages, **_kwargs):
        nonlocal call_count
        call_count += 1
        tool_choice = _kwargs.get("tool_choice", "auto")
        if tool_choice == "none" or (isinstance(tool_choice, str) and tool_choice == "none"):
            return _stream([_chunk("Paris is the capital.")])
        if call_count == 1:
            # First round with tools disabled should just answer
            return _stream([_chunk("Paris is the capital.")])
        return _stream([_chunk("Done.")])

    service = _service_with_fake_stream(fake_create)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "don't search, what is the capital of France?"},
    ]

    result = []
    async for sentence, model in service.stream_response(
        messages, tools=[WEB_SEARCH_TOOL_SCHEMA], tool_choice="auto"
    ):
        result.append((sentence, model))

    assert len(result) == 1
    assert result[0][0] == "Paris is the capital."


@pytest.mark.asyncio
async def test_search_failure_returns_error_message():
    """When both Tavily and DuckDuckGo fail, web_search returns SEARCH_FAILED."""

    async def fake_create(messages, **_kwargs):
        last_msg = messages[-1]
        if last_msg.get("role") == "tool":
            return _stream([_chunk("I couldn't search the web right now.")])
        tc = NS(
            index=0,
            id="call_fail",
            function=NS(name="web_search", arguments='{"query":"test","topic":"general"}'),
        )
        return _stream([_chunk(tool_calls=[tc])])

    service = _service_with_fake_stream(fake_create)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "search it for the test result"},
    ]

    with patch("app.llm.web_search", new_callable=AsyncMock, return_value="SEARCH_FAILED: web search is unavailable right now.") as mock_search:
        result = []
        async for sentence, model in service.stream_response(
            messages, tools=[WEB_SEARCH_TOOL_SCHEMA], tool_choice="auto"
        ):
            result.append((sentence, model))

    assert len(result) == 2
    assert result[0][0] is None
    assert result[0][1] == "tool_call:web_search"
    # Second round: LLM sees the search failure and should answer
    assert "search" in result[1][0].lower() or "unavailable" in result[1][0].lower()


def _stream(pieces):
    async def gen():
        for piece in pieces:
            yield piece
    return gen()
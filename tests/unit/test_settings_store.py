"""Unit tests for the dashboard settings store.

The store is the contract between the React control plane and the running
assistant: it redacts secrets, validates and applies live edits, and mirrors
them into ``.env``. These tests never touch the real ``.env``; every write uses
a temporary file.
"""

from __future__ import annotations

import json
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config import settings
from app.settings_store import (
    FIELD_MAP,
    SettingsValidationError,
    _format_env,
    apply_updates,
    auth_matches,
    get_payload,
    persist_env,
    probe_brain,
)

_RESTORE_KEYS = (
    "api_key",
    "cf_model",
    "debug",
    "llm_primary_provider",
    "llm_temperature",
    "log_level",
    "nvidia_api_key",
)


@pytest.fixture
def clean_runtime():
    """Restore global settings and env vars mutated by ``apply_updates``."""
    saved_settings = {key: getattr(settings, key) for key in _RESTORE_KEYS}
    saved_env = {
        FIELD_MAP[key].env: os.environ.get(FIELD_MAP[key].env)
        for key in _RESTORE_KEYS
    }
    yield
    for key, value in saved_settings.items():
        setattr(settings, key, value)
    for key, value in saved_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def test_payload_covers_every_field_and_redacts_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "nvidia_api_key", "super-secret-value")
    payload = get_payload()

    assert set(payload["fields"]) == set(FIELD_MAP)
    assert payload["env_file"] == ".env"
    assert [group["id"] for group in payload["groups"]] == [
        "brain",
        "voice",
        "behavior",
        "system",
    ]
    secret = payload["fields"]["nvidia_api_key"]
    assert secret["value"] is None
    assert secret["configured"] is True
    assert "super-secret-value" not in json.dumps(payload)


def test_payload_reports_missing_secret_as_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "nvidia_api_key", "")
    payload = get_payload()

    secret = payload["fields"]["nvidia_api_key"]
    assert secret["value"] is None
    assert secret["configured"] is False


def test_auth_matches_uses_the_configured_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "api_key", "")
    assert auth_matches(None) is True
    assert auth_matches("anything") is True

    monkeypatch.setattr(settings, "api_key", "token-123")
    assert auth_matches("token-123") is True
    assert auth_matches("token-124") is False
    assert auth_matches("") is False
    assert auth_matches(None) is False


def test_format_env_quotes_whitespace_and_newlines() -> None:
    assert _format_env(True) == "true"
    assert _format_env(False) == "false"
    assert _format_env("plain") == "plain"
    assert _format_env("two words") == '"two words"'
    assert _format_env("line\nbreak") == '"line\\nbreak"'
    assert _format_env('a "quote"') == '"a \\"quote\\""'


def test_persist_env_updates_in_place_and_appends(tmp_path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# keep this comment\nCF_MODEL=old/model\nOTHER_SETTING=untouched\n",
        encoding="utf-8",
    )

    persist_env({"CF_MODEL": "new/model", "NVIDIA_MODEL": "nvidia/model"}, path=env_file)

    content = env_file.read_text(encoding="utf-8")
    assert "# keep this comment" in content
    assert "CF_MODEL=new/model" in content
    assert "NVIDIA_MODEL=nvidia/model" in content
    assert "OTHER_SETTING=untouched" in content
    assert "CF_MODEL=old/model" not in content


@pytest.mark.asyncio
async def test_apply_updates_rejects_unknown_and_invalid_values(
    clean_runtime,
) -> None:
    original = settings.llm_temperature

    with pytest.raises(SettingsValidationError) as exc_info:
        await apply_updates(
            {
                "not_a_setting": 1,
                "llm_temperature": 9.0,
                "llm_primary_provider": "bogus",
                "llm_max_tokens": 12,
            },
            reset_runtime=False,
        )

    assert set(exc_info.value.errors) == {
        "not_a_setting",
        "llm_temperature",
        "llm_primary_provider",
        "llm_max_tokens",
    }
    assert settings.llm_temperature == original


@pytest.mark.asyncio
async def test_apply_updates_applies_live_and_persists(
    clean_runtime, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "llm_temperature", 0.4)
    monkeypatch.setattr(settings, "debug", False)
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_TEMPERATURE=0.4\n", encoding="utf-8")
    before_revision = get_payload()["revision"]

    result = await apply_updates(
        {"llm_temperature": 0.9, "debug": "yes"},
        env_path=env_file,
        reset_runtime=False,
    )

    assert settings.llm_temperature == 0.9
    assert settings.debug is True
    assert result["updated"] == ["debug", "llm_temperature"]
    assert result["restart_required"] == []
    assert result["settings"]["fields"]["llm_temperature"]["value"] == 0.9
    assert result["settings"]["revision"] == before_revision + 1
    content = env_file.read_text(encoding="utf-8")
    assert "LLM_TEMPERATURE=0.9" in content
    assert "DEBUG=true" in content


@pytest.mark.asyncio
async def test_blank_secret_is_left_alone_and_null_clears_it(
    clean_runtime, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "nvidia_api_key", "stored-key")
    env_file = tmp_path / ".env"
    env_file.write_text("NVIDIA_API_KEY=stored-key\n", encoding="utf-8")

    kept = await apply_updates(
        {"nvidia_api_key": ""},
        env_path=env_file,
        reset_runtime=False,
    )
    assert settings.nvidia_api_key == "stored-key"
    assert kept["updated"] == []
    assert "NVIDIA_API_KEY=stored-key" in env_file.read_text(encoding="utf-8")

    cleared = await apply_updates(
        {"nvidia_api_key": None},
        env_path=env_file,
        reset_runtime=False,
    )
    assert settings.nvidia_api_key == ""
    assert cleared["updated"] == ["nvidia_api_key"]
    assert "NVIDIA_API_KEY=\n" in env_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_clearing_the_api_key_warns_that_auth_is_off(
    clean_runtime, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "api_key", "secret")

    result = await apply_updates(
        {"api_key": None},
        env_path=tmp_path / ".env",
        reset_runtime=False,
    )

    assert settings.api_key == ""
    assert any("authentication is now disabled" in warning for warning in result["warnings"])


@pytest.mark.asyncio
async def test_probe_brain_reports_when_no_provider_is_ready() -> None:
    fake = MagicMock()
    fake.enabled = False
    fake.nvidia_enabled = False
    fake.cf_enabled = False

    with patch("app.llm.llm_service", fake):
        result = await probe_brain("hello")

    assert result["ok"] is False
    assert result["provider"] == "none"
    assert "No brain provider" in result["error"]


@pytest.mark.asyncio
async def test_probe_brain_returns_the_live_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = MagicMock()
    fake.enabled = True
    fake.primary_provider = "kilo"
    fake.generate_response = AsyncMock(return_value="  Brain online.  ")
    monkeypatch.setattr(settings, "llm_model", "test/model")

    with patch("app.llm.llm_service", fake):
        result = await probe_brain("ping")

    assert result["ok"] is True
    assert result["reply"] == "Brain online."
    assert result["provider"] == "kilo"
    assert result["model"] == "test/model"
    assert result["latency_ms"] >= 0

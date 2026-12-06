<<<<<<< Updated upstream
"""Unit tests for the main FastAPI app (lifespan, health, WebSocket endpoint)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import cloud_primary_enabled


class _FakeHeaders(dict):
    """Minimal ``Headers``-alike for :func:`app.connection.verify_token`."""

    def get(self, key: str, default=None):
        return super().get(key.lower(), default)


class _FakeWebSocket:
    """Enough of a Starlette WebSocket to drive the admission path."""

    def __init__(self, headers: dict[str, str] | None = None) -> None:
        self.headers = _FakeHeaders({k.lower(): v for k, v in (headers or {}).items()})
        self.query_params: dict[str, str] = {}
        self.accepted = False

    async def accept(self) -> None:
        self.accepted = True


def test_cloud_primary_enabled_without_cf_stt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cloud_primary_enabled should return False when CF_STT_ENABLED is not set."""
    monkeypatch.setattr("app.main.settings.cf_stt_enabled", False)
    monkeypatch.setattr("app.main.settings.cf_stt_use_as_primary", True)
    assert cloud_primary_enabled() is False


def test_cloud_primary_enabled_when_cf_stt_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cloud_primary_enabled should return True when CF_STT is enabled and primary."""
    monkeypatch.setattr("app.main.settings.cf_stt_enabled", True)
    monkeypatch.setattr("app.main.settings.cf_stt_use_as_primary", True)
    assert cloud_primary_enabled() is True


def test_cloud_primary_disabled_when_cf_stt_not_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cloud_primary_enabled should return False when CF_STT is enabled but not primary."""
    monkeypatch.setattr("app.main.settings.cf_stt_enabled", True)
    monkeypatch.setattr("app.main.settings.cf_stt_use_as_primary", False)
    assert cloud_primary_enabled() is False


@pytest.mark.asyncio
async def test_health_endpoint_returns_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    """Health endpoint should return status OK with expected fields."""
    from app.main import app

    # Mock stt_service
    with patch("app.main.stt_service") as mock_stt:
        mock_stt.is_ready = True

        client = TestClient(app)
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "provider" in data
        assert "model" in data
        assert "fallback_model" in data
        assert "fallback_ready" in data
        assert "ready" in data
        assert "language" in data
        assert "tts_voice" in data
        assert "auth_required" in data
        assert "active_connections" in data
        assert "max_connections" in data
        assert "llm" in data
        assert "intents" in data


@pytest.mark.asyncio
async def test_health_does_not_publish_speaker_similarity_threshold() -> None:
    from app.main import app

    client = TestClient(app)
    response = client.get("/health")

    assert response.status_code == 200
    assert "similarity_threshold" not in response.json()["speaker"]


@pytest.mark.asyncio
async def test_health_endpoint_shows_starting_when_not_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Health endpoint should return 'starting' when STT service not ready."""
    from app.main import app

    with patch("app.main.stt_service") as mock_stt:
        mock_stt.is_ready = False

        client = TestClient(app)
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "starting"
        assert data["ready"] is False


@pytest.mark.asyncio
async def test_websocket_rejects_unauthorized(monkeypatch: pytest.MonkeyPatch) -> None:
    """WebSocket should reject connections when API_KEY is set but token is missing.

    The endpoint function is called directly with a fake socket rather than
    through ``TestClient``: the installed Starlette 1.x requires the httpx2
    transport, and ``TestClient.websocket_connect`` deadlocks with the httpx
    build in this environment. ``tests/integration/test_ws_admission.py``
    covers this handshake against a real uvicorn subprocess.
    """
    from fastapi import WebSocketException

    from app.main import settings, ws_transcribe

    # ``auth_required`` is derived from ``api_key``, so setting the key is
    # enough (the property itself is read-only).
    monkeypatch.setattr(settings, "api_key", "secret")
    assert settings.auth_required is True

    ws = _FakeWebSocket(headers={})

    with pytest.raises(WebSocketException) as exc_info:
        await ws_transcribe(ws)

    assert exc_info.value.code == 1008
    # A rejected handshake must not accept the socket first.
    assert ws.accepted is False


@pytest.mark.asyncio
async def test_websocket_accepts_authorized(monkeypatch: pytest.MonkeyPatch) -> None:
    """WebSocket should accept connections with correct token."""
    from app.main import settings, ws_transcribe

    monkeypatch.setattr(settings, "api_key", "secret")

    ws = _FakeWebSocket(headers={"Authorization": "Bearer secret"})

    with (
        patch("app.main.Connection") as mock_conn_class,
        patch("app.main.manager") as mock_manager,
    ):
        mock_conn_class.return_value.run = AsyncMock()
        mock_manager.connect = AsyncMock()
        mock_manager.disconnect = MagicMock()

        await ws_transcribe(ws)

        mock_manager.connect.assert_called_once()
        mock_manager.disconnect.assert_called_once()
        # Admitted clients proceed into the Connection state machine.
        mock_conn_class.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_warms_up_cloud_stt_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan should warm up Cloudflare STT when CF_STT_ENABLED and CF_STT_WARMUP are True."""
    from app.main import app, lifespan

    monkeypatch.setattr("app.main.settings.cf_stt_enabled", True)
    monkeypatch.setattr("app.main.settings.cf_stt_warmup", True)

    with patch("app.main.stt_service") as mock_stt:
        mock_stt.warm_up_cloud = AsyncMock(return_value=True)
        mock_stt.shutdown = AsyncMock()

        async with lifespan(app):
            pass

        mock_stt.warm_up_cloud.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_skips_cloud_stt_warmup_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan should skip Cloudflare STT warmup when CF_STT_ENABLED is False."""
    from app.main import app, lifespan

    monkeypatch.setattr("app.main.settings.cf_stt_enabled", False)
    monkeypatch.setattr("app.main.settings.cf_stt_warmup", True)

    with patch("app.main.stt_service") as mock_stt:
        mock_stt.warm_up_cloud = AsyncMock(return_value=True)
        mock_stt.shutdown = AsyncMock()

        async with lifespan(app):
            pass

        mock_stt.warm_up_cloud.assert_not_called()


@pytest.mark.asyncio
async def test_lifespan_warms_up_tts_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan should warm up TTS when TTS_WARMUP is True."""
    from app.main import app, lifespan

    monkeypatch.setattr("app.main.settings.tts_warmup", True)
    # Disable CF STT to avoid warm_up_cloud being called
    monkeypatch.setattr("app.main.settings.cf_stt_enabled", False)

    with (
        patch("app.main.tts_warm_up", new_callable=AsyncMock) as mock_tts_warm,
        patch("app.main.stt_service") as mock_stt,
    ):
        # The lifespan wraps these in asyncio.create_task / awaits them, so they
        # must be awaitable.
        mock_tts_warm.return_value = True
        mock_stt.shutdown = AsyncMock()

        async with lifespan(app):
            pass

        mock_tts_warm.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_warms_up_llm_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan should warm up LLM when LLM_WARMUP is True and LLM enabled."""
    from app.main import app, lifespan

    monkeypatch.setattr("app.main.settings.llm_enabled", True)
    monkeypatch.setattr("app.main.settings.llm_warmup", True)
    # ``llm_service.enabled`` is a read-only property derived from the key.
    monkeypatch.setattr("app.main.settings.llm_api_key", "test-key")

    with patch("app.main.llm_service") as mock_llm:
        mock_llm.enabled = True
        mock_llm.warm_up = AsyncMock(return_value=True)
        mock_llm.shutdown = AsyncMock()

        async with lifespan(app):
            pass

        mock_llm.warm_up.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_cancels_warmup_tasks_on_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan should cancel warmup tasks on shutdown."""
    from app.main import app, lifespan

    with (
        patch("app.main.stt_service") as mock_stt,
        patch("app.main.tts_warm_up"),
        patch("app.main.llm_service") as mock_llm,
    ):
        mock_stt.warm_up_cloud = AsyncMock()
        mock_stt.shutdown = AsyncMock()
        mock_llm.enabled = True
        mock_llm.warm_up = AsyncMock()
        mock_llm.shutdown = AsyncMock()

        async with lifespan(app):
            pass

        mock_stt.shutdown.assert_called_once()
        mock_llm.shutdown.assert_called_once()


# --- settings control-plane endpoints ------------------------------------- #


def test_settings_endpoint_requires_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    """The settings payload is gated by the same token as the WebSocket."""
    from app.main import app

    monkeypatch.setattr("app.main.settings.api_key", "secret")
    client = TestClient(app)

    assert client.get("/api/settings").status_code == 401
    assert client.get("/api/settings", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/settings", headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/api/settings", headers={"Authorization": "Bearer secret"}).status_code == 200
    assert client.get("/api/settings?token=secret").status_code == 200


def test_settings_payload_never_returns_secret_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import app

    monkeypatch.setattr("app.main.settings.api_key", "secret")
    monkeypatch.setattr("app.main.settings.cf_api_key", "cf-secret-value")
    client = TestClient(app)

    response = client.get("/api/settings", headers={"X-API-Key": "secret"})

    assert response.status_code == 200
    data = response.json()
    assert data["fields"]["cf_api_key"]["value"] is None
    assert data["fields"]["cf_api_key"]["configured"] is True
    assert "cf-secret-value" not in response.text


def test_write_settings_forwards_values_and_returns_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import app

    monkeypatch.setattr("app.main.settings.api_key", "secret")
    result = {
        "settings": {"revision": 2},
        "updated": ["llm_temperature"],
        "restart_required": [],
        "warnings": [],
    }
    client = TestClient(app)

    assert client.put("/api/settings", json={"values": {"llm_temperature": 0.5}}).status_code == 401

    with patch("app.main.apply_updates", new=AsyncMock(return_value=result)) as apply:
        response = client.put(
            "/api/settings",
            json={"values": {"llm_temperature": 0.5}},
            headers={"X-API-Key": "secret"},
        )

    assert response.status_code == 200
    assert response.json() == result
    apply.assert_awaited_once_with({"llm_temperature": 0.5})


def test_write_settings_returns_field_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import app
    from app.settings_store import SettingsValidationError

    monkeypatch.setattr("app.main.settings.api_key", "")
    client = TestClient(app)
    failure = SettingsValidationError({"llm_temperature": "must be at most 2"})

    with patch("app.main.apply_updates", new=AsyncMock(side_effect=failure)):
        response = client.put("/api/settings", json={"values": {"llm_temperature": 9}})

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["errors"] == {"llm_temperature": "must be at most 2"}


def test_brain_test_forwards_the_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import app

    monkeypatch.setattr("app.main.settings.api_key", "")
    probe_result = {
        "ok": True,
        "reply": "Brain online.",
        "provider": "cf",
        "model": "@cf/meta/llama",
        "latency_ms": 12.3,
    }
    client = TestClient(app)

    with patch("app.main.probe_brain", new=AsyncMock(return_value=probe_result)) as probe:
        response = client.post("/api/brain/test", json={"prompt": "Are you there?"})

    assert response.status_code == 200
    assert response.json() == probe_result
    probe.assert_awaited_once_with("Are you there?")


def test_metrics_endpoint_includes_connections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import app

    monkeypatch.setattr("app.main.settings.api_key", "")
    monkeypatch.setattr("app.main.settings.max_connections", 7)
    client = TestClient(app)

    with patch("app.main.manager") as mock_manager:
        mock_manager.active_count = 2
        response = client.get("/api/metrics")

    assert response.status_code == 200
    data = response.json()
    assert data["connections"] == 2
    assert data["max_connections"] == 7
=======
"""Unit tests for the main FastAPI app (lifespan, health, WebSocket endpoint)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import cloud_primary_enabled


class _FakeHeaders(dict):
    """Minimal ``Headers``-alike for :func:`app.connection.verify_token`."""

    def get(self, key: str, default=None):
        return super().get(key.lower(), default)


class _FakeWebSocket:
    """Enough of a Starlette WebSocket to drive the admission path."""

    def __init__(self, headers: dict[str, str] | None = None) -> None:
        self.headers = _FakeHeaders({k.lower(): v for k, v in (headers or {}).items()})
        self.query_params: dict[str, str] = {}
        self.accepted = False

    async def accept(self) -> None:
        self.accepted = True


def test_cloud_primary_enabled_without_cf_stt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cloud_primary_enabled should return False when CF_STT_ENABLED is not set."""
    monkeypatch.setattr("app.main.settings.cf_stt_enabled", False)
    monkeypatch.setattr("app.main.settings.cf_stt_use_as_primary", True)
    assert cloud_primary_enabled() is False


def test_cloud_primary_enabled_when_cf_stt_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cloud_primary_enabled should return True when CF_STT is enabled and primary."""
    monkeypatch.setattr("app.main.settings.cf_stt_enabled", True)
    monkeypatch.setattr("app.main.settings.cf_stt_use_as_primary", True)
    assert cloud_primary_enabled() is True


def test_cloud_primary_disabled_when_cf_stt_not_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cloud_primary_enabled should return False when CF_STT is enabled but not primary."""
    monkeypatch.setattr("app.main.settings.cf_stt_enabled", True)
    monkeypatch.setattr("app.main.settings.cf_stt_use_as_primary", False)
    assert cloud_primary_enabled() is False


@pytest.mark.asyncio
async def test_health_endpoint_returns_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    """Health endpoint should return status OK with expected fields."""
    from app.main import app

    # Mock stt_service
    with patch("app.main.stt_service") as mock_stt:
        mock_stt.is_ready = True

        client = TestClient(app)
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "provider" in data
        assert "model" in data
        assert "fallback_model" in data
        assert "fallback_ready" in data
        assert "ready" in data
        assert "language" in data
        assert "tts_voice" in data
        assert "auth_required" in data
        assert "active_connections" in data
        assert "max_connections" in data
        assert "llm" in data
        assert "intents" in data


@pytest.mark.asyncio
async def test_health_does_not_publish_speaker_similarity_threshold() -> None:
    from app.main import app

    client = TestClient(app)
    response = client.get("/health")

    assert response.status_code == 200
    assert "similarity_threshold" not in response.json()["speaker"]


@pytest.mark.asyncio
async def test_health_endpoint_shows_starting_when_not_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Health endpoint should return 'starting' when STT service not ready."""
    from app.main import app

    with patch("app.main.stt_service") as mock_stt:
        mock_stt.is_ready = False

        client = TestClient(app)
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "starting"
        assert data["ready"] is False


@pytest.mark.asyncio
async def test_websocket_rejects_unauthorized(monkeypatch: pytest.MonkeyPatch) -> None:
    """WebSocket should reject connections when API_KEY is set but token is missing.

    The endpoint function is called directly with a fake socket rather than
    through ``TestClient``: the installed Starlette 1.x requires the httpx2
    transport, and ``TestClient.websocket_connect`` deadlocks with the httpx
    build in this environment. ``tests/integration/test_ws_admission.py``
    covers this handshake against a real uvicorn subprocess.
    """
    from fastapi import WebSocketException

    from app.main import settings, ws_transcribe

    # ``auth_required`` is derived from ``api_key``, so setting the key is
    # enough (the property itself is read-only).
    monkeypatch.setattr(settings, "api_key", "secret")
    assert settings.auth_required is True

    ws = _FakeWebSocket(headers={})

    with pytest.raises(WebSocketException) as exc_info:
        await ws_transcribe(ws)

    assert exc_info.value.code == 1008
    # A rejected handshake must not accept the socket first.
    assert ws.accepted is False


@pytest.mark.asyncio
async def test_websocket_accepts_authorized(monkeypatch: pytest.MonkeyPatch) -> None:
    """WebSocket should accept connections with correct token."""
    from app.main import settings, ws_transcribe

    monkeypatch.setattr(settings, "api_key", "secret")

    ws = _FakeWebSocket(headers={"Authorization": "Bearer secret"})

    with (
        patch("app.main.Connection") as mock_conn_class,
        patch("app.main.manager") as mock_manager,
    ):
        mock_conn_class.return_value.run = AsyncMock()
        mock_manager.connect = AsyncMock()
        mock_manager.disconnect = MagicMock()

        await ws_transcribe(ws)

        mock_manager.connect.assert_called_once()
        mock_manager.disconnect.assert_called_once()
        # Admitted clients proceed into the Connection state machine.
        mock_conn_class.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_warms_up_cloud_stt_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan should warm up Cloudflare STT when CF_STT_ENABLED and CF_STT_WARMUP are True."""
    from app.main import app, lifespan

    monkeypatch.setattr("app.main.settings.cf_stt_enabled", True)
    monkeypatch.setattr("app.main.settings.cf_stt_warmup", True)

    with patch("app.main.stt_service") as mock_stt:
        mock_stt.warm_up_cloud = AsyncMock(return_value=True)
        mock_stt.shutdown = AsyncMock()

        async with lifespan(app):
            pass

        mock_stt.warm_up_cloud.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_skips_cloud_stt_warmup_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan should skip Cloudflare STT warmup when CF_STT_ENABLED is False."""
    from app.main import app, lifespan

    monkeypatch.setattr("app.main.settings.cf_stt_enabled", False)
    monkeypatch.setattr("app.main.settings.cf_stt_warmup", True)

    with patch("app.main.stt_service") as mock_stt:
        mock_stt.warm_up_cloud = AsyncMock(return_value=True)
        mock_stt.shutdown = AsyncMock()

        async with lifespan(app):
            pass

        mock_stt.warm_up_cloud.assert_not_called()


@pytest.mark.asyncio
async def test_lifespan_warms_up_tts_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan should warm up TTS when TTS_WARMUP is True."""
    from app.main import app, lifespan

    monkeypatch.setattr("app.main.settings.tts_warmup", True)
    # Disable CF STT to avoid warm_up_cloud being called
    monkeypatch.setattr("app.main.settings.cf_stt_enabled", False)

    with (
        patch("app.main.tts_warm_up", new_callable=AsyncMock) as mock_tts_warm,
        patch("app.main.stt_service") as mock_stt,
    ):
        # The lifespan wraps these in asyncio.create_task / awaits them, so they
        # must be awaitable.
        mock_tts_warm.return_value = True
        mock_stt.shutdown = AsyncMock()

        async with lifespan(app):
            pass

        mock_tts_warm.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_warms_up_llm_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan should warm up LLM when LLM_WARMUP is True and LLM enabled."""
    from app.main import app, lifespan

    monkeypatch.setattr("app.main.settings.llm_enabled", True)
    monkeypatch.setattr("app.main.settings.llm_warmup", True)
    # ``llm_service.enabled`` is a read-only property derived from the key.
    monkeypatch.setattr("app.main.settings.llm_api_key", "test-key")

    with patch("app.main.llm_service") as mock_llm:
        mock_llm.enabled = True
        mock_llm.warm_up = AsyncMock(return_value=True)
        mock_llm.shutdown = AsyncMock()

        async with lifespan(app):
            pass

        mock_llm.warm_up.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_cancels_warmup_tasks_on_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan should cancel warmup tasks on shutdown."""
    from app.main import app, lifespan

    with (
        patch("app.main.stt_service") as mock_stt,
        patch("app.main.tts_warm_up"),
        patch("app.main.llm_service") as mock_llm,
    ):
        mock_stt.warm_up_cloud = AsyncMock()
        mock_stt.shutdown = AsyncMock()
        mock_llm.enabled = True
        mock_llm.warm_up = AsyncMock()
        mock_llm.shutdown = AsyncMock()

        async with lifespan(app):
            pass

        mock_stt.shutdown.assert_called_once()
        mock_llm.shutdown.assert_called_once()


# --- settings control-plane endpoints ------------------------------------- #


def test_settings_endpoint_requires_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    """The settings payload is gated by the same token as the WebSocket."""
    from app.main import app

    monkeypatch.setattr("app.main.settings.api_key", "secret")
    client = TestClient(app)

    assert client.get("/api/settings").status_code == 401
    assert client.get("/api/settings", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/settings", headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/api/settings", headers={"Authorization": "Bearer secret"}).status_code == 200
    assert client.get("/api/settings?token=secret").status_code == 200


def test_settings_payload_never_returns_secret_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import app

    monkeypatch.setattr("app.main.settings.api_key", "secret")
    monkeypatch.setattr("app.main.settings.cf_api_key", "cf-secret-value")
    client = TestClient(app)

    response = client.get("/api/settings", headers={"X-API-Key": "secret"})

    assert response.status_code == 200
    data = response.json()
    assert data["fields"]["cf_api_key"]["value"] is None
    assert data["fields"]["cf_api_key"]["configured"] is True
    assert "cf-secret-value" not in response.text


def test_write_settings_forwards_values_and_returns_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import app

    monkeypatch.setattr("app.main.settings.api_key", "secret")
    result = {
        "settings": {"revision": 2},
        "updated": ["llm_temperature"],
        "restart_required": [],
        "warnings": [],
    }
    client = TestClient(app)

    assert client.put("/api/settings", json={"values": {"llm_temperature": 0.5}}).status_code == 401

    with patch("app.main.apply_updates", new=AsyncMock(return_value=result)) as apply:
        response = client.put(
            "/api/settings",
            json={"values": {"llm_temperature": 0.5}},
            headers={"X-API-Key": "secret"},
        )

    assert response.status_code == 200
    assert response.json() == result
    apply.assert_awaited_once_with({"llm_temperature": 0.5})


def test_write_settings_returns_field_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import app
    from app.settings_store import SettingsValidationError

    monkeypatch.setattr("app.main.settings.api_key", "")
    client = TestClient(app)
    failure = SettingsValidationError({"llm_temperature": "must be at most 2"})

    with patch("app.main.apply_updates", new=AsyncMock(side_effect=failure)):
        response = client.put("/api/settings", json={"values": {"llm_temperature": 9}})

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["errors"] == {"llm_temperature": "must be at most 2"}


def test_brain_test_forwards_the_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import app

    monkeypatch.setattr("app.main.settings.api_key", "")
    probe_result = {
        "ok": True,
        "reply": "Brain online.",
        "provider": "cf",
        "model": "@cf/meta/llama",
        "latency_ms": 12.3,
    }
    client = TestClient(app)

    with patch("app.main.probe_brain", new=AsyncMock(return_value=probe_result)) as probe:
        response = client.post("/api/brain/test", json={"prompt": "Are you there?"})

    assert response.status_code == 200
    assert response.json() == probe_result
    probe.assert_awaited_once_with("Are you there?")


def test_metrics_endpoint_includes_connections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import app

    monkeypatch.setattr("app.main.settings.api_key", "")
    monkeypatch.setattr("app.main.settings.max_connections", 7)
    client = TestClient(app)

    with patch("app.main.manager") as mock_manager:
        mock_manager.active_count = 2
        response = client.get("/api/metrics")

    assert response.status_code == 200
    data = response.json()
    assert data["connections"] == 2
    assert data["max_connections"] == 7
>>>>>>> Stashed changes
    assert {"uptime_sec", "counters", "llm", "stt", "errors"} <= set(data)
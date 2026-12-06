<<<<<<< Updated upstream
"""Alvin real-time WebSocket Speech-to-Text service.

Exposes:

* ``GET  /health``         - readiness/liveness probe.
* ``WS   /ws/transcribe``     - real-time PCM audio -> JSON transcription events.

WebSocket output events:

* ``{transcript, is_partial, is_final, confidence}`` — STT result.
* ``{type: "llm_response", text, model}`` — LLM reply (when LLM is enabled).
* ``{type: "llm_error", error}`` — LLM failure (speaks transcript as fallback).
* ``{type: "tts_end", ...}`` / ``{type: "tts_error", ...}`` — synthesis events.

Run with::

    uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .audio_pool import shutdown_pools
from .briefing import briefing_service
from .config import settings
from .connection import Connection, manager, verify_token
from .llm import llm_service
from .metrics import metrics
from .intents import SUPPORTED_INTENTS
from .settings_store import (
    SettingsValidationError,
    apply_updates,
    auth_matches,
    get_payload,
    probe_brain,
)
from .speaker import get_speaker_service, shutdown_speaker_service
from .stt import stt_service
from .tts import warm_up as tts_warm_up
from .vad import VADStreamDetector

log = logging.getLogger("alvin")

# uvicorn only configures its own loggers, so app messages (readiness line, warm-up
# results, failover warnings) would be swallowed by the "no handler" fallback.
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )


def cloud_primary_enabled() -> bool:
    """True when Cloudflare STT is enabled as primary."""
    return settings.cf_stt_enabled and settings.cf_stt_use_as_primary


class SettingsUpdateBody(BaseModel):
    """Batch of setting changes submitted by the dashboard."""

    values: dict[str, Any]


class BrainTestBody(BaseModel):
    """Optional prompt for the live brain probe."""

    prompt: str | None = None


def require_api_auth(request: Request) -> None:
    """Reject settings/metrics requests when WebSocket auth is enabled.

    Accepts the same tokens as the WebSocket endpoint (``X-API-Key``,
    ``Authorization: Bearer``, or ``?token=``) so the dashboard can bootstrap
    with ``VITE_API_KEY``.
    """
    if not settings.auth_required:
        return
    supplied = request.headers.get("x-api-key")
    if not supplied:
        authorization = request.headers.get("authorization", "")
        if authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
    if not supplied:
        supplied = request.query_params.get("token")
    if not auth_matches(supplied):
        raise HTTPException(status_code=401, detail="unauthorized")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Prime both providers off the critical path so the first real turn does not
    # pay TCP + TLS (STT) or the first edge-tts request (TTS). Both run in the
    # background, and every failure is logged inside the warm-up rather than
    # raised, so a slow or unreachable provider cannot delay startup.
    warmup_tasks: list[asyncio.Task] = []
    if settings.cf_stt_enabled and settings.cf_stt_warmup:
        warmup_tasks.append(asyncio.create_task(stt_service.warm_up_cloud()))
    if settings.tts_warmup:
        warmup_tasks.append(asyncio.create_task(tts_warm_up()))
    if llm_service.enabled and settings.llm_warmup:
        warmup_tasks.append(asyncio.create_task(llm_service.warm_up()))
    if settings.briefing_enabled and settings.briefing_warmup:
        warmup_tasks.append(asyncio.create_task(briefing_service.warm_up()))

    if cloud_primary_enabled():
        log.info(
            "Alvin STT ready: primary=Cloudflare STT (%s), fallback=Groq (%s), "
            "silence_gate=%.0f dBFS, auth=%s, max_connections=%d",
            settings.cf_stt_model,
            settings.groq_model,
            settings.silence_threshold_dbfs,
            "required" if settings.auth_required else "disabled",
            settings.max_connections,
        )
    else:
        log.info(
            "Alvin STT ready: primary=Groq (%s), fallback=Cloudflare STT (%s), "
            "silence_gate=%.0f dBFS, auth=%s, max_connections=%d",
            settings.groq_model,
            settings.cf_stt_model,
            settings.silence_threshold_dbfs,
            "required" if settings.auth_required else "disabled",
            settings.max_connections,
        )
    if llm_service.enabled:
        log.info(
            "LLM brain ready: model=%s (%s)",
            settings.llm_model,
            settings.llm_base_url,
        )
    else:
        log.info("LLM brain disabled (set LLM_API_KEY to enable)")
    if settings.briefing_enabled:
        log.info(
            "Wake-up briefing ready: weather=%s tasks=%s email=%s polish=%s",
            "on" if settings.briefing_weather_enabled else "off",
            "on" if settings.briefing_tasks_enabled else "off",
            "on" if settings.briefing_email_enabled else "off",
            "on" if settings.briefing_llm_polish else "off",
        )

    # Initialize speaker service if enabled
    if settings.speaker_enabled:
        try:
            await get_speaker_service()
            log.info("Speaker identification service initialized")
        except Exception as exc:
            log.warning("Speaker identification service failed to initialize: %s", exc)

    yield
    for task in warmup_tasks:
        if not task.done():
            task.cancel()
    if warmup_tasks:
        await asyncio.gather(*warmup_tasks, return_exceptions=True)
    await stt_service.shutdown()
    await llm_service.shutdown()
    await shutdown_speaker_service()
    # Release the bounded audio worker pools last, once no turn can submit more.
    shutdown_pools()


app = FastAPI(
    title="Alvin STT Service",
    version="0.1.0",
    description="Real-time WebSocket speech-to-text ingest for the Alvin voice assistant.",
    lifespan=lifespan,
)

# Allow the Vite dev server (and any other frontend origin) to reach the
# backend API and WebSocket endpoints when running on a different port.
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,   # was True; * + credentials is invalid
    allow_methods=["*"],
    allow_headers=["*"],
)
# For production, replace allow_origins=["*"] with:
# allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"


@app.get("/health")
@app.get("/api/health")
async def health() -> JSONResponse:
    """Report the models that actually serve requests.

    The cloud model answers the primary path and Cloudflare STT / Groq
    are used in fallback chain, so both are reported: the
    ``model`` field is the one that answers first, never the fallback.
    """
    ready = stt_service.is_ready
    cloud_primary = cloud_primary_enabled()
    return JSONResponse(
        {
            "status": "ok" if ready else "starting",
            "provider": "cloudflare" if cloud_primary else "groq",
            "model": settings.cf_stt_model if cloud_primary else settings.groq_model,
            "fallback_model": settings.groq_model if cloud_primary else settings.cf_stt_model,
            "fallback_ready": ready,
            "ready": ready,
            "language": settings.language,
            "tts_voice": settings.tts_voice,
            "sample_rate": settings.sample_rate,
            "max_llm_history": settings.max_llm_history,
            "auth_required": settings.auth_required,
            "active_connections": manager.active_count,
            "max_connections": settings.max_connections,
            "llm": {
                "enabled": llm_service.enabled,
                "model": settings.llm_model if llm_service.enabled else None,
                "base_url": settings.llm_base_url if llm_service.enabled else None,
                "cf_fallback": (
                    {"model": settings.cf_model, "enabled": llm_service.cf_enabled}
                    if llm_service.cf_enabled
                    else None
                ),
            },
            "intents": {
                "enabled": settings.intent_enabled,
                "commands": list(SUPPORTED_INTENTS),
                "min_confidence": settings.intent_min_confidence,
                "wake_words": [
                    w.strip()
                    for w in (settings.wake_words or "").split(",")
                    if w.strip()
                ],
                "wake_word_required": settings.wake_word_required,
                "wake_word_window_sec": settings.wake_word_window_sec,
                "echo_mode": settings.echo_mode,
                "echo_cooldown_ms": settings.echo_cooldown_ms,
                "echo_similarity_threshold": settings.echo_similarity_threshold,
                "max_frame_size": settings.max_frame_size,
                "push_to_talk": settings.push_to_talk,
                "push_to_talk_timeout_ms": settings.push_to_talk_timeout_ms,
            },
            "speaker": {
                "enabled": settings.speaker_enabled,
                "min_identify_sec": settings.speaker_min_identify_sec,
                "max_identify_sec": settings.speaker_max_identify_sec,
            },
        }
    )


@app.get("/api/settings")
async def read_settings(request: Request) -> JSONResponse:
    """Return the editable settings schema, current values and provider status."""
    require_api_auth(request)
    return JSONResponse(get_payload())


@app.put("/api/settings")
async def write_settings(body: SettingsUpdateBody, request: Request) -> JSONResponse:
    """Validate and apply setting changes live, then persist them to ``.env``."""
    require_api_auth(request)
    try:
        result = await apply_updates(body.values)
    except SettingsValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"message": "Some settings were rejected.", "errors": exc.errors},
        ) from exc
    return JSONResponse(result)


@app.post("/api/brain/test")
async def test_brain(body: BrainTestBody, request: Request) -> JSONResponse:
    """Send one tiny prompt through the live provider chain."""
    require_api_auth(request)
    return JSONResponse(await probe_brain(body.prompt or "Reply with exactly: Brain online."))


@app.get("/api/metrics")
async def read_metrics(request: Request) -> JSONResponse:
    """Return rolling turn telemetry for the dashboard's monitor view."""
    require_api_auth(request)
    snapshot = metrics.snapshot()
    snapshot["connections"] = manager.active_count
    snapshot["max_connections"] = settings.max_connections
    return JSONResponse(snapshot)


@app.websocket("/ws/transcribe")
async def ws_transcribe(websocket: WebSocket) -> None:
    """Stream raw 16 kHz / 16-bit / mono PCM; receive JSON transcription events.

    Binary frames  -> PCM audio (little-endian int16).
    Text frames    -> JSON control messages (see ``app.connection``).

    Admission order: authenticate, then enforce ``MAX_CONNECTIONS``. Both run
    before ``accept()``, so a rejected client never holds an open socket.
    """
    if settings.auth_required and not verify_token(websocket):
        log.warning("rejecting websocket: bad or missing API key")
        raise WebSocketException(
            code=status.WS_1008_POLICY_VIOLATION, reason="unauthorized"
        )

    await manager.connect(websocket, settings.max_connections)
    try:
        # A fresh VAD model keeps per-stream recurrent state isolated.
        detector = VADStreamDetector(sampling_rate=settings.sample_rate)
        connection = Connection(
            websocket=websocket,
            stt=stt_service,
            detector=detector,
            language=settings.language,
        )
        await connection.run()
    finally:
        manager.disconnect(websocket)
=======
"""Alvin real-time WebSocket Speech-to-Text service.

Exposes:

* ``GET  /health``         - readiness/liveness probe.
* ``WS   /ws/transcribe``     - real-time PCM audio -> JSON transcription events.

WebSocket output events:

* ``{transcript, is_partial, is_final, confidence}`` — STT result.
* ``{type: "llm_response", text, model}`` — LLM reply (when LLM is enabled).
* ``{type: "llm_error", error}`` — LLM failure (speaks transcript as fallback).
* ``{type: "tts_end", ...}`` / ``{type: "tts_error", ...}`` — synthesis events.

Run with::

    uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .audio_pool import shutdown_pools
from .briefing import briefing_service
from .config import settings
from .connection import Connection, manager, verify_token
from .llm import llm_service
from .metrics import metrics
from .intents import SUPPORTED_INTENTS
from .settings_store import (
    SettingsValidationError,
    apply_updates,
    auth_matches,
    get_payload,
    probe_brain,
)
from .speaker import get_speaker_service, shutdown_speaker_service
from .stt import stt_service
from .tts import warm_up as tts_warm_up
from .vad import VADStreamDetector

log = logging.getLogger("alvin")

# uvicorn only configures its own loggers, so app messages (readiness line, warm-up
# results, failover warnings) would be swallowed by the "no handler" fallback.
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )


def cloud_primary_enabled() -> bool:
    """True when Cloudflare STT is enabled as primary."""
    return settings.cf_stt_enabled and settings.cf_stt_use_as_primary


class SettingsUpdateBody(BaseModel):
    """Batch of setting changes submitted by the dashboard."""

    values: dict[str, Any]


class BrainTestBody(BaseModel):
    """Optional prompt for the live brain probe."""

    prompt: str | None = None


def require_api_auth(request: Request) -> None:
    """Reject settings/metrics requests when WebSocket auth is enabled.

    Accepts the same tokens as the WebSocket endpoint (``X-API-Key``,
    ``Authorization: Bearer``, or ``?token=``) so the dashboard can bootstrap
    with ``VITE_API_KEY``.
    """
    if not settings.auth_required:
        return
    supplied = request.headers.get("x-api-key")
    if not supplied:
        authorization = request.headers.get("authorization", "")
        if authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
    if not supplied:
        supplied = request.query_params.get("token")
    if not auth_matches(supplied):
        raise HTTPException(status_code=401, detail="unauthorized")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Prime both providers off the critical path so the first real turn does not
    # pay TCP + TLS (STT) or the first edge-tts request (TTS). Both run in the
    # background, and every failure is logged inside the warm-up rather than
    # raised, so a slow or unreachable provider cannot delay startup.
    warmup_tasks: list[asyncio.Task] = []
    if settings.cf_stt_enabled and settings.cf_stt_warmup:
        warmup_tasks.append(asyncio.create_task(stt_service.warm_up_cloud()))
    if settings.tts_warmup:
        warmup_tasks.append(asyncio.create_task(tts_warm_up()))
    if llm_service.enabled and settings.llm_warmup:
        warmup_tasks.append(asyncio.create_task(llm_service.warm_up()))
    if settings.briefing_enabled and settings.briefing_warmup:
        warmup_tasks.append(asyncio.create_task(briefing_service.warm_up()))

    if cloud_primary_enabled():
        log.info(
            "Alvin STT ready: primary=Cloudflare STT (%s), fallback=Groq (%s), "
            "silence_gate=%.0f dBFS, auth=%s, max_connections=%d",
            settings.cf_stt_model,
            settings.groq_model,
            settings.silence_threshold_dbfs,
            "required" if settings.auth_required else "disabled",
            settings.max_connections,
        )
    else:
        log.info(
            "Alvin STT ready: primary=Groq (%s), fallback=Cloudflare STT (%s), "
            "silence_gate=%.0f dBFS, auth=%s, max_connections=%d",
            settings.groq_model,
            settings.cf_stt_model,
            settings.silence_threshold_dbfs,
            "required" if settings.auth_required else "disabled",
            settings.max_connections,
        )
    if llm_service.enabled:
        log.info(
            "LLM brain ready: model=%s (%s)",
            settings.llm_model,
            settings.llm_base_url,
        )
    else:
        log.info("LLM brain disabled (set LLM_API_KEY to enable)")
    if settings.briefing_enabled:
        log.info(
            "Wake-up briefing ready: weather=%s tasks=%s email=%s polish=%s",
            "on" if settings.briefing_weather_enabled else "off",
            "on" if settings.briefing_tasks_enabled else "off",
            "on" if settings.briefing_email_enabled else "off",
            "on" if settings.briefing_llm_polish else "off",
        )

    # Initialize speaker service if enabled
    if settings.speaker_enabled:
        try:
            await get_speaker_service()
            log.info("Speaker identification service initialized")
        except Exception as exc:
            log.warning("Speaker identification service failed to initialize: %s", exc)

    yield
    for task in warmup_tasks:
        if not task.done():
            task.cancel()
    if warmup_tasks:
        await asyncio.gather(*warmup_tasks, return_exceptions=True)
    await stt_service.shutdown()
    await llm_service.shutdown()
    await shutdown_speaker_service()
    # Release the bounded audio worker pools last, once no turn can submit more.
    shutdown_pools()


app = FastAPI(
    title="Alvin STT Service",
    version="0.1.0",
    description="Real-time WebSocket speech-to-text ingest for the Alvin voice assistant.",
    lifespan=lifespan,
)

# Allow the Vite dev server (and any other frontend origin) to reach the
# backend API and WebSocket endpoints when running on a different port.
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,   # was True; * + credentials is invalid
    allow_methods=["*"],
    allow_headers=["*"],
)
# For production, replace allow_origins=["*"] with:
# allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"


@app.get("/health")
@app.get("/api/health")
async def health() -> JSONResponse:
    """Report the models that actually serve requests.

    The cloud model answers the primary path and Cloudflare STT / Groq
    are used in fallback chain, so both are reported: the
    ``model`` field is the one that answers first, never the fallback.
    """
    ready = stt_service.is_ready
    cloud_primary = cloud_primary_enabled()
    return JSONResponse(
        {
            "status": "ok" if ready else "starting",
            "provider": "cloudflare" if cloud_primary else "groq",
            "model": settings.cf_stt_model if cloud_primary else settings.groq_model,
            "fallback_model": settings.groq_model if cloud_primary else settings.cf_stt_model,
            "fallback_ready": ready,
            "ready": ready,
            "language": settings.language,
            "tts_voice": settings.tts_voice,
            "sample_rate": settings.sample_rate,
            "max_llm_history": settings.max_llm_history,
            "auth_required": settings.auth_required,
            "active_connections": manager.active_count,
            "max_connections": settings.max_connections,
            "llm": {
                "enabled": llm_service.enabled,
                "model": settings.llm_model if llm_service.enabled else None,
                "base_url": settings.llm_base_url if llm_service.enabled else None,
                "cf_fallback": (
                    {"model": settings.cf_model, "enabled": llm_service.cf_enabled}
                    if llm_service.cf_enabled
                    else None
                ),
            },
            "intents": {
                "enabled": settings.intent_enabled,
                "commands": list(SUPPORTED_INTENTS),
                "min_confidence": settings.intent_min_confidence,
                "wake_words": [
                    w.strip()
                    for w in (settings.wake_words or "").split(",")
                    if w.strip()
                ],
                "wake_word_required": settings.wake_word_required,
                "wake_word_window_sec": settings.wake_word_window_sec,
                "echo_mode": settings.echo_mode,
                "echo_cooldown_ms": settings.echo_cooldown_ms,
                "echo_similarity_threshold": settings.echo_similarity_threshold,
                "max_frame_size": settings.max_frame_size,
                "push_to_talk": settings.push_to_talk,
                "push_to_talk_timeout_ms": settings.push_to_talk_timeout_ms,
            },
            "speaker": {
                "enabled": settings.speaker_enabled,
                "min_identify_sec": settings.speaker_min_identify_sec,
                "max_identify_sec": settings.speaker_max_identify_sec,
            },
        }
    )


@app.get("/api/settings")
async def read_settings(request: Request) -> JSONResponse:
    """Return the editable settings schema, current values and provider status."""
    require_api_auth(request)
    return JSONResponse(get_payload())


@app.put("/api/settings")
async def write_settings(body: SettingsUpdateBody, request: Request) -> JSONResponse:
    """Validate and apply setting changes live, then persist them to ``.env``."""
    require_api_auth(request)
    try:
        result = await apply_updates(body.values)
    except SettingsValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"message": "Some settings were rejected.", "errors": exc.errors},
        ) from exc
    return JSONResponse(result)


@app.post("/api/brain/test")
async def test_brain(body: BrainTestBody, request: Request) -> JSONResponse:
    """Send one tiny prompt through the live provider chain."""
    require_api_auth(request)
    return JSONResponse(await probe_brain(body.prompt or "Reply with exactly: Brain online."))


@app.get("/api/metrics")
async def read_metrics(request: Request) -> JSONResponse:
    """Return rolling turn telemetry for the dashboard's monitor view."""
    require_api_auth(request)
    snapshot = metrics.snapshot()
    snapshot["connections"] = manager.active_count
    snapshot["max_connections"] = settings.max_connections
    return JSONResponse(snapshot)


@app.websocket("/ws/transcribe")
async def ws_transcribe(websocket: WebSocket) -> None:
    """Stream raw 16 kHz / 16-bit / mono PCM; receive JSON transcription events.

    Binary frames  -> PCM audio (little-endian int16).
    Text frames    -> JSON control messages (see ``app.connection``).

    Admission order: authenticate, then enforce ``MAX_CONNECTIONS``. Both run
    before ``accept()``, so a rejected client never holds an open socket.
    """
    if settings.auth_required and not verify_token(websocket):
        log.warning("rejecting websocket: bad or missing API key")
        raise WebSocketException(
            code=status.WS_1008_POLICY_VIOLATION, reason="unauthorized"
        )

    await manager.connect(websocket, settings.max_connections)
    try:
        # A fresh VAD model keeps per-stream recurrent state isolated.
        detector = VADStreamDetector(sampling_rate=settings.sample_rate)
        connection = Connection(
            websocket=websocket,
            stt=stt_service,
            detector=detector,
            language=settings.language,
        )
        await connection.run()
    finally:
        manager.disconnect(websocket)
>>>>>>> Stashed changes

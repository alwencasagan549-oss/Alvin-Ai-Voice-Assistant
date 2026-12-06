"""Editable runtime settings for the Alvin system dashboard.

The dashboard is the control plane for the assistant: it switches the brain's
provider, changes models, tunes generation, and monitors turns. This module is
the server side of that contract.

Values live in the process-wide :data:`app.config.settings` object, which every
service reads at call time. Applying a change therefore takes effect on the
next turn without restarting the server, and the same change is written to
``.env`` so it survives a restart. A small number of fields (logging, for
example) are only read at import time; those are tagged ``restart`` and the
dashboard shows the requirement instead of pretending otherwise.

Secrets are never sent back to the browser. The payload reports whether a key
is configured, and an empty secret in an update means "leave it as it is" while
``null`` explicitly clears it.
"""

from __future__ import annotations

import asyncio
import hmac
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import settings
from .metrics import metrics

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
_MAX_TEXT = 4000
_MAX_LONG_TEXT = 20000
_env_lock = threading.Lock()
_revision = 0


class SettingsValidationError(ValueError):
    """Raised when one or more submitted values are invalid."""

    def __init__(self, errors: dict[str, str]) -> None:
        super().__init__("; ".join(f"{key}: {message}" for key, message in errors.items()))
        self.errors = errors


@dataclass(frozen=True)
class SettingField:
    """One editable setting and the metadata the dashboard needs to render it."""

    key: str
    env: str
    group: str
    label: str
    kind: str = "text"  # bool | int | float | text | textarea | secret | select
    description: str = ""
    options: tuple[tuple[str, str], ...] = ()
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = None
    unit: str = ""
    restart: bool = False
    advanced: bool = False
    suggestions: tuple[str, ...] = ()
    placeholder: str = ""


GROUPS: tuple[dict[str, str], ...] = (
    {
        "id": "brain",
        "label": "Brain",
        "description": "Conversational engine: provider routing, model choice and sampling.",
    },
    {
        "id": "voice",
        "label": "Voice",
        "description": "Speech in and speech out: providers, models and signal gating.",
    },
    {
        "id": "behavior",
        "label": "Behavior",
        "description": "Wake word, command routing, echo guard, briefing and media.",
    },
    {
        "id": "system",
        "label": "System",
        "description": "Connection limits, security and runtime tuning.",
    },
)

_PROVIDER_OPTIONS = (
    ("cf", "Cloudflare Workers AI"),
    ("nvidia", "NVIDIA NIM"),
    ("kilo", "Kilo AI Gateway"),
)

FIELDS: tuple[SettingField, ...] = (
    # --- brain ----------------------------------------------------------- #
    SettingField(
        "llm_primary_provider",
        "LLM_PRIMARY_PROVIDER",
        "brain",
        "Primary provider",
        "select",
        "The brain tries this provider first, then falls back through the others.",
        _PROVIDER_OPTIONS,
    ),
    SettingField(
        "llm_enabled",
        "LLM_ENABLED",
        "brain",
        "Enable the Kilo brain",
        "bool",
        "Allow the Kilo AI gateway to answer when it is configured.",
    ),
    SettingField(
        "llm_model",
        "LLM_MODEL",
        "brain",
        "Kilo model",
        "text",
        "Model id used on the Kilo AI gateway.",
        suggestions=(
            "nvidia/nemotron-3.5-lightning:free",
            "nvidia/nemotron-3-ultra-550b-a55b",
            "deepseek/deepseek-chat-v3:free",
        ),
        placeholder="vendor/model-id",
    ),
    SettingField(
        "llm_base_url",
        "LLM_BASE_URL",
        "brain",
        "Kilo base URL",
        "text",
        "OpenAI-compatible endpoint for the Kilo AI gateway.",
        advanced=True,
    ),
    SettingField(
        "llm_api_key",
        "LLM_API_KEY",
        "brain",
        "Kilo API key",
        "secret",
        "Token for the Kilo gateway. Leave blank to keep the stored key.",
        advanced=True,
    ),
    SettingField(
        "nvidia_enabled",
        "NVIDIA_ENABLED",
        "brain",
        "Enable NVIDIA NIM",
        "bool",
        "Allow direct NVIDIA NIM calls as a provider option.",
    ),
    SettingField(
        "nvidia_model",
        "NVIDIA_MODEL",
        "brain",
        "NVIDIA model",
        "text",
        "Model id served by NVIDIA NIM.",
        suggestions=(
            "nvidia/nemotron-3-ultra-550b-a55b",
            "nvidia/nemotron-3.5-lightning",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        ),
        placeholder="nvidia/model-id",
    ),
    SettingField(
        "nvidia_vision_model",
        "NVIDIA_VISION_MODEL",
        "brain",
        "NVIDIA vision model",
        "text",
        "Multimodal model used for camera turns on NVIDIA NIM.",
        suggestions=(
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
            "nvidia/llama-3.2-11b-vision-instruct",
        ),
        advanced=True,
    ),
    SettingField(
        "nvidia_base_url",
        "NVIDIA_BASE_URL",
        "brain",
        "NVIDIA base URL",
        "text",
        "OpenAI-compatible NVIDIA NIM endpoint.",
        advanced=True,
    ),
    SettingField(
        "nvidia_api_key",
        "NVIDIA_API_KEY",
        "brain",
        "NVIDIA API key",
        "secret",
        "Token for NVIDIA NIM. Leave blank to keep the stored key.",
        advanced=True,
    ),
    SettingField(
        "cf_enabled",
        "CF_ENABLED",
        "brain",
        "Enable Cloudflare brain",
        "bool",
        "Allow Cloudflare Workers AI as a provider option.",
    ),
    SettingField(
        "cf_model",
        "CF_MODEL",
        "brain",
        "Cloudflare model",
        "text",
        "Workers AI model id. Free @cf/ models are text-only.",
        suggestions=(
            "@cf/meta/llama-3.2-3b-instruct",
            "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        ),
    ),
    SettingField(
        "cf_api_key",
        "CF_API_KEY",
        "brain",
        "Cloudflare API key",
        "secret",
        "Workers AI token. Leave blank to keep the stored key.",
        advanced=True,
    ),
    SettingField(
        "cf_account_id",
        "CF_ACCOUNT_ID",
        "brain",
        "Cloudflare account ID",
        "text",
        "Account that owns the Workers AI binding.",
        advanced=True,
    ),
    SettingField(
        "llm_temperature",
        "LLM_TEMPERATURE",
        "brain",
        "Temperature",
        "float",
        "Higher values wander; lower values repeat themselves more closely.",
        min_value=0.0,
        max_value=2.0,
        step=0.05,
    ),
    SettingField(
        "llm_max_tokens",
        "LLM_MAX_TOKENS",
        "brain",
        "Reply length",
        "int",
        "Maximum tokens per spoken reply.",
        min_value=32,
        max_value=2048,
        step=16,
        unit="tokens",
    ),
    SettingField(
        "llm_timeout_sec",
        "LLM_TIMEOUT_SEC",
        "brain",
        "Turn timeout",
        "float",
        "Give up on a provider after this long and fall back.",
        min_value=1.0,
        max_value=60.0,
        step=0.5,
        unit="s",
    ),
    SettingField(
        "llm_vision_model",
        "LLM_VISION_MODEL",
        "brain",
        "Vision model",
        "text",
        "Model used when the camera is active on the Kilo gateway.",
        suggestions=("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",),
        advanced=True,
    ),
    SettingField(
        "llm_vision_temperature",
        "LLM_VISION_TEMPERATURE",
        "brain",
        "Vision temperature",
        "float",
        "Sampling temperature for camera turns.",
        min_value=0.0,
        max_value=2.0,
        step=0.05,
        advanced=True,
    ),
    SettingField(
        "llm_vision_max_tokens",
        "LLM_VISION_MAX_TOKENS",
        "brain",
        "Vision reply length",
        "int",
        "Maximum tokens for a camera-turn reply.",
        min_value=16,
        max_value=1024,
        step=16,
        unit="tokens",
        advanced=True,
    ),
    SettingField(
        "llm_vision_timeout_sec",
        "LLM_VISION_TIMEOUT_SEC",
        "brain",
        "Vision timeout",
        "float",
        "Vision models start slower, so they get their own timeout.",
        min_value=1.0,
        max_value=60.0,
        step=0.5,
        unit="s",
        advanced=True,
    ),
    SettingField(
        "llm_system_prompt",
        "LLM_SYSTEM_PROMPT",
        "brain",
        "System prompt",
        "textarea",
        "Alvin's persona and speaking style. Keep it short and TTS-friendly.",
    ),
    SettingField(
        "max_llm_history",
        "MAX_LLM_HISTORY",
        "brain",
        "Conversation memory",
        "int",
        "Messages retained per connection, including the system prompt.",
        min_value=2,
        max_value=64,
        step=1,
        unit="messages",
    ),
    SettingField(
        "llm_max_history_tokens",
        "LLM_MAX_HISTORY_TOKENS",
        "brain",
        "History token budget",
        "int",
        "Tokens reserved for the prompt and history when trimming.",
        min_value=256,
        max_value=16384,
        step=128,
        unit="tokens",
        advanced=True,
    ),
    # --- voice: stt ------------------------------------------------------ #
    SettingField(
        "cf_stt_use_as_primary",
        "CF_STT_USE_AS_PRIMARY",
        "voice",
        "Cloudflare STT primary",
        "bool",
        "Try Cloudflare speech-to-text before Groq.",
    ),
    SettingField(
        "cf_stt_enabled",
        "CF_STT_ENABLED",
        "voice",
        "Enable Cloudflare STT",
        "bool",
        "Keep Cloudflare available as a speech-to-text fallback.",
    ),
    SettingField(
        "cf_stt_model",
        "CF_STT_MODEL",
        "voice",
        "Cloudflare STT model",
        "text",
        "Workers AI speech-to-text model.",
        suggestions=("@cf/openai/whisper-large-v3-turbo",),
    ),
    SettingField(
        "groq_model",
        "GROQ_MODEL",
        "voice",
        "Groq STT model",
        "text",
        "Groq Whisper model used for the other side of the fallback chain.",
        suggestions=("whisper-large-v3-turbo", "whisper-large-v3"),
    ),
    SettingField(
        "groq_api_key",
        "GROQ_API_KEY",
        "voice",
        "Groq API key",
        "secret",
        "Token for Groq speech-to-text. Leave blank to keep the stored key.",
        advanced=True,
    ),
    SettingField(
        "whisper_language",
        "WHISPER_LANGUAGE",
        "voice",
        "Dictation language",
        "text",
        "Session default. Use 'auto' or blank to let the model detect it.",
        suggestions=("en", "auto"),
        placeholder="en",
    ),
    SettingField(
        "silence_threshold_dbfs",
        "SILENCE_THRESHOLD_DBFS",
        "voice",
        "Silence gate",
        "float",
        "Segments quieter than this never reach STT. Raise it in a noisy room.",
        min_value=-80.0,
        max_value=-20.0,
        step=1.0,
        unit="dBFS",
    ),
    SettingField(
        "vad_threshold",
        "VAD_THRESHOLD",
        "voice",
        "Voice activity threshold",
        "float",
        "How confident Silero must be before a frame counts as speech.",
        min_value=0.05,
        max_value=0.95,
        step=0.05,
    ),
    SettingField(
        "min_silence_duration_ms",
        "MIN_SILENCE_DURATION_MS",
        "voice",
        "End-of-turn silence",
        "int",
        "Silence that closes an utterance.",
        min_value=100,
        max_value=2000,
        step=50,
        unit="ms",
    ),
    SettingField(
        "speech_pad_ms",
        "SPEECH_PAD_MS",
        "voice",
        "Speech padding",
        "int",
        "Padding kept on both sides of a detected speech region.",
        min_value=0,
        max_value=200,
        step=10,
        unit="ms",
        advanced=True,
    ),
    SettingField(
        "partial_interval_ms",
        "PARTIAL_INTERVAL_MS",
        "voice",
        "Partial transcript cadence",
        "int",
        "How often interim hypotheses appear while you speak.",
        min_value=100,
        max_value=2000,
        step=50,
        unit="ms",
    ),
    SettingField(
        "min_segment_seconds",
        "MIN_SEGMENT_SECONDS",
        "voice",
        "Shortest utterance",
        "float",
        "Segments shorter than this are treated as VAD noise.",
        min_value=0.1,
        max_value=5.0,
        step=0.1,
        unit="s",
    ),
    SettingField(
        "max_segment_seconds",
        "MAX_SEGMENT_SECONDS",
        "voice",
        "Longest utterance",
        "float",
        "Hard cap on one utterance; bounds memory and worst-case latency.",
        min_value=3.0,
        max_value=60.0,
        step=1.0,
        unit="s",
    ),
    SettingField(
        "groq_initial_prompt",
        "GROQ_INITIAL_PROMPT",
        "voice",
        "STT vocabulary prompt",
        "textarea",
        "Steers Whisper toward names and formats you use. Empty disables it.",
        advanced=True,
    ),
    # --- voice: tts ------------------------------------------------------ #
    SettingField(
        "tts_voice",
        "TTS_VOICE",
        "voice",
        "Speaking voice",
        "text",
        "edge-tts neural voice used for replies.",
        suggestions=(
            "en-US-AndrewNeural",
            "en-US-AriaNeural",
            "en-US-GuyNeural",
            "en-US-JennyNeural",
            "en-US-ChristopherNeural",
            "en-US-MichelleNeural",
            "en-GB-RyanNeural",
            "en-AU-WilliamNeural",
        ),
        placeholder="en-US-AndrewNeural",
    ),
    SettingField(
        "tts_auto_speak",
        "TTS_AUTO_SPEAK",
        "voice",
        "Speak every reply",
        "bool",
        "The backend speaks the LLM reply itself. Keep this on for voice chat.",
    ),
    SettingField(
        "tts_prefetch",
        "TTS_PREFETCH",
        "voice",
        "Sentence prefetch",
        "int",
        "Sentences synthesized ahead of the audio consumer.",
        min_value=1,
        max_value=16,
        step=1,
        unit="sentences",
    ),
    SettingField(
        "tts_retries",
        "TTS_RETRIES",
        "voice",
        "Synthesis retries",
        "int",
        "Retry a failed sentence fetch before dropping it.",
        min_value=0,
        max_value=10,
        step=1,
    ),
    SettingField(
        "tts_timeout_sec",
        "TTS_TIMEOUT_SEC",
        "voice",
        "Synthesis timeout",
        "float",
        "Timeout for a single edge-tts sentence fetch.",
        min_value=1.0,
        max_value=60.0,
        step=0.5,
        unit="s",
        advanced=True,
    ),
    SettingField(
        "piper_tts_enabled",
        "PIPER_TTS_ENABLED",
        "voice",
        "Piper fallback",
        "bool",
        "Local offline voice used when edge-tts fails.",
    ),
    SettingField(
        "piper_tts_voice",
        "PIPER_TTS_VOICE",
        "voice",
        "Piper voice",
        "text",
        "Voice model inside the Piper voices directory.",
        suggestions=("en_US-ryan-high", "en_US-lessac-medium"),
        advanced=True,
    ),
    SettingField(
        "piper_tts_length_scale",
        "PIPER_TTS_LENGTH_SCALE",
        "voice",
        "Piper speed",
        "float",
        "Lower is faster; 1.0 is normal.",
        min_value=0.5,
        max_value=2.0,
        step=0.05,
        advanced=True,
    ),
    SettingField(
        "piper_tts_noise_scale",
        "PIPER_TTS_NOISE_SCALE",
        "voice",
        "Piper expressiveness",
        "float",
        "0 is deterministic; higher adds variation.",
        min_value=0.0,
        max_value=1.5,
        step=0.05,
        advanced=True,
    ),
    SettingField(
        "piper_tts_noise_w",
        "PIPER_TTS_NOISE_W",
        "voice",
        "Piper timing variation",
        "float",
        "Width of the duration noise.",
        min_value=0.0,
        max_value=1.5,
        step=0.05,
        advanced=True,
    ),
    # --- behavior -------------------------------------------------------- #
    SettingField(
        "wake_words",
        "WAKE_WORDS",
        "behavior",
        "Wake words",
        "text",
        "Comma-separated phrases that arm the assistant, e.g. 'alvin, jarvis'.",
        placeholder="alvin",
    ),
    SettingField(
        "wake_word_required",
        "WAKE_WORD_REQUIRED",
        "behavior",
        "Require a wake word",
        "bool",
        "Only run device commands when the wake word was heard.",
    ),
    SettingField(
        "wake_word_window_sec",
        "WAKE_WORD_WINDOW_SEC",
        "behavior",
        "Wake window",
        "float",
        "Seconds a wake word stays armed for a follow-up command. 0 disables it.",
        min_value=0.0,
        max_value=30.0,
        step=0.5,
        unit="s",
    ),
    SettingField(
        "wake_speak_ack",
        "WAKE_SPEAK_ACK",
        "behavior",
        "Speak a wake acknowledgement",
        "bool",
        "Say a short 'Yes?' when only the wake word is heard.",
    ),
    SettingField(
        "intent_enabled",
        "INTENT_ENABLED",
        "behavior",
        "Deterministic commands",
        "bool",
        "Route device commands without involving the LLM.",
    ),
    SettingField(
        "intent_speak_confirmation",
        "INTENT_SPEAK_CONFIRMATION",
        "behavior",
        "Speak command confirmations",
        "bool",
        "Say a short acknowledgement after a matched command.",
    ),
    SettingField(
        "intent_min_confidence",
        "INTENT_MIN_CONFIDENCE",
        "behavior",
        "Command confidence floor",
        "float",
        "Transcripts below this STT confidence never execute a command.",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
    ),
    SettingField(
        "echo_mode",
        "ECHO_MODE",
        "behavior",
        "Echo guard mode",
        "select",
        "How Alvin avoids hearing its own voice through the speakers.",
        (("filter", "Filter echoes"), ("gate", "Gate mic during playback"), ("off", "Off")),
    ),
    SettingField(
        "echo_similarity_threshold",
        "ECHO_SIMILARITY_THRESHOLD",
        "behavior",
        "Echo similarity threshold",
        "float",
        "How closely a phrase must match recent speech to count as an echo.",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
    ),
    SettingField(
        "echo_cooldown_ms",
        "ECHO_COOLDOWN_MS",
        "behavior",
        "Post-playback cooldown",
        "int",
        "Audio ignored right after playback ends.",
        min_value=0,
        max_value=5000,
        step=100,
        unit="ms",
    ),
    SettingField(
        "push_to_talk",
        "PUSH_TO_TALK",
        "behavior",
        "Push-to-talk only",
        "bool",
        "Discard microphone audio unless the client is holding the talk key.",
        advanced=True,
    ),
    SettingField(
        "push_to_talk_timeout_ms",
        "PUSH_TO_TALK_TIMEOUT_MS",
        "behavior",
        "Push-to-talk safety timeout",
        "int",
        "Force listening off after a hold this long. 0 disables it.",
        min_value=0,
        max_value=300000,
        step=1000,
        unit="ms",
        advanced=True,
    ),
    SettingField(
        "push_to_talk_echo_gate",
        "PUSH_TO_TALK_ECHO_GATE",
        "behavior",
        "Gate echo during push-to-talk",
        "bool",
        "Run the half-duplex playback gate while the key is held.",
        advanced=True,
    ),
    SettingField(
        "briefing_enabled",
        "BRIEFING_ENABLED",
        "behavior",
        "Wake-up briefing",
        "bool",
        "Speak a time-aware greeting, weather, tasks and mail on wake-up.",
    ),
    SettingField(
        "briefing_on_wake_up",
        "BRIEFING_ON_WAKE_UP",
        "behavior",
        "Brief on wake-up",
        "bool",
        "Run the briefing when the wake-up phrase is heard.",
    ),
    SettingField(
        "briefing_weather_enabled",
        "BRIEFING_WEATHER_ENABLED",
        "behavior",
        "Weather source",
        "bool",
        "Include the current weather in the briefing.",
    ),
    SettingField(
        "briefing_weather_location",
        "BRIEFING_WEATHER_LOCATION",
        "behavior",
        "Weather location",
        "text",
        "Place name used for the forecast.",
        placeholder="Cagayan de Oro",
    ),
    SettingField(
        "briefing_tasks_enabled",
        "BRIEFING_TASKS_ENABLED",
        "behavior",
        "Google Tasks source",
        "bool",
        "Read open tasks from the configured Google account.",
    ),
    SettingField(
        "briefing_email_enabled",
        "BRIEFING_EMAIL_ENABLED",
        "behavior",
        "Email source",
        "bool",
        "Read the latest inbox headers over IMAP.",
    ),
    SettingField(
        "briefing_email_imap_user",
        "BRIEFING_EMAIL_IMAP_USER",
        "behavior",
        "Email address",
        "text",
        "IMAP account for the briefing.",
        advanced=True,
    ),
    SettingField(
        "briefing_email_imap_password",
        "BRIEFING_EMAIL_IMAP_PASSWORD",
        "behavior",
        "Email app password",
        "secret",
        "App password for the IMAP account. Leave blank to keep the stored one.",
        advanced=True,
    ),
    SettingField(
        "briefing_llm_polish",
        "BRIEFING_LLM_POLISH",
        "behavior",
        "Polish briefing with the LLM",
        "bool",
        "Rewrite the templated briefing through the configured brain.",
        advanced=True,
    ),
    SettingField(
        "youtube_adfree",
        "YOUTUBE_ADFREE",
        "behavior",
        "Ad-free YouTube",
        "bool",
        "Resolve a direct stream in the local player instead of the watch page.",
        advanced=True,
    ),
    SettingField(
        "youtube_audio_only",
        "YOUTUBE_AUDIO_ONLY",
        "behavior",
        "Audio-only YouTube",
        "bool",
        "Use less bandwidth and start faster in the local player.",
        advanced=True,
    ),
    SettingField(
        "shutdown_response_text",
        "SHUTDOWN_RESPONSE_TEXT",
        "behavior",
        "Goodbye line",
        "text",
        "Spoken before the assistant server stops.",
        advanced=True,
    ),
    # --- system ---------------------------------------------------------- #
    SettingField(
        "max_connections",
        "MAX_CONNECTIONS",
        "system",
        "Maximum connections",
        "int",
        "Concurrent WebSocket clients admitted.",
        min_value=1,
        max_value=1024,
        step=1,
    ),
    SettingField(
        "max_frame_size",
        "MAX_FRAME_SIZE",
        "system",
        "Maximum frame size",
        "int",
        "Largest accepted WebSocket frame, in bytes.",
        min_value=65536,
        max_value=16777216,
        step=65536,
        unit="bytes",
        advanced=True,
    ),
    SettingField(
        "transcription_queue_maxsize",
        "TRANSCRIPTION_QUEUE_MAXSIZE",
        "system",
        "Transcription queue",
        "int",
        "Per-connection queue depth before a segment is dropped.",
        min_value=10,
        max_value=2000,
        step=10,
        advanced=True,
    ),
    SettingField(
        "audio_worker_threads",
        "AUDIO_WORKER_THREADS",
        "system",
        "Audio worker threads",
        "int",
        "Threads for Opus encode, TTS decode and speaker work.",
        min_value=1,
        max_value=32,
        step=1,
        advanced=True,
    ),
    SettingField(
        "api_key",
        "API_KEY",
        "system",
        "WebSocket API key",
        "secret",
        "Require this token on /ws/transcribe. Blank leaves the endpoint open.",
    ),
    SettingField(
        "log_level",
        "LOG_LEVEL",
        "system",
        "Log level",
        "select",
        "Server logging verbosity. Applied on the next restart.",
        (("debug", "Debug"), ("info", "Info"), ("warning", "Warning"), ("error", "Error")),
        restart=True,
    ),
    SettingField(
        "debug",
        "DEBUG",
        "system",
        "Debug diagnostics",
        "bool",
        "Log search and routing decisions.",
        advanced=True,
    ),
)

FIELD_MAP: dict[str, SettingField] = {field_.key: field_ for field_ in FIELDS}

# Fields that change cached clients/voices. Everything else applies to the next
# call on its own because services read ``settings`` at call time.
_LLM_KEYS = frozenset(
    key for key in FIELD_MAP if key.startswith(("llm_", "cf_", "nvidia_"))
)
_STT_KEYS = frozenset(
    {
        "groq_api_key",
        "groq_model",
        "cf_stt_enabled",
        "cf_stt_use_as_primary",
        "cf_stt_model",
        "cf_api_key",
        "cf_account_id",
        "whisper_language",
    }
)
_PIPER_KEYS = frozenset({"piper_tts_voice", "piper_tts_model_dir"})


def _provider_model(provider: str) -> str:
    if provider == "cf":
        return settings.cf_model
    if provider == "nvidia":
        return settings.nvidia_model
    if provider == "kilo":
        return settings.llm_model
    return ""


def provider_status() -> dict[str, Any]:
    """Describe each brain provider's configuration and the active chain order."""
    kilo_configured = bool(settings.llm_api_key or settings.groq_api_key)
    providers = [
        {
            "id": "cf",
            "label": "Cloudflare Workers AI",
            "configured": bool(settings.cf_api_key and settings.cf_account_id),
            "enabled": settings.cf_enabled,
            "model": settings.cf_model,
            "streams": True,
            "vision": False,
            "note": "Free Workers AI models; text-only, lowest latency.",
        },
        {
            "id": "nvidia",
            "label": "NVIDIA NIM",
            "configured": bool(settings.nvidia_api_key),
            "enabled": settings.nvidia_enabled,
            "model": settings.nvidia_model,
            "streams": True,
            "vision": True,
            "note": "Direct NIM endpoint; supports camera turns.",
        },
        {
            "id": "kilo",
            "label": "Kilo AI Gateway",
            "configured": kilo_configured,
            "enabled": settings.llm_enabled,
            "model": settings.llm_model,
            "streams": True,
            "vision": True,
            "note": "OpenAI-compatible gateway with free benchmarked models.",
        },
    ]
    active = "none"
    try:
        from .llm import llm_service

        active = llm_service.primary_provider
    except Exception:  # noqa: BLE001 - status must never break the payload
        pass
    return {
        "requested": getattr(settings, "llm_primary_provider", "cf"),
        "active": active,
        "providers": providers,
    }


def get_payload() -> dict[str, Any]:
    """Return the schema, current values and provider status for the dashboard."""
    fields: dict[str, dict[str, Any]] = {}
    for field_ in FIELDS:
        value = getattr(settings, field_.key, None)
        payload: dict[str, Any] = {
            "key": field_.key,
            "env": field_.env,
            "group": field_.group,
            "label": field_.label,
            "kind": field_.kind,
            "description": field_.description,
            "options": [{"value": key, "label": label} for key, label in field_.options],
            "min": field_.min_value,
            "max": field_.max_value,
            "step": field_.step,
            "unit": field_.unit,
            "restart": field_.restart,
            "advanced": field_.advanced,
            "suggestions": list(field_.suggestions),
            "placeholder": field_.placeholder,
        }
        if field_.kind == "secret":
            payload["value"] = None
            payload["configured"] = bool(value)
        else:
            payload["value"] = value
        fields[field_.key] = payload

    return {
        "revision": _revision,
        "groups": [dict(group) for group in GROUPS],
        "fields": fields,
        "providers": provider_status(),
        "env_file": ENV_PATH.name,
    }


def _coerce(field_: SettingField, value: Any) -> Any:
    """Validate and coerce one submitted value, raising ``ValueError``."""
    kind = field_.kind
    if kind == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"true", "1", "yes", "on"}:
                return True
            if text in {"false", "0", "no", "off"}:
                return False
        raise ValueError("expected true or false")

    if kind == "int":
        if isinstance(value, bool):
            raise ValueError("expected a whole number")
        try:
            number = int(value)
        except (TypeError, ValueError):
            raise ValueError("expected a whole number") from None
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("expected a whole number")
        return number

    if kind == "float":
        if isinstance(value, bool):
            raise ValueError("expected a number")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError("expected a number") from None
        if not math.isfinite(number):
            raise ValueError("expected a finite number")
        return number

    if kind == "select":
        text = str(value)
        allowed = {key for key, _ in field_.options}
        if text not in allowed:
            raise ValueError(f"expected one of {', '.join(sorted(allowed))}")
        return text

    # text / textarea / secret
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str):
        raise ValueError("expected text")
    limit = _MAX_LONG_TEXT if kind == "textarea" else _MAX_TEXT
    if len(value) > limit:
        raise ValueError(f"must be {limit} characters or fewer")
    return value


def _validate_range(field_: SettingField, value: Any) -> None:
    if field_.kind not in {"int", "float"}:
        return
    if field_.min_value is not None and value < field_.min_value:
        raise ValueError(f"must be at least {field_.min_value:g}")
    if field_.max_value is not None and value > field_.max_value:
        raise ValueError(f"must be at most {field_.max_value:g}")


def _format_env(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value)
    if text == "":
        return ""
    if any(ch in text for ch in ' \t#"\'') or "\n" in text or "\r" in text:
        escaped = (
            text.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\r\n", "\\n")
            .replace("\n", "\\n")
            .replace("\r", "\\n")
        )
        return f'"{escaped}"'
    return text


def persist_env(updates: dict[str, str], *, path: Path | None = None) -> None:
    """Write ``ENV_KEY=value`` pairs into the project ``.env`` atomically.

    Existing lines are replaced in place so comments and ordering survive;
    unknown keys are appended. The write goes to a sibling temp file first,
    so a crash cannot leave a half-written configuration behind.
    """
    target = path or ENV_PATH
    with _env_lock:
        try:
            original = target.read_text(encoding="utf-8")
        except FileNotFoundError:
            original = ""
        lines = original.splitlines()

        for env_key, value in updates.items():
            line = f"{env_key}={value}"
            pattern = re.compile(rf"^\s*{re.escape(env_key)}\s*=")
            replaced = False
            for index, existing in enumerate(lines):
                if pattern.match(existing):
                    lines[index] = line
                    replaced = True
                    break
            if not replaced:
                lines.append(line)

        content = "\n".join(lines).rstrip("\n") + "\n"
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(f"{target.name}.tmp")
        temp.write_text(content, encoding="utf-8", newline="\n")
        os.replace(temp, target)


def _auth_token() -> str:
    return settings.api_key


def auth_matches(supplied: str | None) -> bool:
    """Constant-time comparison of a supplied token with the configured key."""
    expected = _auth_token()
    if not expected:
        return True
    return bool(supplied) and hmac.compare_digest(str(supplied), expected)


async def _reset_runtime_caches(changed: set[str]) -> list[str]:
    warnings: list[str] = []
    if changed & _LLM_KEYS:
        try:
            from .llm import llm_service

            await llm_service.reset_clients()
        except Exception as exc:  # noqa: BLE001 - cache reset is best effort
            warnings.append(f"LLM client reset failed: {exc}")
    if changed & _STT_KEYS:
        try:
            from .stt import stt_service

            await stt_service.shutdown()
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"STT client reset failed: {exc}")
    if changed & _PIPER_KEYS:
        try:
            from .tts import PiperTTS

            PiperTTS().reset()
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Piper voice reset failed: {exc}")
    return warnings


async def apply_updates(
    values: dict[str, Any],
    *,
    env_path: Path | None = None,
    reset_runtime: bool = True,
) -> dict[str, Any]:
    """Validate and apply a batch of settings, persist them, and report scope.

    Returns ``{settings, updated, restart_required, warnings}`` where
    ``settings`` is a fresh payload so the dashboard can resync.
    """
    global _revision
    if not isinstance(values, dict):
        raise SettingsValidationError({"values": "expected an object of setting values"})

    errors: dict[str, str] = {}
    coerced: dict[str, Any] = {}
    clears: set[str] = set()

    for key, raw in values.items():
        field_ = FIELD_MAP.get(key)
        if field_ is None:
            errors[key] = "unknown setting"
            continue
        if raw is None:
            if field_.kind not in {"text", "textarea", "secret"}:
                errors[key] = "this setting cannot be cleared"
                continue
            coerced[key] = ""
            clears.add(key)
            continue
        if field_.kind == "secret" and raw == "":
            # Blank means "keep the stored key" — the dashboard never receives
            # the real value, so it cannot echo it back.
            continue
        try:
            value = _coerce(field_, raw)
            _validate_range(field_, value)
        except ValueError as exc:
            errors[key] = str(exc)
            continue
        coerced[key] = value

    if errors:
        raise SettingsValidationError(errors)

    changed: set[str] = set()
    env_updates: dict[str, str] = {}
    for key, value in coerced.items():
        current = getattr(settings, key, None)
        if current != value:
            changed.add(key)
        setattr(settings, key, value)
        env_updates[FIELD_MAP[key].env] = _format_env(value)
        # Keep the process environment in sync so a later Settings() build
        # (or the briefing/email helpers that read os.environ) sees the change.
        os.environ[FIELD_MAP[key].env] = str(value) if not isinstance(value, bool) else (
            "true" if value else "false"
        )

    warnings: list[str] = []
    if "api_key" in clears:
        warnings.append("WebSocket authentication is now disabled.")

    if changed:
        try:
            persist_env(env_updates, path=env_path)
        except Exception as exc:  # noqa: BLE001 - live values still applied
            warnings.append(f"Could not write {ENV_PATH.name}: {exc}")

    if reset_runtime and changed:
        warnings.extend(await _reset_runtime_caches(changed))

    active = provider_status()["active"]
    requested = settings.llm_primary_provider
    if active != "none" and active != requested:
        warnings.append(
            f"Primary provider '{requested}' is not configured; Alvin is using '{active}' instead."
        )

    if changed:
        _revision += 1

    return {
        "settings": get_payload(),
        "updated": sorted(changed),
        "restart_required": sorted(
            key for key in changed if FIELD_MAP[key].restart
        ),
        "warnings": warnings,
    }


async def probe_brain(prompt: str = "Reply with exactly: Brain online.") -> dict[str, Any]:
    """Send one tiny live request through the brain's provider chain."""
    try:
        from .llm import llm_service
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"LLM service unavailable: {exc}"}

    if not (llm_service.enabled or llm_service.nvidia_enabled or llm_service.cf_enabled):
        return {
            "ok": False,
            "error": "No brain provider is configured. Add an API key or enable Cloudflare.",
            "provider": "none",
            "model": "",
            "latency_ms": 0,
        }

    provider = llm_service.primary_provider
    model = _provider_model(provider)
    started = time.perf_counter()
    try:
        reply = await asyncio.wait_for(
            llm_service.generate_response(prompt.strip() or "Say hello.", max_tokens=48),
            timeout=max(5.0, settings.llm_timeout_sec + 3.0),
        )
        elapsed = (time.perf_counter() - started) * 1000
        metrics.record_llm_turn(provider, model, elapsed)
        return {
            "ok": bool(reply.strip()),
            "reply": (reply or "").strip()[:600],
            "provider": provider,
            "model": model,
            "latency_ms": round(elapsed, 1),
        }
    except Exception as exc:  # noqa: BLE001 - surfaced to the dashboard
        elapsed = (time.perf_counter() - started) * 1000
        message = f"{type(exc).__name__}: {exc}"
        metrics.record_llm_turn(provider, model, elapsed, ok=False)
        metrics.record_error("brain_probe", message)
        return {
            "ok": False,
            "error": message,
            "provider": provider,
            "model": model,
            "latency_ms": round(elapsed, 1),
        }

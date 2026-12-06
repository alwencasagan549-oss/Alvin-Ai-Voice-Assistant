"""Lightweight in-process telemetry for the Alvin system dashboard.

The settings dashboard is the control plane for the assistant, so it needs a
small amount of runtime truth beyond ``GET /health``: how many turns the brain
has served, how fast they were, and what failed. Everything here is
best-effort and bounded — recording must never slow a turn down or grow without
limit, and losing a sample is always preferable to failing a request.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from typing import Any

# Enough history for the dashboard chart without keeping a session's worth of
# conversation metadata in memory.
LLM_SAMPLE_LIMIT = 120
STT_SAMPLE_LIMIT = 120
ERROR_LIMIT = 30


class Metrics:
    """Thread-safe counters and rolling samples for the dashboard."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._counters: Counter[str] = Counter()
        self._llm_samples: deque[dict[str, Any]] = deque(maxlen=LLM_SAMPLE_LIMIT)
        self._stt_samples: deque[dict[str, Any]] = deque(maxlen=STT_SAMPLE_LIMIT)
        self._errors: deque[dict[str, Any]] = deque(maxlen=ERROR_LIMIT)

    # --- recording ----------------------------------------------------- #
    def inc(self, name: str, amount: int = 1) -> None:
        """Increment a named counter (e.g. ``intent_matches``)."""
        with self._lock:
            self._counters[name] += amount

    def record_llm_turn(
        self,
        provider: str,
        model: str,
        latency_ms: float,
        *,
        total_ms: float | None = None,
        ok: bool = True,
    ) -> None:
        """Record one completed LLM turn.

        ``latency_ms`` is time-to-first-sentence for streaming turns (the part
        a listener actually feels) and full latency for blocking turns.
        """
        sample = {
            "t": round(time.time(), 3),
            "provider": provider or "unknown",
            "model": model or "",
            "ms": round(max(0.0, latency_ms), 1),
            "total_ms": round(max(0.0, total_ms if total_ms is not None else latency_ms), 1),
            "ok": bool(ok),
        }
        with self._lock:
            self._llm_samples.append(sample)
            self._counters["llm_turns" if ok else "llm_errors"] += 1

    def record_stt_turn(
        self,
        model: str,
        latency_ms: float,
        *,
        ok: bool = True,
        audio_seconds: float | None = None,
    ) -> None:
        """Record one completed transcription (partial or final)."""
        sample = {
            "t": round(time.time(), 3),
            "model": model or "unknown",
            "ms": round(max(0.0, latency_ms), 1),
            "ok": bool(ok),
            "audio_sec": round(audio_seconds, 2) if audio_seconds is not None else None,
        }
        with self._lock:
            self._stt_samples.append(sample)
            self._counters["stt_turns" if ok else "stt_errors"] += 1

    def record_error(self, source: str, message: str) -> None:
        """Record a failure for the dashboard's recent-errors list."""
        with self._lock:
            self._errors.append(
                {
                    "t": round(time.time(), 3),
                    "source": source,
                    "message": str(message)[:300],
                }
            )

    # --- reading ------------------------------------------------------- #
    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-safe view of the current telemetry."""
        with self._lock:
            return {
                "uptime_sec": round(time.time() - self._started_at, 1),
                "counters": dict(self._counters),
                "llm": {
                    "samples": list(self._llm_samples),
                    "last": self._llm_samples[-1] if self._llm_samples else None,
                },
                "stt": {
                    "samples": list(self._stt_samples),
                    "last": self._stt_samples[-1] if self._stt_samples else None,
                },
                "errors": list(reversed(self._errors)),
            }


metrics = Metrics()

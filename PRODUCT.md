# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Single known user — the developer (Alwen) on their own Windows machine. The assistant addresses the user as "sir" in a formal J.A.R.V.I.S. register. The weather defaults to Cagayan de Oro; the briefing reads the user's own Gmail and Google Tasks; intents include "turn off my laptop". There is no multi-user flow, onboarding, or account system.

## Product Purpose

A low-latency, real-time voice assistant that lives on the user's desktop. The user speaks → VAD endpoints → STT (Groq/Cloudflare primary + local faster-whisper fallback) → LLM (Cloudflare Workers AI primary / NVIDIA NIM / Kilo AI gateway fallback, with web search tool calling) → TTS (edge-tts sentence-streamed → Piper local fallback) → Alvin speaks back. All over a single WebSocket with barge-in (interruption) support.

Success means: sub-2-second turn latency on short replies, reliable barge-in, deterministic device commands that never reach the LLM, and a briefing that fires instantly on "Alvin, wake up" with live weather, tasks, and email.

## Positioning

The only voice assistant that runs the full pipeline locally on your Windows desktop with a J.A.R.V.I.S.-style holographic HUD, deterministic intent routing for device control (volume, lights, media, apps, camera, shutdown), and a web "control plane" dashboard that embeds inside the HUD — no cloud dependency for the core loop, and no subscription.

## Operating Context

- Daily driver on a Windows 11 desktop. Backend (`run-all.py`) starts at login or on demand; the HUD starts hidden and appears fullscreen on "Alvin, wake up".
- Microphone runs continuously in the background (or via global Shift+Z push-to-talk).
- Backend listens on `http://localhost:8000`; WebSocket at `ws://127.0.0.1:8000/ws/transcribe`.
- React dashboard served at `http://localhost:5173` (Vite dev) and embedded in the HUD via QWebEngineView (F2).
- Credentials in `.env` (LLM providers, Groq STT, optional Tavily, Gmail app password, Google Tasks OAuth). Secrets never leave the machine; Gmail/Tasks access is read-only.
- Deterministic intents (~20) execute locally with zero LLM round-trip.
- Wake-up briefing: time-aware greeting → current weather (Open-Meteo + MET Norway, no key) → open Google Tasks → latest unread Gmail header → closing question. Cached and prefetched.
- Optional: speaker identification (ECAPA-TDNN), web search (Tavily + DuckDuckGo), ad-free YouTube playback (yt-dlp + local player).

## Capabilities and Constraints

- Voice pipeline: VAD (silero, 32 ms frames) → STT → LLM → TTS, all streaming.
- STT: Cloudflare Workers AI primary + Groq fallback + local faster-whisper offline.
- LLM: Cloudflare Workers AI primary / NVIDIA NIM / Kilo AI gateway failover chain. Web search tool calling (Tavily primary + DDG fallback, 5 min cache).
- TTS: edge-tts sentence-chunked 16 kHz PCM streaming; Piper local fallback.
- Echo/self-trigger suppression: filter mode (drop echoes) or gate mode (mute mic during playback).
- Push-to-talk: global Shift+Z hotkey (pynput), auto-disabled during TTS (barge-in safety).
- Deterministic intents: stop/pause/resume, mute/unmute (mic + speaker), volume, lights, next/previous/play, query_time, open_system, wake, wake_up, show_home, shutdown, shutdown_laptop.
- Speaker identification (opt-in, ~2 GB deps): ECAPA-TDNN embeddings, enrollment CLI.
- Settings API: `/api/settings` (GET/PUT), `/api/brain/test`, `/api/metrics`. Hot-applies to process-wide config; writes to `.env` for persistence; secrets never returned; restart-tagged fields flagged.
- Metrics: in-process telemetry (bounded deques, never slows a turn).
- Camera: Windows browser-tab automation for YouTube stop; vision stub for "what do you see".
- No cloud account, no telemetry off-machine, no mandatory keys for local-only operation.

## Brand Commitments

- Name: **ALVIN AI** / **Alvin AI Voice Assistant**. Wordmark: `ALVIN<span>AI</span>`.
- Voice: formal J.A.R.V.I.S. register, addresses the user as **"sir"** everywhere (spoken briefing, HUD, dashboard copy, empty states, error messages).
- Visual world: deep navy/cyan holographic — `#020912` bg, `#00e5ff` cyan, `#dff8ff` ice, `#1e90ff` blue, `#ffb020` amber, `#ff3b5c` red, `#2dffb3` green.
- Fonts: **Orbitron** (display), **Rajdhani** (sans), **Share Tech Mono** (mono) — used in both HUD (Qt) and dashboard (web).
- Read-only stance on external data: Gmail (IMAP, BODY.PEEK, never marks read), Google Tasks (read-only OAuth scope), weather (no key, CC BY 4.0 MET Norway).

## Evidence on Hand

- README.md (full install guide, briefing sample, voice command table, config table, project layout)
- AGENTS.md (protocol spec, WebSocket schema, intent registry, internals)
- PRESS_TO_TALK_PRD.md (feature PRD)
- Working briefing text template in `app/briefing.py`
- Intent registry in `app/intents.py` (hardcoded confirmations including "sir")
- Real config schema in `app/config.py` + `.env.example`
- Dashboard: 5 pages (Overview, Brain, Voice, Behavior, System) + components, hooks, tokens in `alvin-ai-dashboard/src/styles.css`
- HUD: PySide6 widgets (radar, wave strip, mic orb, transcript log, system panel) in `alvin_hud.py`
- Tests: unit, integration (throwaway server + sample WAV), manual client scripts
- Voice catalogue script + sample MP3s (not committed)

## Product Principles

1. **Local-first, no mandatory cloud** — the core loop runs on your machine; cloud keys are optional upgrades for quality/speed.
2. **Deterministic over probabilistic for device control** — volume, lights, media, shutdown never touch the LLM; they are fixed intents matched on normalized transcripts.
3. **Sub-second honesty** — latency is measured and shown (dashboard metrics); warm-ups remove cold-start tax; losing a telemetry sample is always preferable to slowing a turn.
4. **Read-only by default** — external integrations (Gmail, Tasks, weather) never write back; secrets never leave the process.
5. **The HUD is the face; the dashboard is the control plane** — visual language originates in the holographic desktop surface; the web dashboard matches it and embeds inside it.

## Accessibility & Inclusion

No product-specific accessibility requirement established. The holographic cyan-on-navy palette meets WCAG AA contrast for primary text. The voice assistant is inherently speech-first; the dashboard is a settings surface, not a daily interaction surface.
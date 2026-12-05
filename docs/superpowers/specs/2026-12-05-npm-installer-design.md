# Design: npm installer + cross-platform setup + README update

**Date:** 2026-12-05
**Repo:** Alvin AI Voice Assistant (`/home/phantom/Documents/Alvin-Ai-Voice-Assistant`)
**Status:** Implemented — `start.bat` deleted, replaced by `bin/alvin.ps1` (Windows) and `bin/alvin` (Linux/macOS).

## Intent and why

The user wants three things:
1. An **updated README** — Linux + Windows quick start, npm section, API-key setup flow (legacy `start.bat` removed, replaced by `bin/alvin.ps1`).
2. **Linux and Windows installers** — one-click setup so a new user can get Alvin running without manual venv/pip steps.
3. **npm installability** — `npm install -g alvin-ai` then `alvin` should set up and launch the assistant.

Alvin is a Python voice assistant (FastAPI + PySide6 HUD + React dashboard). npm cannot bundle a Python runtime reasonably, so the npm package is a **wrapper**: it checks Python, creates a venv, installs `requirements.txt`, prompts for API keys, writes `.env`, and launches `run-all.py`. Users still need Python pre-installed (declared prerequisite, like Node.js is for the dashboard today).

## Goals

- New user runs `npm install -g alvin-ai && alvin` and gets a working Alvin backend + HUD.
- Installer works on Linux (`install.sh`) and Windows (`install.ps1`).
- Installer interactively prompts for the API keys needed to run (GROQ, Cloudflare CF_API_KEY/CF_ACCOUNT_ID, Kilo LLM_API_KEY), writes them into `.env`, and leaves all other settings at `.env.example` defaults.
- Updated README covers Linux quick start, Windows quick start, npm install, API key setup, and the dashboard.
- Existing Windows behavior (hidden HUD until "Alvin, wake up") is preserved via `bin/alvin.ps1`.

## Non-goals

- Bundling a Python interpreter inside the npm package (too large, platform-specific, hard to maintain).
- Publishing the Python backend to PyPI (out of scope; npm is the requested channel).
- Auto-configuring Gmail IMAP, Google Tasks OAuth, Tavily, or NVIDIA NIM in the installer (optional; user can add later in `.env`).
- The React dashboard auto-starting (it remains a separate `npm install && npm run dev` in `alvin-ai-dashboard/`, or "Alvin, show dashboard").

## Anti-goals (failure even if it technically works)

- Installer silently skips API keys and Alvin fails on first turn with a confusing error.
- Linux user has to manually create a venv or run pip.
- Windows user needs PowerShell execution-policy changes beyond what the installer documents.
- `.env` with real keys gets committed to git (`.env` is gitignored; installer writes it locally only).

## Constraints

- Python 3.12+ is required (declared prerequisite; installer checks and errors clearly if missing).
- `node`/`npm` required to install the package (declared prerequisite).
- The `.env` file is gitignored and must never be committed.
- The installer must not overwrite an existing `.env` without warning (preserve user's configured keys).
- Graphify rules: after modifying code, run `graphify update .` to keep the graph current.

## Approaches considered

**A) npm wrapper package (chosen)**
- Root `package.json` with `bin/alvin` (Linux shell) + `bin/alvin.ps1` (Windows PowerShell).
- `bin` script: check Python → venv → `pip install -r requirements.txt` → prompt keys → write `.env` → `python run-all.py`.
- Trade-off: users need Python pre-installed. Honest, lightweight, easy to update.

**B) Standalone `install.sh` + `install.ps1` only, dashboard-only on npm**
- Doesn't match "install the whole app on npm"; two channels to maintain. Dropped.

**C) Embedded Python runtime in npm**
- Hundreds of MB per platform, complex builds. Dropped.

## What was decided (this session)

- Package name: `alvin-ai` (user to confirm npm availability; fallback `alvin-assistant` if taken).
- Installer prompts for: `GROQ_API_KEY`, `CF_API_KEY`, `CF_ACCOUNT_ID`, `LLM_API_KEY` (essential for STT + LLM).
- Required in installer: `TAVILY_API_KEY` (web search is now mandatory — no key-free fallback forced at install time; DuckDuckGo still works as runtime fallback if Tavily fails).
- Optional/skipped in installer: `NVIDIA_API_KEY`, email IMAP credentials (user adds manually in `.env` if needed). Gemini has been removed entirely from the AI system core.
- Windows launcher keeps hidden-HUD behavior (`run-all.py --hud --hidden`).
- Linux shows the HUD by default (`run-all.py --hud`); `--hidden` flag available.

## Files to create/modify

1. **`package.json`** (new, root) — npm package manifest with `bin`, `files`, `scripts`.
2. **`bin/alvin`** (new) — Linux/macOS setup + launch shell script.
3. **`bin/alvin.ps1`** (new) — Windows PowerShell setup + launch script.
4. **`install.sh`** (new) — Linux one-command installer (thin wrapper that invokes `bin/alvin` logic).
5. **`install.ps1`** (new) — Windows one-command installer (thin wrapper that invokes `bin/alvin.ps1` logic).
6. **`README.md`** (modify) — add Linux quick start, Windows quick start, npm install section, API key setup flow, preserve existing Windows/content.

## What's left to the builder

- Exact npm package name (confirm `alvin-ai` is available; pick fallback if not).
- Whether the Windows `.ps1` should handle execution policy (`Set-ExecutionPolicy`) or just document it.
- Whether to include a `--no-key-prompt` / non-interactive flag for CI/automated installs.
- Testing the installer end-to-end on Linux (this machine) — Windows can't be tested here.

## Approval

Approve this design, or say what to change. Once approved, I'll build the files in order: `package.json` → `bin/alvin` → `bin/alvin.ps1` → `install.sh`/`install.ps1` → `README.md`.
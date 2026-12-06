# Alvin AI — Windows installer + launcher.
#
# Checks Python, creates a venv, installs dependencies, prompts for API keys,
# writes .env, and launches the Alvin backend + holographic HUD.
#
# Usage:
#   .\bin\alvin.ps1
#   or: npm install -g alvin-ai && alvin
#
# Notes:
#   - Requires Python 3.12+ (https://www.python.org/downloads/)
#   - Requires PowerShell 5.1+ (built into Windows 10/11)
#   - If script execution is blocked, run once in an admin PowerShell:
#       Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
#     or bypass for this run: powershell -ExecutionPolicy Bypass -File bin\alvin.ps1

$ErrorActionPreference = "Stop"
$PROJECT_DIR = Split-Path -Parent $PSScriptRoot
Push-Location $PROJECT_DIR

Write-Host ""
Write-Host "=============================================="
Write-Host "  Alvin AI Voice Assistant — Setup & Launch"
Write-Host "=============================================="
Write-Host ""

# ── 1. Check Python ─────────────────────────────────────────────────────────
$pythonCmd = Get-Command "python3" -ErrorAction SilentlyContinue
if (-not $pythonCmd) {
    $pythonCmd = Get-Command "python" -ErrorAction SilentlyContinue
}

if (-not $pythonCmd) {
    Write-Host "❌ Python 3 is required but not found on PATH." -ForegroundColor Red
    Write-Host "   Install Python 3.12+ from https://www.python.org/downloads/"
    exit 1
}

$versionOutput = & $pythonCmd.Source -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
$pyVersion = [version]$versionOutput

if ($pyVersion -lt [version]"3.12") {
    Write-Host "❌ Python 3.12+ is required. Found Python $versionOutput." -ForegroundColor Red
    Write-Host "   Install Python 3.12+ from https://www.python.org/downloads/"
    exit 1
}

Write-Host "✓ Python $versionOutput detected" -ForegroundColor Green

# ── 2. Create venv ──────────────────────────────────────────────────────────
$VENV_DIR = Join-Path $PROJECT_DIR ".venv"

if (-not (Test-Path (Join-Path $VENV_DIR "Scripts\python.exe"))) {
    Write-Host ""
    Write-Host "Creating virtual environment at .venv ..."
    & $pythonCmd.Source -m venv $VENV_DIR
    Write-Host "✓ Virtual environment created" -ForegroundColor Green
} else {
    Write-Host "✓ Virtual environment already exists" -ForegroundColor Green
}

$venvPython = Join-Path $VENV_DIR "Scripts\python.exe"
$venvScripts = Join-Path $VENV_DIR "Scripts"

# ── 3. Install dependencies ─────────────────────────────────────────────────
Write-Host ""
Write-Host "Installing Python dependencies (pip install -r requirements.txt) ..."
& $venvPython -m pip install --upgrade pip > $null 2>&1
& $venvPython -m pip install -r requirements.txt
Write-Host "✓ Dependencies installed" -ForegroundColor Green

# ── 4. API key prompts ──────────────────────────────────────────────────────
$ENV_FILE = Join-Path $PROJECT_DIR ".env"
$ENV_EXAMPLE = Join-Path $PROJECT_DIR ".env.example"

$SKIP_KEYS = $false
if (Test-Path $ENV_FILE) {
    Write-Host ""
    Write-Host "⚠️  .env already exists at $ENV_FILE" -ForegroundColor Yellow
    $response = Read-Host "Overwrite it with fresh setup? (y/N)"
    if ($response -ne "y" -and $response -ne "Y") {
        Write-Host "   Keeping existing .env. Skipping API key setup."
        $SKIP_KEYS = $true
    }
}

if (-not $SKIP_KEYS) {
    Write-Host ""
    Write-Host "=============================================="
    Write-Host "  API Key Setup"
    Write-Host "=============================================="
    Write-Host ""
    Write-Host "Alvin needs API keys for speech-to-text and LLM."
    Write-Host "Get your keys from:"
    Write-Host "  • Groq (STT):    https://console.groq.com/keys"
    Write-Host "  • Cloudflare:    https://dash.cloudflare.com/ (Workers AI, free tier)"
    Write-Host "  • Kilo AI (LLM): https://app.kilo.ai"
    Write-Host "  • Tavily (web search - REQUIRED): https://tavily.com"
    Write-Host ""
    Write-Host "Press Enter to skip an optional key (defaults from .env.example will apply)."
    Write-Host ""

    # Required: Tavily API key
    do {
        $TAVILY_KEY = Read-Host "TAVILY_API_KEY (required for web search)"
        if (-not $TAVILY_KEY) {
            Write-Host "   ⚠️  TAVILY_API_KEY is required. Please enter a key from https://tavily.com" -ForegroundColor Yellow
        }
    } while (-not $TAVILY_KEY)

    $GROQ_KEY = Read-Host "GROQ_API_KEY (default STT, recommended)"
    $CF_KEY = Read-Host "CF_API_KEY (Cloudflare LLM primary, recommended)"
    $CF_ACCT = Read-Host "CF_ACCOUNT_ID (Cloudflare account ID)"
    $LLM_KEY = Read-Host "LLM_API_KEY (Kilo AI fallback LLM, from https://app.kilo.ai)"
    $NVIDIA_KEY = Read-Host "NVIDIA_API_KEY (optional NVIDIA NIM fallback)"
}

# ── 5. Write .env ───────────────────────────────────────────────────────────
if (-not $SKIP_KEYS) {
    Write-Host ""
    Write-Host "Writing .env ..."

    # Start from .env.example
    Copy-Item $ENV_EXAMPLE $ENV_FILE -Force

    $content = Get-Content $ENV_FILE -Raw

    # Replace required Tavily key
    $content = $content -replace "^TAVILY_API_KEY=.*$", "TAVILY_API_KEY=$TAVILY_KEY"

    # Replace optional keys if provided
    if ($GROQ_KEY) { $content = $content -replace "^GROQ_API_KEY=.*$", "GROQ_API_KEY=$GROQ_KEY" }
    if ($CF_KEY) { $content = $content -replace "^CF_API_KEY=.*$", "CF_API_KEY=$CF_KEY" }
    if ($CF_ACCT) { $content = $content -replace "^CF_ACCOUNT_ID=.*$", "CF_ACCOUNT_ID=$CF_ACCT" }
    if ($LLM_KEY) { $content = $content -replace "^LLM_API_KEY=.*$", "LLM_API_KEY=$LLM_KEY" }
    if ($NVIDIA_KEY) { $content = $content -replace "^NVIDIA_API_KEY=.*$", "NVIDIA_API_KEY=$NVIDIA_KEY" }

    Set-Content -Path $ENV_FILE -Value $content
    Write-Host "✓ .env written at $ENV_FILE" -ForegroundColor Green
}

# ── 6. Launch Alvin ─────────────────────────────────────────────────────────
Write-Host ""
Write-Host "=============================================="
Write-Host "  Starting Alvin AI..."
Write-Host "=============================================="
Write-Host "Say 'Alvin, wake up' to show the holographic HUD."
Write-Host "Press Ctrl+C to stop."
Write-Host ""

# Hidden HUD by default on Windows (matches the legacy start.bat behavior). Pass --hidden explicitly
# if you want the HUD to stay hidden until "Alvin, wake up".
$alvinArgs = @("--hud", "--hidden")
& $venvPython run-all.py @alvinArgs

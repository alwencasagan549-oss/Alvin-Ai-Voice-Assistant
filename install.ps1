# Alvin AI — Windows one-command installer.
#
# Thin wrapper that runs the full setup from bin/alvin.ps1.
#
# One-liner (PowerShell):
#   iwr -useb https://raw.githubusercontent.com/alwencasagan549-oss/Alvin-Ai-Voice-Assistant/main/install.ps1 | iex
#
# Or locally: .\install.ps1

param(
  [switch]$NoKeyPrompt
)

$ErrorActionPreference = "Stop"
$PROJECT_DIR = Split-Path -Parent $PSCommandPath

# If bin/alvin.ps1 exists locally, run it directly (repo checkout).
$alvinScript = Join-Path $PROJECT_DIR "bin\alvin.ps1"
if (Test-Path $alvinScript) {
  & $alvinScript @PSBoundParameters
  exit $LASTEXITCODE
}

# Otherwise fetch bin/alvin.ps1 from GitHub and run it.
$tmpDir = [System.IO.Path]::GetTempPath()
$alvinUrl = "https://raw.githubusercontent.com/alwencasagan549-oss/Alvin-Ai-Voice-Assistant/main/bin/alvin.ps1"
$alvinPath = Join-Path $tmpDir "alvin.ps1"

try {
  Invoke-WebRequest -Uri $alvinUrl -OutFile $alvinPath -ErrorAction Stop
  & $alvinPath @PSBoundParameters
  exit $LASTEXITCODE
} catch {
  Write-Host "❌ Failed to fetch installer from GitHub. Are you connected to the internet?" -ForegroundColor Red
  exit 1
}

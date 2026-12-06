#!/usr/bin/env bash
# Alvin AI — Linux one-command installer.
#
# One-liner: curl -fsSL https://raw.githubusercontent.com/alwencasagan549-oss/Alvin-Ai-Voice-Assistant/main/install.sh | bash
# Or locally: ./install.sh

set -euo pipefail

if ! ( : </dev/tty ) 2>/dev/null; then
  echo "An interactive terminal is required for API key setup. Run install.sh from a terminal." >&2
  exit 1
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" >/dev/null 2>&1 && pwd)"
ALVIN_SCRIPT="$SCRIPT_DIR/bin/alvin"
if [[ ! -f "$ALVIN_SCRIPT" ]]; then
  DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
  if [[ "$DATA_HOME" != /* ]]; then
    DATA_HOME="$HOME/.local/share"
  fi
  INSTALL_DIR="$DATA_HOME/alvin-ai"

  if [[ -f "$INSTALL_DIR/bin/alvin" ]]; then
    ALVIN_SCRIPT="$INSTALL_DIR/bin/alvin"
  elif [[ -e "$INSTALL_DIR" ]]; then
    echo "❌ Alvin install directory exists but is incomplete: $INSTALL_DIR" >&2
    exit 1
  else
    echo "Cloning Alvin AI repository to $INSTALL_DIR..."
    mkdir -p "$DATA_HOME"
    git clone --depth 1 https://github.com/alwencasagan549-oss/Alvin-Ai-Voice-Assistant.git "$INSTALL_DIR"
    ALVIN_SCRIPT="$INSTALL_DIR/bin/alvin"
  fi
fi

echo ""
echo "Alvin can start automatically after you sign in to this Linux account."
echo "The HUD will start hidden and appear when you say 'Alvin, wake up'."
ENABLE_AUTOSTART="n"
read -rp "Would you like Alvin AI to start automatically when you sign in? (y/N): " ENABLE_AUTOSTART </dev/tty || true

if [[ "$ENABLE_AUTOSTART" =~ ^[Yy]$ ]]; then
  ALVIN_ENABLE_AUTOSTART=1 bash "$ALVIN_SCRIPT" "$@" </dev/tty
else
  ALVIN_ENABLE_AUTOSTART=0 bash "$ALVIN_SCRIPT" "$@" </dev/tty
fi

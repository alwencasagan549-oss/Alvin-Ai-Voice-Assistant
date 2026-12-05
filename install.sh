#!/usr/bin/env bash
# Alvin AI — Linux one-command installer.
#
# One-liner: curl -fsSL https://raw.githubusercontent.com/alwencasagan549-oss/Alvin-Ai-Voice-Assistant/main/install.sh | bash
# Or locally: ./install.sh

set -euo pipefail

# ── If inside a repo checkout, run bin/alvin directly ───────────────────────
if [ -x "./bin/alvin" ]; then
  exec bash ./bin/alvin "$@"
fi

# ── Otherwise, clone the repo to a temp dir and run the installer from there ─
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Cloning Alvin AI repository..."
git clone --depth 1 https://github.com/alwencasagan549-oss/Alvin-Ai-Voice-Assistant.git "$TMP_DIR"

cd "$TMP_DIR"
exec bash ./bin/alvin "$@"

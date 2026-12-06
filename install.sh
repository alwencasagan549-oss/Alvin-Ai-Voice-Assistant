#!/usr/bin/env bash
# Alvin AI — Linux one-command installer.
#
# One-liner: curl -fsSL https://raw.githubusercontent.com/alwencasagan549-oss/Alvin-Ai-Voice-Assistant/main/install.sh | bash
# Or locally: ./install.sh

set -eo pipefail

TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Cloning Alvin AI repository..."
git clone --depth 1 https://github.com/alwencasagan549-oss/Alvin-Ai-Voice-Assistant.git "$TMP_DIR"

exec bash "$TMP_DIR/bin/alvin" "$@"

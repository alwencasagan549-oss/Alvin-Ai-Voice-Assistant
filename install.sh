#!/usr/bin/env bash
# Alvin AI — Linux one-command installer.
#
# Thin wrapper that downloads/runs the full setup from bin/alvin.
# One-liner: curl -fsSL https://raw.githubusercontent.com/alwencasagan549-oss/Alvin-Ai-Voice-Assistant/main/install.sh | bash
#
# Or locally: ./install.sh

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Alvin AI — Linux Installer"
echo ""

# If bin/alvin exists locally, run it directly (repo checkout).
if [ -x "$PROJECT_DIR/bin/alvin" ]; then
  exec bash "$PROJECT_DIR/bin/alvin" "$@"
fi

# Otherwise, try to fetch bin/alvin from GitHub and run it.
if command -v curl >/dev/null 2>&1; then
  FETCH="curl -fsSL"
elif command -v wget >/dev/null 2>&1; then
  FETCH="wget -qO-"
else
  echo "❌ curl or wget is required to fetch the installer."
  exit 1
fi

TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

$FETCH https://raw.githubusercontent.com/alwencasagan549-oss/Alvin-Ai-Voice-Assistant/main/bin/alvin > "$TMP_DIR/alvin"
chmod +x "$TMP_DIR/alvin"
exec bash "$TMP_DIR/alvin" "$@"

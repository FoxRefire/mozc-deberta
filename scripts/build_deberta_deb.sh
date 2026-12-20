#!/usr/bin/env bash
# Build a Debian package that installs the DeBERTa-enabled Mozc server
# together with the iBus Mozc engine.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
exec "$ROOT_DIR/scripts/package_deberta.sh" --frontend ibus --format deb "$@"

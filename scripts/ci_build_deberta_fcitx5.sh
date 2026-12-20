#!/usr/bin/env bash
# Compatibility wrapper for the multi-package DeBERTa CI build.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
exec "$ROOT_DIR/scripts/ci_build_deberta_packages.sh" "$@"

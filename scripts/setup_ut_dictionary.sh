#!/usr/bin/env bash
# Generate the merged Mozc UT dictionary used by the OSS dictionary build.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_FILE="$ROOT_DIR/src/data/dictionary_oss/dictionary_ut.txt"
WORK_DIR="${MOZC_UT_WORK_DIR:-$HOME/.local/src/merge-ut-dictionaries}"

if [[ -s "$OUT_FILE" ]]; then
  echo "UT dictionary already exists at $OUT_FILE"
  exit 0
fi

if [[ ! -d "$WORK_DIR/.git" ]]; then
  git clone --depth 1 https://github.com/utuhiro78/merge-ut-dictionaries.git \
    "$WORK_DIR"
fi

cd "$WORK_DIR/src/merge"
sh make.sh
cp mozcdic-ut.txt "$OUT_FILE"
echo "Wrote $OUT_FILE"

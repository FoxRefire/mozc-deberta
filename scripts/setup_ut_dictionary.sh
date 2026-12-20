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

if ! command -v git >/dev/null 2>&1; then
  echo "git is required to generate the UT dictionary" >&2
  exit 1
fi
if ! command -v bzip2 >/dev/null 2>&1; then
  echo "bzip2 is required to generate the UT dictionary" >&2
  exit 1
fi

# merge-ut-dictionaries invokes `python`. Provide a shim when only python3 exists.
PYTHON_SHIM_DIR=""
if ! command -v python >/dev/null 2>&1; then
  if ! command -v python3 >/dev/null 2>&1; then
    echo "python or python3 is required to generate the UT dictionary" >&2
    exit 1
  fi
  PYTHON_SHIM_DIR="$(mktemp -d)"
  ln -s "$(command -v python3)" "$PYTHON_SHIM_DIR/python"
  export PATH="$PYTHON_SHIM_DIR:$PATH"
fi

cleanup() {
  if [[ -n "$PYTHON_SHIM_DIR" ]]; then
    rm -rf "$PYTHON_SHIM_DIR"
  fi
}
trap cleanup EXIT

if [[ ! -d "$WORK_DIR/.git" ]]; then
  git clone --depth 1 https://github.com/utuhiro78/merge-ut-dictionaries.git \
    "$WORK_DIR"
fi

cd "$WORK_DIR/src/merge"
sh make.sh
cp mozcdic-ut.txt "$OUT_FILE"
test -s "$OUT_FILE"
echo "Wrote $OUT_FILE"

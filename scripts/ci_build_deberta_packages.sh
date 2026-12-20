#!/usr/bin/env bash
# Prepare DeBERTa runtimes and build Fcitx5/iBus Debian and RPM packages.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SRC_DIR="$ROOT_DIR/src"
OUT_DIR="${1:-$ROOT_DIR/dist}"

export PATH="$HOME/.local/bin:$PATH"
export MOZC_DEBERTA_MODEL_DIR="${MOZC_DEBERTA_MODEL_DIR:-$HOME/.mozc/deberta-v3-base-japanese}"
export MOZC_DEB_VERSION="${MOZC_DEB_VERSION:-${MOZC_PKG_VERSION:-3.35.6354-deberta6}}"
# Linux desktop packages do not need the Android SDK. If a CI runner still
# points ANDROID_HOME at a removed SDK, Bazel fails while analyzing targets.
unset ANDROID_HOME ANDROID_SDK_ROOT
export ANDROID_NDK_HOME=

"$ROOT_DIR/scripts/setup_deberta_reranker.sh"
"$ROOT_DIR/scripts/setup_ut_dictionary.sh"

# The ONNX export toolchain is no longer needed once model.onnx exists.
rm -rf "$HOME/.local/src/deberta-export-venv" "$HOME/.cache/pip" || true

BAZEL_ARGS=(
  --config release_build
  --linkopt=-Wl,-rpath,/usr/lib/mozc
  --modify_execution_info=CppLink=+no-cache
)
if [[ -n "${BAZEL_DISK_CACHE:-}" ]]; then
  BAZEL_ARGS+=(--disk_cache="$BAZEL_DISK_CACHE")
fi
if [[ -n "${BAZEL_REPO_CACHE:-}" ]]; then
  BAZEL_ARGS+=(--repository_cache="$BAZEL_REPO_CACHE")
fi

cd "$SRC_DIR"
bazelisk build //unix:package //unix/fcitx5:fcitx5-mozc.so "${BAZEL_ARGS[@]}"

mkdir -p "$OUT_DIR"
"$ROOT_DIR/scripts/package_deberta.sh" --frontend fcitx5 --format deb "$OUT_DIR"
"$ROOT_DIR/scripts/package_deberta.sh" --frontend ibus --format deb "$OUT_DIR"
"$ROOT_DIR/scripts/package_deberta.sh" --frontend fcitx5 --format rpm "$OUT_DIR"
"$ROOT_DIR/scripts/package_deberta.sh" --frontend ibus --format rpm "$OUT_DIR"

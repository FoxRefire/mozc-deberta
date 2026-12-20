#!/usr/bin/env bash
# Download ku-nlp/deberta-v3-base-japanese and export the RTD scorer to ONNX.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${MOZC_DEBERTA_MODEL_DIR:-$HOME/.mozc/deberta-v3-base-japanese}"
HF_BASE="https://huggingface.co/ku-nlp/deberta-v3-base-japanese/resolve/main"
ORT_VERSION="1.22.0"
SPM_PREFIX="$ROOT_DIR/src/supplemental_model/runtime/sentencepiece"
ORT_PREFIX="$ROOT_DIR/src/supplemental_model/runtime/onnxruntime"

mkdir -p "$MODEL_DIR" "$HOME/.local/src" "$HOME/.local/bin"

if ! command -v bazelisk >/dev/null 2>&1 && [[ ! -x "$HOME/.local/bin/bazelisk" ]]; then
  curl -fsSL -o "$HOME/.local/bin/bazelisk" \
    "https://github.com/bazelbuild/bazelisk/releases/download/v1.27.0/bazelisk-linux-amd64"
  chmod +x "$HOME/.local/bin/bazelisk"
fi

restore_runtime_package_files() {
  local prefix="$1"
  mkdir -p "$prefix"
  if [[ ! -f "$prefix/BUILD.bazel" || ! -d "$prefix/stub" ]]; then
    git -C "$ROOT_DIR" checkout -- \
      "${prefix#"$ROOT_DIR"/}/BUILD.bazel" \
      "${prefix#"$ROOT_DIR"/}/stub"
  fi
}

if [[ ! -f "$ORT_PREFIX/include/onnxruntime_cxx_api.h" ]]; then
  curl -fL -o "$HOME/.local/src/onnxruntime-linux-x64-${ORT_VERSION}.tgz" \
    "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz"
  tar -xzf "$HOME/.local/src/onnxruntime-linux-x64-${ORT_VERSION}.tgz" -C "$HOME/.local/src"
  EXTRACTED="$HOME/.local/src/onnxruntime-linux-x64-${ORT_VERSION}"
  mkdir -p "$ORT_PREFIX"
  # Keep the checked-in Bazel package files. Replacing the whole directory
  # would delete BUILD.bazel and the stub sources.
  rm -rf "$ORT_PREFIX/include" "$ORT_PREFIX/lib"
  cp -a "$EXTRACTED/include" "$EXTRACTED/lib" "$ORT_PREFIX/"
fi
restore_runtime_package_files "$ORT_PREFIX"

if [[ ! -f "$SPM_PREFIX/include/sentencepiece_processor.h" ]]; then
  if [[ ! -d "$HOME/.local/src/sentencepiece" ]]; then
    git clone --depth 1 --branch v0.2.0 https://github.com/google/sentencepiece.git \
      "$HOME/.local/src/sentencepiece"
  fi
  # GCC 15 requires an explicit cstdint include.
  if ! grep -q "#include <cstdint>" "$HOME/.local/src/sentencepiece/src/sentencepiece_processor.h"; then
    sed -i 's/#include <vector>/#include <cstdint>\n#include <vector>/' \
      "$HOME/.local/src/sentencepiece/src/sentencepiece_processor.h"
  fi
  cmake -S "$HOME/.local/src/sentencepiece" -B "$HOME/.local/src/sentencepiece-build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$SPM_PREFIX" \
    -DSPM_ENABLE_SHARED=ON -DSPM_BUILD_TEST=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5
  cmake --build "$HOME/.local/src/sentencepiece-build" -j"$(nproc)"
  cmake --install "$HOME/.local/src/sentencepiece-build"
fi
restore_runtime_package_files "$SPM_PREFIX"

# Hide SentencePiece's bundled protobuf/absl so they do not collide with Mozc.
if [[ -f "$SPM_PREFIX/lib/libsentencepiece.a" ]]; then
  MAP_FILE="$(mktemp)"
  cat > "$MAP_FILE" <<'EOF'
{
  global:
    *sentencepiece*;
    *SentencePiece*;
  local:
    *;
};
EOF
  g++ -shared -Wl,-soname,libsentencepiece.so.0 -Wl,-Bsymbolic \
    -Wl,--whole-archive "$SPM_PREFIX/lib/libsentencepiece.a" -Wl,--no-whole-archive \
    -Wl,--version-script="$MAP_FILE" \
    -o "$SPM_PREFIX/lib/libsentencepiece.so.0.0.0" \
    -lpthread -lm -ldl
  ln -sfn libsentencepiece.so.0.0.0 "$SPM_PREFIX/lib/libsentencepiece.so.0"
  ln -sfn libsentencepiece.so.0 "$SPM_PREFIX/lib/libsentencepiece.so"
  rm -f "$MAP_FILE"
fi

for file in config.json tokenizer.json tokenizer_config.json special_tokens_map.json \
            spm.model model.safetensors; do
  if [[ ! -s "$MODEL_DIR/$file" ]]; then
    curl -fL --retry 3 -o "$MODEL_DIR/$file" "$HF_BASE/$file"
  fi
done

if [[ ! -s "$MODEL_DIR/model.onnx" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-}"
  VENV_DIR="$HOME/.local/src/deberta-export-venv"
  if [[ -z "$PYTHON_BIN" ]]; then
    if command -v uv >/dev/null 2>&1; then
      uv python install 3.12
      uv venv --python 3.12 "$VENV_DIR"
      uv pip install --python "$VENV_DIR/bin/python" \
        torch --index-url https://download.pytorch.org/whl/cpu
      uv pip install --python "$VENV_DIR/bin/python" \
        "transformers==5.27.1" sentencepiece protobuf safetensors onnx onnxscript
    else
      python3 -m venv "$VENV_DIR"
      "$VENV_DIR/bin/pip" install --upgrade pip
      "$VENV_DIR/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu
      "$VENV_DIR/bin/pip" install \
        "transformers==5.27.1" sentencepiece protobuf safetensors onnx onnxscript
    fi
    PYTHON_BIN="$VENV_DIR/bin/python"
  fi
  "$PYTHON_BIN" "$ROOT_DIR/src/supplemental_model/export_deberta_onnx.py" \
    --model_dir "$MODEL_DIR"
fi

if [[ ! -s "$MODEL_DIR/model.onnx" || ! -s "$MODEL_DIR/spm.model" ]]; then
  echo "DeBERTa model export did not produce model.onnx and spm.model" >&2
  exit 1
fi
if [[ ! -f "$ORT_PREFIX/BUILD.bazel" || ! -f "$SPM_PREFIX/BUILD.bazel" ]]; then
  echo "DeBERTa runtime BUILD.bazel files are missing" >&2
  exit 1
fi

echo "DeBERTa model is ready at $MODEL_DIR"
echo "Build Mozc with:"
echo "  export PATH=\"$HOME/.local/bin:\$PATH\""
echo "  export LD_LIBRARY_PATH=\"$ORT_PREFIX/lib:$SPM_PREFIX/lib:\${LD_LIBRARY_PATH:-}\""
echo "  cd $ROOT_DIR/src && bazelisk build //converter:converter_main --config oss_linux"

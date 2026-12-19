#!/usr/bin/env bash
# Build a Debian package that installs the DeBERTa-enabled Mozc server.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SRC_DIR="$ROOT_DIR/src"
ZIP_PATH="$SRC_DIR/bazel-bin/unix/mozc.zip"
MODEL_DIR="${MOZC_DEBERTA_MODEL_DIR:-$HOME/.mozc/deberta-v2-tiny-japanese}"
ORT_LIB="$SRC_DIR/supplemental_model/runtime/onnxruntime/lib"
SPM_LIB="$SRC_DIR/supplemental_model/runtime/sentencepiece/lib"
OUT_DIR="${1:-$ROOT_DIR/dist}"
VERSION="${MOZC_DEB_VERSION:-3.35.6354-deberta1}"
ARCH="$(dpkg --print-architecture)"
PKG_NAME="mozc-deberta"
STAGE="$(mktemp -d)"

cleanup() {
  rm -rf "$STAGE"
}
trap cleanup EXIT

if [[ ! -f "$ZIP_PATH" ]]; then
  echo "missing $ZIP_PATH; build //unix:package first" >&2
  exit 1
fi
if [[ ! -s "$MODEL_DIR/model.onnx" || ! -s "$MODEL_DIR/spm.model" ]]; then
  echo "missing DeBERTa model files in $MODEL_DIR" >&2
  exit 1
fi

mkdir -p "$STAGE/pkg" "$OUT_DIR"
unzip -q "$ZIP_PATH" -d "$STAGE/pkg"
rm -rf "$STAGE/pkg/tmp"

install -d "$STAGE/pkg/usr/lib/mozc"
install -m 755 "$ORT_LIB/libonnxruntime.so.1.22.0" \
  "$STAGE/pkg/usr/lib/mozc/libonnxruntime.so.1.22.0"
ln -sfn libonnxruntime.so.1.22.0 "$STAGE/pkg/usr/lib/mozc/libonnxruntime.so.1"
ln -sfn libonnxruntime.so.1 "$STAGE/pkg/usr/lib/mozc/libonnxruntime.so"
install -m 755 "$SPM_LIB/libsentencepiece.so.0.0.0" \
  "$STAGE/pkg/usr/lib/mozc/libsentencepiece.so.0.0.0"
ln -sfn libsentencepiece.so.0.0.0 "$STAGE/pkg/usr/lib/mozc/libsentencepiece.so.0"
ln -sfn libsentencepiece.so.0 "$STAGE/pkg/usr/lib/mozc/libsentencepiece.so"

install -d "$STAGE/pkg/usr/lib/mozc/deberta-v2-tiny-japanese"
install -m 644 "$MODEL_DIR/model.onnx" \
  "$STAGE/pkg/usr/lib/mozc/deberta-v2-tiny-japanese/model.onnx"
install -m 644 "$MODEL_DIR/spm.model" \
  "$STAGE/pkg/usr/lib/mozc/deberta-v2-tiny-japanese/spm.model"

install -d "$STAGE/pkg/usr/share/applications"
cat > "$STAGE/pkg/usr/share/applications/setup-mozc.desktop" <<'EOF'
[Desktop Entry]
Name=Mozc Settings
Comment=Configure Mozc
Exec=/usr/lib/mozc/mozc_tool --mode=config_dialog
Icon=/usr/share/icons/mozc/mozc.png
Terminal=false
Type=Application
Categories=Settings;
EOF

install -d "$STAGE/pkg/DEBIAN"
cat > "$STAGE/pkg/DEBIAN/control" <<EOF
Package: $PKG_NAME
Version: $VERSION
Section: utils
Priority: optional
Architecture: $ARCH
Depends: libglib2.0-0t64 | libglib2.0-0, libstdc++6, libgcc-s1, zlib1g, libqt6core6t64 | libqt6core6, libqt6gui6, libqt6widgets6, libqt6dbus6, libibus-1.0-5
Recommends: fcitx5-mozc | ibus
Conflicts: mozc-server, mozc-utils-gui, ibus-mozc
Replaces: mozc-server, mozc-utils-gui, ibus-mozc
Provides: mozc-server, mozc-utils-gui, ibus-mozc
Maintainer: Mozc DeBERTa local build <mozc@localhost>
Description: Mozc with DeBERTa conversion reranker
 Mozc server, renderer, and GUI tool built with
 ku-nlp/deberta-v2-tiny-japanese candidate reranking.
EOF

DEB_PATH="$OUT_DIR/${PKG_NAME}_${VERSION}_${ARCH}.deb"
fakeroot dpkg-deb -Zgzip --build "$STAGE/pkg" "$DEB_PATH"
echo "$DEB_PATH"

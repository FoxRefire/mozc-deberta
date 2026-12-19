#!/usr/bin/env bash
# Build a Debian package that installs the DeBERTa-enabled Mozc server
# together with the Fcitx5 Mozc addon.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SRC_DIR="$ROOT_DIR/src"
ZIP_PATH="$SRC_DIR/bazel-bin/unix/mozc.zip"
FCITX_SO="$SRC_DIR/bazel-bin/unix/fcitx5/fcitx5-mozc.so"
FCITX_SRC="$SRC_DIR/unix/fcitx5"
MODEL_DIR="${MOZC_DEBERTA_MODEL_DIR:-$HOME/.mozc/deberta-v2-tiny-japanese}"
ORT_LIB="$SRC_DIR/supplemental_model/runtime/onnxruntime/lib"
SPM_LIB="$SRC_DIR/supplemental_model/runtime/sentencepiece/lib"
OUT_DIR="${1:-$ROOT_DIR/dist}"
VERSION="${MOZC_DEB_VERSION:-3.35.6354-deberta6}"
ARCH="$(dpkg --print-architecture)"
MULTIARCH="$(dpkg-architecture -qDEB_HOST_MULTIARCH)"
PKG_NAME="mozc-deberta-fcitx5"
STAGE="$(mktemp -d)"

cleanup() {
  rm -rf "$STAGE"
}
trap cleanup EXIT

if [[ ! -f "$ZIP_PATH" ]]; then
  echo "missing $ZIP_PATH; build //unix:package first" >&2
  exit 1
fi
if [[ ! -f "$FCITX_SO" ]]; then
  echo "missing $FCITX_SO; build //unix/fcitx5:fcitx5-mozc.so first" >&2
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

install -d "$STAGE/pkg/usr/lib/${MULTIARCH}/fcitx5"
install -m 755 "$FCITX_SO" \
  "$STAGE/pkg/usr/lib/${MULTIARCH}/fcitx5/fcitx5-mozc.so"
install -d "$STAGE/pkg/usr/share/fcitx5/addon"
install -d "$STAGE/pkg/usr/share/fcitx5/inputmethod"
install -m 644 "$FCITX_SRC/mozc-addon.conf" \
  "$STAGE/pkg/usr/share/fcitx5/addon/mozc.conf"
install -m 644 "$FCITX_SRC/mozc.conf" \
  "$STAGE/pkg/usr/share/fcitx5/inputmethod/mozc.conf"

if command -v msgfmt >/dev/null 2>&1; then
  for pofile in "$FCITX_SRC"/po/*.po; do
    lang="$(basename "$pofile" .po)"
    install -d "$STAGE/pkg/usr/share/locale/${lang}/LC_MESSAGES"
    msgfmt "$pofile" -o \
      "$STAGE/pkg/usr/share/locale/${lang}/LC_MESSAGES/fcitx5-mozc.mo"
  done
  if [[ -f "$FCITX_SRC/org.fcitx.Fcitx5.Addon.Mozc.metainfo.xml.in" ]]; then
    install -d "$STAGE/pkg/usr/share/metainfo"
    msgfmt --xml -d "$FCITX_SRC/po" \
      --template "$FCITX_SRC/org.fcitx.Fcitx5.Addon.Mozc.metainfo.xml.in" \
      -o "$STAGE/pkg/usr/share/metainfo/org.fcitx.Fcitx5.Addon.Mozc.metainfo.xml"
  fi
fi

install -d "$STAGE/pkg/usr/share/icons/hicolor/128x128/apps"
install -d "$STAGE/pkg/usr/share/icons/hicolor/32x32/apps"
install -m 644 "$SRC_DIR/data/images/product_icon_32bpp-128.png" \
  "$STAGE/pkg/usr/share/icons/hicolor/128x128/apps/org.fcitx.Fcitx5.fcitx_mozc.png"
install -m 644 "$SRC_DIR/data/images/unix/48x48/hiragana.png" \
  "$STAGE/pkg/usr/share/icons/hicolor/32x32/apps/org.fcitx.Fcitx5.fcitx_mozc.png"
ln -sfn org.fcitx.Fcitx5.fcitx_mozc.png \
  "$STAGE/pkg/usr/share/icons/hicolor/128x128/apps/fcitx_mozc.png"
ln -sfn org.fcitx.Fcitx5.fcitx_mozc.png \
  "$STAGE/pkg/usr/share/icons/hicolor/32x32/apps/fcitx_mozc.png"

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
Depends: fcitx5, libglib2.0-0t64 | libglib2.0-0, libstdc++6, libgcc-s1, zlib1g, libqt6core6t64 | libqt6core6, libqt6gui6, libqt6widgets6, libqt6dbus6, libfcitx5core7, libfcitx5config6, libfcitx5utils2
Conflicts: mozc-server, mozc-utils-gui, fcitx5-mozc, mozc-deberta
Replaces: mozc-server, mozc-utils-gui, fcitx5-mozc, mozc-deberta
Provides: mozc-server, mozc-utils-gui, fcitx5-mozc
Maintainer: Mozc DeBERTa local build <mozc@localhost>
Description: Mozc with DeBERTa conversion reranker for Fcitx5
 Mozc server, renderer, GUI tool, and Fcitx5 addon built with
 ku-nlp/deberta-v2-tiny-japanese candidate reranking.
EOF

DEB_PATH="$OUT_DIR/${PKG_NAME}_${VERSION}_${ARCH}.deb"
# gzip is used because the ONNX model is large and xz is too slow here.
# Lower gzip level keeps packaging time reasonable for local builds.
fakeroot dpkg-deb -Zgzip -z1 --build "$STAGE/pkg" "$DEB_PATH"
echo "$DEB_PATH"

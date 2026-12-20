#!/usr/bin/env bash
# Package DeBERTa-enabled Mozc for Fcitx5 or iBus as a Debian or RPM package.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SRC_DIR="$ROOT_DIR/src"
ZIP_PATH="${MOZC_ZIP_PATH:-$SRC_DIR/bazel-bin/unix/mozc.zip}"
FCITX_SO="${MOZC_FCITX_SO:-$SRC_DIR/bazel-bin/unix/fcitx5/fcitx5-mozc.so}"
FCITX_SRC="$SRC_DIR/unix/fcitx5"
MODEL_DIR="${MOZC_DEBERTA_MODEL_DIR:-$HOME/.mozc/deberta-v3-base-japanese}"
ORT_LIB="$SRC_DIR/supplemental_model/runtime/onnxruntime/lib"
SPM_LIB="$SRC_DIR/supplemental_model/runtime/sentencepiece/lib"
VERSION="${MOZC_DEB_VERSION:-${MOZC_PKG_VERSION:-3.35.6354-deberta6}}"
FRONTEND=""
FORMAT=""
OUT_DIR="$ROOT_DIR/dist"

usage() {
  echo "Usage: $0 --frontend ibus|fcitx5 --format deb|rpm [OUT_DIR]" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --frontend)
      FRONTEND="${2:-}"
      shift 2
      ;;
    --format)
      FORMAT="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    *)
      OUT_DIR="$1"
      shift
      ;;
  esac
done

if [[ "$FRONTEND" != "ibus" && "$FRONTEND" != "fcitx5" ]]; then
  usage
fi
if [[ "$FORMAT" != "deb" && "$FORMAT" != "rpm" ]]; then
  usage
fi

if [[ ! -f "$ZIP_PATH" ]]; then
  echo "missing $ZIP_PATH; build //unix:package first" >&2
  exit 1
fi
if [[ "$FRONTEND" == "fcitx5" && ! -f "$FCITX_SO" ]]; then
  echo "missing $FCITX_SO; build //unix/fcitx5:fcitx5-mozc.so first" >&2
  exit 1
fi
if [[ ! -s "$MODEL_DIR/model.onnx" || ! -s "$MODEL_DIR/spm.model" ]]; then
  echo "missing DeBERTa model files in $MODEL_DIR" >&2
  exit 1
fi

if [[ "$FORMAT" == "deb" ]]; then
  ARCH="$(dpkg --print-architecture)"
  MULTIARCH="$(dpkg-architecture -qDEB_HOST_MULTIARCH)"
  FCITX_LIBDIR="/usr/lib/${MULTIARCH}/fcitx5"
else
  ARCH="x86_64"
  FCITX_LIBDIR="/usr/lib64/fcitx5"
fi

PKG_NAME="mozc-deberta-${FRONTEND}"
STAGE="$(mktemp -d)"
cleanup() {
  rm -rf "$STAGE"
}
trap cleanup EXIT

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

install -d "$STAGE/pkg/usr/lib/mozc/deberta-v3-base-japanese"
install -m 644 "$MODEL_DIR/model.onnx" \
  "$STAGE/pkg/usr/lib/mozc/deberta-v3-base-japanese/model.onnx"
install -m 644 "$MODEL_DIR/spm.model" \
  "$STAGE/pkg/usr/lib/mozc/deberta-v3-base-japanese/spm.model"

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

if [[ "$FRONTEND" == "fcitx5" ]]; then
  # The shared Mozc zip also contains the iBus engine. Keep this package
  # Fcitx5-only so the dedicated iBus package can own those files.
  rm -rf "$STAGE/pkg/usr/lib/ibus-mozc" \
    "$STAGE/pkg/usr/share/ibus" \
    "$STAGE/pkg/usr/share/ibus-mozc"

  install -d "$STAGE/pkg${FCITX_LIBDIR}"
  install -m 755 "$FCITX_SO" "$STAGE/pkg${FCITX_LIBDIR}/fcitx5-mozc.so"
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
else
  if [[ ! -x "$STAGE/pkg/usr/lib/ibus-mozc/ibus-engine-mozc" ]]; then
    echo "missing iBus engine in $ZIP_PATH" >&2
    exit 1
  fi
  if [[ ! -f "$STAGE/pkg/usr/share/ibus/component/mozc.xml" ]]; then
    echo "missing iBus component XML in $ZIP_PATH" >&2
    exit 1
  fi
fi

split_rpm_version() {
  local raw="$1"
  if [[ "$raw" == *-* ]]; then
    RPM_VERSION="${raw%%-*}"
    RPM_RELEASE="${raw#*-}"
  else
    RPM_VERSION="$raw"
    RPM_RELEASE="1"
  fi
  RPM_RELEASE="${RPM_RELEASE//-/_}"
}

build_deb() {
  local depends conflicts replaces provides description summary
  if [[ "$FRONTEND" == "fcitx5" ]]; then
    depends="fcitx5, libglib2.0-0t64 | libglib2.0-0, libstdc++6, libgcc-s1, zlib1g, libqt6core6t64 | libqt6core6, libqt6gui6, libqt6widgets6, libqt6dbus6, libfcitx5core7, libfcitx5config6, libfcitx5utils2"
    conflicts="mozc-server, mozc-utils-gui, fcitx5-mozc, mozc-deberta, mozc-deberta-ibus"
    replaces="$conflicts"
    provides="mozc-server, mozc-utils-gui, fcitx5-mozc"
    summary="Mozc with DeBERTa conversion reranker for Fcitx5"
    description=" Mozc server, renderer, GUI tool, and Fcitx5 addon built with
 ku-nlp/deberta-v3-base-japanese candidate reranking."
  else
    depends="ibus, libglib2.0-0t64 | libglib2.0-0, libstdc++6, libgcc-s1, zlib1g, libqt6core6t64 | libqt6core6, libqt6gui6, libqt6widgets6, libqt6dbus6, libibus-1.0-5"
    conflicts="mozc-server, mozc-utils-gui, ibus-mozc, mozc-deberta, mozc-deberta-fcitx5"
    replaces="$conflicts"
    provides="mozc-server, mozc-utils-gui, ibus-mozc"
    summary="Mozc with DeBERTa conversion reranker for iBus"
    description=" Mozc server, renderer, GUI tool, and iBus engine built with
 ku-nlp/deberta-v3-base-japanese candidate reranking."
  fi

  install -d "$STAGE/pkg/DEBIAN"
  cat > "$STAGE/pkg/DEBIAN/control" <<EOF
Package: $PKG_NAME
Version: $VERSION
Section: utils
Priority: optional
Architecture: $ARCH
Depends: $depends
Conflicts: $conflicts
Replaces: $replaces
Provides: $provides
Maintainer: Mozc DeBERTa local build <mozc@localhost>
Description: $summary
$description
EOF

  local deb_path="$OUT_DIR/${PKG_NAME}_${VERSION}_${ARCH}.deb"
  # gzip is used because the ONNX model is large and xz is too slow here.
  fakeroot dpkg-deb -Zgzip -z1 --build "$STAGE/pkg" "$deb_path"
  echo "$deb_path"
}

build_rpm() {
  if ! command -v rpmbuild >/dev/null 2>&1; then
    echo "rpmbuild is required to build RPM packages" >&2
    exit 1
  fi

  split_rpm_version "$VERSION"
  chmod -R u+w "$STAGE/pkg"
  local requires conflicts provides summary description
  if [[ "$FRONTEND" == "fcitx5" ]]; then
    requires="fcitx5, glib2, libstdc++, qt6-qtbase"
    conflicts="mozc, ibus-mozc, fcitx5-mozc, mozc-deberta, mozc-deberta-ibus"
    provides="mozc, fcitx5-mozc"
    summary="Mozc with DeBERTa conversion reranker for Fcitx5"
    description="Mozc server, renderer, GUI tool, and Fcitx5 addon built with ku-nlp/deberta-v3-base-japanese candidate reranking."
  else
    requires="ibus, glib2, libstdc++, qt6-qtbase"
    conflicts="mozc, ibus-mozc, fcitx5-mozc, mozc-deberta, mozc-deberta-fcitx5"
    provides="mozc, ibus-mozc"
    summary="Mozc with DeBERTa conversion reranker for iBus"
    description="Mozc server, renderer, GUI tool, and iBus engine built with ku-nlp/deberta-v3-base-japanese candidate reranking."
  fi

  local rpm_top="$STAGE/rpm"
  mkdir -p "$rpm_top"/{BUILD,RPMS,SOURCES,SPECS,SRPMS}
  cat > "$rpm_top/SPECS/${PKG_NAME}.spec" <<EOF
Name: $PKG_NAME
Version: $RPM_VERSION
Release: $RPM_RELEASE
Summary: $summary
License: BSD-3-Clause
BuildArch: $ARCH
Requires: $requires
Conflicts: $conflicts
Provides: $provides
AutoReq: no
AutoProv: no
%define debug_package %{nil}
%define __os_install_post %{nil}

%description
$description

%install
mkdir -p %{buildroot}
cp -a "$STAGE/pkg/." %{buildroot}/

%files
/usr

%changelog
* Sun Dec 20 2026 Mozc DeBERTa local build <mozc@localhost> - ${RPM_VERSION}-${RPM_RELEASE}
- Package DeBERTa-enabled Mozc for ${FRONTEND}.
EOF

  rpmbuild --define "_topdir $rpm_top" \
    --define "_binary_payload w1.gzdio" \
    --define "_build_id_links none" \
    -bb "$rpm_top/SPECS/${PKG_NAME}.spec"

  local built
  built="$(find "$rpm_top/RPMS" -name "${PKG_NAME}-*.rpm" | head -n 1)"
  if [[ -z "$built" ]]; then
    echo "rpmbuild did not produce ${PKG_NAME}" >&2
    exit 1
  fi
  local rpm_path="$OUT_DIR/$(basename "$built")"
  mv "$built" "$rpm_path"
  echo "$rpm_path"
}

if [[ "$FORMAT" == "deb" ]]; then
  build_deb
else
  build_rpm
fi

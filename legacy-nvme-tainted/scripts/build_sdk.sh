#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_TAR="${1:-$REPO_ROOT/dist/uncp-v0.3-sdk.tar.gz}"
STAGE_DIR="$(mktemp -d /tmp/uncp_sdk_stage_XXXXXX)"
trap 'rm -rf "$STAGE_DIR"' EXIT

PKG_ROOT="$STAGE_DIR/uncp-v0.3-sdk"
mkdir -p "$PKG_ROOT"

copy_rel() {
  local rel="$1"
  mkdir -p "$PKG_ROOT/$(dirname "$rel")"
  cp -a "$REPO_ROOT/$rel" "$PKG_ROOT/$rel"
}

copy_rel "Makefile"
copy_rel "LICENSE.md"
copy_rel "REUSE.toml"
copy_rel "uncp-v0.3.md"
copy_rel "locks/stage2c-inputs.json"
mkdir -p "$PKG_ROOT/LICENSES"
find "$REPO_ROOT/LICENSES" -maxdepth 1 -type f -exec cp -a {} "$PKG_ROOT/LICENSES/" \;
copy_rel "include/uncp_abi.h"
copy_rel "include/uapi/drm/uncp_drm.h"
copy_rel "include/uncp_ioctl_validate.h"
copy_rel "docs/stage2c-plan.md"
copy_rel "docs/traceability-matrix.md"
copy_rel "docs/vendor-implementation-guide.md"
copy_rel "docs/model-graph-audit.md"
if [ -f "$REPO_ROOT/docs/stage2c-verification-report.md" ]; then
  copy_rel "docs/stage2c-verification-report.md"
fi
copy_rel "qemu/hw/misc/uncp_pci.c"

for dir in device runtime driver/linux backends/ggml-uncp conformance; do
  mkdir -p "$PKG_ROOT/$dir"
  find "$REPO_ROOT/$dir" -maxdepth 1 -type f \
    ! -name '*.o' ! -name '*.ko' ! -name '*.mod*' ! -name 'Module.symvers' ! -name 'modules.order' ! -name '.*.cmd' ! -name '*.pyc' \
    -exec cp -a {} "$PKG_ROOT/$dir/" \;
done

mkdir -p "$PKG_ROOT/fuzz"
find "$REPO_ROOT/fuzz" -maxdepth 1 -type f -name '*.c' -exec cp -a {} "$PKG_ROOT/fuzz/" \;

mkdir -p "$PKG_ROOT/sdk"
cp -a "$REPO_ROOT/sdk/README.md" "$PKG_ROOT/sdk/README.md"
cp -a "$REPO_ROOT/sdk/verify_sdk.sh" "$PKG_ROOT/sdk/verify_sdk.sh"
chmod 755 "$PKG_ROOT/sdk/verify_sdk.sh"

find "$PKG_ROOT" -type d -name '__pycache__' -exec rm -rf {} +
find "$PKG_ROOT" -type f -name '*.pyc' -delete
find "$PKG_ROOT" -type d -exec chmod 755 {} +
find "$PKG_ROOT" -type f -exec chmod 644 {} +
chmod 755 "$PKG_ROOT/sdk/verify_sdk.sh"

(
  cd "$PKG_ROOT"
  LC_ALL=C find . -type f ! -path './sdk/MANIFEST.sha256' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > sdk/MANIFEST.sha256
)
chmod 644 "$PKG_ROOT/sdk/MANIFEST.sha256"

OUT_DIR="$(dirname "$OUT_TAR")"
mkdir -p "$OUT_DIR"
TMP_TAR="$(mktemp "$OUT_DIR/.uncp_sdk_tmp_XXXXXX.tar.gz")"
trap 'rm -rf "$STAGE_DIR" "$TMP_TAR"' EXIT
tar --format=gnu \
    --sort=name \
    --mtime='UTC 2023-11-14 22:13:20' \
    --owner=0 --group=0 --numeric-owner \
    -C "$STAGE_DIR" \
    -cf - uncp-v0.3-sdk | gzip -n > "$TMP_TAR"
mv -f "$TMP_TAR" "$OUT_TAR"

if [ "$(realpath -m "$OUT_TAR")" = "$(realpath -m "$REPO_ROOT/dist/uncp-v0.3-sdk.tar.gz")" ]; then
  cp "$PKG_ROOT/sdk/MANIFEST.sha256" "$REPO_ROOT/sdk/MANIFEST.sha256"
  chmod 644 "$REPO_ROOT/sdk/MANIFEST.sha256"
fi

sha256sum "$OUT_TAR"

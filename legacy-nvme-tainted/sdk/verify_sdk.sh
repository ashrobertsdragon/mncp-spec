#!/usr/bin/env bash
set -euo pipefail

SDK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SDK_ROOT"

WORK="$(mktemp -d /tmp/uncp_sdk_verify_XXXXXX)"
DEVD_PID=""
cleanup() {
  if [ -n "$DEVD_PID" ]; then
    kill "$DEVD_PID" 2>/dev/null || true
    wait "$DEVD_PID" 2>/dev/null || true
  fi
  rm -rf "$WORK"
}
trap cleanup EXIT

awk '{print $2}' sdk/MANIFEST.sha256 | LC_ALL=C sort > "$WORK/manifest_files.txt"
LC_ALL=C find . -type f ! -path './sdk/MANIFEST.sha256' | LC_ALL=C sort > "$WORK/disk_files.txt"
if ! cmp -s "$WORK/manifest_files.txt" "$WORK/disk_files.txt"; then
  echo "ERROR: SDK file set does not match sdk/MANIFEST.sha256" >&2
  diff -u "$WORK/manifest_files.txt" "$WORK/disk_files.txt" >&2 || true
  exit 1
fi

sha256sum -c sdk/MANIFEST.sha256 >/dev/null

gcc -std=c11 -O2 -Wall -Wextra -Werror \
  -Iinclude -Iinclude/uapi -Idevice -Iruntime \
  device/uncp_pci_dev.c device/uncp_ops.c device/uncp_graph.c device/uncp_dev_ipc.c \
  -o "$WORK/uncp-devd" -lm

gcc -std=c11 -O2 -Wall -Wextra -Werror \
  -Iinclude -Iinclude/uapi -Idevice -Iruntime \
  runtime/libuncp.c runtime/uncp_transport_ipc.c runtime/uncp_transport_drm.c runtime/uncp_vertical_slice.c \
  -o "$WORK/uncp_vertical_slice" -lm -pthread

for fuzz_src in fuzz/*.c; do
  fuzz_obj="$WORK/$(basename "${fuzz_src%.c}").o"
  gcc -std=c11 -O2 -Wall -Wextra -Werror -c \
    -Iinclude -Iinclude/uapi -Idevice -Iruntime \
    "$fuzz_src" -o "$fuzz_obj"
done

PYTHONDONTWRITEBYTECODE=1 python3 -m py_compile conformance/*.py

"$WORK/uncp-devd" "$WORK/uncp.sock" --ram-mb 64 >"$WORK/devd.log" 2>&1 &
DEVD_PID=$!
for _ in $(seq 1 100); do
  if [ -S "$WORK/uncp.sock" ]; then
    break
  fi
  sleep 0.05
done
if [ ! -S "$WORK/uncp.sock" ]; then
  echo "ERROR: uncp-devd failed to create socket" >&2
  cat "$WORK/devd.log" >&2 || true
  exit 1
fi

SLICE_JSON="$("$WORK/uncp_vertical_slice" "$WORK/uncp.sock")"
printf '%s\n' "$SLICE_JSON" | grep -q '"spec_version": 768'
printf '%s\n' "$SLICE_JSON" | grep -q '"op_caps_ok": 1'
printf '%s\n' "$SLICE_JSON" | grep -q '"graph_ok": 1'
printf '%s\n' "$SLICE_JSON" | grep -q '"fence_ok": 1'
printf '%s\n' "$SLICE_JSON" | grep -q '"final_contexts": 0'
printf '%s\n' "$SLICE_JSON" | grep -q '"final_handles": 0'
printf '%s\n' "$SLICE_JSON" | grep -q '"final_bytes": 0'

echo "UNCP_V03_SDK_VERIFY_PASS"

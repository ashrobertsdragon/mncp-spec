#!/usr/bin/env bash
set -euo pipefail

SDK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SDK_ROOT"

sha256sum -c sdk/MANIFEST.sha256 >/dev/null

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

gcc -std=c11 -O2 -Wall -Wextra -Werror \
  -Iinclude -Iinclude/uapi -Idevice -Iruntime \
  device/uncp_pci_dev.c device/uncp_ops.c device/uncp_graph.c device/uncp_dev_ipc.c \
  -o "$WORK/uncp-devd" -lm

gcc -std=c11 -O2 -Wall -Wextra -Werror \
  -Iinclude -Iinclude/uapi -Idevice -Iruntime \
  runtime/libuncp.c runtime/uncp_transport_ipc.c runtime/uncp_transport_drm.c runtime/uncp_vertical_slice.c \
  -o "$WORK/uncp_vertical_slice" -lm -pthread

gcc -std=c11 -O2 -Wall -Wextra -Werror -c \
  -Iinclude -Iinclude/uapi -Idevice -Iruntime \
  fuzz/fuzz_drm_ioctl_validate.c -o "$WORK/fuzz_drm_ioctl_validate.o"

"$WORK/uncp-devd" "$WORK/uncp.sock" --ram-mb 64 >"$WORK/devd.log" 2>&1 &
DEVD_PID=$!
for _ in $(seq 1 100); do
  if [ -S "$WORK/uncp.sock" ]; then
    break
  fi
  sleep 0.05
done

SLICE_JSON="$("$WORK/uncp_vertical_slice" "$WORK/uncp.sock")"
printf '%s\n' "$SLICE_JSON" | grep -q '"spec_version": 768'
printf '%s\n' "$SLICE_JSON" | grep -q '"op_caps_ok": 1'
printf '%s\n' "$SLICE_JSON" | grep -q '"graph_ok": 1'
printf '%s\n' "$SLICE_JSON" | grep -q '"fence_ok": 1'
printf '%s\n' "$SLICE_JSON" | grep -q '"final_contexts": 0'
printf '%s\n' "$SLICE_JSON" | grep -q '"final_handles": 0'
printf '%s\n' "$SLICE_JSON" | grep -q '"final_bytes": 0'

echo "UNCP_V03_SDK_VERIFY_PASS"

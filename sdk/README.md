# UNCP v0.3 Vendor SDK

This archive packages the frozen **UNCP v0.3** (`0x00000300`, VSEC rev `0x3`) ABI, normative specification, reference device, dual-transport runtime (`libuncp`), Linux 6.8 `DRIVER_COMPUTE_ACCEL` driver, QEMU PCIe device model, GGML backend plugin (`ggml-uncp`), conformance suite, and fuzzing harnesses into a reproducible, self-contained bundle.

## Contents

- `uncp-v0.3.md` — Normative protocol specification (including v0.3 parameterized RoPE scaling).
- `include/uncp_abi.h` — Frozen C11 wire ABI headers and `_Static_assert` layout checks.
- `include/uapi/drm/uncp_drm.h` & `include/uncp_ioctl_validate.h` — Linux DRM Accel UAPI (including `DRM_IOCTL_UNCP_QUERY_OP_SUPPORT` `0x08`) and pure submission validator.
- `device/` — Transport-agnostic C11 reference PCIe device core and IPC daemon (`uncp-devd`).
- `runtime/` — Dual-transport `libuncp` (`ipc://` and `drm:///dev/accel/accelN`), coalescing 4 MB DMA staging pool, and vertical slice client.
- `driver/linux/` — Linux 6.8 `DRIVER_COMPUTE_ACCEL` PCIe kernel driver (`uncp_accel.ko`).
- `qemu/hw/misc/uncp_pci.c` — QEMU 8.2 Class `0x1200` virtual PCIe accelerator device model.
- `backends/ggml-uncp/` — Zero-patch out-of-tree `GGML_BACKEND_DL` dynamic plugin (`libggml-uncp.so`).
- `conformance/` — Independent FP64 Python oracles, ABI checks, model graph audit, and mutation suite.
- `fuzz/` — Five `libFuzzer` harnesses targeting BAR0/SQE, SGL/DMA, DAG/KV, RoPE scaling, and DRM ioctl validation.
- `docs/` — Stage 2C plan, traceability matrix, vendor implementation guide, model graph audit, and verification report.
- `locks/stage2c-inputs.json` — Pinned external dependency revisions and SHA-256 digests.
- `sdk/MANIFEST.sha256` & `sdk/verify_sdk.sh` — Checksum manifest and clean-room verification script.

## Clean-Room Verification

```bash
tar -xzf uncp-v0.3-sdk.tar.gz -C /tmp
cd /tmp/uncp-v0.3-sdk
./sdk/verify_sdk.sh
```

Expected output: `UNCP_V03_SDK_VERIFY_PASS`.

## Scope Boundary (Gates 4–5)

Stage 2C evidence covers software specification, kernel driver, virtual PCIe/QEMU, `libuncp`, `ggml-uncp`, real LLM functional parity (`SmolLM2-135M-Instruct Q8_0`), sanitizers, fuzzing, and `qemu-user` emulation. Physical PCIe Gen5/CopprLink/USB4 PHY behavior, hardware IOMMU/ATS revocation latency, DPC/hot-unplug safety, weak-memory ordering on physical `aarch64`/`riscv64`, and measured silicon `tok/s`/power/thermals remain mandatory **Gates 4–5** hardware qualification activities.

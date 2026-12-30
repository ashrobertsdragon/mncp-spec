<!-- SPDX-License-Identifier: Community-Spec-1.0 -->

# UNCP v0.3 Independent Vendor Implementation & Verification Guide

**Normative Standard:** [uncp-v0.3.md](../uncp-v0.3.md) (`UNCP_SPEC_VERSION_0_3 = 0x00000300U`, `UNCP_VSEC_REV = 0x3U`)  
**Archived v0.2 Baseline:** [uncp-v0.2.md](../uncp-v0.2.md)  
**C11 Binary ABI Headers:** [include/uncp_abi.h](../include/uncp_abi.h) | [include/uapi/drm/uncp_drm.h](../include/uapi/drm/uncp_drm.h) | [include/uncp_ioctl_validate.h](../include/uncp_ioctl_validate.h)  
**Traceability Matrix:** [traceability-matrix.md](traceability-matrix.md) | **Verification Report:** [stage2c-verification-report.md](stage2c-verification-report.md)

---

## 1. Vendor Neutrality & Architecture Separation

The **Universal Neural Compute Protocol (UNCP v0.3)** is a vendor-neutral PCIe Class `0x12` wire standard. An independent silicon, FPGA, or RTL vendor does **not** need to reproduce the informative **MNCP Gen-1 EVT** reference motherboard ([uncp-v0.3.md Appendix A](../uncp-v0.3.md), [prd-prototype.md](../prd-prototype.md)).

- **Allowed Topologies:** Discrete bridge + mezzanine compute, **or** monolithic integrated SoC (`INTEGRATED_CONTROLLER = 1`, zero internal fabric).
- **Allowed Memory Subsystems:** DDR5 RDIMM/UDIMM, MRDIMM, LPDDR5X/SOCAMM2, HBM3/3E/4, GDDR6/7, unified host memory, or SRAM-only pools.
- **Allowed Host Transports:** Native PCIe (AIC, CopprLink, OCuLink), tunneled PCIe (USB4/Thunderbolt), or future coherent fabrics.
- **Contract:** Expose accurate capabilities dynamically via PCIe `VSEC`, `BAR0.CAP`, `IDENTIFY`, and `0x0D OP_ADMIN_QUERY_OP_CAPS`.

---

## 2. Step-by-Step Controller Bring-Up Checklist (UNCP v0.3)

1. **PCIe Enumeration, VSEC v0.3 & Peer Rejection (§2):**
   - Advertise Class `0x120000`, 64-bit non-prefetchable `BAR0 >= 16 KB` (`0x4000`), MSI-X (preferred) / INTx fallback.
   - Expose the 24-byte PCI-SIG VSEC (`ext_cap_id = 0x000B`, `vsec_id = 0x554E`, `vsec_rev = 0x3`, `vsec_len = 0x018`, `magic = 0x50434E55`, `spec_version = 0x00000300`).
   - Host stacks (`libuncp` and `uncp_accel.ko`) enforce `(vsec_ver >> 8U) == (UNCP_SPEC_VERSION_0_3 >> 8U)` and reject v0.2 (`0x00000200`) peers with `-ENODEV`.
   - Unchanged sub-structs (`uncp_graph_hdr.version`, `uncp_kv_page_table_hdr.version`, `uncp_op_cap_desc.struct_ver`) remain `0x0002U`.
2. **BAR0 Registers & Reset Lifecycle (§3, §8.3):**
   - Implement `CAP`, `VS` (`0x00000300U`), `INTMS` (`0x000C` RW1S), `INTMC` (`0x0010` RW1C), `CC` (`0x0014`), `CSTS` (`0x001C`), `NSSR` (`0x0020`), `AQA` (`0x0024`), `ASQ` (`0x0028`), `ACQ` (`0x0030`), telemetry/fault registers, `DEV_GEN` (`0x0058`, starts at `1`, wraps `0xFFFFFFFF -> 1`), and `DOORBELL` (`0x1000+`).
   - Reject non-zero reserved `CC` bits (`0xFE00000EU`), unsupported `CSS`/`AMS`, out-of-range `MPS`, undefined `SHN == 11b`, invalid `IOSQES != 6` / `IOCQES != 4`, or unaligned `ASQ`/`ACQ` by latching `CSTS.CFS` without asserting `CSTS.RDY`.
   - Clear `CSTS.SURPRISE_RST` on valid `CC.EN 0 -> 1`.
3. **Admin Queues & Capability Discovery (§4.6, §5):**
   - Implement modular ring wraparound arithmetic for arbitrary depths (`>= 2`), CQ backpressure, and illegal-doorbell latching (`CSTS.CFS`, `FAULT_INVALID_DOORBELL`).
   - Publish CQE bytes `0x00..0x0B` before status/phase DWORD `0x0C..0x0F` as the portable baseline; advertise `CAP.ATOMIC_CQE16` only when 16B aligned atomic PCIe writes are guaranteed.
   - Implement `0x00 IDENTIFY` (`spec_version = 0x00000300U`), `0x01–0x06` queue/context lifecycle, `0x07 ASYNC_EVENT_REQ`, optional `0x08–0x0A`, `0x0B ABORT`, `0x0C QUERY_OP_SUPPORT`, and `0x0D QUERY_OP_CAPS` (256-byte `struct uncp_op_cap_desc`, advertising `op_feature_flags == 0xFFU` for `0x24 OP_ROPE`).
4. **Memory, Overflow-Safe Bounds, SGL & Scrubbing (§4.5, §4.7):**
   - Enforce `offset <= alloc_size && length <= alloc_size - offset` on every buffer access; reject `ctx_id` mismatches (`STATUS_INVALID_CTX`) and freed/prior-`DEV_GEN` handles (`STATUS_INVALID_HANDLE`).
   - Validate descriptor snapshots once before execution (TOCTOU prevention). Reject cyclic/deep (`> 16`), oversized (`> 1024`), zero-length, or reserved-bit-set SGLs (`STATUS_SGL_INVALID`, `DNR=1`).
   - Zero-scrub freed device memory before cross-context reuse.
   - Use alignment-agnostic `memcpy` helpers (`load_f32_bytes` / `store_f32_bytes`, without `float *` casts) on fast-path FP32 loads/stores and guard optional `bias_buf` access behind `has_bias` (as implemented in `device/uncp_ops.c`).
5. **Computational Primitives (`UNCP_LLM_V1`, `0x20–0x2E`) & Parameterized RoPE Scaling (§6):**
   - Support all 15 normative ABI structs (`_Static_assert` verified against `conformance/abi_spec.py`), including the 32-byte graph-only `struct uncp_rope_scale_params` (`magic = 0x52504355U`, `UNCP_ROPE_FLAG_SCALED = (1U << 3)`).
   - Reject standalone `OP_ROPE` with `UNCP_ROPE_FLAG_SCALED` or non-zero `sqe.length` (`STATUS_INVALID_FIELD`, `DNR=1`).
   - Implement all 6 FP64 RoPE scaling modes (`0=NONE`, `1=LINEAR`, `2=NTK` requiring `d_r > 2`, `3=LLAMA3`, `4=YARN` requiring `theta > 1.0`, `5=FREQ_FACTORS`) with precomputed linear scalar `attn_factor` (`0.0f` treated as `1.0f`) and `k == 0` in-place aliasing restriction (never alias `pos_ids`, `scale_params`, or `freq_factors`).
   - Meet exact §6.3.2 numerical tolerances across `FP32`, `FP16`, `BF16`, `FP8_E4M3`, `FP8_E5M2` and immutable layouts (`MXFP4`, `GGUF_Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`).
6. **Dynamic Graphs, Paged KV-Cache & Synchronization (§7):**
   - Support `0x30–0x34` (`OP_GRAPH_COMPILE`, `OP_GRAPH_EXEC`, `OP_GRAPH_DESTROY`, `OP_FENCE`, `OP_NOP`), CRC32C validation, DAG acyclicity/rank checks, runtime dynamic bindings, `uncp_kv_page_table_hdr`/`uncp_kv_seq_desc`, and CoW write-target aliasing guards.
7. **Reset, FLR & Surprise Removal Safety (§8.3):**
   - On `CC.EN 1->0`, `NSSR`, or `FLR`: abort pending work, scrub contexts/handles/graphs, increment `DEV_GEN`, and clear `CSTS.RDY`.
   - On `DL_Down` / surprise removal: emit **zero** post-`DL_Down` CQE DMA writes or MSI-X/INTx TLPs, scrub device state, increment `DEV_GEN`, and assert `CSTS.SURPRISE_RST`.

---

## 3. Linux Kernel Driver, `libuncp` & GGML Integration

- **Linux 6.8 `DRIVER_COMPUTE_ACCEL` Driver (`driver/linux/uncp_accel.c`):**
  - Enforces a **translating IOMMU domain** (rejecting `NULL`, `IDENTITY`, `BLOCKED`, or non-DMA-API domains by walking upstream bridges).
  - Coalesces physically contiguous `drm_gem_shmem_object` pages and chunks transfers exceeding `UNCP_MAX_SGL_DESCS = 1024U` into sequential sub-commands supporting `>= 16 MB` BOs, aborting remaining chunks cleanly with zero leaked DMA mappings on mid-chunk error.
  - Exposes 9 validated DRM Accel IOCTLs (`0x00..0x08`, including `DRM_IOCTL_UNCP_QUERY_OP_SUPPORT` `0x08` forwarding `OP_ADMIN_QUERY_OP_SUPPORT` `0x0C` with `cdw12 = op_flags`, defensively masking reserved bits `[31:5]` to zero in-kernel per `uncp-v0.3.md` §6.1 while preserving `[63:32] max_supported_dim` where `0` indicates memory-limited on the reference device). Shared pure header [include/uncp_ioctl_validate.h](../include/uncp_ioctl_validate.h) (fuzz-tested via `fuzz_drm_ioctl_validate.c`) validates `DRM_UNCP_SUBMIT` (`0x05`); the other 8 IOCTLs (including `0x08`) validate pad and reserved fields inline in `driver/linux/uncp_accel.c`. Also provides MSI-X completion IRQs, monotonic `dma_fence` / `drm_syncobj` signaling, and uninterruptible `postclose` cleanup synchronized with `drm_dev_enter`/`drm_dev_exit` and `q_lock[0..1]`.
  - Devices implementing `0x0C OP_ADMIN_QUERY_OP_SUPPORT` must validate `cdw10[31:8] == 0`, `length == 0`, reserved SQE flags, and per-opcode `cdw12` flags/`act_type`/`subop` (including block-quant `TRANS_B=1`, `NORM` `NO_WEIGHT`/`NO_BIAS`, and mutually exclusive `POS_IDS | EXEC_SEQ_POS` on `OP_ROPE`) via `uncp_query_op_support_mask_flags()`, returning `0x1B` for supported `OP_SDPA`, `0x0B` for other supported tuples, and `0` otherwise. Note that because `0x0C`'s `[4:0]` bitmask defines no separate graph-only bit, `UNCP_OP_ROPE` with `UNCP_ROPE_FLAG_SCALED` returns `0x0B` for graph capability while standalone SQE submission remains rejected per §6.3; query `0x0D OP_ADMIN_QUERY_OP_CAPS` for per-mode RoPE scaling feature bits (`op_feature_flags`).
- **Dual-Transport `libuncp` (`runtime/`):**
  - Cleanly decouples core API ([runtime/libuncp.c](../runtime/libuncp.c)) from transport backends: `ipc://` ([runtime/uncp_transport_ipc.c](../runtime/uncp_transport_ipc.c), supporting `--ram-mb` up to `1024 MB` with `ic->io_lock` serialization) and `drm:///dev/accel/accelN` ([runtime/uncp_transport_drm.c](../runtime/uncp_transport_drm.c)).
  - Uses a **freeable/coalescing 4 MB DMA staging pool** (configurable via `UNCP_STAGING_POOL_BYTES` in `[256 KB, 64 MB]`, 4096 B aligned) with double-free/overlap/bounds/overflow checks and exact conservation accounting.
- **Zero-Patch `ggml-uncp` Dynamic Backend (`backends/ggml-uncp/`):**
  - Builds out-of-tree against pinned upstream `llama.cpp` (`cbaade73f34790b5c1df0127cb878bc1bc81e974`) using `GGML_BACKEND_DL_IMPL` (`libggml-uncp.so`).
  - Queries `0x0D OP_ADMIN_QUERY_OP_CAPS` dynamically; skips unselected `ggml_build_forward_select` branches lacking `GGML_TENSOR_FLAG_COMPUTE`; rejects `MROPE`/`IMROPE`/`VISION`, `n_offs != 0`, and partial `0 < ext_factor < 1` explicitly without silent fallback.

---

## 4. Reproducible Vendor SDK & Verification Commands

### Clean-Room Vendor SDK Verification
Unpack `dist/uncp-v0.3-sdk.tar.gz` into an isolated directory and execute:

```bash
tar -xzf uncp-v0.3-sdk.tar.gz -C /tmp
cd /tmp/uncp-v0.3-sdk
./sdk/verify_sdk.sh
```

Expected output: `UNCP_V03_SDK_VERIFY_PASS`. The script verifies exact file-set bijection against `sdk/MANIFEST.sha256` (rejecting extra unmanifested files), compiles `uncp-devd`, `uncp_vertical_slice`, and all 5 `fuzz/*.c` harnesses with `-std=c11 -O2 -Wall -Wextra -Werror`, bytecode-checks `conformance/*.py` (`PYTHONDONTWRITEBYTECODE=1`), dumps `devd.log` on startup timeout, and asserts `spec_version: 768`, `op_caps_ok: 1`, `graph_ok: 1`, `fence_ok: 1`, and zero leaked contexts/handles/bytes.

### Full Repository Build & Conformance Suites
All Python tooling runs strictly via `uv run` (never bare `python3`, `pytest`, or `pip`):

```bash
make clean && make && make kernel-driver

uv run pytest -p no:cacheprovider \
  tests/test_conformance_foundations.py \
  tests/test_q2_vertical_slice.py \
  tests/test_q3_semantics_and_quant.py \
  tests/test_q4_dynamic_graphs.py \
  tests/test_q5_model_coverage.py \
  tests/test_q6_fallback_cost_model.py \
  tests/test_q7_full_conformance.py \
  tests/test_c0_rope_scaling_v03.py \
  tests/test_c1_qemu_integration.py \
  tests/test_c2_linux_driver.py \
  tests/test_c3_libuncp_transports.py \
  tests/test_c4_ggml_backend.py \
  tests/test_c5_real_model_inference.py \
  tests/test_c6_hardening.py \
  tests/test_c7_vendor_sdk.py -v

./scripts/build_sdk.sh
make clean
```

### Testing Custom Silicon / RTL / Emulator Against `conformance/`
Implement the 8-method `UncpDeviceUnderTest` protocol in [conformance/harness.py](../conformance/harness.py) wrapping your PCIe/VFIO/QEMU/RTL transport (`read_bar0`, `write_bar0`, `host_mem_alloc`, `host_mem_write`, `host_mem_read`, `trigger_flr`, `trigger_controller_reset`, `active_resource_counts`), run all `run_*_conformance` checks, and validate defect detection via `conformance.mutation_suite.run_mutation_campaign_with_sites()` (`10/10` exact kill sites).

---

## 5. Runtime Performance Reporting Contract (§7.4)

Runtimes (`libuncp` / `ggml-uncp`) **MUST** expose the seven independent metrics defined in §7.4.1 (functional compatibility, native op coverage, fallback cuts/pct, directional D2H/H2D MiB/token (1024² B; JSON keys `*_mb_per_token`), native performance retention, host CPU-relative speedup, predicted vs. `measured_tok_s`) alongside provenance tags (`measured`, `calibrated`, `calibrated_indirect`, `literature_estimate`, `assumed`). Whenever `summary_tier == "FUNCTIONAL_COMPATIBILITY"`, emit `UNCP_EXEC_COMPAT_DEGRADED` and keep `measured_tok_s: null` until measured on real silicon.

---

## 6. Mandatory Gates 4–5 Physical Hardware Qualification Checklist

Stage 2C establishes software, Linux kernel-driver, virtual-PCIe/QEMU, `ggml-uncp`, real-weight functional parity, sanitizer/fuzzing, `qemu-user`, and clean-room SDK evidence. It **does not** substitute for physical silicon qualification:

1. **Physical Link & Electrical Integrity:** PCIe Gen5 / CopprLink / USB4 PHY link training, signal integrity, and TLP drain timing.
2. **Hardware IOMMU & ATS Latency:** `VT-d` / `AMD-Vi` / `SMMU` mapping revocation, IOTLB flush, and PCIe ATS invalidation latency under abrupt surprise removal.
3. **Containment & Hot-Unplug:** Physical Downstream Port Containment (DPC) and USB4 abrupt unplug without host hang or DMA-into-freed-RAM.
4. **Weak-Memory Ordering:** Run conformance on physical `aarch64`, `riscv64`, and `x86_64` hosts (`qemu-user` does not emulate hardware store-buffer reordering).
5. **Silicon Telemetry:** Measured `tok/s`, thermal envelope, acoustic curve, and PDN transient droop.

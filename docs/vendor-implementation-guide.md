# UNCP v0.2 Independent Vendor Implementation & Verification Guide

**Normative Standard:** [uncp-v0.2.md](../uncp-v0.2.md)  
**C11 Binary ABI Header:** [include/uncp_abi.h](../include/uncp_abi.h)  
**Traceability Matrix:** [traceability-matrix.md](traceability-matrix.md)

---

## 1. Vendor Neutrality & Architecture Separation

The **Universal Neural Compute Protocol (UNCP v0.2)** is a vendor-neutral PCIe Class `0x12` wire standard. An independent silicon, FPGA, or RTL vendor does **not** need to reproduce the informative **MNCP Gen-1 EVT** reference motherboard ([uncp-v0.2.md Appendix A](../uncp-v0.2.md), [prd-prototype.md](../prd-prototype.md)).

- **Allowed Topologies:** Discrete bridge + mezzanine compute, **or** monolithic integrated SoC (`INTEGRATED_CONTROLLER = 1`, zero internal fabric).
- **Allowed Memory Subsystems:** DDR5 RDIMM/UDIMM, MRDIMM, LPDDR5X/SOCAMM2, HBM3/3E/4, GDDR6/7, unified host memory, or SRAM-only pools.
- **Allowed Host Transports:** Native PCIe (AIC, CopprLink, OCuLink), tunneled PCIe (USB4/Thunderbolt), or future coherent fabrics.
- **Contract:** Expose accurate capabilities dynamically via PCIe `VSEC`, `BAR0.CAP`, `IDENTIFY`, and `0x0D OP_ADMIN_QUERY_OP_CAPS`.

---

## 2. Step-by-Step Controller Bring-Up Checklist

1. **PCIe Enumeration & VSEC (§2):**
   - Advertise Class `0x120000`, 64-bit non-prefetchable `BAR0 >= 16 KB` (`0x4000`), MSI-X (preferred) / INTx fallback.
   - Expose the 24-byte PCI-SIG VSEC (`ext_cap_id = 0x000B`, `vsec_id = 0x554E`, `vsec_rev = 0x2`, `vsec_len = 0x018`, `magic = 0x50434E55`, `spec_version = 0x00000200`).
2. **BAR0 Registers & Reset Lifecycle (§3, §8.3):**
   - Implement `CAP`, `VS`, `INTMS` (`0x000C` RW1S), `INTMC` (`0x0010` RW1C), `CC` (`0x0014`), `CSTS` (`0x001C`), `NSSR` (`0x0020`), `AQA` (`0x0024`), `ASQ` (`0x0028`), `ACQ` (`0x0030`), `LINK_STAT`/`NPU_STAT`/`THERM`/`PWR_*`/`THROT_STAT`/`FAULT_CODE`, `DEV_GEN` (`0x0058`, starts at `1`, wraps `0xFFFFFFFF -> 1`), and `DOORBELL` (`0x1000+`).
   - Reject non-zero reserved `CC` bits (`0xFE00000EU`: `[31:25]` and `[3:1]`), unsupported `CSS`/`AMS` (`0x00003870U`), `MPS` values outside `[CAP.MPSMIN, CAP.MPSMAX]` (`0x00000780U` when `CAP.MPSMAX == 0`), undefined `SHN == 11b`, invalid `IOSQES != 6` / `IOCQES != 4`, or unaligned `ASQ`/`ACQ` by latching `CSTS.CFS` without asserting `CSTS.RDY`.
   - Clear `CSTS.SURPRISE_RST` on valid `CC.EN 0 -> 1`.
3. **Admin Queues & Capability Discovery (§4.6, §5):**
   - Implement modular ring wraparound arithmetic for arbitrary depths (`>= 2`, power-of-two and non-power-of-two), CQ backpressure (never overwrite unconsumed CQEs), and illegal-doorbell latching (`CSTS.CFS`, `FAULT_INVALID_DOORBELL`).
   - Publish CQE bytes `0x00..0x0B` before the phase-bearing status DWORD `0x0C..0x0F` as the portable baseline; advertise `CAP.ATOMIC_CQE16` only if 16B aligned atomic PCIe writes are guaranteed.
   - Implement `0x00 IDENTIFY`, `0x01–0x06` queue/context lifecycle, `0x07 ASYNC_EVENT_REQ`, optional `0x08 PROFILE_LOAD` / `0x09 SET_POWER_LIMIT` / `0x0A GET_LOG_PAGE`, `0x0B ABORT`, `0x0C QUERY_OP_SUPPORT`, and `0x0D QUERY_OP_CAPS` (256-byte `struct uncp_op_cap_desc`).
4. **Memory, Overflow-Safe Bounds, SGL & Scrubbing (§4.5, §4.7):**
   - Enforce `offset <= alloc_size && length <= alloc_size - offset` on every buffer access; reject `ctx_id` mismatches (`STATUS_INVALID_CTX`) and freed/prior-`DEV_GEN` handles (`STATUS_INVALID_HANDLE`).
   - Validate descriptor snapshots once before execution (preventing TOCTOU). Reject cyclic/deep (`> 16`), oversized (`> 1024`), zero-length, or reserved-bit-set SGLs (`STATUS_SGL_INVALID`, `DNR=1`).
   - Zero-scrub freed device memory before cross-context reuse.
5. **Computational Primitives (`UNCP_LLM_V1`, `0x20–0x2E`) (§6):**
   - Implement supported opcodes matching exact FP64 mathematical definitions, condition-aware error bounds, and quantization block layouts (`FP32`/`FP16`/`BF16`/`FP8`/`MXFP4`/`GGUF_Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`), and honestly report unsupported `(opcode, dtype, layout, flag)` combinations through `0x0D OP_ADMIN_QUERY_OP_CAPS`.
6. **Dynamic Graphs, Paged KV-Cache & Synchronization (§7):**
   - Support `0x30–0x34` (`OP_GRAPH_COMPILE`, `OP_GRAPH_EXEC`, `OP_GRAPH_DESTROY`, `OP_FENCE`, and `OP_NOP`, which is required by `conformance/harness.py`), CRC32C validation, DAG acyclicity/duplicate-ID/rank checks, runtime dynamic bindings (`seq_pos`, `batch_size`, `seq_len`), `uncp_kv_page_table_hdr` / `uncp_kv_seq_desc`, and write-target aliasing guards for shared CoW prefix blocks.
7. **Reset, FLR & Surprise Removal Safety (§8.3):**
   - On `CC.EN 1->0`, `NSSR`, or `FLR`: abort pending work, scrub contexts/handles/graphs, increment `DEV_GEN`, and clear `CSTS.RDY`.
   - On `DL_Down` / surprise removal: emit **zero** post-`DL_Down` CQE DMA writes or MSI-X/INTx TLPs, scrub device state, increment `DEV_GEN`, and assert `CSTS.SURPRISE_RST`.

---

## 3. Reproducible Build & Independent Conformance Commands

All Python tooling runs strictly via `uv run`. No system Python or `pip` is used.

```bash
make clean && make && make kernel-driver

uv run pytest tests/test_conformance_foundations.py -v
uv run pytest tests/test_q2_vertical_slice.py -v
uv run pytest tests/test_q3_semantics_and_quant.py -v
uv run pytest tests/test_q4_dynamic_graphs.py -v
uv run pytest tests/test_q5_model_coverage.py -v
uv run pytest tests/test_q6_fallback_cost_model.py -v
uv run pytest tests/test_q7_full_conformance.py -v
uv run pytest tests/test_unified_runner.py -v

uv run python -m sims.sim_fabric
uv run sims/run_gate1_v2.py --report-only

make clean
```

### Testing Your Own Silicon / RTL / Emulator Against `conformance/`
Implement the 8-method `UncpDeviceUnderTest` protocol in [conformance/harness.py](../conformance/harness.py) wrapping your PCIe/VFIO/QEMU/RTL transport (`read_bar0`, `write_bar0`, `host_mem_alloc`, `host_mem_write`, `host_mem_read`, `trigger_flr`, `trigger_controller_reset`, `active_resource_counts`), then invoke:
- `run_circular_queue_conformance(dut, depths=(2, 5, 13, 64))`
- `run_bounds_and_isolation_conformance(dut)`
- `run_completion_ordering_conformance(dut)`
- `run_numerical_gemm_conformance(dut)`
- `run_descriptor_fuzz_conformance(dut, seed=2026, iterations=320)`
- `run_memory_scrub_and_devgen_conformance(dut)`
- `run_resource_leak_conformance(dut, cycles=1000)`

Verify your conformance suite remains independent by running `conformance.mutation_suite.run_mutation_campaign_with_sites()` (`10/10` target kill sites).

---

## 4. Runtime Performance Reporting Contract (§7.4)

Runtimes (`libuncp` / `ggml-uncp`) **MUST** expose the seven independent metrics defined in §7.4.1 (functional compatibility, native op coverage, fallback cuts/pct, directional D2H/H2D MB/token, native performance retention, host CPU-relative speedup, predicted vs. `measured_tok_s`) alongside reference context and provenance tags (`measured`, `calibrated`, `calibrated_indirect`, `literature_estimate`, `assumed`). Whenever `summary_tier == "FUNCTIONAL_COMPATIBILITY"`, emit `UNCP_EXEC_COMPAT_DEGRADED` and never advertise efficient acceleration.

---

## 5. Known Limitations & Gate 4–5 Physical Validation Requirements

Software/emulator conformance **does not** substitute for physical silicon qualification:
1. **PCIe / IOMMU / Surprise Removal:** Physical TLP drain timing, hardware IOMMU (`VT-d`/`AMD-Vi`/`SMMU`) revocation & ATS invalidation latency, DPC containment, and USB4 PHY abrupt unplug must be qualified on real hardware in Gates 4–5.
2. **Host Memory Ordering:** Run conformance on both strongly ordered (`x86_64`) and weakly ordered (`aarch64`, `riscv64`) hosts to validate store/acquire barriers.
3. **Kernel Driver Scope:** `driver/linux/uncp_accel.c` is a compiling probe/remove skeleton enforcing the Q0.4 IOMMU mandate and teardown ordering; production in-kernel IOCTL command submission, DRM GEM pinning, and syncobj fences remain subsequent implementation work.
4. **Measured Throughput & Power:** All `sims/` results are analytical/simulation models (`measured_tok_s = null` in Q6 reports); actual tok/s, thermal margin, acoustics, and PDN droop require Gate 4–5 EVT hardware measurements.

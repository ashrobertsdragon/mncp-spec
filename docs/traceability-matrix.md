# UNCP v0.2 Stage 2B Bidirectional Traceability Matrix

**Specification:** [uncp-v0.2.md](../uncp-v0.2.md) (`v0.2` Consolidated Release)  
**Vendor Bring-Up Guide:** [vendor-implementation-guide.md](vendor-implementation-guide.md)  
**Model Coverage Audit:** [model-graph-audit.md](model-graph-audit.md)  
**Reference Hardware Profile (Informative Only):** [prd-prototype.md](../prd-prototype.md) (MNCP Gen-1 EVT)

---

## 1. Work Package Traceability (`Q0`–`Q8`)

| Work Package | Requirement Summary | Spec Section(s) | Implementation File(s) | Verification Test(s) | Commit | Evidence Category | Known Limitations / Physical Validation Boundary |
| :---: | :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **Q0.1** | Modular circular queue arithmetic, wraparound, CQ backpressure, illegal doorbell latching | §3.1, §4.1, §4.6.2 | [device/uncp_pci_dev.c](../device/uncp_pci_dev.c), [runtime/libuncp.c](../runtime/libuncp.c) | `test_conformance_foundations.py`, `test_q2_vertical_slice.py`, `test_q7_full_conformance.py` | `ef4c45f`, `f938467`, `fca948a` | Emulator + Independent Conformance | Host/device memory barriers require real ARM64/x86/RISC-V silicon validation (Gates 4–5). |
| **Q0.2** | Ordered CQE publication (payload bytes `0x00..0x0B` before status/phase `0x0C..0x0F`), opt-in `ATOMIC_CQE16` | §3.1, §4.6.3 | [device/uncp_pci_dev.c](../device/uncp_pci_dev.c), [runtime/libuncp.c](../runtime/libuncp.c) | `conformance/harness.py`, `conformance/mutation_suite.py`, `test_q7_full_conformance.py` | `ef4c45f`, `9168d62` | Emulator + Independent Conformance | PCIe posted-write ordering & root-complex 16B atomicity require physical PCIe validation. |
| **Q0.3** | Descriptor snapshot & TOCTOU safety across SQE, SGL, graph DAG, bindings, KV tables | §4.7 | [device/uncp_pci_dev.c](../device/uncp_pci_dev.c), [device/uncp_graph.c](../device/uncp_graph.c) | `test_q4_dynamic_graphs.py`, `test_q7_full_conformance.py` | `ef4c45f`, `fca948a` | Emulator + Independent Conformance | Physical DMA fetch isolation relies on host IOMMU + hardware DMA engine design. |
| **Q0.4** | Mandatory IOMMU for hot-plug/tunneled PCIe, ordered teardown, quarantine fallback | §8.3 | [driver/linux/uncp_accel.c](../driver/linux/uncp_accel.c), [device/uncp_pci_dev.c](../device/uncp_pci_dev.c) | `test_q2_vertical_slice.py` (kbuild), `test_q7_full_conformance.py` (Cat 14) | `ef4c45f`, `f938467`, `9168d62` | Emulator + Static/Kbuild Check | `uncp_accel.c` is a probe/remove skeleton; physical TLP drain, ATS invalidation latency, DPC, and USB4 PHY removal require Gates 4–5 hardware. |
| **Q1.1** | Golden binary ABI fixtures for 14 C11 structs, exact offsets, reserved-bit validators | §2–§7 | [include/uncp_abi.h](../include/uncp_abi.h), [conformance/abi_spec.py](../conformance/abi_spec.py), [conformance/golden_fixtures.py](../conformance/golden_fixtures.py) | `test_conformance_foundations.py`, `test_q7_full_conformance.py` | `8dfb9c6`, `fca948a` | Independent Conformance | Cross-endian big-endian host runtime testing deferred. |
| **Q1.2** | Standalone FP64 numerical oracles | §6.3 | [conformance/numerical_oracles.py](../conformance/numerical_oracles.py) | `test_conformance_foundations.py`, `test_q3_semantics_and_quant.py` | `8dfb9c6`, `452a84d` | Independent Conformance | Independent Python FP64 reference only; does not benchmark silicon throughput. |
| **Q1.3** | Protocol harness & structure-aware descriptor fuzzer | §9.1–§9.3 | [conformance/harness.py](../conformance/harness.py) | `test_conformance_foundations.py`, `test_q2_vertical_slice.py`, `test_q7_full_conformance.py` | `8dfb9c6`, `9168d62` | Independent Conformance | Continuous `libFuzzer`/Atheris & `Hypothesis` campaigns recommended for vendor RTL. |
| **Q1.4** | Mutation testing proving defect detection | §9.1 | [conformance/mutation_suite.py](../conformance/mutation_suite.py) | `test_conformance_foundations.py` (10/10 exact kill sites), `test_q7_full_conformance.py` | `8dfb9c6`, `9168d62` | Independent Conformance | 10 software defect classes covered; hardware fault injection deferred to Gates 4–5. |
| **Q2** | Minimal executable vertical slice (BAR0 -> Admin -> Ctx -> IO Q -> DMA -> GEMM -> reclaim) | §2–§6 | [device/uncp_pci_dev.c](../device/uncp_pci_dev.c), [device/uncp_dev_ipc.c](../device/uncp_dev_ipc.c), [runtime/libuncp.c](../runtime/libuncp.c), [runtime/uncp_vertical_slice.c](../runtime/uncp_vertical_slice.c), [driver/linux/uncp_accel.c](../driver/linux/uncp_accel.c) | `test_q2_vertical_slice.py` | `f938467` | Emulator + Independent Conformance | C11 daemon over UNIX socket + `memfd` shm; QEMU full-system VM test and physical PCIe bring-up remain separate stages. |
| **Q3.1–Q3.3** | Immutable quantization layouts (`MXFP4`, `GGUF_Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`), condition-aware bounds, full operator contracts, in-place aliasing | §6.3 | [device/uncp_ops.c](../device/uncp_ops.c), [conformance/quant_fixtures.py](../conformance/quant_fixtures.py), [conformance/numerical_oracles.py](../conformance/numerical_oracles.py) | `test_q3_semantics_and_quant.py`, `test_q7_full_conformance.py` | `452a84d`, `fca948a` | Emulator + Independent Conformance | Floating-point FTZ/subnormal edge behavior on vendor NPUs must advertise `identify.bridge_caps.FTZ_SUBNORMALS` (`UNCP_BRIDGE_CAP_FTZ_SUBNORMALS`). |
| **Q4.1–Q4.3** | Dynamic graphs, hetero batching (`uncp_seq_exec_desc`), paged KV-cache & CoW aliasing guard, `OP_FENCE` | §7.1–§7.3 | [device/uncp_graph.c](../device/uncp_graph.c), [include/uncp_abi.h](../include/uncp_abi.h) | `test_q4_dynamic_graphs.py`, `test_q7_full_conformance.py` | `fca948a` | Emulator + Independent Conformance | Device enforces write-target aliasing & refcounts; host owns slab allocation & CoW duplication scheduling. |
| **Q5.1–Q5.2** | Flagship model graph audit (Llama-3.3-70B, Qwen3-32B, Qwen3-235B, DeepSeek-V3 MLA), `0x2C–0x2E` ops, `0x0D OP_ADMIN_QUERY_OP_CAPS` | §6.1, §6.1.1, §6.3, §6.3.3, §7.4.2 | [conformance/model_audit.py](../conformance/model_audit.py), [device/uncp_pci_dev.c](../device/uncp_pci_dev.c), [device/uncp_ops.c](../device/uncp_ops.c) | `test_q5_model_coverage.py` | `4627b18` | Analytical + Emulator + Conformance | Non-standard RoPE scaling (e.g., YaRN/NTK) handled via precomputed `pos_ids` or future extension. |
| **Q6.1–Q6.2** | Graph-derived asymmetric fallback cost model, single-threaded measured host CPU microbenchmarks, separated 7-dim runtime metrics | §7.4.1–§7.4.3 | [conformance/fallback_model.py](../conformance/fallback_model.py), [sims/sim_fabric.py](../sims/sim_fabric.py), [sims/configs/fabric_params.toml](../sims/configs/fabric_params.toml), [sims/outputs/sim2_results.json](../sims/outputs/sim2_results.json) | `test_q6_fallback_cost_model.py`, `test_sim2_fabric.py` | `0359136` | Analytical + Simulation (`measured` CPU microbench) | `measured_tok_s` is strictly `null` until physically measured on hardware; legacy `fallback_matrix` retained for compatibility. |
| **Q7** | Full 16-category Wave D conformance, `CC` reserved/CSS/AMS/MPS/`SHN=11b` checks, zero post-`DL_Down` CQE/IRQ surprise removal, 1,000-cycle leak stress, 10/10 kill-site-verified mutants | §3.1, §8.3, §9.2 | [device/uncp_pci_dev.c](../device/uncp_pci_dev.c), [device/uncp_dev_ipc.c](../device/uncp_dev_ipc.c), [conformance/mutation_suite.py](../conformance/mutation_suite.py), [sims/run_gate1_v2.py](../sims/run_gate1_v2.py) | `test_q7_full_conformance.py`, `test_conformance_foundations.py`, `test_unified_runner.py` | `9168d62` | Emulator + Independent Conformance | Physical PCIe/IOMMU/ATS/DPC/USB4 validation remains mandatory in Gates 4–5. |
| **Q8** | Consolidated spec, traceability matrix, vendor implementation guide, Stage 2B release sign-off | All | [uncp-v0.2.md](../uncp-v0.2.md), [docs/traceability-matrix.md](traceability-matrix.md), [docs/vendor-implementation-guide.md](vendor-implementation-guide.md) | Full build + Q1–Q7/runner suite + Fresh Final Acceptance Referee | *This commit* | Release Documentation | Supplier outreach / silicon bring-up intentionally excluded from Stage 2B. |

---

## 2. Wave D 16-Category Conformance Coverage Map

| # | Category | Primary Live Test | Supporting / Extended Test(s) |
| :---: | :--- | :--- | :--- |
| 1 | Golden Binary Fixtures (14 structs) | `test_q7_cat01_02_03_abi_endianness_and_reserved_bits` | `test_q1_1_golden_binary_abi_and_c11_gcc_match` |
| 2 | Endianness & Alignment (`IDENTIFY`) | `test_q7_cat01_02_03_abi_endianness_and_reserved_bits` | `test_q1_1_golden_binary_abi_and_c11_gcc_match` |
| 3 | Reserved-Bit Handling (`CC`, `SQE`, `SGL`, `GRAPH`, `KV`) | `test_q7_cat01_02_03_abi_endianness_and_reserved_bits` | `test_q4_6_strided_mixed_kv_causal_and_rework_guards` |
| 4 | Queue Wraparound & Backpressure | `test_q7_cat04_05_06_queues_scrubbing_and_irqs` | `test_q2_independent_q1_conformance_against_c11_device` |
| 5 | Concurrent Contexts & Zero-Scrubbing | `test_q7_cat04_05_06_queues_scrubbing_and_irqs` | `conformance/harness.py:run_memory_scrub_and_devgen_conformance` |
| 6 | Interrupt Masking (`INTMS`/`INTMC`) & AER Abort | `test_q7_cat04_05_06_queues_scrubbing_and_irqs` | `test_q4_7_destroy_ctx_busy_fence_abort_and_admin_ops` |
| 7 | Malformed Descriptors (CRC, dup ID, rank > 4, cycle) | `test_q7_cat07_08_09_10_malformed_overflow_sgl_and_isolation` | `test_q4_5_live_c11_moe_and_concat_graph_execution_and_negatives` |
| 8 | Integer Overflow Boundaries (`UINT64_MAX`) | `test_q7_cat07_08_09_10_malformed_overflow_sgl_and_isolation` | `test_q3_4_stride_inplace_and_negative_contracts` |
| 9 | Cyclic, Deep, Zero-Length & Mismatched SGLs | `test_q7_cat07_08_09_10_malformed_overflow_sgl_and_isolation` | `test_q5_1_admin_query_op_caps_live_c11_and_sgl` |
| 10 | Cross-Context & Stale `DEV_GEN` Handles | `test_q7_cat07_08_09_10_malformed_overflow_sgl_and_isolation` | `test_q2_independent_q1_conformance_against_c11_device` |
| 11 | Independent Numerical Oracles (`0x20–0x2E`) | `test_q7_cat11_12_numerical_oracles_and_dynamic_graph` | `test_q3_1`–`test_q3_6` (`FP8`, `Q4_K`/`Q5_K`/`Q6_K`, `LAYER_NORM`, `SOFTMAX`) |
| 12 | Dynamic Graph & Paged KV-Cache | `test_q7_cat11_12_numerical_oracles_and_dynamic_graph` | `test_q4_1`–`test_q4_6` (MLA/GQA paged KV, CoW, hetero batching) |
| 13 | Reset / NSSR / FLR Mid-Operation | `test_q7_cat13_14_15_16_reset_surprise_leaks_recovery_fuzz_mutants` | `test_q4_7_destroy_ctx_busy_fence_abort_and_admin_ops` |
| 14 | Surprise Removal & Driver Teardown Order | `test_q7_cat13_14_15_16_reset_surprise_leaks_recovery_fuzz_mutants` | `test_q2_linux_6_8_kernel_driver_compiles` |
| 15 | 1,000-Cycle Resource Leak Stress (pre-FLR asserts) | `test_q7_cat13_14_15_16_reset_surprise_leaks_recovery_fuzz_mutants` | `conformance/harness.py:run_resource_leak_conformance` |
| 16 | Recovery, Re-Enum, 320-Case Fuzz & 10/10 Mutants | `test_q7_cat13_14_15_16_reset_surprise_leaks_recovery_fuzz_mutants` | `test_q1_4_mutation_campaign_kills_all_ten_defects` |

---

## 3. Deferred Features & Gate 4–5 Physical Validation Items

- **Deferred Hardware / Ecosystem Features (Out of Stage 2B Scope):**
  - M.2 NVMe onboard storage (`Rev 2`).
  - Native protocol extensions for non-standard RoPE frequency scaling (YaRN/NTK).
  - Full Linux in-kernel IOCTL submission/DRM GEM/fence path beyond the `driver/linux/uncp_accel.c` probe/remove skeleton.
  - Upstream GGML `ggml-uncp` backend integration.
  - Continuous coverage-guided fuzzing (`libFuzzer`/Atheris) and big-endian host verification.
- **Mandatory Gate 4–5 Physical Hardware Qualification (Cannot Be Established by Software/Emulator):**
  - Physical PCIe Gen5 / CopprLink / USB4 TLP drain timing & link training stability.
  - Hardware IOMMU (`VT-d`, `AMD-Vi`, `SMMU`) mapping revocation, IOTLB flush, and PCIe ATS invalidation latency under surprise removal.
  - Downstream Port Containment (DPC) and USB4 PHY abrupt unplug without host crashes or DMA-into-freed-RAM.
  - Multi-architecture host memory ordering verification (`x86_64`, `aarch64`, `riscv64`).
  - Real accelerator inference throughput (`tok/s`), thermal envelope, acoustic curve, and PDN transient droop measurements.

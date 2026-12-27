# Stage 2C Software Ecosystem Integration — Verification Report (UNCP v0.3)

**Specification:** [uncp-v0.3.md](../uncp-v0.3.md) (`UNCP_SPEC_VERSION_0_3 = 0x00000300U`, `UNCP_VSEC_REV = 0x3U`)  
**Archived Baseline:** [uncp-v0.2.md](../uncp-v0.2.md) (Stage 2B `Q0`–`Q8`, commit `fb31cdc`)  
**Plan & Acceptance Criteria:** [docs/stage2c-plan.md](stage2c-plan.md) (Rev 3.2, locked `449b809`, aligned `22377ba`, external enforcer path generalized in `C9`, `AC-C5-1` amended and `AC-C10-1` added `2026-12-26` in `C10`)  
**Traceability:** [docs/traceability-matrix.md](traceability-matrix.md) | [docs/vendor-implementation-guide.md](vendor-implementation-guide.md) | [docs/model-graph-audit.md](model-graph-audit.md)  
**External Dependency Lockfile:** [locks/stage2c-inputs.json](../locks/stage2c-inputs.json)

---

## 1. Executive Summary & Commit / Gate Ledger

Stage 2C (`C0`–`C10`) delivered the complete software, kernel-driver, virtual-PCIe/QEMU, transport-independent `libuncp`, zero-patch `ggml-uncp`, real-weight LLM functional parity, sanitizer/fuzzing/`qemu-user` portability, reproducible Vendor SDK, `C9` technical-debt zeroing, and `C10` corrective pass (resolving Calder's independent review at `c7c3fb9`) stack for **UNCP v0.3**. Every committed Gate 3 work package (`C0`–`C9`) passed deterministic Hostile Scientific Review (`gate_enforcer.py`) followed by a brand-new Fresh Final Acceptance Referee (`0 CRITICAL`, `0 MAJOR`, `0 DEFERRED`, `gaps: []`); `C10` sign-off is bound in [reviews/stage2c-c10/final_decision.json](../reviews/stage2c-c10/final_decision.json), and `Gate 1` carried `1 DEFERRED` obligation (`locks/stage2c-inputs.json -> gate2`), satisfied during `C1`–`C5`.

| Milestone / WP | Acceptance Criterion | Commit | Final `snapshot_id` (`final_decision.json`) | Final Verdict | Minor Count | Primary Evidence Artifact(s) |
| :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| **Stage 2B `Q8`** | Baseline Release | `fb31cdc` | — (pre-Stage 2C baseline) | Release | — | [uncp-v0.2.md](../uncp-v0.2.md) |
| **Gate 1** | Plan Lock | `449b809` | `f155ed94afdd1c49211cecbc6afaddcec4f52c6bdfaebf501fe7a05855c98c76` | `PASS` | `2` | [reviews/stage2c-gate1/final_decision.json](../reviews/stage2c-gate1/final_decision.json) |
| **Plan Align** | YaRN `theta > 1.0` | `22377ba` | — (doc alignment with `C0`) | Aligned | — | [docs/stage2c-plan.md](stage2c-plan.md) |
| **`C0`** | `AC-C0-1`..`AC-C0-4` | `cc3f682` | `68db10d354cade0b66873495b3831f3b722b71c3feea3dcde139040576ba616f` | `PASS` | `4` | [reviews/stage2c-c0/final_decision.json](../reviews/stage2c-c0/final_decision.json) |
| **`C1`** | `AC-C1-1` | `c159b6c` | `c0216e43121043854616db9564873f71d537f052c43003f36c2996f900d95e24` | `PASS` | `5` | [reviews/stage2c-c1/final_decision.json](../reviews/stage2c-c1/final_decision.json) |
| **`C2`** | `AC-C2-1` | `ab6e08e` | `6885cdc99f3b2b665087dff579745da47c07db26bf9b42acceb234f6f4fc770d` | `PASS` | `3` | [reviews/stage2c-c2/final_decision.json](../reviews/stage2c-c2/final_decision.json) |
| **`C3`** | `AC-C3-1` | `436953f` | `e7ebd88547034cf8966230b2e7f5d0b066ed09adc4635e34c29fb2e7f4ad4bee` | `PASS` | `7` | [reviews/stage2c-c3/final_decision.json](../reviews/stage2c-c3/final_decision.json) |
| **`C4`** | `AC-C4-1` | `ed3bcdf` | `3fa5a01ba894477db7f64bc2aefbfa297a4e379b16ab630a90f236be0706e8fc` | `PASS` | `4` | [reviews/stage2c-c4/final_decision.json](../reviews/stage2c-c4/final_decision.json) |
| **`C5`** | `AC-C5-1` | `e4680cf` | `adac3dcef8e008c654c1855dc6c4a6012b4efd0688f561830ec1f1d8db0cf5d3` | `PASS` | `7` | [reviews/stage2c-c5/final_decision.json](../reviews/stage2c-c5/final_decision.json) |
| **`C6`** | `AC-C6-1` | `01ad89c` | `78bc72d988da3e947130bf18ee8ebb3e44094d4637e83849e8dc3544d38fd6e9` | `PASS` | `9` | [reviews/stage2c-c6/final_decision.json](../reviews/stage2c-c6/final_decision.json) |
| **`C7`** | `AC-C7-1` | `90dd80b` | `2ead1e44f49b1becbb1024b6cf214b17a6eb0ee8ba4464dcc88999d0e2e28ce8` | `PASS` | `6` | [reviews/stage2c-c7/final_decision.json](../reviews/stage2c-c7/final_decision.json) |
| **`C8`** | `AC-C8-1` | `1048045` | `f0e91674eb97411bd967b4d30b3f3fe775040eaee8563f0ddf2340320a8e25f3` | `PASS` | `7` | [reviews/stage2c-c8/final_decision.json](../reviews/stage2c-c8/final_decision.json) |
| **`C9`** | `AC-C9-1` | `18bd562` | `05d94b371010daf4dec29fd7ddcece10613f083651ba912cbdfa937fbf54974b` | `PASS` | `6` | [reviews/stage2c-c9/final_decision.json](../reviews/stage2c-c9/final_decision.json) |
| **`C10`** | `AC-C10-1` | *This commit* | Bound in [reviews/stage2c-c10/final_decision.json](../reviews/stage2c-c10/final_decision.json) | See `final_decision.json` | See `final_decision.json` | Calder `c7c3fb9` corrective pass: `0x0C` + DRM ioctl `0x08`, dual C5 160-row report, synchronized surprise removal, `18/18` C4 FP64 RoPE, `C0` 5×4 matrix + HF vectors + 5 mutations, null guards, `llvm-cov` + `ggml_uncp_tsan` + `ggml_uncp_drm_tsan`, `UNCP_RELEASE_QUALIFY`, `97/97` verified |

---

## 2. Work-Package Verification Summary (`C0`–`C10`)

- **`C0` (`cc3f682`) — UNCP v0.3 & Parameterized RoPE Scaling:** Protocol version bumped to `0x00000300U` (`UNCP_VSEC_REV = 0x3U`) while unchanged sub-structs retain `0x0002U`. Verified `15/15` ABI structs (`174` offsets via `verify_c11_abi_with_gcc()`), including 32-byte graph-only `struct uncp_rope_scale_params` (`magic = 0x52504355U`, `UNCP_ROPE_FLAG_SCALED = (1U << 3)`). All 6 FP64 modes pass §6.3.2 tolerances across 5 scalar float dtypes, `0x24 OP_ROPE` advertises `op_feature_flags == 0xFFU`, `k == 0` in-place aliasing holds, flagship model coverage is `100.0%`, `10/10` mutation kill sites fire, and v0.2 peers are rejected.
- **`C1` (`c159b6c`) — QEMU 8.2.7 + Linux 6.8.12 Guest Integration:** Reproducible Docker image `aipliance-uncp-qemu:c1` (`--memory=4g --cpus=2`, QEMU `-smp 2 -m 1024`) with all 21 required kernel symbols built `=y`. Verified Class `0x120000` (`1d0f:0200`), 24B VSEC v0.3, `/dev/accel/accel0` creation under `intel-iommu`, hot-plug rejection without IOMMU (`error -1`), v0.2 peer rejection (`DRIVER_BOUND=no`), and clean QMP `device_del` (`ACCEL0_REMOVED`).
- **`C2` (`ab6e08e`) — Production Linux 6.8 `DRIVER_COMPUTE_ACCEL` Driver:** Built cleanly with `-Wall -Wextra -Werror`. Verified translating IOMMU enforcement, `>= 16 MB` non-contiguous SGL chunking/coalescing with mid-chunk abort and zero leaked mappings, GEM BO `mmap`, `CTX` isolation, `SUBMIT` + MSI-X + `drm_syncobj`, monotonic `dma_fence` timelines, `QUERY_OP_CAPS`, v0.2 `-ENODEV` rejection, 100-cycle seeded (`2026`) randomized-phase `SIGKILL` zero-leak stress, and mid-flight QMP `device_del` surprise removal (`post_quiesce_irqs=0`, `drained_irqs=0`, `leaked_dma=0`; historical `C2` `ab6e08e` single-run baseline; `C10` 4/4 runs in [reviews/stage2c-c2/c10_surprise_remove_runs.json](../reviews/stage2c-c2/c10_surprise_remove_runs.json)).
- **`C3` (`436953f`) — Transport-Independent `libuncp`:** Cleanly decoupled facade (`runtime/libuncp.c`) from `ipc://` and `drm:///dev/accel/accel0` transports. Verified `--ram-mb` scaling (`64`, `512`, `1024` MB; rejects `0`/`1025`), zero-alloc-on-free coalescing `4 MB` DMA staging pool (`UNCP_STAGING_POOL_BYTES` in `[256 KB, 64 MB]`, verified with `1 MB` override on bare `/dev/accel/accel0` in `C9`), `ic->io_lock` serialization with `EINTR` retries, and exact dual-transport `ipc://` vs `/dev/accel/accel0` parity.
- **`C4` (`ed3bcdf`) — Zero-Patch `ggml-uncp` Dynamic Backend:** Out-of-tree `libggml-uncp.so` (`GGML_BACKEND_DL_IMPL`, `GGML_BACKEND_API_VERSION = 3`) against pinned unmodified `llama.cpp` (`cbaade73f34790b5c1df0127cb878bc1bc81e974`). Verified `1426/1426` upstream `test-backend-ops` tests across `15/15` advertised op groups (persisted in [reviews/stage2c-c4/c4_backend_ops_summary.json](../reviews/stage2c-c4/c4_backend_ops_summary.json); `MUL_MAT` filtered to `type_a=(f32|f16|bf16|q8_0|q4_K|q5_K|q6_K),type_b=(f32|f16|bf16),m=(1|16),n=(1|16|32),k=256,`, `169/169`: `f32=117`, `f16=50`, `bf16=2`, with `50` `type_b=f16` cases skipped upstream as `'not supported [CPU]'`) and `8/8` scaled RoPE cases (`max_abs_diff <= 2.235e-5` vs `tol = 5e-5`; expanded to `18/18` in `C10`).
- **`C5` (`e4680cf`) — Real LLM Functional Parity (`SmolLM2-135M-Instruct-Q8_0.gguf`):** Verified against isolated `-DGGML_BACKEND_DL=OFF` `CPU_F32` reference build (`dequant_gguf_f32.py`). Live `C10`-regenerated 30-layer 5×32=160-token IPC suite and 2-layer QEMU `/dev/accel/accel0` run detailed in Section 3.
- **`C6` (`01ad89c`) — Security & Portability Hardening:** Expanded in `C9` with `Q2`–`Q7`+`C0` pytest under Clang ASan/UBSan/LSan (`29 passed`), 2-layer `C5` under `-shared-libasan` `compare_logits_uncp` + `libggml-uncp.so`, fixed `fuzz_graph_kv.c` CRC32C body offset + structured DAG/KV/RoPE harness (`cov 38 -> 1734`), and structured `fuzz_sgl_dma.c` multi-segment/`NEXT_SEG` harness (`cov 267 -> 292`). Regenerated in `C10` with `30 passed, 1 deselected in 1.89s`, `ggml_uncp_tsan = true`, `ggml_uncp_drm_tsan = true`, `CC` (`IOSQES=6, IOCQES=4`) fixes pushing `fuzz_bar0_sqe` to `cov=2459` and `fuzz_sgl_dma` to `cov=1001`, and whole-TU + target-file `llvm-cov`, detailed in Section 4.
- **`C7` (`90dd80b`) — Reproducible Vendor SDK:** Hardened in `C9` (`scripts/build_sdk.sh` `-print0`/`xargs -0`/`--format=gnu`/atomic `mv`, `sdk/verify_sdk.sh` exact manifest bijection + all 5 `fuzz/*.c` compiles + `py_compile conformance/*.py` + `devd.log` dump on timeout, read-only `tests/test_c7_vendor_sdk.py` with perturbed-env, gzip/tar metadata, all-file path scan, extra-file & tamper negative checks), detailed in Section 6.
- **`C8` (`1048045`) — Consolidation & Regression Fixes:** Fixed `Makefile` Linux `6.8.12` container fallback, `test_c2_linux_driver.py` cleanup, `test_q7_full_conformance.py` C2 teardown assertions, and `tests/guest/test_uncp_driver.c` `sgl_chunk_native` (`416 MB` single-page fragmentation, `watermark_boost_factor=0`, `48 MB` drain BO), passing `95/95` in `252.56s`.
- **`C9` (`18bd562`) — Complete `C0`–`C8` Technical-Debt Zeroing:** Resolved actionable minor items from `C0`–`C8`:
  - **Device (`device/`):** Added `SIGTERM`/`SIGINT` clean shutdown (`sigaction`, `sa_flags = 0`, `return 0`) in `uncp_dev_ipc.c`; updated stale `UNCP v0.2` Doxygen headers to `v0.3` in `uncp_pci_dev.c` and `uncp_graph.c`; disallowed `strides[0] == 0U` on `scale_params` and `freq_factors` in `uncp_graph.c` (with negative tests in `test_c0_rope_scaling_v03.py`); replaced aligned `float *` casts with alignment-agnostic `memcpy` helpers `load_f32_bytes`/`store_f32_bytes` and guarded `bias_buf` access behind `has_bias` in `uncp_ops.c`.
  - **Kernel Driver (`driver/linux/uncp_accel.c`):** Added `out_syncobj_attached` out-parameter to `uncp_submit_wait_mode`/`uncp_submit_wait` so it is set `true` only after `drm_syncobj_replace_fence()`; rolled back hardware context (`UNCP_OP_ADMIN_DESTROY_CTX`), zeroed `args->ctx_id`, and returned `-ENOSPC` if either tracking table slot is full in `uncp_ioctl_ctx_create()`.
  - **QEMU (`qemu/hw/misc/uncp_pci.c`):** Strictly rejects any `vsec-version` other than `UNCP_SPEC_VERSION_0_2` (`0x00000200U`) or `UNCP_SPEC_VERSION_0_3` (`0x00000300U`). Note: QEMU 8.2.7 `pcie_add_capability()` has return type `void` and enforces invariants via internal `assert()`, so checking a return value is not possible without modifying upstream QEMU.
  - **Runtime (`runtime/`):** Added `dev->ops == NULL || dev->ops->submit_io == NULL` checks to all 11 `submit_io` wrappers and `uncp_set_host_err_res(out_res, -EINVAL)` on every `-EINVAL` early return in `libuncp.c`; restricted `uncp_staging_pool_bytes_from_env()` to ASCII digits `'0'..'9'` in `uncp_transport.h`; looped `sendmsg()` until full request transfer (clearing `msg_control`/`msg_controllen` after `sent > 0`) in `uncp_transport_ipc.c`.
  - **GGML (`backends/ggml-uncp/ggml-uncp.cpp`):** Guarded `yarn_corr_dim()` computation behind `if (plan.ext_factor != 0.0f)` and replaced silent return with `GGML_ABORT("ggml-uncp: memset_tensor invalid handle")` in `uncp_buf_memset_tensor()`.
  - **Eval, Hardening, Tests & SDK:** Updated `dequant_gguf_f32.py` (`np.dtype("<f2")`, plus unit test), `run_model_parity.py` (`validate_no_compute_fallback()` on causal/diagnostic/mutation meta JSONs), `run_qemu_c5.py` (`cpu_f32_vs_qemu_q8`), `run_qemu_c1.py` (`find_p.wait()` exit check), `test_c1_qemu_integration.py` (UUID log suffix + live `docker image inspect` ID verification), `tests/guest/test_c3_parity.c` (`res.sct`/`res.sc` + `uncp_query_pool_stats`/`uncp_mem_free` rc checks), `run_qemu_c3.py` & `test_c3_libuncp_transports.py` (bare `/dev/accel/accel0` + `UNCP_STAGING_POOL_BYTES=1048576`), `test_c4_ggml_backend.py` (`UNCP_WRITE_C4_SUMMARY=1`), `test_c5_real_model_inference.py` (`UNCP_FORCE_LIVE_C5=1`, lockfile SHA-256 check, causal/mutation/diagnostic `fallback_errors == []`), `test_q{2,3,4,5,7}_*.py` & `test_c0_rope_scaling_v03.py` (`UNCP_DEVD_BIN`/`_stop_devd`/`UNCP_DEVD_ASSERT_ZERO_RC=1`), `run_c6_hardening.py` & `test_c6_hardening.py` (`UNCP_FORCE_LIVE_C6=1`, non-empty disk-matched corpus counts, `Q2`–`Q7`+`C0` and 2-layer `C5` ASan/LSan), `docs/stage2c-plan.md` (Rev 3.1, `$HOME` path), `scripts/build_sdk.sh`, `sdk/verify_sdk.sh`, and `tests/test_c7_vendor_sdk.py`.
- **`C10` (*This commit*) — Calder Independent Review Corrective Pass (`c7c3fb9`):** Resolved every finding in [reviews/stage2c-calder-review.md](../reviews/stage2c-calder-review.md) while preserving all `C0`–`C9` records:
  - **Major 1 (`0x0C` Compact Capability Query):** Added flag-aware `uncp_query_op_support_mask_flags()` in `device/uncp_ops.{h,c}` and `cdw10[31:8]`/`length`/`flags` validation in `device/uncp_pci_dev.c`; added 24-byte `struct drm_uncp_query_op_support` and `DRM_IOCTL_UNCP_QUERY_OP_SUPPORT` (`0x08`) in `include/uapi/drm/uncp_drm.h` and `driver/linux/uncp_accel.c` (defensively masking `[31:5]` reserved bits while preserving `[63:32] max_supported_dim`); routed `drm_query_op_support_op()` in `runtime/uncp_transport_drm.c` directly through it; rebuilt `aipliance-uncp-qemu:c1` (`locks/stage2c-inputs.json` updated, preserving `legacy_c9_overlayfs_id`). Verified 57 independent expected-mask cases (including reserved-bit check `(mask & ~0x1FULL) == 0ULL`) across both IPC and QEMU DRM in `tests/guest/test_c3_parity.c`, plus UAPI and raw Admin `0x0C` negative checks in `tests/guest/test_uncp_driver.c` and `tests/test_q3_semantics_and_quant.py`.
  - **Major 2 (`AC-C5-1` Baseline Amendment & Dual 160-Token Reporting):** Amended [docs/stage2c-plan.md](stage2c-plan.md) (Rev 3.2, `2026-12-26`) preserving original `449b809` text and retained diagnostic `runs/20261222T144514Z_p1_qa/`; extended `run_model_parity.py` and `run_qemu_c5.py` to execute and report both `mathematical_fp32_parity` and full same-GGUF `upstream_same_gguf_comparison` (`160` IPC rows, `4` QEMU rows).
  - **Medium 3 (Deterministic Mid-Flight Removal & `SIGKILL`):** Added `active_reqs_at_dead` and `active_dma_at_dead` counters to `uncp_pci_remove()` (`UNCP_REMOVE_DONE`); synchronized `run_surprise_remove()` with `dma_pid` (`16 MB` BO allocated before `fence_pid` stalls `SQ 1`) and a zero-sleep `DRM_IOCTL_SYNCOBJ_WAIT` (`-EINVAL -> -ETIME`) fence-attachment barrier, persisting 4/4 consecutive passing runs in [reviews/stage2c-c2/c10_surprise_remove_runs.json](../reviews/stage2c-c2/c10_surprise_remove_runs.json) (`runs 1–2: active_reqs_at_dead=1, drained_irqs=0`, `runs 3–4: active_reqs_at_dead=2, drained_irqs=1`, all `active_dma_at_dead=1`, `enodev_iter=0`, `post_quiesce_irqs=0`, `leaked_dma=0`); enforced strict `read()==1`, `kill()==0`, and `WIFSIGNALED/SIGKILL` checks across all 100 `SIGKILL` cycles.
  - **Medium 4 & Section 5 (Extended RoPE, Null Guards, Fuzz `llvm-cov`, `ggml-uncp` TSan, Fresh Qualification):** Expanded `test_c0_rope_scaling_v03.py` to all 5 dtypes × 4 offsets plus closed-form HF `LlamaRotaryEmbedding`/`DeepseekV3YarnRotaryEmbedding`/NTK golden vectors (`build_hf_rope_golden_vectors()`), 5 formula-level scaled-RoPE mutants (`run_rope_scaling_mutation_campaign()`, keeping `15` ABI structs and `10` Q1.4 mutants unchanged), and 5 live C11 device graph defect perturbations; expanded `test_c4_rope_and_caps.cpp` to `18/18` cases (10 at `pos=128` incl. `ntk_equiv_128` & `llama3_ff_128`, 4 at `pos=32768`, 4 at `pos=131072`) against an independent FP64 reference; moved `*in_sqe` copy below the `NULL` guard in both `runtime/uncp_transport_{drm,ipc}.c` and added symmetric internal `NULL` guards to IPC admin helpers (`ipc_query_op_support_op`, `ipc_query_op_caps_op`, `ipc_get_log_page_op`) with dual-transport `NULL` tests; fixed `fuzz/fuzz_sgl_dma.c` segment `type_sub` encoding (`<< UNCP_SGL_TYPE_SHIFT`) plus `CC` enablement (`IOSQES=6, IOCQES=4`) in both `fuzz_sgl_dma.c` and `fuzz_bar0_sqe.c` and added whole-TU + target-file `llvm-cov` reporting across all 5 fuzz targets; added `std::mutex`/`std::atomic` thread-safety + race-free read-only `g_uncp_empty_reg` init-failure fallback in `backends/ggml-uncp/ggml-uncp.cpp` and `tests/test_c6_ggml_tsan.cpp` with numerical `ADD` + `ROPE` assertions (`ggml_uncp_tsan=true` over IPC + `ggml_uncp_drm_tsan=true` over live QEMU `/dev/accel/accel0`); added `make clean-kernel` (so `test_c2_host_kernel_driver_builds_cleanly` preserves `build/`), `scripts/write_c7_sdk_report.py`, and exact `HEAD` `source_git_head`, mandatory `code_tree_sha256`, and dirty-tree mtime verification via `scripts/source_provenance.py` under `UNCP_RELEASE_QUALIFY_VERIFY=1` / `make release-qualify`.

---

## 3. Real-Model Inference & §7.4.1 Runtime Reporting (`C5`, Regenerated in `C10`)

Source artifacts: [reviews/stage2c-c5/c5_parity_report.json](../reviews/stage2c-c5/c5_parity_report.json) and [reviews/stage2c-c5/c5_qemu_2layer_report.json](../reviews/stage2c-c5/c5_qemu_2layer_report.json) (prior `C5` `e4680cf` and `C9` `18bd562` reports preserved in [reviews/stage2c-c5/archive/](../reviews/stage2c-c5/archive/)).

### 3.1 Seven-Dimension §7.4.1 Reporting Table (`ipc://`, 30-Layer `SmolLM2-135M-Instruct-Q8_0.gguf`)

| Dimension | Field | Value | Provenance |
| :--- | :--- | :---: | :---: |
| 1. Functional Compatibility | `functional_compat` | `true` | `measured` |
| 2. Native Op Coverage | `native_op_coverage_pct` | `100.0%` | `measured` |
| 3. Host Fallback Cuts / Pct | `host_fallback_cuts_per_token` / `host_fallback_op_pct` | `0.0` / `0.0%` | `measured` |
| 4. Directional Host Transfers | `d2h_mb_per_token` / `h2d_mb_per_token` / `total_xfer_mb_per_token` | `0.416101` / `32.965929` / `33.38203` MiB/tok (1024² B; JSON keys `*_mb_per_token`) | `measured` |
| 5. Native Performance Retention | `native_performance_retention` | `null` | `assumed` (Gates 4–5) |
| 6. Host CPU-Relative Speedup | `host_cpu_relative_speedup` | `null` | `assumed` (Gates 4–5) |
| 7. Predicted vs. Measured Throughput | `predicted_tok_s` / `measured_tok_s` | `null` / `null` | `assumed` / hardware-only |
| **Tier Classification** | `summary_tier` | `FUNCTIONAL_COMPATIBILITY` | Emit `UNCP_EXEC_COMPAT_DEGRADED` |

- **Model SHA-256:** `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83` (`211 Q8_0 + 61 F32 = 272/272` native tensors; Apache-2.0; cross-checked against `locks/stage2c-inputs.json`).
- **Isolated `CPU_F32` Ref SHA-256:** `13e1857976aba5f63435c0a068d1efa54d1f5c448409af66711a04767a70ba5c` (losslessly dequantized `Q8_0 -> F32` via explicit little-endian `<f2`, built with `-DGGML_BACKEND_DL=OFF`).

### 3.2 Outcome 1 — Normative Mathematical Parity (`mathematical_fp32_parity`, 5×32 = 160 IPC Rows vs. `CPU_F32`)

| Prompt | Prompt Toks | Gen Toks | CPU `s` | UNCP `s` | Top-1 | Min Cosine | Mean Cosine | Mean KL | Max KL | Max Abs Diff | Compute FB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `p1_qa` | `16` | `32` | `0.89747` | `69.823561` | `32/32` | `0.9999999493293802` | `0.9999999851367172` | `9.318919685009691e-08` | `1.2933919319269664e-06` | `0.007584095001220703` | `0` |
| `p2_arith` | `38` | `32` | `0.867575` | `73.712282` | `32/32` | `0.9999994702305675` | `0.9999999453800321` | `1.1295596909035408e-07` | `9.618704670044424e-07` | `0.010555744171142578` | `0` |
| `p3_code` | `46` | `32` | `0.875075` | `75.453226` | `32/32` | `0.9999992678206379` | `0.9999999421684271` | `2.413582449770485e-07` | `4.0248513815323305e-06` | `0.019081592559814453` | `0` |
| `p4_chat` | `84` | `32` | `0.933501` | `82.600231` | `32/32` | `0.9999997942308175` | `0.9999999554180976` | `1.5092179644173529e-07` | `5.077201062275098e-07` | `0.011532306671142578` | `0` |
| `p5_recall` | `489` | `32` | `1.672196` | `238.071703` | `32/32` | `0.9999992685983823` | `0.9999999241785849` | `2.8210472454060846e-07` | `4.356378198857929e-06` | `0.01874828338623047` | `0` |
| **Aggregate** | — | **`160`** | — | — | **`160/160`** (`1.0`) | **`0.9999992678206379`** (`>=0.9999`) | **`0.9999999504563718`** (`>=0.99995`) | **`1.7610598637996866e-07`** (`<=1e-4`) | **`4.356378198857929e-06`** (`<=5e-4`) | **`0.019081592559814453`** | **`0`** |

### 3.3 Outcome 2 — Upstream Same-GGUF Comparison (`upstream_same_gguf_comparison`, 5×32 = 160 IPC Rows vs. `CPU_Q8`)

Original `449b809` same-GGUF numerical thresholds are **NOT met** (`passes_original_numerical_thresholds = false`) because `ggml-cpu` dynamically quantizes FP32 activations to `Q8_0` (`W_q8 × X_q8`), causing `p1_qa` greedy-decode trajectory divergence against **both** `UNCP_Q8` and lossless `CPU_F32` identically (`155/160` top-1 for both pairs):

| Pair / Prompt | Gen Toks | Top-1 | Min Cosine | Mean Cosine | Mean KL | Max KL | Max Abs Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `p1_qa` (`UNCP_Q8` vs `CPU_Q8`) | `32` | `28/32` | `0.18787782105758505` | `0.9602122075832432` | `0.9436682461915856` | `16.383157556844477` | `28.432210206985474` |
| `p2_arith` (`UNCP_Q8` vs `CPU_Q8`) | `32` | `31/32` | `0.9939726179875839` | `0.99879458374757` | `0.001771389186930977` | `0.02077001795838039` | `2.1875052452087402` |
| `p3_code` (`UNCP_Q8` vs `CPU_Q8`) | `32` | `32/32` | `0.9973940687158593` | `0.9996504689823057` | `0.0012343562881374213` | `0.01114001599460118` | `1.0787677764892578` |
| `p4_chat` (`UNCP_Q8` vs `CPU_Q8`) | `32` | `32/32` | `0.9984133641480667` | `0.9995471343250606` | `0.002355005776423182` | `0.00931725830688518` | `0.8019280433654785` |
| `p5_recall` (`UNCP_Q8` vs `CPU_Q8`) | `32` | `32/32` | `0.9966439128930894` | `0.99949186731654` | `0.00254199316081695` | `0.011169718143991094` | `1.540980875492096` |
| **Aggregate (`UNCP_Q8` vs `CPU_Q8`)** | **`160`** | **`155/160`** (`0.96875`) | **`0.18787782105758505`** | **`0.9915392523909439`** | **`0.19031419812077882`** | **`16.383157556844477`** | **`28.432210206985474`** |
| **Control (`CPU_F32` vs `CPU_Q8`)** | **`160`** | **`155/160`** (`0.96875`) | **`0.1878534002262736`** | **`0.9915383623185191`** | **`0.28362522282890745`** | **`24.177553854830006`** | **`28.43232274055481`** |

- **Causal-Mask Test:** `prompt_len = 16`, `pos_t = 8`, `max_abs_diff = 0.0` (threshold `atol <= 1e-5`, `fallback_errors = []`, `pass = true`).
- **Kernel-Mutation Kill Test:** `mutate_rope_scale = 0.5` -> `min_cosine = 0.956125062565856`, `mean_kl = 0.03838837401131053`, `max_kl = 0.11614104739227492`, `max_abs_diff = 9.645342826843262`, `fallback_errors = []`, `killed = true`.
- **Scaled-RoPE Backend Test (`18/18` cases, `C4_ROPE_AND_CAPS_PASS`):** At `pos=128` (`10` cases incl. `ntk_equiv_128` & `llama3_ff_128`), `uncp_vs_fp64 <= 1.967e-6` (`tol = 1e-5`) and `uncp_vs_cpu <= 2.5153e-5` (`tol = 5e-5`). At `pos=32768` (`4` cases), `uncp_vs_fp64 <= 3.58e-7` vs `ggml-cpu` drift up to `0.004595667` (`yarn_truncated_32k`). At `pos=131072` (`4` cases), `uncp_vs_fp64 <= 7.45e-7` vs `ggml-cpu` drift up to `0.017587125` (`ntk_equiv_131k`, `0.016005665` on `yarn_truncated_131k`).
- **QEMU `/dev/accel/accel0` 2-Layer Real-Weight Parity (`ram_bytes = 134217728`):** Model SHA-256 `b3ccaf35b4d0685acfcbbbd4cc01bdd7625b5661cfef9eb0e305cb9a92fce984`, `CPU_F32` ref `970ceebe3c456ffc4017f2ca706c07a4044d1305baca49f832db3b129a9b9937`, `n_prompt_tokens = 16`, `n_gen_tokens = 4`, `cpu_f32_elapsed_s = 0.040412`, `qemu_uncp_elapsed_s = 0.845388`, `mathematical_fp32_parity`: `top1_matches = 4/4`, `min_cosine = 0.9999999999916125`, `mean_cosine = 0.9999999999974656`, `mean_kl = 9.371789851287817e-11`, `max_kl = 1.8856155225940395e-10`, `max_abs_diff = 0.0002918243408203125`, `uncp_compute_ops = 192`, `cpu_compute_fallback_ops = 0`, `host_fallback_cuts = 0`, `fallback_errors = []`, `measured_tok_s = null`. Same-GGUF `upstream_same_gguf_comparison`: `passes_original_numerical_thresholds = false` (`cpu_q8_vs_qemu_q8`: `top1 = 4/4`, `min_cosine = 0.9999831989902461`, `max_kl = 0.0005474187603160541`, `max_abs_diff = 0.382260799407959`; `cpu_f32_vs_cpu_q8`: `max_kl = 0.0005421926782638373`).
- **`Q8_0` Activation-Quantization Diagnostic (`p1_qa`, `n_gen = 4`, `fallback_errors = []`):** `cpu_f32_vs_cpu_q8` (`min_cosine = 0.9989699593065053`, `max_kl = 0.0050463101205149566`, `max_abs_diff = 0.972783088684082`) and `cpu_q8_vs_uncp_q8` (`min_cosine = 0.9989748564182352`, `max_kl = 0.004763713156470423`, `max_abs_diff = 0.9715099334716797`), whereas `cpu_f32_vs_uncp_q8` agrees to `min_cosine = 0.9999999717813112`, `max_kl = 5.6151226782293356e-08`, `max_abs_diff = 0.006127357482910156`.

---

## 4. Security, Fuzzing & Cross-Architecture Hardening (`C6`, Regenerated in `C10`)

Source artifact: [reviews/stage2c-c6/c6_hardening_report.json](../reviews/stage2c-c6/c6_hardening_report.json) (prior `C6` `01ad89c`, `C9` `18bd562`, and intermediate `C9` run note preserved in [reviews/stage2c-c6/archive/](../reviews/stage2c-c6/archive/)).

- **Sanitizers (`overall_pass = true`):**
  - `asan_ubsan_lsan`: `pass = true`, `returncode = 0`, `stderr_tail = []` (`SIGTERM` clean exit `0` under `detect_leaks=1` on `uncp-devd`, `uncp_vertical_slice`, `test_c3_pool_and_concurrency`, `final_contexts=0`, `final_handles=0`, `final_bytes=0`).
  - `q1_conformance_over_asan_devd`: `pass = true`, `error = ""`.
  - `q2_to_q7_c0_asan_pytest`: `pass = true`, `returncode = 0` (`30 passed, 1 deselected in 1.89s`, `UNCP_DEVD_ASSERT_ZERO_RC=1`, `detect_leaks=1`, excluding `test_q2_linux_6_8_kernel_driver_compiles`).
  - `ggml_uncp_asan_ubsan`: `pass = true`, `detect_leaks = true` (`-shared-libasan`, `C4_ROPE_AND_CAPS_PASS`).
  - `c5_2layer_ggml_asan_ubsan`: `pass = true`, `detect_leaks = true`, `uncp_compute_ops = 192`, `cpu_compute_fallback_ops = 0`, `host_fallback_cuts = 0` (`compare_logits_uncp` built with `-DGGML_BACKEND_DL -shared-libasan`, loading `libggml-uncp.so` via `ggml_backend_load` against ASan `uncp-devd --ram-mb 256`).
  - `tsan`: `pass = true`, `returncode = 0`, `stderr_tail = []` (`--security-opt seccomp=unconfined`, `C3_POOL_CONC_PASS`, `TSAN_PASS`).
  - `ggml_uncp_tsan`: `pass = true`, `returncode = 0` (4 concurrent `ggml-uncp` IPC streams over TSan-instrumented `uncp-devd` with numerical `ADD` + `ROPE` assertions, `GGML_UNCP_TSAN_PASS`).
  - `ggml_uncp_drm_tsan`: `pass = true`, `returncode = 0` (4 concurrent TSan-instrumented `ggml-uncp` streams over live `/dev/accel/accel0` inside a 2-vCPU QEMU 8.2.7 + Linux 6.8.12 guest, `TSAN_OPTIONS=use_madv_dontdump=0`, `overcommit_memory=1`, `GGML_UNCP_TSAN_PASS`, `TSAN_DRM_RC=0`).

| `libFuzzer` Target | Execs | Seed | `max_len` | `timeout_s` | Final Cov | Corpus Files | Whole-TU Lines (`llvm-cov`) | Target-File Lines | Funcs Cov | Regions Cov | Crashes | Peak RSS (MB) | Exec/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fuzz_bar0_sqe` | `1,000,000` | `2026` | `8192` | `5` | **`2,459`** | `2,488` | `36.32%` (`2256/6211`) | **`76.13%`** (`1464/1923` `uncp_pci_dev.c`) | `55.56%` (`75/135`) | `34.58%` (`2196/6351`) | `0` | `390` | `12,195` |
| `fuzz_sgl_dma` | `1,000,000` | `2026` | `8192` | `5` | **`1,001`** | `42` | `13.24%` (`827/6246`) | **`31.41%`** (`604/1923` `uncp_pci_dev.c`) | `22.96%` (`31/135`) | `10.21%` (`651/6377`) | `0` | `373` | `20,833` |
| `fuzz_graph_kv` | `1,000,000` | `2026` | `8192` | `5` | **`1,734`** | `141` | `42.13%` (`1851/4394`) | **`53.38%`** (`939/1759` `uncp_graph.c`) | `60.42%` (`58/96`) | `39.31%` (`1887/4800`) | `0` | `487` | `40,000` |
| `fuzz_rope_scale` | `1,000,000` | `2026` | `8192` | `5` | `332` | `1,134` | `23.77%` (`584/2457`) | `20.74%` (`477/2300` `uncp_ops.c`, 15-op TU) | `40.85%` (`29/71`) | `17.12%` (`511/2984`) | `0` | `384` | `250,000` |
| `fuzz_drm_ioctl_validate` | `1,000,000` | `2026` | `8192` | `5` | `94` | `102` | `75.93%` (`164/216`) | **`98.15%`** (`106/108` `uncp_ioctl_validate.h`) | `30.77%` (`4/13`) | `89.6%` (`155/173`) | `0` | `276` | `1,000,000` |

- **Cross-Architecture `qemu-user` Conformance:** Both `aarch64` (`CROSS_AARCH64_PASS`) and `riscv64` (`CROSS_RISCV64_PASS`) returned `rc = 0`, `stderr_tail = []`, `final_contexts = 0`, `final_handles = 0`, `final_bytes = 0`, and bit-exact 20-float `gemm_output` matching `x86_64` ASan.
- **Weak-Memory Caveat:** `qemu-user` validates endianness, alignment, ABI layout, and conformance, but **does not emulate hardware weak-memory store-buffer reordering**. Physical ARM64/RISC-V validation remains **Gates 4–5**.

---

## 5. Host Environment Shift & Docker Image ID Reconciliation

During Stage 2C execution, the host environment transitioned from Ubuntu 24.04 (`Linux 6.8.0-147-generic`, Docker `overlay2` storage driver) to Arch Linux (`Linux 7.3.10-arch1-1`, Docker `overlayfs` / `io.containerd.snapshotter.v1`). `aipliance-uncp-qemu:c1` was rebuilt cleanly in `C9` (for the `qemu/hw/misc/uncp_pci.c` `vsec-version` check) and again in `C10` (for flag-aware `0x0C` device support, preserving `legacy_c9_overlayfs_id`), and [locks/stage2c-inputs.json](../locks/stage2c-inputs.json) pins live `overlayfs` IDs (verified live by `tests/test_c1_qemu_integration.py::test_c1_lockfile_pins_present`) while preserving original `overlay2` config digests under `legacy_overlay2_id`:

| Docker Image Tag | Live Pinned `overlayfs` ID (`locks/stage2c-inputs.json` `"id"`) | Preserved `legacy_c9_overlayfs_id` / `legacy_overlay2_id` |
| :--- | :--- | :--- |
| `aipliance-uncp-qemu:c1` | `sha256:e8d18b612b84e68a09a33dfc723920aad18fa97af75e5d6aab222a1d7a6fdb4b` | `c9`: `sha256:a9a59e428371e57cd17d8863636557a55b776b74c34bc94b456a7471b953024a`; `overlay2`: `sha256:b945ef9ef07bdbeec0599a3f848a2623fcb2de35b247a02c5ff05d1b9d2da1e9` |
| `aipliance-uncp-ggml:c4` | `sha256:681aa5670ae5dd757f39c266caf6049fcdc2d096bcc0b33a980eb0508d6d7c57` | `overlay2`: `sha256:f7bd99033416c9044ad2a9d7932b42fd2f936c789bfa05cb1326cb0c8f3c1c90` |
| `aipliance-uncp-security:c6` | `sha256:3b3c75031b2f941063cc5e5972c1ee79b113f5b75ef814ac1d89d07d627a1ffa` | `overlay2`: `sha256:755075c7b9f9acf94d1aa5c968019d9947bf02933098e2c3c781d52103835120` |

---

## 6. Reproducible Vendor SDK (`C7` Baseline, `C8`, `C9`, & `C10` Final Rebuild)

- **Archived `C7` Baseline (`90dd80b`, [reviews/stage2c-c7/archive/c7_sdk_report_v1_c7.json](../reviews/stage2c-c7/archive/c7_sdk_report_v1_c7.json)):** `212,589` bytes, `65` members, `46` manifest entries, SHA-256 `2a154025ce6838125837d30caed54d0ecb7a5b312aa336cc6608a965beeda49f` (manifest `794c17edfd5ac7e925d596061b02604a5a3e24ee2c3e865dcde125c3c836774a`).
- **`C8` Rebuild (`1048045`):** `226,768` bytes, `66` members, `47` manifest entries, SHA-256 `0ce167bc2e6da27678ba82a26e9ef83f50c644b7b66b6dee6985f0a6d54446cd` (manifest `0891b1166c8b2a3cfd129c0330a879fabbc016aafbefd9fb9808b6992de98d99`; `C8` did not overwrite `c7_sdk_report.json` and recorded the tarball digest in `reviews/stage2c-c8/final_post_snapshot.json`).
- **Archived `C9` Rebuild (`18bd562`, [reviews/stage2c-c7/archive/c7_sdk_report_v2_c9.json](../reviews/stage2c-c7/archive/c7_sdk_report_v2_c9.json)):** `231,483` bytes, `66` members, `47` manifest entries, SHA-256 `1b3f7ec1f728da052b55b628ce0a86bc9784ada909da1786b6e665d391612785` (manifest `db8dcc8c7b9e2777c046a809216396784b650a75a47383674c0fe45dc4d3f6bb`).
- **`C10` Final Rebuild:** Built with hardened `scripts/build_sdk.sh` (`-print0`/`sort -z`/`xargs -0`, `--format=gnu`, atomic `mv`). Exact post-`C10` tarball and manifest SHA-256 digests, member counts, perturbed-env reproducibility checks, and clean-room `sdk/verify_sdk.sh` output are recorded in [reviews/stage2c-c7/c7_sdk_report.json](../reviews/stage2c-c7/c7_sdk_report.json) and bound in [reviews/stage2c-c10/final_decision.json](../reviews/stage2c-c10/final_decision.json) rather than inside this file to avoid a self-referential hash cycle.

---

## 7. Complete Archived Failed & Rejected Rounds (Scientific Record)

No failed, crashed, or rejected run was deleted. All remain preserved under `reviews/`:

| Gate / WP | Artifact Path | Computed Verdict | Override | Summary |
| :---: | :--- | :---: | :---: | :--- |
| `Gate 1` R1 | [reviews/stage2c-gate1/round1_decision.json](../reviews/stage2c-gate1/round1_decision.json) | `REJECT` (`4 CRIT`, `6 MAJ`) | `false` | Tightened C5 fallback allowlist, isolated CPU build, causal-mask & RoPE formulas, external pin strategy. |
| `Gate 1` R2 | [reviews/stage2c-gate1/round2_decision.json](../reviews/stage2c-gate1/round2_decision.json) | `REJECT` (`1 CRIT`, `2 MAJ`) | `false` | Fixed `llama.cpp` YaRN `mscale` (`1 + 0.1 * ln(factor)`) mapping in plan Section 4.1 and AC-C5-1 bounds. |
| `C0` R1 | [reviews/stage2c-c0/round1_decision.json](../reviews/stage2c-c0/round1_decision.json) | `REJECT` (`2 MAJ`) | `false` | Fixed `uncp-v0.3.md` `14 -> 15` struct count, v0.3 driver/QEMU strings, and strict contiguous `scale_params`/`freq_factors` checks. |
| `C1` R1 | [reviews/stage2c-c1/round1_decision.json](../reviews/stage2c-c1/round1_decision.json) | `REJECT` (`1 CRIT`, `3 MAJ`) | `false` | Recorded built image ID and pinned `busybox-static` version in `locks/stage2c-inputs.json`; fixed kernel config verification. |
| `C2` R1 | [reviews/stage2c-c2/round1_decision.json](../reviews/stage2c-c2/round1_decision.json) | `REJECT` (`3 MAJ`) | `false` | Removed `iommu=pt` from `driver_suite`, added translating-domain check, `drm_dev_enter`/`exit`, `dma_fence` signaling fixes. |
| `C2` R2 | [reviews/stage2c-c2/round2_decision.json](../reviews/stage2c-c2/round2_decision.json) | `REJECT` (`3 MAJ`) | `false` | Fixed `err_seq` locking under `q_lock[1]`, uninterruptible `postclose` cleanup, and `C1` serial regex flake. |
| `C2` R3 | [reviews/stage2c-c2/round3_decision.json](../reviews/stage2c-c2/round3_decision.json) | `REJECT` (`1 MAJ`) | `false` | Split `dead` vs `quiesced` IRQ counter (`post_quiesce_irqs=0`) and fixed error-fence replacement on mid-chunk abort. |
| `C2` Logs | `reviews/stage2c-c2/logs/` (`19` logs) | Archived Failures | — | Includes `C2` bring-up logs, `C8` `sgl_chunk_native-20261226T011624Z-b488d705.log` (`errno=12`), and `C10` `surprise_remove-20261226T234402Z-d7fa2b30.log` (pre-`dma_go_pipe` active-DMA confirmation failure prior to pipe-gated DMA start: `did not confirm active in-flight DMA mapping before device_del`). |
| `C3` R2 | [reviews/stage2c-c3/round2_decision.json](../reviews/stage2c-c3/round2_decision.json) | `REJECT` (`4 MAJ`) | `false` | Added `uncp_pool_free()` conservation/overlap/double-free guards, `ic->io_lock` on `stats`, chunk error propagation, `UNCP_STAGING_POOL_BYTES`. |
| `C4` R1 | [reviews/stage2c-c4/round1_decision.json](../reviews/stage2c-c4/round1_decision.json) | `REJECT` (`0 CRIT`, `0 MAJ`) | **`true`** | Deterministic override on `provenance_audit.gaps` (partial op-group re-run & `MUL_MAT` filter disclosure); cleared in R2 `PASS`. |
| `C5` Run | `reviews/stage2c-c5/runs/20261222T144514Z_p1_qa/` | Diagnostic Fail (`max_kl=4.76e-3`) | — | Archived `UNCP_Q8` vs `CPU_Q8` run isolating `ggml-cpu` dynamic `Q8_0` activation quantization (`summary.json`). |
| `C8` R1 | [reviews/stage2c-c8/round1_decision.json](../reviews/stage2c-c8/round1_decision.json) | `REJECT` (`0 CRIT`, `1 MAJ`) | `false` | Corrected `docs/traceability-matrix.md:39` (`40/40` multi-file count -> `4/4; 40/40 across 9-file sweep`) and noted initial `reviews/stage2c-c8/` creation drift. |
| `C9` R2 | [reviews/stage2c-c9/round2_decision.json](../reviews/stage2c-c9/round2_decision.json) | `REJECT` (`0 CRIT`, `1 MAJ`) | `false` | Fresh Final Referee R2 caught Trigger 4 `MUL_MAT` prose contradiction (`type_b=f32` -> `type_b=(f32|f16|bf16)` with `f32=117`, `f16=50`, `bf16=2`, plus `50` upstream CPU-unsupported `f16` skips) in 3 lines across 2 SDK-packaged docs; fixed and SDK rebuilt. |
| `C9` C6 Run 1 | [reviews/stage2c-c6/archive/README.json](../reviews/stage2c-c6/archive/README.json) (`task-1896`) | Intermediate Fail (Fixed) | — | Fixed `fuzz_graph_kv.c` struct member names (`buf_handle`, `inputs`, `outputs`, `uncp_kv_page_table_hdr`) and `-DGGML_BACKEND_DL` without direct `-lggml-uncp` link on `compare_logits.cpp`; resolved in `task-1908` (`overall_pass=True`). |
| `C9` Archives | `reviews/stage2c-{c5,c6,c7}/archive/` | Superseded `v1` Reports | — | Preserved original `C5`/`C6`/`C7` reports prior to `C9` regeneration and SDK rebuild. |
| `Calder` (`c7c3fb9`) | [reviews/stage2c-calder-review.md](../reviews/stage2c-calder-review.md) | Conditional Pass (Hold) | — | Identified `0x0C` transport mismatch, `AC-C5-1` baseline gap, removal synchronization race, NTK/Llama-3 & long-context RoPE gaps, null checks, fuzz reachability, and stale C9 ledger; addressed in `C10`. |
| `C10` Archives | `reviews/stage2c-{c2,c4,c5,c6,c7}/archive/` | Superseded `v2_c9`, `v3_c10_r1`, `v4_c10_r2` & `v5_c10_r3` Reports | — | Original report JSONs are preserved byte-identically alongside `"status": "superseded"` metadata in each `archive/README.json`: `v2_c9` (`C9` reports prior to `C10`), `v3_c10_r1` / `c4_backend_ops_summary_v1_c10_r1.json` (`C10` Pass-1), `v4_c10_r2` / `c4_backend_ops_summary_v2_c10_r2.json` / `c10_surprise_remove_runs_v1_c10_r2.json` (pre-Round-6 provenance regeneration), and `v5_c10_r3` / `c4_backend_ops_summary_v3_c10_r3.json` / `c10_surprise_remove_runs_v2_c10_r3.json` (pre-minor-clearance regeneration). Gate 3 rounds 1–8 are preserved in `reviews/stage2c-c10/round1_*`..`round8_*` (with `round7_*` and `round8_*` `PASS` prior to minor-finding clearance), plus active `round9_*` and `final_*`. |
| `C10` R4 | [reviews/stage2c-c10/round4_decision.json](../reviews/stage2c-c10/round4_decision.json) | `REJECT` (`0 CRIT`, `2 MAJ`, `4 MIN`) | `false` | Fresh Final Acceptance Referee caught stale `docs/traceability-matrix.md:45` (`fuzz_sgl_dma cov=301` vs `1001`) and `2026-12-26T23:57Z` C5 reports predating `2026-12-27` edits/rebuilds; fixed with `scripts/source_provenance.py`, C5 regeneration, doc sync, and SDK rebuild. |
| `C10` R6 | [reviews/stage2c-c10/round6_decision.json](../reviews/stage2c-c10/round6_decision.json) | `REJECT` (`0 CRIT`, `1 MAJ`, `5 MIN`) | `false` | Unanchored Fresh Final Acceptance Referee caught missing `code_tree_sha256` on C2/C4/C6 reports (plus C4/C6 predating `17:09:35Z` runner edits), optional digest skip / missing `scripts/`, `tests/`, `Makefile` in `source_provenance.py`, and snapshot `datasets=[]`; fixed by hardening `source_provenance.py`, adding `run_c10_surprise_remove_runs.py`, regenerating C2/C4/C5/C6/C7, and binding all 4 GGUF datasets + dirty/archive paths in snapshot. |

---

## 8. Backlog Closure Status & Non-Defect Design / Scope Properties

All actionable `C0`–`C8` technical-debt items were closed in `C9`, and all Calder review (`c7c3fb9`) corrective items are **CLOSED in `C10`**. Only genuine non-defect design/scope properties remain:

- **QEMU 8.2.7 `pcie_add_capability()` signature:** Returns `void` and enforces invariants via internal `assert()`; `vsec-version` is strictly validated before device creation (`qemu/hw/misc/uncp_pci.c`).
- **`C2` `surprise_remove` observed iteration:** Historical `C2` baseline (`ab6e08e`) logged `iter=1`; `C10` zero-sleep `drm_syncobj_wait` runs log `enodev_iter=0` across 4/4 runs in [reviews/stage2c-c2/c10_surprise_remove_runs.json](../reviews/stage2c-c2/c10_surprise_remove_runs.json).
- **`C3` zero-alloc-on-free staging pool:** Fixed-slab coalescing pool avoids hot-path `mmap`/`munmap` churn by design.
- **`C4` `MUL_MAT` shape filter:** `test-backend-ops` filters `MUL_MAT` to `type_a=(f32|f16|bf16|q8_0|q4_K|q5_K|q6_K),type_b=(f32|f16|bf16),m=(1|16),n=(1|16|32),k=256,` (`169/169` inside `1426/1426` persisted in `c4_backend_ops_summary.json`: `f32=117`, `f16=50`, `bf16=2`, excluding `50` `type_b=f16` cases reported `'not supported [CPU]'` upstream).
- **`C6` TSan container flag & `qemu-user` scope:** TSan uses `--security-opt seccomp=unconfined` due to ASLR/personality constraints in containers; `qemu-user` does not emulate hardware weak-memory store-buffer reordering.
- **`C0` `qwen3` RoPE mode:** Uses standard unscaled RoPE (`UNCP_ROPE_SCALE_NONE`) matching reference model configuration.

---

## 9. Full 24-File Repository Regression Suite Verification

Executed the full **24-file `tests/` sweep** (`97` tests total, including `test_c0_ac2_hf_golden_vectors_and_rope_mutations` added in `C10` and `test_c5_dequant_q8_0_explicit_little_endian` added in `C9`). Prior `C9` baseline recorded `96/96` (`94/96` initial + `6/6` targeted C5/C7 re-run).

| Suite Group | Test Files | Tests Passed |
| :--- | :--- | :---: |
| Physics, Calibration, `Sim 1`–`6` & Unified Runner (`9` files) | `test_physics_and_calibration.py` (`7`), `test_sim1_inference.py` (`2`), `test_sim2_fabric.py` (`3`), `test_sim3_pcb_si.py` (`3`), `test_sim4_thermal.py` (`4`), `test_sim5_pdn.py` (`2`), `test_sim6_economics.py` (`2`), `test_unified_architectures.py` (`1`), `test_unified_runner.py` (`2`) | **`26/26`** |
| Stage 2B Conformance `Q1`–`Q7` (`7` files) | `test_conformance_foundations.py` (`4`), `test_q2_vertical_slice.py` (`3`), `test_q3_semantics_and_quant.py` (`6`), `test_q4_dynamic_graphs.py` (`7`), `test_q5_model_coverage.py` (`5`), `test_q6_fallback_cost_model.py` (`4`), `test_q7_full_conformance.py` (`5`) | **`34/34`** |
| Stage 2C Integration `C0`–`C7` (`8` files) | `test_c0_rope_scaling_v03.py` (`5`), `test_c1_qemu_integration.py` (`5`), `test_c2_linux_driver.py` (`7`), `test_c3_libuncp_transports.py` (`8`), `test_c4_ggml_backend.py` (`3`), `test_c5_real_model_inference.py` (`4`), `test_c6_hardening.py` (`3`), `test_c7_vendor_sdk.py` (`2`) | **`37/37`** |
| **Total (`24` files)** | **All `tests/test_*.py`** | **`97/97`** |

---

## 10. Mandatory Gates 4–5 Physical Hardware Qualification Boundary

Stage 2C provides software, kernel-driver, virtual-PCIe/QEMU, `ggml-uncp`, real-weight functional parity, sanitizer/fuzzing, `qemu-user`, and reproducible Vendor SDK evidence only. It explicitly **cannot** establish physical silicon qualification. The following remain mandatory in **Gates 4–5**:

1. Physical PCIe Gen5 / CopprLink / USB4 PHY link training, signal integrity, and TLP drain timing.
2. Hardware IOMMU (`VT-d`, `AMD-Vi`, `SMMU`) mapping revocation, IOTLB flush, and PCIe ATS invalidation latency under abrupt surprise removal.
3. Physical Downstream Port Containment (DPC) and USB4 hot-unplug safety without host hang or DMA-into-freed-RAM.
4. Real silicon memory-ordering verification on physical `x86_64`, `aarch64`, and `riscv64` hosts (`qemu-user` does not emulate hardware weak-memory store-buffer reordering).
5. Physical inference throughput (`tok/s`), thermal envelope, acoustic margin, and PDN transient droop (`measured_tok_s` remains `null` across all Stage 2C reports).

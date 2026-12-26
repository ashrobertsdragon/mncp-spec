# Stage 2C Software Ecosystem Integration — Verification Report (UNCP v0.3)

**Specification:** [uncp-v0.3.md](../uncp-v0.3.md) (`UNCP_SPEC_VERSION_0_3 = 0x00000300U`, `UNCP_VSEC_REV = 0x3U`)  
**Archived Baseline:** [uncp-v0.2.md](../uncp-v0.2.md) (Stage 2B `Q0`–`Q8`, commit `fb31cdc`)  
**Plan & Acceptance Criteria:** [docs/stage2c-plan.md](stage2c-plan.md) (Rev 3.1, locked `449b809`, aligned `22377ba`, external enforcer path generalized in `C9`)  
**Traceability:** [docs/traceability-matrix.md](traceability-matrix.md) | [docs/vendor-implementation-guide.md](vendor-implementation-guide.md) | [docs/model-graph-audit.md](model-graph-audit.md)  
**External Dependency Lockfile:** [locks/stage2c-inputs.json](../locks/stage2c-inputs.json)

---

## 1. Executive Summary & Commit / Gate Ledger

Stage 2C (`C0`–`C9`) delivered the complete software, kernel-driver, virtual-PCIe/QEMU, transport-independent `libuncp`, zero-patch `ggml-uncp`, real-weight LLM functional parity, sanitizer/fuzzing/`qemu-user` portability, reproducible Vendor SDK, and `C9` technical-debt zeroing stack for **UNCP v0.3**. Every completed Gate 3 work package (`C0`–`C8`) passed deterministic Hostile Scientific Review (`gate_enforcer.py`) followed by a brand-new Fresh Final Acceptance Referee (`0 CRITICAL`, `0 MAJOR`, `0 DEFERRED`, `gaps: []`); `Gate 1` carried `1 DEFERRED` obligation (`locks/stage2c-inputs.json -> gate2`), satisfied during `C1`–`C5`.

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
| **`C9`** | `AC-C9-1` | *This commit* | Bound in [reviews/stage2c-c9/final_decision.json](../reviews/stage2c-c9/final_decision.json) | Pending Gate 3 | — | Technical-debt zeroing, expanded ASan/fuzz/SDK gates, live regenerated reports, `96/96` verified |

---

## 2. Work-Package Verification Summary (`C0`–`C9`)

- **`C0` (`cc3f682`) — UNCP v0.3 & Parameterized RoPE Scaling:** Protocol version bumped to `0x00000300U` (`UNCP_VSEC_REV = 0x3U`) while unchanged sub-structs retain `0x0002U`. Verified `15/15` ABI structs (`174` offsets via `verify_c11_abi_with_gcc()`), including 32-byte graph-only `struct uncp_rope_scale_params` (`magic = 0x52504355U`, `UNCP_ROPE_FLAG_SCALED = (1U << 3)`). All 6 FP64 modes pass §6.3.2 tolerances across 5 scalar float dtypes, `0x24 OP_ROPE` advertises `op_feature_flags == 0xFFU`, `k == 0` in-place aliasing holds, flagship model coverage is `100.0%`, `10/10` mutation kill sites fire, and v0.2 peers are rejected.
- **`C1` (`c159b6c`) — QEMU 8.2.7 + Linux 6.8.12 Guest Integration:** Reproducible Docker image `aipliance-uncp-qemu:c1` (`--memory=4g --cpus=2`, QEMU `-smp 2 -m 1024`) with all 21 required kernel symbols built `=y`. Verified Class `0x120000` (`1d0f:0200`), 24B VSEC v0.3, `/dev/accel/accel0` creation under `intel-iommu`, hot-plug rejection without IOMMU (`error -1`), v0.2 peer rejection (`DRIVER_BOUND=no`), and clean QMP `device_del` (`ACCEL0_REMOVED`).
- **`C2` (`ab6e08e`) — Production Linux 6.8 `DRIVER_COMPUTE_ACCEL` Driver:** Built cleanly with `-Wall -Wextra -Werror`. Verified translating IOMMU enforcement, `>= 16 MB` non-contiguous SGL chunking/coalescing with mid-chunk abort and zero leaked mappings, GEM BO `mmap`, `CTX` isolation, `SUBMIT` + MSI-X + `drm_syncobj`, monotonic `dma_fence` timelines, `QUERY_OP_CAPS`, v0.2 `-ENODEV` rejection, 100-cycle seeded (`2026`) randomized-phase `SIGKILL` zero-leak stress, and mid-flight QMP `device_del` surprise removal (`post_quiesce_irqs=0`, `drained_irqs=0`, `leaked_dma=0`).
- **`C3` (`436953f`) — Transport-Independent `libuncp`:** Cleanly decoupled facade (`runtime/libuncp.c`) from `ipc://` and `drm:///dev/accel/accel0` transports. Verified `--ram-mb` scaling (`64`, `512`, `1024` MB; rejects `0`/`1025`), zero-alloc-on-free coalescing `4 MB` DMA staging pool (`UNCP_STAGING_POOL_BYTES` in `[256 KB, 64 MB]`, verified with `1 MB` override on bare `/dev/accel/accel0` in `C9`), `ic->io_lock` serialization with `EINTR` retries, and exact dual-transport `ipc://` vs `/dev/accel/accel0` parity.
- **`C4` (`ed3bcdf`) — Zero-Patch `ggml-uncp` Dynamic Backend:** Out-of-tree `libggml-uncp.so` (`GGML_BACKEND_DL_IMPL`, `GGML_BACKEND_API_VERSION = 3`) against pinned unmodified `llama.cpp` (`cbaade73f34790b5c1df0127cb878bc1bc81e974`). Verified `1426/1426` upstream `test-backend-ops` tests across `15/15` advertised op groups (persisted in [reviews/stage2c-c4/c4_backend_ops_summary.json](../reviews/stage2c-c4/c4_backend_ops_summary.json); `MUL_MAT` filtered to `type_a=(f32|f16|bf16|q8_0|q4_K|q5_K|q6_K),type_b=(f32|f16|bf16),m=(1|16),n=(1|16|32),k=256,`, `169/169`: `f32=117`, `f16=50`, `bf16=2`, with `50` `type_b=f16` cases skipped upstream as `'not supported [CPU]'`) and `8/8` scaled RoPE cases (`max_abs_diff <= 2.235e-5` vs `tol = 5e-5`).
- **`C5` (`e4680cf`) — Real LLM Functional Parity (`SmolLM2-135M-Instruct-Q8_0.gguf`):** Verified against isolated `-DGGML_BACKEND_DL=OFF` `CPU_F32` reference build (`dequant_gguf_f32.py`). Live `C9`-regenerated 30-layer 5×32=160-token IPC suite and 2-layer QEMU `/dev/accel/accel0` run detailed in Section 3.
- **`C6` (`01ad89c`) — Security & Portability Hardening:** Expanded in `C9` with `Q2`–`Q7`+`C0` pytest under Clang ASan/UBSan/LSan, 2-layer `C5` under `-shared-libasan` `compare_logits_uncp` + `libggml-uncp.so`, fixed `fuzz_graph_kv.c` CRC32C body offset + structured DAG/KV/RoPE harness (`cov 38 -> 1734`), and structured `fuzz_sgl_dma.c` multi-segment/`NEXT_SEG` harness (`cov 267 -> 292`), detailed in Section 4.
- **`C7` (`90dd80b`) — Reproducible Vendor SDK:** Hardened in `C9` (`scripts/build_sdk.sh` `-print0`/`xargs -0`/`--format=gnu`/atomic `mv`, `sdk/verify_sdk.sh` exact manifest bijection + all 5 `fuzz/*.c` compiles + `py_compile conformance/*.py` + `devd.log` dump on timeout, read-only `tests/test_c7_vendor_sdk.py` with perturbed-env, gzip/tar metadata, all-file path scan, extra-file & tamper negative checks), detailed in Section 6.
- **`C8` (`1048045`) — Consolidation & Regression Fixes:** Fixed `Makefile` Linux `6.8.12` container fallback, `test_c2_linux_driver.py` cleanup, `test_q7_full_conformance.py` C2 teardown assertions, and `tests/guest/test_uncp_driver.c` `sgl_chunk_native` (`416 MB` single-page fragmentation, `watermark_boost_factor=0`, `48 MB` drain BO), passing `95/95` in `252.56s`.
- **`C9` (*This commit*) — Complete `C0`–`C8` Technical-Debt Zeroing:** Resolved every actionable minor item from `C0`–`C8`:
  - **Device (`device/`):** Added `SIGTERM`/`SIGINT` clean shutdown (`sigaction`, `sa_flags = 0`, `return 0`) in `uncp_dev_ipc.c`; updated stale `UNCP v0.2` Doxygen headers to `v0.3` in `uncp_pci_dev.c` and `uncp_graph.c`; disallowed `strides[0] == 0U` on `scale_params` and `freq_factors` in `uncp_graph.c` (with negative tests in `test_c0_rope_scaling_v03.py`); replaced aligned `float *` casts with alignment-agnostic `memcpy` helpers `load_f32_bytes`/`store_f32_bytes` and guarded `bias_buf` access behind `has_bias` in `uncp_ops.c`.
  - **Kernel Driver (`driver/linux/uncp_accel.c`):** Added `out_syncobj_attached` out-parameter to `uncp_submit_wait_mode`/`uncp_submit_wait` so it is set `true` only after `drm_syncobj_replace_fence()`; rolled back hardware context (`UNCP_OP_ADMIN_DESTROY_CTX`), zeroed `args->ctx_id`, and returned `-ENOSPC` if either tracking table slot is full in `uncp_ioctl_ctx_create()`.
  - **QEMU (`qemu/hw/misc/uncp_pci.c`):** Strictly rejects any `vsec-version` other than `UNCP_SPEC_VERSION_0_2` (`0x00000200U`) or `UNCP_SPEC_VERSION_0_3` (`0x00000300U`). Note: QEMU 8.2.7 `pcie_add_capability()` has return type `void` and enforces invariants via internal `assert()`, so checking a return value is not possible without modifying upstream QEMU.
  - **Runtime (`runtime/`):** Added `dev->ops == NULL || dev->ops->submit_io == NULL` checks to all 11 `submit_io` wrappers and `uncp_set_host_err_res(out_res, -EINVAL)` on every `-EINVAL` early return in `libuncp.c`; restricted `uncp_staging_pool_bytes_from_env()` to ASCII digits `'0'..'9'` in `uncp_transport.h`; looped `sendmsg()` until full request transfer (clearing `msg_control`/`msg_controllen` after `sent > 0`) in `uncp_transport_ipc.c`.
  - **GGML (`backends/ggml-uncp/ggml-uncp.cpp`):** Guarded `yarn_corr_dim()` computation behind `if (plan.ext_factor != 0.0f)` and replaced silent return with `GGML_ABORT("ggml-uncp: memset_tensor invalid handle")` in `uncp_buf_memset_tensor()`.
  - **Eval, Hardening, Tests & SDK:** Updated `dequant_gguf_f32.py` (`np.dtype("<f2")`, plus unit test), `run_model_parity.py` (`validate_no_compute_fallback()` on causal/diagnostic/mutation meta JSONs), `run_qemu_c5.py` (`cpu_f32_vs_qemu_q8`), `run_qemu_c1.py` (`find_p.wait()` exit check), `test_c1_qemu_integration.py` (UUID log suffix + live `docker image inspect` ID verification), `tests/guest/test_c3_parity.c` (`res.sct`/`res.sc` + `uncp_query_pool_stats`/`uncp_mem_free` rc checks), `run_qemu_c3.py` & `test_c3_libuncp_transports.py` (bare `/dev/accel/accel0` + `UNCP_STAGING_POOL_BYTES=1048576`), `test_c4_ggml_backend.py` (`UNCP_WRITE_C4_SUMMARY=1`), `test_c5_real_model_inference.py` (`UNCP_FORCE_LIVE_C5=1`, lockfile SHA-256 check, causal/mutation/diagnostic `fallback_errors == []`), `test_q{2,3,4,5,7}_*.py` & `test_c0_rope_scaling_v03.py` (`UNCP_DEVD_BIN`/`_stop_devd`/`UNCP_DEVD_ASSERT_ZERO_RC=1`), `run_c6_hardening.py` & `test_c6_hardening.py` (`UNCP_FORCE_LIVE_C6=1`, non-empty disk-matched corpus counts, `Q2`–`Q7`+`C0` and 2-layer `C5` ASan/LSan), `docs/stage2c-plan.md` (Rev 3.1, `$HOME` path), `scripts/build_sdk.sh`, `sdk/verify_sdk.sh`, and `tests/test_c7_vendor_sdk.py`.

---

## 3. Real-Model Inference & §7.4.1 Runtime Reporting (`C5`, Regenerated in `C9`)

Source artifacts: [reviews/stage2c-c5/c5_parity_report.json](../reviews/stage2c-c5/c5_parity_report.json) and [reviews/stage2c-c5/c5_qemu_2layer_report.json](../reviews/stage2c-c5/c5_qemu_2layer_report.json) (prior `C5` `e4680cf` reports preserved in [reviews/stage2c-c5/archive/](../reviews/stage2c-c5/archive/)).

### 3.1 Seven-Dimension §7.4.1 Reporting Table (`ipc://`, 30-Layer `SmolLM2-135M-Instruct-Q8_0.gguf`)

| Dimension | Field | Value | Provenance |
| :--- | :--- | :---: | :---: |
| 1. Functional Compatibility | `functional_compat` | `true` | `measured` |
| 2. Native Op Coverage | `native_op_coverage_pct` | `100.0%` | `measured` |
| 3. Host Fallback Cuts / Pct | `host_fallback_cuts_per_token` / `host_fallback_op_pct` | `0.0` / `0.0%` | `measured` |
| 4. Directional Host Transfers | `d2h_mb_per_token` / `h2d_mb_per_token` / `total_xfer_mb_per_token` | `0.416101` / `32.965929` / `33.38203` MB/tok | `measured` |
| 5. Native Performance Retention | `native_performance_retention` | `null` | `assumed` (Gates 4–5) |
| 6. Host CPU-Relative Speedup | `host_cpu_relative_speedup` | `null` | `assumed` (Gates 4–5) |
| 7. Predicted vs. Measured Throughput | `predicted_tok_s` / `measured_tok_s` | `null` / `null` | `assumed` / hardware-only |
| **Tier Classification** | `summary_tier` | `FUNCTIONAL_COMPATIBILITY` | Emit `UNCP_EXEC_COMPAT_DEGRADED` |

- **Model SHA-256:** `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83` (`211 Q8_0 + 61 F32 = 272/272` native tensors; Apache-2.0; cross-checked against `locks/stage2c-inputs.json`).
- **Isolated `CPU_F32` Ref SHA-256:** `13e1857976aba5f63435c0a068d1efa54d1f5c448409af66711a04767a70ba5c` (losslessly dequantized `Q8_0 -> F32` via explicit little-endian `<f2`, built with `-DGGML_BACKEND_DL=OFF`).

### 3.2 Aggregate & Per-Prompt 5×32 = 160-Token IPC Logit Parity

| Prompt | Prompt Toks | Gen Toks | CPU `s` | UNCP `s` | Top-1 | Min Cosine | Mean Cosine | Mean KL | Max KL | Max Abs Diff | Compute FB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `p1_qa` | `16` | `32` | `0.850595` | `71.858493` | `32/32` | `0.9999999493293802` | `0.9999999851367172` | `9.318919685009691e-08` | `1.2933919319269664e-06` | `0.007584095001220703` | `0` |
| `p2_arith` | `38` | `32` | `0.876909` | `75.083546` | `32/32` | `0.9999994702305675` | `0.9999999453800321` | `1.1295596909035408e-07` | `9.618704670044424e-07` | `0.010555744171142578` | `0` |
| `p3_code` | `46` | `32` | `0.869896` | `76.616652` | `32/32` | `0.9999992678206379` | `0.9999999421684271` | `2.413582449770485e-07` | `4.0248513815323305e-06` | `0.019081592559814453` | `0` |
| `p4_chat` | `84` | `32` | `0.922265` | `82.225789` | `32/32` | `0.9999997942308175` | `0.9999999554180976` | `1.5092179644173529e-07` | `5.077201062275098e-07` | `0.011532306671142578` | `0` |
| `p5_recall` | `489` | `32` | `1.756968` | `238.157287` | `32/32` | `0.9999992685983823` | `0.9999999241785849` | `2.8210472454060846e-07` | `4.356378198857929e-06` | `0.01874828338623047` | `0` |
| **Aggregate** | — | **`160`** | — | — | **`160/160`** (`1.0`) | **`0.9999992678206379`** (`>=0.9999`) | **`0.9999999504563718`** (`>=0.99995`) | **`1.7610598637996866e-07`** (`<=1e-4`) | **`4.356378198857929e-06`** (`<=5e-4`) | **`0.019081592559814453`** | **`0`** |

- **Causal-Mask Test:** `prompt_len = 16`, `pos_t = 8`, `max_abs_diff = 0.0` (threshold `atol <= 1e-5`, `fallback_errors = []`, `pass = true`).
- **Kernel-Mutation Kill Test:** `mutate_rope_scale = 0.5` -> `min_cosine = 0.956125062565856`, `mean_kl = 0.03838837401131053`, `max_kl = 0.11614104739227492`, `max_abs_diff = 9.645342826843262`, `fallback_errors = []`, `killed = true`.
- **Scaled-RoPE Backend Test:** `8/8` cases passed `C4_ROPE_AND_CAPS_PASS` (`max_abs_diff <= 0.00002235` vs `tol = 0.00005000`).
- **QEMU `/dev/accel/accel0` 2-Layer Real-Weight Parity (`ram_bytes = 134217728`):** Model SHA-256 `b3ccaf35b4d0685acfcbbbd4cc01bdd7625b5661cfef9eb0e305cb9a92fce984`, `CPU_F32` ref `970ceebe3c456ffc4017f2ca706c07a4044d1305baca49f832db3b129a9b9937`, `n_prompt_tokens = 16`, `n_gen_tokens = 4`, `cpu_f32_elapsed_s = 0.030626`, `qemu_uncp_elapsed_s = 1.397209`, `top1_matches = 4/4`, `min_cosine = 0.9999999999916125`, `mean_cosine = 0.9999999999974656`, `mean_kl = 9.371789851287817e-11`, `max_kl = 1.8856155225940395e-10`, `max_abs_diff = 0.0002918243408203125`, `cpu_compute_fallback_ops = 0`, `host_fallback_cuts = 0`, `fallback_errors = []`, `q8_activation_quant_diagnostic.cpu_f32_vs_qemu_q8` populated, `measured_tok_s = null`.
- **`Q8_0` Activation-Quantization Diagnostic (`p1_qa`, `n_gen = 4`, `fallback_errors = []`):** `cpu_f32_vs_cpu_q8` (`min_cosine = 0.9989699593065053`, `max_kl = 0.0050463101205149566`, `max_abs_diff = 0.972783088684082`) and `cpu_q8_vs_uncp_q8` (`min_cosine = 0.9989748564182352`, `max_kl = 0.004763713156470423`, `max_abs_diff = 0.9715099334716797`), whereas `cpu_f32_vs_uncp_q8` agrees to `min_cosine = 0.9999999717813112`, `max_kl = 5.6151226782293356e-08`, `max_abs_diff = 0.006127357482910156`.

---

## 4. Security, Fuzzing & Cross-Architecture Hardening (`C6`, Regenerated in `C9`)

Source artifact: [reviews/stage2c-c6/c6_hardening_report.json](../reviews/stage2c-c6/c6_hardening_report.json) (prior `C6` `01ad89c` report and intermediate `C9` run note preserved in [reviews/stage2c-c6/archive/](../reviews/stage2c-c6/archive/)).

- **Sanitizers (`overall_pass = true`):**
  - `asan_ubsan_lsan`: `pass = true`, `returncode = 0`, `stderr_tail = []` (`SIGTERM` clean exit `0` under `detect_leaks=1` on `uncp-devd`, `uncp_vertical_slice`, `test_c3_pool_and_concurrency`, `final_contexts=0`, `final_handles=0`, `final_bytes=0`).
  - `q1_conformance_over_asan_devd`: `pass = true`, `error = ""`.
  - `q2_to_q7_c0_asan_pytest`: `pass = true`, `returncode = 0` (`29 passed, 1 deselected in 1.34s`, `UNCP_DEVD_ASSERT_ZERO_RC=1`, `detect_leaks=1`, excluding `test_q2_linux_6_8_kernel_driver_compiles`).
  - `ggml_uncp_asan_ubsan`: `pass = true`, `detect_leaks = true` (`-shared-libasan`, `C4_ROPE_AND_CAPS_PASS`).
  - `c5_2layer_ggml_asan_ubsan`: `pass = true`, `detect_leaks = true`, `uncp_compute_ops = 192`, `cpu_compute_fallback_ops = 0`, `host_fallback_cuts = 0` (`compare_logits_uncp` built with `-DGGML_BACKEND_DL -shared-libasan`, loading `libggml-uncp.so` via `ggml_backend_load` against ASan `uncp-devd --ram-mb 256`).
  - `tsan`: `pass = true`, `returncode = 0`, `stderr_tail = []` (`--security-opt seccomp=unconfined`, `C3_POOL_CONC_PASS`, `TSAN_PASS`).

| `libFuzzer` Target | Execs | Seed | `max_len` | `timeout_s` | Final Cov | Corpus Files | Crashes | Peak RSS (MB) | Exec/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fuzz_bar0_sqe` | `1,000,000` | `2026` | `8192` | `5` | `341` | `583` | `0` | `429` | `13,513` |
| `fuzz_sgl_dma` | `1,000,000` | `2026` | `8192` | `5` | `292` | `13` | `0` | `155` | `43,478` |
| `fuzz_graph_kv` | `1,000,000` | `2026` | `8192` | `5` | **`1,734`** | `141` | `0` | `492` | `40,000` |
| `fuzz_rope_scale` | `1,000,000` | `2026` | `8192` | `5` | `332` | `915` | `0` | `374` | `250,000` |
| `fuzz_drm_ioctl_validate` | `1,000,000` | `2026` | `8192` | `5` | `94` | `101` | `0` | `274` | `1,000,000` |

- **Cross-Architecture `qemu-user` Conformance:** Both `aarch64` (`CROSS_AARCH64_PASS`) and `riscv64` (`CROSS_RISCV64_PASS`) returned `rc = 0`, `stderr_tail = []`, `final_contexts = 0`, `final_handles = 0`, `final_bytes = 0`, and bit-exact 20-float `gemm_output` matching `x86_64` ASan.
- **Weak-Memory Caveat:** `qemu-user` validates endianness, alignment, ABI layout, and conformance, but **does not emulate hardware weak-memory store-buffer reordering**. Physical ARM64/RISC-V validation remains **Gates 4–5**.

---

## 5. Host Environment Shift & Docker Image ID Reconciliation

During Stage 2C execution, the host environment transitioned from Ubuntu 24.04 (`Linux 6.8.0-147-generic`, Docker `overlay2` storage driver) to Arch Linux (`Linux 7.3.10-arch1-1`, Docker `overlayfs` / `io.containerd.snapshotter.v1`). In `C9`, `aipliance-uncp-qemu:c1` was rebuilt cleanly to include the `qemu/hw/misc/uncp_pci.c` `vsec-version` check, and [locks/stage2c-inputs.json](../locks/stage2c-inputs.json) was updated to pin live `overlayfs` IDs (verified live by `tests/test_c1_qemu_integration.py::test_c1_lockfile_pins_present`) while preserving original `overlay2` config digests under `legacy_overlay2_id`:

| Docker Image Tag | Live Pinned `overlayfs` ID (`locks/stage2c-inputs.json` `"id"`) | Preserved `legacy_overlay2_id` |
| :--- | :--- | :--- |
| `aipliance-uncp-qemu:c1` | `sha256:a9a59e428371e57cd17d8863636557a55b776b74c34bc94b456a7471b953024a` | `sha256:b945ef9ef07bdbeec0599a3f848a2623fcb2de35b247a02c5ff05d1b9d2da1e9` |
| `aipliance-uncp-ggml:c4` | `sha256:681aa5670ae5dd757f39c266caf6049fcdc2d096bcc0b33a980eb0508d6d7c57` | `sha256:f7bd99033416c9044ad2a9d7932b42fd2f936c789bfa05cb1326cb0c8f3c1c90` |
| `aipliance-uncp-security:c6` | `sha256:3b3c75031b2f941063cc5e5972c1ee79b113f5b75ef814ac1d89d07d627a1ffa` | `sha256:755075c7b9f9acf94d1aa5c968019d9947bf02933098e2c3c781d52103835120` |

---

## 6. Reproducible Vendor SDK (`C7` Baseline, `C8`, & `C9` Final Rebuild)

- **Archived `C7` Baseline (`90dd80b`, [reviews/stage2c-c7/archive/c7_sdk_report_v1_c7.json](../reviews/stage2c-c7/archive/c7_sdk_report_v1_c7.json)):** `212,589` bytes, `65` members, `46` manifest entries, SHA-256 `2a154025ce6838125837d30caed54d0ecb7a5b312aa336cc6608a965beeda49f`.
- **`C8` Rebuild (`1048045`):** `226,768` bytes, `66` members, `47` manifest entries, SHA-256 `0ce167bc2e6da27678ba82a26e9ef83f50c644b7b66b6dee6985f0a6d54446cd` (manifest `0891b1166c8b2a3cfd129c0330a879fabbc016aafbefd9fb9808b6992de98d99`).
- **`C9` Final Rebuild:** Built with hardened `scripts/build_sdk.sh` (`-print0`/`sort -z`/`xargs -0`, `--format=gnu`, atomic `mv`). Exact post-`C9` tarball and manifest SHA-256 digests, member counts, perturbed-env reproducibility checks, and clean-room `sdk/verify_sdk.sh` output are recorded in [reviews/stage2c-c7/c7_sdk_report.json](../reviews/stage2c-c7/c7_sdk_report.json) and bound in [reviews/stage2c-c9/final_decision.json](../reviews/stage2c-c9/final_decision.json) rather than inside this file to avoid a self-referential hash cycle.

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
| `C2` Logs | `reviews/stage2c-c2/logs/` (`18` logs) | Archived Failures | — | Includes `C2` bring-up logs and `C8` `sgl_chunk_native-20261226T011624Z-b488d705.log` (`errno=12`). |
| `C3` R2 | [reviews/stage2c-c3/round2_decision.json](../reviews/stage2c-c3/round2_decision.json) | `REJECT` (`4 MAJ`) | `false` | Added `uncp_pool_free()` conservation/overlap/double-free guards, `ic->io_lock` on `stats`, chunk error propagation, `UNCP_STAGING_POOL_BYTES`. |
| `C4` R1 | [reviews/stage2c-c4/round1_decision.json](../reviews/stage2c-c4/round1_decision.json) | `REJECT` (`0 CRIT`, `0 MAJ`) | **`true`** | Deterministic override on `provenance_audit.gaps` (partial op-group re-run & `MUL_MAT` filter disclosure); cleared in R2 `PASS`. |
| `C5` Run | `reviews/stage2c-c5/runs/20261222T144514Z_p1_qa/` | Diagnostic Fail (`max_kl=4.76e-3`) | — | Archived `UNCP_Q8` vs `CPU_Q8` run isolating `ggml-cpu` dynamic `Q8_0` activation quantization (`summary.json`). |
| `C8` R1 | [reviews/stage2c-c8/round1_decision.json](../reviews/stage2c-c8/round1_decision.json) | `REJECT` (`0 CRIT`, `1 MAJ`) | `false` | Corrected `docs/traceability-matrix.md:39` (`40/40` multi-file count -> `4/4; 40/40 across 9-file sweep`) and noted initial `reviews/stage2c-c8/` creation drift. |
| `C9` R2 | [reviews/stage2c-c9/round2_decision.json](../reviews/stage2c-c9/round2_decision.json) | `REJECT` (`0 CRIT`, `1 MAJ`) | `false` | Fresh Final Referee R2 caught Trigger 4 `MUL_MAT` prose contradiction (`type_b=f32` -> `type_b=(f32|f16|bf16)` with `f32=117`, `f16=50`, `bf16=2`, plus `50` upstream CPU-unsupported `f16` skips) in 3 lines across 2 SDK-packaged docs; fixed and SDK rebuilt. |
| `C9` C6 Run 1 | [reviews/stage2c-c6/archive/README.json](../reviews/stage2c-c6/archive/README.json) (`task-1896`) | Intermediate Fail (Fixed) | — | Fixed `fuzz_graph_kv.c` struct member names (`buf_handle`, `inputs`, `outputs`, `uncp_kv_page_table_hdr`) and `-DGGML_BACKEND_DL` without direct `-lggml-uncp` link on `compare_logits.cpp`; resolved in `task-1908` (`overall_pass=True`). |
| `C9` Archives | `reviews/stage2c-{c5,c6,c7}/archive/` | Superseded `v1` Reports | — | Preserved original `C5`/`C6`/`C7` reports prior to `C9` regeneration and SDK rebuild. |

---

## 8. Backlog Closure Status & Non-Defect Design / Scope Properties

All actionable `C0`–`C8` technical-debt items logged in prior Final Acceptance audits are **CLOSED in `C9`**. Only genuine non-defect design/scope properties remain:

- **QEMU 8.2.7 `pcie_add_capability()` signature:** Returns `void` and enforces invariants via internal `assert()`; `vsec-version` is strictly validated before device creation (`qemu/hw/misc/uncp_pci.c`).
- **`C2` `surprise_remove` observed iteration:** Single-run diagnostic logs `iter=1` by design once mid-flight removal triggers cleanly.
- **`C3` zero-alloc-on-free staging pool:** Fixed-slab coalescing pool avoids hot-path `mmap`/`munmap` churn by design.
- **`C4` `MUL_MAT` shape filter:** `test-backend-ops` filters `MUL_MAT` to `type_a=(f32|f16|bf16|q8_0|q4_K|q5_K|q6_K),type_b=(f32|f16|bf16),m=(1|16),n=(1|16|32),k=256,` (`169/169` inside `1426/1426` persisted in `c4_backend_ops_summary.json`: `f32=117`, `f16=50`, `bf16=2`, excluding `50` `type_b=f16` cases reported `'not supported [CPU]'` upstream).
- **`C6` TSan container flag & `qemu-user` scope:** TSan uses `--security-opt seccomp=unconfined` due to ASLR/personality constraints in containers; `qemu-user` does not emulate hardware weak-memory store-buffer reordering.
- **`C0` `qwen3` RoPE mode:** Uses standard unscaled RoPE (`UNCP_ROPE_SCALE_NONE`) matching reference model configuration.

---

## 9. Full 24-File Repository Regression Suite Verification

Executed the full **24-file `tests/test_*.py` sweep** (`96` tests total, including the new `test_c5_dequant_q8_0_explicit_little_endian` unit test):
- Initial sweep: `94 passed, 2 failed in 251.05s (0:04:11)` — both failures were 1-line test-script assertions introduced in `C9`:
  1. `tests/test_c5_real_model_inference.py:119` (`report["model_sha256"]` -> `report["context"]["model_sha256"]`).
  2. `tests/test_c7_vendor_sdk.py:110` (`gzip.GzipFile(fileobj=tar_a.open("rb"))` inherits `fileobj.name` in Python's `gzip` module even when `FNAME` flag `0x08` is `0`; switched to `io.BytesIO(raw_gz)`).
- Targeted re-run of `tests/test_c5_real_model_inference.py` and `tests/test_c7_vendor_sdk.py`: **`6 passed in 4.38s`**, bringing verified total across all 24 files to **`96/96`**. (Post-doc `tests/test_c7_vendor_sdk.py` re-run after final SDK rebuild also passes read-only.)

| Suite Group | Test Files | Tests Passed |
| :--- | :--- | :---: |
| Physics, Calibration, `Sim 1`–`6` & Unified Runner (`9` files) | `test_physics_and_calibration.py` (`7`), `test_sim1_inference.py` (`2`), `test_sim2_fabric.py` (`3`), `test_sim3_pcb_si.py` (`3`), `test_sim4_thermal.py` (`4`), `test_sim5_pdn.py` (`2`), `test_sim6_economics.py` (`2`), `test_unified_architectures.py` (`1`), `test_unified_runner.py` (`2`) | **`26/26`** |
| Stage 2B Conformance `Q1`–`Q7` (`7` files) | `test_conformance_foundations.py` (`4`), `test_q2_vertical_slice.py` (`3`), `test_q3_semantics_and_quant.py` (`6`), `test_q4_dynamic_graphs.py` (`7`), `test_q5_model_coverage.py` (`5`), `test_q6_fallback_cost_model.py` (`4`), `test_q7_full_conformance.py` (`5`) | **`34/34`** |
| Stage 2C Integration `C0`–`C7` (`8` files) | `test_c0_rope_scaling_v03.py` (`4`), `test_c1_qemu_integration.py` (`5`), `test_c2_linux_driver.py` (`7`), `test_c3_libuncp_transports.py` (`8`), `test_c4_ggml_backend.py` (`3`), `test_c5_real_model_inference.py` (`4`), `test_c6_hardening.py` (`3`), `test_c7_vendor_sdk.py` (`2`) | **`36/36`** |
| **Total (`24` files)** | **All `tests/test_*.py`** | **`96/96`** |

---

## 10. Mandatory Gates 4–5 Physical Hardware Qualification Boundary

Stage 2C provides software, kernel-driver, virtual-PCIe/QEMU, `ggml-uncp`, real-weight functional parity, sanitizer/fuzzing, `qemu-user`, and reproducible Vendor SDK evidence only. It explicitly **cannot** establish physical silicon qualification. The following remain mandatory in **Gates 4–5**:

1. Physical PCIe Gen5 / CopprLink / USB4 PHY link training, signal integrity, and TLP drain timing.
2. Hardware IOMMU (`VT-d`, `AMD-Vi`, `SMMU`) mapping revocation, IOTLB flush, and PCIe ATS invalidation latency under abrupt surprise removal.
3. Physical Downstream Port Containment (DPC) and USB4 hot-unplug safety without host hang or DMA-into-freed-RAM.
4. Real silicon memory-ordering verification on physical `x86_64`, `aarch64`, and `riscv64` hosts (`qemu-user` does not emulate hardware weak-memory store-buffer reordering).
5. Physical inference throughput (`tok/s`), thermal envelope, acoustic margin, and PDN transient droop (`measured_tok_s` remains `null` across all Stage 2C reports).

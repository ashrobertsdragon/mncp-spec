# Stage 2C Software Ecosystem Integration — Verification Report (UNCP v0.3)

**Specification:** [uncp-v0.3.md](../uncp-v0.3.md) (`UNCP_SPEC_VERSION_0_3 = 0x00000300U`, `UNCP_VSEC_REV = 0x3U`)  
**Archived Baseline:** [uncp-v0.2.md](../uncp-v0.2.md) (Stage 2B `Q0`–`Q8`, commit `fb31cdc`)  
**Plan & Acceptance Criteria:** [docs/stage2c-plan.md](stage2c-plan.md) (Rev 3, locked `449b809`, aligned `22377ba`)  
**Traceability:** [docs/traceability-matrix.md](traceability-matrix.md) | [docs/vendor-implementation-guide.md](vendor-implementation-guide.md) | [docs/model-graph-audit.md](model-graph-audit.md)  
**External Dependency Lockfile:** [locks/stage2c-inputs.json](../locks/stage2c-inputs.json)

---

## 1. Executive Summary & Commit / Gate Ledger

Stage 2C (`C0`–`C8`) delivered the complete software, kernel-driver, virtual-PCIe/QEMU, transport-independent `libuncp`, zero-patch `ggml-uncp`, real-weight LLM functional parity, sanitizer/fuzzing/`qemu-user` portability, and reproducible Vendor SDK stack for **UNCP v0.3**. Every Gate 3 work package (`C0`–`C7`) passed deterministic Hostile Scientific Review (`gate_enforcer.py`) followed by a brand-new Fresh Final Acceptance Referee (`0 CRITICAL`, `0 MAJOR`, `0 DEFERRED`, `gaps: []`); `Gate 1` carried `1 DEFERRED` obligation (`locks/stage2c-inputs.json -> gate2`), satisfied during `C1`–`C5`.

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
| **`C8`** | `AC-C8-1` | *This commit* | Bound in [reviews/stage2c-c8/final_decision.json](../reviews/stage2c-c8/final_decision.json) | Pending Gate 3 | — | Final docs, regression fixes, SDK rebuild, `95/95` suite |

---

## 2. Work-Package Verification Summary (`C0`–`C8`)

- **`C0` (`cc3f682`) — UNCP v0.3 & Parameterized RoPE Scaling:** Protocol version bumped to `0x00000300U` (`UNCP_VSEC_REV = 0x3U`) while unchanged sub-structs (`uncp_graph_hdr`, `uncp_kv_page_table_hdr`, `uncp_op_cap_desc`) retain `0x0002U`. Verified `15/15` ABI structs (`174` offsets via `verify_c11_abi_with_gcc()`), including the 32-byte graph-only `struct uncp_rope_scale_params` (`magic = 0x52504355U`, `UNCP_ROPE_FLAG_SCALED = (1U << 3)`). All 6 FP64 modes (`NONE`, `LINEAR`, `NTK`, `LLAMA3`, `YARN` with `theta > 1.0`, `FREQ_FACTORS`) pass §6.3.2 tolerances across all 5 scalar float dtypes, `0x24 OP_ROPE` advertises `op_feature_flags == 0xFFU`, `k == 0` in-place aliasing holds, flagship model coverage is `100.0%`, `10/10` mutation kill sites fire, and v0.2 peers are rejected.
- **`C1` (`c159b6c`) — QEMU 8.2.7 + Linux 6.8.12 Guest Integration:** Reproducible Docker image `aipliance-uncp-qemu:c1` (`--memory=4g --cpus=2`, QEMU `-smp 2 -m 1024`) with all 21 required kernel symbols built `=y`. Verified Class `0x120000` (`1d0f:0200`), 24B VSEC v0.3 (`cap=0001000b`, `hdr=0183554e`, `magic=50434e55`, `ver=00000300`), `/dev/accel/accel0` creation under `intel-iommu`, hot-plug rejection without IOMMU (`error -1`), v0.2 peer rejection (`hdr=0182554e`, `ver=00000200`, `DRIVER_BOUND=no`), and clean QMP `device_del` (`ACCEL0_REMOVED`).
- **`C2` (`ab6e08e`) — Production Linux 6.8 `DRIVER_COMPUTE_ACCEL` Driver:** Built cleanly with `-Wall -Wextra -Werror`. Verified translating IOMMU enforcement (upstream bridge walk rejecting `NULL`/`IDENTITY`/`BLOCKED`/non-DMA-API domains), `>= 16 MB` non-contiguous SGL chunking/coalescing with mid-chunk abort and zero leaked mappings (`active_ctxs=0 active_dma=0`), GEM BO `mmap`, `CTX` isolation, `SUBMIT` + MSI-X + `drm_syncobj`, monotonic `dma_fence` timelines, `QUERY_OP_CAPS`, v0.2 `-ENODEV` rejection, 100-cycle seeded (`2026`) randomized-phase `SIGKILL` zero-leak stress, and mid-flight QMP `device_del` surprise removal (`post_quiesce_irqs=0`, `drained_irqs=0`, `leaked_dma=0`).
- **`C3` (`436953f`) — Transport-Independent `libuncp`:** Cleanly decoupled facade (`runtime/libuncp.c`) from `ipc://` and `drm:///dev/accel/accel0` transports. Verified `--ram-mb` scaling (`64`, `512`, `1024` MB; rejects `0`/`1025`), zero-alloc-on-free coalescing `4 MB` DMA staging pool (`UNCP_STAGING_POOL_BYTES` in `[256 KB, 64 MB]`, `4,194,304 B` default, `72 × 512 KB` H2D+D2H = `72 MB > 32 MB` + `6 MB` big chunk, zero `-ENOMEM`, `pool_in_use == 0`), `ic->io_lock` serialization with `EINTR` retries, and exact dual-transport `ipc://` vs `/dev/accel/accel0` parity (`final_contexts=0`, `final_bytes=0`, `final_handles=0` on IPC; DRM `*handles=0U` per C2 `GET_INFO` UAPI).
- **`C4` (`ed3bcdf`) — Zero-Patch `ggml-uncp` Dynamic Backend:** Built out-of-tree `libggml-uncp.so` (`GGML_BACKEND_DL_IMPL`, `GGML_BACKEND_API_VERSION = 3`) against pinned unmodified `llama.cpp` (`cbaade73f34790b5c1df0127cb878bc1bc81e974`). Passed `15/15` advertised upstream `test-backend-ops` groups (`MUL_MAT` filtered to `type_b=f32`, `m=(1|16)`, `n=(1|16|32)`, `k=256` across 7 `type_a` dtypes) and `8/8` scaled RoPE cases (`max_abs_diff <= 2.235e-5` vs `tol = 5e-5`), with explicit rejections for `MROPE`/`IMROPE`/`VISION`, `n_offs != 0`, partial `ext_factor`, and `attn_factor <= 0`.
- **`C5` (`e4680cf`) — Real LLM Functional Parity (`SmolLM2-135M-Instruct-Q8_0.gguf`):** Verified against isolated `-DGGML_BACKEND_DL=OFF` `CPU_F32` reference build (`dequant_gguf_f32.py`). Full 30-layer 5×32=160-token IPC suite and 2-layer QEMU `/dev/accel/accel0` run detailed in Section 3.
- **`C6` (`01ad89c`) — Security & Portability Hardening:** ASan/UBSan/LSan (`detect_leaks=1`), TSan, 5×1,000,000 `libFuzzer` harnesses (`0` crashes, saved corpora), 4-byte alignment guards in `device/uncp_ops.c`, and `aarch64`/`riscv64` `qemu-user` bit-exact conformance detailed in Section 4.
- **`C7` (`90dd80b`) — Reproducible Vendor SDK:** Baseline archive `dist/uncp-v0.3-sdk.tar.gz` verified bit-identical across perturbed environments, `uid=0/gid=0`, normalized `mtime`/modes, zero build artifacts, zero symlinks, zero source-repo paths, and clean-room `/tmp` `sdk/verify_sdk.sh` (`UNCP_V03_SDK_VERIFY_PASS`), detailed in Section 6.
- **`C8` (*This commit*) — Consolidation & Regression Fixes:** During the full 24-file regression audit in `C8`, 4 failures were caught and fixed before final sign-off:
  1. `Makefile` (`kernel-driver` & `clean`) updated to build against `/opt/linux-build` inside pinned `aipliance-uncp-qemu:c1` when host `$(KDIR)` (`/lib/modules/$(shell uname -r)/build`) is absent after host upgrade to Arch Linux `7.3.10-arch1-1`.
  2. `tests/test_c2_linux_driver.py::test_c2_host_kernel_driver_builds_cleanly` updated to drop hardcoded `/lib/modules/6.8.0-147-generic/build` cleanup and assert `warning:` absence + `.ko` creation inside `try`/`finally: make clean`.
  3. `tests/test_q7_full_conformance.py::test_q7_cat13_14_15_16_reset_surprise_leaks_recovery_fuzz_mutants` synced from Stage 2B Q7 skeleton strings (`cancel_work_sync`, `free_irq(uk->irq, uk)`) to C2 production `uncp_pci_remove` Q0.4 teardown ordering (`atomic_set(&uk->dead, 1)` < `drm_dev_unplug` < `pci_clear_master` < `synchronize_irq` < `atomic_set(&uk->quiesced, 1)` < `free_irq` < `uncp_free_dma_resources`).
  4. `tests/guest/test_uncp_driver.c` (`run_sgl_chunk_native`) hit intermittent `mmap GEM BO failed (errno=12: Cannot allocate memory)` (archived at [sgl_chunk_native-20261226T011624Z-b488d705.log](../reviews/stage2c-c2/logs/sgl_chunk_native-20261226T011624Z-b488d705.log)) due to `GFP_HIGHUSER` `zone->watermark_boost` under tight `192 MB` fragmentation. Updated to `416 MB` alternating single-page `4 KB` holes (`53,248` VMAs `< 65,530`), best-effort `watermark_boost_factor=0`, and a `48 MB` drain BO, then verified 3/3 consecutive passes during `C8` remediation (`NATIVE_16MB_H2D_CHUNKS=4`, `NATIVE_16MB_D2H_CHUNKS=4`, `MID_CHUNK_FAIL_CHUNKS=2`, `sct=1 sc=4 errno=14`, `active_ctxs=0 active_dma=0`; single-pass logs not separately archived beyond the `95/95` pytest run).

---

## 3. Real-Model Inference & §7.4.1 Runtime Reporting (`C5`)

Source artifacts: [reviews/stage2c-c5/c5_parity_report.json](../reviews/stage2c-c5/c5_parity_report.json) and [reviews/stage2c-c5/c5_qemu_2layer_report.json](../reviews/stage2c-c5/c5_qemu_2layer_report.json).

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

- **Model SHA-256:** `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83` (`211 Q8_0 + 61 F32 = 272/272` native tensors; Apache-2.0).
- **Isolated `CPU_F32` Ref SHA-256:** `13e1857976aba5f63435c0a068d1efa54d1f5c448409af66711a04767a70ba5c` (losslessly dequantized `Q8_0 -> F32`, built with `-DGGML_BACKEND_DL=OFF`).

### 3.2 Aggregate & Per-Prompt 5×32 = 160-Token IPC Logit Parity

| Prompt | Prompt Toks | Gen Toks | CPU `s` | UNCP `s` | Top-1 | Min Cosine | Mean Cosine | Mean KL | Max KL | Max Abs Diff | Compute FB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `p1_qa` | `16` | `32` | `2.720171` | `140.280914` | `32/32` | `0.9999999493293815` | `0.9999999851367182` | `9.318919685009691e-08` | `1.2933919319269664e-06` | `0.007584095001220703` | `0` |
| `p2_arith` | `38` | `32` | `2.89817` | `150.140248` | `32/32` | `0.9999994702305685` | `0.9999999453800333` | `1.1295596909035408e-07` | `9.618704670044424e-07` | `0.010555744171142578` | `0` |
| `p3_code` | `46` | `32` | `2.678441` | `153.037034` | `32/32` | `0.9999992678206412` | `0.9999999421684286` | `2.413582449770485e-07` | `4.0248513815323305e-06` | `0.019081592559814453` | `0` |
| `p4_chat` | `84` | `32` | `2.7934` | `169.549848` | `32/32` | `0.9999997942308182` | `0.9999999554180992` | `1.5092179644173529e-07` | `5.077201062275098e-07` | `0.011532306671142578` | `0` |
| `p5_recall` | `489` | `32` | `6.739669` | `509.289733` | `32/32` | `0.9999992685983832` | `0.9999999241785862` | `2.8210472454060846e-07` | `4.356378198857929e-06` | `0.01874828338623047` | `0` |
| **Aggregate** | — | **`160`** | — | — | **`160/160`** (`1.0`) | **`0.9999992678206412`** (`>=0.9999`) | **`0.999999950456373`** (`>=0.99995`) | **`1.7610598637996866e-07`** (`<=1e-4`) | **`4.356378198857929e-06`** (`<=5e-4`) | **`0.019081592559814453`** | **`0`** |

- **Causal-Mask Test:** `prompt_len = 16`, `pos_t = 8`, `max_abs_diff = 0.0` (threshold `atol <= 1e-5`, `pass = true`).
- **Kernel-Mutation Kill Test:** `mutate_rope_scale = 0.5` -> `min_cosine = 0.9561250625658577`, `mean_kl = 0.03838837401131053`, `max_kl = 0.11614104739227492`, `max_abs_diff = 9.645342826843262`, `killed = true`.
- **Scaled-RoPE Backend Test:** `8/8` cases (`unscaled_norm`, `unscaled_neox`, `attn_factor_only`, `linear_pi`, `yarn_truncated`, `yarn_untruncated`, `freq_factors_only`, `freq_factors_yarn`) passed `C4_ROPE_AND_CAPS_PASS` (`max_abs_diff <= 0.00002235` vs `tol = 0.00005000`).
- **QEMU `/dev/accel/accel0` 2-Layer Real-Weight Parity (`ram_bytes = 134217728`):** Model SHA-256 `b3ccaf35b4d0685acfcbbbd4cc01bdd7625b5661cfef9eb0e305cb9a92fce984`, `CPU_F32` ref `970ceebe3c456ffc4017f2ca706c07a4044d1305baca49f832db3b129a9b9937`, `n_prompt_tokens = 16`, `n_gen_tokens = 4`, `cpu_f32_elapsed_s = 0.24365`, `qemu_uncp_elapsed_s = 2.962158`, `top1_matches = 4/4`, `min_cosine = 0.9999999999916132`, `mean_cosine = 0.9999999999974658`, `mean_kl = 9.371789851287817e-11`, `max_kl = 1.8856155225940395e-10`, `max_abs_diff = 0.0002918243408203125`, `cpu_compute_fallback_ops = 0`, `host_fallback_cuts = 0`, `measured_tok_s = null`.
- **`Q8_0` Activation-Quantization Diagnostic (`p1_qa`, `n_gen = 4`):** `ggml-cpu` quantizes FP32 activations on-the-fly to `Q8_0` (`ggml_vec_dot_q8_0_q8_0`), causing `cpu_f32_vs_cpu_q8` (`min_cosine = 0.9989699593065091`, `max_kl = 0.0050463101205149566`, `max_abs_diff = 0.972783088684082`) and `cpu_q8_vs_uncp_q8` (`min_cosine = 0.9989748564182377`, `max_kl = 0.004763713156470423`, `max_abs_diff = 0.9715099334716797`), whereas `cpu_f32_vs_uncp_q8` agrees to `min_cosine = 0.9999999717813112`, `max_kl = 5.6151226782293356e-08`, `max_abs_diff = 0.006127357482910156`.

---

## 4. Security, Fuzzing & Cross-Architecture Hardening (`C6`)

Source artifact: [reviews/stage2c-c6/c6_hardening_report.json](../reviews/stage2c-c6/c6_hardening_report.json).

- **Sanitizers (`overall_pass = true`):**
  - `asan_ubsan_lsan`: `pass = true`, `returncode = 0`, `stderr_tail = []` (`detect_leaks=1` on `uncp-devd`, `uncp_vertical_slice`, `test_c3_pool_and_concurrency`, `final_contexts=0`, `final_handles=0`, `final_bytes=0`).
  - `q1_conformance_over_asan_devd`: `pass = true`, `error = ""`.
  - `ggml_uncp_asan_ubsan`: `pass = true`, `detect_leaks = true` (`-shared-libasan`, `C4_ROPE_AND_CAPS_PASS`, explicit negative rejections logged).
  - `tsan`: `pass = true`, `returncode = 0`, `stderr_tail = []` (`--security-opt seccomp=unconfined`, `C3_POOL_CONC_PASS`, `TSAN_PASS`).

| `libFuzzer` Target | Execs | Seed | `max_len` | `timeout_s` | Final Cov | Corpus Files | Crashes | Peak RSS (MB) | Exec/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fuzz_bar0_sqe` | `1,000,000` | `2026` | `8192` | `5` | `341` | `462` | `0` | `416` | `6,896` |
| `fuzz_sgl_dma` | `1,000,000` | `2026` | `8192` | `5` | `267` | `4` | `0` | `133` | `22,222` |
| `fuzz_graph_kv` | `1,000,000` | `2026` | `8192` | `5` | `38` | `28` | `0` | `211` | `66,666` |
| `fuzz_rope_scale` | `1,000,000` | `2026` | `8192` | `5` | `331` | `764` | `0` | `367` | `100,000` |
| `fuzz_drm_ioctl_validate` | `1,000,000` | `2026` | `8192` | `5` | `94` | `94` | `0` | `269` | `250,000` |

- **Cross-Architecture `qemu-user` Conformance:** Both `aarch64` (`aarch64-linux-gnu-gcc` + `qemu-aarch64`, `CROSS_AARCH64_PASS`) and `riscv64` (`riscv64-linux-gnu-gcc` + `qemu-riscv64`, `CROSS_RISCV64_PASS`) returned `rc = 0`, `stderr_tail = []`, `final_contexts = 0`, `final_handles = 0`, `final_bytes = 0`, and bit-exact 20-float `gemm_output` matching `x86_64` ASan (`[0.250000, -0.750000, ..., -1.312500]`).
- **Weak-Memory Caveat:** `qemu-user` validates endianness, alignment, ABI layout, and conformance, but **does not emulate hardware weak-memory store-buffer reordering**. Physical ARM64/RISC-V validation remains **Gates 4–5**.

---

## 5. Host Environment Shift & Docker Image ID Reconciliation

During Stage 2C execution, the host environment transitioned from Ubuntu 24.04 (`Linux 6.8.0-147-generic`, Docker `overlay2` storage driver) to Arch Linux (`Linux 7.3.10-arch1-1`, Docker `overlayfs` / `io.containerd.snapshotter.v1`). Because `locks/stage2c-inputs.json` preserves original `overlay2` config digests for immutable traceability, the table below reconciles both digest representations for the identical local images:

| Docker Image Tag | Locked `overlay2` Config ID (`locks/stage2c-inputs.json`) | Current `overlayfs` OCI Manifest ID (`docker image inspect`) |
| :--- | :--- | :--- |
| `aipliance-uncp-qemu:c1` | `sha256:b945ef9ef07bdbeec0599a3f848a2623fcb2de35b247a02c5ff05d1b9d2da1e9` | `sha256:79b89cfef5805186d0bf14411091139040c6fe48d05f543b9fb8da8ba15c198b` |
| `aipliance-uncp-ggml:c4` | `sha256:f7bd99033416c9044ad2a9d7932b42fd2f936c789bfa05cb1326cb0c8f3c1c90` | `sha256:681aa5670ae5dd757f39c266caf6049fcdc2d096bcc0b33a980eb0508d6d7c57` |
| `aipliance-uncp-security:c6` | `sha256:755075c7b9f9acf94d1aa5c968019d9947bf02933098e2c3c781d52103835120` | `sha256:3b3c75031b2f941063cc5e5972c1ee79b113f5b75ef814ac1d89d07d627a1ffa` |

---

## 6. Reproducible Vendor SDK (`C7` Baseline & `C8` Rebuild)

- **Committed `C7` Baseline (`90dd80b`, [reviews/stage2c-c7/c7_sdk_report.json](../reviews/stage2c-c7/c7_sdk_report.json)):**
  - Tarball: `dist/uncp-v0.3-sdk.tar.gz` (gitignored, `212,589` bytes, `65` members: `18` dirs + `47` regular files, `uid=0/gid=0`, `mtime = 1700000000`, `gzip -n`, zero `.o`/`.ko`/`.pyc`/`__pycache__`/symlinks).
  - Baseline SHA-256: `2a154025ce6838125837d30caed54d0ecb7a5b312aa336cc6608a965beeda49f` (bit-identical across perturbed `TZ`/`LC_ALL`/`umask`/`cwd` rebuilds).
  - Baseline `sdk/MANIFEST.sha256`: `46` entries, SHA-256 `794c17edfd5ac7e925d596061b02604a5a3e24ee2c3e865dcde125c3c836774a`.
  - Clean-room `/tmp` unpack passed `./sdk/verify_sdk.sh` (`UNCP_V03_SDK_VERIFY_PASS`, `final_contexts=0`, `final_handles=0`, `final_bytes=0`).
- **`C8` Final Rebuild:** `scripts/build_sdk.sh` rebuilds `dist/uncp-v0.3-sdk.tar.gz` and mirrors `sdk/MANIFEST.sha256` (`47` manifest entries, `66` tarball members) to bundle this report alongside the final `C8` documentation and `Makefile`. The post-`C8` tarball and manifest SHA-256 digests are intentionally recorded in [reviews/stage2c-c8/pre_snapshot.json](../reviews/stage2c-c8/pre_snapshot.json) rather than inside this file to avoid a self-referential hash cycle.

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

---

## 8. Non-Blocking Minor Backlog & Known Software Scope Boundaries

Carried forward transparently from `C5`–`C7` Final Acceptance audits (`0 CRITICAL`, `0 MAJOR`):

- **`C5`:** `scripts/eval/run_model_parity.py` does not run `validate_no_compute_fallback()` on causal-mask/mutation metadata JSONs; `dequant_gguf_f32.py` uses native-endian `np.float16` rather than `'<f2'`; `tests/test_c5_real_model_inference.py` loads persisted JSONs without cross-checking `locks/stage2c-inputs.json`; `run_qemu_c5.py` omits `cpu_f32_vs_qemu_q8` inside the diagnostic sub-object (present at top level); `device/uncp_ops.c` casts byte pointers on 4-byte-aligned fast paths (and `bias_buf` before `has_bias`); `backends/ggml-uncp/ggml-uncp.cpp:1843` returns silently in `uncp_buf_memset_tensor` on invalid handle.
- **`C6`:** ASan/UBSan/LSan executed `Q1`, `C3`, and `C4` rather than full `Q2`–`Q7` and `C5` `SmolLM2-135M`; raw-byte `libFuzzer` achieved modest edge coverage on `fuzz_graph_kv` (`38`) and `fuzz_sgl_dma` (`267`); TSan container uses `--security-opt seccomp=unconfined`; `tests/test_c6_hardening.py` loads persisted `c6_hardening_report.json` when present.
- **`C7`:** Locked plan doc `docs/stage2c-plan.md:246` mentions an external skill script path outside the source repository; `sdk/verify_sdk.sh` checks listed manifest entries only (does not reject extra unmanifested files) and exercises C11 IPC/vertical-slice/compile-only ioctl validator rather than kernel/QEMU/`ggml-uncp`/`conformance/`; `tests/test_c7_vendor_sdk.py` overwrites `dist/uncp-v0.3-sdk.tar.gz` in place; `scripts/build_sdk.sh` uses `xargs` without `-0` and default GNU `tar` format.

---

## 9. Full 24-File Repository Regression Suite Verification

Executed clean rebuild (`make clean && make`) plus **all 24 `tests/test_*.py` files** in a single `uv run pytest -p no:cacheprovider` run: **`95 passed in 252.56s (0:04:12)`**, exit code `0`.

| Suite Group | Test Files | Tests Passed |
| :--- | :--- | :---: |
| Physics, Calibration, `Sim 1`–`Sim 6` & Unified Runner (`9` files) | `test_physics_and_calibration.py` (`7`), `test_sim1_inference.py` (`2`), `test_sim2_fabric.py` (`3`), `test_sim3_pcb_si.py` (`3`), `test_sim4_thermal.py` (`4`), `test_sim5_pdn.py` (`2`), `test_sim6_economics.py` (`2`), `test_unified_architectures.py` (`1`), `test_unified_runner.py` (`2`) | **`26/26`** |
| Stage 2B Conformance `Q1`–`Q7` (`7` files) | `test_conformance_foundations.py` (`4`), `test_q2_vertical_slice.py` (`3`), `test_q3_semantics_and_quant.py` (`6`), `test_q4_dynamic_graphs.py` (`7`), `test_q5_model_coverage.py` (`5`), `test_q6_fallback_cost_model.py` (`4`), `test_q7_full_conformance.py` (`5`) | **`34/34`** |
| Stage 2C Integration `C0`–`C7` (`8` files) | `test_c0_rope_scaling_v03.py` (`4`), `test_c1_qemu_integration.py` (`5`), `test_c2_linux_driver.py` (`7`), `test_c3_libuncp_transports.py` (`8`), `test_c4_ggml_backend.py` (`3`), `test_c5_real_model_inference.py` (`3`), `test_c6_hardening.py` (`3`), `test_c7_vendor_sdk.py` (`2`) | **`35/35`** |
| **Total (`24` files)** | **All `tests/test_*.py`** | **`95/95`** |

---

## 10. Mandatory Gates 4–5 Physical Hardware Qualification Boundary

Stage 2C provides software, kernel-driver, virtual-PCIe/QEMU, `ggml-uncp`, real-weight functional parity, sanitizer/fuzzing, `qemu-user`, and reproducible Vendor SDK evidence only. It explicitly **cannot** establish physical silicon qualification. The following remain mandatory in **Gates 4–5**:

1. Physical PCIe Gen5 / CopprLink / USB4 PHY link training, signal integrity, and TLP drain timing.
2. Hardware IOMMU (`VT-d`, `AMD-Vi`, `SMMU`) mapping revocation, IOTLB flush, and PCIe ATS invalidation latency under abrupt surprise removal.
3. Physical Downstream Port Containment (DPC) and USB4 hot-unplug safety without host hang or DMA-into-freed-RAM.
4. Real silicon memory-ordering verification on physical `x86_64`, `aarch64`, and `riscv64` hosts (`qemu-user` does not emulate hardware weak-memory store-buffer reordering).
5. Physical inference throughput (`tok/s`), thermal envelope, acoustic margin, and PDN transient droop (`measured_tok_s` remains `null` across all Stage 2C reports).

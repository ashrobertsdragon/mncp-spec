# Stage 2C: Software Ecosystem Integration Plan (UNCP v0.3)

**Status:** Rev 3.2 — Remediated after Hostile Gate 1 Round 2 (`REJECT` archived in `reviews/stage2c-gate1/round2_decision.json`); literal enforcer path generalized in `C9`; `AC-C5-1` explicitly amended and `AC-C10-1` added in `C10` (`2026-12-26`) following Calder's independent review (`reviews/stage2c-calder-review.md`)  
**Spec Target:** `uncp-v0.3.md` (`UNCP_SPEC_VERSION_0_3 = 0x00000300U`, `UNCP_VSEC_REV = 0x3U`)  
**Archived Baseline:** [uncp-v0.2.md](../uncp-v0.2.md) (Stage 2B `Q0`–`Q8`, commit `fb31cdc`)  
**Traceability:** [traceability-matrix.md](traceability-matrix.md) | [vendor-implementation-guide.md](vendor-implementation-guide.md) | [model-graph-audit.md](model-graph-audit.md) | [prd-prototype.md](../prd-prototype.md)

---

## 1. Verified Host Context, Resource Budgets & Physical Hardware Boundary

### 1.1 Verified Host Environment Facts
Inspected directly on `2026-12-20`:
- **OS / Kernel:** Ubuntu 24.04 (`Linux 6.8.0-147-generic x86_64`), headers installed at `/usr/src/linux-headers-6.8.0-147-generic` (symlinked from `/lib/modules/6.8.0-147-generic/build`).
- **Host Compute & Memory:** `4` vCPUs, `15 GiB` RAM (`~8.0 GiB` available, `8.9 GiB` swap used), `178 GB` free disk space.
- **Host Toolchains:** `gcc 13.3.0`, `g++`, `cmake 3.28.3`, `make`, `git`, `uv 0.13.15` (Python `3.15.2` per [pyproject.toml](../pyproject.toml)), `docker 29.10.0` (user in `docker` group, server reachable).
- **Host Limitations:** `/dev/kvm` and `/boot/vmlinuz*` are unreadable by the non-root user; host lacks `clang`, `meson`, `ninja`, `aarch64-linux-gnu-gcc`, `riscv64-linux-gnu-gcc`, `qemu-aarch64`, and `qemu-riscv64`.
- **Execution Isolation:** Custom QEMU 8.2 builds, guest Linux 6.8 kernel + BusyBox initramfs (TCG mode, optional KVM if available), `clang`/ASan/UBSan/LSan/TSan/`libFuzzer`, pinned `llama.cpp`, and `aarch64`/`riscv64` cross-compile + `qemu-user` run in **reproducible Docker containers**, leaving the host OS clean.

### 1.2 Global Engineering Constraints
- Zero inline code comments (`//`, `#`, `/* */` inside executable source); Python uses docstrings only, C/C++ uses `/** @brief ... */` Doxygen/JSDoc headers only.
- All Python invocations strictly use `uv run` (no bare `python3`, `pytest`, or `pip`).
- `--no-verify` is strictly prohibited.
- Pre-existing unrelated working tree items (`skills-lock.json`, `.agents/skills/*`, `docs/code-review-rework.md`) remain untouched unless explicitly requested.
- Existing Stage 2B `Q1`–`Q7` conformance and `Sim 1`–`Sim 6` suites must remain green (with explicit version updates to `UNCP_SPEC_VERSION_0_3`).

### 1.3 Concrete Resource Budgets & Capacity Caps
Fitted safely within the verified `4 CPU / 8.0 GiB available RAM` host envelope:

| Resource | Current Value | Stage 2C Target | Rationale / Enforcement |
| :--- | :---: | :---: | :--- |
| `UNCP_DEV_DEFAULT_MEM` (`device/uncp_pci_dev.h:19`) | `64 MB` | `64 MB` default, configurable up to `1024 MB` | `--ram-mb` CLI flag in `device/uncp_dev_ipc.c` and QEMU `ram-bytes` property; caps peak RSS well under host available RAM. |
| Docker container RAM ceiling | none | `--memory=4g --cpus=2` (VM: `-smp 2 -m 1024`) | Leaves `>= 4 GiB` RAM and `2` CPUs headroom for host OS and prevents OOM thrashing. |
| `UNCP_DEV_MAX_HANDLES` (`device/uncp_pci_dev.h:17`) | `512U` | `2048U` | Fits full `SmolLM2-135M` weight/activation/KV tensor allocations (`~300–600` handles) with `>3x` headroom. |
| `UNCP_DEV_MAX_GRAPHS` (`device/uncp_graph.h:15`) | `64U` | `128U` | Covers multi-layer/prefill/decode compiled graph cache without evicting active graphs. |
| `max_graph_nodes` (`device/uncp_graph.c` & `IDENTIFY`) | `4096U` | `8192U` | Accommodates full-model / fused-layer graphs in `ggml-uncp`. |
| `max_graph_tensors` (`device/uncp_graph.c` & `IDENTIFY`) | `8192U` | `16384U` | Matches `2x` nodes for intermediate + weight + scaling parameter descriptors. |
| `UNCP_MAX_SGL_DESCS` (`device/uncp_pci_dev.c:16`) | `1024U` (`4 MB` @ 4 KB pages) | `1024U` per command + **mandatory kernel chunking/coalescing** | `uncp_accel.ko` coalesces physically contiguous DMA ranges and splits transfers exceeding `1024` descriptors into sequential DMA sub-commands, enabling arbitrary `>= 16 MB` `drm_gem_shmem_object` BO transfers without bloating per-command stack/heap snapshots. |
| `libuncp` DMA staging pool (`runtime/libuncp.c:24`) | `4 MB` bump | `4 MB` default **freeable/coalescing pool** (configurable via env/opt) | Reuses freed chunks across sequential DMA/graph calls; tested with `>= 64` sequential transfers totaling `> 32 MB` over a `4 MB` aperture. |
| `uncp_exec_gemm_core` runtime in `C5` | Single-thread scalar triple loop | Native `ipc://` host process runs full `SmolLM2-135M` parity; QEMU TCG runs bounded 2-layer real-weight prefill+decode parity | Host C11 binary (`-O2`, portable blocking) avoids TCG scalar-loop blowup; QEMU `/dev/accel/accel0` runs deterministic 2-layer real-weight `SmolLM2-135M` forward-pass logit parity (`prompt = 16 tokens`, `4 decode tokens`, timeout `<= 600 s`). |

### 1.4 Physical Hardware Validation Boundary (Gates 4–5)
Stage 2C establishes **software, kernel-driver, virtual-PCIe, GGML-backend, fuzzing, cross-architecture emulation, and packaging evidence**. It explicitly **cannot** establish physical silicon qualification. The following remain mandatory in **Gates 4–5**:
- Physical PCIe Gen5 / CopprLink / USB4 PHY link training, signal integrity, and TLP drain timing.
- Hardware IOMMU (`VT-d`, `AMD-Vi`, `SMMU`) mapping revocation, IOTLB flush, and PCIe ATS invalidation latency under abrupt surprise removal.
- Physical Downstream Port Containment (DPC) and USB4 hot-unplug safety without host hang or DMA-into-freed-RAM.
- Real silicon memory-ordering verification on physical `x86_64`, `aarch64`, and `riscv64` systems.
- Physical inference throughput (`tok/s`), thermal envelope, acoustic margin, and PDN transient droop (`measured_hw_tok_s` MUST remain `null` in all Stage 2C reports).

---

## 2. Normative UNCP v0.3 Parameterized RoPE Scaling ABI (`C0`)

### 2.1 Protocol Versioning & Sub-Struct Compatibility
- **Protocol-level bump:** `UNCP_SPEC_VERSION_0_3 = 0x00000300U`, `UNCP_VSEC_REV = 0x3U`, `BAR0.VS = 0x00000300U`, `IDENTIFY.spec_version = 0x00000300U`.
- **Unchanged sub-structs keep `0x0002U`:** `uncp_graph_hdr.version` (`0x0002U`), `uncp_kv_page_table_hdr.version` (`0x0002U`), and `uncp_op_cap_desc.struct_ver` (`0x0002U`) stay `0x0002U` because their binary byte layouts do not change in v0.3.
- **v0.2 vs v0.3 rejection contract:** `libuncp` (`runtime/libuncp.c:396`) and `uncp_accel.ko` (`driver/linux/uncp_accel.c:79`) check `(vsec_ver >> 8U) == (UNCP_SPEC_VERSION_0_3 >> 8U)`, rejecting v0.2 peers with `-ENODEV` / error (verified by negative handshake tests in `C0` and `C2`).

### 2.2 Exact 32-Byte ABI Struct (`struct uncp_rope_scale_params` — 15th Normative Struct)
No `sqe.length` overloading is permitted. `UNCP_ROPE_FLAG_SCALED = (1U << 3)` (`UNCP_ROPE_FLAG_RSVD_MASK = 0xF0U`) is **graph-only** (`OP_GRAPH_COMPILE` / `OP_GRAPH_EXEC`), matching `0x25 OP_SDPA`, `0x2A OP_MOE_ROUTE`, `0x2C OP_MOE_GROUPED_GEMM`, `0x2D OP_MOE_COMBINE`, and `0x2E OP_TENSOR_CONCAT`. Standalone `OP_ROPE` rejects `UNCP_ROPE_FLAG_SCALED` (and rejects non-zero `sqe.length`) with `STATUS_INVALID_FIELD` (`DNR=1`).

| Offset | Field | Type | Normative Definition & Validation |
| :---: | :--- | :--- | :--- |
| `0x00` | `magic` | `uint32_t` | Must equal `UNCP_ROPE_SCALE_MAGIC = 0x52504355U`. |
| `0x04` | `scaling_type` | `uint8_t` | `0=NONE`, `1=LINEAR`, `2=NTK`, `3=LLAMA3`, `4=YARN`, `5=FREQ_FACTORS`. (`>5` -> `INVALID_FIELD`). |
| `0x05` | `flags` | `uint8_t` | Reserved, must be `0`. |
| `0x06` | `reserved0` | `uint16_t` | Reserved, must be `0`. |
| `0x08` | `factor` | `float` | Context extension scale factor `s`. Required finite `> 0.0f` for modes `1..4`; must equal `1.0f` (or `0.0f` treated as `1.0f`) for mode `0`; ignored (must be finite `>= 0.0f`) for mode `5`. |
| `0x0C` | `low_freq_factor` | `float` | For `LLAMA3`: `low_freq_factor` (`> 0`). For `YARN`: `beta_slow` (`> 0`). Must be finite `>= 0.0f` (ignored otherwise). |
| `0x10` | `high_freq_factor` | `float` | For `LLAMA3`: `high_freq_factor` (`> low_freq_factor`). For `YARN`: `beta_fast` (`> beta_slow`). Must be finite `>= 0.0f` (ignored otherwise). |
| `0x14` | `orig_ctx_len` | `uint32_t` | Original training context length; required `> 0` for `LLAMA3` and `YARN`. |
| `0x18` | `attn_factor` | `float` | **Precomputed linear scalar multiplier** applied directly to `(cos(angle), sin(angle))`; `0.0f` means `1.0f` (required finite `>= 0.0f`). **Never** an HF exponent: e.g., DeepSeek-V3 YaRN computes `attn_factor = 0.1 * mscale_hf * ln(factor) + 1.0` (`0.1 * 1.0 * ln(40) + 1.0 = 1.3688879f`) on host or via helper `uncp_yarn_attn_factor(factor, mscale_hf)`. |
| `0x1C` | `reserved1` | `uint32_t` | Reserved, must be `0`. |

`_Static_assert(sizeof(struct uncp_rope_scale_params) == 32, "uncp_rope_scale_params must be 32 bytes");`

- **Graph Node Input Layout (`inputs[4]` fits all cases with 56-byte `uncp_graph_node` unchanged):**
  - `SCALED=0, POS_IDS=0`: `[X]`
  - `SCALED=0, POS_IDS=1`: `[X, pos_ids]`
  - `SCALED=1, POS_IDS=0`: `[X, scale_params]` (or `[X, scale_params, freq_factors]` for mode `5`)
  - `SCALED=1, POS_IDS=1`: `[X, pos_ids, scale_params]` (or `[X, pos_ids, scale_params, freq_factors]` for mode `5`)
  - `scale_params` tensor: rank `1`, `UINT32`, `dims=[8]`, `byte_size == 32`, contiguous.
  - `freq_factors` tensor (mode `5` only): rank `1`, `FP32`, `dims=[d_r / 2]`, `byte_size == 4 * (d_r / 2)`, contiguous, every entry finite and `> 0.0f`.
- **In-Place Aliasing Safety (`device/uncp_graph.c:77-88, 691-701, 1315-1331`):** Restrict `op_allows_inplace(UNCP_OP_ROPE, ...)` strictly to **`k == 0`** (`outputs[0]` may alias `inputs[0] = X` only, **never** `pos_ids`, `scale_params`, or `freq_factors`).
- **`0x0D OP_ADMIN_QUERY_OP_CAPS` `op_feature_flags` for `0x24 OP_ROPE` (`0x07U` -> `0xFFU`):**
  - `[0]` `NEOX_STYLE`, `[1]` `POS_IDS`, `[2]` `EXEC_SEQ_POS` (existing `0x07U`)
  - `[3]` `SCALE_LINEAR`, `[4]` `SCALE_NTK`, `[5]` `SCALE_LLAMA3`, `[6]` `SCALE_YARN`, `[7]` `SCALE_FREQ_FACTORS` (new v0.3 bits -> `0xFFU`).

### 2.3 Canonical FP64 Formulas (Matching HuggingFace / `llama.cpp`)
Let `d_r = (rotary_dim == 0) ? head_dim : rotary_dim` (`d_r >= 2`, even, `d_r <= head_dim`), `j in [0, d_r / 2)`, `base_inv_freq(j) = pow((double)theta, -2.0 * (double)j / (double)d_r)`, `pi = 3.14159265358979323846`, and `attn_eff = (attn_factor == 0.0f) ? 1.0 : (double)attn_factor`.
- **`0 = NONE`:** `inv_freq(j) = base_inv_freq(j)`; requires `factor == 0.0f || factor == 1.0f`.
- **`1 = LINEAR`:** `inv_freq(j) = base_inv_freq(j) / (double)factor`.
- **`2 = NTK`:** requires `d_r > 2`; `theta_eff = (double)theta * pow((double)factor, (double)d_r / (double)(d_r - 2))`; `inv_freq(j) = pow(theta_eff, -2.0 * (double)j / (double)d_r)`.
- **`3 = LLAMA3`:** `wavelen = 2.0 * pi / base_inv_freq(j)`, `low_w = (double)orig_ctx_len / (double)low_freq_factor`, `high_w = (double)orig_ctx_len / (double)high_freq_factor`:
  - if `wavelen < high_w`: `inv_freq(j) = base_inv_freq(j)`
  - else if `wavelen > low_w`: `inv_freq(j) = base_inv_freq(j) / (double)factor`
  - else: `smooth = ((double)orig_ctx_len / wavelen - (double)low_freq_factor) / ((double)high_freq_factor - (double)low_freq_factor)`; `inv_freq(j) = (1.0 - smooth) * (base_inv_freq(j) / (double)factor) + smooth * base_inv_freq(j)`.
- **`4 = YARN`:** requires `theta > 1.0`; `find_corr_dim(r) = ((double)d_r * log((double)orig_ctx_len / (r * 2.0 * pi))) / (2.0 * log((double)theta))`; `low = max(floor(find_corr_dim(beta_fast)), 0.0)`; `high = min(ceil(find_corr_dim(beta_slow)), (double)(d_r - 1))`; `denom = (high == low) ? 0.001 : (high - low)`; `ramp = min(max(((double)j - low) / denom, 0.0), 1.0)`; `inv_freq(j) = (base_inv_freq(j) / (double)factor) * ramp + base_inv_freq(j) * (1.0 - ramp)` (where `beta_slow = low_freq_factor`, `beta_fast = high_freq_factor`).
  *(Note: In HF DeepSeek-V3 `mscale_all_dim` is folded into `attn_factor` or `OP_SDPA` `scale`; `llama.cpp` `GGML_OP_ROPE` maps directly as documented in Section 4.1.)*
- **`5 = FREQ_FACTORS`:** `inv_freq(j) = base_inv_freq(j) / (double)freq_factors[j]`.
- **Rotation:** `angle = pos_val * inv_freq(j)`; `ca = (float)(cos(angle) * attn_eff)`, `sa = (float)(sin(angle) * attn_eff)`; `y_a = x_a * ca - x_b * sa`, `y_b = x_a * sa + x_b * ca` in `FP32`, then rounded RNE to output dtype.

### 2.4 Normative §6.3.2 Tolerances (Unchanged — Zero Relaxation)
All 5 scalar float dtypes (`FP32`, `FP16`, `BF16`, `FP8_E4M3`, `FP8_E5M2`) retain exact normative `uncp-v0.2.md` §6.3.2 tolerances vs the independent FP64 Python oracle:
- `FP32`: `rtol <= 1e-5`, `atol <= 1e-6`
- `FP16`: `rtol <= 2e-3`, `atol <= 1e-3`
- `BF16`: `rtol <= 1.6e-2`, `atol <= 1e-2`
- `FP8_E4M3`: `rtol <= 6.25e-2`, `atol <= 1e-2`
- `FP8_E5M2`: `rtol <= 1.25e-1`, `atol <= 1e-2`

---

## 3. Falsifiable Hypotheses, Competing Explanations & Disconfirming Tests

### 3.1 H1 — Parameterized RoPE Scaling (`C0`)
- **Hypothesis:** The graph-only 32-byte `struct uncp_rope_scale_params` ABI (Section 2) accurately executes all 6 RoPE scaling modes within normative §6.3.2 tolerances across all 5 scalar float dtypes, closing the RoPE scaling gap across `llama3_3_70b`, `qwen3_32b`, `qwen3_235b_a22b`, and `deepseek_v3_671b`.
- **Competing Explanations:**
  - `CE1.1`: FP32 angle precision drift at large positions (`pos = 32768, 131072`).
  - `CE1.2`: Shared mis-specification between C11 kernel and Python oracle (e.g., conflating YaRN `mscale` exponent with linear `attn_factor`, or mis-computing Llama-3 smooth blend / YaRN ramp).
  - `CE1.3`: Hetero-batch graph path ignoring `scale_params`/`attn_factor`, or in-place check allowing output aliasing on `k > 0` inputs (`pos_ids`, `scale_params`, `freq_factors`).
- **Disconfirming Tests:**
  - Compare live C11 `uncp-devd` (homogeneous & hetero-batch graphs) against independent FP64 oracle across all 6 modes, all 5 float dtypes (`FP32`/`FP16`/`BF16`/`FP8_E4M3`/`FP8_E5M2`), interleaved & NeoX, partial `rotary_dim`, `pos in {0, 127, 32768, 131072}`, and YaRN isolation tests: (a) ramp-only (`attn_factor=1.0`), (b) `attn_factor=1.3688879f` (`0.1*1.0*ln(40)+1`), and (c) hand-computed reference vectors verified directly against HuggingFace `LlamaRotaryEmbedding` / `DeepseekV3YarnRotaryEmbedding` formulas.
  - Negative tests: standalone `SCALED=1` rejected; standalone `sqe.length != 0` rejected; invalid magic, non-zero `flags`/`reserved0`/`reserved1`, `NONE` with `factor=2.0`, NaN/Inf/`<=0` factors, inverted `high_freq_factor <= low_freq_factor`, NTK `d_r==2`, YaRN `theta<=1.0`, `freq_factors` mismatch/non-positive, and output aliasing on `k=1,2,3`.
  - Negative v0.2-vs-v0.3 handshake test (`libuncp` rejects simulated v0.2 VSEC; device advertises v0.3 in VSEC, `BAR0.VS`, `IDENTIFY`).

### 3.2 H2 — Virtual PCIe Enumeration & Kernel Driver Safety (`C1`–`C2`)
- **Hypothesis:** Linux 6.8 `DRIVER_COMPUTE_ACCEL` driver (`drivers/accel/uncp`) safely arbitrates GEM shmem BOs (including `>= 16 MB` chunked/coalesced SGL transfers), per-FD contexts, MSI-X IRQs, `drm_syncobj` fences, and Q0.4 surprise removal over QEMU 8.2 Class `0x1200` with virtual `intel-iommu`.
- **Competing Explanations:**
  - `CE2.1`: Resource leaks on abnormal FD close / `SIGKILL` across alloc, DMA, IRQ, or post-submit phases.
  - `CE2.2`: Userspace-supplied offsets/contexts/opcodes allow OOB DMA, cross-FD access, or forged Admin commands.
  - `CE2.3`: Single-BO transfers `> 4 MB` (`> 1024` 4 KB guest pages) fail or corrupt SGL chains against `UNCP_MAX_SGL_DESCS=1024U`.
  - `CE2.4`: Mid-flight `device_del` races with submit/IRQ/wait causing oops, hang, or post-`DL_Down` IRQs; probe fails to reject hot-plug without IOMMU or v0.2 peer.
- **Disconfirming Tests:**
  - Negative probe tests: hot-plug root port without `intel-iommu` (`-EPERM`), v0.2 VSEC peer (`-ENODEV`).
  - `>= 16 MB` non-contiguous `drm_gem_shmem_object` BO H2D/D2H round-trip byte-exact verification across `> 1024` SGL descriptors.
  - Forged `ctx_id`, cross-FD `ctx_id`, forged Admin opcode, `offset + len > bo->size`, `UINT64_MAX` overflow rejection.
  - Randomized-phase `SIGKILL` stress (`N = 100` cycles seeded with `2026`, randomizing kill across alloc / H2D / submit / post-submit wait): verify device stats return to `0` contexts / `0` handles / `0` bytes and zero kernel oops/WARN.
  - Mid-flight QMP `device_del` surprise-removal test: bounded `-ENODEV` return, zero kernel oops/BUG/WARN, zero post-`DL_Down` IRQs.

### 3.3 H3 — Transport-Independent `libuncp` & Real LLM Logit Parity (`C3`–`C5`)
- **Hypothesis:** Reusable-pool dual-transport `libuncp` + capability-driven `ggml-uncp` executes real open GGUF `SmolLM2-135M-Instruct Q8_0` (Apache-2.0; `211 Q8_0 + 61 F32 = 272/272` native UNCP v0.3 tensors — `Q4_K_M` emits `166 Q5_0` tensors because `embedding_length=576` is not divisible by `256`) and scaled-RoPE `GGML_OP_ROPE` tests through pinned upstream `llama.cpp` with strict logit parity against an isolated `-DGGML_UNCP=OFF` `ggml-cpu` build.
- **Competing Explanations:**
  - `CE3.1`: Silent fallback of compute ops (`OP_ROPE`, `OP_SDPA`, `OP_RMS_NORM`, `lm_head`, `OP_GEMM`) to `ggml-cpu` masks broken UNCP kernels.
  - `CE3.2`: Standard-RoPE `SmolLM2-135M` leaves 5 of 6 v0.3 RoPE scaling modes dormant.
  - `CE3.3`: Causal mask bug leaks future prompt tokens into earlier prefill logits.
  - `CE3.4`: `ipc://` passes while real kernel DRM transport (`/dev/accel/accel0`) fails due to SGL chunking or `drm_syncobj` semantics.
- **Disconfirming Tests:**
  - **Strict 0% compute-op fallback barrier:** `ggml-uncp` fallback allowlist permits **only** non-compute layout/view metadata ops (`GGML_OP_VIEW`, `GGML_OP_RESHAPE`, `GGML_OP_PERMUTE`, `GGML_OP_TRANSPOSE`, `GGML_OP_CONT`); any fallback of a compute or data-movement kernel (`MUL_MAT`, `RMS_NORM`, `ROPE`, `FLASH_ATTN`/`SDPA`, `SILU`/`GELU`, `GLU`, `SOFT_MAX`, `GET_ROWS`, `CPY`, `SET_ROWS`, `ADD`, `MUL`, `SCALE`) fails `C5` immediately.
  - **Amended baseline specification (`2026-12-26`, `C10`):** The locked `449b809` plan originally required the CPU and UNCP runs to share the same GGUF SHA-256. However, upstream `ggml-cpu`'s `Q8_0` path dynamically quantizes FP32 activations to `Q8_0` (`W_q8 × X_q8`), whereas UNCP v0.3 §6.3 specifies weight-only dequantization multiplied by exact FP32 activations (`dequant(W_q8) × X_f32`; all `134,515,008` weights across `211 Q8_0 + 61 F32` tensors match the lossless `CPU_F32` reference bit-for-bit after dequantization). The original same-GGUF diagnostic failure is retained in `reviews/stage2c-c5/runs/20261222T144514Z_p1_qa/` (`min_cosine = 0.99897486`, `max_kl = 0.00476371`). Effective `2026-12-26`, `C5` reports **two distinct full-suite outcomes** (160 IPC rows and 4 QEMU rows): (1) normative **`mathematical_fp32_parity`** against the isolated `-DGGML_UNCP=OFF` losslessly dequantized `CPU_F32` reference (must pass `top1 >= 157/160`, `min_cosine >= 0.9999`, `mean_cosine >= 0.99995`, `mean_kl <= 1e-4`, `max_kl <= 5e-4`, `0%` compute fallback), and (2) **`upstream_same_gguf_comparison`** against the isolated `-DGGML_UNCP=OFF` same-SHA-256 `CPU_Q8` path (plus `CPU_F32` vs `CPU_Q8`), preserving the exact upstream numerical gap alongside the mathematical pass.
  - **Kernel-mutation sensitivity check:** Inject a temporary poisoned RoPE scaling factor or scale shift in a test run and verify `C5` fails loudly (confirming parity cannot pass via fallback).
  - **Poisoned-future causal-mask test:** In prefill, perturb prompt tokens at positions `> t` and verify logits at position `t` match within FP32 rounding (`atol <= 1e-5`).
  - **Scaled-RoPE real-weight / `ggml-backend` test:** Execute `GGML_OP_ROPE` with Linear, NTK, Llama-3, YaRN (`ext_factor=1.0`, `attn_factor != 1.0`, `beta_fast`/`beta_slow`), and `FREQ_FACTORS` through `ggml-uncp` vs independent `ggml-cpu` (and optionally a real Llama-3/DeepSeek-style scaled-RoPE layer fixture).
  - **Full 7-dimension §7.4.1 report (plus `summary_tier`):** Emit all 7 normative dimensions (`functional_compat`, `native_op_coverage`, `host_fallback_cuts_per_token` + `host_fallback_op_pct`, `d2h_mb_per_token` + `h2d_mb_per_token` + `total_xfer_mb_per_token`, native performance retention, host CPU-relative speedup, and `predicted_tok_s` + `measured_tok_s: null`) alongside `summary_tier` (matching `uncp-v0.2.md:811-820`).
  - **Prompt suite (`SmolLM2-135M-Instruct Q8_0`, 5 fixed prompts × 32 greedy decode tokens = 160 tokens):**
    1. Short factual QA (prompt ~16 tokens)
    2. Arithmetic / reasoning chain (~32 tokens)
    3. Code completion (`C` function, ~48 tokens)
    4. Multi-turn chat format (`<|im_start|>`, ~96 tokens)
    5. Longer context recall (~512 tokens, stressing RoPE & KV cache)
    - **Pass thresholds (evaluated across all 160 decoded tokens + prefill positions):**
      - Top-1 greedy token agreement `>= 98.125%` (`>= 157 / 160` tokens)
      - Full-vocab cosine similarity: per-token **min** `>= 0.9999`, mean `>= 0.99995`, zero `NaN`/`Inf`
      - Forward KL divergence `KL(P_cpu || P_uncp)` at `T=1.0` with softmax probability clamp `eps = 1e-12`: **mean** `<= 1e-4`, **max** `<= 5e-4`.
  - **Dual-transport coverage:** `ipc://` runs the full 5×32 = 160-token suite; QEMU `/dev/accel/accel0` runs the identical `C3` vertical slice + graph + fence suite plus a deterministic 2-layer real-weight `SmolLM2-135M` prefill+decode logit parity check (`1` prompt of `16` tokens + `4` decode tokens, timeout `<= 600 s`, same cosine/KL bar).

### 3.4 H4 — Security, Portability & Reproducible SDK (`C6`–`C7`)
- **Hypothesis:** `device/`, `runtime/`, and `backends/ggml-uncp/` have zero ASan/UBSan/LSan/TSan findings, zero crashes/leaks under coverage-guided fuzzing, pass `aarch64`/`riscv64` `qemu-user` conformance, and package into a deterministic clean-room Vendor SDK.
- **Disconfirming Tests:**
  - `clang -fsanitize=address,undefined` across `Q1`–`Q7` + `C0`–`C5`; `-fsanitize=thread` across concurrent queue/ctx/staging-pool stress tests.
  - **5 `libFuzzer` targets** (`-fsanitize=fuzzer,address,undefined`, `-max_len=8192 -timeout=5 -seed=2026`, `>= 1,000,000` execs or bounded `180 s` cap whichever executes `>= 1M` on `2` CPUs per target, saving corpora to `fuzz/corpus/`): `fuzz_bar0_sqe`, `fuzz_sgl_dma`, `fuzz_graph_kv`, `fuzz_rope_scale`, and `fuzz_drm_ioctl_validate` (userspace build of kernel submission/bounds validator).
  - Cross-compiled `aarch64-linux-gnu` and `riscv64-linux-gnu` conformance binaries run under `qemu-aarch64` / `qemu-riscv64` (explicitly noting `qemu-user` does not emulate hardware weak-memory store-buffer reordering; physical ARM64/RISC-V runs remain Gates 4–5).
  - Deterministic `dist/uncp-v0.3-sdk.tar.gz` (normalized mtime, uid/gid 0, sorted entries, `MANIFEST.sha256`) passes clean-room `/tmp` unpack verification via `sdk/verify_sdk.sh`.

### 3.5 Excluded Results & Archival Policy
No failed, crashed, or unfavorable run may be deleted:
- Gate review snapshots/audits/decisions persist under `reviews/stage2c-<wp>/` (`"status": "superseded"` metadata on replaced rounds).
- Failed QEMU serial/`dmesg` logs archive under `reviews/stage2c-c1/logs/` and `reviews/stage2c-c2/logs/`.
- Any `libFuzzer` crash/timeout artifact archives under `reviews/stage2c-c6/crashes/` alongside its regression test after fix.
- Any failing/mismatched LLM prompt output or logit dump archives under `reviews/stage2c-c5/runs/`.

---

## 4. `ggml-uncp` Operator Mapping & Architecture Evaluation

### 4.1 `llama.cpp` `GGML_OP_ROPE` -> UNCP v0.3 Mapping (`C4`)
| `ggml` Field / Type | UNCP v0.3 Mapping | Notes |
| :--- | :--- | :--- |
| `GGML_ROPE_TYPE_NORM` (`0`) | `UNCP_ROPE_FLAG_NEOX = 0` | Interleaved pairs `(2j, 2j+1)`. |
| `GGML_ROPE_TYPE_NEOX` (`2`) | `UNCP_ROPE_FLAG_NEOX = 1` | Split-half pairs `(j, j + d_r/2)`. |
| `GGML_ROPE_TYPE_MROPE` / `VISION` | `supports_op() == false` (explicitly logged) | Out of `UNCP_LLM_V1` scope; never silently mis-executed. |
| `ext_factor == 0.0f && freq_scale == 1.0f && attn_factor == 1.0f && !ff` | `UNCP_ROPE_FLAG_SCALED = 0` | Fast unscaled path. |
| `ext_factor == 0.0f && freq_scale == 1.0f && attn_factor != 1.0f && !ff` | `UNCP_ROPE_SCALE_NONE`, `factor = 1.0f`, `attn_factor = ggml_attn_factor` | Forwards standalone magnitude multiplier cleanly. |
| `ext_factor == 0.0f && freq_scale != 1.0f && !ff` | `UNCP_ROPE_SCALE_LINEAR`, `factor = 1.0f / freq_scale`, `attn_factor = ggml_attn_factor` | Exact linear PI mapping with `attn_factor` forwarded. |
| `ext_factor == 1.0f && !ff` | `UNCP_ROPE_SCALE_YARN`, `factor = 1.0f / freq_scale`, `low_freq_factor = beta_slow`, `high_freq_factor = beta_fast`, `orig_ctx_len = n_ctx_orig`, `attn_factor = ggml_attn_factor * (1.0f + 0.1f * logf(1.0f / freq_scale))` | Matches `llama.cpp` `rope_yarn()` `mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale)` exactly (e.g., `1.3688879f` at `factor=40`, `ggml_attn_factor=1.0f`). Verified against pinned `llama.cpp` `ggml_rope_yarn_corr_dims` `truncate` flag in `C4`. |
| `0.0f < ext_factor && ext_factor != 1.0f` | `supports_op() == false` (explicitly logged) | UNCP mode 4 has no partial `ext_factor` blend; `ggml-uncp` either lowers to mode 5 `FREQ_FACTORS` on host or rejects explicitly without silent mis-execution. |
| `freq_factors` tensor present | `UNCP_ROPE_SCALE_FREQ_FACTORS`, `attn_factor = eff_attn_factor` | Passes trailing `FP32[d_r/2]` tensor. When combined with `freq_scale != 1.0f` or `ext_factor > 0.0f`, `ggml-uncp` pre-folds `freq_scale`/YaRN ramp into the effective `FP32[d_r/2]` divisor table (and computes `eff_attn_factor = ggml_attn_factor * (ext_factor != 0.0f ? (1.0f + 0.1f * logf(1.0f / freq_scale)) : 1.0f)`), matching `ggml-cpu`'s order (`theta_extrap / freq_factors` then `freq_scale`/YaRN). |

### 4.2 Architecture Evaluation Matrix
| Decision | Chosen Option | Alternative | Assessment |
| :--- | :--- | :--- | :--- |
| Scaled RoPE ABI | Graph-only 32B `struct uncp_rope_scale_params` (`inputs[4]`) | Overload `sqe.length` / expand `uncp_graph_node` to 96B | **Good:** Zero violation of §6.3/§4.4/§4.7, keeps 56B node compact, supports all 6 modes incl. `FREQ_FACTORS`. |
| `attn_factor` field | Precomputed linear scalar multiplier (`0.0f -> 1.0f`) | HF `mscale` exponent inside device | **Good:** Eliminates 10% exponent/scalar ambiguity; matches `llama.cpp` `attn_factor` directly. |
| Large kernel BOs | `drm_gem_shmem_object` + coalescing/chunking over `UNCP_MAX_SGL_DESCS=1024U` | Lift SGL array to 32K or use CMA | **Good:** Handles `>= 16 MB` non-contiguous BOs without stack/CMA exhaustion. |
| Guest/Docker budgets | `--memory=4g --cpus=2`, QEMU `-smp 2 -m 1024`, `ram_bytes <= 1024 MB` | Unbounded `2–4 GB` RAM inside 8 GiB-avail host | **Good:** Zero OOM risk on verified `4 CPU / 15 GiB` host. |
| External pin strategy | Record exact commit SHAs & SHA-256 digests in `locks/stage2c-inputs.json` at fetch time (before building/running each WP) | Unpinned floating `main`/`latest` tags | **Good:** Offline Gate 1 cannot fabricate external network digests without fetching; locking them into `locks/stage2c-inputs.json` guarantees bit-reproducible builds & Gate 2/3 snapshots. |

---

## 5. Domain-Specific Gate 1 Acceptance Criteria (Concrete Thresholds)

| ID | WP | Acceptance Criterion | Threshold / Verification Method |
| :---: | :---: | :--- | :--- |
| **AC-C0-1** | `C0` | Version bump, v0.2 rejection & 15/15 ABI structs | `UNCP_SPEC_VERSION_0_3 == 0x00000300U`, `UNCP_VSEC_REV == 0x3U`, sub-struct versions unchanged (`0x0002U`); `15/15` ABI structs exact `sizeof`/`offsetof` match against `gcc` C11 `_Static_assert` and `conformance/abi_spec.py`; negative v0.2-peer handshake rejected. |
| **AC-C0-2** | `C0` | RoPE scaling §6.3.2 numerical accuracy (all 6 modes, all 5 float dtypes) | Exact normative `uncp-v0.2.md` §6.3.2 tolerances vs FP64 oracle (`FP32`: `rtol<=1e-5, atol<=1e-6`; `FP16`: `rtol<=2e-3, atol<=1e-3`; `BF16`: `rtol<=1.6e-2, atol<=1e-2`; `FP8_E4M3`: `rtol<=6.25e-2, atol<=1e-2`; `FP8_E5M2`: `rtol<=1.25e-1, atol<=1e-2`) across interleaved & NeoX, partial `rotary_dim`, `pos in {0, 127, 32768, 131072}`, YaRN ramp-only vs `attn_factor=1.3688879f`, and HF-verified golden vectors. |
| **AC-C0-3** | `C0` | RoPE negative, standalone & `k==0` in-place validation | 100% rejection (`STATUS_INVALID_FIELD`/`STATUS_BOUNDS_VIOLATION`, `DNR=1`) on standalone `SCALED=1`, standalone `sqe.length!=0`, wrong magic, non-zero reserved/flags, `NONE` with `factor!=1.0`, NaN/Inf/`<=0`, inverted bounds, NTK `d_r<=2`, YaRN `theta<=1.0`, `freq_factors` mismatch/non-positive, and output aliasing against `k=1,2,3`. |
| **AC-C0-4** | `C0` | Flagship coverage & mutation regression | `0x0D OP_ADMIN_QUERY_OP_CAPS` emits `op_feature_flags == 0xFFU` for `0x24 OP_ROPE`; `model_audit.py` reports `100.0%` native op coverage for `llama3_3_70b`, `qwen3_32b`, `qwen3_235b_a22b`, `deepseek_v3_671b` with active Llama-3/YaRN scaling descriptors; `Q1`–`Q7` + `Sim` runner green; `10/10` mutation kill sites exact. |
| **AC-C1-1** | `C1` | QEMU 8.2 Linux 6.8 enumeration & IOMMU | Fixed `-smp 2 -m 1024`, pinned QEMU/Linux/BusyBox hashes recorded in `locks/stage2c-inputs.json`; serial-console milestone enumeration (`lspci` Class `1200` + 24B VSEC v0.3, `/dev/accel/accel0` created with `intel-iommu`, hot-plug without IOMMU returns `-EPERM`) completes cleanly within `<= 180 s` functional timeout. |
| **AC-C2-1** | `C2` | Kernel driver build, >=16 MB SGL, security, SIGKILL & surprise removal | `-Wall -Wextra -Werror` zero warnings on Linux 6.8; passes GEM BO `mmap`, `>= 16 MB` non-contiguous SGL chunking/coalescing (aborting remaining chunks and returning the failing errno/`-ENODEV` immediately with zero leaked DMA mappings on mid-chunk failure), `CTX` isolation, `SUBMIT` + MSI-X + `drm_syncobj`, `QUERY_OP_CAPS`, v0.2-peer rejection (`-ENODEV`), 100% negative security rejections, 100-cycle seeded randomized-phase `SIGKILL` zero-leak stress, and mid-flight QMP `device_del` surprise removal with 0 oops/WARN/leaks/post-`DL_Down` IRQs. |
| **AC-C3-1** | `C3` | Dual transport parity & reusable DMA staging pool | Identical `libuncp` vertical slice + graph + fence + negative error tests pass on both `ipc://` and `/dev/accel/accel0`; configurable `--ram-mb` (up to `1024 MB`) works in `uncp_dev_ipc.c`; reusable `4 MB` staging pool completes `>= 64` sequential transfers totaling `> 32 MB` with zero `-ENOMEM` and zero leaked bytes on `uncp_close`. |
| **AC-C4-1** | `C4` | Pinned upstream `llama.cpp` `ggml-uncp` & scaled-RoPE mapping | Pinned `llama.cpp` SHA in `locks/stage2c-inputs.json`; `supports_op()` queries `0x0D` and maps `GGML_OP_ROPE` per Section 4.1 (rejecting `MROPE`/`VISION` explicitly); upstream `test-backend-ops` passes 100% of advertised `(op, dtype)` cases (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`) including scaled RoPE modes. |
| **AC-C5-1** | `C5` | Real LLM inference, 0% compute fallback & dual logit parity (amended `2026-12-26`, `C10`) | Pinned `SmolLM2-135M-Instruct Q8_0` SHA-256 in `locks/stage2c-inputs.json` (`211 Q8_0 + 61 F32 = 272/272` native UNCP v0.3 tensors; `Q4_K_M` emits `166 Q5_0` tensors due to `576 % 256 != 0`); isolated CPU-only `ggml-cpu` build reporting two distinct 5×32 (`160`-token) outcomes: (1) normative `mathematical_fp32_parity` against bit-exact losslessly dequantized `CPU_F32` reference (top-1 match `>= 157/160` = `>= 98.125%`, per-token min cosine `>= 0.9999`, mean `>= 0.99995`, `KL(P_cpu || P_uncp)` (`eps=1e-12, T=1.0`) mean `<= 1e-4` & max `<= 5e-4`, zero `NaN`/`Inf`, 0% compute-op fallback on strict non-compute allowlist, poisoned-future causal-mask & kernel-mutation kill checks pass), and (2) `upstream_same_gguf_comparison` against same-SHA-256 `CPU_Q8` (plus `CPU_F32` vs `CPU_Q8`, retaining original diagnostic in `reviews/stage2c-c5/runs/20261222T144514Z_p1_qa/`); full 7-dim §7.4.1 report + `summary_tier` with `measured_tok_s == null`; QEMU `/dev/accel/accel0` deterministic 2-layer `SmolLM2-135M` parity check (`1` prompt of `16` tokens + `4` decode tokens, timeout `<= 600 s`) reporting both outcomes and passing the same `CPU_F32` cosine/KL bar. |
| **AC-C6-1** | `C6` | Sanitizers, 5× `libFuzzer` & cross-arch `qemu-user` | 0 ASan/UBSan/LSan findings (`Q1`–`Q7` + `C0`–`C5`) and 0 TSan findings; 5 `libFuzzer` targets (`fuzz_bar0_sqe`, `fuzz_sgl_dma`, `fuzz_graph_kv`, `fuzz_rope_scale`, `fuzz_drm_ioctl_validate`, `-max_len=8192 -timeout=5 -seed=2026`, `>= 1M` execs each) with saved corpora & 0 crashes/leaks; cross-compiled `aarch64` & `riscv64` conformance passes under `qemu-aarch64`/`qemu-riscv64`. |
| **AC-C7-1** | `C7` | Reproducible Vendor SDK | Deterministic `dist/uncp-v0.3-sdk.tar.gz` with `MANIFEST.sha256` and `locks/stage2c-inputs.json`; clean-room `/tmp` unpack passes `sdk/verify_sdk.sh` with zero references to source repo. |
| **AC-C8-1** | `C8` | Consolidation & Final Acceptance Gate | Updated traceability matrix, vendor guide, model audit, `docs/stage2c-verification-report.md`; full suite green; zero unresolved `DEFERRED` items; Fresh Final Acceptance Referee `PASS`. |
| **AC-C10-1** | `C10` | Calder review corrective pass & SDK re-freeze | Fixes `0x0C` compact capability query on device + `DRM_IOCTL_UNCP_QUERY_OP_SUPPORT` (`0x08`) + DRM transport with independent expected-mask and reserved-bit tests; resolves C5 baseline amendment with dual 160-token outcomes; synchronizes mid-flight surprise removal (`active_reqs_at_dead >= 1`, `active_dma_at_dead >= 1`, `post_quiesce_irqs == 0`, `leaked_dma == 0`) and hardened 100-cycle `SIGKILL` assertions; preserves NTK-equiv & Llama-3 `C4` fixtures + `32K`/`131K` FP64 checks (`18/18`); expands `C0` to 5 dtypes × 4 offsets + HF golden vectors + 5 RoPE mutations; fixes `*in_sqe` null-guard order; adds `llvm-cov` fuzz reachability + `ggml-uncp` TSan; adds `UNCP_RELEASE_QUALIFY=1` fresh-evidence gate; reconciles `C9` ledger; rebuilds/verifies Vendor SDK; Fresh Final Acceptance Referee `PASS`. |

---

## 6. Dependency-Ordered Work Packages & Complete File Map

1. **`C0`:** `uncp-v0.3.md`, `include/uncp_abi.h`, `device/uncp_pci_dev.h`, `device/uncp_graph.h`, `device/uncp_ops.{h,c}`, `device/uncp_graph.c`, `device/uncp_pci_dev.c`, `device/uncp_dev_ipc.c`, `runtime/libuncp.{h,c}`, `driver/linux/uncp_accel.c`, `qemu/hw/misc/uncp_pci.c`, `conformance/{abi_spec,golden_fixtures,numerical_oracles,model_audit,mutation_suite}.py`, `tests/test_c0_rope_scaling_v03.py`, version updates in `tests/test_{conformance_foundations,q2_vertical_slice,q4_dynamic_graphs,q5_model_coverage,q7_full_conformance}.py`.
2. **`C1`:** `docker/Dockerfile.qemu`, `locks/stage2c-inputs.json`, `qemu/hw/misc/uncp_pci.c`, `scripts/vm/run_qemu_c1.py`, `tests/test_c1_qemu_integration.py`.
3. **`C2`:** `include/uapi/drm/uncp_drm.h`, `driver/linux/{uncp_accel.c,Makefile}`, `tests/guest/test_uncp_driver.c`, `tests/test_c2_linux_driver.py`.
4. **`C3`:** `runtime/{libuncp.h,libuncp.c,uncp_transport_ipc.c,uncp_transport_drm.c,uncp_vertical_slice.c}`, `tests/test_c3_libuncp_transports.py`.
5. **`C4`:** `docker/Dockerfile.ggml`, `backends/ggml-uncp/*`, `scripts/fetch_llama_cpp.sh`, `tests/test_c4_ggml_backend.py`.
6. **`C5`:** `scripts/eval/{run_model_parity.py,compare_logits.cpp}`, `tests/test_c5_real_model_inference.py`.
7. **`C6`:** `docker/Dockerfile.security`, `fuzz/*`, portability fixes if uncovered, `tests/test_c6_hardening.py`.
8. **`C7`:** `scripts/build_sdk.sh`, `sdk/{verify_sdk.sh,README.md,MANIFEST.sha256}`, `tests/test_c7_vendor_sdk.py`.
9. **`C8`:** `docs/{traceability-matrix.md,vendor-implementation-guide.md,model-graph-audit.md,stage2c-verification-report.md}`.
10. **`C10`:** `include/uapi/drm/uncp_drm.h`, `device/{uncp_ops.h,uncp_ops.c,uncp_pci_dev.c}`, `driver/linux/uncp_accel.c`, `runtime/{uncp_transport_drm.c,uncp_transport_ipc.c}`, `backends/ggml-uncp/ggml-uncp.cpp`, `fuzz/fuzz_sgl_dma.c`, `conformance/{golden_fixtures.py,mutation_suite.py}`, `scripts/eval/run_model_parity.py`, `scripts/vm/run_qemu_c5.py`, `scripts/security/run_c6_hardening.py`, `Makefile`, `sdk/README.md`, `docs/*.md`, `tests/guest/{test_c3_parity.c,test_uncp_driver.c}`, `tests/{test_c0_rope_scaling_v03.py,test_c2_linux_driver.py,test_c3_libuncp_transports.py,test_c4_rope_and_caps.cpp,test_c4_ggml_backend.py,test_c5_real_model_inference.py,test_c6_ggml_tsan.cpp,test_c6_hardening.py,test_q3_semantics_and_quant.py}`.

---

## 7. Reproducibility & Provenance Plan

- **External Dependency Lockfile:** `locks/stage2c-inputs.json` (created in `C1`–`C5` before building/running each external dependency) records exact Git commit SHAs and SHA-256 digests for QEMU 8.2, Linux 6.8, BusyBox, Docker base images (`@sha256:...`), `llama.cpp`, and `SmolLM2-135M-Instruct Q8_0` (and optional `Qwen2.5-0.5B-Instruct`).
- **Deterministic Seeds:** Conformance fuzzer seed `2026`, `libFuzzer` seed `2026`, randomized `SIGKILL` phase seed `2026`, greedy decoding (`temperature=0`).
- **Gate Enforcement:** External `hostile-scientific-review` skill enforcer (`$HOME/.gemini/skills/hostile-scientific-review/scripts/gate_enforcer.py`, outside the product repository) computes binding `computed_verdict` for every gate (`reviews/stage2c-<wp>/`) followed by a Fresh Final Acceptance Referee.

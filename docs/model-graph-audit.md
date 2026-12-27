# UNCP v0.3 Model-to-UNCP Graph Coverage Audit & Real-Model Parity (Q5, C0, C4, C5)

**Work Packages:** Stage 2B `Q5` (`4627b18`) + Stage 2C `C0` (`cc3f682`), `C4` (`ed3bcdf`), `C5` (`e4680cf`)  
**Audited Specification:** [uncp-v0.3.md](../uncp-v0.3.md) (`0x20–0x2E` `UNCP_LLM_V1`, `0x0D OP_ADMIN_QUERY_OP_CAPS`, v0.3 parameterized RoPE scaling)  
**Reproducible Audit Module:** [conformance/model_audit.py](../conformance/model_audit.py)  
**Verification Suites:** [tests/test_q5_model_coverage.py](../tests/test_q5_model_coverage.py) | [tests/test_c0_rope_scaling_v03.py](../tests/test_c0_rope_scaling_v03.py) | [tests/test_c4_ggml_backend.py](../tests/test_c4_ggml_backend.py) | [tests/test_c5_real_model_inference.py](../tests/test_c5_real_model_inference.py)

---

## 1. Pinned Flagship Model Configurations

All four representative architectures were audited across both **prefill** (`seq_len = 512`) and **autoregressive decode** (`seq_len = 1`) paths with `BF16` activations and `GGUF_Q4_K` / `MXFP4` weights, including active UNCP v0.3 RoPE scaling descriptors:

| Model Key | Canonical HF Class | Layers | Attention Topology | FFN / MoE Topology | RoPE Scaling Coverage (v0.3) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `llama3_3_70b` | `LlamaForCausalLM` | 80 dense | GQA `64Q / 8KV`, `D=128`, RoPE | Dense SwiGLU (`ffn=28672`) | `UNCP_ROPE_SCALE_LLAMA3` (mode `3`) |
| `qwen3_32b` | `Qwen3ForCausalLM` | 64 dense | GQA `64Q / 8KV`, `D=128`, **per-head QK-RMSNorm**, RoPE | Dense SwiGLU (`ffn=25600`) | `UNCP_ROPE_SCALE_NONE` / `YARN` |
| `qwen3_235b_a22b` | `Qwen3MoeForCausalLM` | 94 MoE | GQA `64Q / 4KV`, `D=128`, **per-head QK-RMSNorm**, RoPE | **128 experts, top-8**, `moe_ffn=1536`, renorm softmax | `UNCP_ROPE_SCALE_NONE` / `YARN` |
| `deepseek_v3_671b` | `DeepseekV3ForCausalLM` | 3 dense + 58 MoE | **MLA** (Unabsorbed prefill `qk=192, v=128`; Absorbed decode `kv_lora=512, rope=64`) | **256 routed + 1 shared expert**, top-8 (`n_group=8, topk_group=4`), **biased sigmoid + `route_scale`** | `UNCP_ROPE_SCALE_YARN` (mode `4`, linear `attn_factor`) |

---

## 2. Gaps Exposed in Original 12-Op Profile & Justified Resolutions

1. **MoE Expert Dispatch & Grouped Matmul (`0x2C OP_MOE_GROUPED_GEMM`):** Indexes `[num_experts, N, K]` weight banks by `expert_indices[M, top_k]` for `gate_proj`, `up_proj`, and `down_proj`.
2. **MoE Weighted Combine & Shared Expert Residual (`0x2D OP_MOE_COMBINE`):** Computes `sum_r topk_weights[t, r] * expert_out[t, r, :]` with optional `shared_out` residual fusion.
3. **DeepSeek-V3 Aux-Loss-Free Routing (`0x2A OP_MOE_ROUTE` extension):** Adds `router_bias` to sigmoid selection scores only (gathering unbiased scores for output weights), with grouped top-k (`n_group=8, topk_group=4`) and `route_scale`.
4. **DeepSeek-V3 MLA Prefill vs. Decode Execution (`0x2C FIXED_BATCH_EXPERTS=1` + `0x2E OP_TENSOR_CONCAT`):** Zero-transpose row-major execution for both unabsorbed prefill (`qk_dim=192 != v_dim=128`) and absorbed decode (`qk_dim=576 != v_dim=512`).
5. **Per-Head QK-RMSNorm (`0x22 OP_RMS_NORM`):** Rank `2..4` normalized along `dims[rank-1]` for Qwen3 `[B, S, H, D]` Q/K normalization.
6. **Parameterized RoPE Scaling (Closed in Stage 2C `C0`, `cc3f682`):** Added graph-only 32-byte `struct uncp_rope_scale_params` (`magic = 0x52504355U`, `UNCP_ROPE_FLAG_SCALED = (1U << 3)`), 6 canonical FP64 modes (`0=NONE`, `1=LINEAR`, `2=NTK`, `3=LLAMA3`, `4=YARN` with `theta > 1.0`, `5=FREQ_FACTORS`), precomputed linear `attn_factor`, `k == 0` in-place aliasing restriction, and `op_feature_flags = 0xFFU` for `0x24 OP_ROPE`.

---

## 3. Granular Capability Discovery (`0x0D OP_ADMIN_QUERY_OP_CAPS`)

`0x0D OP_ADMIN_QUERY_OP_CAPS` emits the extensible 256-byte `struct uncp_op_cap_desc` (`struct_ver = 0x0002U`) over DMA/SGL so `libuncp` and `ggml-uncp` check dtype tuple, rank, axis bounds, dynamic flags (`PAGED_KV`), and feature bits (including `0x24 OP_ROPE` bits `[7:0] = 0xFFU`) before `OP_GRAPH_COMPILE`.

---

## 4. Reproducible Flagship Model-to-UNCP Coverage Matrix

Verified live against `struct uncp_op_cap_desc` queried from compiled C11 `uncp-devd` (`tests/test_q5_model_coverage.py` and `tests/test_c0_rope_scaling_v03.py`):

| Model | Mode | Total Op Instances / Step | Native Op Instances | Fallback Cuts | Native Coverage |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `llama3_3_70b` | `prefill` | 1,203 | 1,203 | 0 | **100.0%** |
| `llama3_3_70b` | `decode` | 1,203 | 1,203 | 0 | **100.0%** |
| `qwen3_32b` | `prefill` | 1,091 | 1,091 | 0 | **100.0%** |
| `qwen3_32b` | `decode` | 1,091 | 1,091 | 0 | **100.0%** |
| `qwen3_235b_a22b` | `prefill` | 1,883 | 1,883 | 0 | **100.0%** |
| `qwen3_235b_a22b` | `decode` | 1,883 | 1,883 | 0 | **100.0%** |
| `deepseek_v3_671b` | `prefill` | 1,751 | 1,751 | 0 | **100.0%** |
| `deepseek_v3_671b` | `decode` | 1,751 | 1,751 | 0 | **100.0%** |

---

## 5. Real-Model GGML Integration Evidence (`C4` & `C5`)

### 5.1 `SmolLM2-135M-Instruct-Q8_0.gguf` Tensor Compatibility
- **Selected Model (Apache-2.0):** `SmolLM2-135M-Instruct-Q8_0.gguf` (SHA-256 `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`, `144,811,360` bytes, `locks/stage2c-inputs.json`).
- **Native Tensor Coverage:** `211 Q8_0 + 61 F32 = 272/272` (`100.0%`) tensors map natively to frozen UNCP v0.3 `enum uncp_dtype`.
- **Why `Q4_K_M` Was Excluded:** `SmolLM2-135M` has `embedding_length = 576` (`576 % 256 = 64 != 0`), causing `llama.cpp`'s `Q4_K_M` quantizer to emit `166 Q5_0` tensors outside the frozen UNCP v0.3 `enum uncp_dtype`.
- **Parity Reference Baseline (Dual Reporting, `C10` Amendment `2026-12-26`):** Upstream `ggml-cpu` dynamically quantizes FP32 activations on-the-fly to `Q8_0` (`ggml_vec_dot_q8_0_q8_0`), causing greedy-decode trajectory divergence on `p1_qa` (`UNCP_Q8` vs `CPU_Q8`: `155/160`, `min_cosine = 0.18787782105758505`, `max_kl = 16.383157556844477`; control `CPU_F32` vs `CPU_Q8`: `155/160`, `min_cosine = 0.1878534002262736`, `max_kl = 24.177553854830006`). Comparing `UNCP_Q8` (weight-only dequantization, exact FP32 activations) against losslessly dequantized `CPU_F32` isolates exact backend correctness:
  - Full 30-layer `ipc://` (`5 × 32 = 160` tokens, `mathematical_fp32_parity`): `top1 = 160/160`, `min_cosine = 0.9999992678206379`, `mean_kl = 1.7610598637996866e-07`, `max_kl = 4.356378198857929e-06`, `cpu_compute_fallback_ops = 0`, `host_fallback_cuts = 0`.
  - 2-layer QEMU `/dev/accel/accel0` (`16` prompt + `4` decode tokens): `mathematical_fp32_parity` `top1 = 4/4`, `min_cosine = 0.9999999999916125`, `max_kl = 1.8856155225940395e-10`, `cpu_compute_fallback_ops = 0`; `upstream_same_gguf_comparison` `max_kl = 0.0005474187603160541` (`passes_original_numerical_thresholds = false`).

### 5.2 `ggml-uncp` `GGML_OP_ROPE` Scope Boundary
- **Supported & Verified (`18/18` cases against independent FP64 reference):** 10 cases at `pos=128` (`NORM`/`NEOX`, standalone `attn_factor`, `LINEAR` PI, truncated/untruncated `YARN` with `mscale = 1 + 0.1 * ln(1 / freq_scale)`, `FREQ_FACTORS`, `FREQ_FACTORS + YARN`, `ntk_equiv_128`, `llama3_ff_128`: `uncp_vs_fp64 <= 1.967e-6`, `uncp_vs_cpu <= 2.5153e-5`), plus 4 cases at `pos=32768` (`uncp_vs_fp64 <= 3.58e-7` vs `ggml-cpu` drift up to `0.004595667`) and 4 cases at `pos=131072` (`uncp_vs_fp64 <= 7.45e-7` vs `ggml-cpu` drift up to `0.017587125`).
- **Explicitly Rejected (`supports_op() == false`, logged):** `GGML_ROPE_TYPE_MROPE`/`IMROPE`, `GGML_ROPE_TYPE_VISION`, `n_offs != 0`, partial `0.0f < ext_factor < 1.0f`, and `attn_factor <= 0.0f`.

### 5.3 Two-Layer `GGML_OP_CONT` Node Accounting & Conservation Invariant
- `scripts/eval/compare_logits.cpp` and `scripts/eval/run_model_parity.py` classify `CONT` in `STRICT_META_ALLOWLIST` (`{"NONE", "VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE", "CONT"}`) so non-arithmetic layout materialization is separated from compute fallback (`cpu_compute_fallback_ops == 0`).
- `backends/ggml-uncp/ggml-uncp.cpp` executes `GGML_OP_CONT` natively on the UNCP device via `exec_cpy_dup_cont` (`UNCP_OP_MEM_COPY_D2D`), so `plugin_stats.total_meta_nodes` counts only zero-command alias nodes (`NONE`, `VIEW`, `RESHAPE`, `PERMUTE`, `TRANSPOSE`) while `plugin_stats.total_compute_nodes` counts every device-dispatched node including `CONT`.
- `reconcile_node_accounting()` enforces exact conservation and per-op histogram bijection on every prompt: IPC `34,752` scheduled nodes (`20,352` arithmetic + `960` `CONT` = `21,312` `total_compute_nodes`; `14,400 - 960 = 13,440` `total_meta_nodes`) and QEMU 2-layer `312` scheduled nodes (`192` + `8` `CONT` = `200` `total_compute_nodes`; `120 - 8 = 112` `total_meta_nodes`).

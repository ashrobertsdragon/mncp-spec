# UNCP v0.2 Model-to-UNCP Graph Coverage Audit & Granular Capability Discovery (Q5)

**Work Package:** Stage 2B Q5 (`Q5.1` + `Q5.2`)  
**Audited Specification:** [uncp-v0.2.md](../uncp-v0.2.md) (`0x20–0x2E` `UNCP_LLM_V1` + `0x0D OP_ADMIN_QUERY_OP_CAPS`)  
**Reproducible Audit Module:** [conformance/model_audit.py](../conformance/model_audit.py)  
**Verification Suite:** [tests/test_q5_model_coverage.py](../tests/test_q5_model_coverage.py)

---

## 1. Pinned Flagship Model Configurations

All four representative architectures were audited across both **prefill** (`seq_len = 512`) and **autoregressive decode** (`seq_len = 1`) paths with `BF16` activations and `GGUF_Q4_K` / `MXFP4` weights:

| Model Key | Canonical HF Class | Layers | Attention Topology | FFN / MoE Topology |
| :--- | :--- | :---: | :--- | :--- |
| `llama3_3_70b` | `LlamaForCausalLM` | 80 dense | GQA `64Q / 8KV`, `D=128`, RoPE | Dense SwiGLU (`ffn=28672`) |
| `qwen3_32b` | `Qwen3ForCausalLM` | 64 dense | GQA `64Q / 8KV`, `D=128`, **per-head QK-RMSNorm**, RoPE | Dense SwiGLU (`ffn=25600`) |
| `qwen3_235b_a22b` | `Qwen3MoeForCausalLM` | 94 MoE | GQA `64Q / 4KV`, `D=128`, **per-head QK-RMSNorm**, RoPE | **128 experts, top-8**, `moe_ffn=1536`, renorm softmax |
| `deepseek_v3_671b` | `DeepseekV3ForCausalLM` | 3 dense + 58 MoE | **MLA** (Unabsorbed prefill `qk=192, v=128`; Absorbed decode `kv_lora=512, rope=64`) | **256 routed + 1 shared expert**, top-8 (`n_group=8, topk_group=4`), **biased sigmoid + `route_scale`** |

---

## 2. Gaps Exposed in Original 12-Op Profile & Justified Resolutions

Auditing the real prefill and decode graphs against the original 12-op `UNCP_LLM_V1` (`0x20–0x2B`) profile exposed **5 concrete capability gaps** that would have forced silent or high-frequency CPU fallback on `qwen3_235b_a22b` and `deepseek_v3_671b`:

1. **MoE Expert Dispatch & Grouped Matmul (`0x2C OP_MOE_GROUPED_GEMM`):** `OP_MOE_ROUTE` only produced `(topk_weights, topk_indices)`; there was no primitive to index `[num_experts, N, K]` weight banks by `expert_indices[M, top_k]` for `gate_proj`, `up_proj`, and `down_proj`.
2. **MoE Weighted Combine & Shared Expert Residual (`0x2D OP_MOE_COMBINE`):** No primitive existed to compute `sum_r topk_weights[t, r] * expert_out[t, r, :]` with optional `shared_out` residual fusion.
3. **DeepSeek-V3 Aux-Loss-Free Routing (`0x2A OP_MOE_ROUTE` extension):** DeepSeek-V3 adds `router_bias` to sigmoid selection scores *only* (gathering unbiased sigmoid scores for output weights), uses grouped top-k (`n_group=8, topk_group=4`), and multiplies output weights by `route_scale`.
4. **DeepSeek-V3 MLA Prefill vs. Decode Execution (`0x2C FIXED_BATCH_EXPERTS=1` + `0x2E OP_TENSOR_CONCAT`):**
   - **Prefill (`S > 1`):** Uses **unabsorbed MLA** (`q_b_nope_proj`, `q_b_pe_proj`, and `kv_b_proj` via `OP_GEMM`) + `OP_TENSOR_CONCAT` + `OP_SDPA` (`qk_dim=192 != v_dim=128`), keeping all `[B, S, H, D]` tensors strictly contiguous row-major with **zero `[S, H, D] <-> [H, S, D]` transposes**.
   - **Decode (`S = 1`):** `[1, H, D]` and `[H, 1, D]` have identical contiguous memory layout; `W_UK` and `W_UV` execute via `OP_MOE_GROUPED_GEMM` (`FIXED_BATCH_EXPERTS=1`) with **zero transposes** and `OP_TENSOR_CONCAT` + `OP_SDPA` (`qk_dim=576 != v_dim=512`).
5. **Per-Head QK-RMSNorm Clarification (`0x22 OP_RMS_NORM`):** Explicitly documented rank `2..4` support normalized along the innermost axis `dims[rank-1]` for Qwen3 `[B, S, H, D]` Q/K normalization.

---

## 3. Granular Capability Discovery (`0x0D OP_ADMIN_QUERY_OP_CAPS`)

`OP_ADMIN_QUERY_OP_SUPPORT` (`0x0C`) returned a 64-bit bitmask that could not express per-axis limits, alignment, layout/strided support, quantization block masks, or opcode-specific features (e.g., `HAS_ROUTER_BIAS`, `FIXED_BATCH_EXPERTS`, `INPUT_PER_TOPK`).  
`0x0D OP_ADMIN_QUERY_OP_CAPS` writes an extensible 256-byte `struct uncp_op_cap_desc` via DMA (or SGL), allowing `libuncp` / `ggml-uncp` to verify **every** node's dtype tuple, rank, axis bounds, dynamic flags (`PAGED_KV`), and feature bits **before** `OP_GRAPH_COMPILE`.

---

## 4. Reproducible Model-to-UNCP Coverage Matrix

Verified live against `struct uncp_op_cap_desc` queried from compiled C11 `build/uncp-devd` (`tests/test_q5_model_coverage.py`):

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

> **Scope Note:** Non-standard RoPE frequency scaling (e.g., Llama-3 YaRN/NTK scaling factors) is supported without new opcodes by passing precomputed host `pos_ids` or future scaling profile extensions; standard base-`theta` RoPE executes natively via `0x24 OP_ROPE`.

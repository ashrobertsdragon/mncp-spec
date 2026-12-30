"""Reproducible real-world LLM computational graph audit against UNCP v0.2 capabilities (Q5.1-Q5.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .abi_spec import (
    DTYPE_BF16,
    DTYPE_FP16,
    DTYPE_FP32,
    DTYPE_GGUF_Q4_K,
    DTYPE_GGUF_Q8_0,
    DTYPE_INT32,
    DTYPE_MXFP4,
    DTYPE_UINT32,
    OP_ACT,
    OP_ELEMWISE,
    OP_EMBED_LOOKUP,
    OP_GEMM,
    OP_GEMV,
    OP_MOE_COMBINE,
    OP_MOE_GROUPED_GEMM,
    OP_MOE_ROUTE,
    OP_RMS_NORM,
    OP_ROPE,
    OP_SDPA,
    OP_TENSOR_CONCAT,
    ROPE_CAP_SCALE_LLAMA3,
    ROPE_CAP_SCALE_YARN,
    UNCP_OP_CAP_DESC_LAYOUT,
)

OP_NAMES: dict[int, str] = {
    OP_GEMM: "OP_GEMM",
    OP_GEMV: "OP_GEMV",
    OP_RMS_NORM: "OP_RMS_NORM",
    OP_ROPE: "OP_ROPE",
    OP_SDPA: "OP_SDPA",
    OP_ACT: "OP_ACT",
    OP_EMBED_LOOKUP: "OP_EMBED_LOOKUP",
    OP_ELEMWISE: "OP_ELEMWISE",
    OP_MOE_ROUTE: "OP_MOE_ROUTE",
    OP_MOE_GROUPED_GEMM: "OP_MOE_GROUPED_GEMM",
    OP_MOE_COMBINE: "OP_MOE_COMBINE",
    OP_TENSOR_CONCAT: "OP_TENSOR_CONCAT",
}


@dataclass(frozen=True)
class ModelConfig:
    """Canonical architectural hyperparameters for a flagship LLM."""

    name: str
    hf_arch: str
    num_layers: int
    dense_layers: int
    moe_layers: int
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    qk_head_dim: int
    v_head_dim: int
    vocab_size: int
    ffn_dim: int
    has_qk_norm: bool
    is_mla: bool
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_dim: int
    qk_rope_dim: int
    num_experts: int
    top_k: int
    moe_ffn_dim: int
    has_shared_expert: bool
    shared_ffn_dim: int
    n_group: int
    topk_group: int
    has_router_bias: bool


MODEL_CONFIGS: dict[str, ModelConfig] = {
    "llama3_3_70b": ModelConfig(
        name="llama3_3_70b",
        hf_arch="LlamaForCausalLM",
        num_layers=80,
        dense_layers=80,
        moe_layers=0,
        hidden_size=8192,
        num_q_heads=64,
        num_kv_heads=8,
        qk_head_dim=128,
        v_head_dim=128,
        vocab_size=128256,
        ffn_dim=28672,
        has_qk_norm=False,
        is_mla=False,
        q_lora_rank=0,
        kv_lora_rank=0,
        qk_nope_dim=0,
        qk_rope_dim=0,
        num_experts=0,
        top_k=0,
        moe_ffn_dim=0,
        has_shared_expert=False,
        shared_ffn_dim=0,
        n_group=0,
        topk_group=0,
        has_router_bias=False,
    ),
    "qwen3_32b": ModelConfig(
        name="qwen3_32b",
        hf_arch="Qwen3ForCausalLM",
        num_layers=64,
        dense_layers=64,
        moe_layers=0,
        hidden_size=5120,
        num_q_heads=64,
        num_kv_heads=8,
        qk_head_dim=128,
        v_head_dim=128,
        vocab_size=151936,
        ffn_dim=25600,
        has_qk_norm=True,
        is_mla=False,
        q_lora_rank=0,
        kv_lora_rank=0,
        qk_nope_dim=0,
        qk_rope_dim=0,
        num_experts=0,
        top_k=0,
        moe_ffn_dim=0,
        has_shared_expert=False,
        shared_ffn_dim=0,
        n_group=0,
        topk_group=0,
        has_router_bias=False,
    ),
    "qwen3_235b_a22b": ModelConfig(
        name="qwen3_235b_a22b",
        hf_arch="Qwen3MoeForCausalLM",
        num_layers=94,
        dense_layers=0,
        moe_layers=94,
        hidden_size=4096,
        num_q_heads=64,
        num_kv_heads=4,
        qk_head_dim=128,
        v_head_dim=128,
        vocab_size=151936,
        ffn_dim=0,
        has_qk_norm=True,
        is_mla=False,
        q_lora_rank=0,
        kv_lora_rank=0,
        qk_nope_dim=0,
        qk_rope_dim=0,
        num_experts=128,
        top_k=8,
        moe_ffn_dim=1536,
        has_shared_expert=False,
        shared_ffn_dim=0,
        n_group=0,
        topk_group=0,
        has_router_bias=False,
    ),
    "deepseek_v3_671b": ModelConfig(
        name="deepseek_v3_671b",
        hf_arch="DeepseekV3ForCausalLM",
        num_layers=61,
        dense_layers=3,
        moe_layers=58,
        hidden_size=7168,
        num_q_heads=128,
        num_kv_heads=1,
        qk_head_dim=192,
        v_head_dim=128,
        vocab_size=129280,
        ffn_dim=18432,
        has_qk_norm=False,
        is_mla=True,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_dim=128,
        qk_rope_dim=64,
        num_experts=256,
        top_k=8,
        moe_ffn_dim=2048,
        has_shared_expert=True,
        shared_ffn_dim=2048,
        n_group=8,
        topk_group=4,
        has_router_bias=True,
    ),
}


@dataclass(frozen=True)
class ModelOpSpec:
    """Single node instance in an explicit model computational graph."""

    stage: str
    opcode: int
    count: int
    src_dtype: int
    dst_dtype: int
    wt_dtype: int
    accum_dtype: int
    dims: tuple[int, ...]
    required_feature_mask: int = 0
    requires_paged_kv: bool = False
    activation_xfer_bytes: int = 0


@dataclass(frozen=True)
class ModelAuditReport:
    """Result of auditing a model graph against queried device capability descriptors."""

    model_name: str
    mode: str
    total_op_instances: int
    native_op_instances: int
    fallback_op_instances: int
    native_coverage_pct: float
    unsupported_nodes: tuple[str, ...]
    estimated_fallback_xfer_bytes: int


def decode_op_cap_desc(raw: bytes) -> dict[str, Any]:
    """Unpack 256-byte struct uncp_op_cap_desc from little-endian wire bytes."""
    unpacked = UNCP_OP_CAP_DESC_LAYOUT.packer.unpack(raw)
    return {
        "magic": unpacked[0],
        "struct_ver": unpacked[1],
        "desc_bytes": unpacked[2],
        "opcode": unpacked[3],
        "supported": unpacked[4],
        "max_rank": unpacked[5],
        "layout_flags": unpacked[6],
        "min_buf_align_bytes": unpacked[7],
        "min_stride_align": unpacked[8],
        "dynamic_cap_flags": unpacked[9],
        "max_dims": (unpacked[10], unpacked[11], unpacked[12], unpacked[13]),
        "max_batch_size": unpacked[14],
        "quant_block_mask": unpacked[15],
        "src_dtype_mask": unpacked[16],
        "dst_dtype_mask": unpacked[17],
        "wt_dtype_mask": unpacked[18],
        "accum_dtype_mask": unpacked[19],
        "op_feature_flags": unpacked[20],
        "reserved": unpacked[21],
    }


def build_model_graph_ops(
    model_name: str,
    mode: str,
    wt_dtype: int = DTYPE_GGUF_Q4_K,
    act_dtype: int = DTYPE_BF16,
    seq_len: int | None = None,
    kv_len: int = 2048,
) -> list[ModelOpSpec]:
    """Construct exact per-model prefill or decode computational graph operation specs."""
    cfg = MODEL_CONFIGS[model_name]
    s_len = (512 if mode == "prefill" else 1) if seq_len is None else seq_len
    if mode not in ("prefill", "decode"):
        raise ValueError(f"Unsupported mode: {mode}")
    mm_op = OP_GEMV if s_len == 1 else OP_GEMM
    b_elem = 2 if act_dtype in (DTYPE_BF16, DTYPE_FP16) else 4
    ops: list[ModelOpSpec] = []

    ops.append(
        ModelOpSpec(
            stage="embed",
            opcode=OP_EMBED_LOOKUP,
            count=1,
            src_dtype=wt_dtype,
            dst_dtype=act_dtype,
            wt_dtype=DTYPE_INT32,
            accum_dtype=DTYPE_FP32,
            dims=(s_len, cfg.hidden_size),
            activation_xfer_bytes=s_len * cfg.hidden_size * b_elem,
        )
    )

    def _add_dense_ffn(layers: int) -> None:
        if layers == 0:
            return
        ops.append(
            ModelOpSpec(
                stage="ffn_gate_up_proj",
                opcode=mm_op,
                count=layers * 2,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=wt_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.ffn_dim, cfg.hidden_size),
                required_feature_mask=0x02,
                activation_xfer_bytes=s_len * cfg.ffn_dim * b_elem,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="ffn_swiglu",
                opcode=OP_ACT,
                count=layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=act_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.ffn_dim),
                required_feature_mask=(1 << 4),
                activation_xfer_bytes=s_len * cfg.ffn_dim * b_elem,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="ffn_down_proj",
                opcode=mm_op,
                count=layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=wt_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.hidden_size, cfg.ffn_dim),
                required_feature_mask=0x02,
                activation_xfer_bytes=s_len * cfg.hidden_size * b_elem,
            )
        )

    def _add_moe_ffn(layers: int) -> None:
        if layers == 0:
            return
        ops.append(
            ModelOpSpec(
                stage="moe_router_proj",
                opcode=mm_op,
                count=layers,
                src_dtype=act_dtype,
                dst_dtype=DTYPE_FP32,
                wt_dtype=act_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.num_experts, cfg.hidden_size),
                required_feature_mask=0x02,
                activation_xfer_bytes=s_len * cfg.num_experts * 4,
            )
        )
        route_feat = 0x01
        if cfg.has_router_bias:
            route_feat |= 0x06
        ops.append(
            ModelOpSpec(
                stage="moe_route",
                opcode=OP_MOE_ROUTE,
                count=layers,
                src_dtype=DTYPE_FP32,
                dst_dtype=DTYPE_FP32,
                wt_dtype=DTYPE_FP32,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.num_experts),
                required_feature_mask=route_feat,
                activation_xfer_bytes=s_len * cfg.top_k * 8,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="moe_expert_gate_up",
                opcode=OP_MOE_GROUPED_GEMM,
                count=layers * 2,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=wt_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.moe_ffn_dim, cfg.hidden_size),
                required_feature_mask=0x02,
                activation_xfer_bytes=s_len * cfg.top_k * cfg.moe_ffn_dim * b_elem,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="moe_expert_swiglu",
                opcode=OP_ACT,
                count=layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=act_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.top_k, cfg.moe_ffn_dim),
                required_feature_mask=(1 << 4),
                activation_xfer_bytes=s_len * cfg.top_k * cfg.moe_ffn_dim * b_elem,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="moe_expert_down",
                opcode=OP_MOE_GROUPED_GEMM,
                count=layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=wt_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.hidden_size, cfg.moe_ffn_dim),
                required_feature_mask=(0x02 | (1 << 5)),
                activation_xfer_bytes=s_len * cfg.top_k * cfg.hidden_size * b_elem,
            )
        )
        if cfg.has_shared_expert:
            ops.append(
                ModelOpSpec(
                    stage="moe_shared_gate_up",
                    opcode=mm_op,
                    count=layers * 2,
                    src_dtype=act_dtype,
                    dst_dtype=act_dtype,
                    wt_dtype=wt_dtype,
                    accum_dtype=DTYPE_FP32,
                    dims=(s_len, cfg.shared_ffn_dim, cfg.hidden_size),
                    required_feature_mask=0x02,
                    activation_xfer_bytes=s_len * cfg.shared_ffn_dim * b_elem,
                )
            )
            ops.append(
                ModelOpSpec(
                    stage="moe_shared_swiglu",
                    opcode=OP_ACT,
                    count=layers,
                    src_dtype=act_dtype,
                    dst_dtype=act_dtype,
                    wt_dtype=act_dtype,
                    accum_dtype=DTYPE_FP32,
                    dims=(s_len, cfg.shared_ffn_dim),
                    required_feature_mask=(1 << 4),
                    activation_xfer_bytes=s_len * cfg.shared_ffn_dim * b_elem,
                )
            )
            ops.append(
                ModelOpSpec(
                    stage="moe_shared_down",
                    opcode=mm_op,
                    count=layers,
                    src_dtype=act_dtype,
                    dst_dtype=act_dtype,
                    wt_dtype=wt_dtype,
                    accum_dtype=DTYPE_FP32,
                    dims=(s_len, cfg.hidden_size, cfg.shared_ffn_dim),
                    required_feature_mask=0x02,
                    activation_xfer_bytes=s_len * cfg.hidden_size * b_elem,
                )
            )
        ops.append(
            ModelOpSpec(
                stage="moe_combine",
                opcode=OP_MOE_COMBINE,
                count=layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=DTYPE_FP32,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.top_k, cfg.hidden_size),
                required_feature_mask=(0x01 if cfg.has_shared_expert else 0x00),
                activation_xfer_bytes=s_len * cfg.hidden_size * b_elem,
            )
        )

    ops.append(
        ModelOpSpec(
            stage="attn_norm_and_ffn_norm",
            opcode=OP_RMS_NORM,
            count=cfg.num_layers * 2 + 1,
            src_dtype=act_dtype,
            dst_dtype=act_dtype,
            wt_dtype=act_dtype,
            accum_dtype=DTYPE_FP32,
            dims=(s_len, cfg.hidden_size),
            activation_xfer_bytes=s_len * cfg.hidden_size * b_elem,
        )
    )

    if cfg.is_mla:
        ops.append(
            ModelOpSpec(
                stage="mla_q_a_proj",
                opcode=mm_op,
                count=cfg.num_layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=wt_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.q_lora_rank, cfg.hidden_size),
                required_feature_mask=0x02,
                activation_xfer_bytes=s_len * cfg.q_lora_rank * b_elem,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="mla_kv_a_proj",
                opcode=mm_op,
                count=cfg.num_layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=wt_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.kv_lora_rank + cfg.qk_rope_dim, cfg.hidden_size),
                required_feature_mask=0x02,
                activation_xfer_bytes=s_len * (cfg.kv_lora_rank + cfg.qk_rope_dim) * b_elem,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="mla_q_a_norm",
                opcode=OP_RMS_NORM,
                count=cfg.num_layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=act_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.q_lora_rank),
                activation_xfer_bytes=s_len * cfg.q_lora_rank * b_elem,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="mla_kv_a_norm",
                opcode=OP_RMS_NORM,
                count=cfg.num_layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=act_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.kv_lora_rank),
                activation_xfer_bytes=s_len * cfg.kv_lora_rank * b_elem,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="mla_q_b_nope_proj",
                opcode=mm_op,
                count=cfg.num_layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=wt_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.num_q_heads * cfg.qk_nope_dim, cfg.q_lora_rank),
                required_feature_mask=0x02,
                activation_xfer_bytes=s_len * cfg.num_q_heads * cfg.qk_nope_dim * b_elem,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="mla_q_b_pe_proj",
                opcode=mm_op,
                count=cfg.num_layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=wt_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.num_q_heads * cfg.qk_rope_dim, cfg.q_lora_rank),
                required_feature_mask=0x02,
                activation_xfer_bytes=s_len * cfg.num_q_heads * cfg.qk_rope_dim * b_elem,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="mla_rope_q_pe",
                opcode=OP_ROPE,
                count=cfg.num_layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=DTYPE_UINT32,
                accum_dtype=DTYPE_FP32,
                dims=(1, s_len, cfg.num_q_heads, cfg.qk_rope_dim),
                required_feature_mask=0x04 | ROPE_CAP_SCALE_YARN,
                activation_xfer_bytes=s_len * cfg.num_q_heads * cfg.qk_rope_dim * b_elem,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="mla_rope_k_pe",
                opcode=OP_ROPE,
                count=cfg.num_layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=DTYPE_UINT32,
                accum_dtype=DTYPE_FP32,
                dims=(1, s_len, 1, cfg.qk_rope_dim),
                required_feature_mask=0x04 | ROPE_CAP_SCALE_YARN,
                activation_xfer_bytes=s_len * cfg.qk_rope_dim * b_elem,
            )
        )
        if mode == "decode":
            ops.append(
                ModelOpSpec(
                    stage="mla_wuk_absorb_decode",
                    opcode=OP_MOE_GROUPED_GEMM,
                    count=cfg.num_layers,
                    src_dtype=act_dtype,
                    dst_dtype=act_dtype,
                    wt_dtype=act_dtype,
                    accum_dtype=DTYPE_FP32,
                    dims=(cfg.num_q_heads, s_len, cfg.kv_lora_rank),
                    required_feature_mask=(0x02 | (1 << 4)),
                    activation_xfer_bytes=cfg.num_q_heads * s_len * cfg.kv_lora_rank * b_elem,
                )
            )
            ops.append(
                ModelOpSpec(
                    stage="mla_concat_q",
                    opcode=OP_TENSOR_CONCAT,
                    count=cfg.num_layers,
                    src_dtype=act_dtype,
                    dst_dtype=act_dtype,
                    wt_dtype=act_dtype,
                    accum_dtype=DTYPE_FP32,
                    dims=(1, s_len, cfg.num_q_heads, cfg.kv_lora_rank + cfg.qk_rope_dim),
                    activation_xfer_bytes=s_len * cfg.num_q_heads * (cfg.kv_lora_rank + cfg.qk_rope_dim) * b_elem,
                )
            )
            ops.append(
                ModelOpSpec(
                    stage="mla_concat_kv",
                    opcode=OP_TENSOR_CONCAT,
                    count=cfg.num_layers,
                    src_dtype=act_dtype,
                    dst_dtype=act_dtype,
                    wt_dtype=act_dtype,
                    accum_dtype=DTYPE_FP32,
                    dims=(1, s_len, 1, cfg.kv_lora_rank + cfg.qk_rope_dim),
                    activation_xfer_bytes=s_len * (cfg.kv_lora_rank + cfg.qk_rope_dim) * b_elem,
                )
            )
            ops.append(
                ModelOpSpec(
                    stage="mla_absorbed_sdpa",
                    opcode=OP_SDPA,
                    count=cfg.num_layers,
                    src_dtype=act_dtype,
                    dst_dtype=act_dtype,
                    wt_dtype=act_dtype,
                    accum_dtype=DTYPE_FP32,
                    dims=(1, s_len, cfg.num_q_heads, cfg.kv_lora_rank + cfg.qk_rope_dim),
                    required_feature_mask=0x03,
                    requires_paged_kv=True,
                    activation_xfer_bytes=s_len * cfg.num_q_heads * cfg.kv_lora_rank * b_elem,
                )
            )
            ops.append(
                ModelOpSpec(
                    stage="mla_wuv_project_decode",
                    opcode=OP_MOE_GROUPED_GEMM,
                    count=cfg.num_layers,
                    src_dtype=act_dtype,
                    dst_dtype=act_dtype,
                    wt_dtype=act_dtype,
                    accum_dtype=DTYPE_FP32,
                    dims=(cfg.num_q_heads, s_len, cfg.v_head_dim),
                    required_feature_mask=(0x02 | (1 << 4)),
                    activation_xfer_bytes=cfg.num_q_heads * s_len * cfg.v_head_dim * b_elem,
                )
            )
        else:
            ops.append(
                ModelOpSpec(
                    stage="mla_kv_b_expand_prefill",
                    opcode=mm_op,
                    count=cfg.num_layers * 2,
                    src_dtype=act_dtype,
                    dst_dtype=act_dtype,
                    wt_dtype=wt_dtype,
                    accum_dtype=DTYPE_FP32,
                    dims=(s_len, cfg.num_q_heads * cfg.qk_nope_dim, cfg.kv_lora_rank),
                    required_feature_mask=0x02,
                    activation_xfer_bytes=s_len * cfg.num_q_heads * cfg.qk_nope_dim * b_elem,
                )
            )
            ops.append(
                ModelOpSpec(
                    stage="mla_concat_q_and_k_prefill",
                    opcode=OP_TENSOR_CONCAT,
                    count=cfg.num_layers * 2,
                    src_dtype=act_dtype,
                    dst_dtype=act_dtype,
                    wt_dtype=act_dtype,
                    accum_dtype=DTYPE_FP32,
                    dims=(1, s_len, cfg.num_q_heads, cfg.qk_head_dim),
                    activation_xfer_bytes=s_len * cfg.num_q_heads * cfg.qk_head_dim * b_elem,
                )
            )
            ops.append(
                ModelOpSpec(
                    stage="mla_unabsorbed_sdpa_prefill",
                    opcode=OP_SDPA,
                    count=cfg.num_layers,
                    src_dtype=act_dtype,
                    dst_dtype=act_dtype,
                    wt_dtype=act_dtype,
                    accum_dtype=DTYPE_FP32,
                    dims=(1, s_len, cfg.num_q_heads, cfg.qk_head_dim),
                    required_feature_mask=0x03,
                    requires_paged_kv=True,
                    activation_xfer_bytes=s_len * cfg.num_q_heads * cfg.v_head_dim * b_elem,
                )
            )
        ops.append(
            ModelOpSpec(
                stage="mla_o_proj",
                opcode=mm_op,
                count=cfg.num_layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=wt_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.hidden_size, cfg.num_q_heads * cfg.v_head_dim),
                required_feature_mask=0x02,
                activation_xfer_bytes=s_len * cfg.hidden_size * b_elem,
            )
        )
    else:
        ops.append(
            ModelOpSpec(
                stage="gqa_q_and_o_proj",
                opcode=mm_op,
                count=cfg.num_layers * 2,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=wt_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.num_q_heads * cfg.qk_head_dim, cfg.hidden_size),
                required_feature_mask=0x02,
                activation_xfer_bytes=s_len * cfg.hidden_size * b_elem,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="gqa_kv_proj",
                opcode=mm_op,
                count=cfg.num_layers * 2,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=wt_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(s_len, cfg.num_kv_heads * cfg.qk_head_dim, cfg.hidden_size),
                required_feature_mask=0x02,
                activation_xfer_bytes=s_len * cfg.num_kv_heads * cfg.qk_head_dim * b_elem,
            )
        )
        if cfg.has_qk_norm:
            ops.append(
                ModelOpSpec(
                    stage="gqa_q_rmsnorm",
                    opcode=OP_RMS_NORM,
                    count=cfg.num_layers,
                    src_dtype=act_dtype,
                    dst_dtype=act_dtype,
                    wt_dtype=act_dtype,
                    accum_dtype=DTYPE_FP32,
                    dims=(1, s_len, cfg.num_q_heads, cfg.qk_head_dim),
                    activation_xfer_bytes=s_len * cfg.num_q_heads * cfg.qk_head_dim * b_elem,
                )
            )
            ops.append(
                ModelOpSpec(
                    stage="gqa_k_rmsnorm",
                    opcode=OP_RMS_NORM,
                    count=cfg.num_layers,
                    src_dtype=act_dtype,
                    dst_dtype=act_dtype,
                    wt_dtype=act_dtype,
                    accum_dtype=DTYPE_FP32,
                    dims=(1, s_len, cfg.num_kv_heads, cfg.qk_head_dim),
                    activation_xfer_bytes=s_len * cfg.num_kv_heads * cfg.qk_head_dim * b_elem,
                )
            )
        ops.append(
            ModelOpSpec(
                stage="gqa_rope_q",
                opcode=OP_ROPE,
                count=cfg.num_layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=DTYPE_UINT32,
                accum_dtype=DTYPE_FP32,
                dims=(1, s_len, cfg.num_q_heads, cfg.qk_head_dim),
                required_feature_mask=0x04 | (ROPE_CAP_SCALE_LLAMA3 if cfg.name == "llama3_3_70b" else 0),
                activation_xfer_bytes=s_len * cfg.num_q_heads * cfg.qk_head_dim * b_elem,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="gqa_rope_k",
                opcode=OP_ROPE,
                count=cfg.num_layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=DTYPE_UINT32,
                accum_dtype=DTYPE_FP32,
                dims=(1, s_len, cfg.num_kv_heads, cfg.qk_head_dim),
                required_feature_mask=0x04 | (ROPE_CAP_SCALE_LLAMA3 if cfg.name == "llama3_3_70b" else 0),
                activation_xfer_bytes=s_len * cfg.num_kv_heads * cfg.qk_head_dim * b_elem,
            )
        )
        ops.append(
            ModelOpSpec(
                stage="gqa_paged_sdpa",
                opcode=OP_SDPA,
                count=cfg.num_layers,
                src_dtype=act_dtype,
                dst_dtype=act_dtype,
                wt_dtype=act_dtype,
                accum_dtype=DTYPE_FP32,
                dims=(1, s_len, cfg.num_q_heads, cfg.qk_head_dim),
                required_feature_mask=0x03,
                requires_paged_kv=True,
                activation_xfer_bytes=s_len * cfg.num_q_heads * cfg.v_head_dim * b_elem,
            )
        )

    _add_dense_ffn(cfg.dense_layers)
    _add_moe_ffn(cfg.moe_layers)

    ops.append(
        ModelOpSpec(
            stage="residual_adds",
            opcode=OP_ELEMWISE,
            count=cfg.num_layers * 2,
            src_dtype=act_dtype,
            dst_dtype=act_dtype,
            wt_dtype=act_dtype,
            accum_dtype=DTYPE_FP32,
            dims=(s_len, cfg.hidden_size),
            activation_xfer_bytes=s_len * cfg.hidden_size * b_elem,
        )
    )
    ops.append(
        ModelOpSpec(
            stage="lm_head",
            opcode=mm_op,
            count=1,
            src_dtype=act_dtype,
            dst_dtype=DTYPE_FP32,
            wt_dtype=wt_dtype,
            accum_dtype=DTYPE_FP32,
            dims=(s_len, cfg.vocab_size, cfg.hidden_size),
            required_feature_mask=0x02,
            activation_xfer_bytes=s_len * cfg.vocab_size * 4,
        )
    )
    return ops


def _required_quant_bit(dtype_id: int) -> int:
    """Return required quant_block_mask bit for a block-quantized dtype, or 0 for scalar."""
    if dtype_id == 6:
        return 1 << 0
    if dtype_id in (7, 9):
        return 1 << 1
    if dtype_id in (8, 10, 11):
        return 1 << 2
    return 0


def _op_supported_by_cap(op: ModelOpSpec, cap: dict[str, Any] | None) -> bool:
    """Check whether a ModelOpSpec satisfies every field in a queried uncp_op_cap_desc."""
    if cap is None or cap["supported"] == 0:
        return False
    if (cap["layout_flags"] & 0x01) == 0:
        return False
    min_align = int(cap["min_buf_align_bytes"])
    if min_align < 1 or min_align > 4096 or (min_align & (min_align - 1)) != 0:
        return False
    if int(cap["min_stride_align"]) < 1:
        return False
    if len(op.dims) > cap["max_rank"]:
        return False
    for axis, dim_val in enumerate(op.dims):
        max_d = cap["max_dims"][axis]
        if max_d != 0 and dim_val > max_d:
            return False
    max_batch = int(cap["max_batch_size"])
    if max_batch != 0 and len(op.dims) == 4 and op.dims[0] > max_batch:
        return False
    req_qbit = _required_quant_bit(op.src_dtype) | _required_quant_bit(op.wt_dtype)
    if req_qbit != 0 and (int(cap["quant_block_mask"]) & req_qbit) != req_qbit:
        return False
    if (cap["src_dtype_mask"] & (1 << op.src_dtype)) == 0:
        return False
    if (cap["dst_dtype_mask"] & (1 << op.dst_dtype)) == 0:
        return False
    if (cap["wt_dtype_mask"] & (1 << op.wt_dtype)) == 0:
        return False
    if (cap["accum_dtype_mask"] & (1 << op.accum_dtype)) == 0:
        return False
    if (cap["op_feature_flags"] & op.required_feature_mask) != op.required_feature_mask:
        return False
    if op.requires_paged_kv and (cap["dynamic_cap_flags"] & (1 << 4)) == 0:
        return False
    return True


def audit_model_against_caps(
    model_name: str,
    mode: str,
    op_caps_by_opcode: dict[int, dict[str, Any]],
    wt_dtype: int = DTYPE_GGUF_Q4_K,
    act_dtype: int = DTYPE_BF16,
) -> ModelAuditReport:
    """Audit a pinned model graph against queried device uncp_op_cap_desc capabilities."""
    ops = build_model_graph_ops(model_name, mode, wt_dtype=wt_dtype, act_dtype=act_dtype)
    total = sum(o.count for o in ops)
    native = 0
    fallback = 0
    unsupported: list[str] = []
    xfer_bytes = 0
    for op in ops:
        cap = op_caps_by_opcode.get(op.opcode)
        if _op_supported_by_cap(op, cap):
            native += op.count
        else:
            fallback += op.count
            unsupported.append(f"{op.stage}:{OP_NAMES.get(op.opcode, hex(op.opcode))}")
            xfer_bytes += 2 * op.count * op.activation_xfer_bytes
    cov = 100.0 * (float(native) / float(total)) if total > 0 else 0.0
    return ModelAuditReport(
        model_name=model_name,
        mode=mode,
        total_op_instances=total,
        native_op_instances=native,
        fallback_op_instances=fallback,
        native_coverage_pct=cov,
        unsupported_nodes=tuple(unsupported),
        estimated_fallback_xfer_bytes=xfer_bytes,
    )

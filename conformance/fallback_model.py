"""Q6.1/Q6.2 graph-derived asymmetric fallback cost model and separated runtime metrics."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

from .abi_spec import (
    DTYPE_BF16,
    DTYPE_FP16,
    DTYPE_FP32,
    DTYPE_FP8_E4M3,
    DTYPE_FP8_E5M2,
    DTYPE_GGUF_Q4_K,
    DTYPE_GGUF_Q5_K,
    DTYPE_GGUF_Q6_K,
    DTYPE_GGUF_Q8_0,
    DTYPE_INT4,
    DTYPE_INT8,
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
)
from .model_audit import MODEL_CONFIGS, OP_NAMES, ModelOpSpec, _op_supported_by_cap, build_model_graph_ops

DTYPE_BYTES_PER_ELEM: dict[int, float] = {
    DTYPE_FP32: 4.0,
    DTYPE_BF16: 2.0,
    DTYPE_FP16: 2.0,
    DTYPE_FP8_E4M3: 1.0,
    DTYPE_FP8_E5M2: 1.0,
    DTYPE_INT8: 1.0,
    DTYPE_INT4: 0.5,
    DTYPE_MXFP4: 17.0 / 32.0,
    DTYPE_GGUF_Q4_K: 144.0 / 256.0,
    DTYPE_GGUF_Q8_0: 34.0 / 32.0,
    DTYPE_GGUF_Q6_K: 210.0 / 256.0,
    DTYPE_GGUF_Q5_K: 176.0 / 256.0,
    DTYPE_INT32: 4.0,
    DTYPE_UINT32: 4.0,
}

DTYPE_NAMES: dict[int, str] = {
    DTYPE_FP32: "FP32",
    DTYPE_BF16: "BF16",
    DTYPE_FP16: "FP16",
    DTYPE_FP8_E4M3: "FP8_E4M3",
    DTYPE_FP8_E5M2: "FP8_E5M2",
    DTYPE_INT8: "INT8",
    DTYPE_INT4: "INT4",
    DTYPE_MXFP4: "MXFP4",
    DTYPE_GGUF_Q4_K: "GGUF_Q4_K",
    DTYPE_GGUF_Q8_0: "GGUF_Q8_0",
    DTYPE_GGUF_Q6_K: "GGUF_Q6_K",
    DTYPE_GGUF_Q5_K: "GGUF_Q5_K",
    DTYPE_INT32: "INT32",
    DTYPE_UINT32: "UINT32",
}

VALID_PROVENANCE_TAGS = frozenset(
    {"measured", "calibrated", "calibrated_indirect", "literature_estimate", "assumed"}
)

BENCH_REF_COUNTS: dict[str, float] = {
    "OP_RMS_NORM": 8192.0,
    "OP_ACT": 28672.0,
    "OP_MOE_ROUTE": 256.0,
    "OP_TENSOR_CONCAT": float(128 * (512 + 64)),
    "OP_MOE_COMBINE": float(8 * 7168),
    "OP_GEMV_SMALL": float(2 * 1 * 256 * 2048),
    "OP_SDPA_SMALL": float(64 * 64 * (128 + 128)),
    "OP_ELEMWISE": 8192.0,
    "OP_ROPE": float(64 * 128),
    "OP_EMBED_LOOKUP": 2048.0,
}

_SINGLE_THREAD_BENCH_SCRIPT = r"""
import json, math, os, platform, sys, time
import numpy as np

repeats = max(int(sys.argv[1]), 3)
rng = np.random.default_rng(2026)

def _bench(fn):
    fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        samples.append(time.perf_counter_ns() - t0)
    return max(float(np.median(samples)) / 1000.0, 0.1)

x_rms = rng.standard_normal((1, 8192), dtype=np.float32)
w_rms = rng.standard_normal((8192,), dtype=np.float32)
x_act = rng.standard_normal((1, 28672), dtype=np.float32)
u_act = rng.standard_normal((1, 28672), dtype=np.float32)
x_route = rng.standard_normal((1, 256), dtype=np.float32)
b_route = rng.standard_normal((256,), dtype=np.float32)
x_cat_a = rng.standard_normal((1, 1, 128, 512), dtype=np.float32)
x_cat_b = rng.standard_normal((1, 1, 128, 64), dtype=np.float32)
x_comb = rng.standard_normal((1, 8, 7168), dtype=np.float32)
w_comb = rng.standard_normal((1, 8), dtype=np.float32)
x_sh = rng.standard_normal((1, 7168), dtype=np.float32)
x_vec = rng.standard_normal((1, 2048), dtype=np.float32)
w_mat = rng.standard_normal((256, 2048), dtype=np.float32)
w_emb = rng.integers(-127, 127, size=(256, 2048), dtype=np.int8)
s_emb = np.float32(0.015625)
idx_emb = np.array([17], dtype=np.int64)
x_q = rng.standard_normal((1, 1, 64, 128), dtype=np.float32)
x_k = rng.standard_normal((1, 64, 8, 128), dtype=np.float32)
x_v = rng.standard_normal((1, 64, 8, 128), dtype=np.float32)
x_add_a = rng.standard_normal((1, 8192), dtype=np.float32)
x_add_b = rng.standard_normal((1, 8192), dtype=np.float32)
half = 64
freqs = np.exp(-np.arange(half, dtype=np.float32) * (math.log(10000.0) / half))
cos_t = np.cos(freqs)[np.newaxis, np.newaxis, np.newaxis, :]
sin_t = np.sin(freqs)[np.newaxis, np.newaxis, np.newaxis, :]

def _run_route():
    sig = 1.0 / (1.0 + np.exp(-x_route))
    sel = sig + b_route
    g_scores = sel.reshape(1, 8, 32)
    top2 = np.sort(g_scores, axis=-1)[:, :, -2:].sum(axis=-1)
    top_g = np.argpartition(top2, -4, axis=-1)[:, -4:]
    mask = np.zeros((1, 8, 32), dtype=np.float32)
    np.put_along_axis(mask, top_g[:, :, None], 1.0, axis=1)
    masked = np.where(mask.reshape(1, 256) > 0.0, sel, -1e9)
    idx = np.argpartition(masked, -8, axis=-1)[:, -8:]
    w = np.take_along_axis(sig, idx, axis=-1)
    return (w / np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-12)) * 2.5

def _run_sdpa():
    q_h = x_q[0, 0].reshape(8, 8, 128)
    k_h = np.transpose(x_k[0], (1, 0, 2))
    v_h = np.transpose(x_v[0], (1, 0, 2))
    sc = np.einsum("gqc,gkc->gqk", q_h, k_h) * (1.0 / math.sqrt(128.0))
    mx = np.max(sc, axis=-1, keepdims=True)
    ex = np.exp(sc - mx)
    pr = ex / np.sum(ex, axis=-1, keepdims=True)
    return np.einsum("gqk,gkc->gqc", pr, v_h)

def _run_rope():
    x0 = x_q[..., :half]
    x1 = x_q[..., half:]
    return np.concatenate((x0 * cos_t - x1 * sin_t, x0 * sin_t + x1 * cos_t), axis=-1)

def _run_embed():
    return w_emb[idx_emb].astype(np.float32) * s_emb

op_us = {
    "OP_RMS_NORM": round(_bench(lambda: (x_rms / np.sqrt(np.mean(x_rms * x_rms, axis=-1, keepdims=True) + 1e-5)) * w_rms), 3),
    "OP_ACT": round(_bench(lambda: (x_act / (1.0 + np.exp(-x_act))) * u_act), 3),
    "OP_MOE_ROUTE": round(_bench(_run_route), 3),
    "OP_TENSOR_CONCAT": round(_bench(lambda: np.concatenate((x_cat_a, x_cat_b), axis=-1)), 3),
    "OP_MOE_COMBINE": round(_bench(lambda: np.sum(x_comb * w_comb[:, :, np.newaxis], axis=1) + x_sh), 3),
    "OP_GEMV_SMALL": round(_bench(lambda: x_vec @ w_mat.T), 3),
    "OP_SDPA_SMALL": round(_bench(_run_sdpa), 3),
    "OP_ELEMWISE": round(_bench(lambda: x_add_a + x_add_b), 3),
    "OP_ROPE": round(_bench(_run_rope), 3),
    "OP_EMBED_LOOKUP": round(_bench(_run_embed), 3),
}
print(json.dumps({
    "op_us": op_us,
    "host_cpu_info": platform.processor() or platform.machine() or "unknown-cpu",
    "cpu_count": os.cpu_count() or 1,
    "blas_threads": int(os.environ.get("OPENBLAS_NUM_THREADS", "1")),
}))
"""


@dataclass(frozen=True)
class HostCpuBenchResult:
    """Measured single-threaded host CPU operator microbenchmark timings."""

    op_us: dict[str, float]
    host_cpu_info: str
    cpu_count: int
    blas_threads: int = 1
    provenance: str = "measured"


@dataclass(frozen=True)
class FallbackOpProfile:
    """Asymmetric graph-derived transfer and compute profile for a model under device caps."""

    model_name: str
    mode: str
    wt_dtype: int
    act_dtype: int
    kv_len: int
    weights_replicated_on_host: bool
    has_trailing_host_op: bool
    total_op_instances: int
    native_op_instances: int
    fallback_op_instances: int
    native_op_coverage_pct: float
    fallback_cuts_per_token: int
    d2h_bytes_per_token: int
    h2d_bytes_per_token: int
    offloaded_weight_bytes: int
    offloaded_wt_frac: float
    offloaded_op_frac: float
    total_active_weight_bytes: int
    total_active_bytes: int
    fallback_stages: tuple[str, ...]
    op_breakdown: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class ExecutionMetricsReport:
    """Separated Q6.2 runtime reporting dimensions with provenance and reference context."""

    functional_compatible: bool
    native_op_coverage_pct: float
    host_fallback_cuts_per_token: int
    host_fallback_op_pct: float
    d2h_mb_per_token: float
    h2d_mb_per_token: float
    total_xfer_mb_per_token: float
    native_performance_retention_pct: dict[str, float]
    cpu_relative_speedup: dict[str, float]
    predicted_tok_s: dict[str, float]
    measured_tok_s: float | None
    dev_compute_saved_us_p50: float
    summary_tier: str
    compat_warnings: tuple[str, ...]
    reference_context: dict[str, Any]
    parameter_provenance: dict[str, str]


def _prod(vals: tuple[int, ...]) -> int:
    """Return integer product of tuple elements."""
    acc = 1
    for v in vals:
        acc *= v
    return acc


def _percentile_summary(arr: np.ndarray) -> dict[str, float]:
    """Summarize Monte Carlo sample array with p10, p50, p90, mean."""
    return {
        "p10": round(float(np.percentile(arr, 10)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "mean": round(float(np.mean(arr)), 3),
    }


def _dtype_bytes(dtype_id: int) -> float:
    """Return average wire bytes per element for dtype ID."""
    return DTYPE_BYTES_PER_ELEM.get(dtype_id, 2.0)


def _dtype_name(dtype_id: int) -> str:
    """Return human-readable name for a UNCP dtype ID."""
    return DTYPE_NAMES.get(dtype_id, f"UNKNOWN_{hex(dtype_id)}")


def _sample_triangular_validated(
    rng: np.random.Generator,
    low: float,
    nom: float,
    high: float,
    size: int,
    name: str,
    non_negative: bool = True,
) -> np.ndarray:
    """Sample a triangular distribution after validating finite ordered bounds."""
    if not (math.isfinite(low) and math.isfinite(nom) and math.isfinite(high)):
        raise ValueError(f"Non-finite triangular bounds for {name}: ({low}, {nom}, {high})")
    if non_negative and low < 0.0:
        raise ValueError(f"Negative triangular lower bound for {name}: low={low}")
    if low > nom or nom > high or low > high:
        raise ValueError(f"Invalid triangular bounds for {name}: low={low}, nom={nom}, high={high}")
    if low == high:
        return np.full(size, nom, dtype=float)
    return rng.triangular(low, nom, high, size=size)


def measure_host_cpu_op_timings(repeats: int = 8) -> HostCpuBenchResult:
    """Run single-threaded host CPU NumPy microbenchmarks in an isolated subprocess."""
    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", _SINGLE_THREAD_BENCH_SCRIPT, str(max(repeats, 3))],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    return HostCpuBenchResult(
        op_us={str(k): float(v) for k, v in payload["op_us"].items()},
        host_cpu_info=str(payload["host_cpu_info"]),
        cpu_count=int(payload["cpu_count"]),
        blas_threads=int(payload["blas_threads"]),
        provenance="measured",
    )


def _estimate_op_io_and_weights(
    model_name: str,
    op: ModelOpSpec,
    kv_len: int = 2048,
) -> tuple[int, int, int, float]:
    """Compute per-instance (d2h_bytes, h2d_bytes, active_weight_bytes, op_work_units)."""
    cfg = MODEL_CONFIGS[model_name]
    b_src = _dtype_bytes(op.src_dtype)
    b_dst = _dtype_bytes(op.dst_dtype)
    b_wt = _dtype_bytes(op.wt_dtype)

    if op.opcode in (OP_GEMM, OP_GEMV):
        m, n, k = op.dims
        d2h = int(math.ceil(m * k * b_src))
        h2d = int(math.ceil(m * n * b_dst))
        wt = int(math.ceil(n * k * b_wt))
        return d2h, h2d, wt, float(2 * m * n * k)

    if op.opcode == OP_MOE_GROUPED_GEMM:
        d0, d1, d2 = op.dims
        if op.stage == "mla_wuk_absorb_decode":
            k_in = cfg.qk_nope_dim
            n_out = cfg.kv_lora_rank
            d2h = int(math.ceil(d0 * d1 * k_in * b_src))
            h2d = int(math.ceil(d0 * d1 * n_out * b_dst))
            wt = int(math.ceil(d0 * n_out * k_in * b_wt))
            return d2h, h2d, wt, float(2 * d0 * d1 * n_out * k_in)
        if op.stage == "mla_wuv_project_decode":
            k_in = cfg.kv_lora_rank
            n_out = cfg.v_head_dim
            d2h = int(math.ceil(d0 * d1 * k_in * b_src))
            h2d = int(math.ceil(d0 * d1 * n_out * b_dst))
            wt = int(math.ceil(d0 * n_out * k_in * b_wt))
            return d2h, h2d, wt, float(2 * d0 * d1 * n_out * k_in)
        active_e = max(cfg.top_k, 1)
        active_wt_e = min(d0 * active_e, cfg.num_experts) if cfg.num_experts > 0 else active_e
        per_topk = (op.required_feature_mask & (1 << 5)) != 0
        idx_bytes = int(4 * d0 * active_e)
        d2h = int(math.ceil((d0 * active_e if per_topk else d0) * d2 * b_src)) + idx_bytes
        h2d = int(math.ceil(d0 * active_e * d1 * b_dst))
        wt = int(math.ceil(active_wt_e * d1 * d2 * b_wt))
        return d2h, h2d, wt, float(2 * d0 * active_e * d1 * d2)

    if op.opcode == OP_SDPA:
        batch, s_len, n_q_heads, qk_dim = op.dims
        eff_kv = max(kv_len, s_len)
        q_bytes = int(math.ceil(batch * s_len * n_q_heads * qk_dim * b_src))
        if op.stage == "mla_absorbed_sdpa":
            latent_dim = cfg.kv_lora_rank + cfg.qk_rope_dim
            kv_bytes = int(math.ceil(batch * eff_kv * latent_dim * b_src))
            out_dim = cfg.kv_lora_rank
        elif op.stage == "mla_unabsorbed_sdpa_prefill":
            kv_bytes = int(math.ceil(batch * eff_kv * cfg.num_q_heads * (qk_dim + cfg.v_head_dim) * b_src))
            out_dim = cfg.v_head_dim
        else:
            kv_bytes = int(math.ceil(batch * eff_kv * cfg.num_kv_heads * (qk_dim + cfg.v_head_dim) * b_src))
            out_dim = cfg.v_head_dim
        h2d = int(math.ceil(batch * s_len * n_q_heads * out_dim * b_dst))
        work = float(batch * s_len * n_q_heads * eff_kv * (qk_dim + out_dim))
        return q_bytes + kv_bytes, h2d, 0, work

    if op.opcode == OP_MOE_ROUTE:
        m, n_exp = op.dims
        d2h = int(math.ceil(m * n_exp * b_src))
        h2d = int(m * max(cfg.top_k, 1) * 8)
        wt = int(math.ceil(n_exp * 4.0)) if cfg.has_router_bias else 0
        return d2h, h2d, wt, float(m * n_exp)

    if op.opcode == OP_MOE_COMBINE:
        m, tk, h_dim = op.dims
        sh_b = int(math.ceil(m * h_dim * b_src)) if cfg.has_shared_expert else 0
        d2h = int(math.ceil(m * tk * h_dim * b_src)) + int(m * tk * 4) + sh_b
        h2d = int(math.ceil(m * h_dim * b_dst))
        return d2h, h2d, 0, float(m * tk * h_dim)

    if op.opcode == OP_ACT:
        elems = _prod(op.dims)
        is_gated = (op.required_feature_mask & (1 << 4)) != 0
        in_factor = 2.0 if is_gated else 1.0
        d2h = int(math.ceil(in_factor * elems * b_src))
        h2d = int(math.ceil(elems * b_dst))
        return d2h, h2d, 0, float(elems)

    if op.opcode == OP_TENSOR_CONCAT:
        elems = _prod(op.dims)
        d2h = int(math.ceil(elems * b_src))
        h2d = int(math.ceil(elems * b_dst))
        return d2h, h2d, 0, float(elems)

    if op.opcode == OP_RMS_NORM:
        elems = _prod(op.dims)
        no_weight = (op.required_feature_mask & 0x01) != 0
        d2h = int(math.ceil(elems * b_src))
        h2d = int(math.ceil(elems * b_dst))
        wt = 0 if no_weight else int(math.ceil(op.dims[-1] * b_wt))
        return d2h, h2d, wt, float(elems)

    if op.opcode == OP_ROPE:
        elems = _prod(op.dims)
        s_len = op.dims[1] if len(op.dims) >= 2 else 1
        d2h = int(math.ceil(elems * b_src)) + int(s_len * 4)
        h2d = int(math.ceil(elems * b_dst))
        return d2h, h2d, 0, float(elems)

    if op.opcode == OP_ELEMWISE:
        elems = _prod(op.dims)
        d2h = int(math.ceil(2.0 * elems * b_src))
        h2d = int(math.ceil(elems * b_dst))
        return d2h, h2d, 0, float(elems)

    if op.opcode == OP_EMBED_LOOKUP:
        s_len, h_dim = op.dims
        d2h = int(s_len * 4)
        h2d = int(math.ceil(s_len * h_dim * b_dst))
        wt = int(math.ceil(min(s_len, cfg.vocab_size) * h_dim * b_src))
        return d2h, h2d, wt, float(s_len * h_dim)

    elems = _prod(op.dims)
    d2h = int(math.ceil(elems * b_src))
    h2d = int(math.ceil(elems * b_dst))
    return d2h, h2d, 0, float(elems)


def extract_fallback_profile_from_model(
    model_name: str,
    mode: str,
    op_caps_by_opcode: dict[int, dict[str, Any]],
    wt_dtype: int = DTYPE_GGUF_Q4_K,
    act_dtype: int = DTYPE_BF16,
    seq_len: int | None = None,
    kv_len: int = 2048,
    weights_replicated_on_host: bool = True,
) -> FallbackOpProfile:
    """Derive exact asymmetric D2H/H2D transfers and offloaded weight fraction from a Q5 model graph."""
    ops = build_model_graph_ops(
        model_name, mode, wt_dtype=wt_dtype, act_dtype=act_dtype, seq_len=seq_len, kv_len=kv_len
    )
    total_ops = 0
    native_ops = 0
    fallback_ops = 0
    fallback_cuts = 0
    d2h_total = 0
    h2d_total = 0
    offloaded_wt = 0
    offloaded_bytes = 0
    total_wt = 0
    total_active_bytes = 0
    fallback_stages: list[str] = []
    breakdown: list[dict[str, Any]] = []
    prev_was_fallback = False

    for op_idx, op in enumerate(ops):
        d2h_1, h2d_1, wt_1, work_1 = _estimate_op_io_and_weights(model_name, op, kv_len=kv_len)
        d2h_eff_1 = d2h_1 if weights_replicated_on_host else (d2h_1 + wt_1)
        total_ops += op.count
        total_wt += wt_1 * op.count
        total_active_bytes += (d2h_1 + h2d_1 + wt_1) * op.count
        cap = op_caps_by_opcode.get(op.opcode)
        supported = _op_supported_by_cap(op, cap)
        if supported:
            native_ops += op.count
            prev_was_fallback = False
        else:
            fallback_ops += op.count
            if op.count > 1:
                fallback_cuts += op.count
            elif not prev_was_fallback:
                fallback_cuts += 1
            prev_was_fallback = True
            d2h_total += d2h_eff_1 * op.count
            h2d_total += h2d_1 * op.count
            offloaded_wt += wt_1 * op.count
            offloaded_bytes += (d2h_1 + h2d_1 + wt_1) * op.count
            fallback_stages.append(f"{op.stage}:{OP_NAMES.get(op.opcode, hex(op.opcode))}")
            breakdown.append(
                {
                    "stage": op.stage,
                    "opcode": OP_NAMES.get(op.opcode, hex(op.opcode)),
                    "count": op.count,
                    "d2h_bytes_per_op": d2h_eff_1,
                    "d2h_act_bytes_per_op": d2h_1,
                    "h2d_bytes_per_op": h2d_1,
                    "weight_bytes_per_op": wt_1,
                    "work_units_per_op": work_1,
                    "dims": list(op.dims),
                    "is_final_op": op_idx == (len(ops) - 1),
                }
            )

    has_trailing_host_op = bool(breakdown) and bool(breakdown[-1]["is_final_op"]) and ops[-1].count == 1
    cov_pct = (100.0 * native_ops / total_ops) if total_ops > 0 else 0.0
    offload_wt_frac = (offloaded_wt / total_wt) if total_wt > 0 else 0.0
    offload_op_frac = (fallback_ops / total_ops) if total_ops > 0 else 0.0
    return FallbackOpProfile(
        model_name=model_name,
        mode=mode,
        wt_dtype=wt_dtype,
        act_dtype=act_dtype,
        kv_len=kv_len,
        weights_replicated_on_host=weights_replicated_on_host,
        has_trailing_host_op=has_trailing_host_op,
        total_op_instances=total_ops,
        native_op_instances=native_ops,
        fallback_op_instances=fallback_ops,
        native_op_coverage_pct=round(cov_pct, 2),
        fallback_cuts_per_token=fallback_cuts,
        d2h_bytes_per_token=d2h_total,
        h2d_bytes_per_token=h2d_total,
        offloaded_weight_bytes=offloaded_wt,
        offloaded_wt_frac=float(offload_wt_frac),
        offloaded_op_frac=round(offload_op_frac, 6),
        total_active_weight_bytes=total_wt,
        total_active_bytes=total_active_bytes,
        fallback_stages=tuple(fallback_stages),
        op_breakdown=tuple(breakdown),
    )


def classify_summary_tier(
    retention_pct: float,
    fallback_cuts: int,
    speedup_vs_cpu: float,
    is_supported: bool = True,
) -> str:
    """Compute user-facing summary tier matching UNCP v0.2 §7.4.1 without conflating metrics."""
    if not is_supported:
        return "UNSUPPORTED"
    if speedup_vs_cpu < 1.2:
        return "FUNCTIONAL_COMPATIBILITY"
    if fallback_cuts == 0 and retention_pct >= 90.0 and speedup_vs_cpu >= 1.5:
        return "FULLY_ACCELERATED"
    if (
        (retention_pct >= 50.0 and speedup_vs_cpu >= 1.5)
        or (speedup_vs_cpu >= 2.0 and retention_pct >= 25.0)
        or (speedup_vs_cpu >= 5.0)
    ):
        return "PARTIALLY_ACCELERATED"
    return "FUNCTIONAL_COMPATIBILITY"


def _estimate_cpu_op_us(
    op_entry: dict[str, Any],
    cpu_bench: HostCpuBenchResult,
    host_cpu_dram_bw_gbs: float,
    host_cpu_compute_scale: float,
) -> float:
    """Estimate host CPU operator time scaling single-threaded measured kernels by FLOP/element ratio."""
    op_name = str(op_entry["opcode"])
    count = int(op_entry["count"])
    work_units = max(float(op_entry.get("work_units_per_op", 0.0)), 1.0)
    if op_name in ("OP_GEMV", "OP_GEMM", "OP_MOE_GROUPED_GEMM"):
        ref_key = "OP_GEMV_SMALL"
    elif op_name == "OP_SDPA":
        ref_key = "OP_SDPA_SMALL"
    else:
        ref_key = op_name if op_name in cpu_bench.op_us else "OP_ELEMWISE"
    ref_us = cpu_bench.op_us[ref_key]
    ref_work = BENCH_REF_COUNTS[ref_key]
    scaled_us = ref_us * (work_units / ref_work)
    wt_bytes = float(op_entry["weight_bytes_per_op"])
    act_bytes = float(op_entry.get("d2h_act_bytes_per_op", op_entry["d2h_bytes_per_op"]) + op_entry["h2d_bytes_per_op"])
    dram_us = ((wt_bytes + act_bytes) / (max(host_cpu_dram_bw_gbs, 1.0) * 1e9)) * 1e6
    return count * max(scaled_us * host_cpu_compute_scale, dram_us)


def evaluate_fallback_scenario(
    profile: FallbackOpProfile,
    cpu_bench: HostCpuBenchResult,
    cpu_profile_name: str,
    host_cpu_dram_bw_gbs: float,
    host_cpu_compute_scale: float,
    accel_profile_name: str,
    accel_sustained_bw_gbs: float,
    accel_fixed_step_us: float,
    host_link_name: str,
    host_bw_samples_gbs: np.ndarray,
    host_rtt_samples_us: np.ndarray,
    internal_bw_samples_gbs: np.ndarray,
    bridge_hop_samples_us: np.ndarray,
    has_discrete_bridge: bool,
    wake_samples_us: np.ndarray,
    driver_doorbell_samples_us: np.ndarray,
    host_token_overhead_samples_us: np.ndarray,
    host_cpu_fixed_step_us: float = 2200.0,
    frag_relaunch_low_us: float = 6.0,
    frag_relaunch_nom_us: float = 12.0,
    frag_relaunch_high_us: float = 25.0,
    dev_jitter_bounds: tuple[float, float, float] = (0.95, 1.0, 1.05),
    cpu_jitter_bounds: tuple[float, float, float] = (0.85, 1.0, 1.15),
    provenance_overrides: dict[str, str] | None = None,
    seed: int = 42,
    is_supported: bool = True,
) -> ExecutionMetricsReport:
    """Propagate Monte Carlo uncertainty through asymmetric fallback cost model and emit Q6.2 report."""
    n_mc = len(host_bw_samples_gbs)
    rng = np.random.default_rng(seed)

    active_wt_f = float(max(profile.total_active_weight_bytes, 1))
    accel_bw_eff = max(accel_sustained_bw_gbs, 1.0)
    cpu_bw_eff = max(host_cpu_dram_bw_gbs, 1.0)

    t_dev_wt_nom_us = (active_wt_f / (accel_bw_eff * 1e9)) * 1e6
    t_dev_native_nom_us = t_dev_wt_nom_us + accel_fixed_step_us
    t_cpu_baseline_nom_us = ((active_wt_f / (cpu_bw_eff * 1e9)) * 1e6) + host_cpu_fixed_step_us * host_cpu_compute_scale

    base_cpu_fallback_us = sum(
        _estimate_cpu_op_us(entry, cpu_bench, cpu_bw_eff, host_cpu_compute_scale)
        for entry in profile.op_breakdown
    )

    dev_jitter = _sample_triangular_validated(rng, *dev_jitter_bounds, n_mc, "dev_jitter")
    cpu_base_jitter = _sample_triangular_validated(rng, *cpu_jitter_bounds, n_mc, "cpu_base_jitter")
    cpu_fb_jitter = _sample_triangular_validated(rng, *cpu_jitter_bounds, n_mc, "cpu_fb_jitter")
    frag_us_s = _sample_triangular_validated(
        rng, frag_relaunch_low_us, frag_relaunch_nom_us, frag_relaunch_high_us, n_mc, "frag_relaunch_us"
    )

    t_dev_wt_s = t_dev_wt_nom_us * dev_jitter
    t_dev_fixed_s = accel_fixed_step_us * dev_jitter
    t_dev_native_s = t_dev_wt_s + t_dev_fixed_s
    t_dev_saved_s = t_dev_wt_s * profile.offloaded_wt_frac
    t_dev_remaining_s = (t_dev_wt_s - t_dev_saved_s) + t_dev_fixed_s
    t_cpu_base_s = t_cpu_baseline_nom_us * cpu_base_jitter

    e2e_bw_s = (
        np.minimum(host_bw_samples_gbs, internal_bw_samples_gbs)
        if has_discrete_bridge
        else host_bw_samples_gbs
    )
    base_sync_s = (
        host_rtt_samples_us
        + (2.0 * bridge_hop_samples_us if has_discrete_bridge else 0.0)
        + driver_doorbell_samples_us
        + wake_samples_us
    )

    cuts = profile.fallback_cuts_per_token
    if cuts <= 0:
        t_d2h_s = np.zeros(n_mc, dtype=float)
        t_h2d_s = np.zeros(n_mc, dtype=float)
        t_sync_s = base_sync_s
        t_cpu_fb_s = np.zeros(n_mc, dtype=float)
        t_frag_s = np.zeros(n_mc, dtype=float)
    else:
        t_d2h_s = (float(profile.d2h_bytes_per_token) / (e2e_bw_s * 1e9)) * 1e6
        t_h2d_s = (float(profile.h2d_bytes_per_token) / (e2e_bw_s * 1e9)) * 1e6
        barrier_count = cuts if profile.has_trailing_host_op else (cuts + 1)
        t_sync_s = float(barrier_count) * base_sync_s
        t_cpu_fb_s = base_cpu_fallback_us * cpu_fb_jitter
        t_frag_s = float(cuts) * frag_us_s

    t_step_s = t_dev_remaining_s + host_token_overhead_samples_us + t_d2h_s + t_h2d_s + t_sync_s + t_cpu_fb_s + t_frag_s
    pred_tok_s = 1e6 / np.maximum(t_step_s, 1e-6)
    native_tok_s = 1e6 / np.maximum(t_dev_native_s, 1e-6)
    cpu_tok_s = 1e6 / np.maximum(t_cpu_base_s, 1e-6)

    retention_arr = 100.0 * (pred_tok_s / native_tok_s)
    speedup_arr = pred_tok_s / cpu_tok_s

    ret_sum = _percentile_summary(retention_arr)
    spd_sum = _percentile_summary(speedup_arr)
    tok_sum = _percentile_summary(pred_tok_s)

    summary_tier = classify_summary_tier(
        ret_sum["p50"],
        cuts,
        spd_sum["p50"],
        is_supported=is_supported,
    )
    compat_warnings = ("UNCP_EXEC_COMPAT_DEGRADED",) if summary_tier == "FUNCTIONAL_COMPATIBILITY" else ()
    fallback_op_pct = (
        round(100.0 * profile.fallback_op_instances / profile.total_op_instances, 2)
        if profile.total_op_instances > 0
        else 0.0
    )
    if cpu_bench.provenance not in VALID_PROVENANCE_TAGS:
        raise ValueError(f"Invalid cpu_bench provenance tag: {cpu_bench.provenance!r}")
    provenance = {
        "cpu_op_timings_us": cpu_bench.provenance,
        "host_link_bw_gbs": "calibrated_indirect",
        "host_link_rtt_us": "calibrated_indirect",
        "wake_us": "calibrated_indirect",
        "driver_doorbell_us": "calibrated_indirect",
        "host_token_overhead_us": "calibrated_indirect",
        "internal_fabric_bw_gbs": "assumed",
        "bridge_hop_us": "assumed",
        "frag_relaunch_us": "assumed",
        "host_cpu_dram_bw_gbs": "assumed",
        "host_cpu_fixed_step_us": "assumed",
        "host_cpu_compute_scale": "assumed",
        "accel_sustained_bw_gbs": "assumed",
        "accel_fixed_step_us": "assumed",
        "dev_jitter": "assumed",
        "cpu_jitter": "assumed",
    }
    if provenance_overrides:
        for k, v in provenance_overrides.items():
            if v not in VALID_PROVENANCE_TAGS:
                raise ValueError(f"Invalid provenance tag {v!r} for {k}")
            provenance[k] = v
    return ExecutionMetricsReport(
        functional_compatible=is_supported,
        native_op_coverage_pct=profile.native_op_coverage_pct,
        host_fallback_cuts_per_token=cuts,
        host_fallback_op_pct=fallback_op_pct,
        d2h_mb_per_token=round(profile.d2h_bytes_per_token / 1e6, 4),
        h2d_mb_per_token=round(profile.h2d_bytes_per_token / 1e6, 4),
        total_xfer_mb_per_token=round((profile.d2h_bytes_per_token + profile.h2d_bytes_per_token) / 1e6, 4),
        native_performance_retention_pct=ret_sum,
        cpu_relative_speedup=spd_sum,
        predicted_tok_s=tok_sum,
        measured_tok_s=None,
        dev_compute_saved_us_p50=round(float(np.percentile(t_dev_saved_s, 50)), 2),
        summary_tier=summary_tier,
        compat_warnings=compat_warnings,
        reference_context={
            "model_name": profile.model_name,
            "mode": profile.mode,
            "kv_len": profile.kv_len,
            "weights_replicated_on_host": profile.weights_replicated_on_host,
            "wt_dtype_id": profile.wt_dtype,
            "wt_dtype_name": _dtype_name(profile.wt_dtype),
            "act_dtype_id": profile.act_dtype,
            "act_dtype_name": _dtype_name(profile.act_dtype),
            "dtypes": {"weight": _dtype_name(profile.wt_dtype), "activation": _dtype_name(profile.act_dtype)},
            "host_cpu_profile": cpu_profile_name,
            "host_cpu_info": cpu_bench.host_cpu_info,
            "host_cpu_count": cpu_bench.cpu_count,
            "blas_threads": cpu_bench.blas_threads,
            "accelerator_profile": accel_profile_name,
            "host_link": host_link_name,
            "mc_samples": n_mc,
            "evidence_category": "analytical_simulation_with_measured_cpu_microbench",
            "fallback_stages": list(profile.fallback_stages),
        },
        parameter_provenance=provenance,
    )

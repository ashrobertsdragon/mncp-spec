"""Sim 1 (Rev 2.3): Calibrated & Held-Out Validated LLM Inference Roofline & Sweeps."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from .common import UncertainParam, load_toml, load_unified_architectures, oat_sensitivity, parse_param, summarize_samples
except ImportError:  # pragma: no cover
    from common import UncertainParam, load_toml, load_unified_architectures, oat_sensitivity, parse_param, summarize_samples


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_total_b: float
    params_active_b: float
    n_layers: int
    n_kv_heads: int
    head_dim: int
    d_attn: int
    is_moe: bool = False
    mixed_prec_active_frac: float = 0.05
    mla_kv_elems_per_layer: int | None = None

    def kv_bytes_per_token(self, kv_bytes_per_elem: float) -> float:
        elems = (
            self.n_layers * self.mla_kv_elems_per_layer
            if self.mla_kv_elems_per_layer is not None
            else 2 * self.n_layers * self.n_kv_heads * self.head_dim
        )
        return elems * kv_bytes_per_elem


@dataclass(frozen=True)
class QuantSpec:
    name: str
    bytes_per_param: float
    kv_bytes_per_elem: float
    dequant_ops_per_param: float
    high_prec_bytes_per_param: float | None = None

    def eff_bytes_per_param(self, mixed_prec_frac: float) -> float:
        hp = self.high_prec_bytes_per_param if self.high_prec_bytes_per_param is not None else self.bytes_per_param
        return (1.0 - mixed_prec_frac) * self.bytes_per_param + mixed_prec_frac * hp


@dataclass(frozen=True)
class MemoryTier:
    name: str
    peak_bw_gbs: float
    mem_family: str
    bus_width_bits: int
    max_capacity_gb: float


@dataclass(frozen=True)
class ComputeTier:
    name: str
    kind: str  # fpga | npu
    peak_matrix_tops: float
    vector_gops: float
    sram_mb: float


@dataclass(frozen=True)
class ExecutionProfile:
    name: str
    dense_dram_eff: float
    sparse_moe_bw_factor: float
    dense_layer_sync_us: float
    moe_layer_sync_us: float
    prefill_matrix_util: float
    decode_matrix_util: float


def evaluate_inference_point(
    model: ModelSpec,
    quant: QuantSpec,
    peak_bw_gbs: float,
    dram_eff: float,
    peak_matrix_tops: float,
    matrix_util: float,
    vector_gops: float,
    sram_mb: float,
    prompt_len: int,
    context_len: int,
    batch_size: int,
    activation_traffic_overhead_frac: float,
    _legacy_unused: float = 0.0,
    sparse_moe_bw_factor: float = 0.70,
    layer_sync_us: float = 15.0,
) -> dict[str, float | str]:
    """Analytical inference kernel separating matrix, attention, vector/dequant, SRAM spill & layer sync.

    - `eff_bpp` already includes quantization scale/metadata overhead; `activation_traffic_overhead_frac`
      models intermediate activation/residual/norm DRAM traffic consistently across prefill and decode.
    - `act_tile_mb` models per-layer FlashAttention/MLP tile working-set footprint against `sram_mb`.
    """
    del _legacy_unused
    moe_bw_mult = sparse_moe_bw_factor if model.is_moe else 1.0
    eff_bw_bytes_s = peak_bw_gbs * dram_eff * moe_bw_mult * 1e9
    eff_matrix_ops_s = peak_matrix_tops * matrix_util * 1e12
    eff_vector_ops_s = vector_gops * 0.65 * 1e9

    eff_bpp = quant.eff_bytes_per_param(model.mixed_prec_active_frac)
    weights_gb = model.params_total_b * eff_bpp
    kv_gb = (model.kv_bytes_per_token(quant.kv_bytes_per_elem) * context_len * batch_size) / 1e9
    total_mem_gb = weights_gb + kv_gb + max(2.0, 0.05 * weights_gb)

    # Working-set activation tile (QKV + MLP intermediate tile) vs. on-chip SRAM
    act_tile_mb = (batch_size * min(prompt_len, 2048) * model.d_attn * 4.0) / 1e6 + (batch_size * model.d_attn * 16.0) / 1e6
    sram_spill_factor = 1.0 + (0.18 * max(0.0, (act_tile_mb - sram_mb) / max(sram_mb, 1.0)))
    sram_spill_factor = min(sram_spill_factor, 1.65)

    act_mult = 1.0 + activation_traffic_overhead_frac
    sync_total_s = (model.n_layers * layer_sync_us) * 1e-6

    # --- Prefill Phase ---
    p_gemm_flops = 2.0 * model.params_active_b * 1e9 * prompt_len * batch_size
    p_attn_flops = 2.0 * model.n_layers * model.d_attn * (prompt_len**2) * batch_size
    p_vec_flops = (
        12.0 * model.n_layers * model.d_attn * prompt_len * batch_size
        + model.params_active_b * 1e9 * quant.dequant_ops_per_param * 0.02 * prompt_len * batch_size
    )

    eff_weight_b = min(model.params_total_b, model.params_active_b * (1.0 + (prompt_len * batch_size) / 64.0))
    p_bytes = (
        eff_weight_b * 1e9 * eff_bpp * act_mult
        + model.kv_bytes_per_token(quant.kv_bytes_per_elem) * prompt_len * batch_size
    ) * sram_spill_factor

    t_p_matrix = p_gemm_flops / eff_matrix_ops_s
    t_p_attn = p_attn_flops / (eff_matrix_ops_s * 0.75)
    t_p_vec = p_vec_flops / eff_vector_ops_s
    t_p_mem = p_bytes / eff_bw_bytes_s
    ttft_s = max(t_p_matrix + t_p_attn + t_p_vec, t_p_mem) + sync_total_s
    prefill_tok_s = (prompt_len * batch_size) / ttft_s

    # --- Decode Phase ---
    d_gemm_flops = 2.0 * model.params_active_b * 1e9 * batch_size
    d_attn_flops = 4.0 * model.n_layers * model.d_attn * context_len * batch_size
    d_vec_flops = (
        14.0 * model.n_layers * model.d_attn * batch_size
        + model.params_active_b * 1e9 * quant.dequant_ops_per_param * 0.02 * batch_size
    )

    decode_weight_b = min(model.params_total_b, model.params_active_b * (1.0 + 0.35 * (batch_size - 1)))
    d_bytes = (
        decode_weight_b * 1e9 * eff_bpp * act_mult
        + model.kv_bytes_per_token(quant.kv_bytes_per_elem) * context_len * batch_size
    ) * (1.0 + 0.05 * max(0.0, sram_spill_factor - 1.0))

    t_d_comp = (d_gemm_flops / eff_matrix_ops_s) + (d_attn_flops / (eff_matrix_ops_s * 0.75)) + (d_vec_flops / eff_vector_ops_s)
    t_d_mem = d_bytes / eff_bw_bytes_s
    t_decode_s = max(t_d_comp, t_d_mem) + sync_total_s
    decode_tok_s = batch_size / t_decode_s

    return {
        "total_mem_gb": total_mem_gb,
        "ttft_s": ttft_s,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "sram_spill_factor": sram_spill_factor,
        "prefill_bound": "compute" if (t_p_matrix + t_p_attn + t_p_vec) >= t_p_mem else "memory",
        "decode_bound": "memory" if t_d_mem >= t_d_comp else "compute",
    }


_MEM_TIER_TO_ARCH = {
    "8ch-DDR5-6400": "8ch-DDR5-RDIMM",
    "12ch-DDR5-6400": "12ch-DDR5-RDIMM",
    "12ch-MRDIMM-8800": "12ch-MRDIMM-8800",
    "4x-SOCAMM2-LP5X-9600": "4x-SOCAMM2-LP5X",
    "6x-SOCAMM2-LP5X-9600": "6x-SOCAMM2-LP5X",
    "8x-SOCAMM2-LP5X-9600": "8x-SOCAMM2-LP5X",
}


def _load_typed_configs(
    raw: dict[str, Any],
    arch_raw: dict[str, Any] | None = None,
) -> tuple[
    dict[str, ExecutionProfile],
    dict[str, UncertainParam],
    dict[str, ModelSpec],
    dict[str, QuantSpec],
    dict[str, MemoryTier],
    dict[str, ComputeTier],
]:
    profiles = {
        k: ExecutionProfile(
            name=k,
            dense_dram_eff=float(v["dense_dram_eff"]),
            sparse_moe_bw_factor=float(v["sparse_moe_bw_factor"]),
            dense_layer_sync_us=float(v["dense_layer_sync_us"]),
            moe_layer_sync_us=float(v["moe_layer_sync_us"]),
            prefill_matrix_util=float(v["prefill_matrix_util"]),
            decode_matrix_util=float(v["decode_matrix_util"]),
        )
        for k, v in raw["execution_profiles"].items()
    }
    u_params = {k: parse_param(k, v) for k, v in raw["uncertainty_params"].items()}
    models = {
        k: ModelSpec(
            name=k,
            params_total_b=float(v["params_total_b"]),
            params_active_b=float(v["params_active_b"]),
            n_layers=int(v["n_layers"]),
            n_kv_heads=int(v["n_kv_heads"]),
            head_dim=int(v["head_dim"]),
            d_attn=int(v["d_attn"]),
            is_moe=bool(v.get("is_moe", False)),
            mixed_prec_active_frac=float(v.get("mixed_prec_active_frac", 0.05)),
            mla_kv_elems_per_layer=v.get("mla_kv_elems_per_layer"),
        )
        for k, v in raw["models"].items()
    }
    quants = {
        k: QuantSpec(
            name=k,
            bytes_per_param=float(v["bytes_per_param"]),
            kv_bytes_per_elem=float(v["kv_bytes_per_elem"]),
            dequant_ops_per_param=float(v["dequant_ops_per_param"]),
            high_prec_bytes_per_param=float(v.get("high_prec_bytes_per_param", v["bytes_per_param"])),
        )
        for k, v in raw["quants"].items()
    }
    mem_arch = arch_raw["memory_architectures"] if arch_raw is not None else {}
    mem_tiers = {}
    for k, v in raw["memory_tiers"].items():
        ak = str(v.get("arch_key", _MEM_TIER_TO_ARCH.get(k, "")))
        ma = mem_arch.get(ak, {})
        mem_tiers[k] = MemoryTier(
            name=k,
            peak_bw_gbs=float(ma.get("peak_bw_gbs", v["peak_bw_gbs"])),
            mem_family=str(ma.get("mem_family", v["mem_family"])),
            bus_width_bits=int(ma.get("bus_width_bits", v["bus_width_bits"])),
            max_capacity_gb=float(ma.get("max_capacity_gb", v["max_capacity_gb"])),
        )
    comp_tiers = {
        k: ComputeTier(
            name=k,
            kind=str(v["kind"]),
            peak_matrix_tops=float(v["peak_matrix_tops"]),
            vector_gops=float(v["vector_gops"]),
            sram_mb=float(v["sram_mb"]),
        )
        for k, v in raw["compute_tiers"].items()
    }
    return profiles, u_params, models, quants, mem_tiers, comp_tiers


def _evaluate_benchmark_set(
    benchmarks: dict[str, Any],
    models: dict[str, ModelSpec],
    quants: dict[str, QuantSpec],
    profiles: dict[str, ExecutionProfile],
    act_nom: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for b_name, b in benchmarks.items():
        m_cal = models[str(b["model"])]
        q_cal = quants[str(b["quant"])]
        prof = profiles[str(b["execution_profile"])]
        metric_key = str(b["metric"])
        sync_us = prof.moe_layer_sync_us if m_cal.is_moe else prof.dense_layer_sync_us
        util = prof.prefill_matrix_util if metric_key == "prefill_tok_s" else prof.decode_matrix_util
        pred = evaluate_inference_point(
            m_cal, q_cal, float(b["peak_bw_gbs"]), prof.dense_dram_eff,
            float(b["peak_matrix_tops"]), util, float(b["vector_gops"]),
            float(b["sram_mb"]), int(b["prompt_len"]), int(b["context_len"]), int(b["batch_size"]),
            act_nom, 0.0, prof.sparse_moe_bw_factor, sync_us,
        )
        meas = float(b["measured_tok_s"])
        pred_v = float(pred[metric_key])
        rel_err = (pred_v - meas) / meas
        max_err = float(b["max_rel_err"])
        rng_lo, rng_hi = [float(x) for x in b["measured_range_tok_s"]]
        rows.append(
            {
                "benchmark": b_name,
                "metric": metric_key,
                "execution_profile": prof.name,
                "model": m_cal.name,
                "quant": q_cal.name,
                "batch_size": int(b["batch_size"]),
                "measured_tok_s": meas,
                "measured_range_tok_s": [rng_lo, rng_hi],
                "predicted_tok_s": round(pred_v, 2),
                "in_published_range": rng_lo <= pred_v <= rng_hi,
                "rel_err_pct": round(rel_err * 100.0, 2),
                "max_rel_err_pct": round(max_err * 100.0, 1),
                "within_tolerance": abs(rel_err) <= max_err,
            }
        )
    abs_errs = [abs(r["rel_err_pct"]) for r in rows]
    summary = {
        "n_passed": sum(1 for r in rows if r["within_tolerance"]),
        "n_total": len(rows),
        "mape_pct": round(float(np.mean(abs_errs)), 2) if abs_errs else 0.0,
        "max_abs_err_pct": round(float(np.max(abs_errs)), 2) if abs_errs else 0.0,
    }
    return rows, summary


def run_sim(config_path: Path | None = None, output_dir: Path | None = None) -> dict[str, Any]:
    base_dir = Path(__file__).resolve().parent
    if config_path is None:
        config_path = base_dir / "configs" / "inference_params.toml"
    if output_dir is None:
        output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_toml(config_path)
    arch_raw = load_unified_architectures(config_path.parent)
    sim_cfg = raw["simulation"]
    rng = np.random.default_rng(int(sim_cfg["seed"]))
    n_mc = int(sim_cfg["mc_samples"])

    profiles, u_params, models, quants, mem_tiers, comp_tiers = _load_typed_configs(raw, arch_raw)
    samples = {k: p.sample(rng, n_mc) for k, p in u_params.items()}
    act_nom = u_params["activation_traffic_overhead_frac"].value

    # 1. Disjoint Calibration vs. Held-Out Validation (Frozen Shared Profiles)
    calibration_rows, cal_summary = _evaluate_benchmark_set(
        raw["calibration_benchmarks"], models, quants, profiles, act_nom
    )
    validation_rows, val_summary = _evaluate_benchmark_set(
        raw["validation_benchmarks"], models, quants, profiles, act_nom
    )

    # 2. Workload Acceptance Evaluation (MNCP tiers + CPU/GPU baselines)
    workload_eval: dict[str, list[dict[str, Any]]] = {}
    for wl_name, wl in raw["workloads"].items():
        wl_model = models[str(wl["model"])]
        wl_quant = quants[str(wl["quant"])]
        wl_rows: list[dict[str, Any]] = []
        for mem_name, mem in mem_tiers.items():
            for comp_name, comp in comp_tiers.items():
                dram_arr = samples["dram_eff_ddr5"] if mem.mem_family == "ddr5" else samples["dram_eff_lpddr5x"]
                util_arr = samples["matrix_util_fpga"] if comp.kind == "fpga" else samples["matrix_util_npu"]
                ttfts = np.empty(n_mc)
                toks = np.empty(n_mc)
                fits = True
                for i in range(n_mc):
                    out = evaluate_inference_point(
                        wl_model, wl_quant, mem.peak_bw_gbs, float(dram_arr[i]),
                        comp.peak_matrix_tops, float(util_arr[i]), comp.vector_gops, comp.sram_mb,
                        int(wl["prompt_len"]), int(wl["context_len"]), int(wl["batch_size"]),
                        float(samples["activation_traffic_overhead_frac"][i]), 0.0,
                        float(samples["sparse_moe_bw_factor_npu"][i]), float(samples["layer_sync_us_npu"][i]),
                    )
                    ttfts[i] = float(out["ttft_s"])
                    toks[i] = float(out["decode_tok_s"])
                    if float(out["total_mem_gb"]) > mem.max_capacity_gb:
                        fits = False
                pass_prob = float(np.mean((ttfts <= float(wl["max_ttft_s"])) & (toks >= float(wl["min_decode_tok_s"])))) if fits else 0.0
                wl_rows.append(
                    {
                        "memory": mem_name,
                        "mem_family": mem.mem_family,
                        "bus_width_bits": mem.bus_width_bits,
                        "compute": comp_name,
                        "compute_kind": comp.kind,
                        "fits_ram": fits,
                        "ttft_s": summarize_samples(ttfts),
                        "decode_tok_s": summarize_samples(toks),
                        "pass_prob": round(pass_prob, 3),
                    }
                )
        workload_eval[wl_name] = wl_rows

    # 3. Controlled Matched Comparisons (MoE-235B-A22B, Q4_K_M, Entry-Partner-NPU, Interactive-Chat)
    chat_npu = {r["memory"]: r for r in workload_eval["Interactive-Chat"] if r["compute"] == "Entry-Partner-NPU"}
    matched_comparisons = {
        "matched_512bit_bus": {k: chat_npu[k] for k in ["8ch-DDR5-6400", "4x-SOCAMM2-LP5X-9600"]},
        "matched_768bit_bus": {k: chat_npu[k] for k in ["12ch-DDR5-6400", "12ch-MRDIMM-8800", "6x-SOCAMM2-LP5X-9600"]},
        "matched_614gbs_peak_bw": {k: chat_npu[k] for k in ["12ch-DDR5-6400", "4x-SOCAMM2-LP5X-9600"]},
    }

    # 4. Full Declared Sweeps (using typed mem_family dram_eff & fits_ram check)
    nom_prof = profiles["mncp_dedicated_npu"]
    ref_mem = mem_tiers["12ch-DDR5-6400"]
    ref_comp = comp_tiers["Entry-Partner-NPU"]

    def _dram_eff_for(mem: MemoryTier) -> float:
        return u_params["dram_eff_ddr5"].value if mem.mem_family == "ddr5" else u_params["dram_eff_lpddr5x"].value

    model_quant_sweep = {
        m_name: {
            q_name: {
                k: round(float(v), 3) if k == "ttft_s" else round(float(v), 2)
                for k, v in evaluate_inference_point(
                    m, q, ref_mem.peak_bw_gbs, _dram_eff_for(ref_mem), ref_comp.peak_matrix_tops,
                    u_params["matrix_util_npu"].value, ref_comp.vector_gops, ref_comp.sram_mb,
                    2048, 8192, 1, act_nom, 0.0, nom_prof.sparse_moe_bw_factor,
                    nom_prof.moe_layer_sync_us if m.is_moe else nom_prof.dense_layer_sync_us,
                ).items()
                if k in ("total_mem_gb", "ttft_s", "decode_tok_s")
            }
            for q_name, q in quants.items()
        }
        for m_name, m in models.items()
    }

    prompt_lengths = [int(x) for x in sim_cfg["prompt_lengths"]]
    context_lengths = [int(x) for x in sim_cfg["context_lengths"]]
    batch_sizes = [int(x) for x in sim_cfg["batch_sizes"]]
    m_ref, q_ref = models["MoE-235B-A22B"], quants["Q4_K_M"]

    prompt_sweep = {
        str(p_len): {
            c_name: round(
                float(
                    evaluate_inference_point(
                        m_ref, q_ref, ref_mem.peak_bw_gbs, _dram_eff_for(ref_mem),
                        comp.peak_matrix_tops,
                        u_params["matrix_util_npu"].value if comp.kind == "npu" else u_params["matrix_util_fpga"].value,
                        comp.vector_gops, comp.sram_mb, p_len, max(p_len, 8192), 1,
                        act_nom, 0.0, nom_prof.sparse_moe_bw_factor, nom_prof.moe_layer_sync_us,
                    )["ttft_s"]
                ),
                3,
            )
            for c_name, comp in comp_tiers.items()
        }
        for p_len in prompt_lengths
    }

    context_sweep = {}
    for ctx in context_lengths:
        context_sweep[str(ctx)] = {}
        for mem_name, mem in mem_tiers.items():
            out = evaluate_inference_point(
                m_ref, q_ref, mem.peak_bw_gbs, _dram_eff_for(mem),
                ref_comp.peak_matrix_tops, u_params["matrix_util_npu"].value,
                ref_comp.vector_gops, ref_comp.sram_mb, 2048, ctx, 1,
                act_nom, 0.0, nom_prof.sparse_moe_bw_factor, nom_prof.moe_layer_sync_us,
            )
            context_sweep[str(ctx)][mem_name] = {
                "decode_tok_s": round(float(out["decode_tok_s"]), 2),
                "fits_ram": float(out["total_mem_gb"]) <= mem.max_capacity_gb,
            }

    batch_sweep = {}
    for bs in batch_sizes:
        batch_sweep[str(bs)] = {}
        for mem_name, mem in mem_tiers.items():
            out = evaluate_inference_point(
                m_ref, q_ref, mem.peak_bw_gbs, _dram_eff_for(mem),
                ref_comp.peak_matrix_tops, u_params["matrix_util_npu"].value,
                ref_comp.vector_gops, ref_comp.sram_mb, 2048, 8192, bs,
                act_nom, 0.0, nom_prof.sparse_moe_bw_factor, nom_prof.moe_layer_sync_us,
            )
            batch_sweep[str(bs)][mem_name] = {
                "decode_tok_s": round(float(out["decode_tok_s"]), 2),
                "fits_ram": float(out["total_mem_gb"]) <= mem.max_capacity_gb,
            }

    # 5. Dual-Regime OAT Sensitivity (covers BOTH ddr5/fpga AND lpddr5x/npu)
    base_oat = {k: p.value for k, p in u_params.items()}
    oat_ddr5_fpga = oat_sensitivity(
        base_oat,
        u_params,
        lambda p: evaluate_inference_point(
            m_ref, q_ref, mem_tiers["12ch-DDR5-6400"].peak_bw_gbs, p["dram_eff_ddr5"],
            comp_tiers["High-Versal-FPGA-Est"].peak_matrix_tops, p["matrix_util_fpga"],
            comp_tiers["High-Versal-FPGA-Est"].vector_gops, comp_tiers["High-Versal-FPGA-Est"].sram_mb,
            8192, 8192, 1, p["activation_traffic_overhead_frac"], 0.0,
            p["sparse_moe_bw_factor_npu"], p["layer_sync_us_npu"],
        )["ttft_s"],
    )
    oat_lpddr5x_npu = oat_sensitivity(
        base_oat,
        u_params,
        lambda p: evaluate_inference_point(
            m_ref, q_ref, mem_tiers["8x-SOCAMM2-LP5X-9600"].peak_bw_gbs, p["dram_eff_lpddr5x"],
            comp_tiers["Entry-Partner-NPU"].peak_matrix_tops, p["matrix_util_npu"],
            comp_tiers["Entry-Partner-NPU"].vector_gops, comp_tiers["Entry-Partner-NPU"].sram_mb,
            2048, 8192, 1, p["activation_traffic_overhead_frac"], 0.0,
            p["sparse_moe_bw_factor_npu"], p["layer_sync_us_npu"],
        )["decode_tok_s"],
    )

    results = {
        "metadata": {
            "config": str(config_path),
            "mc_samples": n_mc,
            "prompt_lengths": prompt_lengths,
            "context_lengths": context_lengths,
            "batch_sizes": batch_sizes,
            "execution_profiles": list(profiles.keys()),
        },
        "calibration_summary": cal_summary,
        "calibration_results": calibration_rows,
        "validation_summary": val_summary,
        "validation_results": validation_rows,
        "matched_comparisons": matched_comparisons,
        "workload_evaluations": workload_eval,
        "sweeps": {
            "model_x_quant": model_quant_sweep,
            "prompt_lengths_ttft_s": prompt_sweep,
            "context_lengths_decode_tok_s": context_sweep,
            "batch_sizes_decode_tok_s": batch_sweep,
        },
        "oat_sensitivity": {
            "lpddr5x_npu_decode_tok_s": oat_lpddr5x_npu,
            "ddr5_fpga_8k_ttft_s": oat_ddr5_fpga,
        },
    }

    (output_dir / "sim1_results.json").write_text(json.dumps(results, indent=2))
    _plot_sim1(results, output_dir / "sim1_inference_roofline.png")
    _print_summary(results)
    return results


def _plot_sim1(results: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)
    fig.suptitle("Sim 1 (Rev 2.3): Calibration vs. Held-Out Validation, Comparisons & Sensitivity", fontsize=12, fontweight="bold")

    ax = axes[0, 0]
    cal = results["calibration_results"]
    val = results["validation_results"]
    lo_b = np.linspace(3, 5000, 100)
    ax.plot(lo_b, lo_b, "k--", label="1:1 Ideal")
    ax.fill_between(lo_b, lo_b * 0.82, lo_b * 1.18, color="green", alpha=0.12, label="±18% Tolerance")
    ax.scatter([c["measured_tok_s"] for c in cal], [c["predicted_tok_s"] for c in cal], color="steelblue", label=f"Calibration ({len(cal)})", zorder=5)
    ax.scatter([v["measured_tok_s"] for v in val], [v["predicted_tok_s"] for v in val], color="darkorange", marker="^", label=f"Held-Out Val ({len(val)})", zorder=6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Measured tok/s (Decode & Prefill)")
    ax.set_ylabel("Predicted tok/s")
    ax.set_title("Calibration vs. Held-Out Validation (Frozen Profiles)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[0, 1]
    rows = [r for r in results["workload_evaluations"]["Interactive-Chat"] if r["compute"] == "Entry-Partner-NPU"]
    names = [r["memory"] for r in rows]
    p50s = [r["decode_tok_s"]["p50"] for r in rows]
    yerr = [
        [max(0.0, r["decode_tok_s"]["p50"] - r["decode_tok_s"]["p10"]) for r in rows],
        [max(0.0, r["decode_tok_s"]["p90"] - r["decode_tok_s"]["p50"]) for r in rows],
    ]
    ax.barh(names, p50s, xerr=yerr, capsize=4, color="teal", alpha=0.8)
    ax.axvline(20.0, color="red", linestyle="--", label="20 tok/s Chat Target")
    ax.set_xlabel("Decode Speed (tok/s, P10–P90)")
    ax.set_title("MoE-235B-A22B Decode Across Memory Tiers (Entry-NPU)")
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    ax = axes[1, 0]
    p_sweep = results["sweeps"]["prompt_lengths_ttft_s"]
    xs = [int(k) for k in p_sweep.keys()]
    for c_name in ["Agilex7-M-FPGA-Est", "High-Versal-FPGA-Est", "High-SRAM-FPGA-Counterfactual", "Entry-Partner-NPU"]:
        ys = [p_sweep[str(x)][c_name] for x in xs]
        ax.plot(xs, ys, marker="o", label=c_name)
    ax.axhline(1.5, color="green", linestyle="--", label="1.5s Chat TTFT")
    ax.axhline(8.0, color="orange", linestyle=":", label="8.0s Agent TTFT")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Prompt Length (tokens)")
    ax.set_ylabel("Prefill TTFT (s)")
    ax.set_title("Prompt Length Sweep (MoE-235B, 12ch-DDR5)")
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1, 1]
    oat = results["oat_sensitivity"]["lpddr5x_npu_decode_tok_s"][:5]
    yn = [r["param"] for r in oat][::-1]
    for i, r in enumerate(oat[::-1]):
        ax.barh(i, abs(r["out_at_high"] - r["out_at_low"]), left=min(r["out_at_low"], r["out_at_high"]), height=0.5, color="coral", alpha=0.8)
    if oat:
        ax.axvline(oat[0]["out_at_base"], color="black", linestyle="--", label=f"Nominal ({oat[0]['out_at_base']:.1f} tok/s)")
    ax.set_yticks(np.arange(len(yn)))
    ax.set_yticklabels(yn, fontsize=8)
    ax.set_xlabel("Decode Speed (tok/s)")
    ax.set_title("OAT Sensitivity (8x-SOCAMM2 + Entry-NPU)")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def _print_summary(results: dict[str, Any]) -> None:
    cs = results["calibration_summary"]
    vs = results["validation_summary"]
    print(f"\n=== SIM 1 (REV 2.3): CALIBRATION ({cs['n_passed']}/{cs['n_total']}, MAPE={cs['mape_pct']}%) & HELD-OUT VALIDATION ({vs['n_passed']}/{vs['n_total']}, MAPE={vs['mape_pct']}%) ===")
    for label, rows in (("CALIBRATION", results["calibration_results"]), ("VALIDATION (HELD-OUT)", results["validation_results"])):
        print(f"  [{label}]")
        for c in rows:
            status = "PASS" if c["within_tolerance"] else "FAIL"
            print(
                f"    {c['benchmark']:46s} | {c['metric']:13s} | "
                f"Meas={c['measured_tok_s']:7.1f} | Pred={c['predicted_tok_s']:7.1f} | "
                f"Err={c['rel_err_pct']:+6.1f}% [{status}]"
            )
    print("\nMatched 614.4 GB/s Peak BW Comparison (12ch-DDR5-6400 vs 4x-SOCAMM2-LP5X-9600):")
    for k, r in results["matched_comparisons"]["matched_614gbs_peak_bw"].items():
        print(f"  {k:24s} ({r['bus_width_bits']}-bit): Dec={r['decode_tok_s']['p50']:.1f} tok/s [{r['decode_tok_s']['p10']:.1f}-{r['decode_tok_s']['p90']:.1f}]")


if __name__ == "__main__":
    run_sim()

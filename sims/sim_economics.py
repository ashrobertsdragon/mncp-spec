"""Sim 6 (Rev 2.2): Calibrated Competitive Economics, Bridge Counterfactual & Multi-Gen TCO."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from .common import load_toml, load_unified_architectures, parse_param, summarize_samples
    from .sim_inference import (
        ComputeTier,
        ExecutionProfile,
        MemoryTier,
        ModelSpec,
        QuantSpec,
        evaluate_inference_point,
    )
except ImportError:  # pragma: no cover
    from common import load_toml, load_unified_architectures, parse_param, summarize_samples
    from sim_inference import (
        ComputeTier,
        ExecutionProfile,
        MemoryTier,
        ModelSpec,
        QuantSpec,
        evaluate_inference_point,
    )


def volume_multiplier(volume: int, ref_vol: float, slope: float, floor: float) -> float:
    """Continuous Wright's-law volume scaling multiplier with floor."""
    return float(max(floor, (max(volume, 1) / ref_vol) ** (-slope)))


def compute_opex_usd(
    active_w: float,
    idle_w: float,
    years: float,
    active_hours_per_day: float,
    usd_per_kwh: float,
) -> float:
    """Compute multi-year electricity OpEx from active and idle duty cycle."""
    idle_hours = max(0.0, 24.0 - active_hours_per_day)
    kwh_per_day = (active_w * active_hours_per_day + idle_w * idle_hours) / 1000.0
    return float(kwh_per_day * 365.25 * years * usd_per_kwh)


def compute_unit_economics_sample(
    volume: int,
    capacity_gb: float,
    layers: float,
    cooling_extra_usd: float,
    bridge_mode: str,
    vol_cfg: dict[str, Any],
    pcb_per_layer_100u: float,
    bridge_fpga_100u: float,
    bridge_asic_10k: float,
    bridge_integrated_mux_100u: float,
    platform_baseboard_nre_usd: float,
    bridge_fpga_nre_usd: float,
    bridge_asic_nre_usd: float,
    bridge_integrated_nre_usd: float,
    socket_usd_100u: float,
    board_misc_usd_100u: float,
    ots_case_psu_cooler_usd: float,
    copprlink_hba_cable_usd: float,
    compute_usd: float,
    dram_usd_per_gb: float,
    gross_margin_frac: float,
) -> dict[str, float]:
    """Compute separated recurring BOM, street prices, NRE/unit, and fully-loaded unit price."""
    ref_v = float(vol_cfg["ref_vol"])
    board_mult = volume_multiplier(volume, ref_v, float(vol_cfg["board_slope"]), float(vol_cfg["board_floor"]))
    comp_mult = volume_multiplier(volume, ref_v, float(vol_cfg["compute_slope"]), float(vol_cfg["compute_floor"]))

    pcb_usd = layers * pcb_per_layer_100u * board_mult
    if bridge_mode == "discrete_fpga":
        bridge_bom_usd = bridge_fpga_100u * board_mult
        bridge_nre_usd = bridge_fpga_nre_usd
    elif bridge_mode == "discrete_asic":
        asic_mult = volume_multiplier(
            volume, float(vol_cfg["asic_ref_vol"]), float(vol_cfg["asic_slope"]), float(vol_cfg["asic_floor"])
        )
        bridge_bom_usd = bridge_asic_10k * asic_mult
        bridge_nre_usd = bridge_asic_nre_usd
    elif bridge_mode == "integrated_no_bridge":
        bridge_bom_usd = bridge_integrated_mux_100u * board_mult
        bridge_nre_usd = bridge_integrated_nre_usd
    else:
        raise ValueError(f"Unknown bridge_mode: {bridge_mode!r}")

    baseboard_bom_usd = pcb_usd + bridge_bom_usd + (socket_usd_100u + board_misc_usd_100u) * board_mult
    chassis_link_bom_usd = ots_case_psu_cooler_usd + copprlink_hba_cable_usd + cooling_extra_usd
    barebones_bom_usd = baseboard_bom_usd + chassis_link_bom_usd
    compute_bom_usd = compute_usd * comp_mult
    ram_bom_usd = capacity_gb * dram_usd_per_gb
    turnkey_recurring_bom_usd = barebones_bom_usd + compute_bom_usd + ram_bom_usd

    inv_margin = 1.0 / (1.0 - gross_margin_frac)
    barebones_platform_street_usd = barebones_bom_usd * inv_margin
    byo_ram_street_usd = (barebones_bom_usd + compute_bom_usd) * inv_margin
    turnkey_recurring_street_usd = turnkey_recurring_bom_usd * inv_margin

    total_nre_usd = platform_baseboard_nre_usd + bridge_nre_usd
    nre_per_unit_usd = total_nre_usd / float(max(volume, 1))
    fully_loaded_street_usd = turnkey_recurring_street_usd + nre_per_unit_usd

    return {
        "barebones_bom_usd": barebones_bom_usd,
        "compute_bom_usd": compute_bom_usd,
        "ram_bom_usd": ram_bom_usd,
        "turnkey_recurring_bom_usd": turnkey_recurring_bom_usd,
        "barebones_platform_street_usd": barebones_platform_street_usd,
        "byo_ram_street_usd": byo_ram_street_usd,
        "turnkey_recurring_street_usd": turnkey_recurring_street_usd,
        "total_nre_usd": total_nre_usd,
        "nre_per_unit_usd": nre_per_unit_usd,
        "fully_loaded_street_usd": fully_loaded_street_usd,
    }


def _build_sim1_models(inf_raw: dict[str, Any]) -> dict[str, ModelSpec]:
    return {
        k: ModelSpec(
            name=k,
            params_total_b=float(v["params_total_b"]),
            params_active_b=float(v["params_active_b"]),
            n_layers=int(v["n_layers"]),
            n_kv_heads=int(v["n_kv_heads"]),
            head_dim=int(v["head_dim"]),
            d_attn=int(v["d_attn"]),
            is_moe=bool(v["is_moe"]),
            mixed_prec_active_frac=float(v["mixed_prec_active_frac"]),
            mla_kv_elems_per_layer=int(v["mla_kv_elems_per_layer"]) if "mla_kv_elems_per_layer" in v else None,
        )
        for k, v in inf_raw["models"].items()
    }


def _build_sim1_quants(inf_raw: dict[str, Any]) -> dict[str, QuantSpec]:
    return {
        k: QuantSpec(
            name=k,
            bytes_per_param=float(v["bytes_per_param"]),
            kv_bytes_per_elem=float(v["kv_bytes_per_elem"]),
            dequant_ops_per_param=float(v["dequant_ops_per_param"]),
            high_prec_bytes_per_param=float(v["high_prec_bytes_per_param"]),
        )
        for k, v in inf_raw["quants"].items()
    }


def _build_sim1_mem_tiers(inf_raw: dict[str, Any], arch_raw: dict[str, Any] | None = None) -> dict[str, MemoryTier]:
    mem_arch = arch_raw["memory_architectures"] if arch_raw is not None else {}
    tier_to_arch = {
        "8ch-DDR5-6400": "8ch-DDR5-RDIMM",
        "12ch-DDR5-6400": "12ch-DDR5-RDIMM",
        "12ch-MRDIMM-8800": "12ch-MRDIMM-8800",
        "4x-SOCAMM2-LP5X-9600": "4x-SOCAMM2-LP5X",
        "6x-SOCAMM2-LP5X-9600": "6x-SOCAMM2-LP5X",
        "8x-SOCAMM2-LP5X-9600": "8x-SOCAMM2-LP5X",
    }
    tiers: dict[str, MemoryTier] = {}
    for k, v in inf_raw["memory_tiers"].items():
        ak = str(v.get("arch_key", tier_to_arch.get(k, "")))
        ma = mem_arch.get(ak, {})
        tiers[k] = MemoryTier(
            name=k,
            peak_bw_gbs=float(ma.get("peak_bw_gbs", v["peak_bw_gbs"])),
            mem_family=str(ma.get("mem_family", v["mem_family"])),
            bus_width_bits=int(ma.get("bus_width_bits", v["bus_width_bits"])),
            max_capacity_gb=float(ma.get("max_capacity_gb", v["max_capacity_gb"])),
        )
    return tiers


def _build_sim1_comp_tiers(inf_raw: dict[str, Any]) -> dict[str, ComputeTier]:
    return {
        k: ComputeTier(
            name=k,
            kind=str(v["kind"]),
            peak_matrix_tops=float(v["peak_matrix_tops"]),
            vector_gops=float(v["vector_gops"]),
            sram_mb=float(v["sram_mb"]),
        )
        for k, v in inf_raw["compute_tiers"].items()
    }


def _build_sim1_profiles(inf_raw: dict[str, Any]) -> dict[str, ExecutionProfile]:
    return {
        k: ExecutionProfile(
            name=k,
            dense_dram_eff=float(v["dense_dram_eff"]),
            sparse_moe_bw_factor=float(v["sparse_moe_bw_factor"]),
            dense_layer_sync_us=float(v["dense_layer_sync_us"]),
            moe_layer_sync_us=float(v["moe_layer_sync_us"]),
            prefill_matrix_util=float(v["prefill_matrix_util"]),
            decode_matrix_util=float(v["decode_matrix_util"]),
        )
        for k, v in inf_raw["execution_profiles"].items()
    }


def eval_mncp_perf_samples(
    model: ModelSpec,
    quant: QuantSpec,
    mem_tier: MemoryTier,
    comp_tier: ComputeTier,
    mem_family: str,
    prompt_len: int,
    context_len: int,
    batch_size: int,
    inf_samples: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate calibrated Sim 1 decode (tok/s) and TTFT (s) samples using explicit typed fields."""
    n_mc = len(next(iter(inf_samples.values())))
    toks = np.empty(n_mc)
    ttfts = np.empty(n_mc)

    if mem_family == "lpddr5x":
        dram_eff_arr = inf_samples["dram_eff_lpddr5x"]
    elif mem_family == "ddr5":
        dram_eff_arr = inf_samples["dram_eff_ddr5"]
    else:
        raise ValueError(f"Unknown mem_family: {mem_family!r}")

    if comp_tier.kind == "fpga":
        util_arr = inf_samples["matrix_util_fpga"]
    elif comp_tier.kind == "npu":
        util_arr = inf_samples["matrix_util_npu"]
    else:
        raise ValueError(f"Unknown compute_tier.kind: {comp_tier.kind!r}")

    moe_bw_arr = inf_samples["sparse_moe_bw_factor_npu"]
    sync_arr = inf_samples["layer_sync_us_npu"]
    act_arr = inf_samples["activation_traffic_overhead_frac"]

    for i in range(n_mc):
        out = evaluate_inference_point(
            model=model,
            quant=quant,
            peak_bw_gbs=mem_tier.peak_bw_gbs,
            dram_eff=float(dram_eff_arr[i]),
            peak_matrix_tops=comp_tier.peak_matrix_tops,
            matrix_util=float(util_arr[i]),
            vector_gops=comp_tier.vector_gops,
            sram_mb=comp_tier.sram_mb,
            prompt_len=prompt_len,
            context_len=context_len,
            batch_size=batch_size,
            activation_traffic_overhead_frac=float(act_arr[i]),
            sparse_moe_bw_factor=float(moe_bw_arr[i]),
            layer_sync_us=float(sync_arr[i]),
        )
        toks[i] = float(out["decode_tok_s"])
        ttfts[i] = float(out["ttft_s"])
    return toks, ttfts


def _eval_arch_econ_samples(
    arch: dict[str, Any],
    volume: int,
    capacity_gb: float,
    bridge_mode: str,
    vol_cfg: dict[str, Any],
    opex_cfg: dict[str, Any],
    bom_samples: dict[str, np.ndarray],
    layers_arr: np.ndarray,
) -> dict[str, np.ndarray]:
    n_mc = len(layers_arr)
    keys = (
        "barebones_platform_street_usd",
        "byo_ram_street_usd",
        "turnkey_recurring_street_usd",
        "nre_per_unit_usd",
        "fully_loaded_street_usd",
        "ram_bom_usd",
        "compute_bom_usd",
    )
    out = {k: np.empty(n_mc) for k in keys}
    dram_key = str(arch["dram_price_key"])
    comp_key = str(arch["compute_price_key"])
    cool_extra = float(arch["cooling_extra_usd"])

    for i in range(n_mc):
        res = compute_unit_economics_sample(
            volume=volume,
            capacity_gb=capacity_gb,
            layers=float(layers_arr[i]),
            cooling_extra_usd=cool_extra,
            bridge_mode=bridge_mode,
            vol_cfg=vol_cfg,
            pcb_per_layer_100u=float(bom_samples["pcb_cost_per_layer_usd_100u"][i]),
            bridge_fpga_100u=float(bom_samples["bridge_fpga_usd_100u"][i]),
            bridge_asic_10k=float(bom_samples["bridge_asic_usd_10k"][i]),
            bridge_integrated_mux_100u=float(bom_samples["bridge_integrated_mux_usd_100u"][i]),
            platform_baseboard_nre_usd=float(bom_samples["platform_baseboard_nre_usd"][i]),
            bridge_fpga_nre_usd=float(bom_samples["bridge_fpga_nre_usd"][i]),
            bridge_asic_nre_usd=float(bom_samples["bridge_asic_nre_usd"][i]),
            bridge_integrated_nre_usd=float(bom_samples["bridge_integrated_nre_usd"][i]),
            socket_usd_100u=float(bom_samples["socket_mezzanine_usd_100u"][i]),
            board_misc_usd_100u=float(bom_samples["board_misc_vrm_retimers_usd"][i]),
            ots_case_psu_cooler_usd=float(bom_samples["ots_case_psu_cooler_usd"][i]),
            copprlink_hba_cable_usd=float(bom_samples["copprlink_hba_cable_usd"][i]),
            compute_usd=float(bom_samples[comp_key][i]),
            dram_usd_per_gb=float(bom_samples[dram_key][i]),
            gross_margin_frac=float(bom_samples["gross_margin_frac"][i]),
        )
        for k in keys:
            out[k][i] = res[k]

    out["opex_5yr_usd"] = np.full(
        n_mc,
        compute_opex_usd(
            float(arch["active_system_w"]),
            float(arch["idle_system_w"]),
            float(opex_cfg["tco_years"]),
            float(opex_cfg["active_hours_per_day"]),
            float(opex_cfg["electricity_usd_per_kwh"]),
        ),
    )
    return out


def run_sim(
    econ_config: Path | None = None,
    inf_config: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    base_dir = Path(__file__).resolve().parent
    if econ_config is None:
        econ_config = base_dir / "configs" / "economics_params.toml"
    if inf_config is None:
        inf_config = base_dir / "configs" / "inference_params.toml"
    if output_dir is None:
        output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    econ_raw = load_toml(econ_config)
    inf_raw = load_toml(inf_config)
    arch_raw = load_unified_architectures(econ_config.parent)
    mem_arch = arch_raw["memory_architectures"]
    arch_map = {
        "8ch-DDR5-HighFPGA": "8ch-DDR5-RDIMM",
        "8ch-DDR5-PartnerNPU": "8ch-DDR5-RDIMM",
        "4x-SOCAMM2-PartnerNPU": "4x-SOCAMM2-LP5X",
        "12ch-DDR5-PartnerNPU": "12ch-DDR5-RDIMM",
        "12ch-MRDIMM-PartnerNPU": "12ch-MRDIMM-8800",
        "6x-SOCAMM2-PartnerNPU": "6x-SOCAMM2-LP5X",
        "8x-SOCAMM2-PartnerNPU": "8x-SOCAMM2-LP5X",
    }
    for aname, acfg in econ_raw["mncp_architectures"].items():
        ak = str(acfg.get("arch_key", arch_map.get(aname, "")))
        if ak in mem_arch:
            ma = mem_arch[ak]
            for k in ("mem_family", "bus_width_bits", "pcb_layers_low", "pcb_layers_high", "can_reuse_existing_dimms"):
                acfg[k] = ma[k]
    sim_cfg = econ_raw["simulation"]
    vol_cfg = econ_raw["volume_scaling"]
    opex_cfg = econ_raw["opex_and_tco"]
    rng = np.random.default_rng(int(sim_cfg["seed"]))
    n_mc = int(sim_cfg["mc_samples"])

    bom_params = {k: parse_param(k, v) for k, v in econ_raw["bom_params"].items()}
    bom_samples = {k: p.sample(rng, n_mc) for k, p in bom_params.items()}
    inf_u = {k: parse_param(k, v) for k, v in inf_raw["uncertainty_params"].items()}
    inf_samples = {k: p.sample(rng, n_mc) for k, p in inf_u.items()}

    models = _build_sim1_models(inf_raw)
    quants = _build_sim1_quants(inf_raw)
    mem_tiers = _build_sim1_mem_tiers(inf_raw, arch_raw)
    comp_tiers = _build_sim1_comp_tiers(inf_raw)
    exec_profiles = _build_sim1_profiles(inf_raw)

    volumes = [int(v) for v in sim_cfg["volumes"]]
    ref_vol = int(sim_cfg["ref_volume"])
    cap_frontier = float(sim_cfg["frontier_capacity_gb"])
    cap_entry = float(sim_cfg["entry_capacity_gb"])
    capacities = [float(c) for c in sim_cfg["capacities_gb"]]

    arch_layers = {
        aname: rng.uniform(float(acfg["pcb_layers_low"]), float(acfg["pcb_layers_high"]), size=n_mc)
        for aname, acfg in econ_raw["mncp_architectures"].items()
    }

    # 1. Full Volume x Architecture Sweep (512 GB across all 4 volumes)
    volume_sweep: list[dict[str, Any]] = []
    for aname, acfg in econ_raw["mncp_architectures"].items():
        for vol in volumes:
            ec = _eval_arch_econ_samples(
                acfg, vol, cap_frontier, str(acfg["bridge_mode"]), vol_cfg, opex_cfg, bom_samples, arch_layers[aname]
            )
            volume_sweep.append(
                {
                    "architecture": aname,
                    "mem_family": str(acfg["mem_family"]),
                    "bus_width_bits": int(acfg["bus_width_bits"]),
                    "can_reuse_existing_dimms": bool(acfg["can_reuse_existing_dimms"]),
                    "volume": vol,
                    "capacity_gb": cap_frontier,
                    "barebones_platform_street_usd": summarize_samples(ec["barebones_platform_street_usd"]),
                    "byo_ram_street_usd": summarize_samples(ec["byo_ram_street_usd"]),
                    "turnkey_recurring_street_usd": summarize_samples(ec["turnkey_recurring_street_usd"]),
                    "nre_per_unit_usd": summarize_samples(ec["nre_per_unit_usd"]),
                    "fully_loaded_street_usd": summarize_samples(ec["fully_loaded_street_usd"]),
                    "opex_5yr_usd": round(float(ec["opex_5yr_usd"][0]), 2),
                }
            )

    # 2. Competitive Track 1: Frontier MoE-671B-A37B-MLA Q4_K_M @ 512 GB (p=512, ctx=2048, b=1)
    m_671 = models["MoE-671B-A37B-MLA"]
    q_4 = quants["Q4_K_M"]
    track1_rows: list[dict[str, Any]] = []
    for aname, acfg in econ_raw["mncp_architectures"].items():
        ec = _eval_arch_econ_samples(
            acfg, ref_vol, cap_frontier, str(acfg["bridge_mode"]), vol_cfg, opex_cfg, bom_samples, arch_layers[aname]
        )
        toks, _ = eval_mncp_perf_samples(
            m_671, q_4, mem_tiers[acfg["mem_tier_key"]], comp_tiers[acfg["compute_tier_key"]],
            str(acfg["mem_family"]), 512, 2048, 1, inf_samples,
        )
        usd_per_toks = ec["turnkey_recurring_street_usd"] / toks
        track1_rows.append(
            {
                "name": aname,
                "kind": "mncp",
                "perf_source": "analytical_sim1_calibrated",
                "model": m_671.name,
                "quant": q_4.name,
                "capacity_gb": cap_frontier,
                "bus_width_bits": int(acfg["bus_width_bits"]),
                "street_price_usd": summarize_samples(ec["turnkey_recurring_street_usd"]),
                "fully_loaded_street_usd": summarize_samples(ec["fully_loaded_street_usd"]),
                "decode_tok_s": summarize_samples(toks),
                "usd_per_tok_s": summarize_samples(usd_per_toks),
            }
        )
    all_inf_benchmarks = {**inf_raw["calibration_benchmarks"], **inf_raw["validation_benchmarks"]}
    for cname, ccfg in econ_raw["competitors"].items():
        if str(ccfg["track"]) != "frontier_671b":
            continue
        cb = all_inf_benchmarks[str(ccfg["cal_benchmark_key"])]
        lo, hi = [float(x) for x in cb["measured_range_tok_s"]]
        meas = float(cb["measured_tok_s"])
        price = float(ccfg["street_price_usd"])
        track1_rows.append(
            {
                "name": cname,
                "kind": "competitor",
                "perf_source": "empirical_measured",
                "model": str(cb["model"]),
                "quant": str(cb["quant"]),
                "capacity_gb": float(ccfg["capacity_gb"]),
                "street_price_usd": {"mean": price, "p10": price, "p50": price, "p90": price, "min": price, "max": price},
                "decode_tok_s": {"mean": meas, "p10": lo, "p50": meas, "p90": hi, "min": lo, "max": hi},
                "usd_per_tok_s": {"p50": round(price / meas, 2)},
            }
        )

    # 3. Competitive Track 2: Entry Dense-70B Q4_K_M @ 128 GB (p=512, ctx=1024, b=1)
    m_70 = models["Dense-70B"]
    track2_rows: list[dict[str, Any]] = []
    for aname, acfg in econ_raw["mncp_architectures"].items():
        if int(acfg["bus_width_bits"]) != 512:
            continue
        ec = _eval_arch_econ_samples(
            acfg, ref_vol, cap_entry, str(acfg["bridge_mode"]), vol_cfg, opex_cfg, bom_samples, arch_layers[aname]
        )
        toks, _ = eval_mncp_perf_samples(
            m_70, q_4, mem_tiers[acfg["mem_tier_key"]], comp_tiers[acfg["compute_tier_key"]],
            str(acfg["mem_family"]), 512, 1024, 1, inf_samples,
        )
        usd_per_toks = ec["turnkey_recurring_street_usd"] / toks
        track2_rows.append(
            {
                "name": aname,
                "kind": "mncp",
                "perf_source": "analytical_sim1_calibrated",
                "model": m_70.name,
                "quant": q_4.name,
                "capacity_gb": cap_entry,
                "street_price_usd": summarize_samples(ec["turnkey_recurring_street_usd"]),
                "decode_tok_s": summarize_samples(toks),
                "usd_per_tok_s": summarize_samples(usd_per_toks),
            }
        )
    for cname, ccfg in econ_raw["competitors"].items():
        if str(ccfg["track"]) != "entry_70b":
            continue
        cb = all_inf_benchmarks[str(ccfg["cal_benchmark_key"])]
        lo, hi = [float(x) for x in cb["measured_range_tok_s"]]
        meas = float(cb["measured_tok_s"])
        price = float(ccfg["street_price_usd"])
        track2_rows.append(
            {
                "name": cname,
                "kind": "competitor",
                "perf_source": "empirical_measured",
                "model": str(cb["model"]),
                "quant": str(cb["quant"]),
                "capacity_gb": float(ccfg["capacity_gb"]),
                "street_price_usd": {"mean": price, "p10": price, "p50": price, "p90": price, "min": price, "max": price},
                "decode_tok_s": {"mean": meas, "p10": lo, "p50": meas, "p90": hi, "min": lo, "max": hi},
                "usd_per_tok_s": {"p50": round(price / meas, 2)},
            }
        )

    # 4. Competitive Track 3: Interactive MoE-235B-A22B Q4_K_M @ 256 GB & 512 GB (p=2048, ctx=8192, b=1)
    m_235 = models["MoE-235B-A22B"]
    track3_rows: list[dict[str, Any]] = []
    for cap_gb in capacities:
        for aname, acfg in econ_raw["mncp_architectures"].items():
            ec = _eval_arch_econ_samples(
                acfg, ref_vol, cap_gb, str(acfg["bridge_mode"]), vol_cfg, opex_cfg, bom_samples, arch_layers[aname]
            )
            toks, ttfts = eval_mncp_perf_samples(
                m_235, q_4, mem_tiers[acfg["mem_tier_key"]], comp_tiers[acfg["compute_tier_key"]],
                str(acfg["mem_family"]), 2048, 8192, 1, inf_samples,
            )
            track3_rows.append(
                {
                    "name": aname,
                    "kind": "mncp",
                    "perf_source": "analytical_sim1_calibrated",
                    "model": m_235.name,
                    "quant": q_4.name,
                    "capacity_gb": cap_gb,
                    "street_price_usd": summarize_samples(ec["turnkey_recurring_street_usd"]),
                    "decode_tok_s": summarize_samples(toks),
                    "ttft_s": summarize_samples(ttfts),
                }
            )
    for cname, ccfg in econ_raw["competitors"].items():
        if str(ccfg["track"]) != "frontier_671b":
            continue
        cb = all_inf_benchmarks[str(ccfg["cal_benchmark_key"])]
        prof = exec_profiles[str(cb["execution_profile"])]
        out_235_dec = evaluate_inference_point(
            model=m_235,
            quant=q_4,
            peak_bw_gbs=float(cb["peak_bw_gbs"]),
            dram_eff=prof.dense_dram_eff,
            peak_matrix_tops=float(cb["peak_matrix_tops"]),
            matrix_util=prof.decode_matrix_util,
            vector_gops=float(cb["vector_gops"]),
            sram_mb=float(cb["sram_mb"]),
            prompt_len=2048,
            context_len=8192,
            batch_size=1,
            activation_traffic_overhead_frac=float(inf_raw["uncertainty_params"]["activation_traffic_overhead_frac"]["value"]),
            sparse_moe_bw_factor=prof.sparse_moe_bw_factor,
            layer_sync_us=prof.moe_layer_sync_us,
        )
        out_235_pre = evaluate_inference_point(
            model=m_235,
            quant=q_4,
            peak_bw_gbs=float(cb["peak_bw_gbs"]),
            dram_eff=prof.dense_dram_eff,
            peak_matrix_tops=float(cb["peak_matrix_tops"]),
            matrix_util=prof.prefill_matrix_util,
            vector_gops=float(cb["vector_gops"]),
            sram_mb=float(cb["sram_mb"]),
            prompt_len=2048,
            context_len=8192,
            batch_size=1,
            activation_traffic_overhead_frac=float(inf_raw["uncertainty_params"]["activation_traffic_overhead_frac"]["value"]),
            sparse_moe_bw_factor=prof.sparse_moe_bw_factor,
            layer_sync_us=prof.moe_layer_sync_us,
        )
        price = float(ccfg["street_price_usd"])
        tok = float(out_235_dec["decode_tok_s"])
        track3_rows.append(
            {
                "name": cname,
                "kind": "competitor",
                "perf_source": "analytical_sim1_calibrated",
                "model": m_235.name,
                "quant": q_4.name,
                "capacity_gb": float(ccfg["capacity_gb"]),
                "street_price_usd": {"mean": price, "p10": price, "p50": price, "p90": price, "min": price, "max": price},
                "decode_tok_s": {"mean": tok, "p10": tok, "p50": tok, "p90": tok, "min": tok, "max": tok},
                "ttft_s": {"p50": round(float(out_235_pre["ttft_s"]), 3)},
            }
        )

    # 5. Bridge Architecture Counterfactual (6x-SOCAMM2-PartnerNPU @ 512 GB across modes x volumes)
    bc_cfg = econ_raw["bridge_counterfactual"]
    bc_arch_name = str(bc_cfg["base_architecture"])
    bc_arch = econ_raw["mncp_architectures"][bc_arch_name]
    bc_cap = float(bc_cfg["capacity_gb"])
    bc_rows: list[dict[str, Any]] = []
    bc_map: dict[tuple[str, int], dict[str, Any]] = {}
    for mode in bc_cfg["modes"]:
        for vol in volumes:
            ec = _eval_arch_econ_samples(
                bc_arch, vol, bc_cap, str(mode), vol_cfg, opex_cfg, bom_samples, arch_layers[bc_arch_name]
            )
            row = {
                "architecture": bc_arch_name,
                "bridge_mode": str(mode),
                "volume": vol,
                "capacity_gb": bc_cap,
                "turnkey_recurring_street_usd": summarize_samples(ec["turnkey_recurring_street_usd"]),
                "nre_per_unit_usd": summarize_samples(ec["nre_per_unit_usd"]),
                "fully_loaded_street_usd": summarize_samples(ec["fully_loaded_street_usd"]),
            }
            bc_rows.append(row)
            bc_map[(str(mode), vol)] = row

    # Exact nominal ASIC vs FPGA break-even volume via bisection on recurring + NRE/V
    inv_m_nom = 1.0 / (1.0 - bom_params["gross_margin_frac"].value)
    delta_nre = bom_params["bridge_asic_nre_usd"].value - bom_params["bridge_fpga_nre_usd"].value
    lo_v, hi_v = 1000.0, 200000.0
    for _ in range(40):
        mid_v = 0.5 * (lo_v + hi_v)
        fpga_tot = (
            bom_params["bridge_fpga_usd_100u"].value
            * volume_multiplier(int(round(mid_v)), float(vol_cfg["ref_vol"]), float(vol_cfg["board_slope"]), float(vol_cfg["board_floor"]))
            * inv_m_nom
            + bom_params["bridge_fpga_nre_usd"].value / mid_v
        )
        asic_tot = (
            bom_params["bridge_asic_usd_10k"].value
            * volume_multiplier(int(round(mid_v)), float(vol_cfg["asic_ref_vol"]), float(vol_cfg["asic_slope"]), float(vol_cfg["asic_floor"]))
            * inv_m_nom
            + bom_params["bridge_asic_nre_usd"].value / mid_v
        )
        if asic_tot > fpga_tot:
            lo_v = mid_v
        else:
            hi_v = mid_v
    asic_breakeven = int(round(0.5 * (lo_v + hi_v)))
    del delta_nre
    no_bridge_savings_ref = round(
        bc_map[("discrete_fpga", ref_vol)]["fully_loaded_street_usd"]["p50"]
        - bc_map[("integrated_no_bridge", ref_vol)]["fully_loaded_street_usd"]["p50"],
        2,
    )

    # 6. Multi-Generation Modular Lifecycle TCO (5-Year / 2-Gen @ 512 GB, ref_vol)
    tco_rows: list[dict[str, Any]] = []
    gen2_mult = float(opex_cfg["gen2_compute_price_mult"])
    resale_frac = float(opex_cfg["monolithic_resale_frac"])
    resale_ddr5 = float(opex_cfg["dimm_resale_frac_ddr5"])
    resale_socamm2 = float(opex_cfg["dimm_resale_frac_socamm2"])
    mac_256 = float(opex_cfg["mac_studio_256gb_street_usd"])

    mncp_tco_specs = [
        ("12ch-DDR5-PartnerNPU (Turnkey)", "12ch-DDR5-PartnerNPU", "discrete_fpga", False),
        ("12ch-DDR5-PartnerNPU (BYO-RAM)", "12ch-DDR5-PartnerNPU", "discrete_fpga", True),
        ("12ch-MRDIMM-PartnerNPU", "12ch-MRDIMM-PartnerNPU", "discrete_fpga", False),
        ("6x-SOCAMM2-PartnerNPU", "6x-SOCAMM2-PartnerNPU", "discrete_fpga", False),
        ("6x-SOCAMM2-NoBridge", "6x-SOCAMM2-PartnerNPU", "integrated_no_bridge", False),
        ("8x-SOCAMM2-PartnerNPU", "8x-SOCAMM2-PartnerNPU", "discrete_fpga", False),
    ]
    for label, aname, bmode, byo_ram in mncp_tco_specs:
        acfg = econ_raw["mncp_architectures"][aname]
        ec_512 = _eval_arch_econ_samples(acfg, ref_vol, cap_frontier, bmode, vol_cfg, opex_cfg, bom_samples, arch_layers[aname])
        ec_256 = _eval_arch_econ_samples(acfg, ref_vol, 256.0, bmode, vol_cfg, opex_cfg, bom_samples, arch_layers[aname])
        inv_m_arr = 1.0 / (1.0 - bom_samples["gross_margin_frac"])
        dimm_resale = resale_socamm2 if str(acfg["mem_family"]) == "lpddr5x" else resale_ddr5

        gen1_arr = ec_512["byo_ram_street_usd"] if byo_ram else ec_512["turnkey_recurring_street_usd"]
        nre_arr = ec_512["nre_per_unit_usd"]
        ram_256_retail = ec_256["ram_bom_usd"]
        ram_512_retail = ec_512["ram_bom_usd"]
        base_256_arr = ec_256["byo_ram_street_usd"] if byo_ram else ec_256["turnkey_recurring_street_usd"]
        inc_1dpc_swap_arr = base_256_arr + (ram_512_retail - ram_256_retail * dimm_resale)
        inc_add_slots_arr = base_256_arr + ram_256_retail

        gen2_arr = (ec_512["compute_bom_usd"] * inv_m_arr) * gen2_mult
        opex_5yr = float(ec_512["opex_5yr_usd"][0])
        tco_rec_arr = gen1_arr + gen2_arr + opex_5yr
        tco_loaded_arr = gen1_arr + nre_arr + gen2_arr + opex_5yr

        tco_rows.append(
            {
                "system": label,
                "kind": "mncp",
                "can_reuse_existing_dimms": bool(acfg["can_reuse_existing_dimms"]),
                "gen1_acquisition_usd": round(float(np.mean(gen1_arr)), 1),
                "gen1_nre_per_unit_usd": round(float(np.mean(nre_arr)), 1),
                "incremental_256_to_512_1dpc_swap_usd": round(float(np.mean(inc_1dpc_swap_arr)), 1),
                "incremental_256_to_512_add_slots_usd": round(float(np.mean(inc_add_slots_arr)), 1),
                "gen2_compute_upgrade_usd": round(float(np.mean(gen2_arr)), 1),
                "opex_5yr_usd": round(opex_5yr, 1),
                "total_5yr_2gen_tco_recurring_usd": round(float(np.mean(tco_rec_arr)), 1),
                "total_5yr_2gen_tco_loaded_usd": round(float(np.mean(tco_loaded_arr)), 1),
                "tco_recurring_summary": summarize_samples(tco_rec_arr),
                "tco_loaded_summary": summarize_samples(tco_loaded_arr),
            }
        )

    for cname, ccfg in econ_raw["competitors"].items():
        if str(ccfg["track"]) != "frontier_671b":
            continue
        gen1 = float(ccfg["street_price_usd"])
        upg_type = str(ccfg["upgrade_type"])
        if upg_type == "monolithic":
            gen2_upg = gen1 * (1.0 - resale_frac)
            inc_1dpc_swap = mac_256 + gen1 - (mac_256 * resale_frac)
            inc_add_slots = inc_1dpc_swap
        else:
            gen2_upg = float(ccfg["gen2_cpu_upgrade_usd"])
            dram_key = str(ccfg["dram_price_key"])
            ram_256_nom = 256.0 * float(bom_params[dram_key].value)
            inc_1dpc_swap = gen1 + ram_256_nom * (1.0 - resale_ddr5)
            inc_add_slots = gen1  # starting with half-populated DIMM channels leaves free slots
        opex_5yr = compute_opex_usd(
            float(ccfg["active_system_w"]),
            float(ccfg["idle_system_w"]),
            float(opex_cfg["tco_years"]),
            float(opex_cfg["active_hours_per_day"]),
            float(opex_cfg["electricity_usd_per_kwh"]),
        )
        tco_tot = gen1 + gen2_upg + opex_5yr
        tco_rows.append(
            {
                "system": cname,
                "kind": "competitor",
                "can_reuse_existing_dimms": upg_type == "socketed_cpu",
                "gen1_acquisition_usd": round(gen1, 1),
                "gen1_nre_per_unit_usd": 0.0,
                "incremental_256_to_512_1dpc_swap_usd": round(inc_1dpc_swap, 1),
                "incremental_256_to_512_add_slots_usd": round(inc_add_slots, 1),
                "gen2_compute_upgrade_usd": round(gen2_upg, 1),
                "opex_5yr_usd": round(opex_5yr, 1),
                "total_5yr_2gen_tco_recurring_usd": round(tco_tot, 1),
                "total_5yr_2gen_tco_loaded_usd": round(tco_tot, 1),
                "tco_recurring_summary": {"mean": round(tco_tot, 1), "p10": round(tco_tot, 1), "p50": round(tco_tot, 1), "p90": round(tco_tot, 1)},
                "tco_loaded_summary": {"mean": round(tco_tot, 1), "p10": round(tco_tot, 1), "p50": round(tco_tot, 1), "p90": round(tco_tot, 1)},
            }
        )

    results = {
        "metadata": {
            "econ_config": str(econ_config),
            "inf_config": str(inf_config),
            "mc_samples": n_mc,
            "ref_volume": ref_vol,
        },
        "volume_sweep": volume_sweep,
        "competitive_tracks": {
            "track1_frontier_671b_512gb": track1_rows,
            "track2_entry_70b_128gb": track2_rows,
            "track3_interactive_235b": track3_rows,
        },
        "bridge_counterfactual": {
            "rows": bc_rows,
            "asic_vs_fpga_breakeven_units": asic_breakeven,
            "integrated_no_bridge_savings_at_ref_vol_usd": no_bridge_savings_ref,
        },
        "lifecycle_tco_5yr": tco_rows,
    }
    (output_dir / "sim6_results.json").write_text(json.dumps(results, indent=2))
    _plot_sim6(results, output_dir / "sim6_economics_pareto.png")
    _print_summary(results)
    return results


def _plot_sim6(results: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), dpi=150)
    fig.suptitle("Sim 6 (Rev 2.2): Calibrated Competitive Economics, Bridge Counterfactual & 5-Yr TCO", fontsize=12, fontweight="bold")

    # Panel 0: Track 1 Frontier 671B Q4 @ 512 GB
    ax = axes[0]
    for r in results["competitive_tracks"]["track1_frontier_671b_512gb"]:
        x = r["street_price_usd"]["p50"]
        y = r["decode_tok_s"]["p50"]
        xerr = [[max(0.0, x - r["street_price_usd"]["p10"])], [max(0.0, r["street_price_usd"]["p90"] - x)]]
        yerr = [[max(0.0, y - r["decode_tok_s"]["p10"])], [max(0.0, r["decode_tok_s"]["p90"] - y)]]
        if r["kind"] == "mncp":
            ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="o", capsize=3, label=f"{r['name']} (Sim1)")
        else:
            ax.errorbar(x, y, yerr=yerr, fmt="X", markersize=8, color="black", capsize=3)
            ax.annotate(f"{r['name']}\n(Meas)", (x, y), textcoords="offset points", xytext=(5, 3), fontsize=6.8)
    ax.set_xlabel("Turnkey Street Price (USD, P10–P90)")
    ax.set_ylabel("MoE-671B Q4 Decode (tok/s)")
    ax.set_title("Track 1: 671B Q4 @ 512 GB (1k Vol)")
    ax.legend(fontsize=6.5, loc="upper left")
    ax.grid(True, alpha=0.3)

    # Panel 1: Bridge Counterfactual vs Production Volume
    ax = axes[1]
    bc_rows = results["bridge_counterfactual"]["rows"]
    for mode, color, label in (
        ("discrete_fpga", "steelblue", "Discrete Bridge FPGA"),
        ("discrete_asic", "darkorange", "Discrete Bridge ASIC ($6M NRE)"),
        ("integrated_no_bridge", "seagreen", "Integrated Host Link (No Bridge)"),
    ):
        sub = sorted([r for r in bc_rows if r["bridge_mode"] == mode], key=lambda d: d["volume"])
        vols = [r["volume"] for r in sub]
        vals = [r["fully_loaded_street_usd"]["p50"] for r in sub]
        ax.plot(vols, vals, marker="o", color=color, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Production Volume (units, log scale)")
    ax.set_ylabel("Fully-Loaded Unit Price (USD, incl. NRE/u)")
    ax.set_title("Bridge Counterfactual (6x-SOCAMM2, 512 GB)")
    ax.legend(fontsize=7.2)
    ax.grid(True, which="both", alpha=0.3)

    # Panel 2: 5-Year / 2-Generation Lifecycle TCO (with explicit NRE/u)
    ax = axes[2]
    tco = results["lifecycle_tco_5yr"]
    names = [r["system"] for r in tco][::-1]
    g1 = np.array([r["gen1_acquisition_usd"] for r in tco][::-1])
    nre = np.array([r["gen1_nre_per_unit_usd"] for r in tco][::-1])
    g2 = np.array([r["gen2_compute_upgrade_usd"] for r in tco][::-1])
    opex = np.array([r["opex_5yr_usd"] for r in tco][::-1])
    y_pos = np.arange(len(names))
    ax.barh(y_pos, g1, color="steelblue", label="Gen-1 Recurring")
    ax.barh(y_pos, nre, left=g1, color="coral", label="Gen-1 NRE/u @ 1k")
    ax.barh(y_pos, g2, left=g1 + nre, color="goldenrod", label="Gen-2 Compute Upgrade")
    ax.barh(y_pos, opex, left=g1 + nre + g2, color="slategray", label="5-Yr Electricity OpEx")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=7.2)
    ax.set_xlabel("5-Year / 2-Gen Total Cost of Ownership (USD)")
    ax.set_title("5-Yr / 2-Gen Modular TCO @ 512 GB")
    ax.legend(fontsize=6.8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def _print_summary(results: dict[str, Any]) -> None:
    ref_v = results["metadata"]["ref_volume"]
    print(f"\n=== SIM 6 (REV 2.2): CALIBRATED ECONOMICS, BRIDGE COUNTERFACTUAL & 5-YR TCO (ref_vol={ref_v}) ===")

    print("\n  --- Track 1: Frontier MoE-671B-A37B-MLA Q4_K_M @ 512 GB ---")
    for r in results["competitive_tracks"]["track1_frontier_671b_512gb"]:
        p = r["street_price_usd"]["p50"]
        t = r["decode_tok_s"]["p50"]
        u = r["usd_per_tok_s"]["p50"]
        print(f"    {r['name']:32s} [{r['perf_source']:24s}] | Street=${p:7,.0f} | Dec={t:5.1f} tok/s | $/tok_s=${u:6,.0f}")

    print("\n  --- Track 2: Entry Dense-70B Q4_K_M @ 128 GB ---")
    for r in results["competitive_tracks"]["track2_entry_70b_128gb"]:
        p = r["street_price_usd"]["p50"]
        t = r["decode_tok_s"]["p50"]
        u = r["usd_per_tok_s"]["p50"]
        print(f"    {r['name']:32s} [{r['perf_source']:24s}] | Street=${p:7,.0f} | Dec={t:5.1f} tok/s | $/tok_s=${u:6,.0f}")

    print("\n  --- Bridge Counterfactual (6x-SOCAMM2-PartnerNPU @ 512 GB) ---")
    bc = results["bridge_counterfactual"]
    for r in bc["rows"]:
        rec = r["turnkey_recurring_street_usd"]["p50"]
        nre = r["nre_per_unit_usd"]["p50"]
        tot = r["fully_loaded_street_usd"]["p50"]
        print(f"    {r['bridge_mode']:20s} @ vol={r['volume']:5d} | Recurring=${rec:7,.0f} + NRE/u=${nre:7,.0f} = Loaded=${tot:7,.0f}")
    print(f"    ASIC vs FPGA break-even volume: ~{bc['asic_vs_fpga_breakeven_units']:,} units | Integrated savings @ {ref_v}u: ${bc['integrated_no_bridge_savings_at_ref_vol_usd']:,.0f}/unit")

    print("\n  --- 5-Year / 2-Generation Modular TCO @ 512 GB (Mean Component Accounting) ---")
    for r in results["lifecycle_tco_5yr"]:
        print(
            f"    {r['system']:32s} | Gen1=${r['gen1_acquisition_usd']:7,.0f} NRE/u=${r['gen1_nre_per_unit_usd']:5,.0f} | "
            f"256->512(1DPC)=${r['incremental_256_to_512_1dpc_swap_usd']:7,.0f} | Gen2Upg=${r['gen2_compute_upgrade_usd']:5,.0f} | "
            f"OpEx5y=${r['opex_5yr_usd']:5,.0f} | TCO(Rec)=${r['total_5yr_2gen_tco_recurring_usd']:7,.0f} TCO(Loaded)=${r['total_5yr_2gen_tco_loaded_usd']:7,.0f}"
        )


if __name__ == "__main__":
    run_sim()

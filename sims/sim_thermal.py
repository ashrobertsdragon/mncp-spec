"""Sim 4 (Rev 2.3): Mass- & Energy-Conserving Thermal RC ODE & Calibrated Acoustics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

try:
    from .common import load_toml, load_unified_architectures, oat_sensitivity, parse_param, summarize_samples
except ImportError:  # pragma: no cover
    from common import load_toml, load_unified_architectures, oat_sensitivity, parse_param, summarize_samples


def _single_fan_dba(fan_cfg: dict[str, Any], rpm: float) -> float:
    """Compute single-fan acoustic emission (dBA) at RPM with motor floor."""
    u = rpm / float(fan_cfg["ref_rpm"])
    dba_aero = float(fan_cfg["ref_dba_single"]) + 50.0 * float(np.log10(max(u, 0.2)))
    return 10.0 * float(np.log10(10.0 ** (float(fan_cfg["motor_floor_dba_single"]) / 10.0) + 10.0 ** (dba_aero / 10.0)))


def fan_operating_point(
    rpm: float,
    k_sys_1e4: float,
    fan_cfg: dict[str, Any],
    psu_dba: float = 22.0,
    vrm_dba: float = 18.0,
    has_liquid_loop: bool = False,
    aio_pump_dba: float = 25.0,
    obstruction_db_penalty: float = 1.8,
    rad_airflow_cfm_factor: float = 1.0,
    ind_mem_fan_cfm_at_ref: float = 0.0,
    ind_mem_fan_dba_at_ref: float = 0.0,
) -> dict[str, float]:
    """Solve P-Q intersection for N parallel chassis fans strictly within [rpm_min, rpm_max]."""
    rpm_min = float(fan_cfg.get("rpm_min", 400.0))
    rpm_max = float(fan_cfg.get("rpm_max", float(fan_cfg["ref_rpm"])))
    if rpm < rpm_min - 1e-6 or rpm > rpm_max + 1e-6:
        raise ValueError(f"Requested RPM {rpm} outside physical fan bounds [{rpm_min}, {rpm_max}]")

    u = rpm / float(fan_cfg["ref_rpm"])
    n_fans = int(fan_cfg.get("n_fans", fan_cfg.get("n_chassis_fans", 3)))
    pq_exp = float(fan_cfg.get("pq_exponent", 1.6))
    q_max = n_fans * float(fan_cfg["ref_q_max_cfm"]) * u
    p_max = float(fan_cfg["ref_p_max_mmh2o"]) * (u**2)
    k_sys = k_sys_1e4 * 1e-4

    lo, hi = 0.01, q_max
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        p_fan = p_max * max(0.0, 1.0 - (mid / q_max) ** pq_exp)
        p_sys = k_sys * (mid**2)
        if p_fan > p_sys:
            lo = mid
        else:
            hi = mid
    chassis_cfm = 0.5 * (lo + hi) * rad_airflow_cfm_factor
    ind_mem_cfm = ind_mem_fan_cfm_at_ref * u

    dba_single = _single_fan_dba(fan_cfg, rpm)
    dba_chassis_base = dba_single + 10.0 * np.log10(n_fans)
    # Relative turbulence penalty added directly to aerodynamic fan noise
    dba_chassis = dba_chassis_base + obstruction_db_penalty * (k_sys_1e4 / 0.24) * u

    terms = [10.0 ** (dba_chassis / 10.0), 10.0 ** (psu_dba / 10.0), 10.0 ** (vrm_dba / 10.0)]
    if has_liquid_loop:
        terms.append(10.0 ** (aio_pump_dba / 10.0))
    if ind_mem_fan_cfm_at_ref > 0.0 and ind_mem_fan_dba_at_ref > 0.0:
        ind_dba = ind_mem_fan_dba_at_ref + 50.0 * np.log10(max(u, 0.2))
        terms.append(10.0 ** (max(12.0, ind_dba) / 10.0))
    dba_total = 10.0 * np.log10(sum(terms))
    return {
        "cfm": float(chassis_cfm),
        "ind_mem_cfm": float(ind_mem_cfm),
        "dba_fans": float(dba_chassis),
        "dba_total": float(dba_total),
    }


def _compute_branch_airflows(
    chassis_cfm: float,
    ind_mem_cfm: float,
    bypass_frac: float,
    cool_cfg: dict[str, Any],
) -> dict[str, float]:
    s_npu = float(cool_cfg["npu_flow_share"])
    s_mem = float(cool_cfg["mem_flow_share"])
    s_vrm = float(cool_cfg["vrm_bridge_flow_share"])
    if abs((s_npu + s_mem + s_vrm) - 1.0) > 1e-6:
        raise ValueError(f"Flow shares must sum to 1.0, got {s_npu + s_mem + s_vrm}")

    cfm_bypass = chassis_cfm * bypass_frac
    cfm_active = chassis_cfm * (1.0 - bypass_frac)
    cfm_npu = cfm_active * s_npu
    cfm_mem = cfm_active * s_mem + ind_mem_cfm
    cfm_vrm_br = cfm_active * s_vrm
    cfm_tot = chassis_cfm + ind_mem_cfm
    mass_err = abs(cfm_tot - (cfm_bypass + cfm_npu + cfm_mem + cfm_vrm_br))
    return {
        "cfm_tot": cfm_tot,
        "cfm_bypass": cfm_bypass,
        "cfm_npu": cfm_npu,
        "cfm_mem": cfm_mem,
        "cfm_vrm_br": cfm_vrm_br,
        "mass_balance_err_cfm": mass_err,
    }


def eval_steady_thermal(
    npu_tdp_w: float,
    n_mem_modules: int,
    mem_cfg: dict[str, Any],
    w_per_module: float,
    theta_ca_per_mod_ref: float,
    cool_cfg: dict[str, Any],
    fan_cfg: dict[str, Any],
    rpm: float,
    t_amb: float,
    bypass_frac: float,
    psu_dba: float = 22.0,
    vrm_dba: float = 18.0,
    vrm_eff: float = 0.89,
    bridge_power_w: float = 18.0,
    aio_pump_dba: float = 25.0,
    obstruction_db_penalty: float = 1.8,
) -> dict[str, float]:
    """Mass- and energy-conserving multi-branch thermal network."""
    k_sys = float(cool_cfg["k_sys_base_1e4"]) + n_mem_modules * float(mem_cfg["bank_impedance_per_mod_1e4"])
    fan = fan_operating_point(
        rpm, k_sys, fan_cfg, psu_dba, vrm_dba,
        has_liquid_loop=bool(cool_cfg["has_liquid_loop"]),
        aio_pump_dba=aio_pump_dba,
        obstruction_db_penalty=obstruction_db_penalty,
        rad_airflow_cfm_factor=float(cool_cfg["rad_airflow_cfm_factor"]),
        ind_mem_fan_cfm_at_ref=float(cool_cfg["independent_mem_fan_cfm_at_ref"]),
        ind_mem_fan_dba_at_ref=float(cool_cfg["independent_mem_fan_dba_at_ref"]),
    )
    flows = _compute_branch_airflows(fan["cfm"], fan["ind_mem_cfm"], bypass_frac, cool_cfg)

    cp_air_cfm = 0.000566 * 1005.0  # W / (K * CFM)
    c_npu_air = flows["cfm_npu"] * cp_air_cfm
    c_mem_air = flows["cfm_mem"] * cp_air_cfm
    c_vrm_air = flows["cfm_vrm_br"] * cp_air_cfm

    p_mem_tot = n_mem_modules * w_per_module
    p_load_tot = npu_tdp_w + p_mem_tot + bridge_power_w
    p_vrm = p_load_tot * (1.0 / vrm_eff - 1.0)
    q_total_in_w = p_load_tot + p_vrm

    f_pre_npu = float(cool_cfg["preheat_npu_to_mem_frac"])
    f_pre_vrm = float(cool_cfg["preheat_vrm_to_mem_frac"])
    cp_coup = float(cool_cfg["unified_coldplate_coupling_frac"])

    # Unified coldplate transfers a fraction of memory heat into the NPU/radiator liquid loop
    q_mem_to_npu_loop = cp_coup * p_mem_tot
    q_mem_to_mem_air = (1.0 - cp_coup) * p_mem_tot

    q_preheat_mem = f_pre_npu * npu_tdp_w + f_pre_vrm * p_vrm
    q_npu_branch = (1.0 - f_pre_npu) * npu_tdp_w + q_mem_to_npu_loop
    q_vrm_br_branch = (1.0 - f_pre_vrm) * p_vrm + bridge_power_w

    t_air_mem_in = t_amb + q_preheat_mem / c_mem_air
    t_air_mem_out = t_air_mem_in + q_mem_to_mem_air / c_mem_air
    t_air_mem_local = t_air_mem_in + float(mem_cfg["cascade_factor"]) * (q_mem_to_mem_air / c_mem_air)

    # Sensible air heating across NPU, VRM, and Bridge heatsinks
    t_air_npu_local = t_amb + 0.5 * (q_npu_branch / c_npu_air)
    t_air_npu_out = t_amb + q_npu_branch / c_npu_air
    t_air_vrm_local = t_amb + 0.5 * (((1.0 - f_pre_vrm) * p_vrm) / c_vrm_air)
    t_air_bridge_local = t_amb + (((1.0 - f_pre_vrm) * p_vrm) + 0.5 * bridge_power_w) / c_vrm_air
    t_air_vrm_out = t_amb + q_vrm_br_branch / c_vrm_air

    cfm_per_mod = flows["cfm_mem"] / max(n_mem_modules, 1)
    ref_cfm_mod = float(mem_cfg["ref_cfm_per_mod"])
    r_npu = float(cool_cfg["npu_r_internal_c_w"]) + 0.09 * (55.0 / flows["cfm_npu"]) ** 0.6
    r_mem_bulk = theta_ca_per_mod_ref * float(cool_cfg["mem_r_multiplier"]) * (ref_cfm_mod / cfm_per_mod) ** 0.6
    r_vrm = 0.55 * (18.0 / flows["cfm_vrm_br"]) ** 0.6
    r_bridge = 1.25 * (18.0 / flows["cfm_vrm_br"]) ** 0.6

    # NPU sees coldplate/heatsink coupling rise from q_mem_to_npu_loop
    t_npu_j = t_air_npu_local + (npu_tdp_w + q_mem_to_npu_loop * 0.35) * r_npu
    t_mem_bulk = t_air_mem_local + (w_per_module * (1.0 - cp_coup)) * r_mem_bulk + cp_coup * 0.25 * (t_npu_j - t_air_mem_local)
    p_hotspot = w_per_module * float(mem_cfg["hotspot_power_frac"])
    t_mem_hotspot = t_mem_bulk + p_hotspot * float(mem_cfg["hotspot_r_extra_c_per_w"])
    t_vrm = t_air_vrm_local + p_vrm * r_vrm
    t_bridge = t_air_bridge_local + bridge_power_w * r_bridge

    # Exhaust enthalpy conservation check (bypass air stays at t_amb)
    q_exhaust_w = (
        c_npu_air * (t_air_npu_out - t_amb)
        + c_mem_air * (t_air_mem_out - t_amb)
        + c_vrm_air * (t_air_vrm_out - t_amb)
    )

    return {
        "rpm": rpm,
        "cfm": flows["cfm_tot"],
        "cfm_per_mem_mod": float(cfm_per_mod),
        "mass_balance_err_cfm": float(flows["mass_balance_err_cfm"]),
        "dba_total": fan["dba_total"],
        "t_npu_j": float(t_npu_j),
        "t_mem_bulk": float(t_mem_bulk),
        "t_mem_hotspot": float(t_mem_hotspot),
        "t_air_mem_in": float(t_air_mem_in),
        "t_air_mem_out": float(t_air_mem_out),
        "t_vrm": float(t_vrm),
        "t_bridge": float(t_bridge),
        "q_total_in_w": float(q_total_in_w),
        "q_total_exhaust_w": float(q_exhaust_w),
        "energy_balance_err_w": float(abs(q_total_in_w - q_exhaust_w)),
    }


def eval_transient_thermal(
    npu_tdp_w: float,
    n_mem_modules: int,
    mem_cfg: dict[str, Any],
    w_per_module: float,
    theta_ca_per_mod_ref: float,
    cool_cfg: dict[str, Any],
    fan_cfg: dict[str, Any],
    rpm: float,
    t_amb: float,
    bypass_frac: float,
    duty_cycle_prefill: float = 0.25,
    duration_s: float = 300.0,
    vrm_eff: float = 0.89,
    bridge_power_w: float = 18.0,
    cap_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """5-node RC ODE (NPU, VRM, Bridge, memory bulk, memory hotspot) matching steady-state physics."""
    caps = cap_cfg or {
        "c_npu_air_j_k": 350.0, "c_npu_liquid_j_k": 650.0,
        "c_vrm_j_k": 90.0, "c_bridge_j_k": 60.0,
        "c_mem_bulk_j_k": 35.0, "c_mem_hot_j_k": 2.5,
    }
    k_sys = float(cool_cfg["k_sys_base_1e4"]) + n_mem_modules * float(mem_cfg["bank_impedance_per_mod_1e4"])
    fan = fan_operating_point(
        rpm, k_sys, fan_cfg,
        has_liquid_loop=bool(cool_cfg["has_liquid_loop"]),
        rad_airflow_cfm_factor=float(cool_cfg["rad_airflow_cfm_factor"]),
        ind_mem_fan_cfm_at_ref=float(cool_cfg["independent_mem_fan_cfm_at_ref"]),
        ind_mem_fan_dba_at_ref=float(cool_cfg["independent_mem_fan_dba_at_ref"]),
    )
    flows = _compute_branch_airflows(fan["cfm"], fan["ind_mem_cfm"], bypass_frac, cool_cfg)

    cp_air_cfm = 0.000566 * 1005.0
    c_npu_air = flows["cfm_npu"] * cp_air_cfm
    c_mem_air = flows["cfm_mem"] * cp_air_cfm
    c_vrm_air = flows["cfm_vrm_br"] * cp_air_cfm

    cfm_per_mod = flows["cfm_mem"] / max(n_mem_modules, 1)
    ref_cfm_mod = float(mem_cfg["ref_cfm_per_mod"])
    r_npu = float(cool_cfg["npu_r_internal_c_w"]) + 0.09 * (55.0 / flows["cfm_npu"]) ** 0.6
    r_mem_bulk = theta_ca_per_mod_ref * float(cool_cfg["mem_r_multiplier"]) * (ref_cfm_mod / cfm_per_mod) ** 0.6
    r_vrm = 0.55 * (18.0 / flows["cfm_vrm_br"]) ** 0.6
    r_bridge = 1.25 * (18.0 / flows["cfm_vrm_br"]) ** 0.6
    r_hot = float(mem_cfg["hotspot_r_extra_c_per_w"])
    f_hot = float(mem_cfg["hotspot_power_frac"])
    cascade = float(mem_cfg["cascade_factor"])
    f_pre_npu = float(cool_cfg["preheat_npu_to_mem_frac"])
    f_pre_vrm = float(cool_cfg["preheat_vrm_to_mem_frac"])
    cp_coup = float(cool_cfg["unified_coldplate_coupling_frac"])

    c_npu = float(caps["c_npu_liquid_j_k"] if cool_cfg["has_liquid_loop"] else caps["c_npu_air_j_k"])
    c_vrm = float(caps["c_vrm_j_k"])
    c_bridge = float(caps["c_bridge_j_k"])
    c_mem_bulk = float(caps["c_mem_bulk_j_k"])
    c_mem_hot = float(caps["c_mem_hot_j_k"])

    def ode(t: float, y: list[float]) -> list[float]:
        t_npu, t_vrm, t_br, t_mb, t_mh = y
        phase = (t % 60.0) / 60.0
        p_npu = npu_tdp_w if phase < duty_cycle_prefill else 0.45 * npu_tdp_w
        p_mem_tot = n_mem_modules * w_per_module
        p_vrm = (p_npu + p_mem_tot + bridge_power_w) * (1.0 / vrm_eff - 1.0)
        p_hot = w_per_module * (1.0 - cp_coup) * f_hot

        q_mem_to_npu_loop = cp_coup * p_mem_tot
        q_mem_to_mem_air = (1.0 - cp_coup) * p_mem_tot
        q_pre = f_pre_npu * p_npu + f_pre_vrm * p_vrm
        q_npu_branch = (1.0 - f_pre_npu) * p_npu + q_mem_to_npu_loop

        t_air_npu_local = t_amb + 0.5 * (q_npu_branch / c_npu_air)
        t_air_vrm_local = t_amb + 0.5 * (((1.0 - f_pre_vrm) * p_vrm) / c_vrm_air)
        t_air_br_local = t_amb + (((1.0 - f_pre_vrm) * p_vrm) + 0.5 * bridge_power_w) / c_vrm_air
        t_air_mem_local = t_amb + (q_pre + cascade * q_mem_to_mem_air) / c_mem_air

        # Target steady-state equivalents for coupled coldplate
        t_npu_target = t_air_npu_local + (p_npu + q_mem_to_npu_loop * 0.35) * r_npu
        t_mb_coupled_offset = cp_coup * 0.25 * (t_npu - t_air_mem_local)
        p_bulk_direct = (w_per_module * (1.0 - cp_coup)) * (1.0 - f_hot)
        q_hot_to_bulk = (t_mh - t_mb) / r_hot

        return [
            ((t_npu_target - t_npu) / r_npu) / c_npu,
            (p_vrm - (t_vrm - t_air_vrm_local) / r_vrm) / c_vrm,
            (bridge_power_w - (t_br - t_air_br_local) / r_bridge) / c_bridge,
            (p_bulk_direct + q_hot_to_bulk - (t_mb - t_air_mem_local - t_mb_coupled_offset) / r_mem_bulk) / c_mem_bulk,
            (p_hot - q_hot_to_bulk) / c_mem_hot,
        ]

    t_eval = np.linspace(0.0, duration_s, int(duration_s) + 1)
    sol = solve_ivp(ode, (0.0, duration_s), [t_amb, t_amb, t_amb, t_amb, t_amb], t_eval=t_eval, max_step=1.0)
    return {
        "t": t_eval.tolist(),
        "t_npu": sol.y[0].tolist(),
        "t_vrm": sol.y[1].tolist(),
        "t_bridge": sol.y[2].tolist(),
        "t_mem_bulk": sol.y[3].tolist(),
        "t_mem_hotspot": sol.y[4].tolist(),
    }


def run_sim(config_path: Path | None = None, output_dir: Path | None = None) -> dict[str, Any]:
    base_dir = Path(__file__).resolve().parent
    if config_path is None:
        config_path = base_dir / "configs" / "thermal_params.toml"
    if output_dir is None:
        output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_toml(config_path)
    arch_raw = load_unified_architectures(config_path.parent)
    raw["params"]["bridge_power_w"]["value"] = float(arch_raw["shared_system"]["bridge_power_w"])
    mem_arch = arch_raw["memory_architectures"]
    for mk, ak in (("DDR5_RDIMM", "8ch-DDR5-RDIMM"), ("DDR5_MRDIMM_8800", "12ch-MRDIMM-8800"), ("SOCAMM2_LP5X", "4x-SOCAMM2-LP5X")):
        if mk in raw["memory_thermal"] and ak in mem_arch:
            raw["memory_thermal"][mk]["w_per_module_nom"] = float(mem_arch[ak]["w_per_module_nom"])
    sim_cfg = raw["simulation"]
    limits = raw["thermal_limits"]
    caps = raw["thermal_capacitances"]
    rng = np.random.default_rng(int(sim_cfg["seed"]))
    n_mc = int(sim_cfg["mc_samples"])

    u_params = {
        **{k: parse_param(k, v) for k, v in raw["params"].items()},
        **{k: parse_param(k, v) for k, v in raw["acoustic_sources"].items()},
    }
    samples = {k: p.sample(rng, n_mc) for k, p in u_params.items()}

    fan_cal_checks: dict[str, Any] = {}
    for fan_name, fcfg in raw["fans"].items():
        q_mid = float(fcfg["cal_mid_cfm"])
        p_exp = float(fcfg["ref_p_max_mmh2o"]) * (1.0 - (q_mid / float(fcfg["ref_q_max_cfm"])) ** float(fcfg["pq_exponent"]))
        p_meas = float(fcfg["cal_mid_p_mmh2o"])
        fan_cal_checks[fan_name] = {
            "cal_mid_cfm": q_mid,
            "datasheet_p_mmh2o": p_meas,
            "model_p_mmh2o": round(p_exp, 3),
            "rel_err_pct": round(100.0 * (p_exp - p_meas) / p_meas, 2),
        }

    t_npu_max = float(limits["t_npu_max_c"])
    t_vrm_max = float(limits["t_vrm_max_c"])
    t_br_max = float(limits["t_bridge_max_c"])

    scenario_results: list[dict[str, Any]] = []
    max_energy_err = 0.0
    max_mass_err = 0.0

    for sc_name, sc in raw["scenarios"].items():
        mem_cfg = raw["memory_thermal"][str(sc["mem_key"])]
        cool_cfg = raw["cooling_arch"][str(sc["cool_key"])]
        fan_cfg = raw["fans"][str(sc["fan_key"])]
        n_mod = int(sc["n_mem_modules"])
        tdp = float(sc["npu_tdp_w"])
        t_mem_max = float(mem_cfg["t_limit_c"])

        rpm_grid = np.linspace(float(fan_cfg["rpm_min"]), float(fan_cfg["rpm_max"]), 13)
        eval_rpm = float(fan_cfg["rpm_max"])

        w_samples = rng.uniform(*mem_cfg["w_per_module_range"], size=n_mc)
        r_samples = rng.uniform(*mem_cfg["theta_ca_per_mod_ref_range"], size=n_mc)

        feasible_dbas: list[float] = []
        t_mem_eval = np.empty(n_mc)
        t_npu_eval = np.empty(n_mc)
        limit_counts = {"npu": 0, "mem_hotspot": 0, "vrm": 0, "bridge": 0}

        for i in range(n_mc):
            found_dba: float | None = None
            for rpm in rpm_grid:
                res = eval_steady_thermal(
                    tdp, n_mod, mem_cfg, float(w_samples[i]), float(r_samples[i]),
                    cool_cfg, fan_cfg, float(rpm), float(samples["ambient_temp_c"][i]),
                    float(samples["bypass_airflow_frac"][i]), float(samples["psu_fan_dba"][i]),
                    float(samples["vrm_inductor_floor_dba"][i]), float(samples["vrm_efficiency"][i]),
                    float(samples["bridge_power_w"][i]), float(samples["aio_pump_dba"][i]),
                    float(samples["obstruction_turbulence_dba_penalty"][i]),
                )
                max_energy_err = max(max_energy_err, res["energy_balance_err_w"])
                max_mass_err = max(max_mass_err, res["mass_balance_err_cfm"])
                ok = (
                    res["t_npu_j"] <= t_npu_max
                    and res["t_mem_hotspot"] <= t_mem_max
                    and res["t_vrm"] <= t_vrm_max
                    and res["t_bridge"] <= t_br_max
                )
                if found_dba is None and ok:
                    found_dba = res["dba_total"]
                if abs(rpm - eval_rpm) < 1e-3:
                    t_mem_eval[i] = res["t_mem_hotspot"]
                    t_npu_eval[i] = res["t_npu_j"]
                    if res["t_npu_j"] > t_npu_max:
                        limit_counts["npu"] += 1
                    if res["t_mem_hotspot"] > t_mem_max:
                        limit_counts["mem_hotspot"] += 1
                    if res["t_vrm"] > t_vrm_max:
                        limit_counts["vrm"] += 1
                    if res["t_bridge"] > t_br_max:
                        limit_counts["bridge"] += 1
            if found_dba is not None:
                feasible_dbas.append(found_dba)

        feas_prob = len(feasible_dbas) / n_mc
        cond_dba = summarize_samples(np.array(feasible_dbas)) if feasible_dbas else None
        scenario_results.append(
            {
                "scenario": sc_name,
                "mem_key": str(sc["mem_key"]),
                "n_mem_modules": n_mod,
                "npu_tdp_w": tdp,
                "cooling_arch": str(sc["cool_key"]),
                "fan_model": str(sc["fan_key"]),
                "fan_rpm_max": eval_rpm,
                "ambient_range_c": [u_params["ambient_temp_c"].low, u_params["ambient_temp_c"].high],
                "t_mem_hotspot_at_max_rpm_c": summarize_samples(t_mem_eval),
                "t_npu_at_max_rpm_c": summarize_samples(t_npu_eval),
                "feasibility_prob": round(feas_prob, 3),
                "infeasible_count": n_mc - len(feasible_dbas),
                "limiting_component_counts": limit_counts,
                "conditional_min_dba_given_feasible": cond_dba,
            }
        )

    # Transients using externalized config values (duration_s, ambient_worst_c, w_per_module_nom)
    dur_s = float(sim_cfg["transient_duration_s"])
    t_nom = float(sim_cfg["ambient_nominal_c"])
    t_worst = float(sim_cfg["ambient_worst_c"])
    fan_2000 = raw["fans"]["Noctua-NF-A12x25-PWM"]
    mr_cfg = raw["memory_thermal"]["DDR5_MRDIMM_8800"]
    soc_cfg = raw["memory_thermal"]["SOCAMM2_LP5X"]
    mr_r_mid = 0.5 * sum(mr_cfg["theta_ca_per_mod_ref_range"])
    soc_r_mid = 0.5 * sum(soc_cfg["theta_ca_per_mod_ref_range"])

    transients = {
        "MRDIMM_Equiv_Air": eval_transient_thermal(
            350.0, 12, mr_cfg, float(mr_cfg["w_per_module_nom"]), mr_r_mid,
            raw["cooling_arch"]["Equivalent-Open-ATX-Air"], fan_2000, 2000.0, t_worst,
            u_params["bypass_airflow_frac"].value, u_params["duty_cycle_prefill_frac"].value, dur_s,
            u_params["vrm_efficiency"].value, u_params["bridge_power_w"].value, caps,
        ),
        "MRDIMM_AIO_Plus_Ducted": eval_transient_thermal(
            350.0, 12, mr_cfg, float(mr_cfg["w_per_module_nom"]), mr_r_mid,
            raw["cooling_arch"]["AIO-NPU-Plus-Ducted-DIMM-Air"], fan_2000, 2000.0, t_worst,
            u_params["bypass_airflow_frac"].value, u_params["duty_cycle_prefill_frac"].value, dur_s,
            u_params["vrm_efficiency"].value, u_params["bridge_power_w"].value, caps,
        ),
        "SOCAMM2_Unified_AIO": eval_transient_thermal(
            350.0, 8, soc_cfg, float(soc_cfg["w_per_module_nom"]), soc_r_mid,
            raw["cooling_arch"]["Optimized-Unified-AIO-Liquid"], fan_2000, 2000.0, t_worst,
            u_params["bypass_airflow_frac"].value, u_params["duty_cycle_prefill_frac"].value, dur_s,
            u_params["vrm_efficiency"].value, u_params["bridge_power_w"].value, caps,
        ),
    }

    # Focused OAT Sensitivity (Thermal params vs Acoustic params, zero dummy rows)
    thermal_oat_keys = {"ambient_temp_c", "bypass_airflow_frac", "vrm_efficiency", "bridge_power_w"}
    th_defs = {k: v for k, v in u_params.items() if k in thermal_oat_keys}
    base_th = {k: p.value for k, p in th_defs.items()}
    eq_cfg = raw["cooling_arch"]["Equivalent-Open-ATX-Air"]
    oat_steady_mem = oat_sensitivity(
        base_th, th_defs,
        lambda p: eval_steady_thermal(
            350.0, 12, mr_cfg, float(mr_cfg["w_per_module_nom"]), mr_r_mid, eq_cfg, fan_2000, 2000.0,
            p["ambient_temp_c"], p["bypass_airflow_frac"], u_params["psu_fan_dba"].value,
            u_params["vrm_inductor_floor_dba"].value, p["vrm_efficiency"], p["bridge_power_w"],
        )["t_mem_hotspot"],
    )
    oat_duty = oat_sensitivity(
        {"duty_cycle_prefill_frac": u_params["duty_cycle_prefill_frac"].value, "ambient_temp_c": t_nom},
        {"duty_cycle_prefill_frac": u_params["duty_cycle_prefill_frac"], "ambient_temp_c": u_params["ambient_temp_c"]},
        lambda p: max(
            eval_transient_thermal(
                350.0, 12, mr_cfg, float(mr_cfg["w_per_module_nom"]), mr_r_mid, eq_cfg, fan_2000, 2000.0,
                p["ambient_temp_c"], u_params["bypass_airflow_frac"].value, p["duty_cycle_prefill_frac"], 180.0,
                u_params["vrm_efficiency"].value, u_params["bridge_power_w"].value, caps,
            )["t_npu"]
        ),
    )

    results = {
        "metadata": {
            "config": str(config_path),
            "mc_samples": n_mc,
            "ambient_nominal_c": t_nom,
            "ambient_worst_c": t_worst,
            "ambient_c_dist": f"Uniform({u_params['ambient_temp_c'].low}, {u_params['ambient_temp_c'].high})",
            "max_energy_balance_err_w": max_energy_err,
            "max_mass_balance_err_cfm": max_mass_err,
        },
        "fan_calibration_checks": fan_cal_checks,
        "thermal_validation_results": run_thermal_validation(raw, u_params),
        "scenarios": scenario_results,
        "transients_2000rpm_worst_ambient": transients,
        "oat_sensitivity": {"mrdimm_steady_hotspot_c": oat_steady_mem, "transient_peak_npu_c": oat_duty},
    }
    (output_dir / "sim4_results.json").write_text(json.dumps(results, indent=2))
    _plot_sim4(results, output_dir / "sim4_thermal_acoustic.png")
    _print_summary(results)
    return results


def run_thermal_validation(raw: dict[str, Any], u_params: dict[str, Any]) -> list[dict[str, Any]]:
    """Evaluate physical thermal & acoustic validation benchmarks against published envelopes."""
    rows: list[dict[str, Any]] = []
    bypass_nom = u_params["bypass_airflow_frac"].value
    vrm_eff_nom = u_params["vrm_efficiency"].value
    bridge_w_nom = u_params["bridge_power_w"].value
    psu_dba_nom = u_params["psu_fan_dba"].value
    vrm_dba_nom = u_params["vrm_inductor_floor_dba"].value
    pump_dba_nom = u_params["aio_pump_dba"].value
    obs_nom = u_params["obstruction_turbulence_dba_penalty"].value

    for bname, vb in raw.get("thermal_validation_benchmarks", {}).items():
        kind = str(vb["kind"])
        fcfg = raw["fans"][str(vb["fan_key"])]
        rpm = float(vb["rpm"])
        if kind == "single_fan_dba":
            pred = _single_fan_dba(fcfg, rpm)
        else:
            mcfg = raw["memory_thermal"][str(vb["mem_key"])]
            ccfg = raw["cooling_arch"][str(vb["cool_key"])]
            lo_r, hi_r = [float(x) for x in mcfg["theta_ca_per_mod_ref_range"]]
            r_mid = 0.5 * (lo_r + hi_r)
            t_amb = float(vb["t_amb_c"])
            npu_w = float(vb["npu_tdp_w"])
            ss = eval_steady_thermal(
                npu_w, int(vb["n_mem_modules"]), mcfg, float(mcfg["w_per_module_nom"]), r_mid,
                ccfg, fcfg, rpm, t_amb, bypass_nom, psu_dba_nom, vrm_dba_nom,
                vrm_eff_nom, bridge_w_nom, pump_dba_nom, obs_nom,
            )
            if kind == "npu_theta_ja":
                pred = (ss["t_npu_j"] - t_amb) / npu_w
            elif kind == "mem_hotspot_rise_c":
                pred = ss["t_mem_hotspot"] - t_amb
            else:
                raise ValueError(f"Unknown thermal validation kind: {kind!r}")
        lo_v, hi_v = float(vb["min_val"]), float(vb["max_val"])
        rows.append(
            {
                "benchmark": bname,
                "kind": kind,
                "predicted": round(float(pred), 3),
                "expected_range": [lo_v, hi_v],
                "units": str(vb["units"]),
                "within_tolerance": lo_v <= pred <= hi_v,
            }
        )
    return rows


def _plot_sim4(results: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=150)
    fig.suptitle("Sim 4 (Rev 2.3): Thermal Feasibility & Conditional Acoustics (20–35°C Ambient)", fontsize=12, fontweight="bold")

    ax = axes[0]
    labels = [r["scenario"] for r in results["scenarios"]]
    p50s = [r["t_mem_hotspot_at_max_rpm_c"]["p50"] for r in results["scenarios"]]
    yerr = [
        [max(0.0, r["t_mem_hotspot_at_max_rpm_c"]["p50"] - r["t_mem_hotspot_at_max_rpm_c"]["p10"]) for r in results["scenarios"]],
        [max(0.0, r["t_mem_hotspot_at_max_rpm_c"]["p90"] - r["t_mem_hotspot_at_max_rpm_c"]["p50"]) for r in results["scenarios"]],
    ]
    ax.barh(labels, p50s, xerr=yerr, capsize=3, color="coral", alpha=0.8)
    ax.axvline(85.0, color="red", linestyle="--", label="85°C JEDEC Limit")
    ax.set_xlabel("Peak Memory Hotspot Temp @ Max Fan RPM (°C, P10–P90)")
    ax.set_title("Matched Equivalent vs. Independently Optimized Cooling")
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    ax = axes[1]
    for k, col in [("MRDIMM_Equiv_Air", "tab:red"), ("MRDIMM_AIO_Plus_Ducted", "tab:orange"), ("SOCAMM2_Unified_AIO", "tab:blue")]:
        tr = results["transients_2000rpm_worst_ambient"][k]
        ax.plot(tr["t"], tr["t_mem_hotspot"], color=col, label=f"{k} (Hotspot)")
    ax.axhline(85.0, color="red", linestyle=":", label="85°C Limit")
    ax.set_xlabel(f"Time (s) — {results['metadata']['ambient_worst_c']:.0f}°C Worst-Case Ambient @ 2000 RPM")
    ax.set_ylabel("Memory Hotspot Temp (°C)")
    ax.set_title("300s Transient Soak (5-Node RC ODE)")
    ax.legend(fontsize=7.5)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def _print_summary(results: dict[str, Any]) -> None:
    m = results["metadata"]
    print(f"\n=== SIM 4 (REV 2.3): THERMAL, MASS/ENERGY BALANCE (err_E={m['max_energy_balance_err_w']:.2e} W, err_m={m['max_mass_balance_err_cfm']:.2e} CFM) ===")
    for v in results.get("thermal_validation_results", []):
        st = "PASS" if v["within_tolerance"] else "FAIL"
        print(f"  Val {v['benchmark']:34s}: pred={v['predicted']:6.3f} {v['units']} (target {v['expected_range']}) [{st}]")
    for r in results["scenarios"]:
        tm = r["t_mem_hotspot_at_max_rpm_c"]
        tn = r["t_npu_at_max_rpm_c"]
        db = r["conditional_min_dba_given_feasible"]
        db_str = f"{db['p50']:4.1f} [{db['p10']:.1f}-{db['p90']:.1f}]" if db else "INFEASIBLE (None)"
        print(
            f"  {r['scenario']:35s} | T_mem={tm['p50']:4.1f}C | T_npu={tn['p50']:4.1f}C | "
            f"Feas={r['feasibility_prob']*100:5.1f}% | Cond_dBA={db_str}"
        )


if __name__ == "__main__":
    run_sim()

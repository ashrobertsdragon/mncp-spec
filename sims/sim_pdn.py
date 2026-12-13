"""Sim 5 (Rev 2.2): Controlled 1:1 Memory/Connector Power Matrix & Independent Core PDN Sizing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from .common import load_toml, load_unified_architectures, oat_sensitivity, parse_param, summarize_samples
except ImportError:  # pragma: no cover
    from common import load_toml, load_unified_architectures, oat_sensitivity, parse_param, summarize_samples


def eval_atx_power_budget(
    npu_tdp_w: float,
    mem_power_w: float,
    vddq_phy_w: float,
    vddq_v: float,
    bridge_power_w: float,
    eps_connectors: int,
    mem_fed_by_aux_pcie: bool,
    conn_cfg: dict[str, Any],
    psu_cfg: dict[str, Any],
    sb_cfg: dict[str, Any],
    rail_domains: dict[str, Any],
    vrm_aux_eff: float = 0.91,
    fans_pump_w: float = 25.0,
) -> dict[str, Any]:
    """Compute multi-rail 12V current across 3 physical connector domains, PSU tier, and 5VSB margin."""
    p_eps_12v = 0.0
    p_aux_12v = 0.0
    rail_summary: dict[str, dict[str, float]] = {}

    for rname, rd in rail_domains.items():
        p_rail = npu_tdp_w * float(rd["tdp_share_frac"])
        p_in = p_rail / float(rd["vrm_eff"])
        rail_summary[rname] = {
            "voltage_v": float(rd["voltage_v"]),
            "p_out_w": round(p_rail, 1),
            "p_12v_in_w": round(p_in, 1),
        }
        if rd["connector_group"] == "npu_eps":
            p_eps_12v += p_in
        else:
            p_aux_12v += p_in

    p_vddq_12v = vddq_phy_w / vrm_aux_eff
    rail_summary["VDDQ_MEM_IO"] = {
        "voltage_v": float(vddq_v),
        "p_out_w": round(vddq_phy_w, 1),
        "p_12v_in_w": round(p_vddq_12v, 1),
    }
    p_aux_12v += p_vddq_12v

    p_mem_12v = mem_power_w / vrm_aux_eff
    p_br_12v = bridge_power_w / vrm_aux_eff
    p_total_12v = p_eps_12v + p_aux_12v + p_mem_12v + p_br_12v + fans_pump_w
    i_12v_total = p_total_12v / 12.0

    # Three distinct physical 12V connector domains (no blind pooling across ATX24, EPS, or Aux PCIe)
    atx24_cap_a = int(conn_cfg["atx24_12v_pins"]) * float(conn_cfg["atx24_12v_max_a_per_pin"])
    eps_cap_a = eps_connectors * float(conn_cfg["eps8pin_12v_max_a_derated"])
    aux_mem_cap_a = float(conn_cfg["aux_pcie8pin_12v_max_a_derated"]) if mem_fed_by_aux_pcie else 0.0

    if mem_fed_by_aux_pcie:
        i_atx24 = (p_aux_12v + p_br_12v + fans_pump_w) / 12.0
        i_eps = p_eps_12v / 12.0
        i_aux_mem = p_mem_12v / 12.0
        aux_mem_util_pct = 100.0 * (i_aux_mem / max(aux_mem_cap_a, 1e-6))
    else:
        i_atx24 = (p_aux_12v + p_mem_12v + p_br_12v + fans_pump_w) / 12.0
        i_eps = p_eps_12v / 12.0
        i_aux_mem = 0.0
        aux_mem_util_pct = 0.0

    atx24_util_pct = 100.0 * (i_atx24 / atx24_cap_a)
    eps_util_pct = 100.0 * (i_eps / max(eps_cap_a, 1e-6))
    conn_ok = (atx24_util_pct <= 100.0) and (eps_util_pct <= 100.0) and (aux_mem_util_pct <= 100.0)

    sb_w = (
        float(sb_cfg["bridge_mcu_w"])
        + float(sb_cfg["host_link_wake_detect_w"])
        + float(sb_cfg["spi_eeprom_leds_w"])
        + float(sb_cfg["retimer_standby_w"])
    ) * float(sb_cfg["margin_mult"])
    sb_a = sb_w / 5.0
    sb_ok = sb_a <= float(conn_cfg["atx24_5vsb_max_a"])

    psu_tiers = sorted(float(x) for x in psu_cfg["wattages"])
    low_f = float(psu_cfg["optimal_load_frac_low"])
    high_f = float(psu_cfg["optimal_load_frac_high"])
    rec_psu_w = max(psu_tiers)
    for w in psu_tiers:
        if low_f * w <= p_total_12v <= high_f * w:
            rec_psu_w = w
            break
    else:
        for w in psu_tiers:
            if p_total_12v <= high_f * w:
                rec_psu_w = w
                break

    return {
        "p_total_system_w": round(p_total_12v, 1),
        "i_12v_total_a": round(i_12v_total, 2),
        "i_atx24_a": round(i_atx24, 2),
        "atx24_util_pct": round(atx24_util_pct, 1),
        "i_eps_a": round(i_eps, 2),
        "eps_util_pct": round(eps_util_pct, 1),
        "i_aux_mem_a": round(i_aux_mem, 2),
        "aux_mem_util_pct": round(aux_mem_util_pct, 1),
        "connector_ok": conn_ok,
        "recommended_psu_w": rec_psu_w,
        "standby_5vsb_w": round(sb_w, 2),
        "standby_5vsb_a": round(sb_a, 2),
        "standby_5vsb_ok": sb_ok,
        "rail_summary": rail_summary,
    }


def _build_closed_loop_matrix(
    n_phases: int,
    l_ph_nh: float,
    r_dcr_mohm: float,
    c_bulk_uf: float,
    r_esr_bulk_mohm: float,
    c_mlcc_uf: float,
    r_esr_mlcc_mohm: float,
    l_pkg_nh: float,
    r_pkg_mohm: float,
    c_die_uf: float,
    r_loadline_mohm: float,
    kp: float,
    f_sw_khz: float,
) -> tuple[np.ndarray, float, float]:
    """Build exact 5x5 closed-loop state-space matrix A_lin shared by time-domain and Z(f) solvers."""
    l_eq = (l_ph_nh * 1e-9) / n_phases
    r_dcr_eq = (r_dcr_mohm * 1e-3) / n_phases
    c_b = c_bulk_uf * 1e-6
    r_b = r_esr_bulk_mohm * 1e-3
    c_m = c_mlcc_uf * 1e-6
    r_m = r_esr_mlcc_mohm * 1e-3
    l_p = l_pkg_nh * 1e-9
    r_p = r_pkg_mohm * 1e-3
    c_d = c_die_uf * 1e-6
    r_ll = r_loadline_mohm * 1e-3

    kp_eff = kp * min(1.5, f_sw_khz / 600.0)
    g_sum = (1.0 / r_b) + (1.0 / r_m)
    c_i = 1.0 / g_sum
    c_vb = (1.0 / r_b) / g_sum
    c_vm = (1.0 / r_m) / g_sum

    A_lin = np.zeros((5, 5), dtype=float)
    A_lin[0, 0] = (-(1.0 + kp_eff) * (r_ll + c_i) - r_dcr_eq) / l_eq
    A_lin[0, 1] = -(1.0 + kp_eff) * c_vb / l_eq
    A_lin[0, 2] = -(1.0 + kp_eff) * c_vm / l_eq
    A_lin[0, 3] = (1.0 + kp_eff) * c_i / l_eq
    A_lin[1, 0], A_lin[1, 1], A_lin[1, 2], A_lin[1, 3] = c_i / (r_b * c_b), (c_vb - 1.0) / (r_b * c_b), c_vm / (r_b * c_b), -c_i / (r_b * c_b)
    A_lin[2, 0], A_lin[2, 1], A_lin[2, 2], A_lin[2, 3] = c_i / (r_m * c_m), c_vb / (r_m * c_m), (c_vm - 1.0) / (r_m * c_m), -c_i / (r_m * c_m)
    A_lin[3, 0], A_lin[3, 1], A_lin[3, 2], A_lin[3, 3], A_lin[3, 4] = c_i / l_p, c_vb / l_p, c_vm / l_p, (-c_i - r_p) / l_p, -1.0 / l_p
    A_lin[4, 3] = 1.0 / c_d
    return A_lin, c_d, kp_eff


def compute_pdn_impedance_profile(
    v_nom: float,
    v_tol_pct: float,
    i_step_a: float,
    n_phases: int,
    l_ph_nh: float,
    r_dcr_mohm: float,
    c_bulk_uf: float,
    r_esr_bulk_mohm: float,
    c_mlcc_uf: float,
    r_esr_mlcc_mohm: float,
    l_pkg_nh: float,
    r_pkg_mohm: float,
    c_die_uf: float,
    r_loadline_mohm: float,
    kp: float = 60.0,
    f_sw_khz: float = 600.0,
) -> dict[str, Any]:
    """Compute closed-loop frequency-domain PDN impedance Z_pdn(f) from DC and 1 kHz to 100 MHz."""
    A_lin, c_d, _ = _build_closed_loop_matrix(
        n_phases, l_ph_nh, r_dcr_mohm, c_bulk_uf, r_esr_bulk_mohm,
        c_mlcc_uf, r_esr_mlcc_mohm, l_pkg_nh, r_pkg_mohm, c_die_uf, r_loadline_mohm, kp, f_sw_khz,
    )
    b_load = np.array([0.0, 0.0, 0.0, 0.0, -1.0 / c_d], dtype=complex)
    z_dc_mohm = float(abs(np.linalg.solve(-A_lin, b_load.real)[4]) * 1e3)

    freqs_hz = np.logspace(3.0, 8.0, 120)
    z_mohm = np.empty(len(freqs_hz), dtype=float)
    eye5 = np.eye(5, dtype=complex)
    A_c = A_lin.astype(complex)
    for idx, f_hz in enumerate(freqs_hz):
        x = np.linalg.solve(1j * (2.0 * np.pi * f_hz) * eye5 - A_c, b_load)
        z_mohm[idx] = float(abs(x[4]) * 1e3)

    peak_idx = int(np.argmax(z_mohm))
    z_peak_mohm = float(z_mohm[peak_idx])
    z_target_mohm = float((v_nom * (v_tol_pct / 100.0) / max(i_step_a, 1e-6)) * 1e3)
    return {
        "freqs_hz": freqs_hz.tolist(),
        "z_mohm": z_mohm.tolist(),
        "dc_impedance_mohm": round(z_dc_mohm, 4),
        "peak_impedance_mohm": round(z_peak_mohm, 4),
        "peak_freq_khz": round(float(freqs_hz[peak_idx] / 1e3), 2),
        "target_impedance_mohm": round(z_target_mohm, 4),
        "meets_target_impedance": z_peak_mohm <= z_target_mohm,
    }


def simulate_pdn_transient(
    v_nom: float,
    n_phases: int,
    i_idle_a: float,
    i_step_a: float,
    t_rise_us: float,
    l_ph_nh: float,
    r_dcr_mohm: float,
    c_bulk_uf: float,
    r_esr_bulk_mohm: float,
    c_mlcc_uf: float,
    r_esr_mlcc_mohm: float,
    l_pkg_nh: float,
    r_pkg_mohm: float,
    c_die_uf: float,
    r_loadline_mohm: float,
    kp: float = 60.0,
    window_us: float = 80.0,
    f_sw_khz: float = 600.0,
    n_steps: int = 800,
    pre_step_us: float = 2.0,
    load_release_us: float = 40.0,
    i_decode_a: float | None = None,
) -> dict[str, Any]:
    """5-state piecewise-LTI PDN transient (step-up undershoot + load-release overshoot + PWM [0,12V] clamp)."""
    l_eq = (l_ph_nh * 1e-9) / n_phases
    r_dcr_eq = (r_dcr_mohm * 1e-3) / n_phases
    c_b = c_bulk_uf * 1e-6
    r_b = r_esr_bulk_mohm * 1e-3
    c_m = c_mlcc_uf * 1e-6
    r_m = r_esr_mlcc_mohm * 1e-3
    l_p = l_pkg_nh * 1e-9
    r_p = r_pkg_mohm * 1e-3
    c_d = c_die_uf * 1e-6
    r_ll = r_loadline_mohm * 1e-3
    t_r = max(t_rise_us * 1e-6, 1e-8)

    # Per-phase switching ripple & shared 5x5 closed-loop state-space matrix
    di_pp_phase = ((12.0 - v_nom) * v_nom) / ((l_ph_nh * 1e-9) * (f_sw_khz * 1e3) * 12.0)
    A_lin, c_d, kp_eff = _build_closed_loop_matrix(
        n_phases, l_ph_nh, r_dcr_mohm, c_bulk_uf, r_esr_bulk_mohm,
        c_mlcc_uf, r_esr_mlcc_mohm, l_pkg_nh, r_pkg_mohm, c_die_uf, r_loadline_mohm, kp, f_sw_khz,
    )

    g_sum = (1.0 / r_b) + (1.0 / r_m)
    c_i = 1.0 / g_sum
    c_vb = (1.0 / r_b) / g_sum
    c_vm = (1.0 / r_m) / g_sum

    i_peak = i_idle_a + i_step_a
    i_rel_target = i_decode_a if i_decode_a is not None else i_peak
    t_pre = pre_step_us * 1e-6
    t_rel = load_release_us * 1e-6

    v_board_0 = v_nom - i_idle_a * (r_ll + r_dcr_eq / (1.0 + kp_eff))
    v_die_0 = v_board_0 - i_idle_a * r_p

    A_open = np.zeros((5, 5), dtype=float)
    A_open[0, 0] = (-c_i - r_dcr_eq) / l_eq
    A_open[0, 1] = -c_vb / l_eq
    A_open[0, 2] = -c_vm / l_eq
    A_open[0, 3] = c_i / l_eq
    A_open[1, 0], A_open[1, 1], A_open[1, 2], A_open[1, 3] = c_i / (r_b * c_b), (c_vb - 1.0) / (r_b * c_b), c_vm / (r_b * c_b), -c_i / (r_b * c_b)
    A_open[2, 0], A_open[2, 1], A_open[2, 2], A_open[2, 3] = c_i / (r_m * c_m), c_vb / (r_m * c_m), (c_vm - 1.0) / (r_m * c_m), -c_i / (r_m * c_m)
    A_open[3, 0], A_open[3, 1], A_open[3, 2], A_open[3, 3], A_open[3, 4] = c_i / l_p, c_vb / l_p, c_vm / l_p, (-c_i - r_p) / l_p, -1.0 / l_p
    A_open[4, 3] = 1.0 / c_d

    t_end = window_us * 1e-6
    dt = t_end / n_steps
    t_arr = np.linspace(0.0, t_end, n_steps + 1)
    M_lin = np.eye(5) - dt * A_lin
    M_open = np.eye(5) - dt * A_open
    b_lin_0 = ((1.0 + kp_eff) * v_nom) / l_eq

    y = np.array([i_idle_a, v_board_0, v_board_0, i_idle_a, v_die_0], dtype=float)
    v_die_hist = np.empty(n_steps + 1, dtype=float)
    v_die_hist[0] = v_die_0

    for k in range(1, n_steps + 1):
        t_s = t_arr[k]
        if t_s <= t_pre:
            i_load = i_idle_a
        elif t_s < t_pre + t_r:
            i_load = i_idle_a + i_step_a * ((t_s - t_pre) / t_r)
        elif t_s <= t_rel or i_decode_a is None:
            i_load = i_peak
        elif t_s < t_rel + t_r:
            i_load = i_peak - (i_peak - i_rel_target) * ((t_s - t_rel) / t_r)
        else:
            i_load = i_rel_target

        rhs = y.copy()
        rhs[0] += dt * b_lin_0
        rhs[4] -= dt * (i_load / c_d)
        y_cand = np.linalg.solve(M_lin, rhs)

        # Enforce physical [0V, 12V] PWM saturation on v_cmd
        v_board_c = c_i * (y_cand[0] - y_cand[3]) + c_vb * y_cand[1] + c_vm * y_cand[2]
        v_t_c = v_nom - r_ll * y_cand[0]
        v_cmd = v_t_c + kp_eff * (v_t_c - v_board_c)
        if v_cmd < 0.0 or v_cmd > 12.0:
            v_clamp = 0.0 if v_cmd < 0.0 else 12.0
            rhs_o = y.copy()
            rhs_o[0] += dt * (v_clamp / l_eq)
            rhs_o[4] -= dt * (i_load / c_d)
            y = np.linalg.solve(M_open, rhs_o)
        else:
            y = y_cand
        v_die_hist[k] = y[4]

    peak_undershoot_mv = float((v_die_0 - np.min(v_die_hist)) * 1e3)
    if i_decode_a is not None:
        v_die_decode = v_nom - i_rel_target * (r_ll + r_p + r_dcr_eq / (1.0 + kp_eff))
        post_rel = v_die_hist[t_arr >= t_rel]
        peak_overshoot_mv = float(max(0.0, np.max(post_rel) - v_die_decode) * 1e3)
    else:
        peak_overshoot_mv = float(max(0.0, np.max(v_die_hist) - v_die_0) * 1e3)
    dc_droop_analytical_mv = float(i_step_a * (r_ll + r_p + r_dcr_eq / (1.0 + kp_eff)) * 1e3)
    return {
        "t_us": (t_arr * 1e6).tolist(),
        "v_die_v": v_die_hist.tolist(),
        "v_die_initial_v": float(v_die_0),
        "v_die_min_v": float(np.min(v_die_hist)),
        "v_die_max_v": float(np.max(v_die_hist)),
        "peak_droop_mv": peak_undershoot_mv,
        "peak_overshoot_mv": peak_overshoot_mv,
        "phase_ripple_pp_a": round(float(di_pp_phase), 2),
        "dc_droop_analytical_mv": dc_droop_analytical_mv,
        "v_die_final_v": float(v_die_hist[-1]),
    }


def run_sim(config_path: Path | None = None, output_dir: Path | None = None) -> dict[str, Any]:
    base_dir = Path(__file__).resolve().parent
    if config_path is None:
        config_path = base_dir / "configs" / "pdn_params.toml"
    if output_dir is None:
        output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_toml(config_path)
    arch_raw = load_unified_architectures(config_path.parent)
    sim_cfg = raw["simulation"]
    sim_cfg["fans_pump_w"] = float(arch_raw["shared_system"]["fans_pump_w"])
    sim_cfg["bridge_power_w"] = float(arch_raw["shared_system"]["bridge_power_w"])
    raw["npu_tdp_tiers"] = arch_raw["npu_tdp_tiers"]
    for mname, mcfg in raw["memory_configs"].items():
        if mname in arch_raw["memory_architectures"]:
            ma = arch_raw["memory_architectures"][mname]
            for k in ("mem_family", "bus_width_bits", "n_modules", "w_per_module_nom", "vddq_v", "vddq_phy_w_per_mod"):
                mcfg[k] = ma[k]
    vrm_cfg = raw["vrm_params"]
    rng = np.random.default_rng(int(sim_cfg["seed"]))
    n_mc = int(sim_cfg["mc_samples"])

    p_defs = {k: parse_param(k, v) for k, v in raw["pdn_params"].items()}
    samples = {k: p.sample(rng, n_mc) for k, p in p_defs.items()}

    v_nom = float(vrm_cfg["v_core_nom_v"])
    v_tol_mv = v_nom * (float(vrm_cfg["v_tol_pct"]) / 100.0) * 1e3
    kp = float(vrm_cfg["vrm_ctrl_kp"])
    f_sw = float(vrm_cfg["f_sw_khz"])
    vrm_aux_eff = float(vrm_cfg["vrm_aux_eff"])
    ref_phases = int(vrm_cfg["ref_phases"])
    win_us = float(sim_cfg["transient_window_us"])
    n_steps = int(sim_cfg["n_steps"])
    pre_us = float(sim_cfg["pre_step_us"])
    rel_us = float(sim_cfg["load_release_us"])
    core_frac = float(raw["rail_domains"]["VDD_CORE"]["tdp_share_frac"])
    idle_frac = float(sim_cfg["idle_current_frac"])
    dec_frac = float(sim_cfg["decode_current_frac"])
    fans_w = float(sim_cfg["fans_pump_w"])
    bridge_w = float(sim_cfg["bridge_power_w"])
    phase_tiers = [int(p) for p in sim_cfg["vrm_phase_tiers"]]

    # 1. Empirical VR14/SVI3 Calibration & Held-Out Multi-Point Validation
    cal_rows: list[dict[str, Any]] = []
    for cname, cb in raw["calibration_benchmarks"].items():
        cal_n_ph = int(cb["n_phases"])
        cal_scale = cal_n_ph / ref_phases
        out = simulate_pdn_transient(
            v_nom, cal_n_ph, float(cb["i_idle_a"]), float(cb["i_step_a"]), float(cb["t_rise_us"]),
            p_defs["l_ph_nh"].value, p_defs["r_dcr_mohm"].value, p_defs["c_bulk_uf"].value * cal_scale,
            p_defs["r_esr_bulk_mohm"].value / cal_scale, p_defs["c_mlcc_uf"].value, p_defs["r_esr_mlcc_mohm"].value,
            p_defs["l_pkg_nh"].value, p_defs["r_pkg_mohm"].value, p_defs["c_die_uf"].value,
            p_defs["r_loadline_mohm"].value, kp, win_us, f_sw, n_steps, pre_us, rel_us, None,
        )
        droop = out["peak_droop_mv"]
        cal_rows.append(
            {
                "benchmark": cname,
                "measured_droop_mv": float(cb["measured_droop_mv"]),
                "expected_range_mv": [float(cb["min_droop_mv"]), float(cb["max_droop_mv"])],
                "predicted_droop_mv": round(droop, 2),
                "within_tolerance": float(cb["min_droop_mv"]) <= droop <= float(cb["max_droop_mv"]),
            }
        )

    val_rows: list[dict[str, Any]] = []
    for vname, vb in raw.get("validation_benchmarks", {}).items():
        val_n_ph = int(vb["n_phases"])
        val_scale = val_n_ph / ref_phases
        i_dec_v = float(vb["i_decode_a"]) if "i_decode_a" in vb else None
        out = simulate_pdn_transient(
            v_nom, val_n_ph, float(vb["i_idle_a"]), float(vb["i_step_a"]), float(vb["t_rise_us"]),
            p_defs["l_ph_nh"].value, p_defs["r_dcr_mohm"].value, p_defs["c_bulk_uf"].value * val_scale,
            p_defs["r_esr_bulk_mohm"].value / val_scale, p_defs["c_mlcc_uf"].value, p_defs["r_esr_mlcc_mohm"].value,
            p_defs["l_pkg_nh"].value, p_defs["r_pkg_mohm"].value, p_defs["c_die_uf"].value,
            p_defs["r_loadline_mohm"].value, kp, win_us, f_sw, n_steps, pre_us, rel_us, i_dec_v,
        )
        metric_k = str(vb["metric"])
        pred_v = float(out[metric_k])
        lo_mv, hi_mv = float(vb["min_mv"]), float(vb["max_mv"])
        val_rows.append(
            {
                "benchmark": vname,
                "metric": metric_k,
                "expected_range_mv": [lo_mv, hi_mv],
                "predicted_mv": round(pred_v, 2),
                "within_tolerance": lo_mv <= pred_v <= hi_mv,
            }
        )

    # Frequency-domain PDN Impedance Profiles Z_pdn(f)
    z_profiles: dict[str, Any] = {}
    v_tol_pct = float(vrm_cfg["v_tol_pct"])
    for label, tdp_w, n_ph in (("250W-16ph", 250.0, 16), ("350W-16ph", 350.0, 16), ("350W-20ph", 350.0, 20)):
        scale = n_ph / ref_phases
        i_step_z = (1.0 - idle_frac) * (core_frac * tdp_w) / v_nom
        zp = compute_pdn_impedance_profile(
            v_nom, v_tol_pct, i_step_z, n_ph,
            p_defs["l_ph_nh"].value, p_defs["r_dcr_mohm"].value,
            p_defs["c_bulk_uf"].value * scale, p_defs["r_esr_bulk_mohm"].value / scale,
            p_defs["c_mlcc_uf"].value, p_defs["r_esr_mlcc_mohm"].value,
            p_defs["l_pkg_nh"].value, p_defs["r_pkg_mohm"].value,
            p_defs["c_die_uf"].value, p_defs["r_loadline_mohm"].value, kp, f_sw,
        )
        z_profiles[label] = {
            k: v for k, v in zp.items() if k not in ("freqs_hz", "z_mohm")
        }

    # 2. Experiment A: Controlled 1:1 Memory & Connector Power Matrix (TDP Tier x Memory Config x Feed Mode)
    mem_matrix_rows: list[dict[str, Any]] = []
    for tname, tcfg in raw["npu_tdp_tiers"].items():
        tdp = float(tcfg["npu_tdp_w"])
        eps_conn = int(tcfg["eps_connectors"])
        for mname, mcfg in raw["memory_configs"].items():
            n_mod = int(mcfg["n_modules"])
            mem_w = n_mod * float(mcfg["w_per_module_nom"])
            vddq_phy_w = n_mod * float(mcfg["vddq_phy_w_per_mod"])
            vddq_v = float(mcfg["vddq_v"])
            for feed_mode, use_aux in (("atx24_only", False), ("aux_12v_mem_feed", True)):
                atx = eval_atx_power_budget(
                    tdp, mem_w, vddq_phy_w, vddq_v, bridge_w, eps_conn, use_aux,
                    raw["atx_connectors"], raw["psu_tiers"], raw["standby_5vsb"],
                    raw["rail_domains"], vrm_aux_eff, fans_w,
                )
                mem_matrix_rows.append(
                    {
                        "tier": tname,
                        "npu_tdp_w": tdp,
                        "eps_connectors": eps_conn,
                        "memory_config": mname,
                        "mem_family": str(mcfg["mem_family"]),
                        "bus_width_bits": int(mcfg["bus_width_bits"]),
                        "n_modules": n_mod,
                        "mem_power_w": round(mem_w, 1),
                        "vddq_phy_w": round(vddq_phy_w, 1),
                        "feed_mode": feed_mode,
                        **atx,
                    }
                )

    # 3. Experiment B: Independent NPU Core PDN Sizing Matrix (TDP Tier x VRM Phase Count)
    pdn_sizing_rows: list[dict[str, Any]] = []
    rep_waveforms: dict[str, dict[str, Any]] = {}
    plot_keys = ("250W-12ph", "350W-12ph", "350W-16ph", "350W-20ph")

    for tname, tcfg in raw["npu_tdp_tiers"].items():
        tdp = float(tcfg["npu_tdp_w"])
        i_core_peak = (core_frac * tdp) / v_nom
        i_idle = idle_frac * i_core_peak
        i_step = (1.0 - idle_frac) * i_core_peak
        i_dec = dec_frac * i_core_peak

        for n_ph in phase_tiers:
            scale = n_ph / ref_phases
            i_per_phase = i_core_peak / n_ph
            droops = np.empty(n_mc)
            overshoots = np.empty(n_mc)
            for i in range(n_mc):
                res = simulate_pdn_transient(
                    v_nom, n_ph, i_idle, i_step, float(samples["t_rise_us"][i]),
                    float(samples["l_ph_nh"][i]), float(samples["r_dcr_mohm"][i]),
                    float(samples["c_bulk_uf"][i]) * scale, float(samples["r_esr_bulk_mohm"][i]) / scale,
                    float(samples["c_mlcc_uf"][i]), float(samples["r_esr_mlcc_mohm"][i]),
                    float(samples["l_pkg_nh"][i]), float(samples["r_pkg_mohm"][i]),
                    float(samples["c_die_uf"][i]), float(samples["r_loadline_mohm"][i]),
                    kp, win_us, f_sw, n_steps, pre_us, rel_us, i_dec,
                )
                droops[i] = res["peak_droop_mv"]
                overshoots[i] = res["peak_overshoot_mv"]

            pass_prob = float(np.mean((droops <= v_tol_mv) & (overshoots <= v_tol_mv)))
            label = f"{tname}-{n_ph}ph"
            pdn_sizing_rows.append(
                {
                    "label": label,
                    "tier": tname,
                    "npu_tdp_w": tdp,
                    "n_phases": n_ph,
                    "c_bulk_nom_uf": round(p_defs["c_bulk_uf"].value * scale, 1),
                    "i_core_peak_a": round(i_core_peak, 1),
                    "i_per_phase_a": round(i_per_phase, 1),
                    "phase_current_ok": i_per_phase <= float(vrm_cfg["drmos_continuous_a"]),
                    "droop_mv": summarize_samples(droops),
                    "overshoot_mv": summarize_samples(overshoots),
                    "droop_pass_prob": round(pass_prob, 3),
                }
            )
            if label in plot_keys:
                rep_waveforms[label] = simulate_pdn_transient(
                    v_nom, n_ph, i_idle, i_step, p_defs["t_rise_us"].value,
                    p_defs["l_ph_nh"].value, p_defs["r_dcr_mohm"].value,
                    p_defs["c_bulk_uf"].value * scale, p_defs["r_esr_bulk_mohm"].value / scale,
                    p_defs["c_mlcc_uf"].value, p_defs["r_esr_mlcc_mohm"].value,
                    p_defs["l_pkg_nh"].value, p_defs["r_pkg_mohm"].value,
                    p_defs["c_die_uf"].value, p_defs["r_loadline_mohm"].value,
                    kp, win_us, f_sw, n_steps, pre_us, rel_us, i_dec,
                )

    # 4. OAT Sensitivity on 350W 16-phase Peak Droop
    base_oat = {k: p.value for k, p in p_defs.items()}
    i_350 = (core_frac * 350.0) / v_nom
    oat_droop = oat_sensitivity(
        base_oat, p_defs,
        lambda p: simulate_pdn_transient(
            v_nom, 16, idle_frac * i_350, (1.0 - idle_frac) * i_350, p["t_rise_us"],
            p["l_ph_nh"], p["r_dcr_mohm"], p["c_bulk_uf"], p["r_esr_bulk_mohm"],
            p["c_mlcc_uf"], p["r_esr_mlcc_mohm"], p["l_pkg_nh"], p["r_pkg_mohm"],
            p["c_die_uf"], p["r_loadline_mohm"], kp, win_us, f_sw, n_steps, pre_us, rel_us, None,
        )["peak_droop_mv"],
    )

    results = {
        "metadata": {"config": str(config_path), "mc_samples": n_mc, "v_nom_mv": v_nom * 1e3, "v_tol_mv": v_tol_mv},
        "calibration_results": cal_rows,
        "validation_results": val_rows,
        "pdn_impedance_profiles": z_profiles,
        "memory_power_matrix": mem_matrix_rows,
        "core_pdn_sizing_matrix": pdn_sizing_rows,
        "representative_waveforms": rep_waveforms,
        "oat_sensitivity_droop_mv": oat_droop,
    }
    (output_dir / "sim5_results.json").write_text(json.dumps(results, indent=2))
    _plot_sim5(results, output_dir / "sim5_pdn.png")
    _print_summary(results)
    return results


def _plot_sim5(results: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=150)
    fig.suptitle("Sim 5 (Rev 2.2): Controlled 1:1 Memory/Connector Matrix & Core PDN Sizing", fontsize=12, fontweight="bold")

    # Panel 0: ATX 24-pin Utilization at Matched 350W TDP
    ax = axes[0]
    rows_350 = [r for r in results["memory_power_matrix"] if r["tier"] == "350W"]
    mem_names: list[str] = []
    atx_only_vals: list[float] = []
    aux_feed_vals: list[float] = []
    seen = set()
    for r in rows_350:
        if r["memory_config"] not in seen:
            seen.add(r["memory_config"])
            mem_names.append(r["memory_config"])
    for m in mem_names:
        r_a = next(r for r in rows_350 if r["memory_config"] == m and r["feed_mode"] == "atx24_only")
        r_b = next(r for r in rows_350 if r["memory_config"] == m and r["feed_mode"] == "aux_12v_mem_feed")
        atx_only_vals.append(r_a["atx24_util_pct"])
        aux_feed_vals.append(r_b["atx24_util_pct"])
    x = np.arange(len(mem_names))
    w = 0.36
    ax.bar(x - w / 2, atx_only_vals, width=w, label="ATX24-only memory feed", color="tomato", alpha=0.88)
    ax.bar(x + w / 2, aux_feed_vals, width=w, label="Aux PCIe 8-pin mem feed", color="seagreen", alpha=0.88)
    ax.axhline(100.0, color="red", linestyle="--", linewidth=1.2, label="16 A ATX24 Limit (100%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\n({next(r['bus_width_bits'] for r in rows_350 if r['memory_config']==m)}b)" for m in mem_names], rotation=28, ha="right", fontsize=7.5)
    ax.set_ylabel("ATX 24-Pin 12V Utilization (%)")
    ax.set_title("Exp A: 350W Matched Memory Feed Comparison")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    # Panel 1: Core PDN Transient Waveforms
    v_nom_mv = results["metadata"]["v_nom_mv"]
    v_tol = results["metadata"]["v_tol_mv"]
    ax = axes[1]
    for name, wf in results["representative_waveforms"].items():
        ax.plot(wf["t_us"], np.array(wf["v_die_v"]) * 1e3, label=f"{name} (droop={wf['peak_droop_mv']:.1f}, ovs={wf['peak_overshoot_mv']:.1f} mV)")
    ax.axhline(v_nom_mv - v_tol, color="red", linestyle="--", label=f"-5% Limit ({v_nom_mv - v_tol:.0f} mV)")
    ax.axhline(v_nom_mv + v_tol, color="orange", linestyle=":", label=f"+5% Limit ({v_nom_mv + v_tol:.0f} mV)")
    ax.set_xlabel("Time (µs)")
    ax.set_ylabel("Die Core Voltage (mV)")
    ax.set_title("Exp B: Core PDN Step-Up & Load-Release")
    ax.legend(fontsize=7.5)
    ax.grid(True, alpha=0.3)

    # Panel 2: OAT Sensitivity
    ax = axes[2]
    oat = results["oat_sensitivity_droop_mv"][:6]
    names = [r["param"] for r in oat][::-1]
    for i, r in enumerate(oat[::-1]):
        ax.barh(i, abs(r["out_at_high"] - r["out_at_low"]), left=min(r["out_at_low"], r["out_at_high"]), height=0.5, color="steelblue", alpha=0.85)
    if oat:
        ax.axvline(oat[0]["out_at_base"], color="black", linestyle="--", label=f"Nominal ({oat[0]['out_at_base']:.1f} mV)")
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Peak Core Droop (mV)")
    ax.set_title("OAT Sensitivity on 350W 16-Phase PDN Droop")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def _print_summary(results: dict[str, Any]) -> None:
    print("\n=== SIM 5 (REV 2.3): 1:1 MEMORY POWER MATRIX, CORE PDN SIZING & Z_PDN(f) ===")
    for c in results["calibration_results"]:
        st = "PASS" if c["within_tolerance"] else "FAIL"
        print(f"  Cal {c['benchmark']:26s}: pred={c['predicted_droop_mv']} mV (target {c['expected_range_mv']}) [{st}]")
    for v in results.get("validation_results", []):
        st = "PASS" if v["within_tolerance"] else "FAIL"
        print(f"  Val {v['benchmark']:26s}: pred={v['predicted_mv']} mV (target {v['expected_range_mv']}) [{st}]")
    for k, zp in results.get("pdn_impedance_profiles", {}).items():
        print(
            f"  Z_pdn {k:10s}: Z_dc={zp['dc_impedance_mohm']:.3f} mOhm, Z_peak={zp['peak_impedance_mohm']:.3f} mOhm @ {zp['peak_freq_khz']:.1f} kHz "
            f"(target={zp['target_impedance_mohm']:.3f} mOhm, ok={zp['meets_target_impedance']})"
        )

    print("\n  --- Experiment A: Controlled 1:1 Memory & Connector Matrix ---")
    tiers = []
    for r in results["memory_power_matrix"]:
        if r["tier"] not in tiers:
            tiers.append(r["tier"])
    for tier in tiers:
        print(f"  [Tier {tier}]")
        trows = [r for r in results["memory_power_matrix"] if r["tier"] == tier]
        mconfigs = []
        for r in trows:
            if r["memory_config"] not in mconfigs:
                mconfigs.append(r["memory_config"])
        for mc in mconfigs:
            ra = next(r for r in trows if r["memory_config"] == mc and r["feed_mode"] == "atx24_only")
            rb = next(r for r in trows if r["memory_config"] == mc and r["feed_mode"] == "aux_12v_mem_feed")
            print(
                f"    {mc:19s} ({ra['bus_width_bits']:4d}b) | Mem={ra['mem_power_w']:5.1f}W VDDQ={ra['vddq_phy_w']:4.1f}W P_sys={ra['p_total_system_w']:5.1f}W | "
                f"ATX24-only: {ra['atx24_util_pct']:5.1f}% (ok={str(ra['connector_ok']):5s}) | "
                f"Aux-12V: ATX24={rb['atx24_util_pct']:4.1f}% AuxPCIe={rb['aux_mem_util_pct']:4.1f}% EPS={rb['eps_util_pct']:4.1f}% (ok={str(rb['connector_ok']):5s})"
            )

    print("\n  --- Experiment B: Independent NPU Core PDN Sizing (TDP x Phases) ---")
    for s in results["core_pdn_sizing_matrix"]:
        d = s["droop_mv"]
        o = s["overshoot_mv"]
        print(
            f"    {s['label']:10s} | C_bulk={s['c_bulk_nom_uf']:6.0f}uF | I_ph={s['i_per_phase_a']:4.1f}A (ok={str(s['phase_current_ok']):5s}) | "
            f"Droop P50={d['p50']:4.1f}mV P90={d['p90']:4.1f}mV | Ovs P50={o['p50']:4.1f}mV | Pass={s['droop_pass_prob']*100:5.1f}%"
        )


if __name__ == "__main__":
    run_sim()

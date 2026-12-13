"""Verification tests and empirical calibration checks for Gate 1 Rev 2 simulations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sims.common import load_toml
from sims.sim_inference import ModelSpec, QuantSpec, evaluate_inference_point
from sims.sim_pcb_si import derive_socket_pin_budget, insertion_loss_db_per_inch, search_constrained_placement
from sims.sim_thermal import eval_steady_thermal, eval_transient_thermal, fan_operating_point

CONFIG_DIR = Path(__file__).resolve().parent.parent / "sims" / "configs"


def test_inference_bandwidth_monotonicity() -> None:
    m = ModelSpec("MoE-235B-A22B", 235.0, 22.0, 94, 4, 128, 5120, is_moe=True)
    q = QuantSpec("Q4_K_M", 0.58, 2.0, 4.0)
    low = evaluate_inference_point(m, q, 409.6, 0.78, 250.0, 0.62, 15000.0, 64.0, 2048, 8192, 1, 0.08)
    high = evaluate_inference_point(m, q, 844.8, 0.78, 250.0, 0.62, 15000.0, 64.0, 2048, 8192, 1, 0.08)
    assert float(high["decode_tok_s"]) > float(low["decode_tok_s"])


def test_inference_empirical_calibration_xeon6_epyc() -> None:
    raw = load_toml(CONFIG_DIR / "inference_params.toml")
    r1 = ModelSpec("MoE-671B-A37B-MLA", 671.0, 37.0, 61, 1, 128, 7168, is_moe=True, mla_kv_elems_per_layer=576)
    q = QuantSpec("Q4_K_M", 0.58, 2.0, 4.0, 0.85)
    b = raw["validation_benchmarks"]["Xeon6-1S-MRDIMM-DeepSeek-R1-Q4-llamacpp"]
    prof = raw["execution_profiles"][b["execution_profile"]]
    act_nom = float(raw["uncertainty_params"]["activation_traffic_overhead_frac"]["value"])
    pred = evaluate_inference_point(
        r1, q, float(b["peak_bw_gbs"]), float(prof["dense_dram_eff"]), float(b["peak_matrix_tops"]),
        float(prof["decode_matrix_util"]), float(b["vector_gops"]), float(b["sram_mb"]), int(b["prompt_len"]), int(b["context_len"]),
        int(b["batch_size"]), act_nom, 0.0, float(prof["sparse_moe_bw_factor"]), float(prof["moe_layer_sync_us"]),
    )
    meas = float(b["measured_tok_s"])
    assert abs(float(pred["decode_tok_s"]) - meas) / meas <= float(b["max_rel_err"])


def test_placement_search_finds_supermicro_like_12ch_atx_or_eatx() -> None:
    raw = load_toml(CONFIG_DIR / "pcb_si_params.toml")
    eatx = raw["board_form_factors"]["E-ATX"]
    res = search_constrained_placement(
        float(eatx["w_mm"]), float(eatx["h_mm"]), float(eatx["edge_margin_mm"]),
        "DDR5_DIMM", 12, restarts=15, iters=200, seed=42,
    )
    assert res["fit_found"] is True
    assert res["min_violations"] == 0


def test_si_loss_monotonicity_and_bounds() -> None:
    a_fr4 = insertion_loss_db_per_inch(16.0, 4.2, 0.020, 1.35)
    a_m6 = insertion_loss_db_per_inch(16.0, 3.4, 0.002, 1.35)
    assert a_fr4 > a_m6
    assert 0.30 < a_m6 < 0.55  # Published Megtron-6 16 GHz loss ~0.35-0.45 dB/in


def test_pin_budget_scales_with_channels_and_tdp() -> None:
    raw = load_toml(CONFIG_DIR / "pcb_si_params.toml")
    p8 = derive_socket_pin_budget("DDR5_DIMM", 8, 250.0, raw["pin_budget"])
    p12 = derive_socket_pin_budget("DDR5_DIMM", 12, 350.0, raw["pin_budget"])
    assert p12["total_pins_nom"] > p8["total_pins_nom"]


def test_fan_curve_calibration_noctua_nfa12x25() -> None:
    raw = load_toml(CONFIG_DIR / "thermal_params.toml")
    fan_cfg = raw["fans"]["Noctua-NF-A12x25-PWM"]
    # At near-zero impedance, 3 fans at 2000 RPM should approach 3 * 60.09 CFM
    free_air = fan_operating_point(2000.0, 0.001, fan_cfg)
    assert free_air["cfm"] == pytest.approx(3.0 * float(fan_cfg["ref_q_max_cfm"]), rel=0.05)


def test_thermal_ambient_shift_and_steady_vs_transient_consistency() -> None:
    raw = load_toml(CONFIG_DIR / "thermal_params.toml")
    mem_cfg = raw["memory_thermal"]["DDR5_MRDIMM_8800"]
    cool_cfg = raw["cooling_arch"]["Equivalent-Open-ATX-Air"]
    fan_cfg = raw["fans"]["Noctua-NF-A12x25-PWM"]

    s25 = eval_steady_thermal(350.0, 12, mem_cfg, 19.5, 1.80, cool_cfg, fan_cfg, 2000.0, 25.0, 0.22)
    s35 = eval_steady_thermal(350.0, 12, mem_cfg, 19.5, 1.80, cool_cfg, fan_cfg, 2000.0, 35.0, 0.22)
    # Exact +10C ambient shift must shift all steady temperatures by +10C
    assert s35["t_npu_j"] - s25["t_npu_j"] == pytest.approx(10.0, abs=1e-6)
    assert s35["t_mem_hotspot"] - s25["t_mem_hotspot"] == pytest.approx(10.0, abs=1e-6)

    # Transient with 100% duty cycle over 1500s must converge toward steady-state hotspot temperature
    tr = eval_transient_thermal(350.0, 12, mem_cfg, 19.5, 1.80, cool_cfg, fan_cfg, 2000.0, 25.0, 0.22, duty_cycle_prefill=1.0, duration_s=1500.0)
    assert tr["t_mem_hotspot"][-1] == pytest.approx(s25["t_mem_hotspot"], abs=0.5)

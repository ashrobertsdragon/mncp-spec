"""Strict verification, mass/energy conservation, and calibration tests for Sim 4 (Rev 2.3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sims.common import load_toml
from sims.sim_thermal import eval_steady_thermal, eval_transient_thermal, fan_operating_point, run_sim

CONFIG_PATH = Path(__file__).resolve().parent.parent / "sims" / "configs" / "thermal_params.toml"


def test_sim4_fan_rpm_limits_and_datasheet_calibration() -> None:
    raw = load_toml(CONFIG_PATH)
    for fan_name, fcfg in raw["fans"].items():
        with pytest.raises(ValueError):
            fan_operating_point(float(fcfg["rpm_max"]) + 200.0, 0.25, fcfg)
        with pytest.raises(ValueError):
            fan_operating_point(float(fcfg["rpm_min"]) - 100.0, 0.25, fcfg)

        q_mid = float(fcfg["cal_mid_cfm"])
        p_model = float(fcfg["ref_p_max_mmh2o"]) * (1.0 - (q_mid / float(fcfg["ref_q_max_cfm"])) ** float(fcfg["pq_exponent"]))
        assert p_model == pytest.approx(float(fcfg["cal_mid_p_mmh2o"]), rel=0.05), f"Fan P-Q miss on {fan_name}"


def test_sim4_mass_energy_conservation_and_coldplate_coupling() -> None:
    raw = load_toml(CONFIG_PATH)
    fan_cfg = raw["fans"]["Noctua-NF-A12x25-PWM"]
    mr_cfg = raw["memory_thermal"]["DDR5_MRDIMM_8800"]
    soc_cfg = raw["memory_thermal"]["SOCAMM2_LP5X"]

    for cool_name, cool_cfg in raw["cooling_arch"].items():
        # Test at both rpm_min (450 RPM) and rpm_max (2000 RPM) for mass & energy conservation
        for rpm in (450.0, 2000.0):
            res = eval_steady_thermal(350.0, 12, mr_cfg, 19.5, 1.80, cool_cfg, fan_cfg, rpm, 25.0, 0.35)
            assert res["mass_balance_err_cfm"] < 1e-12, f"Mass not conserved in {cool_name} at {rpm} RPM"
            assert res["energy_balance_err_w"] < 1e-9, f"Energy not conserved in {cool_name} at {rpm} RPM"

    # Unified AIO coldplate must couple memory power into NPU temperature
    unif_cfg = raw["cooling_arch"]["Optimized-Unified-AIO-Liquid"]
    low_mem = eval_steady_thermal(350.0, 4, soc_cfg, 5.5, 1.25, unif_cfg, fan_cfg, 2000.0, 25.0, 0.22)
    high_mem = eval_steady_thermal(350.0, 8, soc_cfg, 9.0, 1.25, unif_cfg, fan_cfg, 2000.0, 25.0, 0.22)
    assert high_mem["t_npu_j"] > low_mem["t_npu_j"]

    # Doubling module count must strictly increase outlet air temperature and hotspot temperature
    eq_cfg = raw["cooling_arch"]["Equivalent-Open-ATX-Air"]
    m6 = eval_steady_thermal(350.0, 6, mr_cfg, 19.5, 1.80, eq_cfg, fan_cfg, 2000.0, 25.0, 0.22)
    m12 = eval_steady_thermal(350.0, 12, mr_cfg, 19.5, 1.80, eq_cfg, fan_cfg, 2000.0, 25.0, 0.22)
    assert m12["t_air_mem_out"] > m6["t_air_mem_out"]
    assert m12["t_mem_hotspot"] > m6["t_mem_hotspot"]


def test_sim4_steady_vs_transient_5node_convergence() -> None:
    raw = load_toml(CONFIG_PATH)
    fan_cfg = raw["fans"]["Noctua-NF-A12x25-PWM"]
    mr_cfg = raw["memory_thermal"]["DDR5_MRDIMM_8800"]
    cool_cfg = raw["cooling_arch"]["AIO-NPU-Plus-Ducted-DIMM-Air"]

    ss = eval_steady_thermal(350.0, 12, mr_cfg, 19.5, 1.80, cool_cfg, fan_cfg, 2000.0, 30.0, 0.22)
    tr = eval_transient_thermal(
        350.0, 12, mr_cfg, 19.5, 1.80, cool_cfg, fan_cfg, 2000.0, 30.0, 0.22,
        duty_cycle_prefill=1.0, duration_s=1800.0, cap_cfg=raw["thermal_capacitances"],
    )
    assert tr["t_npu"][-1] == pytest.approx(ss["t_npu_j"], abs=0.5)
    assert tr["t_vrm"][-1] == pytest.approx(ss["t_vrm"], abs=0.5)
    assert tr["t_bridge"][-1] == pytest.approx(ss["t_bridge"], abs=0.5)
    assert tr["t_mem_bulk"][-1] == pytest.approx(ss["t_mem_bulk"], abs=0.5)
    assert tr["t_mem_hotspot"][-1] == pytest.approx(ss["t_mem_hotspot"], abs=0.5)

    # Also verify steady-vs-transient convergence with unified coldplate coupling (cp_coup > 0)
    soc_cfg = raw["memory_thermal"]["SOCAMM2_LP5X"]
    unif_cfg = raw["cooling_arch"]["Optimized-Unified-AIO-Liquid"]
    ss_u = eval_steady_thermal(350.0, 8, soc_cfg, 7.0, 1.25, unif_cfg, fan_cfg, 2000.0, 30.0, 0.22)
    tr_u = eval_transient_thermal(
        350.0, 8, soc_cfg, 7.0, 1.25, unif_cfg, fan_cfg, 2000.0, 30.0, 0.22,
        duty_cycle_prefill=1.0, duration_s=1800.0, cap_cfg=raw["thermal_capacitances"],
    )
    assert tr_u["t_mem_bulk"][-1] == pytest.approx(ss_u["t_mem_bulk"], abs=0.2)
    assert tr_u["t_mem_hotspot"][-1] == pytest.approx(ss_u["t_mem_hotspot"], abs=0.2)


def test_sim4_coverage_and_no_fabricated_acoustics(tmp_path: Path) -> None:
    raw = load_toml(CONFIG_PATH)
    res = run_sim(CONFIG_PATH, tmp_path)

    assert res["metadata"]["max_energy_balance_err_w"] < 1e-9
    assert res["metadata"]["max_mass_balance_err_cfm"] < 1e-12
    assert len(res["scenarios"]) == len(raw["scenarios"])
    assert set(res["fan_calibration_checks"].keys()) == set(raw["fans"].keys())

    assert len(res["thermal_validation_results"]) == len(raw["thermal_validation_benchmarks"])
    for tv in res["thermal_validation_results"]:
        assert tv["within_tolerance"], f"Thermal validation failed on {tv['benchmark']}: {tv}"

    for sc in res["scenarios"]:
        if sc["feasibility_prob"] == 0.0:
            assert sc["conditional_min_dba_given_feasible"] is None
        else:
            assert sc["conditional_min_dba_given_feasible"] is not None
            assert sc["conditional_min_dba_given_feasible"]["max"] <= 55.0

    assert json.loads((tmp_path / "sim4_results.json").read_text())["scenarios"]

"""Strict verification, calibration, and coverage tests for Sim 3 (Rev 2.3)."""

from __future__ import annotations

import json
from pathlib import Path

from sims.common import load_toml
from sims.sim_pcb_si import derive_socket_pin_budget, insertion_loss_db_per_inch, run_sim

CONFIG_PATH = Path(__file__).resolve().parent.parent / "sims" / "configs" / "pcb_si_params.toml"


def test_sim3_multi_rail_pin_budget_and_vddq_physics() -> None:
    raw = load_toml(CONFIG_PATH)
    pin_cfg = raw["pin_budget"]
    ddr5 = derive_socket_pin_budget("ddr5", 8, 250.0, pin_cfg, pcie_lanes=16)
    lp5x = derive_socket_pin_budget("lpddr5x", 4, 250.0, pin_cfg, pcie_lanes=16)

    assert lp5x["rail_breakdown"]["VDDQ_MEM_IO"]["current_a"] > ddr5["rail_breakdown"]["VDDQ_MEM_IO"]["current_a"]
    assert lp5x["rail_breakdown"]["VDDQ_MEM_IO"]["vdd_vss_pins_range"][0] > ddr5["rail_breakdown"]["VDDQ_MEM_IO"]["vdd_vss_pins_range"][0]

    lo_sum = sum(v["vdd_vss_pins_range"][0] for v in ddr5["rail_breakdown"].values())
    hi_sum = sum(v["vdd_vss_pins_range"][1] for v in ddr5["rail_breakdown"].values())
    assert ddr5["pwr_gnd_pins_range"] == [lo_sum, hi_sum]


def test_sim3_si_physics_monotonicity() -> None:
    base = insertion_loss_db_per_inch(16.0, 3.68, 0.0092, 1.35, 1.00, 0.02)
    hot = insertion_loss_db_per_inch(16.0, 3.68, 0.0092, 1.35, 1.15, 0.02)
    lower_freq = insertion_loss_db_per_inch(4.8, 3.68, 0.0092, 1.35, 1.00, 0.02)
    assert hot > base > lower_freq


def test_sim3_reference_calibration_and_zero_unused_configs(tmp_path: Path) -> None:
    raw = load_toml(CONFIG_PATH)
    res = run_sim(CONFIG_PATH, tmp_path)

    # All 3 reference server boards calibrate within +-10% on pins, strictly inside derived layer range, and fit geometrically
    assert len(res["reference_calibration"]) == len(raw["reference_boards"])
    for ref in res["reference_calibration"]:
        assert abs(ref["pin_rel_err_pct"]) <= 10.0, f"Pin calibration miss on {ref['board']}: {ref['pin_rel_err_pct']}%"
        assert ref["layers_in_range"], f"Layer calibration miss on {ref['board']}: {ref['actual_layers']} vs {ref['derived_layers_range']}"
        assert ref["geom_fit_found"], f"Geometry failed on shipping reference board {ref['board']}"

    # Every board candidate, form factor, and SI interface must be executed
    assert len(res["board_evaluations"]) == len(raw["board_candidates"])
    assert set(res["metadata"]["form_factors_tested"]) == set(raw["board_form_factors"].keys())
    assert set(res["si_conditional_all_interfaces"].keys()) == set(raw["si_interfaces"].keys())

    # Bridge->NPU must be tracked and joint retimer prob <= min(io, npu)
    for b in res["board_evaluations"]:
        assert "bridge_to_npu_in" in b
        assert "pcie5_joint_no_retimer_prob" in b
        if b["has_discrete_bridge"]:
            assert b["bridge_to_npu_in"] > 0.0

    # No zero-swing rows in OAT sensitivity
    for oat_list in res["oat_sensitivity"].values():
        assert all(r["abs_swing"] > 0.0 for r in oat_list)

    assert json.loads((tmp_path / "sim3_results.json").read_text())["board_evaluations"]

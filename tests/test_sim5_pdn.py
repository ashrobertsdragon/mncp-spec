"""Strict verification, ODE convergence, remote-sense monotonicity, and 1:1 matrix tests for Sim 5 (Rev 2.2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sims.common import load_toml
from sims.sim_pdn import compute_pdn_impedance_profile, run_sim, simulate_pdn_transient

CONFIG_PATH = Path(__file__).resolve().parent.parent / "sims" / "configs" / "pdn_params.toml"


def test_sim5_ode_steady_state_and_monotonicity() -> None:
    base = simulate_pdn_transient(0.80, 16, 30.0, 200.0, 2.5, 150.0, 0.35, 4700.0, 1.2, 2400.0, 0.06, 0.020, 0.04, 25.0, 0.06, 60.0, 80.0)
    expected_final = base["v_die_initial_v"] - (base["dc_droop_analytical_mv"] * 1e-3)
    assert base["v_die_final_v"] == pytest.approx(expected_final, abs=0.0015)

    # With remote-sense on v_board, higher MLCC capacitance strictly reduces peak droop EVEN with fixed ESR!
    more_mlcc_fixed_esr = simulate_pdn_transient(0.80, 16, 30.0, 200.0, 2.5, 150.0, 0.35, 4700.0, 1.2, 4800.0, 0.06, 0.020, 0.04, 25.0, 0.06, 60.0, 80.0)
    higher_lpkg = simulate_pdn_transient(0.80, 16, 30.0, 200.0, 2.5, 150.0, 0.35, 4700.0, 1.2, 2400.0, 0.06, 0.060, 0.04, 25.0, 0.06, 60.0, 80.0)
    assert more_mlcc_fixed_esr["peak_droop_mv"] < base["peak_droop_mv"]
    assert higher_lpkg["peak_droop_mv"] > base["peak_droop_mv"]

    # Load release (prefill -> decode) must produce positive overshoot
    rel = simulate_pdn_transient(0.80, 16, 30.0, 200.0, 2.5, 150.0, 0.35, 4700.0, 1.2, 2400.0, 0.06, 0.020, 0.04, 25.0, 0.06, 60.0, 80.0, i_decode_a=100.0)
    assert rel["peak_overshoot_mv"] > 0.0


    # Frequency-domain Z_pdn(0) must match analytical DC droop / i_step_a
    zp = compute_pdn_impedance_profile(0.80, 5.0, 200.0, 16, 150.0, 0.35, 4700.0, 1.2, 2400.0, 0.06, 0.020, 0.04, 25.0, 0.06, 60.0, 600.0)
    assert zp["dc_impedance_mohm"] == pytest.approx(base["dc_droop_analytical_mv"] / 200.0, abs=1e-4)
    assert zp["peak_impedance_mohm"] > zp["dc_impedance_mohm"]


def test_sim5_atx_domain_checks_5vsb_and_calibration(tmp_path: Path) -> None:
    raw = load_toml(CONFIG_PATH)
    res = run_sim(CONFIG_PATH, tmp_path)

    for c in res["calibration_results"]:
        assert c["within_tolerance"], f"PDN calibration failed: {c}"
    assert len(res["validation_results"]) == len(raw["validation_benchmarks"])
    for v in res["validation_results"]:
        assert v["within_tolerance"], f"PDN validation failed: {v}"
    assert "350W-16ph" in res["pdn_impedance_profiles"]

    n_tiers = len(raw["npu_tdp_tiers"])
    n_mem = len(raw["memory_configs"])
    n_phases = len(raw["simulation"]["vrm_phase_tiers"])

    mem_rows = res["memory_power_matrix"]
    assert len(mem_rows) == n_tiers * n_mem * 2
    for r in mem_rows:
        assert r["standby_5vsb_ok"] is True
        assert "VDDQ_MEM_IO" in r["rail_summary"]
        assert r["i_atx24_a"] + r["i_eps_a"] + r["i_aux_mem_a"] == pytest.approx(r["i_12v_total_a"], abs=0.02)

    # Map (tier, memory_config, feed_mode) -> row
    m_map = {(r["tier"], r["memory_config"], r["feed_mode"]): r for r in mem_rows}

    for tier in raw["npu_tdp_tiers"]:
        # 512-bit matched bus ordering (MRDIMM > DDR5 > SOCAMM2)
        assert (
            m_map[(tier, "8ch-MRDIMM-8800", "atx24_only")]["i_12v_total_a"]
            > m_map[(tier, "8ch-DDR5-RDIMM", "atx24_only")]["i_12v_total_a"]
            > m_map[(tier, "4x-SOCAMM2-LP5X", "atx24_only")]["i_12v_total_a"]
        )
        assert (
            m_map[(tier, "8ch-DDR5-RDIMM", "atx24_only")]["vddq_phy_w"]
            > m_map[(tier, "4x-SOCAMM2-LP5X", "atx24_only")]["vddq_phy_w"]
        )
        # 768-bit matched bus ordering (MRDIMM > DDR5 > SOCAMM2)
        assert (
            m_map[(tier, "12ch-MRDIMM-8800", "atx24_only")]["i_12v_total_a"]
            > m_map[(tier, "12ch-DDR5-RDIMM", "atx24_only")]["i_12v_total_a"]
            > m_map[(tier, "6x-SOCAMM2-LP5X", "atx24_only")]["i_12v_total_a"]
        )
        assert (
            m_map[(tier, "12ch-DDR5-RDIMM", "atx24_only")]["vddq_phy_w"]
            > m_map[(tier, "6x-SOCAMM2-LP5X", "atx24_only")]["vddq_phy_w"]
        )

        # Feed-mode conservation & connector domain checks
        for mc in raw["memory_configs"]:
            ra = m_map[(tier, mc, "atx24_only")]
            rb = m_map[(tier, mc, "aux_12v_mem_feed")]
            assert ra["i_12v_total_a"] == rb["i_12v_total_a"]
            if ra["mem_family"] in ("ddr5", "mrdimm"):
                assert ra["connector_ok"] is False
                assert rb["connector_ok"] is True
                assert rb["aux_mem_util_pct"] <= 100.0
            else:
                assert ra["connector_ok"] is True
                assert rb["connector_ok"] is True

    # Experiment B: Independent Core PDN Sizing Matrix
    pdn_rows = res["core_pdn_sizing_matrix"]
    assert len(pdn_rows) == n_tiers * n_phases
    p_map = {(r["tier"], r["n_phases"]): r for r in pdn_rows}
    for r in pdn_rows:
        assert r["phase_current_ok"] is True

    for tier in raw["npu_tdp_tiers"]:
        assert (
            p_map[(tier, 12)]["droop_mv"]["p50"]
            > p_map[(tier, 16)]["droop_mv"]["p50"]
            > p_map[(tier, 20)]["droop_mv"]["p50"]
        )

    for n_ph in raw["simulation"]["vrm_phase_tiers"]:
        assert p_map[("350W", n_ph)]["droop_mv"]["p50"] > p_map[("250W", n_ph)]["droop_mv"]["p50"]

    written = json.loads((tmp_path / "sim5_results.json").read_text())
    assert len(written["memory_power_matrix"]) == n_tiers * n_mem * 2
    assert len(written["core_pdn_sizing_matrix"]) == n_tiers * n_phases

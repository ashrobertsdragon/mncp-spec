"""Strict verification, typed-config, accounting, bridge counterfactual & TCO tests for Sim 6 (Rev 2.2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sims.common import load_toml
from sims.sim_economics import (
    _build_sim1_comp_tiers,
    _build_sim1_mem_tiers,
    _build_sim1_models,
    _build_sim1_quants,
    compute_opex_usd,
    compute_unit_economics_sample,
    eval_mncp_perf_samples,
    run_sim,
)

ECON_CONFIG = Path(__file__).resolve().parent.parent / "sims" / "configs" / "economics_params.toml"
INF_CONFIG = Path(__file__).resolve().parent.parent / "sims" / "configs" / "inference_params.toml"


def test_sim6_typed_memory_family_and_accounting_invariants() -> None:
    econ_raw = load_toml(ECON_CONFIG)
    inf_raw = load_toml(INF_CONFIG)
    models = _build_sim1_models(inf_raw)
    quants = _build_sim1_quants(inf_raw)
    mem_tiers = _build_sim1_mem_tiers(inf_raw)
    comp_tiers = _build_sim1_comp_tiers(inf_raw)

    # Explicit typed mem_family must drive dram_eff regardless of tier naming
    inf_s = {
        "dram_eff_ddr5": np.array([0.70, 0.70]),
        "dram_eff_lpddr5x": np.array([0.90, 0.90]),
        "sparse_moe_bw_factor_npu": np.array([0.70, 0.70]),
        "layer_sync_us_npu": np.array([20.0, 20.0]),
        "matrix_util_fpga": np.array([0.55, 0.55]),
        "matrix_util_npu": np.array([0.62, 0.62]),
        "activation_traffic_overhead_frac": np.array([0.05, 0.05]),
    }
    tok_lp, _ = eval_mncp_perf_samples(
        models["MoE-235B-A22B"], quants["Q4_K_M"], mem_tiers["4x-SOCAMM2-LP5X-9600"],
        comp_tiers["Entry-Partner-NPU"], "lpddr5x", 2048, 8192, 1, inf_s,
    )
    tok_ddr, _ = eval_mncp_perf_samples(
        models["MoE-235B-A22B"], quants["Q4_K_M"], mem_tiers["12ch-DDR5-6400"],
        comp_tiers["Entry-Partner-NPU"], "ddr5", 2048, 8192, 1, inf_s,
    )
    # 4x-SOCAMM2 and 12ch-DDR5 share identical 614.4 GB/s peak BW, so lpddr5x (0.90) > ddr5 (0.70)
    assert tok_lp[0] > tok_ddr[0]

    # Exact unit-economics accounting identities & volume monotonicity
    vol_cfg = econ_raw["volume_scaling"]
    s_100 = compute_unit_economics_sample(
        100, 512.0, 14.0, 50.0, "discrete_fpga", vol_cfg,
        18.0, 320.0, 45.0, 25.0, 850000.0, 350000.0, 6000000.0, 250000.0,
        65.0, 210.0, 340.0, 180.0, 950.0, 8.0, 0.28,
    )
    s_10k = compute_unit_economics_sample(
        10000, 512.0, 14.0, 50.0, "discrete_fpga", vol_cfg,
        18.0, 320.0, 45.0, 25.0, 850000.0, 350000.0, 6000000.0, 250000.0,
        65.0, 210.0, 340.0, 180.0, 950.0, 8.0, 0.28,
    )
    assert s_100["turnkey_recurring_bom_usd"] == pytest.approx(
        s_100["barebones_bom_usd"] + s_100["compute_bom_usd"] + s_100["ram_bom_usd"], rel=1e-9
    )
    assert s_100["nre_per_unit_usd"] == pytest.approx(s_100["total_nre_usd"] / 100.0, rel=1e-9)
    assert s_100["fully_loaded_street_usd"] == pytest.approx(
        s_100["turnkey_recurring_street_usd"] + s_100["nre_per_unit_usd"], rel=1e-9
    )
    assert s_10k["nre_per_unit_usd"] < s_100["nre_per_unit_usd"]
    assert s_10k["fully_loaded_street_usd"] < s_100["fully_loaded_street_usd"]

    # Linear OpEx scaling
    opex_1y = compute_opex_usd(400.0, 50.0, 1.0, 6.0, 0.18)
    opex_5y = compute_opex_usd(400.0, 50.0, 5.0, 6.0, 0.18)
    assert opex_5y == pytest.approx(5.0 * opex_1y, rel=1e-9)


def test_sim6_full_sweeps_bridge_counterfactual_and_tco(tmp_path: Path) -> None:
    econ_raw = load_toml(ECON_CONFIG)
    res = run_sim(ECON_CONFIG, INF_CONFIG, tmp_path)

    n_arch = len(econ_raw["mncp_architectures"])
    n_vol = len(econ_raw["simulation"]["volumes"])
    assert len(res["volume_sweep"]) == n_arch * n_vol

    # Matched Competitive Track 1 & 2 provenance checks
    t1 = res["competitive_tracks"]["track1_frontier_671b_512gb"]
    t2 = res["competitive_tracks"]["track2_entry_70b_128gb"]
    for track, expected_model, expected_cap in ((t1, "MoE-671B-A37B-MLA", 512.0), (t2, "Dense-70B", 128.0)):
        for row in track:
            assert row["model"] == expected_model
            assert row["quant"] == "Q4_K_M"
            assert row["capacity_gb"] == expected_cap
            if row["kind"] == "mncp":
                assert row["perf_source"] == "analytical_sim1_calibrated"
            else:
                assert row["perf_source"] == "empirical_measured"

    # Track 3: Interactive MoE-235B across 256GB & 512GB, all tagged analytical_sim1_calibrated
    t3 = res["competitive_tracks"]["track3_interactive_235b"]
    assert any(r["capacity_gb"] == 256.0 for r in t3)
    assert any(r["capacity_gb"] == 512.0 for r in t3)
    for row in t3:
        assert row["model"] == "MoE-235B-A22B"
        assert row["quant"] == "Q4_K_M"
        assert row["perf_source"] == "analytical_sim1_calibrated"

    # Bridge Counterfactual checks
    bc = res["bridge_counterfactual"]
    bc_map = {(r["bridge_mode"], r["volume"]): r for r in bc["rows"]}
    for vol in econ_raw["simulation"]["volumes"]:
        assert bc_map[("integrated_no_bridge", vol)]["fully_loaded_street_usd"]["p50"] < bc_map[("discrete_fpga", vol)]["fully_loaded_street_usd"]["p50"]
    assert bc_map[("discrete_asic", 100)]["fully_loaded_street_usd"]["p50"] > bc_map[("discrete_fpga", 100)]["fully_loaded_street_usd"]["p50"]
    assert bc_map[("discrete_asic", 1000)]["fully_loaded_street_usd"]["p50"] > bc_map[("discrete_fpga", 1000)]["fully_loaded_street_usd"]["p50"]
    assert bc["asic_vs_fpga_breakeven_units"] > 10000
    assert bc["integrated_no_bridge_savings_at_ref_vol_usd"] > 0.0

    # Multi-Generation TCO checks (exact linear accounting, 1DPC swap vs add-slots, NRE-loaded vs recurring)
    tco_map = {r["system"]: r for r in res["lifecycle_tco_5yr"]}
    for r in res["lifecycle_tco_5yr"]:
        assert r["gen1_acquisition_usd"] + r["gen2_compute_upgrade_usd"] + r["opex_5yr_usd"] == pytest.approx(
            r["total_5yr_2gen_tco_recurring_usd"], abs=0.3
        )
        assert r["total_5yr_2gen_tco_recurring_usd"] + r["gen1_nre_per_unit_usd"] == pytest.approx(
            r["total_5yr_2gen_tco_loaded_usd"], abs=0.3
        )
        if r["kind"] == "mncp":
            assert r["total_5yr_2gen_tco_loaded_usd"] > r["total_5yr_2gen_tco_recurring_usd"]
            assert r["incremental_256_to_512_1dpc_swap_usd"] > r["incremental_256_to_512_add_slots_usd"]
        else:
            assert r["total_5yr_2gen_tco_loaded_usd"] == r["total_5yr_2gen_tco_recurring_usd"]

    assert tco_map["12ch-DDR5-PartnerNPU (BYO-RAM)"]["gen1_acquisition_usd"] < tco_map["12ch-DDR5-PartnerNPU (Turnkey)"]["gen1_acquisition_usd"]
    assert tco_map["12ch-DDR5-PartnerNPU (BYO-RAM)"]["incremental_256_to_512_1dpc_swap_usd"] > tco_map["12ch-DDR5-PartnerNPU (BYO-RAM)"]["gen1_acquisition_usd"]
    assert tco_map["12ch-DDR5-PartnerNPU (BYO-RAM)"]["total_5yr_2gen_tco_loaded_usd"] < tco_map["12ch-DDR5-PartnerNPU (Turnkey)"]["total_5yr_2gen_tco_loaded_usd"]
    assert tco_map["6x-SOCAMM2-PartnerNPU"]["opex_5yr_usd"] < tco_map["12ch-MRDIMM-PartnerNPU"]["opex_5yr_usd"]
    assert tco_map["Mac-Studio-M3-Ultra-512GB"]["incremental_256_to_512_1dpc_swap_usd"] > tco_map["Mac-Studio-M3-Ultra-512GB"]["gen1_acquisition_usd"]
    assert tco_map["Mac-Studio-M3-Ultra-512GB"]["incremental_256_to_512_1dpc_swap_usd"] == tco_map["Mac-Studio-M3-Ultra-512GB"]["incremental_256_to_512_add_slots_usd"]

    assert (tmp_path / "sim6_economics_pareto.png").exists()
    written = json.loads((tmp_path / "sim6_results.json").read_text())
    assert len(written["volume_sweep"]) == n_arch * n_vol

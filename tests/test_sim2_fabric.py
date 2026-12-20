"""Strict verification, pipelined vs. barrier dispatch, calibration & held-out validation tests for Sim 2 (Rev 2.2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from sims.common import load_toml
from sims.sim_fabric import (
    classify_execution_tier,
    effective_dma_bw_gbs,
    required_bridge_sram_mb,
    run_sim,
    simulate_decode_stream,
    simulate_fallback_partitioning,
)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "sims" / "configs" / "fabric_params.toml"


@pytest.fixture(scope="module")
def sim2_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    """Run Sim 2 once per module to reuse expensive Monte Carlo outputs across tests."""
    out_dir = tmp_path_factory.mktemp("sim2_out")
    return run_sim(CONFIG_PATH, out_dir), out_dir


def test_sim2_fabric_monotonicity_and_bridge_sram() -> None:
    """Verify bandwidth monotonicity, pipelined vs. barrier ordering, and Bridge SRAM formula."""
    bw_x16 = effective_dma_bw_gbs(64.0, 0.9846, 512, 24, 0.87)
    bw_tb4 = effective_dma_bw_gbs(5.0, 0.9688, 256, 28, 0.73)
    assert bw_x16 > bw_tb4

    g = simulate_decode_stream(50, 94, 30.0, bw_tb4, 15.0, 55.0, 1.5, True, 1, 64, 16, 4096, 7.5, 140.0, 2.2, 0.5, 1, True, 0.05)
    lay = simulate_decode_stream(50, 94, 30.0, bw_tb4, 15.0, 55.0, 1.5, True, 94, 64, 16, 4096, 7.5, 140.0, 2.2, 0.5, 1, True, 0.05)
    op = simulate_decode_stream(50, 94, 30.0, bw_tb4, 15.0, 55.0, 1.5, True, 94 * 7, 64, 16, 4096, 7.5, 140.0, 2.2, 0.5, 1, True, 0.05)
    sync_b = simulate_decode_stream(50, 94, 30.0, bw_tb4, 15.0, 55.0, 1.5, True, 94, 64, 16, 4096, 7.5, 140.0, 2.2, 0.5, 94, False, 0.05)
    assert g["effective_tok_s"] >= lay["effective_tok_s"] >= op["effective_tok_s"] > sync_b["effective_tok_s"]

    assert required_bridge_sram_mb(bw_x16, 1000.0, 1.5, has_discrete_bridge=False) == 0.0
    assert required_bridge_sram_mb(bw_x16, 55.0, 1.5, has_discrete_bridge=True) > 0.0
    nb = simulate_decode_stream(50, 94, 30.0, bw_x16, 1.5, 1000.0, 0.0, False, 1, 64, 16, 4096, 1.0, 140.0, 2.2, 0.0, 1, True, 0.05)
    br = simulate_decode_stream(50, 94, 30.0, bw_x16, 1.5, 55.0, 1.5, True, 1, 64, 16, 4096, 1.0, 140.0, 2.2, 0.0, 1, True, 0.05)
    assert nb["effective_tok_s"] >= br["effective_tok_s"]


def test_sim2_calibration_and_zero_unused_configs(sim2_run: tuple[dict[str, Any], Path]) -> None:
    """Verify disjoint calibration/validation sets, full decode matrix, OAT sensitivity, and Q6 reports."""
    raw = load_toml(CONFIG_PATH)
    res, tmp_path = sim2_run

    assert set(raw["calibration_benchmarks"].keys()).isdisjoint(set(raw["validation_benchmarks"].keys()))
    assert len(res["calibration_results"]) == len(raw["calibration_benchmarks"])
    assert len(res["validation_results"]) == len(raw["validation_benchmarks"])
    for c in res["calibration_results"]:
        assert c["within_tolerance"], f"Calibration failed on {c['benchmark']}: {c['rel_err_pct']}%"
    for v in res["validation_results"]:
        assert v["within_tolerance"], f"Held-out validation failed on {v['benchmark']}: {v['rel_err_pct']}%"

    hx = res["link_transfers"]["host_x_internal"]
    assert len(hx) == len(raw["host_links"]) * len(raw["internal_fabrics"])
    t_x16 = hx["CopprLink-PCIe5-x16___Internal-PCIe5-x16"]["ColdLoad-150GB-MoE235B_s"]["p50"]
    t_x8 = hx["CopprLink-PCIe5-x16___Internal-PCIe5-x8"]["ColdLoad-150GB-MoE235B_s"]["p50"]
    assert t_x8 > 1.7 * t_x16

    assert set(res["link_transfers"]["local_p2p_storage"].keys()) == set(raw["storage_links"].keys())
    expected_rows = (
        len([w for w in raw["workloads"].values() if w["kind"] == "decode_stream"])
        * len(raw["host_links"])
        * len(raw["internal_fabrics"])
        * len(raw["submission_modes"])
        * 2
    )
    assert len(res["decode_matrix"]) == expected_rows

    for oat_list in res["oat_sensitivity"].values():
        assert all(r["abs_swing"] > 0.0 for r in oat_list)

    expected_q6 = (
        len(raw["model_fallback_scenarios"])
        * len(raw["host_cpu_profiles"])
        * len(raw["accelerator_profiles"])
        * 3
    )
    assert len(res["q6_model_fallback_reports"]) == expected_q6
    assert res["metadata"]["host_cpu_microbench"]["provenance"] == "measured"
    parsed = json.loads((tmp_path / "sim2_results.json").read_text())
    assert len(parsed["q6_model_fallback_reports"]) == expected_q6


def test_sim2_fallback_partitioning_cost_model(sim2_run: tuple[dict[str, Any], Path]) -> None:
    """Verify monotonic degradation, asymmetric transfers, offloaded device work, and summary tiers."""
    bw_x16 = effective_dma_bw_gbs(64.0, 0.9846, 512, 24, 0.87)
    bw_tb4 = effective_dma_bw_gbs(5.0, 0.9688, 256, 28, 0.73)

    zero_fb = simulate_fallback_partitioning(30.0, 6.5, bw_x16, 1.5, 55.0, 1.5, True, 7.5, 2.2, 140.0, 0, 0, 0.0)
    assert zero_fb["execution_tier"] == "FULLY_ACCELERATED"
    assert zero_fb["retention_pct"] >= 95.0

    rare_fb = simulate_fallback_partitioning(30.0, 6.5, bw_tb4, 15.8, 55.0, 1.5, True, 7.5, 2.2, 140.0, 8, 16384, 400.0)
    heavy_x16 = simulate_fallback_partitioning(30.0, 6.5, bw_x16, 1.5, 55.0, 1.5, True, 7.5, 2.2, 140.0, 94, 524288, 600.0)
    heavy_tb4 = simulate_fallback_partitioning(30.0, 6.5, bw_tb4, 15.8, 55.0, 1.5, True, 7.5, 2.2, 140.0, 94, 524288, 600.0)
    assert zero_fb["effective_tok_s"] > rare_fb["effective_tok_s"] > heavy_tb4["effective_tok_s"]
    assert heavy_x16["effective_tok_s"] > heavy_tb4["effective_tok_s"]
    assert heavy_tb4["execution_tier"] == "FUNCTIONAL_COMPATIBILITY"
    assert classify_execution_tier(60.0, 8, 18.0, 6.5) == "PARTIALLY_ACCELERATED"
    assert classify_execution_tier(0.0, 0, 0.0, 6.5, is_supported=False) == "UNSUPPORTED"

    asym = simulate_fallback_partitioning(
        30.0, 6.5, bw_tb4, 15.8, 55.0, 1.5, True, 7.5, 2.2, 140.0, 10, 0, 100.0,
        d2h_bytes_per_cut=1024, h2d_bytes_per_cut=262144, offloaded_dev_work_frac=0.2,
    )
    assert asym["h2d_mb_per_tok"] > asym["d2h_mb_per_tok"] * 100.0
    assert asym["dev_compute_saved_us"] > 0.0

    res, _ = sim2_run
    assert len(res["fallback_matrix"]) == len(load_toml(CONFIG_PATH)["fallback_workloads"]) * 3

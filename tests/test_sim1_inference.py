"""Strict verification, calibration, and coverage tests for Sim 1 (Rev 2.2)."""

from __future__ import annotations

import json
from pathlib import Path

from sims.common import load_toml
from sims.sim_inference import ModelSpec, QuantSpec, evaluate_inference_point, run_sim

CONFIG_PATH = Path(__file__).resolve().parent.parent / "sims" / "configs" / "inference_params.toml"


def test_sim1_physical_monotonicity_and_invariants() -> None:
    m_dense = ModelSpec("Dense-70B", 70.6, 70.6, 80, 8, 128, 8192, is_moe=False)
    m_gqa = ModelSpec("GQA-61L", 671.0, 37.0, 61, 8, 128, 7168, is_moe=True)
    m_mla = ModelSpec("MLA-61L", 671.0, 37.0, 61, 1, 128, 7168, is_moe=True, mla_kv_elems_per_layer=576)
    q = QuantSpec("Q4_K_M", 0.58, 2.0, 4.0, 0.85)

    lo_bw = evaluate_inference_point(m_dense, q, 409.6, 0.80, 250.0, 0.60, 15000.0, 64.0, 2048, 8192, 1, 0.05)
    hi_bw = evaluate_inference_point(m_dense, q, 844.8, 0.80, 250.0, 0.60, 15000.0, 64.0, 2048, 8192, 1, 0.05)
    assert float(hi_bw["decode_tok_s"]) > float(lo_bw["decode_tok_s"])

    lo_tops = evaluate_inference_point(m_dense, q, 614.4, 0.80, 45.0, 0.55, 4000.0, 64.0, 8192, 8192, 1, 0.05)
    hi_tops = evaluate_inference_point(m_dense, q, 614.4, 0.80, 250.0, 0.60, 15000.0, 64.0, 8192, 8192, 1, 0.05)
    assert float(hi_tops["ttft_s"]) < float(lo_tops["ttft_s"])

    assert m_mla.kv_bytes_per_token(2.0) < m_gqa.kv_bytes_per_token(2.0)

    # Verify SRAM counterfactual actually binds at prompt_len >= 2048 when bandwidth-bound or spill-active
    small_sram = evaluate_inference_point(m_dense, q, 614.4, 0.80, 250.0, 0.60, 15000.0, 32.0, 2048, 8192, 1, 0.05)
    large_sram = evaluate_inference_point(m_dense, q, 614.4, 0.80, 250.0, 0.60, 15000.0, 256.0, 2048, 8192, 1, 0.05)
    assert float(small_sram["sram_spill_factor"]) > float(large_sram["sram_spill_factor"])

    fast_sync = evaluate_inference_point(m_dense, q, 614.4, 0.80, 250.0, 0.60, 15000.0, 64.0, 512, 2048, 1, 0.05, layer_sync_us=10.0)
    slow_sync = evaluate_inference_point(m_dense, q, 614.4, 0.80, 250.0, 0.60, 15000.0, 64.0, 512, 2048, 1, 0.05, layer_sync_us=250.0)
    assert float(slow_sync["decode_tok_s"]) < float(fast_sync["decode_tok_s"])


def test_sim1_strict_empirical_calibration_and_sweep_coverage(tmp_path: Path) -> None:
    raw = load_toml(CONFIG_PATH)
    res = run_sim(CONFIG_PATH, tmp_path)

    # Strictly disjoint calibration & held-out validation sets, zero per-benchmark matrix_util tuning
    cal_keys = set(raw["calibration_benchmarks"].keys())
    val_keys = set(raw["validation_benchmarks"].keys())
    assert cal_keys.isdisjoint(val_keys)
    assert len(cal_keys) >= 7
    assert len(val_keys) >= 7
    forbidden_tuning = {
        "matrix_util", "dense_dram_eff", "sparse_moe_bw_factor",
        "prefill_matrix_util", "decode_matrix_util", "dense_layer_sync_us", "moe_layer_sync_us",
    }
    for b in [*raw["calibration_benchmarks"].values(), *raw["validation_benchmarks"].values()]:
        assert forbidden_tuning.isdisjoint(b.keys())
    for prof in raw["execution_profiles"].values():
        assert 0.0 < float(prof["prefill_matrix_util"]) <= 1.0
        assert 0.0 < float(prof["decode_matrix_util"]) <= 1.0

    assert len(res["calibration_results"]) == len(cal_keys)
    assert len(res["validation_results"]) == len(val_keys)
    for c in res["calibration_results"]:
        assert c["within_tolerance"], f"Calibration failed for {c['benchmark']}: err={c['rel_err_pct']}%"
    for v in res["validation_results"]:
        assert v["within_tolerance"], f"Held-out validation failed for {v['benchmark']}: err={v['rel_err_pct']}%"

    # Zero unused config sweeps
    sweeps = res["sweeps"]
    assert set(sweeps["model_x_quant"].keys()) == set(raw["models"].keys())
    for m_map in sweeps["model_x_quant"].values():
        assert set(m_map.keys()) == set(raw["quants"].keys())
    assert [int(k) for k in sweeps["prompt_lengths_ttft_s"].keys()] == list(raw["simulation"]["prompt_lengths"])
    assert [int(k) for k in sweeps["context_lengths_decode_tok_s"].keys()] == list(raw["simulation"]["context_lengths"])
    assert [int(k) for k in sweeps["batch_sizes_decode_tok_s"].keys()] == list(raw["simulation"]["batch_sizes"])
    assert set(res["workload_evaluations"].keys()) == set(raw["workloads"].keys())

    # Sweeps must distinguish DDR5 vs LPDDR5X efficiency on matched 614.4 GB/s peak BW
    mc = res["matched_comparisons"]["matched_614gbs_peak_bw"]
    assert mc["4x-SOCAMM2-LP5X-9600"]["decode_tok_s"]["p50"] > mc["12ch-DDR5-6400"]["decode_tok_s"]["p50"]

    # Both OAT regimes must produce non-zero sensitivity for their respective uncertain parameters
    oat_npu = {r["param"]: r["abs_swing"] for r in res["oat_sensitivity"]["lpddr5x_npu_decode_tok_s"]}
    oat_fpga = {r["param"]: r["abs_swing"] for r in res["oat_sensitivity"]["ddr5_fpga_8k_ttft_s"]}
    assert oat_npu["dram_eff_lpddr5x"] > 0.0
    assert oat_npu["activation_traffic_overhead_frac"] > 0.0
    assert oat_fpga["matrix_util_fpga"] > 0.0

    # Counterfactual check: FPGA passes Counterfactual-Short-Prompt-Edge
    cf_rows = res["workload_evaluations"]["Counterfactual-Short-Prompt-Edge"]
    fpga_pass = [r for r in cf_rows if r["compute_kind"] == "fpga" and r["pass_prob"] >= 0.50]
    assert len(fpga_pass) >= 1
    assert json.loads((tmp_path / "sim1_results.json").read_text())["calibration_results"]

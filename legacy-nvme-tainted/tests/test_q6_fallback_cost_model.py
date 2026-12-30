"""Q6 improved asymmetric fallback cost model and separated runtime metrics tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from conformance.abi_spec import (
    OP_ACT,
    OP_ELEMWISE,
    OP_GEMV,
    OP_MOE_GROUPED_GEMM,
    OP_MOE_ROUTE,
    OP_SDPA,
    OP_TENSOR_CONCAT,
)
from conformance.fallback_model import (
    VALID_PROVENANCE_TAGS,
    _estimate_cpu_op_us,
    classify_summary_tier,
    evaluate_fallback_scenario,
    extract_fallback_profile_from_model,
    measure_host_cpu_op_timings,
)
from sims.sim_fabric import _build_synthetic_full_caps


def test_q6_1_local_host_cpu_microbenchmark_single_thread_measured() -> None:
    """Verify single-threaded local host CPU microbenchmark records finite timings tagged 'measured'."""
    bench = measure_host_cpu_op_timings(repeats=4)
    assert bench.provenance == "measured"
    assert bench.blas_threads == 1
    assert bench.cpu_count >= 1
    assert len(bench.op_us) >= 10
    for name, val in bench.op_us.items():
        assert math.isfinite(val) and val > 0.0, f"Invalid microbench timing for {name}: {val}"
    assert bench.op_us["OP_GEMV_SMALL"] < 1500.0
    assert bench.op_us["OP_EMBED_LOOKUP"] > 0.3


def test_q6_1_asymmetric_transfers_and_b1_b2_b4_m1_regressions() -> None:
    """Verify exact D2H/H2D/weight math for SDPA KV, MLA W_UK/W_UV, MoE, binary elemwise, and zero-weight ops."""
    caps_no_act = _build_synthetic_full_caps()
    caps_no_act.pop(OP_ACT)
    p_llama = extract_fallback_profile_from_model("llama3_3_70b", "decode", caps_no_act)
    assert p_llama.fallback_op_instances == 80
    assert p_llama.d2h_bytes_per_token == 2 * p_llama.h2d_bytes_per_token
    assert p_llama.offloaded_weight_bytes == 0
    assert p_llama.offloaded_wt_frac == 0.0
    assert p_llama.offloaded_op_frac > 0.0

    caps_no_route = _build_synthetic_full_caps()
    caps_no_route.pop(OP_MOE_ROUTE)
    p_qwen = extract_fallback_profile_from_model("qwen3_235b_a22b", "decode", caps_no_route)
    assert p_qwen.fallback_op_instances == 94
    assert p_qwen.d2h_bytes_per_token > p_qwen.h2d_bytes_per_token

    caps_no_gemv = _build_synthetic_full_caps()
    caps_no_gemv.pop(OP_GEMV)
    p_ds = extract_fallback_profile_from_model("deepseek_v3_671b", "decode", caps_no_gemv)
    lm_entry = next(e for e in p_ds.op_breakdown if e["stage"] == "lm_head")
    assert lm_entry["h2d_bytes_per_op"] > 30 * lm_entry["d2h_bytes_per_op"]
    assert p_ds.offloaded_weight_bytes > 0
    assert p_ds.offloaded_wt_frac > 0.0
    assert p_ds.has_trailing_host_op is True

    p_ds_norep = extract_fallback_profile_from_model(
        "deepseek_v3_671b", "decode", caps_no_gemv, weights_replicated_on_host=False
    )
    assert p_ds_norep.d2h_bytes_per_token == p_ds.d2h_bytes_per_token + p_ds.offloaded_weight_bytes

    caps_no_concat = _build_synthetic_full_caps()
    caps_no_concat.pop(OP_TENSOR_CONCAT)
    p_cat = extract_fallback_profile_from_model("deepseek_v3_671b", "decode", caps_no_concat)
    assert p_cat.fallback_op_instances == 122
    q_cat = next(e for e in p_cat.op_breakdown if e["stage"] == "mla_concat_q")
    kv_cat = next(e for e in p_cat.op_breakdown if e["stage"] == "mla_concat_kv")
    assert q_cat["d2h_bytes_per_op"] == 128 * kv_cat["d2h_bytes_per_op"]
    assert p_cat.offloaded_wt_frac == 0.0

    caps_no_sdpa = _build_synthetic_full_caps()
    caps_no_sdpa.pop(OP_SDPA)
    p_sdpa_short = extract_fallback_profile_from_model("llama3_3_70b", "decode", caps_no_sdpa, kv_len=64)
    p_sdpa_long = extract_fallback_profile_from_model("llama3_3_70b", "decode", caps_no_sdpa, kv_len=2048)
    p_sdpa_vlong = extract_fallback_profile_from_model("llama3_3_70b", "decode", caps_no_sdpa, kv_len=32768)
    assert p_sdpa_vlong.d2h_bytes_per_token > 15 * p_sdpa_long.d2h_bytes_per_token > 150 * p_sdpa_short.d2h_bytes_per_token
    p_mla_sdpa = extract_fallback_profile_from_model("deepseek_v3_671b", "decode", caps_no_sdpa, kv_len=2048)
    sdpa_e = next(e for e in p_mla_sdpa.op_breakdown if e["stage"] == "mla_absorbed_sdpa")
    assert sdpa_e["h2d_bytes_per_op"] == 128 * 512 * 2
    assert sdpa_e["d2h_bytes_per_op"] == (128 * 576 + 2048 * 576) * 2

    caps_no_ggemm = _build_synthetic_full_caps()
    caps_no_ggemm.pop(OP_MOE_GROUPED_GEMM)
    p_gg_ds = extract_fallback_profile_from_model("deepseek_v3_671b", "decode", caps_no_ggemm)
    wuk_e = next(e for e in p_gg_ds.op_breakdown if e["stage"] == "mla_wuk_absorb_decode")
    wuv_e = next(e for e in p_gg_ds.op_breakdown if e["stage"] == "mla_wuv_project_decode")
    assert wuk_e["d2h_bytes_per_op"] == 128 * 128 * 2
    assert wuk_e["h2d_bytes_per_op"] == 128 * 512 * 2
    assert wuk_e["weight_bytes_per_op"] == 128 * 512 * 128 * 2
    assert wuv_e["d2h_bytes_per_op"] == 128 * 512 * 2
    assert wuv_e["h2d_bytes_per_op"] == 128 * 128 * 2
    assert wuv_e["weight_bytes_per_op"] == 128 * 128 * 512 * 2
    gate_up = next(e for e in p_gg_ds.op_breakdown if e["stage"] == "moe_expert_gate_up")
    down = next(e for e in p_gg_ds.op_breakdown if e["stage"] == "moe_expert_down")
    assert gate_up["d2h_bytes_per_op"] == 7168 * 2 + 4 * 8
    assert down["d2h_bytes_per_op"] == 8 * 2048 * 2 + 4 * 8

    p_gg_ds_pre = extract_fallback_profile_from_model("deepseek_v3_671b", "prefill", caps_no_ggemm)
    gu_pre = next(e for e in p_gg_ds_pre.op_breakdown if e["stage"] == "moe_expert_gate_up")
    assert gu_pre["weight_bytes_per_op"] == 32 * gate_up["weight_bytes_per_op"]
    assert gu_pre["work_units_per_op"] == float(2 * 512 * 8 * 2048 * 7168)

    p_gg_qwen_dec = extract_fallback_profile_from_model("qwen3_235b_a22b", "decode", caps_no_ggemm)
    p_gg_qwen_pre = extract_fallback_profile_from_model("qwen3_235b_a22b", "prefill", caps_no_ggemm)
    q_gu_dec = next(e for e in p_gg_qwen_dec.op_breakdown if e["stage"] == "moe_expert_gate_up")
    q_gu_pre = next(e for e in p_gg_qwen_pre.op_breakdown if e["stage"] == "moe_expert_gate_up")
    assert q_gu_pre["weight_bytes_per_op"] == 16 * q_gu_dec["weight_bytes_per_op"]

    caps_no_elem = _build_synthetic_full_caps()
    caps_no_elem.pop(OP_ELEMWISE)
    p_elem = extract_fallback_profile_from_model("llama3_3_70b", "decode", caps_no_elem)
    assert p_elem.d2h_bytes_per_token == 2 * p_elem.h2d_bytes_per_token


def test_q6_1_offloaded_compute_subtraction_decoupled_cpu_and_mc_validation() -> None:
    """Verify zero-weight ops subtract 0 device weight time, CPU baseline is decoupled, and invalid bounds raise."""
    bench = measure_host_cpu_op_timings(repeats=4)
    n_mc = 80
    rng = np.random.default_rng(7)
    host_bw = rng.triangular(45.0, 52.0, 56.0, size=n_mc)
    host_rtt = rng.triangular(1.0, 1.5, 2.2, size=n_mc)
    int_bw = rng.triangular(48.0, 54.0, 58.0, size=n_mc)
    hop = rng.triangular(0.8, 1.5, 3.0, size=n_mc)
    wake = rng.triangular(0.3, 0.6, 1.0, size=n_mc)
    db = rng.triangular(1.0, 2.2, 4.0, size=n_mc)
    ovh = rng.triangular(70.0, 140.0, 240.0, size=n_mc)

    caps_no_act = _build_synthetic_full_caps()
    caps_no_act.pop(OP_ACT)
    prof_act = extract_fallback_profile_from_model("qwen3_32b", "decode", caps_no_act)
    rep_act = evaluate_fallback_scenario(
        prof_act, bench, "Workstation-DDR5-2ch", 85.0, 1.0,
        "MNCP-Ref-12ch-DDR5", 480.0, 1200.0, "CopprLink-PCIe5-x16",
        host_bw, host_rtt, int_bw, hop, True, wake, db, ovh,
        host_cpu_fixed_step_us=2200.0, seed=7,
    )
    assert rep_act.dev_compute_saved_us_p50 == 0.0
    assert rep_act.measured_tok_s is None
    assert rep_act.reference_context["blas_threads"] == 1
    assert rep_act.reference_context["dtypes"] == {"weight": "GGUF_Q4_K", "activation": "BF16"}
    assert set(rep_act.parameter_provenance.values()).issubset(VALID_PROVENANCE_TAGS)
    assert rep_act.parameter_provenance["cpu_op_timings_us"] == "measured"
    assert "accel_fixed_step_us" in rep_act.parameter_provenance
    assert "host_cpu_fixed_step_us" in rep_act.parameter_provenance
    assert "dev_jitter" in rep_act.parameter_provenance
    assert "cpu_jitter" in rep_act.parameter_provenance

    caps_no_gemv = _build_synthetic_full_caps()
    caps_no_gemv.pop(OP_GEMV)
    prof_gemv = extract_fallback_profile_from_model("deepseek_v3_671b", "decode", caps_no_gemv)
    prof_gemv_norep = extract_fallback_profile_from_model(
        "deepseek_v3_671b", "decode", caps_no_gemv, weights_replicated_on_host=False
    )
    rep_gemv = evaluate_fallback_scenario(
        prof_gemv, bench, "Workstation-DDR5-2ch", 85.0, 1.0,
        "MNCP-Ref-12ch-DDR5", 480.0, 1200.0, "CopprLink-PCIe5-x16",
        host_bw, host_rtt, int_bw, hop, True, wake, db, ovh,
        host_cpu_fixed_step_us=2200.0, seed=7,
    )
    rep_gemv_norep = evaluate_fallback_scenario(
        prof_gemv_norep, bench, "Workstation-DDR5-2ch", 85.0, 1.0,
        "MNCP-Ref-12ch-DDR5", 480.0, 1200.0, "CopprLink-PCIe5-x16",
        host_bw, host_rtt, int_bw, hop, True, wake, db, ovh,
        host_cpu_fixed_step_us=2200.0, seed=7,
    )
    assert rep_gemv.dev_compute_saved_us_p50 > 0.0
    assert rep_gemv.predicted_tok_s["p10"] <= rep_gemv.predicted_tok_s["p50"] <= rep_gemv.predicted_tok_s["p90"]
    assert rep_gemv_norep.predicted_tok_s["p50"] < rep_gemv.predicted_tok_s["p50"]
    lm_rep = next(e for e in prof_gemv.op_breakdown if e["stage"] == "lm_head")
    lm_norep = next(e for e in prof_gemv_norep.op_breakdown if e["stage"] == "lm_head")
    assert _estimate_cpu_op_us(lm_norep, bench, 85.0, 1.0) == pytest.approx(
        _estimate_cpu_op_us(lm_rep, bench, 85.0, 1.0)
    )

    full_prof = extract_fallback_profile_from_model("llama3_3_70b", "decode", _build_synthetic_full_caps())
    rep_a = evaluate_fallback_scenario(
        full_prof, bench, "Workstation-DDR5-2ch", 85.0, 1.0,
        "AccA", 480.0, 500.0, "CopprLink-PCIe5-x16",
        host_bw, host_rtt, int_bw, hop, True, wake, db, ovh,
        host_cpu_fixed_step_us=2200.0, seed=11,
    )
    rep_b = evaluate_fallback_scenario(
        full_prof, bench, "Workstation-DDR5-2ch", 85.0, 1.0,
        "AccB", 480.0, 5000.0, "CopprLink-PCIe5-x16",
        host_bw, host_rtt, int_bw, hop, True, wake, db, ovh,
        host_cpu_fixed_step_us=2200.0, seed=11,
    )
    assert rep_b.cpu_relative_speedup["p50"] < rep_a.cpu_relative_speedup["p50"]

    for bad_bounds in (
        (20.0, 10.0, 5.0),
        (15.0, 10.0, 20.0),
        (5.0, 25.0, 20.0),
        (float("nan"), 10.0, 20.0),
        (5.0, 10.0, float("inf")),
        (-1.0, 10.0, 20.0),
    ):
        with pytest.raises(ValueError):
            evaluate_fallback_scenario(
                full_prof, bench, "Workstation-DDR5-2ch", 85.0, 1.0,
                "AccA", 480.0, 1200.0, "CopprLink-PCIe5-x16",
                host_bw, host_rtt, int_bw, hop, True, wake, db, ovh,
                frag_relaunch_low_us=bad_bounds[0],
                frag_relaunch_nom_us=bad_bounds[1],
                frag_relaunch_high_us=bad_bounds[2],
            )


def test_q6_2_separated_metrics_edge_cases() -> None:
    """Verify summary tier boundaries, UNCP_EXEC_COMPAT_DEGRADED warning, and high-speedup low-retention case."""
    assert classify_summary_tier(retention_pct=99.0, fallback_cuts=0, speedup_vs_cpu=0.8) == "FUNCTIONAL_COMPATIBILITY"
    assert classify_summary_tier(retention_pct=99.0, fallback_cuts=0, speedup_vs_cpu=1.35) == "FUNCTIONAL_COMPATIBILITY"
    assert classify_summary_tier(retention_pct=38.0, fallback_cuts=20, speedup_vs_cpu=2.4) == "PARTIALLY_ACCELERATED"
    assert classify_summary_tier(retention_pct=15.0, fallback_cuts=50, speedup_vs_cpu=6.0) == "PARTIALLY_ACCELERATED"
    assert classify_summary_tier(retention_pct=15.0, fallback_cuts=50, speedup_vs_cpu=3.0) == "FUNCTIONAL_COMPATIBILITY"
    assert classify_summary_tier(retention_pct=95.0, fallback_cuts=0, speedup_vs_cpu=4.0) == "FULLY_ACCELERATED"
    assert classify_summary_tier(retention_pct=0.0, fallback_cuts=0, speedup_vs_cpu=0.0, is_supported=False) == "UNSUPPORTED"

    bench = measure_host_cpu_op_timings(repeats=3)
    full_caps = _build_synthetic_full_caps()
    prof_full = extract_fallback_profile_from_model("llama3_3_70b", "decode", full_caps)
    n_mc = 40
    ones_bw = np.full(n_mc, 52.0)
    ones_rtt = np.full(n_mc, 1.5)
    ones_wake = np.full(n_mc, 0.6)
    ones_db = np.full(n_mc, 2.2)
    ones_ovh = np.full(n_mc, 140.0)

    slow_rep = evaluate_fallback_scenario(
        prof_full, bench, "HEDT-DDR5-8ch", 280.0, 0.75,
        "Slow-NPU-150GBs", 150.0, 2000.0, "CopprLink-PCIe5-x16",
        ones_bw, ones_rtt, ones_bw, ones_rtt, True, ones_wake, ones_db, ones_ovh,
        host_cpu_fixed_step_us=1400.0, seed=1,
    )
    assert slow_rep.native_op_coverage_pct == 100.0
    assert slow_rep.cpu_relative_speedup["p50"] < 1.0
    assert slow_rep.summary_tier == "FUNCTIONAL_COMPATIBILITY"
    assert "UNCP_EXEC_COMPAT_DEGRADED" in slow_rep.compat_warnings
    assert slow_rep.measured_tok_s is None

    caps_no_act = _build_synthetic_full_caps()
    caps_no_act.pop(OP_ACT)
    prof_fast = extract_fallback_profile_from_model("qwen3_32b", "decode", caps_no_act)
    fast_rep = evaluate_fallback_scenario(
        prof_fast, bench, "Laptop-LPDDR5X", 60.0, 1.5,
        "Fast-HBM3-1500GBs", 1500.0, 400.0, "USB4-40G-TB4",
        np.full(n_mc, 3.15), np.full(n_mc, 15.8), np.full(n_mc, 54.0), np.full(n_mc, 1.5),
        True, np.full(n_mc, 0.6), np.full(n_mc, 2.2), np.full(n_mc, 140.0),
        host_cpu_fixed_step_us=2800.0,
        frag_relaunch_low_us=120.0, frag_relaunch_nom_us=120.0, frag_relaunch_high_us=120.0, seed=2,
    )
    assert fast_rep.native_performance_retention_pct["p50"] < 50.0
    assert fast_rep.cpu_relative_speedup["p50"] >= 2.0
    assert fast_rep.summary_tier == "PARTIALLY_ACCELERATED"
    assert fast_rep.compat_warnings == ()

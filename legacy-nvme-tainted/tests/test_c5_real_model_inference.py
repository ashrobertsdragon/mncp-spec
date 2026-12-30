"""Stage 2C C5 verification for real SmolLM2-135M-Instruct-Q8_0 inference and logit parity."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "stage2c-inputs.json"
MODEL_PATH = REPO_ROOT / "external" / "models" / "SmolLM2-135M-Instruct-Q8_0.gguf"
IPC_REPORT_PATH = REPO_ROOT / "reviews" / "stage2c-c5" / "c5_parity_report.json"
QEMU_REPORT_PATH = REPO_ROOT / "reviews" / "stage2c-c5" / "c5_qemu_2layer_report.json"
GGML_IMAGE = "aipliance-uncp-ggml:c4"
STRICT_META_ALLOWLIST: frozenset[str] = frozenset(
    {"NONE", "VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE", "CONT"}
)


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of path."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_or_run_ipc_report() -> dict[str, Any]:
    """Load persisted C5 IPC parity report or execute live suite when absent, forced, or release-qualifying."""
    force_live = (
        os.environ.get("UNCP_FORCE_LIVE_C5") == "1"
        or os.environ.get("UNCP_RELEASE_QUALIFY") == "1"
    )
    if force_live or not IPC_REPORT_PATH.is_file():
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "eval" / "run_model_parity.py"),
                "--n-gen",
                "32",
                "--n-ctx",
                "1024",
                "--out-report",
                str(IPC_REPORT_PATH),
            ],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            timeout=2400,
        )
        assert proc.returncode == 0, f"run_model_parity.py failed:\n{proc.stdout}\n{proc.stderr}"
    return json.loads(IPC_REPORT_PATH.read_text(encoding="utf-8"))


def _load_or_run_qemu_report() -> dict[str, Any]:
    """Load persisted C5 QEMU 2-layer report or execute live QEMU parity when absent, forced, or release-qualifying."""
    force_live = (
        os.environ.get("UNCP_FORCE_LIVE_C5") == "1"
        or os.environ.get("UNCP_RELEASE_QUALIFY") == "1"
    )
    if force_live or not QEMU_REPORT_PATH.is_file():
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "vm" / "run_qemu_c5.py"),
                "--out-report",
                str(QEMU_REPORT_PATH),
            ],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            timeout=900,
        )
        assert proc.returncode == 0, f"run_qemu_c5.py failed:\n{proc.stdout}\n{proc.stderr}"
    return json.loads(QEMU_REPORT_PATH.read_text(encoding="utf-8"))


def test_c5_pinned_model_and_isolated_binaries() -> None:
    """Verify pinned GGUF SHA-256 and CPU baseline isolation from UNCP libraries."""
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    expected_sha = lock["smollm2_135m_instruct_q8_0"]["sha256"]
    assert MODEL_PATH.is_file()
    assert _sha256_file(MODEL_PATH) == expected_sha

    cpu_bin = REPO_ROOT / "external" / "build-cpu" / "bin" / "compare_logits_cpu"
    dl_bin = REPO_ROOT / "external" / "build-dl" / "bin" / "compare_logits_uncp"
    plugin = REPO_ROOT / "external" / "build-uncp" / "libggml-uncp.so"
    assert cpu_bin.is_file()
    assert dl_bin.is_file()
    assert plugin.is_file()

    ldd_proc = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{REPO_ROOT}:/workspace:ro",
            GGML_IMAGE,
            "sh",
            "-c",
            "LD_LIBRARY_PATH=/workspace/external/build-cpu/bin ldd /workspace/external/build-cpu/bin/compare_logits_cpu",
        ],
        text=True,
        capture_output=True,
        timeout=60,
        check=True,
    )
    assert "uncp" not in ldd_proc.stdout.lower()
    assert "build-dl" not in ldd_proc.stdout.lower()


def test_c5_ipc_full_160_token_parity_and_audits() -> None:
    """Verify full 5x32 IPC parity, zero compute fallback, causal mask, mutation kill, and §7.4.1 schema."""
    report = _load_or_run_ipc_report()
    assert report["overall_pass"] is True
    assert report["schema_version"] == "uncp-v0.3-c5-parity"
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    assert report["context"]["model_sha256"] == lock["smollm2_135m_instruct_q8_0"]["sha256"]
    assert report["summary_tier"] in {
        "FULLY_ACCELERATED",
        "PARTIALLY_ACCELERATED",
        "FUNCTIONAL_COMPATIBILITY",
    }

    m7 = report["metrics_7d"]
    assert m7["functional_compat"] is True
    assert m7["native_op_coverage_pct"] == 100.0
    assert m7["host_fallback_cuts_per_token"] == 0.0
    assert m7["host_fallback_op_pct"] == 0.0
    assert m7["d2h_mb_per_token"] >= 0.0
    assert m7["h2d_mb_per_token"] >= 0.0
    assert m7["total_xfer_mb_per_token"] == pytest.approx(
        m7["d2h_mb_per_token"] + m7["h2d_mb_per_token"],
        abs=1e-5,
    )
    assert "native_performance_retention" in m7
    assert "host_cpu_relative_speedup" in m7
    assert "predicted_tok_s" in m7
    assert m7["measured_tok_s"] is None

    prompts = report["prompts"]
    assert len(prompts) == 5
    total_rows = 0
    for item in prompts:
        assert item["pass"] is True
        assert item["cpu_compute_fallback_ops"] == 0
        assert item["host_fallback_cuts"] == 0
        assert item["fallback_errors"] == []
        for op_name in item["meta_op_counts"]:
            assert op_name in STRICT_META_ALLOWLIST
        assert item["metrics"]["all_finite"] is True
        assert item["metrics"]["min_cosine"] >= 0.9999
        assert item["metrics"]["mean_cosine"] >= 0.99995
        assert item["metrics"]["mean_kl"] <= 1e-4
        assert item["metrics"]["max_kl"] <= 5e-4
        total_rows += int(item["n_gen_tokens"])
    assert total_rows == 160

    agg = report["aggregate_parity"]
    assert agg["n_rows"] == 160
    assert agg["all_finite"] is True
    assert agg["top1_matches"] >= 157
    assert agg["top1_ratio"] >= 0.98125
    assert agg["min_cosine"] >= 0.9999
    assert agg["mean_cosine"] >= 0.99995
    assert agg["mean_kl"] <= 1e-4
    assert agg["max_kl"] <= 5e-4

    causal = report["causal_mask_test"]
    assert causal["skipped"] is False
    assert causal["pass"] is True
    assert causal["max_abs_diff"] <= 1e-5
    assert causal["fallback_errors"] == []

    mutation = report["mutation_kill_test"]
    assert mutation["skipped"] is False
    assert mutation["killed"] is True
    assert mutation["pass"] is True
    assert mutation["fallback_errors"] == []

    rope = report["scaled_rope_backend_test"]
    assert rope["pass"] is True
    assert "C4_ROPE_AND_CAPS_PASS" in rope["stdout"]

    diag = report["q8_activation_quant_diagnostic"]
    assert diag["skipped"] is False
    assert diag["fallback_errors"] == []
    assert "cpu_f32_vs_cpu_q8" in diag
    assert "cpu_q8_vs_uncp_q8" in diag
    assert "cpu_f32_vs_uncp_q8" in diag

    math_out = report["mathematical_fp32_parity"]
    assert math_out["passes_thresholds"] is True
    assert math_out["aggregate"]["n_rows"] == 160
    same_out = report["upstream_same_gguf_comparison"]
    assert same_out["same_gguf_sha256"] is True
    assert same_out["reference_sha256"] == report["context"]["model_sha256"]
    assert same_out["uncp_q8_vs_cpu_q8_aggregate"]["n_rows"] == 160
    assert same_out["uncp_q8_vs_cpu_q8_aggregate"]["all_finite"] is True
    assert same_out["cpu_f32_vs_cpu_q8_aggregate"]["n_rows"] == 160
    assert isinstance(same_out["passes_original_numerical_thresholds"], bool)
    assert len(same_out["per_prompt"]) == 5
    if os.environ.get("UNCP_RELEASE_QUALIFY_VERIFY") == "1":
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.source_provenance import assert_qualify_report_fresh

        assert_qualify_report_fresh(
            report.get("timestamp_utc"),
            report["context"].get("source_git_head"),
            report["context"].get("code_tree_sha256"),
            repo_root=REPO_ROOT,
        )


def test_c5_qemu_drm_2layer_real_weight_parity() -> None:
    """Verify QEMU /dev/accel/accel0 2-layer real-weight SmolLM2-135M parity against isolated CPU_F32."""
    report = _load_or_run_qemu_report()
    assert report["pass"] is True
    assert report["transport"] == "drm:///dev/accel/accel0"
    assert report["ram_bytes"] == 134217728
    assert report["n_prompt_tokens"] == 16
    assert report["n_gen_tokens"] == 4
    assert report["cpu_compute_fallback_ops"] == 0
    assert report["host_fallback_cuts"] == 0
    assert report["fallback_errors"] == []
    assert report["measured_tok_s"] is None
    for op_name in report["meta_op_counts"]:
        assert op_name in STRICT_META_ALLOWLIST

    metrics = report["metrics"]
    assert metrics["all_finite"] is True
    assert metrics["top1_matches"] == 4
    assert metrics["min_cosine"] >= 0.9999
    assert metrics["mean_cosine"] >= 0.99995
    assert metrics["mean_kl"] <= 1e-4
    assert metrics["max_kl"] <= 5e-4
    diag = report["q8_activation_quant_diagnostic"]
    assert "cpu_f32_vs_cpu_q8" in diag
    assert "cpu_q8_vs_qemu_q8" in diag
    assert "cpu_f32_vs_qemu_q8" in diag
    assert report["mathematical_fp32_parity"]["passes_thresholds"] is True
    same_out = report["upstream_same_gguf_comparison"]
    assert same_out["same_gguf_sha256"] is True
    assert same_out["cpu_q8_vs_qemu_q8"]["n_rows"] == 4
    assert same_out["cpu_q8_vs_qemu_q8"]["all_finite"] is True
    assert isinstance(same_out["passes_original_numerical_thresholds"], bool)
    if os.environ.get("UNCP_RELEASE_QUALIFY_VERIFY") == "1":
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.source_provenance import assert_qualify_report_fresh

        assert_qualify_report_fresh(
            report.get("timestamp_utc"),
            report.get("source_git_head"),
            report.get("code_tree_sha256"),
            repo_root=REPO_ROOT,
        )


def test_c5_dequant_q8_0_explicit_little_endian() -> None:
    """Verify Q8_0 dequantizer unpacks explicit little-endian FP16 scales into FP32."""
    import numpy as np
    from scripts.eval.dequant_gguf_f32 import dequant_q8_0_bytes

    scale_bytes = np.array([1.5], dtype=np.dtype("<f2")).tobytes()
    quants = bytes(range(32))
    out = np.frombuffer(dequant_q8_0_bytes(scale_bytes + quants), dtype=np.dtype("<f4"))
    expected = np.arange(32, dtype=np.float32) * np.float32(1.5)
    np.testing.assert_allclose(out, expected, rtol=0.0, atol=0.0)


def test_c5_cont_node_accounting_conservation_and_bijection() -> None:
    """Verify GGML_OP_CONT accounting conservation, op bijection, and negative mutation detection."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.eval.run_model_parity import reconcile_node_accounting

    ipc_report = _load_or_run_ipc_report()
    for item in ipc_report["prompts"]:
        stats = item["plugin_stats"]
        acct = item["node_accounting"]
        rechecked = reconcile_node_accounting(
            {
                "uncp_compute_ops": item["uncp_compute_ops"],
                "cpu_compute_fallback_ops": item["cpu_compute_fallback_ops"],
                "meta_ops": item["meta_ops"],
                "uncp_op_counts": item["uncp_op_counts"],
                "meta_op_counts": item["meta_op_counts"],
                "observed_backends": ["UNCP0"],
            },
            stats,
        )
        assert acct["conserved"] is True
        assert acct["errors"] == []
        assert acct == rechecked
        assert acct["scheduled_graph_nodes"] == 34752
        assert acct["plugin_accounted_nodes"] == 34752
        assert acct["arithmetic_compute_ops"] == 20352
        assert acct["device_materialized_cont_ops"] == 960
        assert acct["zero_copy_alias_meta_ops"] == 13440
        assert stats["total_compute_nodes"] == 21312
        assert stats["total_meta_nodes"] == 13440
        assert stats["d2d_bytes"] > 0

    qemu_report = _load_or_run_qemu_report()
    q_stats = qemu_report["plugin_stats"]
    q_acct = qemu_report["node_accounting"]
    q_rechecked = reconcile_node_accounting(
        {
            "uncp_compute_ops": qemu_report["uncp_compute_ops"],
            "cpu_compute_fallback_ops": qemu_report["cpu_compute_fallback_ops"],
            "meta_ops": qemu_report["meta_ops"],
            "uncp_op_counts": qemu_report["uncp_op_counts"],
            "meta_op_counts": qemu_report["meta_op_counts"],
            "observed_backends": ["UNCP0"],
        },
        q_stats,
    )
    assert q_acct["conserved"] is True
    assert q_acct["errors"] == []
    assert q_acct == q_rechecked
    assert q_acct["scheduled_graph_nodes"] == 312
    assert q_acct["plugin_accounted_nodes"] == 312
    assert q_acct["arithmetic_compute_ops"] == 192
    assert q_acct["device_materialized_cont_ops"] == 8
    assert q_acct["zero_copy_alias_meta_ops"] == 112
    assert q_stats["total_compute_nodes"] == 200
    assert q_stats["total_meta_nodes"] == 112
    assert q_stats["d2d_bytes"] > 0

    base_meta = {
        "uncp_compute_ops": 192,
        "cpu_compute_fallback_ops": 0,
        "meta_ops": 120,
        "uncp_op_counts": dict(qemu_report["uncp_op_counts"]),
        "meta_op_counts": dict(qemu_report["meta_op_counts"]),
        "observed_backends": ["UNCP0"],
    }
    bad_cont = json.loads(json.dumps(base_meta))
    bad_cont["meta_op_counts"]["CONT"] = 9
    assert reconcile_node_accounting(bad_cont, q_stats)["conserved"] is False

    bad_compute = json.loads(json.dumps(q_stats))
    bad_compute["total_compute_nodes"] += 1
    assert reconcile_node_accounting(base_meta, bad_compute)["conserved"] is False

    bad_hist = json.loads(json.dumps(q_stats))
    bad_hist["op_counts"]["CONT"] += 1
    assert reconcile_node_accounting(base_meta, bad_hist)["conserved"] is False


def test_c5_archived_p1_qa_cosine_ulp_and_tolerance() -> None:
    """Verify the Dec 22 vs live cosine delta is 22 FP64 ULPs from host BLAS reduction order."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.eval.run_model_parity import compute_row_metrics, load_logits

    run_dir = REPO_ROOT / "reviews" / "stage2c-c5" / "runs" / "20261222T144514Z_p1_qa"
    archived_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    live_report = _load_or_run_ipc_report()
    live_diag = live_report["q8_activation_quant_diagnostic"]["cpu_q8_vs_uncp_q8"]

    archived_cos = float(archived_summary["metrics"]["min_cosine"])
    live_cos = float(live_diag["min_cosine"])
    abs_diff = abs(archived_cos - live_cos)
    fp64_ulp = math.ulp(live_cos)
    fp32_ulp = float(np.spacing(np.float32(live_cos)))
    ia = struct.unpack("<Q", struct.pack("<d", archived_cos))[0]
    ib = struct.unpack("<Q", struct.pack("<d", live_cos))[0]
    ulp_dist = abs(ia - ib)

    assert abs_diff < 3.0e-15
    assert ulp_dist == 22
    assert abs_diff / fp64_ulp == pytest.approx(22.0, abs=0.0)
    assert abs_diff / fp32_ulp < 1.0e-7
    assert abs_diff < 1.0e-4

    cpu_arr = load_logits(run_dir / "p1_qa_cpu.bin", 4, 49152)
    uncp_arr = load_logits(run_dir / "p1_qa_uncp.bin", 4, 49152)
    recomputed = compute_row_metrics(cpu_arr, uncp_arr)
    assert recomputed["min_cosine"] == live_cos
    assert recomputed["max_kl"] == live_diag["max_kl"]

    c0 = cpu_arr[0].astype(np.float64)
    u0 = uncp_arr[0].astype(np.float64)
    dot_exact = math.fsum(float(x) * float(y) for x, y in zip(c0, u0))
    nc_exact = math.sqrt(math.fsum(float(x) * float(x) for x in c0))
    nu_exact = math.sqrt(math.fsum(float(y) * float(y) for y in u0))
    cos_exact = dot_exact / (nc_exact * nu_exact)
    ie = struct.unpack("<Q", struct.pack("<d", cos_exact))[0]
    assert abs(ia - ie) <= 32
    assert abs(ib - ie) <= 32

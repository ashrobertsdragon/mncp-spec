"""Stage 2C C5 real-LLM logit parity harness comparing UNCP0 vs isolated CPU llama.cpp."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np


STRICT_META_ALLOWLIST: frozenset[str] = frozenset(
    {"NONE", "VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE", "CONT"}
)
ZERO_COPY_META_OPS: frozenset[str] = frozenset(
    {"NONE", "VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE"}
)

PROMPTS: list[tuple[str, str, int]] = [
    (
        "p1_qa",
        "What is the capital city of France, and which river flows through its center?",
        32,
    ),
    (
        "p2_arith",
        "Let us solve a simple arithmetic problem step by step. If a basket has 7 apples and we buy 5 more, then give 3 away, how many apples remain? Answer:",
        32,
    ),
    (
        "p3_code",
        "Write a concise C11 function that computes the greatest common divisor of two positive integers using Euclid's algorithm.\n```c\nunsigned int gcd(unsigned int a, unsigned int b) {\n",
        32,
    ),
    (
        "p4_chat",
        (
            "<|im_start|>system\nYou are a concise technical assistant explaining computer architecture accurately.<|im_end|>\n"
            "<|im_start|>user\nWhat is a completion queue in a PCIe accelerator ring?<|im_end|>\n"
            "<|im_start|>assistant\nA completion queue is a host-memory ring where the device posts status entries after finishing submitted commands.<|im_end|>\n"
            "<|im_start|>user\nExplain the difference between synchronous and asynchronous DMA command submission in two short sentences.<|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
        32,
    ),
    (
        "p5_recall",
        (
            "Reference archive notes:\n"
            + " ".join(
                f"Entry {idx:02d} records sensor bus calibration factor {(idx * 7 + 3) % 19} on rack {(idx % 4) + 1}."
                for idx in range(1, 20)
            )
            + " Special keyphrase marker: cobalt-harbor-942. "
            + " ".join(
                f"Summary note {idx:02d} confirms nominal thermal margin across channel {(idx % 6) + 1}."
                for idx in range(1, 11)
            )
            + "\nQuestion: What was the special keyphrase marker recorded in the archive? Answer:"
        ),
        32,
    ),
]


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def softmax_f64(logits: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute numerically stable FP64 softmax probabilities clamped below by eps."""
    x = logits.astype(np.float64)
    x = x - np.max(x)
    ex = np.exp(x)
    probs = ex / np.sum(ex)
    return np.clip(probs, eps, 1.0)


def compute_row_metrics(cpu_logits: np.ndarray, uncp_logits: np.ndarray) -> dict[str, Any]:
    """Compare a pair of full-vocab logit matrices [n_rows, vocab_size]."""
    if cpu_logits.shape != uncp_logits.shape:
        raise ValueError(f"Logit shape mismatch: {cpu_logits.shape} vs {uncp_logits.shape}")
    finite_ok = bool(np.all(np.isfinite(cpu_logits)) and np.all(np.isfinite(uncp_logits)))
    n_rows = int(cpu_logits.shape[0])
    cosines: list[float] = []
    kls: list[float] = []
    max_abs_diffs: list[float] = []
    top1_matches = 0
    for i in range(n_rows):
        c = cpu_logits[i].astype(np.float64)
        u = uncp_logits[i].astype(np.float64)
        c_norm = float(np.linalg.norm(c))
        u_norm = float(np.linalg.norm(u))
        cos = float(np.dot(c, u) / (c_norm * u_norm)) if (c_norm > 0.0 and u_norm > 0.0) else 0.0
        p = softmax_f64(c, eps=1e-12)
        q = softmax_f64(u, eps=1e-12)
        p_n = p / np.sum(p)
        q_n = q / np.sum(q)
        kl = float(np.sum(p_n * np.log(p_n / q_n)))
        if int(np.argmax(c)) == int(np.argmax(u)):
            top1_matches += 1
        cosines.append(cos)
        kls.append(kl)
        max_abs_diffs.append(float(np.max(np.abs(c - u))))
    return {
        "n_rows": n_rows,
        "all_finite": finite_ok,
        "top1_matches": top1_matches,
        "top1_ratio": float(top1_matches / n_rows) if n_rows else 0.0,
        "min_cosine": float(min(cosines)) if cosines else 0.0,
        "mean_cosine": float(sum(cosines) / len(cosines)) if cosines else 0.0,
        "mean_kl": float(sum(kls) / len(kls)) if kls else float("inf"),
        "max_kl": float(max(kls)) if kls else float("inf"),
        "max_abs_diff": float(max(max_abs_diffs)) if max_abs_diffs else float("inf"),
    }


def load_logits(path: Path, n_rows: int, vocab_size: int) -> np.ndarray:
    """Load little-endian FP32 logits array of shape [n_rows, vocab_size]."""
    arr = np.fromfile(path, dtype="<f4")
    expected = n_rows * vocab_size
    if arr.size != expected:
        raise ValueError(f"Expected {expected} floats in {path}, got {arr.size}")
    return arr.reshape((n_rows, vocab_size))


def run_docker_cmd(repo_root: Path, image: str, cmd: str, env: dict[str, str], timeout_s: int) -> subprocess.CompletedProcess[str]:
    """Run a bounded command inside the pinned ggml Docker container."""
    docker_cmd = [
        "docker",
        "run",
        "--rm",
        "--memory=4g",
        "--cpus=2",
        "-u",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{repo_root}:/workspace",
        "-v",
        "/tmp:/tmp",
    ]
    for key, val in env.items():
        docker_cmd.extend(["-e", f"{key}={val}"])
    docker_cmd.extend([image, "sh", "-c", cmd])
    return subprocess.run(docker_cmd, text=True, capture_output=True, timeout=timeout_s, check=False)


def wait_for_socket(sock_path: Path, timeout_s: float = 10.0) -> None:
    """Wait until the reference UNCP device Unix socket appears."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if sock_path.exists():
            return
        time.sleep(0.05)
    raise TimeoutError(f"UNCP IPC socket did not appear: {sock_path}")


def start_devd(repo_root: Path, sock_path: Path, ram_mb: int) -> subprocess.Popen[str]:
    """Launch host C11 reference uncp-devd daemon bound to sock_path."""
    devd = repo_root / "build" / "uncp-devd"
    if not devd.is_file():
        raise FileNotFoundError(f"Missing {devd}; run make first")
    if sock_path.exists():
        sock_path.unlink()
    proc = subprocess.Popen(
        [str(devd), str(sock_path), "--ram-mb", str(ram_mb)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    wait_for_socket(sock_path)
    return proc


def stop_devd(proc: subprocess.Popen[str]) -> None:
    """Terminate uncp-devd daemon cleanly."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def archive_failed_run(archive_root: Path, tag: str, files: list[Path], note: dict[str, Any]) -> Path:
    """Persist failed run artifacts under reviews/stage2c-c5/runs/ without deleting history."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = archive_root / f"{ts}_{tag}"
    dest.mkdir(parents=True, exist_ok=True)
    for src in files:
        if src.exists():
            shutil.copy2(src, dest / src.name)
    (dest / "summary.json").write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
    return dest


def reconcile_node_accounting(meta: dict[str, Any], plugin_stats: dict[str, Any]) -> dict[str, Any]:
    """Reconcile cb_eval scheduler counts against plugin_stats with explicit GGML_OP_CONT tracking."""
    uncp_compute = int(meta.get("uncp_compute_ops", 0))
    cpu_fallback = int(meta.get("cpu_compute_fallback_ops", 0))
    meta_ops = int(meta.get("meta_ops", 0))
    meta_counts = {str(k): int(v) for k, v in meta.get("meta_op_counts", {}).items() if int(v) != 0}
    uncp_counts = {str(k): int(v) for k, v in meta.get("uncp_op_counts", {}).items() if int(v) != 0}
    plugin_counts = {str(k): int(v) for k, v in plugin_stats.get("op_counts", {}).items() if int(v) != 0}
    plugin_compute = int(plugin_stats.get("total_compute_nodes", -1))
    plugin_meta = int(plugin_stats.get("total_meta_nodes", -1))
    scheduled_total = uncp_compute + cpu_fallback + meta_ops
    plugin_total = plugin_compute + plugin_meta if (plugin_compute >= 0 and plugin_meta >= 0) else -1
    cont_ops = meta_counts.get("CONT", 0)
    zero_copy_alias = sum(v for k, v in meta_counts.items() if k in ZERO_COPY_META_OPS)
    expected_plugin_counts: dict[str, int] = dict(uncp_counts)
    for k, v in meta_counts.items():
        expected_plugin_counts[k] = expected_plugin_counts.get(k, 0) + v

    errors: list[str] = []
    if scheduled_total != plugin_total:
        errors.append(
            f"scheduled_graph_nodes={scheduled_total} != plugin_accounted_nodes={plugin_total}"
        )
    if plugin_compute != uncp_compute + cont_ops:
        errors.append(
            f"plugin_stats.total_compute_nodes={plugin_compute} != uncp_compute_ops({uncp_compute}) + CONT({cont_ops})"
        )
    if plugin_meta != zero_copy_alias:
        errors.append(
            f"plugin_stats.total_meta_nodes={plugin_meta} != zero_copy_alias_meta_ops({zero_copy_alias})"
        )
    if plugin_counts != expected_plugin_counts:
        errors.append(
            f"plugin_stats.op_counts mismatch: plugin={plugin_counts} expected={expected_plugin_counts}"
        )
    if cpu_fallback == 0 and list(meta.get("observed_backends", [])) != ["UNCP0"]:
        errors.append(
            f"unexpected observed_backends for zero-fallback run: {meta.get('observed_backends')}"
        )

    return {
        "conserved": len(errors) == 0,
        "scheduled_graph_nodes": scheduled_total,
        "plugin_accounted_nodes": plugin_total,
        "arithmetic_compute_ops": uncp_compute,
        "device_materialized_cont_ops": cont_ops,
        "zero_copy_alias_meta_ops": zero_copy_alias,
        "errors": errors,
    }


def validate_no_compute_fallback(meta: dict[str, Any]) -> list[str]:
    """Check strict 0% compute fallback against the C5 allowlist."""
    errors: list[str] = []
    if int(meta.get("cpu_compute_fallback_ops", -1)) != 0:
        errors.append(f"cpu_compute_fallback_ops={meta.get('cpu_compute_fallback_ops')} != 0")
    if int(meta.get("host_fallback_cuts", -1)) != 0:
        errors.append(f"host_fallback_cuts={meta.get('host_fallback_cuts')} != 0")
    fb_map = meta.get("cpu_fallback_op_counts", {})
    if fb_map:
        errors.append(f"non-empty cpu_fallback_op_counts: {fb_map}")
    for op_name in meta.get("meta_op_counts", {}):
        if op_name not in STRICT_META_ALLOWLIST:
            errors.append(f"unexpected op in meta_op_counts: {op_name}")
    if int(meta.get("uncp_compute_ops", 0)) <= 0:
        errors.append("uncp_compute_ops <= 0")
    return errors


def build_report(
    repo_root: Path,
    model_path: Path,
    model_sha: str,
    cpu_ref_path: Path,
    cpu_ref_sha: str,
    source_git_head: str,
    code_tree_sha256: str,
    prompt_results: list[dict[str, Any]],
    same_gguf_prompt_results: list[dict[str, Any]],
    agg: dict[str, Any],
    agg_same_gguf: dict[str, Any],
    agg_f32_vs_q8: dict[str, Any],
    causal_result: dict[str, Any],
    mutation_result: dict[str, Any],
    scaled_rope_result: dict[str, Any],
    q8_diagnostic: dict[str, Any],
    total_h2d_bytes: int,
    total_d2h_bytes: int,
    total_compute_ops: int,
    total_fallback_ops: int,
    total_fallback_cuts: int,
    total_tokens_decoded: int,
    overall_pass: bool,
) -> dict[str, Any]:
    """Construct full 7-dimension §7.4.1 report with distinct mathematical and same-GGUF outcomes."""
    h2d_mb_per_tok = (total_h2d_bytes / (1024.0 * 1024.0)) / max(total_tokens_decoded, 1)
    d2h_mb_per_tok = (total_d2h_bytes / (1024.0 * 1024.0)) / max(total_tokens_decoded, 1)
    total_op_instances = total_compute_ops + total_fallback_ops
    native_cov_pct = (100.0 * total_compute_ops / total_op_instances) if total_op_instances > 0 else 0.0
    fallback_op_pct = (100.0 * total_fallback_ops / total_op_instances) if total_op_instances > 0 else 0.0
    fallback_cuts_per_tok = total_fallback_cuts / max(total_tokens_decoded, 1)
    same_gguf_thresh_pass = bool(
        agg_same_gguf["all_finite"]
        and (agg_same_gguf["n_rows"] < 160 or agg_same_gguf["top1_matches"] >= 157)
        and agg_same_gguf["min_cosine"] >= 0.9999
        and agg_same_gguf["mean_cosine"] >= 0.99995
        and agg_same_gguf["mean_kl"] <= 1e-4
        and agg_same_gguf["max_kl"] <= 5e-4
    )
    return {
        "schema_version": "uncp-v0.3-c5-parity",
        "overall_pass": overall_pass,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "context": {
            "source_git_head": source_git_head,
            "code_tree_sha256": code_tree_sha256,
            "model": model_path.name,
            "model_sha256": model_sha,
            "cpu_ref_model": cpu_ref_path.name,
            "cpu_ref_model_sha256": cpu_ref_sha,
            "plan_amendment_date": "2026-12-26",
            "mode": "prefill+greedy_decode",
            "dtypes": "UNCP: Q8_0 weights, F32 activations, F16 KV cache; CPU_F32 ref: losslessly dequantized Q8_0->F32 weights, F32 activations, F16 KV cache; CPU_Q8 same-GGUF: Q8_0 weights with dynamic Q8_0 activations; flash_attn=DISABLED",
            "host_cpu_profile": "isolated build-cpu (-DGGML_BACKEND_DL=OFF, ggml-cpu x86_64 AVX2)",
            "accelerator_profile": "UNCP v0.3 C11 reference device (ipc://, 512 MB VRAM)",
            "host_link": "Unix domain socket + memfd SHM (software emulation)",
            "evidence_category": "software_functional_parity",
            "provenance": {
                "logits": "measured",
                "fallback_counts": "measured",
                "h2d_d2h_bytes": "measured",
                "native_retention": "assumed",
                "cpu_speedup": "assumed",
                "predicted_tok_s": "assumed",
                "measured_tok_s": None,
            },
        },
        "metrics_7d": {
            "functional_compat": bool(overall_pass),
            "native_op_coverage_pct": round(native_cov_pct, 4),
            "host_fallback_cuts_per_token": round(fallback_cuts_per_tok, 6),
            "host_fallback_op_pct": round(fallback_op_pct, 6),
            "d2h_mb_per_token": round(d2h_mb_per_tok, 6),
            "h2d_mb_per_token": round(h2d_mb_per_tok, 6),
            "total_xfer_mb_per_token": round(d2h_mb_per_tok + h2d_mb_per_tok, 6),
            "native_performance_retention": None,
            "host_cpu_relative_speedup": None,
            "predicted_tok_s": None,
            "measured_tok_s": None,
        },
        "summary_tier": "FUNCTIONAL_COMPATIBILITY" if overall_pass else "UNSUPPORTED",
        "aggregate_parity": agg,
        "mathematical_fp32_parity": {
            "reference_model": cpu_ref_path.name,
            "reference_sha256": cpu_ref_sha,
            "aggregate": agg,
            "per_prompt": [
                {
                    "name": item["name"],
                    "n_gen_tokens": item["n_gen_tokens"],
                    "metrics": item["metrics"],
                    "pass": item["pass"],
                }
                for item in prompt_results
            ],
            "passes_thresholds": bool(overall_pass),
        },
        "upstream_same_gguf_comparison": {
            "reference_model": model_path.name,
            "reference_sha256": model_sha,
            "same_gguf_sha256": True,
            "activation_quant_note": "ggml-cpu quantizes FP32 activations on-the-fly to Q8_0 (vec_dot_q8_0_q8_0); UNCP dequantizes Q8_0 weights to FP32 and multiplies by exact FP32 activations.",
            "uncp_q8_vs_cpu_q8_aggregate": agg_same_gguf,
            "cpu_f32_vs_cpu_q8_aggregate": agg_f32_vs_q8,
            "per_prompt": same_gguf_prompt_results,
            "passes_original_numerical_thresholds": same_gguf_thresh_pass,
        },
        "thresholds": {
            "top1_matches_min": 157,
            "top1_ratio_min": 0.98125,
            "min_cosine_min": 0.9999,
            "mean_cosine_min": 0.99995,
            "mean_kl_max": 1e-4,
            "max_kl_max": 5e-4,
            "cpu_compute_fallback_ops_max": 0,
            "host_fallback_cuts_max": 0,
            "causal_mask_max_abs_diff_max": 1e-5,
        },
        "prompts": prompt_results,
        "causal_mask_test": causal_result,
        "mutation_kill_test": mutation_result,
        "scaled_rope_backend_test": scaled_rope_result,
        "q8_activation_quant_diagnostic": q8_diagnostic,
    }


def main() -> int:
    """Execute the full Stage 2C C5 parity suite on IPC transport."""
    parser = argparse.ArgumentParser(description="Run Stage 2C C5 real LLM parity suite")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("external/models/SmolLM2-135M-Instruct-Q8_0.gguf"),
    )
    parser.add_argument(
        "--cpu-ref-model",
        type=Path,
        default=Path("external/models/SmolLM2-135M-Instruct-Q8_0-dequant-f32.gguf"),
    )
    parser.add_argument("--image", default="aipliance-uncp-ggml:c4")
    parser.add_argument("--ram-mb", type=int, default=512)
    parser.add_argument("--n-ctx", type=int, default=1024)
    parser.add_argument("--n-gen", type=int, default=32)
    parser.add_argument("--only-prompts", default="")
    parser.add_argument(
        "--out-report",
        type=Path,
        default=Path("reviews/stage2c-c5/c5_parity_report.json"),
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    model_path = (repo_root / args.model).resolve() if not args.model.is_absolute() else args.model.resolve()
    model_rel = model_path.relative_to(repo_root)
    model_container = f"/workspace/{model_rel.as_posix()}"
    model_sha = sha256_file(model_path)

    cpu_ref_path = (repo_root / args.cpu_ref_model).resolve() if not args.cpu_ref_model.is_absolute() else args.cpu_ref_model.resolve()
    if not cpu_ref_path.is_file():
        import dequant_gguf_f32
        dequant_gguf_f32.dequant_gguf_to_f32(model_path, cpu_ref_path)
    cpu_ref_rel = cpu_ref_path.relative_to(repo_root)
    cpu_ref_container = f"/workspace/{cpu_ref_rel.as_posix()}"
    cpu_ref_sha = sha256_file(cpu_ref_path)

    selected = set(x.strip() for x in args.only_prompts.split(",") if x.strip())
    prompts = [p for p in PROMPTS if not selected or p[0] in selected]
    if not prompts:
        raise ValueError("No prompts selected")

    archive_root = repo_root / "reviews" / "stage2c-c5" / "runs"
    out_report = args.out_report if args.out_report.is_absolute() else (repo_root / args.out_report)
    out_report.parent.mkdir(parents=True, exist_ok=True)

    source_git_head = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.source_provenance import compute_code_tree_sha256

    code_tree_sha256 = compute_code_tree_sha256(repo_root=repo_root)

    with tempfile.TemporaryDirectory(prefix="uncp_c5_", dir="/tmp") as td:
        work = Path(td)
        sock_path = work / "uncp_c5.sock"
        devd = start_devd(repo_root, sock_path, args.ram_mb)
        try:
            prompt_results: list[dict[str, Any]] = []
            same_gguf_prompt_results: list[dict[str, Any]] = []
            all_cpu_rows: list[np.ndarray] = []
            all_cpu_q8_rows: list[np.ndarray] = []
            all_uncp_rows: list[np.ndarray] = []
            total_h2d = 0
            total_d2h = 0
            total_uncp_ops = 0
            total_fb_ops = 0
            total_fb_cuts = 0
            total_tok_decoded = 0
            all_ok = True
            p1_tokens: list[int] = []
            p1_vocab = 0
            p1_cpu_prefill: np.ndarray | None = None
            p1_uncp_prefill: np.ndarray | None = None

            for pname, prompt_text, default_ngen in prompts:
                n_gen = args.n_gen if args.n_gen >= 0 else default_ngen
                tok_meta = work / f"{pname}_tok.json"
                cpu_bin = work / f"{pname}_cpu.bin"
                cpu_meta = work / f"{pname}_cpu.json"
                cpu_q8_bin = work / f"{pname}_cpu_q8.bin"
                cpu_q8_meta = work / f"{pname}_cpu_q8.json"
                uncp_bin = work / f"{pname}_uncp.bin"
                uncp_meta = work / f"{pname}_uncp.json"
                uncp_stats = work / f"{pname}_stats.json"

                esc_prompt = prompt_text.replace("'", "'\"'\"'")
                rc_tok = run_docker_cmd(
                    repo_root,
                    args.image,
                    f"/workspace/external/build-cpu/bin/compare_logits_cpu "
                    f"--model {model_container} --prompt '{esc_prompt}' "
                    f"--meta-json {tok_meta} --tokenize-only",
                    {},
                    timeout_s=120,
                )
                if rc_tok.returncode != 0:
                    raise RuntimeError(f"Tokenize failed for {pname}: {rc_tok.stderr}")
                tok_info = json.loads(tok_meta.read_text(encoding="utf-8"))
                tokens: list[int] = tok_info["prompt_tokens"]
                tok_csv = ",".join(str(t) for t in tokens)
                if pname == "p1_qa":
                    p1_tokens = tokens
                    p1_vocab = int(tok_info["vocab_size"])

                rc_cpu = run_docker_cmd(
                    repo_root,
                    args.image,
                    f"LD_LIBRARY_PATH=/workspace/external/build-cpu/bin "
                    f"/workspace/external/build-cpu/bin/compare_logits_cpu "
                    f"--model {cpu_ref_container} --tokens {tok_csv} "
                    f"--n-gen {n_gen} --n-gpu-layers 0 --n-ctx {args.n_ctx} "
                    f"--n-threads 2 --logits-bin {cpu_bin} --meta-json {cpu_meta}",
                    {},
                    timeout_s=300,
                )
                if rc_cpu.returncode != 0:
                    raise RuntimeError(f"CPU baseline failed for {pname}: {rc_cpu.stderr}")
                cm = json.loads(cpu_meta.read_text(encoding="utf-8"))

                rc_cpu_q8 = run_docker_cmd(
                    repo_root,
                    args.image,
                    f"LD_LIBRARY_PATH=/workspace/external/build-cpu/bin "
                    f"/workspace/external/build-cpu/bin/compare_logits_cpu "
                    f"--model {model_container} --tokens {tok_csv} "
                    f"--n-gen {n_gen} --n-gpu-layers 0 --n-ctx {args.n_ctx} "
                    f"--n-threads 2 --logits-bin {cpu_q8_bin} --meta-json {cpu_q8_meta}",
                    {},
                    timeout_s=300,
                )
                if rc_cpu_q8.returncode != 0:
                    raise RuntimeError(f"Same-GGUF CPU Q8 run failed for {pname}: {rc_cpu_q8.stderr}")
                cm_q8 = json.loads(cpu_q8_meta.read_text(encoding="utf-8"))

                rc_uncp = run_docker_cmd(
                    repo_root,
                    args.image,
                    f"LD_LIBRARY_PATH=/workspace/external/build-dl/bin:/workspace/external/build-uncp "
                    f"/workspace/external/build-dl/bin/compare_logits_uncp "
                    f"--model {model_container} --tokens {tok_csv} "
                    f"--n-gen {n_gen} --n-gpu-layers 99 --n-ctx {args.n_ctx} "
                    f"--n-threads 2 --backend-dir /workspace/external/build-dl/bin "
                    f"--plugin /workspace/external/build-uncp/libggml-uncp.so "
                    f"--logits-bin {uncp_bin} --meta-json {uncp_meta}",
                    {
                        "UNCP_DEVICE_URI": f"ipc://{sock_path}",
                        "UNCP_STATS_FILE": str(uncp_stats),
                    },
                    timeout_s=1500,
                )
                if rc_uncp.returncode != 0:
                    archive_failed_run(
                        archive_root,
                        pname,
                        [cpu_meta, uncp_meta, uncp_stats],
                        {"error": rc_uncp.stderr[-2000:], "stdout": rc_uncp.stdout[-1000:]},
                    )
                    raise RuntimeError(f"UNCP run failed for {pname}: {rc_uncp.stderr}")
                um = json.loads(uncp_meta.read_text(encoding="utf-8"))
                st = json.loads(uncp_stats.read_text(encoding="utf-8")) if uncp_stats.exists() else {}

                vocab_size = int(cm["vocab_size"])
                n_rows = int(cm["n_logits_rows"])
                cpu_arr = load_logits(cpu_bin, n_rows, vocab_size)
                cpu_q8_arr = load_logits(cpu_q8_bin, n_rows, vocab_size)
                uncp_arr = load_logits(uncp_bin, n_rows, vocab_size)
                pm = compute_row_metrics(cpu_arr, uncp_arr)
                pm_same_gguf = compute_row_metrics(cpu_q8_arr, uncp_arr)
                pm_f32_vs_q8 = compute_row_metrics(cpu_arr, cpu_q8_arr)
                fb_errors = validate_no_compute_fallback(um)
                node_acct = reconcile_node_accounting(um, st)
                prompt_ok = (
                    pm["all_finite"]
                    and pm["min_cosine"] >= 0.9999
                    and pm["mean_cosine"] >= 0.99995
                    and pm["mean_kl"] <= 1e-4
                    and pm["max_kl"] <= 5e-4
                    and not fb_errors
                    and bool(node_acct["conserved"])
                )
                if not prompt_ok:
                    all_ok = False
                    archive_failed_run(
                        archive_root,
                        pname,
                        [cpu_meta, uncp_meta, uncp_stats, cpu_bin, uncp_bin],
                        {"metrics": pm, "fallback_errors": fb_errors},
                    )

                all_cpu_rows.append(cpu_arr)
                all_cpu_q8_rows.append(cpu_q8_arr)
                all_uncp_rows.append(uncp_arr)
                same_gguf_prompt_results.append(
                    {
                        "name": pname,
                        "n_prompt_tokens": len(tokens),
                        "n_gen_tokens": n_rows,
                        "cpu_q8_elapsed_s": cm_q8["elapsed_s"],
                        "uncp_q8_vs_cpu_q8": pm_same_gguf,
                        "cpu_f32_vs_cpu_q8": pm_f32_vs_q8,
                    }
                )
                total_h2d += int(st.get("h2d_bytes", 0))
                total_d2h += int(st.get("d2h_bytes", 0))
                total_uncp_ops += int(um["uncp_compute_ops"])
                total_fb_ops += int(um["cpu_compute_fallback_ops"])
                total_fb_cuts += int(um["host_fallback_cuts"])
                total_tok_decoded += n_rows
                prompt_results.append(
                    {
                        "name": pname,
                        "n_prompt_tokens": len(tokens),
                        "n_gen_tokens": n_rows,
                        "cpu_elapsed_s": cm["elapsed_s"],
                        "uncp_elapsed_s": um["elapsed_s"],
                        "metrics": pm,
                        "uncp_compute_ops": um["uncp_compute_ops"],
                        "cpu_compute_fallback_ops": um["cpu_compute_fallback_ops"],
                        "host_fallback_cuts": um["host_fallback_cuts"],
                        "meta_ops": um["meta_ops"],
                        "unselected_branch_ops": um.get("unselected_branch_ops", 0),
                        "uncp_op_counts": um["uncp_op_counts"],
                        "meta_op_counts": um["meta_op_counts"],
                        "unselected_op_counts": um.get("unselected_op_counts", {}),
                        "fallback_errors": fb_errors,
                        "node_accounting": node_acct,
                        "plugin_stats": st,
                        "pass": prompt_ok,
                    }
                )
                print(
                    f"[C5] {pname}: prompt={len(tokens)}t gen={n_rows}t "
                    f"top1={pm['top1_matches']}/{n_rows} min_cos={pm['min_cosine']:.8f} "
                    f"mean_kl={pm['mean_kl']:.3e} max_kl={pm['max_kl']:.3e} "
                    f"fb={um['cpu_compute_fallback_ops']} uncp_s={um['elapsed_s']:.2f} "
                    f"pass={prompt_ok}",
                    flush=True,
                )

            agg = compute_row_metrics(np.vstack(all_cpu_rows), np.vstack(all_uncp_rows))
            agg_same_gguf = compute_row_metrics(np.vstack(all_cpu_q8_rows), np.vstack(all_uncp_rows))
            agg_f32_vs_q8 = compute_row_metrics(np.vstack(all_cpu_rows), np.vstack(all_cpu_q8_rows))
            if agg["n_rows"] >= 160 and agg["top1_matches"] < 157:
                all_ok = False
            if (
                not agg["all_finite"]
                or agg["min_cosine"] < 0.9999
                or agg["mean_cosine"] < 0.99995
                or agg["mean_kl"] > 1e-4
                or agg["max_kl"] > 5e-4
            ):
                all_ok = False

            causal_result: dict[str, Any] = {"skipped": True}
            mutation_result: dict[str, Any] = {"skipped": True}
            q8_diagnostic: dict[str, Any] = {"skipped": True}
            if p1_tokens:
                t_pos = max(1, len(p1_tokens) // 2)
                perturbed = list(p1_tokens)
                for idx in range(t_pos + 1, len(perturbed)):
                    perturbed[idx] = (perturbed[idx] + 137) % p1_vocab
                orig_csv = ",".join(str(t) for t in p1_tokens)
                pert_csv = ",".join(str(t) for t in perturbed)
                c_orig_bin = work / "causal_orig.bin"
                c_orig_meta = work / "causal_orig.json"
                c_pert_bin = work / "causal_pert.bin"
                c_pert_meta = work / "causal_pert.json"
                for label, csv_s, bpath, mpath in [
                    ("orig", orig_csv, c_orig_bin, c_orig_meta),
                    ("pert", pert_csv, c_pert_bin, c_pert_meta),
                ]:
                    rc_c = run_docker_cmd(
                        repo_root,
                        args.image,
                        f"LD_LIBRARY_PATH=/workspace/external/build-dl/bin:/workspace/external/build-uncp "
                        f"/workspace/external/build-dl/bin/compare_logits_uncp "
                        f"--model {model_container} --tokens {csv_s} "
                        f"--n-gen 0 --dump-prefill-pos {t_pos} --n-gpu-layers 99 "
                        f"--n-ctx {args.n_ctx} --n-threads 2 "
                        f"--backend-dir /workspace/external/build-dl/bin "
                        f"--plugin /workspace/external/build-uncp/libggml-uncp.so "
                        f"--logits-bin {bpath} --meta-json {mpath}",
                        {"UNCP_DEVICE_URI": f"ipc://{sock_path}"},
                        timeout_s=300,
                    )
                    if rc_c.returncode != 0:
                        raise RuntimeError(f"Causal {label} failed: {rc_c.stderr}")
                p1_cpu_prefill = load_logits(c_orig_bin, 1, p1_vocab)
                p1_uncp_prefill = load_logits(c_pert_bin, 1, p1_vocab)
                causal_fb_errors = (
                    validate_no_compute_fallback(json.loads(c_orig_meta.read_text(encoding="utf-8")))
                    + validate_no_compute_fallback(json.loads(c_pert_meta.read_text(encoding="utf-8")))
                )
                max_diff = float(np.max(np.abs(p1_cpu_prefill - p1_uncp_prefill)))
                causal_ok = bool(np.all(np.isfinite(p1_uncp_prefill)) and max_diff <= 1e-5 and not causal_fb_errors)
                causal_result = {
                    "skipped": False,
                    "pos_t": t_pos,
                    "prompt_len": len(p1_tokens),
                    "max_abs_diff": max_diff,
                    "atol": 1e-5,
                    "fallback_errors": causal_fb_errors,
                    "pass": causal_ok,
                }
                if not causal_ok:
                    all_ok = False
                print(f"[C5] causal_mask pos={t_pos}/{len(p1_tokens)} max_abs_diff={max_diff:.3e} pass={causal_ok}", flush=True)

                m_cpu_bin = work / "mut_cpu.bin"
                m_cpu_meta = work / "mut_cpu.json"
                m_cpu_q8_bin = work / "mut_cpu_q8.bin"
                m_cpu_q8_meta = work / "mut_cpu_q8.json"
                m_uncp_q8_bin = work / "mut_uncp_q8.bin"
                m_uncp_q8_meta = work / "mut_uncp_q8.json"
                m_mut_bin = work / "mut_uncp.bin"
                m_mut_meta = work / "mut_uncp.json"
                rc_mc = run_docker_cmd(
                    repo_root,
                    args.image,
                    f"LD_LIBRARY_PATH=/workspace/external/build-cpu/bin "
                    f"/workspace/external/build-cpu/bin/compare_logits_cpu "
                    f"--model {cpu_ref_container} --tokens {orig_csv} "
                    f"--n-gen 4 --n-gpu-layers 0 --n-ctx {args.n_ctx} "
                    f"--n-threads 2 --logits-bin {m_cpu_bin} --meta-json {m_cpu_meta}",
                    {},
                    timeout_s=120,
                )
                rc_mq = run_docker_cmd(
                    repo_root,
                    args.image,
                    f"LD_LIBRARY_PATH=/workspace/external/build-cpu/bin "
                    f"/workspace/external/build-cpu/bin/compare_logits_cpu "
                    f"--model {model_container} --tokens {orig_csv} "
                    f"--n-gen 4 --n-gpu-layers 0 --n-ctx {args.n_ctx} "
                    f"--n-threads 2 --logits-bin {m_cpu_q8_bin} --meta-json {m_cpu_q8_meta}",
                    {},
                    timeout_s=120,
                )
                rc_uq = run_docker_cmd(
                    repo_root,
                    args.image,
                    f"LD_LIBRARY_PATH=/workspace/external/build-dl/bin:/workspace/external/build-uncp "
                    f"/workspace/external/build-dl/bin/compare_logits_uncp "
                    f"--model {model_container} --tokens {orig_csv} "
                    f"--n-gen 4 --n-gpu-layers 99 --n-ctx {args.n_ctx} "
                    f"--n-threads 2 --backend-dir /workspace/external/build-dl/bin "
                    f"--plugin /workspace/external/build-uncp/libggml-uncp.so "
                    f"--logits-bin {m_uncp_q8_bin} --meta-json {m_uncp_q8_meta}",
                    {"UNCP_DEVICE_URI": f"ipc://{sock_path}"},
                    timeout_s=300,
                )
                rc_mu = run_docker_cmd(
                    repo_root,
                    args.image,
                    f"LD_LIBRARY_PATH=/workspace/external/build-dl/bin:/workspace/external/build-uncp "
                    f"/workspace/external/build-dl/bin/compare_logits_uncp "
                    f"--model {model_container} --tokens {orig_csv} "
                    f"--n-gen 4 --n-gpu-layers 99 --n-ctx {args.n_ctx} "
                    f"--n-threads 2 --mutate-rope-scale 0.5 "
                    f"--backend-dir /workspace/external/build-dl/bin "
                    f"--plugin /workspace/external/build-uncp/libggml-uncp.so "
                    f"--logits-bin {m_mut_bin} --meta-json {m_mut_meta}",
                    {"UNCP_DEVICE_URI": f"ipc://{sock_path}"},
                    timeout_s=300,
                )
                if rc_mc.returncode != 0 or rc_mq.returncode != 0 or rc_uq.returncode != 0 or rc_mu.returncode != 0:
                    raise RuntimeError(f"Mutation/diagnostic test failed: {rc_mc.stderr} {rc_mq.stderr} {rc_uq.stderr} {rc_mu.stderr}")
                cf_arr = load_logits(m_cpu_bin, 4, p1_vocab)
                cq_arr = load_logits(m_cpu_q8_bin, 4, p1_vocab)
                uq_arr = load_logits(m_uncp_q8_bin, 4, p1_vocab)
                diag_fb_errors = validate_no_compute_fallback(json.loads(m_uncp_q8_meta.read_text(encoding="utf-8")))
                mut_fb_errors = validate_no_compute_fallback(json.loads(m_mut_meta.read_text(encoding="utf-8")))
                if diag_fb_errors:
                    all_ok = False
                q8_diagnostic = {
                    "skipped": False,
                    "prompt": "p1_qa",
                    "n_gen": 4,
                    "note": "ggml-cpu quantizes FP32 activations on-the-fly to Q8_0 (vec_dot_q8_0_q8_0); UNCP dequantizes Q8_0 weights to FP32 and multiplies by exact FP32 activations.",
                    "cpu_f32_vs_cpu_q8": compute_row_metrics(cf_arr, cq_arr),
                    "cpu_q8_vs_uncp_q8": compute_row_metrics(cq_arr, uq_arr),
                    "cpu_f32_vs_uncp_q8": compute_row_metrics(cf_arr, uq_arr),
                    "fallback_errors": diag_fb_errors,
                }
                mut_metrics = compute_row_metrics(
                    cf_arr,
                    load_logits(m_mut_bin, 4, p1_vocab),
                )
                killed = bool(
                    (mut_metrics["min_cosine"] < 0.9999 or mut_metrics["max_kl"] > 5e-4)
                    and not mut_fb_errors
                )
                mutation_result = {
                    "skipped": False,
                    "mutate_rope_scale": 0.5,
                    "metrics": mut_metrics,
                    "killed": killed,
                    "fallback_errors": mut_fb_errors,
                    "pass": killed,
                }
                if not killed:
                    all_ok = False
                print(
                    f"[C5] mutation_kill min_cos={mut_metrics['min_cosine']:.8f} "
                    f"max_kl={mut_metrics['max_kl']:.3e} killed={killed}",
                    flush=True,
                )

            rope_stats = work / "rope_stats.json"
            rc_rope = run_docker_cmd(
                repo_root,
                args.image,
                f"LD_LIBRARY_PATH=/workspace/external/build-dl/bin:/workspace/external/build-uncp "
                f"/workspace/external/build-uncp/test_c4_rope_and_caps {rope_stats} /workspace/external/build-dl/bin",
                {
                    "UNCP_DEVICE_URI": f"ipc://{sock_path}",
                    "GGML_BACKEND_PATH": "/workspace/external/build-uncp/libggml-uncp.so",
                },
                timeout_s=120,
            )
            rope_ok = rc_rope.returncode == 0 and "C4_ROPE_AND_CAPS_PASS" in rc_rope.stdout
            scaled_rope_result = {
                "pass": rope_ok,
                "stdout": rc_rope.stdout.strip().splitlines(),
            }
            if not rope_ok:
                all_ok = False

            report = build_report(
                repo_root,
                model_path,
                model_sha,
                cpu_ref_path,
                cpu_ref_sha,
                source_git_head,
                code_tree_sha256,
                prompt_results,
                same_gguf_prompt_results,
                agg,
                agg_same_gguf,
                agg_f32_vs_q8,
                causal_result,
                mutation_result,
                scaled_rope_result,
                q8_diagnostic,
                total_h2d,
                total_d2h,
                total_uncp_ops,
                total_fb_ops,
                total_fb_cuts,
                total_tok_decoded,
                all_ok,
            )
            out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"[C5] overall_pass={all_ok} report={out_report}", flush=True)
            return 0 if all_ok else 1
        finally:
            stop_devd(devd)


if __name__ == "__main__":
    raise SystemExit(main())

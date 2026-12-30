"""Dockerized QEMU 8.2 + Linux 6.8 runner for C5 2-layer SmolLM2 parity over /dev/accel/accel0."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE = "aipliance-uncp-qemu:c1"
DEFAULT_GGML_IMAGE = "aipliance-uncp-ggml:c4"
DEFAULT_MODEL_2L = Path("external/models/SmolLM2-135M-Instruct-Q8_0-2layer.gguf")
DEFAULT_CPU_REF_2L = Path("external/models/SmolLM2-135M-Instruct-Q8_0-2layer-dequant-f32.gguf")
DEFAULT_TOKENS_16 = "504,3575,282,4649,314,3807,281,260,10904,282,1910,284,314,4248,327,624"


def _extract_block(text: str, begin_marker: str, end_marker: str) -> str:
    """Extract text strictly between begin_marker and end_marker lines."""
    pat = re.compile(
        re.escape(begin_marker) + r"\r?\n(.*?)\r?\n" + re.escape(end_marker),
        re.DOTALL,
    )
    match = pat.search(text)
    if match is None:
        raise ValueError(f"Missing markers {begin_marker} .. {end_marker}")
    return match.group(1)


def _build_in_container_script(
    tokens_csv: str,
    n_gen: int,
    n_ctx: int,
    timeout_s: int,
    ram_bytes: int,
    model_rel: str,
) -> str:
    """Return Python script run inside Docker to build kmod, pack initrd, and boot QEMU."""
    init_script = "\n".join(
        [
            "#!/bin/sh",
            "mount -t proc proc /proc",
            "mount -t sysfs sysfs /sys",
            "mount -t devtmpfs devtmpfs /dev",
            "export LD_LIBRARY_PATH=/opt/uncp/lib:/lib/x86_64-linux-gnu",
            "echo 'GUEST_BOOT_OK'",
            "insmod /uncp_accel.ko || { echo 'SCENARIO_FAIL: insmod failed'; poweroff -f; }",
            "sleep 1",
            "if [ ! -e /dev/accel/accel0 ]; then",
            "  echo 'SCENARIO_FAIL: /dev/accel/accel0 missing'",
            "  poweroff -f",
            "fi",
            "export UNCP_DEVICE_URI=drm:///dev/accel/accel0",
            "export UNCP_STATS_FILE=/tmp/uncp_stats.json",
            f"/opt/uncp/bin/compare_logits_uncp --model /opt/uncp/model.gguf --tokens {tokens_csv} --n-gen {n_gen} --n-gpu-layers 99 --n-ctx {n_ctx} --n-threads 2 --backend-dir /opt/uncp/lib --plugin /opt/uncp/lib/libggml-uncp.so --logits-bin /tmp/logits.bin --meta-json /tmp/meta.json > /tmp/run.log 2>&1",
            "RC=$?",
            "echo \"TEST_RC=$RC\"",
            "if [ \"$RC\" -ne 0 ]; then",
            "  echo '===LOG_BEGIN==='",
            "  cat /tmp/run.log",
            "  echo '===LOG_END==='",
            "  echo \"SCENARIO_FAIL: compare_logits_uncp rc=$RC\"",
            "  poweroff -f",
            "fi",
            "echo '===META_BEGIN==='",
            "cat /tmp/meta.json",
            "echo '===META_END==='",
            "echo '===STATS_BEGIN==='",
            "cat /tmp/uncp_stats.json",
            "echo '===STATS_END==='",
            "echo '===LOGITS_B64_BEGIN==='",
            "base64 /tmp/logits.bin",
            "echo '===LOGITS_B64_END==='",
            "echo 'SCENARIO_PASS'",
            "poweroff -f",
        ]
    ) + "\n"

    return f"""
import os, select, shutil, subprocess, tempfile, time

work = tempfile.mkdtemp(prefix='uncp_c5_vm_')
try:
    shutil.copytree('/workspace/include', os.path.join(work, 'include'))
    shutil.copytree('/workspace/driver', os.path.join(work, 'driver'))
    subprocess.run(
        ['make', '-C', '/opt/linux-build', f'M={{work}}/driver/linux', 'modules'],
        check=True,
    )
    root = os.path.join(work, 'rootfs')
    for d in ('bin', 'sbin', 'proc', 'sys', 'dev', 'tmp', 'lib/x86_64-linux-gnu', 'lib64', 'opt/uncp/bin', 'opt/uncp/lib'):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    shutil.copy('/bin/busybox', os.path.join(root, 'bin/busybox'))
    for applet in ('sh', 'mount', 'cat', 'sleep', 'poweroff', 'insmod', 'base64'):
        dst = os.path.join(root, 'bin', applet)
        if not os.path.exists(dst):
            os.symlink('busybox', dst)

    sys_libs = (
        'libc.so.6',
        'libm.so.6',
        'libgcc_s.so.1',
        'libgomp.so.1',
        'libstdc++.so.6',
    )
    for lib in sys_libs:
        src = os.path.join('/lib/x86_64-linux-gnu', lib)
        shutil.copy(src, os.path.join(root, 'lib/x86_64-linux-gnu', lib), follow_symlinks=True)
    shutil.copy('/lib64/ld-linux-x86-64.so.2', os.path.join(root, 'lib64/ld-linux-x86-64.so.2'), follow_symlinks=True)

    dl_bin = '/workspace/external/build-dl/bin'
    shutil.copy(os.path.join(dl_bin, 'compare_logits_uncp'), os.path.join(root, 'opt/uncp/bin/compare_logits_uncp'))
    os.chmod(os.path.join(root, 'opt/uncp/bin/compare_logits_uncp'), 0o755)

    for lib_name, target_name in [
        ('libllama.so.1.2.0', 'libllama.so.1'),
        ('libggml.so.1.3.0', 'libggml.so.1'),
        ('libggml-base.so.1.3.0', 'libggml-base.so.1'),
        ('libggml-cpu.so', 'libggml-cpu.so'),
    ]:
        shutil.copy(os.path.join(dl_bin, lib_name), os.path.join(root, 'opt/uncp/lib', target_name))
    shutil.copy('/workspace/external/build-uncp/libggml-uncp.so', os.path.join(root, 'opt/uncp/lib/libggml-uncp.so'))
    shutil.copy('/workspace/{model_rel}', os.path.join(root, 'opt/uncp/model.gguf'))
    shutil.copy(os.path.join(work, 'driver/linux/uncp_accel.ko'), os.path.join(root, 'uncp_accel.ko'))

    init_path = os.path.join(root, 'init')
    with open(init_path, 'w') as f:
        f.write({init_script!r})
    os.chmod(init_path, 0o755)

    initrd_path = os.path.join(work, 'initrd.cpio.gz')
    with open(initrd_path, 'wb') as out_f:
        find_p = subprocess.Popen(['find', '.', '-print0'], cwd=root, stdout=subprocess.PIPE)
        cpio_p = subprocess.Popen(['cpio', '--null', '-ov', '--format=newc'], cwd=root, stdin=find_p.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        gzip_p = subprocess.Popen(['gzip', '-1'], stdin=cpio_p.stdout, stdout=out_f)
        find_p.stdout.close()
        cpio_p.stdout.close()
        rc_gzip = gzip_p.wait()
        rc_cpio = cpio_p.wait()
        rc_find = find_p.wait()
        if rc_find != 0 or rc_cpio != 0 or rc_gzip != 0:
            raise RuntimeError(f'initrd pack failed: find={{rc_find}} cpio={{rc_cpio}} gzip={{rc_gzip}}')

    cmd = [
        '/usr/local/bin/qemu-system-x86_64',
        '-machine', 'q35,kernel-irqchip=split',
        '-cpu', 'max',
        '-smp', '2',
        '-m', '1024',
        '-nographic',
        '-no-reboot',
        '-kernel', '/opt/bzImage',
        '-initrd', initrd_path,
        '-append', 'console=ttyS0 panic=1 oops=panic loglevel=4',
        '-device', 'intel-iommu,intremap=on,caching-mode=on',
        '-device', 'pcie-root-port,id=rp0,slot=1,chassis=1',
        '-device', f'uncp-pci,id=uncp0,bus=rp0,ram-bytes={ram_bytes}',
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    buf = bytearray()
    deadline = time.monotonic() + {timeout_s}
    try:
        while time.monotonic() < deadline:
            rlist, _, _ = select.select([proc.stdout], [], [], 0.2)
            if rlist:
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                buf.extend(chunk)
            elif proc.poll() is not None:
                break
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    out = buf.decode('utf-8', errors='replace')
    print(out)
    if 'SCENARIO_PASS' not in out:
        raise SystemExit(1)
    for marker in ('Oops:', 'BUG:', 'Call Trace:', 'WARNING:', 'Kernel panic'):
        if marker in out:
            print(f'FAULT_MARKER_FOUND: {{marker}}')
            raise SystemExit(1)
finally:
    shutil.rmtree(work, ignore_errors=True)
"""


def run_qemu_2layer_parity(
    tokens_csv: str,
    n_gen: int = 4,
    n_ctx: int = 64,
    timeout_s: int = 600,
    ram_bytes: int = 134217728,
    model_path: Path = DEFAULT_MODEL_2L,
    out_meta: Path | None = None,
    out_stats: Path | None = None,
    out_logits: Path | None = None,
    image: str = DEFAULT_IMAGE,
) -> dict[str, Any]:
    """Run real 2-layer SmolLM2-135M inference over /dev/accel/accel0 in QEMU."""
    resolved_model = (REPO_ROOT / model_path).resolve() if not model_path.is_absolute() else model_path.resolve()
    model_rel = resolved_model.relative_to(REPO_ROOT).as_posix()
    inner = _build_in_container_script(tokens_csv, n_gen, n_ctx, timeout_s, ram_bytes, model_rel)
    cmd = [
        "docker",
        "run",
        "--rm",
        "--memory=4g",
        "--cpus=2",
        "-v",
        f"{REPO_ROOT}:/workspace:ro",
        image,
        "python3",
        "-c",
        inner,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 120)
    if proc.returncode != 0:
        raise RuntimeError(
            f"QEMU C5 failed (rc={proc.returncode}):\n{proc.stdout[-4000:]}\n{proc.stderr[-2000:]}"
        )
    meta_raw = _extract_block(proc.stdout, "===META_BEGIN===", "===META_END===")
    stats_raw = _extract_block(proc.stdout, "===STATS_BEGIN===", "===STATS_END===")
    b64_raw = _extract_block(proc.stdout, "===LOGITS_B64_BEGIN===", "===LOGITS_B64_END===")
    meta = json.loads(meta_raw)
    stats = json.loads(stats_raw)
    logits_bytes = base64.b64decode("".join(b64_raw.split()))

    if out_meta is not None:
        out_meta.parent.mkdir(parents=True, exist_ok=True)
        out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if out_stats is not None:
        out_stats.parent.mkdir(parents=True, exist_ok=True)
        out_stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    if out_logits is not None:
        out_logits.parent.mkdir(parents=True, exist_ok=True)
        out_logits.write_bytes(logits_bytes)

    return {
        "meta": meta,
        "stats": stats,
        "logits_bytes_len": len(logits_bytes),
    }


def run_qemu_2layer_vs_cpu(
    tokens_csv: str = DEFAULT_TOKENS_16,
    n_gen: int = 4,
    n_ctx: int = 64,
    timeout_s: int = 600,
    ram_bytes: int = 134217728,
    model_path: Path = DEFAULT_MODEL_2L,
    cpu_ref_path: Path = DEFAULT_CPU_REF_2L,
    out_report: Path | None = None,
    qemu_image: str = DEFAULT_IMAGE,
    ggml_image: str = DEFAULT_GGML_IMAGE,
) -> dict[str, Any]:
    """Run QEMU /dev/accel/accel0 2-layer SmolLM2 parity against isolated CPU_F32 reference."""
    import tempfile

    eval_dir = REPO_ROOT / "scripts" / "eval"
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    import dequant_gguf_f32
    import run_model_parity as rmp

    resolved_model = (REPO_ROOT / model_path).resolve() if not model_path.is_absolute() else model_path.resolve()
    resolved_ref = (REPO_ROOT / cpu_ref_path).resolve() if not cpu_ref_path.is_absolute() else cpu_ref_path.resolve()
    if not resolved_ref.is_file():
        dequant_gguf_f32.dequant_gguf_to_f32(resolved_model, resolved_ref)
    model_rel = resolved_model.relative_to(REPO_ROOT).as_posix()
    ref_rel = resolved_ref.relative_to(REPO_ROOT).as_posix()

    with tempfile.TemporaryDirectory(prefix="uncp_c5_qemu_cmp_", dir="/tmp") as td:
        work = Path(td)
        cpu_f32_bin = work / "cpu_f32.bin"
        cpu_f32_meta = work / "cpu_f32.json"
        cpu_q8_bin = work / "cpu_q8.bin"
        cpu_q8_meta = work / "cpu_q8.json"
        qemu_bin = work / "qemu_uncp.bin"
        qemu_meta = work / "qemu_uncp.json"
        qemu_stats = work / "qemu_stats.json"

        rc_f32 = rmp.run_docker_cmd(
            REPO_ROOT,
            ggml_image,
            f"LD_LIBRARY_PATH=/workspace/external/build-cpu/bin "
            f"/workspace/external/build-cpu/bin/compare_logits_cpu "
            f"--model /workspace/{ref_rel} --tokens {tokens_csv} "
            f"--n-gen {n_gen} --n-gpu-layers 0 --n-ctx {n_ctx} "
            f"--n-threads 2 --logits-bin {cpu_f32_bin} --meta-json {cpu_f32_meta}",
            {},
            timeout_s=120,
        )
        if rc_f32.returncode != 0:
            raise RuntimeError(f"2-layer CPU_F32 failed: {rc_f32.stderr}")

        rc_q8 = rmp.run_docker_cmd(
            REPO_ROOT,
            ggml_image,
            f"LD_LIBRARY_PATH=/workspace/external/build-cpu/bin "
            f"/workspace/external/build-cpu/bin/compare_logits_cpu "
            f"--model /workspace/{model_rel} --tokens {tokens_csv} "
            f"--n-gen {n_gen} --n-gpu-layers 0 --n-ctx {n_ctx} "
            f"--n-threads 2 --logits-bin {cpu_q8_bin} --meta-json {cpu_q8_meta}",
            {},
            timeout_s=120,
        )
        if rc_q8.returncode != 0:
            raise RuntimeError(f"2-layer CPU_Q8 diagnostic failed: {rc_q8.stderr}")

        qres = run_qemu_2layer_parity(
            tokens_csv=tokens_csv,
            n_gen=n_gen,
            n_ctx=n_ctx,
            timeout_s=timeout_s,
            ram_bytes=ram_bytes,
            model_path=resolved_model,
            out_meta=qemu_meta,
            out_stats=qemu_stats,
            out_logits=qemu_bin,
            image=qemu_image,
        )
        cm = json.loads(cpu_f32_meta.read_text(encoding="utf-8"))
        qm = qres["meta"]
        vocab_size = int(cm["vocab_size"])
        n_rows = int(cm["n_logits_rows"])
        cf_arr = rmp.load_logits(cpu_f32_bin, n_rows, vocab_size)
        cq_arr = rmp.load_logits(cpu_q8_bin, n_rows, vocab_size)
        uq_arr = rmp.load_logits(qemu_bin, n_rows, vocab_size)

        from datetime import datetime, timezone

        model_sha = rmp.sha256_file(resolved_model)
        ref_sha = rmp.sha256_file(resolved_ref)
        source_git_head = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.source_provenance import compute_code_tree_sha256

        code_tree_sha256 = compute_code_tree_sha256(repo_root=REPO_ROOT)
        metrics_f32_vs_q8 = rmp.compute_row_metrics(cf_arr, cq_arr)
        metrics_q8_vs_qemu = rmp.compute_row_metrics(cq_arr, uq_arr)
        same_gguf_thresh_pass = bool(
            metrics_q8_vs_qemu["all_finite"]
            and metrics_q8_vs_qemu["top1_matches"] == n_rows
            and metrics_q8_vs_qemu["min_cosine"] >= 0.9999
            and metrics_q8_vs_qemu["mean_cosine"] >= 0.99995
            and metrics_q8_vs_qemu["mean_kl"] <= 1e-4
            and metrics_q8_vs_qemu["max_kl"] <= 5e-4
        )
        metrics = rmp.compute_row_metrics(cf_arr, uq_arr)
        fb_errors = rmp.validate_no_compute_fallback(qm)
        node_acct = rmp.reconcile_node_accounting(qm, qres["stats"])
        passed = bool(
            metrics["all_finite"]
            and metrics["top1_matches"] == n_rows
            and metrics["min_cosine"] >= 0.9999
            and metrics["mean_cosine"] >= 0.99995
            and metrics["mean_kl"] <= 1e-4
            and metrics["max_kl"] <= 5e-4
            and not fb_errors
            and node_acct["conserved"]
        )
        report = {
            "schema_version": "uncp-v0.3-c5-qemu-2layer",
            "pass": passed,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source_git_head": source_git_head,
            "code_tree_sha256": code_tree_sha256,
            "transport": "drm:///dev/accel/accel0",
            "model": resolved_model.name,
            "model_sha256": model_sha,
            "cpu_ref_model": resolved_ref.name,
            "cpu_ref_model_sha256": ref_sha,
            "ram_bytes": ram_bytes,
            "n_ctx": n_ctx,
            "n_prompt_tokens": len([t for t in tokens_csv.split(",") if t.strip()]),
            "n_gen_tokens": n_rows,
            "cpu_f32_elapsed_s": cm["elapsed_s"],
            "qemu_uncp_elapsed_s": qm["elapsed_s"],
            "metrics": metrics,
            "mathematical_fp32_parity": {
                "reference_model": resolved_ref.name,
                "reference_sha256": ref_sha,
                "metrics": metrics,
                "passes_thresholds": passed,
            },
            "upstream_same_gguf_comparison": {
                "reference_model": resolved_model.name,
                "reference_sha256": model_sha,
                "same_gguf_sha256": True,
                "cpu_q8_vs_qemu_q8": metrics_q8_vs_qemu,
                "cpu_f32_vs_cpu_q8": metrics_f32_vs_q8,
                "passes_original_numerical_thresholds": same_gguf_thresh_pass,
            },
            "uncp_compute_ops": qm["uncp_compute_ops"],
            "cpu_compute_fallback_ops": qm["cpu_compute_fallback_ops"],
            "host_fallback_cuts": qm["host_fallback_cuts"],
            "meta_ops": qm["meta_ops"],
            "unselected_branch_ops": qm.get("unselected_branch_ops", 0),
            "uncp_op_counts": qm["uncp_op_counts"],
            "meta_op_counts": qm["meta_op_counts"],
            "unselected_op_counts": qm.get("unselected_op_counts", {}),
            "fallback_errors": fb_errors,
            "node_accounting": node_acct,
            "plugin_stats": qres["stats"],
            "q8_activation_quant_diagnostic": {
                "cpu_f32_vs_cpu_q8": metrics_f32_vs_q8,
                "cpu_q8_vs_qemu_q8": metrics_q8_vs_qemu,
                "cpu_f32_vs_qemu_q8": metrics,
            },
            "measured_tok_s": None,
        }
        if out_report is not None:
            out_report.parent.mkdir(parents=True, exist_ok=True)
            out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report


def main() -> int:
    """CLI entrypoint for QEMU /dev/accel/accel0 2-layer SmolLM2 parity."""
    parser = argparse.ArgumentParser(description="Run QEMU C5 2-layer SmolLM2 parity")
    parser.add_argument("--tokens", default=DEFAULT_TOKENS_16)
    parser.add_argument("--n-gen", type=int, default=4)
    parser.add_argument("--n-ctx", type=int, default=64)
    parser.add_argument("--timeout-s", type=int, default=600)
    parser.add_argument("--ram-bytes", type=int, default=134217728)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_2L)
    parser.add_argument("--cpu-ref-model", type=Path, default=DEFAULT_CPU_REF_2L)
    parser.add_argument("--out-report", type=Path, default=None)
    parser.add_argument("--out-meta", type=Path, default=None)
    parser.add_argument("--out-stats", type=Path, default=None)
    parser.add_argument("--out-logits", type=Path, default=None)
    args = parser.parse_args()
    if args.out_report is not None:
        report = run_qemu_2layer_vs_cpu(
            tokens_csv=args.tokens,
            n_gen=args.n_gen,
            n_ctx=args.n_ctx,
            timeout_s=args.timeout_s,
            ram_bytes=args.ram_bytes,
            model_path=args.model,
            cpu_ref_path=args.cpu_ref_model,
            out_report=args.out_report,
        )
        print(json.dumps({"pass": report["pass"], "metrics": report["metrics"], "fb": report["cpu_compute_fallback_ops"], "qemu_uncp_elapsed_s": report["qemu_uncp_elapsed_s"]}, indent=2))
        return 0 if report["pass"] else 1
    res = run_qemu_2layer_parity(
        tokens_csv=args.tokens,
        n_gen=args.n_gen,
        n_ctx=args.n_ctx,
        timeout_s=args.timeout_s,
        ram_bytes=args.ram_bytes,
        model_path=args.model,
        out_meta=args.out_meta,
        out_stats=args.out_stats,
        out_logits=args.out_logits,
    )
    print(json.dumps({"pass": True, "meta": res["meta"], "logits_bytes_len": res["logits_bytes_len"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

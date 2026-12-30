"""Work Package C4 tests: GGML UNCP v0.3 dynamic backend plugin, test-backend-ops, and scaled RoPE."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GGML_IMAGE = "aipliance-uncp-ggml:c4"
LOCKS_PATH = REPO_ROOT / "locks" / "stage2c-inputs.json"
LLAMA_CPP_DIR = REPO_ROOT / "external" / "llama.cpp"
BUILD_DL_DIR = REPO_ROOT / "external" / "build-dl"
BUILD_UNCP_DIR = REPO_ROOT / "external" / "build-uncp"


def _load_locks() -> dict[str, object]:
    """Load pinned external inputs lockfile."""
    return json.loads(LOCKS_PATH.read_text(encoding="utf-8"))


def _ensure_uncp_devd(tmp_dir: Path) -> Path:
    """Compile host uncp-devd with strict C11 warnings."""
    devd = tmp_dir / "uncp-devd"
    subprocess.run(
        [
            "gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-Iinclude", "-Iinclude/uapi", "-Idevice", "-Iruntime",
            "device/uncp_pci_dev.c", "device/uncp_ops.c", "device/uncp_graph.c", "device/uncp_dev_ipc.c",
            "-o", str(devd), "-lm",
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return devd


def _wait_for_socket(sock: Path, timeout_s: float = 5.0) -> None:
    """Wait until Unix domain socket appears on disk."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if sock.exists():
            return
        time.sleep(0.05)
    raise TimeoutError(f"IPC socket did not appear: {sock}")


def _build_plugin_and_c4_test() -> None:
    """Ensure pinned llama.cpp test-backend-ops, libggml-uncp.so, and test_c4_rope_and_caps are built."""
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    script = (
        "set -eu\n"
        "if [ ! -x /workspace/external/build-dl/bin/test-backend-ops ]; then\n"
        "  cmake -S /workspace/external/llama.cpp -B /workspace/external/build-dl -G Ninja "
        "    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON "
        "    -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF "
        "    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF\n"
        "  cmake --build /workspace/external/build-dl --target test-backend-ops -j2\n"
        "fi\n"
        "cmake -S /workspace/backends/ggml-uncp -B /workspace/external/build-uncp -G Ninja "
        "  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_DIR=/workspace/external/llama.cpp "
        "  -DGGML_BUILD_DIR=/workspace/external/build-dl\n"
        "cmake --build /workspace/external/build-uncp -j2\n"
        "g++ -std=c++17 -O2 -Wall -Wextra -Werror "
        "  -I/workspace/external/llama.cpp/ggml/include "
        "  -I/workspace/backends/ggml-uncp "
        "  /workspace/tests/test_c4_rope_and_caps.cpp "
        "  -L/workspace/external/build-dl/bin -Wl,-rpath,/workspace/external/build-dl/bin "
        "  -lggml -lggml-base -lm -pthread "
        "  -o /workspace/external/build-uncp/test_c4_rope_and_caps\n"
    )
    proc = subprocess.run(
        [
            "docker", "run", "--rm", "--memory=4g", "--cpus=2",
            "-u", uid_gid,
            "-v", f"{REPO_ROOT}:/workspace",
            GGML_IMAGE,
            "sh", "-c", script,
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, f"C4 Docker build failed:\n{proc.stdout}\n{proc.stderr}"


def test_c4_pinned_llama_cpp_and_plugin_artifacts() -> None:
    """Verify upstream llama.cpp matches locked SHA and plugin artifacts build cleanly."""
    locks = _load_locks()
    llama_lock = locks["llama_cpp"]
    assert isinstance(llama_lock, dict)
    expected_sha = str(llama_lock["commit"])
    assert LLAMA_CPP_DIR.is_dir(), "Missing external/llama.cpp; run scripts/fetch_llama_cpp.sh"
    actual = subprocess.run(
        ["git", "-C", str(LLAMA_CPP_DIR), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert actual == expected_sha, f"llama.cpp SHA drift: expected {expected_sha}, got {actual}"
    _build_plugin_and_c4_test()
    assert (BUILD_DL_DIR / "bin" / "test-backend-ops").exists()
    assert (BUILD_UNCP_DIR / "libggml-uncp.so").exists()
    assert (BUILD_UNCP_DIR / "test_c4_rope_and_caps").exists()


def test_c4_upstream_test_backend_ops_all_advertised() -> None:
    """Run upstream test-backend-ops -b UNCP0 across every advertised op and quant/float dtype."""
    _build_plugin_and_c4_test()
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    ops = [
        ("RMS_NORM", None),
        ("ROPE", None),
        ("GET_ROWS", None),
        ("SET_ROWS", None),
        ("SOFT_MAX", None),
        ("SILU,GELU,GELU_ERF,RELU,SWIGLU,GEGLU", None),
        ("SCALE", None),
        ("ADD", None),
        ("SUB", None),
        ("MUL", None),
        ("DIV", None),
        ("CPY", None),
        ("DUP", None),
        ("CONT", None),
        ("MUL_MAT", "type_a=(f32|f16|bf16|q8_0|q4_K|q5_K|q6_K),type_b=(f32|f16|bf16),m=(1|16),n=(1|16|32),k=256,"),
    ]
    with tempfile.TemporaryDirectory(prefix="uncp_c4_ops_") as td:
        tdir = Path(td)
        devd = _ensure_uncp_devd(tdir)
        sock = tdir / "uncp.sock"
        proc = subprocess.Popen(
            [str(devd), str(sock), "--ram-mb", "1024"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            _wait_for_socket(sock)
            total_passed = 0
            per_op: list[dict[str, object]] = []
            for op_name, param_filter in ops:
                cmd = [
                    "docker", "run", "--rm", "--memory=4g", "--cpus=2",
                    "-u", uid_gid,
                    "-v", f"{REPO_ROOT}:/workspace",
                    "-v", f"{sock}:/tmp/uncp.sock",
                    "-e", "GGML_BACKEND_PATH=/workspace/external/build-uncp/libggml-uncp.so",
                    "-e", "UNCP_DEVICE_URI=ipc:///tmp/uncp.sock",
                    "-e", "LD_LIBRARY_PATH=/workspace/external/build-dl/bin",
                    GGML_IMAGE,
                    "/workspace/external/build-dl/bin/test-backend-ops",
                    "test", "-b", "UNCP0", "-o", op_name, "-j", "1",
                ]
                if param_filter is not None:
                    cmd.extend(["-p", param_filter])
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                combined = re.sub(r"\x1b\[[0-9;]*m", "", f"{res.stdout}\n{res.stderr}")
                assert res.returncode == 0, f"test-backend-ops failed on {op_name}:\n{combined[-3000:]}"
                assert "Backend UNCP0: OK" in combined, f"UNCP0 not OK on {op_name}:\n{combined[-2000:]}"
                m = re.search(r"(\d+)/(\d+) tests passed", combined)
                assert m is not None and m.group(1) == m.group(2) and int(m.group(1)) > 0, (
                    f"Unexpected pass count on {op_name}:\n{combined[-1500:]}"
                )
                passed_n = int(m.group(1))
                total_passed += passed_n
                per_op.append({
                    "op": op_name,
                    "param_filter": param_filter,
                    "passed": passed_n,
                    "total": int(m.group(2)),
                })
            assert total_passed >= 1400, f"Unexpectedly low total passed count: {total_passed}"
            if os.environ.get("UNCP_WRITE_C4_SUMMARY") == "1" or os.environ.get("UNCP_RELEASE_QUALIFY") == "1":
                if str(REPO_ROOT) not in sys.path:
                    sys.path.insert(0, str(REPO_ROOT))
                from scripts.source_provenance import compute_code_tree_sha256, live_git_head

                git_head = live_git_head(REPO_ROOT)
                code_tree_sha256 = compute_code_tree_sha256(repo_root=REPO_ROOT)
                summary_path = REPO_ROOT / "reviews" / "stage2c-c4" / "c4_backend_ops_summary.json"
                summary_path.parent.mkdir(parents=True, exist_ok=True)
                summary_path.write_text(
                    json.dumps(
                        {
                            "schema_version": "uncp-v0.3-c4-backend-ops",
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "source_git_head": git_head,
                            "code_tree_sha256": code_tree_sha256,
                            "total_passed": total_passed,
                            "total_tests": total_passed,
                            "groups": per_op,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            elif os.environ.get("UNCP_RELEASE_QUALIFY_VERIFY") == "1":
                if str(REPO_ROOT) not in sys.path:
                    sys.path.insert(0, str(REPO_ROOT))
                from scripts.source_provenance import assert_qualify_report_fresh

                summary_path = REPO_ROOT / "reviews" / "stage2c-c4" / "c4_backend_ops_summary.json"
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                assert_qualify_report_fresh(
                    summary.get("timestamp_utc"),
                    summary.get("source_git_head"),
                    summary.get("code_tree_sha256"),
                    repo_root=REPO_ROOT,
                )
                assert summary["total_passed"] == total_passed
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def test_c4_scaled_rope_caps_rejection_and_stats() -> None:
    """Verify scaled GGML_OP_ROPE modes vs ggml-cpu, explicit rejections, and telemetry counters."""
    _build_plugin_and_c4_test()
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    with tempfile.TemporaryDirectory(prefix="uncp_c4_rope_") as td:
        tdir = Path(td)
        devd = _ensure_uncp_devd(tdir)
        sock = tdir / "uncp.sock"
        stats_file = tdir / "c4_stats.json"
        proc = subprocess.Popen(
            [str(devd), str(sock), "--ram-mb", "256"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            _wait_for_socket(sock)
            res = subprocess.run(
                [
                    "docker", "run", "--rm", "--memory=4g", "--cpus=2",
                    "-u", uid_gid,
                    "-v", f"{REPO_ROOT}:/workspace",
                    "-v", f"{sock}:/tmp/uncp.sock",
                    "-v", f"{tdir}:/tmp/out",
                    "-e", "GGML_BACKEND_PATH=/workspace/external/build-uncp/libggml-uncp.so",
                    "-e", "UNCP_DEVICE_URI=ipc:///tmp/uncp.sock",
                    "-e", "LD_LIBRARY_PATH=/workspace/external/build-dl/bin",
                    GGML_IMAGE,
                    "/workspace/external/build-uncp/test_c4_rope_and_caps",
                    "/tmp/out/c4_stats.json",
                    "/workspace/external/build-dl/bin",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert res.returncode == 0, f"C4 RoPE/caps failed:\n{res.stdout}\n{res.stderr}"
            assert "C4_ROPE_AND_CAPS_PASS" in res.stdout
            stats = json.loads(stats_file.read_text(encoding="utf-8"))
            assert stats["total_compute_nodes"] == 18
            assert stats["graph_execs"] == 18
            assert stats["rejected_rope_mrope"] == 2
            assert stats["rejected_rope_vision"] == 1
            assert stats["rejected_rope_partial_ext"] == 1
            assert stats["rejected_rope_n_offs"] == 1
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

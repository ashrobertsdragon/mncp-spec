"""Stage 2C C6 security & portability hardening runner (sanitizers, 5x libFuzzer, cross-arch qemu-user)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE = "aipliance-uncp-security:c6"
DEFAULT_TOKENS_16 = "504,3575,282,4649,314,3807,281,260,10904,282,1910,284,314,4248,327,624"
FUZZ_TARGETS: tuple[tuple[str, list[str]], ...] = (
    (
        "fuzz_bar0_sqe",
        [
            "fuzz/fuzz_bar0_sqe.c",
            "device/uncp_pci_dev.c",
            "device/uncp_ops.c",
            "device/uncp_graph.c",
        ],
    ),
    (
        "fuzz_sgl_dma",
        [
            "fuzz/fuzz_sgl_dma.c",
            "device/uncp_pci_dev.c",
            "device/uncp_ops.c",
            "device/uncp_graph.c",
        ],
    ),
    (
        "fuzz_graph_kv",
        [
            "fuzz/fuzz_graph_kv.c",
            "device/uncp_graph.c",
            "device/uncp_ops.c",
        ],
    ),
    (
        "fuzz_rope_scale",
        [
            "fuzz/fuzz_rope_scale.c",
            "device/uncp_ops.c",
        ],
    ),
    (
        "fuzz_drm_ioctl_validate",
        [
            "fuzz/fuzz_drm_ioctl_validate.c",
        ],
    ),
)


def _docker_run(image: str, script: str, timeout_s: int, extra_args: list[str] | None = None) -> subprocess.CompletedProcess[str]:
    """Run a bounded script inside the pinned C6 security container."""
    cmd = [
        "docker",
        "run",
        "--rm",
        "--memory=4g",
        "--cpus=2",
    ]
    if extra_args:
        cmd.extend(extra_args)
    cmd.extend([
        "-u",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{REPO_ROOT}:/workspace",
        image,
        "sh",
        "-c",
        script,
    ])
    return subprocess.run(cmd, text=True, capture_output=True, timeout=timeout_s, check=False)


def run_sanitizers(image: str) -> dict[str, Any]:
    """Build and execute ASan/UBSan/LSan and TSan checks on device, runtime, ggml-uncp, Q1-Q7, C0, and C5 2-layer."""
    with tempfile.TemporaryDirectory(prefix="uncp_c6_asan_", dir="/tmp") as td:
        td_path = Path(td)
        sock_host = td_path / "uncp.sock"
        ready_flag = td_path / "ready.flag"
        done_flag = td_path / "done.flag"
        host_devd = td_path / "uncp-devd"
        host_vs = td_path / "uncp_vertical_slice"
        devd_log_host = td_path / "devd.log"
        c5_meta_host = td_path / "c5_2l.json"
        c5_bin_host = td_path / "c5_2l.bin"

        devd_script = f"""set -eu
WORK=$(mktemp -d /tmp/uncp_asan_XXXXXX)
trap 'rm -rf "$WORK"' EXIT
clang -std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -Wall -Wextra -Werror \
  -I/workspace/include -I/workspace/include/uapi -I/workspace/device -I/workspace/runtime \
  /workspace/device/uncp_pci_dev.c /workspace/device/uncp_ops.c /workspace/device/uncp_graph.c /workspace/device/uncp_dev_ipc.c \
  -o "{host_devd}" -lm
clang -std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -Wall -Wextra -Werror \
  -I/workspace/include -I/workspace/include/uapi -I/workspace/device -I/workspace/runtime \
  /workspace/runtime/libuncp.c /workspace/runtime/uncp_transport_ipc.c /workspace/runtime/uncp_transport_drm.c /workspace/runtime/uncp_vertical_slice.c \
  -o "{host_vs}" -lm -pthread
clang -std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -Wall -Wextra -Werror \
  -I/workspace/include -I/workspace/include/uapi -I/workspace/device -I/workspace/runtime \
  /workspace/runtime/libuncp.c /workspace/runtime/uncp_transport_ipc.c /workspace/runtime/uncp_transport_drm.c /workspace/tests/test_c3_pool_and_concurrency.c \
  -o "$WORK/test_c3_pool" -lm -pthread

export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1
export UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1

"{host_devd}" "{sock_host}" --ram-mb 256 >"{devd_log_host}" 2>&1 &
DEVD=$!
for i in $(seq 1 100); do [ -S "{sock_host}" ] && break; sleep 0.05; done
"{host_vs}" "{sock_host}"
UNCP_STAGING_POOL_BYTES=524288 "$WORK/test_c3_pool" "{sock_host}"
touch "{ready_flag}"
while [ ! -f "{done_flag}" ]; do
  sleep 0.1
done
kill -TERM "$DEVD" 2>/dev/null || true
set +e
wait "$DEVD"
DEVD_RC=$?
set -e
if [ "$DEVD_RC" -ne 0 ]; then
  echo "DEVD_ASAN_NONZERO_RC=$DEVD_RC" >&2
  cat "{devd_log_host}" >&2 || true
  exit "$DEVD_RC"
fi
echo "ASAN_UBSAN_LSAN_PASS"
"""
        cmd_devd = [
            "docker",
            "run",
            "--rm",
            "--memory=4g",
            "--cpus=2",
            "-u",
            f"{os.getuid()}:{os.getgid()}",
            "-v",
            f"{REPO_ROOT}:/workspace",
            "-v",
            f"{td}:{td}",
            image,
            "sh",
            "-c",
            devd_script,
        ]
        devd_proc = subprocess.Popen(cmd_devd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        q1_ok = False
        q1_err = ""
        ggml_ok = False
        ggml_tail: list[str] = []
        c5_2l_ok = False
        c5_2l_err = ""
        c5_2l_meta: dict[str, Any] = {}
        pytest_ok = False
        pytest_rc = -1
        pytest_stdout_tail: list[str] = []
        pytest_stderr_tail: list[str] = []
        try:
            deadline = time.monotonic() + 120.0
            while time.monotonic() < deadline:
                if ready_flag.exists():
                    break
                if devd_proc.poll() is not None:
                    out_e, err_e = devd_proc.communicate()
                    raise RuntimeError(f"ASan uncp-devd container exited early (rc={devd_proc.returncode}):\n{out_e}\n{err_e}")
                time.sleep(0.1)
            if not ready_flag.exists():
                raise TimeoutError("Timed out waiting for ASan ready.flag")

            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            from tests.test_q2_vertical_slice import (
                _C11IpcDeviceClient,
                run_bounds_and_isolation_conformance,
                run_circular_queue_conformance,
                run_completion_ordering_conformance,
                run_descriptor_fuzz_conformance,
                run_numerical_gemm_conformance,
                run_resource_leak_conformance,
            )

            dut = _C11IpcDeviceClient(sock_host)
            try:
                run_circular_queue_conformance(dut, depths=(2, 5, 13, 64))
                run_bounds_and_isolation_conformance(dut)
                run_completion_ordering_conformance(dut)
                run_numerical_gemm_conformance(dut)
                run_descriptor_fuzz_conformance(dut, seed=2026, iterations=250)
                run_resource_leak_conformance(dut, cycles=50)
                q1_ok = True
            except Exception as exc:
                q1_err = f"{type(exc).__name__}: {exc}"
            finally:
                dut.close()

            ggml_script = f"""set -eu
WORK=$(mktemp -d /tmp/uncp_ggml_asan_XXXXXX)
trap 'rm -rf "$WORK"' EXIT
ASAN_LIB=$(clang -print-file-name=libclang_rt.asan-x86_64.so)
ASAN_DIR=$(dirname "$ASAN_LIB")
for src in libuncp.c uncp_transport_ipc.c uncp_transport_drm.c; do
  clang -std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -shared-libasan -fPIC -c \
    -I/workspace/include -I/workspace/include/uapi -I/workspace/device -I/workspace/runtime \
    "/workspace/runtime/$src" -o "$WORK/$src.o"
done
clang++ -std=c++17 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -shared-libasan -shared -fPIC \
  -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED -DGGML_SHARED \
  -I/workspace/backends/ggml-uncp -I/workspace/external/llama.cpp/ggml/include -I/workspace/external/llama.cpp/ggml/src \
  -I/workspace/include -I/workspace/include/uapi -I/workspace/device -I/workspace/runtime \
  /workspace/backends/ggml-uncp/ggml-uncp.cpp \
  "$WORK/libuncp.c.o" "$WORK/uncp_transport_ipc.c.o" "$WORK/uncp_transport_drm.c.o" \
  -L/workspace/external/build-dl/bin -lggml-base -lm -pthread \
  -Wl,-rpath,/workspace/external/build-dl/bin:"$ASAN_DIR" \
  -o "$WORK/libggml-uncp.so"
clang++ -std=c++17 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -shared-libasan \
  -I/workspace/backends/ggml-uncp -I/workspace/external/llama.cpp/ggml/include \
  /workspace/tests/test_c4_rope_and_caps.cpp \
  -L/workspace/external/build-dl/bin -L"$WORK" -lggml -lggml-base -lggml-uncp \
  -Wl,-rpath,/workspace/external/build-dl/bin:"$WORK":"$ASAN_DIR" \
  -o "$WORK/test_c4_rope_and_caps"
LD_LIBRARY_PATH=/workspace/external/build-dl/bin:"$WORK":"$ASAN_DIR" \
UNCP_DEVICE_URI="ipc://{sock_host}" \
GGML_BACKEND_PATH="$WORK/libggml-uncp.so" \
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
"$WORK/test_c4_rope_and_caps" "$WORK/rope_stats.json" /workspace/external/build-dl/bin

clang++ -std=c++17 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -shared-libasan \
  -DGGML_BACKEND_DL \
  -I/workspace/external/llama.cpp/include -I/workspace/external/llama.cpp/ggml/include \
  /workspace/scripts/eval/compare_logits.cpp \
  -L/workspace/external/build-dl/bin -lllama -lggml -lggml-base \
  -Wl,-rpath,/workspace/external/build-dl/bin:"$ASAN_DIR" \
  -o "$WORK/compare_logits_uncp"
LD_LIBRARY_PATH=/workspace/external/build-dl/bin:"$WORK":"$ASAN_DIR" \
UNCP_DEVICE_URI="ipc://{sock_host}" \
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
"$WORK/compare_logits_uncp" \
  --model /workspace/external/models/SmolLM2-135M-Instruct-Q8_0-2layer.gguf \
  --tokens {DEFAULT_TOKENS_16} \
  --n-gen 4 --n-gpu-layers 99 --n-ctx 64 --n-threads 2 \
  --backend-dir /workspace/external/build-dl/bin \
  --plugin "$WORK/libggml-uncp.so" \
  --logits-bin "{c5_bin_host}" \
  --meta-json "{c5_meta_host}"
echo "C5_2L_GGML_ASAN_DONE"
"""
            cmd_ggml = [
                "docker",
                "run",
                "--rm",
                "--memory=4g",
                "--cpus=2",
                "-u",
                f"{os.getuid()}:{os.getgid()}",
                "-v",
                f"{REPO_ROOT}:/workspace",
                "-v",
                f"{td}:{td}",
                image,
                "sh",
                "-c",
                ggml_script,
            ]
            r_ggml = subprocess.run(cmd_ggml, text=True, capture_output=True, timeout=240, check=False)
            ggml_ok = r_ggml.returncode == 0 and "C4_ROPE_AND_CAPS_PASS" in r_ggml.stdout
            ggml_tail = (r_ggml.stdout + "\n" + r_ggml.stderr).strip().splitlines()[-20:]
            if r_ggml.returncode == 0 and "C5_2L_GGML_ASAN_DONE" in r_ggml.stdout and c5_meta_host.is_file() and c5_bin_host.is_file():
                c5_2l_meta = json.loads(c5_meta_host.read_text(encoding="utf-8"))
                logits_arr = np.fromfile(c5_bin_host, dtype=np.dtype("<f4"))
                c5_2l_ok = bool(
                    int(c5_2l_meta.get("cpu_compute_fallback_ops", -1)) == 0
                    and int(c5_2l_meta.get("host_fallback_cuts", -1)) == 0
                    and int(c5_2l_meta.get("uncp_compute_ops", 0)) > 0
                    and logits_arr.size > 0
                    and bool(np.all(np.isfinite(logits_arr)))
                )
                if not c5_2l_ok:
                    c5_2l_err = f"Fallback or non-finite logits: meta={c5_2l_meta}"
            else:
                c5_2l_err = f"rc={r_ggml.returncode}: " + " | ".join(ggml_tail[-5:])

            env_q = os.environ.copy()
            env_q["UNCP_DEVD_BIN"] = str(host_devd)
            env_q["UNCP_VERTICAL_SLICE_BIN"] = str(host_vs)
            env_q["UNCP_DEVD_RAM_MB"] = "64"
            env_q["UNCP_DEVD_ASSERT_ZERO_RC"] = "1"
            env_q["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:abort_on_error=1"
            env_q["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
            r_pytest = subprocess.run(
                [
                    "uv",
                    "run",
                    "pytest",
                    "-p",
                    "no:cacheprovider",
                    "-k",
                    "not kernel_driver_compiles",
                    "tests/test_q2_vertical_slice.py",
                    "tests/test_q3_semantics_and_quant.py",
                    "tests/test_q4_dynamic_graphs.py",
                    "tests/test_q5_model_coverage.py",
                    "tests/test_q7_full_conformance.py",
                    "tests/test_c0_rope_scaling_v03.py",
                    "-q",
                ],
                cwd=REPO_ROOT,
                env=env_q,
                text=True,
                capture_output=True,
                timeout=360,
                check=False,
            )
            pytest_rc = r_pytest.returncode
            pytest_ok = r_pytest.returncode == 0
            pytest_stdout_tail = r_pytest.stdout.strip().splitlines()[-15:]
            pytest_stderr_tail = r_pytest.stderr.strip().splitlines()[-15:]
        finally:
            done_flag.write_text("done\n", encoding="utf-8")
            asan_out, asan_err = devd_proc.communicate(timeout=180)
            asan_rc = devd_proc.returncode

    tsan_script = """set -eu
WORK=$(mktemp -d /tmp/uncp_tsan_XXXXXX)
trap 'rm -rf "$WORK"' EXIT
clang -std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=thread -Wall -Wextra -Werror \
  -I/workspace/include -I/workspace/include/uapi -I/workspace/device -I/workspace/runtime \
  /workspace/device/uncp_pci_dev.c /workspace/device/uncp_ops.c /workspace/device/uncp_graph.c /workspace/device/uncp_dev_ipc.c \
  -o "$WORK/uncp-devd" -lm
clang -std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=thread -Wall -Wextra -Werror \
  -I/workspace/include -I/workspace/include/uapi -I/workspace/device -I/workspace/runtime \
  /workspace/runtime/libuncp.c /workspace/runtime/uncp_transport_ipc.c /workspace/runtime/uncp_transport_drm.c /workspace/tests/test_c3_pool_and_concurrency.c \
  -o "$WORK/test_c3_pool" -lm -pthread

export TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1

"$WORK/uncp-devd" "$WORK/uncp.sock" --ram-mb 64 >"$WORK/devd.log" 2>&1 &
DEVD=$!
for i in $(seq 1 50); do [ -S "$WORK/uncp.sock" ] && break; sleep 0.05; done
UNCP_STAGING_POOL_BYTES=524288 "$WORK/test_c3_pool" "$WORK/uncp.sock"
kill -TERM "$DEVD" 2>/dev/null || true
wait "$DEVD"
echo "TSAN_PASS"
"""
    r_tsan = _docker_run(image, tsan_script, timeout_s=240, extra_args=["--security-opt", "seccomp=unconfined"])
    return {
        "asan_ubsan_lsan": {
            "pass": asan_rc == 0 and "ASAN_UBSAN_LSAN_PASS" in asan_out,
            "returncode": asan_rc,
            "stdout_tail": asan_out.strip().splitlines()[-15:],
            "stderr_tail": asan_err.strip().splitlines()[-15:],
        },
        "q1_conformance_over_asan_devd": {
            "pass": q1_ok,
            "error": q1_err,
        },
        "q2_to_q7_c0_asan_pytest": {
            "pass": pytest_ok,
            "returncode": pytest_rc,
            "stdout_tail": pytest_stdout_tail,
            "stderr_tail": pytest_stderr_tail,
        },
        "ggml_uncp_asan_ubsan": {
            "pass": ggml_ok,
            "detect_leaks": True,
            "note": "Compiled with -shared-libasan and executed with detect_leaks=1 against ASan/UBSan/LSan uncp-devd.",
            "output_tail": ggml_tail,
        },
        "c5_2layer_ggml_asan_ubsan": {
            "pass": c5_2l_ok,
            "detect_leaks": True,
            "uncp_compute_ops": c5_2l_meta.get("uncp_compute_ops"),
            "cpu_compute_fallback_ops": c5_2l_meta.get("cpu_compute_fallback_ops"),
            "host_fallback_cuts": c5_2l_meta.get("host_fallback_cuts"),
            "error": c5_2l_err,
        },
        "tsan": {
            "pass": r_tsan.returncode == 0 and "TSAN_PASS" in r_tsan.stdout,
            "returncode": r_tsan.returncode,
            "stdout_tail": r_tsan.stdout.strip().splitlines()[-15:],
            "stderr_tail": r_tsan.stderr.strip().splitlines()[-15:],
        },
    }


def run_fuzz_target(
    image: str,
    name: str,
    srcs: list[str],
    runs: int,
    seed: int,
    max_len: int,
    timeout_per_input: int,
) -> dict[str, Any]:
    """Compile and execute one libFuzzer target with ASan+UBSan and persist corpus."""
    corpus_dir = REPO_ROOT / "fuzz" / "corpus" / name
    crash_dir = REPO_ROOT / "reviews" / "stage2c-c6" / "crashes" / name
    corpus_dir.mkdir(parents=True, exist_ok=True)
    crash_dir.mkdir(parents=True, exist_ok=True)
    src_args = " ".join(f"/workspace/{s}" for s in srcs)
    script = f"""set -eu
WORK=$(mktemp -d /tmp/uncp_fuzz_XXXXXX)
trap 'rm -rf "$WORK"' EXIT
clang -std=c11 -O1 -g -fno-omit-frame-pointer \
  -fsanitize=fuzzer,address,undefined \
  -I/workspace/include -I/workspace/include/uapi -I/workspace/device -I/workspace/runtime \
  {src_args} -o "$WORK/{name}" -lm
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
"$WORK/{name}" \
  -runs={runs} -max_len={max_len} -timeout={timeout_per_input} -seed={seed} \
  -artifact_prefix=/workspace/reviews/stage2c-c6/crashes/{name}/ \
  -print_final_stats=1 \
  /workspace/fuzz/corpus/{name}
"""
    proc = _docker_run(image, script, timeout_s=300)
    combined = proc.stdout + "\n" + proc.stderr
    m_exec = re.search(r"stat::number_of_executed_units:\s*(\d+)", combined)
    cov_matches = re.findall(r"cov:\s*(\d+)", combined)
    execs = int(m_exec.group(1)) if m_exec else 0
    cov = int(cov_matches[-1]) if cov_matches else 0
    crashes = sorted(p.name for p in crash_dir.iterdir() if p.is_file())
    if not crashes:
        try:
            crash_dir.rmdir()
        except OSError:
            pass
    corpus_files = sorted(p.name for p in corpus_dir.iterdir() if p.is_file())
    passed = proc.returncode == 0 and execs >= runs and not crashes
    return {
        "name": name,
        "pass": passed,
        "returncode": proc.returncode,
        "execs": execs,
        "target_runs": runs,
        "seed": seed,
        "max_len": max_len,
        "timeout_s": timeout_per_input,
        "final_cov": cov,
        "corpus_files": len(corpus_files),
        "crashes": crashes,
        "stats_tail": [
            ln
            for ln in combined.splitlines()
            if ln.startswith("stat::") or "ERROR:" in ln or "runtime error:" in ln or "error:" in ln
        ][-15:],
    }


def run_cross_arch(image: str) -> dict[str, Any]:
    """Cross-compile and execute C11 device/runtime vertical slice under qemu-aarch64 and qemu-riscv64."""
    results: dict[str, Any] = {}
    for arch, cc, qemu_bin in [
        ("aarch64", "aarch64-linux-gnu-gcc", "qemu-aarch64"),
        ("riscv64", "riscv64-linux-gnu-gcc", "qemu-riscv64"),
    ]:
        script = f"""set -eu
WORK=$(mktemp -d /tmp/uncp_{arch}_XXXXXX)
trap 'rm -rf "$WORK"' EXIT
{cc} -std=c11 -O2 -static -Wall -Wextra -Werror \
  -I/workspace/include -I/workspace/include/uapi -I/workspace/device -I/workspace/runtime \
  /workspace/device/uncp_pci_dev.c /workspace/device/uncp_ops.c /workspace/device/uncp_graph.c /workspace/device/uncp_dev_ipc.c \
  -o "$WORK/uncp-devd" -lm
{cc} -std=c11 -O2 -static -Wall -Wextra -Werror \
  -I/workspace/include -I/workspace/include/uapi -I/workspace/device -I/workspace/runtime \
  /workspace/runtime/libuncp.c /workspace/runtime/uncp_transport_ipc.c /workspace/runtime/uncp_transport_drm.c /workspace/runtime/uncp_vertical_slice.c \
  -o "$WORK/uncp_vertical_slice" -lm -pthread
{qemu_bin} "$WORK/uncp-devd" "$WORK/uncp.sock" --ram-mb 64 >"$WORK/devd.log" 2>&1 &
DEVD=$!
for i in $(seq 1 100); do [ -S "$WORK/uncp.sock" ] && break; sleep 0.05; done
{qemu_bin} "$WORK/uncp_vertical_slice" "$WORK/uncp.sock"
kill -TERM "$DEVD" 2>/dev/null || true
wait "$DEVD"
echo "CROSS_{arch.upper()}_PASS"
"""
        proc = _docker_run(image, script, timeout_s=180)
        results[arch] = {
            "pass": proc.returncode == 0 and f"CROSS_{arch.upper()}_PASS" in proc.stdout,
            "compiler": cc,
            "emulator": qemu_bin,
            "returncode": proc.returncode,
            "stdout_tail": proc.stdout.strip().splitlines()[-10:],
            "stderr_tail": proc.stderr.strip().splitlines()[-10:],
            "weak_memory_caveat": "qemu-user does not emulate hardware weak-memory store-buffer reordering; physical silicon runs remain Gates 4-5.",
        }
    return results


def main() -> int:
    """CLI entrypoint executing all Stage 2C C6 hardening checks."""
    parser = argparse.ArgumentParser(description="Run Stage 2C C6 security and portability hardening")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--runs", type=int, default=1000000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-len", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=5)
    parser.add_argument(
        "--out-report",
        type=Path,
        default=Path("reviews/stage2c-c6/c6_hardening_report.json"),
    )
    args = parser.parse_args()

    out_report = args.out_report if args.out_report.is_absolute() else (REPO_ROOT / args.out_report)
    out_report.parent.mkdir(parents=True, exist_ok=True)

    print("[C6] Running ASan/UBSan/LSan, Q2-Q7+C0 pytest, C5 2-layer, and TSan...", flush=True)
    sanitizers = run_sanitizers(args.image)
    print(
        f"[C6] asan={sanitizers['asan_ubsan_lsan']['pass']} "
        f"q2q7c0={sanitizers['q2_to_q7_c0_asan_pytest']['pass']} "
        f"c5_2l={sanitizers['c5_2layer_ggml_asan_ubsan']['pass']} "
        f"tsan={sanitizers['tsan']['pass']}",
        flush=True,
    )

    fuzz_results: list[dict[str, Any]] = []
    for name, srcs in FUZZ_TARGETS:
        print(f"[C6] Fuzzing {name} (runs={args.runs})...", flush=True)
        res = run_fuzz_target(args.image, name, srcs, args.runs, args.seed, args.max_len, args.timeout)
        fuzz_results.append(res)
        print(f"[C6] {name}: pass={res['pass']} execs={res['execs']} cov={res['final_cov']} crashes={len(res['crashes'])}", flush=True)

    print("[C6] Running cross-arch aarch64 and riscv64 qemu-user...", flush=True)
    cross_arch = run_cross_arch(args.image)
    print(f"[C6] aarch64={cross_arch['aarch64']['pass']} riscv64={cross_arch['riscv64']['pass']}", flush=True)

    overall_pass = bool(
        sanitizers["asan_ubsan_lsan"]["pass"]
        and sanitizers["q1_conformance_over_asan_devd"]["pass"]
        and sanitizers["q2_to_q7_c0_asan_pytest"]["pass"]
        and sanitizers["ggml_uncp_asan_ubsan"]["pass"]
        and sanitizers["c5_2layer_ggml_asan_ubsan"]["pass"]
        and sanitizers["tsan"]["pass"]
        and all(item["pass"] for item in fuzz_results)
        and cross_arch["aarch64"]["pass"]
        and cross_arch["riscv64"]["pass"]
    )
    report = {
        "schema_version": "uncp-v0.3-c6-hardening",
        "overall_pass": overall_pass,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "image": args.image,
        "sanitizers": sanitizers,
        "libfuzzer": fuzz_results,
        "cross_arch": cross_arch,
        "weak_memory_boundary_note": "qemu-user validates endianness/alignment/ABI/conformance but does not emulate physical ARM64/RISC-V weak-memory store-buffer reordering; physical hardware checks remain Gates 4-5.",
    }
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[C6] overall_pass={overall_pass} report={out_report}", flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

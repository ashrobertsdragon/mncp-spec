"""Execute consecutive C2 surprise_remove QEMU runs and persist provenance-bound evidence."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from typing import Any
import uuid


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.source_provenance import compute_code_tree_sha256, live_git_head
from scripts.vm.run_qemu_c2 import run_scenario


BAD_KERNEL_MARKERS: tuple[str, ...] = (
    "Oops:",
    "BUG:",
    "Call Trace:",
    "WARNING:",
    "Kernel panic",
    "Leaked DMA mappings",
)


def _archive_log(content: str) -> Path:
    """Archive failed surprise_remove QEMU output under reviews/stage2c-c2/logs/."""
    log_dir = REPO_ROOT / "reviews" / "stage2c-c2" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    uid = uuid.uuid4().hex[:8]
    log_path = log_dir / f"surprise_remove-{ts}-{uid}.log"
    log_path.write_text(content, encoding="utf-8")
    return log_path


def run_surprise_remove_series(
    runs: int = 4,
    timeout_s: int = 240,
    out_report: Path = Path("reviews/stage2c-c2/c10_surprise_remove_runs.json"),
) -> dict[str, Any]:
    """Run surprise_remove sequentially, validate mid-flight counters, and emit JSON report."""
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")
    resolved_out = out_report if out_report.is_absolute() else (REPO_ROOT / out_report)
    results: list[dict[str, Any]] = []
    passed_count = 0

    for idx in range(1, runs + 1):
        proc = run_scenario("surprise_remove", timeout_s=timeout_s)
        combined = f"{proc.stdout}\n{proc.stderr}"
        if proc.returncode != 0 or "SCENARIO_PASS" not in proc.stdout:
            log_path = _archive_log(combined)
            raise RuntimeError(f"surprise_remove run {idx} failed (rc={proc.returncode}); log={log_path}")
        for marker in BAD_KERNEL_MARKERS:
            if marker in proc.stdout:
                log_path = _archive_log(combined)
                raise RuntimeError(f"Kernel fault marker {marker!r} in run {idx}; log={log_path}")
        if 'QMP_DEVICE_DEL_RESP={"return": {}}' not in proc.stdout:
            log_path = _archive_log(combined)
            raise RuntimeError(f"Missing QMP_DEVICE_DEL_RESP in run {idx}; log={log_path}")
        if "SURPRISE_ENODEV_OK" not in proc.stdout or "ACCEL0_REMOVED" not in proc.stdout:
            log_path = _archive_log(combined)
            raise RuntimeError(f"Missing ENODEV/REMOVED markers in run {idx}; log={log_path}")

        m_ready = re.search(r"READY_FOR_SURPRISE_DEL active_dma=(\d+)", proc.stdout)
        m_iter = re.search(r"SURPRISE_ENODEV_OK iter=(\d+)", proc.stdout)
        m_rm = re.search(
            r"UNCP_REMOVE_DONE post_quiesce_irqs=(\d+) drained_irqs=(\d+) leaked_dma=(\d+) "
            r"active_reqs_at_dead=(\d+) active_dma_at_dead=(\d+)",
            proc.stdout,
        )
        if m_ready is None or m_iter is None or m_rm is None:
            log_path = _archive_log(combined)
            raise RuntimeError(f"Missing counter lines in run {idx}; log={log_path}")

        ready_active_dma = int(m_ready.group(1))
        enodev_iter = int(m_iter.group(1))
        post_quiesce_irqs = int(m_rm.group(1))
        drained_irqs = int(m_rm.group(2))
        leaked_dma = int(m_rm.group(3))
        active_reqs_at_dead = int(m_rm.group(4))
        active_dma_at_dead = int(m_rm.group(5))

        run_ok = (
            ready_active_dma >= 1
            and post_quiesce_irqs == 0
            and leaked_dma == 0
            and active_reqs_at_dead >= 1
            and active_dma_at_dead >= 1
        )
        if not run_ok:
            log_path = _archive_log(combined)
            raise RuntimeError(
                f"Invariant failure in run {idx}: ready_active_dma={ready_active_dma} "
                f"post_quiesce_irqs={post_quiesce_irqs} leaked_dma={leaked_dma} "
                f"active_reqs_at_dead={active_reqs_at_dead} active_dma_at_dead={active_dma_at_dead}; "
                f"log={log_path}"
            )
        passed_count += 1
        entry = {
            "run": idx,
            "pass": run_ok,
            "ready_active_dma": ready_active_dma,
            "enodev_iter": enodev_iter,
            "post_quiesce_irqs": post_quiesce_irqs,
            "drained_irqs": drained_irqs,
            "leaked_dma": leaked_dma,
            "active_reqs_at_dead": active_reqs_at_dead,
            "active_dma_at_dead": active_dma_at_dead,
        }
        results.append(entry)
        print(f"[C2] run={idx}/{runs} {json.dumps(entry)}", flush=True)

    report: dict[str, Any] = {
        "schema_version": "uncp-v0.3-c10-surprise-remove-runs",
        "source_git_head": live_git_head(REPO_ROOT),
        "code_tree_sha256": compute_code_tree_sha256(repo_root=REPO_ROOT),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "synchronization": "drm_syncobj_wait_etime_plus_ready_pipe",
        "runs_executed": runs,
        "runs_passed": passed_count,
        "runs": results,
    }
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    resolved_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    """CLI entrypoint for consecutive C2 surprise_remove verification runs."""
    parser = argparse.ArgumentParser(description="Run consecutive C2 surprise_remove QEMU checks")
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument("--timeout-s", type=int, default=240)
    parser.add_argument(
        "--out-report",
        type=Path,
        default=Path("reviews/stage2c-c2/c10_surprise_remove_runs.json"),
    )
    args = parser.parse_args()
    report = run_surprise_remove_series(
        runs=args.runs,
        timeout_s=args.timeout_s,
        out_report=args.out_report,
    )
    print(
        f"[C2] runs_passed={report['runs_passed']}/{report['runs_executed']} "
        f"code_tree_sha256={report['code_tree_sha256']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

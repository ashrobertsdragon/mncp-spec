"""Source tree provenance hashing and dirty-tree freshness checks for Stage 2C reports."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import subprocess


REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_WATCH_REL_PATHS: tuple[str, ...] = (
    "Makefile",
    "pyproject.toml",
    "uv.lock",
    "docker",
    "include",
    "device",
    "runtime",
    "driver/linux",
    "backends/ggml-uncp",
    "conformance",
    "qemu/hw/misc/uncp_pci.c",
    "fuzz/fuzz_bar0_sqe.c",
    "fuzz/fuzz_sgl_dma.c",
    "fuzz/fuzz_graph_kv.c",
    "fuzz/fuzz_rope_scale.c",
    "fuzz/fuzz_drm_ioctl_validate.c",
    "locks/stage2c-inputs.json",
    "sims/configs",
    "sims/common.py",
    "sims/run_gate1_v2.py",
    "sims/sim_economics.py",
    "sims/sim_fabric.py",
    "sims/sim_inference.py",
    "sims/sim_pcb_si.py",
    "sims/sim_pdn.py",
    "sims/sim_thermal.py",
    "scripts",
    "tests",
)
SDK_EXTRA_WATCH_REL_PATHS: tuple[str, ...] = (
    "LICENSE.md",
    "REUSE.toml",
    "LICENSES",
    "uncp-v0.3.md",
    "docs/stage2c-plan.md",
    "docs/traceability-matrix.md",
    "docs/vendor-implementation-guide.md",
    "docs/model-graph-audit.md",
    "docs/stage2c-verification-report.md",
    "sdk/README.md",
    "sdk/verify_sdk.sh",
)
IGNORED_SUFFIXES: tuple[str, ...] = (
    ".pyc",
    ".pyo",
    ".ko",
    ".ko.tmp",
    ".o",
    ".mod",
    ".mod.c",
    ".cmd",
)
IGNORED_NAMES: frozenset[str] = frozenset({"Module.symvers", "modules.order"})


def _is_ignored(path: Path) -> bool:
    """Return True for Python bytecode and kernel build outputs."""
    if "__pycache__" in path.parts or ".pytest_cache" in path.parts:
        return True
    name = path.name
    if name in IGNORED_NAMES:
        return True
    return any(name.endswith(suffix) for suffix in IGNORED_SUFFIXES)


def iter_watched_files(
    repo_root: Path = REPO_ROOT,
    include_sdk_docs: bool = False,
) -> list[Path]:
    """Return sorted existing source files under watched provenance paths."""
    rel_paths = CODE_WATCH_REL_PATHS + (SDK_EXTRA_WATCH_REL_PATHS if include_sdk_docs else ())
    seen: dict[str, Path] = {}
    for rel in rel_paths:
        target = repo_root / rel
        if not target.exists():
            continue
        if target.is_file():
            if not _is_ignored(target):
                seen[target.relative_to(repo_root).as_posix()] = target
        elif target.is_dir():
            for item in target.rglob("*"):
                if item.is_file() and not _is_ignored(item):
                    seen[item.relative_to(repo_root).as_posix()] = item
    return [seen[key] for key in sorted(seen)]


def compute_code_tree_sha256(
    repo_root: Path = REPO_ROOT,
    include_sdk_docs: bool = False,
) -> str:
    """Compute a deterministic SHA-256 digest over all watched source files."""
    outer = hashlib.sha256()
    for path in iter_watched_files(repo_root=repo_root, include_sdk_docs=include_sdk_docs):
        rel = path.relative_to(repo_root).as_posix()
        file_digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                file_digest.update(chunk)
        outer.update(f"{rel}\0{file_digest.hexdigest()}\n".encode("utf-8"))
    return outer.hexdigest()


def max_mtime_utc(
    repo_root: Path = REPO_ROOT,
    include_sdk_docs: bool = False,
) -> datetime:
    """Return the latest UTC modification timestamp among watched source files."""
    files = iter_watched_files(repo_root=repo_root, include_sdk_docs=include_sdk_docs)
    if not files:
        raise RuntimeError("No watched provenance files found")
    latest = max(path.stat().st_mtime for path in files)
    return datetime.fromtimestamp(latest, tz=timezone.utc)


def live_git_head(repo_root: Path = REPO_ROOT) -> str:
    """Return the current git HEAD commit hash."""
    return subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def live_git_parent_head(repo_root: Path = REPO_ROOT) -> str | None:
    """Return git HEAD~1 commit hash when available, else None."""
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", "HEAD~1"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    val = proc.stdout.strip()
    return val if val else None


def is_git_dirty(repo_root: Path = REPO_ROOT) -> bool:
    """Return True when git working tree has tracked or untracked changes."""
    out = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return bool(out.strip())


def _parse_iso_utc(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def assert_qualify_report_fresh(
    report_timestamp_utc: str | None,
    report_git_head: str | None,
    report_code_tree_sha256: str | None = None,
    *,
    include_sdk_docs: bool = False,
    repo_root: Path = REPO_ROOT,
) -> None:
    """Validate report commit, mandatory code-tree digest, and dirty-tree mtime freshness."""
    if not isinstance(report_timestamp_utc, str) or not report_timestamp_utc.strip():
        raise AssertionError("Report missing timestamp_utc")
    report_dt = _parse_iso_utc(report_timestamp_utc)
    if not isinstance(report_code_tree_sha256, str) or not report_code_tree_sha256.strip():
        raise AssertionError("Report missing code_tree_sha256")
    live_tree_sha = compute_code_tree_sha256(
        repo_root=repo_root,
        include_sdk_docs=include_sdk_docs,
    )
    if report_code_tree_sha256 != live_tree_sha:
        raise AssertionError(
            f"Report code_tree_sha256 {report_code_tree_sha256!r} != live {live_tree_sha!r}"
        )
    head = live_git_head(repo_root)
    if is_git_dirty(repo_root):
        if report_git_head != head:
            raise AssertionError(f"Report source_git_head {report_git_head!r} != live HEAD {head!r}")
        newest_src = max_mtime_utc(repo_root=repo_root, include_sdk_docs=include_sdk_docs)
        if report_dt < newest_src:
            raise AssertionError(
                f"Report timestamp {report_dt.isoformat()} predates watched source mtime {newest_src.isoformat()}"
            )
    else:
        parent = live_git_parent_head(repo_root)
        allowed_heads = {head} | ({parent} if parent else set())
        if report_git_head not in allowed_heads:
            raise AssertionError(
                f"Report source_git_head {report_git_head!r} not in allowed heads {sorted(allowed_heads)!r}"
            )

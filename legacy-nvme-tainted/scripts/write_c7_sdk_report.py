"""Generate reviews/stage2c-c7/c7_sdk_report.json with source_git_head and determinism checks."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


REPO_ROOT = Path(__file__).resolve().parents[1]
DIST_TAR = REPO_ROOT / "dist" / "uncp-v0.3-sdk.tar.gz"
MANIFEST_PATH = REPO_ROOT / "sdk" / "MANIFEST.sha256"
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_sdk.sh"
REPORT_PATH = REPO_ROOT / "reviews" / "stage2c-c7" / "c7_sdk_report.json"
FORBIDDEN_SUFFIXES: tuple[str, ...] = (".pyc", ".ko", ".o", ".mod", ".mod.c", ".cmd")
FORBIDDEN_NAMES: frozenset[str] = frozenset({"Module.symvers", "modules.order"})


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_report(out_report: Path = REPORT_PATH) -> dict[str, object]:
    """Verify SDK reproducibility under perturbed envs and clean-room unpack, then write JSON report."""
    tar_sha = _sha256_file(DIST_TAR)
    tar_size = DIST_TAR.stat().st_size
    manifest_sha = _sha256_file(MANIFEST_PATH)
    manifest_entries = sum(
        1 for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if line.strip()
    )
    source_git_head = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.source_provenance import compute_code_tree_sha256

    code_tree_sha256 = compute_code_tree_sha256(repo_root=REPO_ROOT, include_sdk_docs=True)
    forbidden_substrs = (str(REPO_ROOT), "projects/research/aipliance", "/home/", "/Users/")

    with tempfile.TemporaryDirectory(prefix="uncp_c7_rep_", dir="/tmp") as td:
        tar1 = Path(td) / "b1.tar.gz"
        tar2 = Path(td) / "b2.tar.gz"
        env1 = os.environ.copy()
        env1.update({"TZ": "UTC", "LC_ALL": "C"})
        env2 = os.environ.copy()
        env2.update({"TZ": "America/New_York", "LC_ALL": "en_US.UTF-8", "TMPDIR": td})
        subprocess.run([str(BUILD_SCRIPT), str(tar1)], env=env1, check=True, capture_output=True, text=True)
        subprocess.run([str(BUILD_SCRIPT), str(tar2)], env=env2, check=True, capture_output=True, text=True)
        b1_sha = _sha256_file(tar1)
        b2_sha = _sha256_file(tar2)
        if not (b1_sha == b2_sha == tar_sha):
            raise RuntimeError(f"Non-deterministic SDK build: {b1_sha} {b2_sha} {tar_sha}")

        zero_path_refs = True
        all_uid_gid_zero = True
        no_build_artifacts = True
        with tarfile.open(DIST_TAR, "r:gz") as tf:
            members = tf.getmembers()
            member_count = len(members)
            for info in members:
                if info.uid != 0 or info.gid != 0:
                    all_uid_gid_zero = False
                base = Path(info.name).name
                if (
                    base in FORBIDDEN_NAMES
                    or "__pycache__" in info.name
                    or any(info.name.endswith(suf) for suf in FORBIDDEN_SUFFIXES)
                ):
                    no_build_artifacts = False
                if info.isfile():
                    extracted = tf.extractfile(info)
                    if extracted is None:
                        raise RuntimeError(f"Failed extracting {info.name}")
                    txt = extracted.read().decode("utf-8", errors="ignore")
                    if any(bad in txt for bad in forbidden_substrs):
                        zero_path_refs = False

        if not (zero_path_refs and all_uid_gid_zero and no_build_artifacts):
            raise RuntimeError(
                f"SDK hygiene failed: zero_path_refs={zero_path_refs} "
                f"all_uid_gid_zero={all_uid_gid_zero} no_build_artifacts={no_build_artifacts}"
            )

        extract_dir = Path(td) / "unpack"
        extract_dir.mkdir()
        with tarfile.open(DIST_TAR, "r:gz") as tf:
            tf.extractall(path=extract_dir, filter="data")
        proc = subprocess.run(
            ["./sdk/verify_sdk.sh"],
            cwd=extract_dir / "uncp-v0.3-sdk",
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if "UNCP_V03_SDK_VERIFY_PASS" not in proc.stdout:
            raise RuntimeError(f"verify_sdk.sh did not print pass marker: {proc.stdout}\n{proc.stderr}")

    report: dict[str, object] = {
        "schema_version": "uncp-v0.3-c7-vendor-sdk",
        "overall_pass": True,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "source_git_head": source_git_head,
        "code_tree_sha256": code_tree_sha256,
        "tarball": "dist/uncp-v0.3-sdk.tar.gz",
        "sha256": tar_sha,
        "size_bytes": tar_size,
        "member_count": member_count,
        "manifest_entries": manifest_entries,
        "manifest_sha256": manifest_sha,
        "determinism_verified": True,
        "build1_sha256": b1_sha,
        "build2_sha256": b2_sha,
        "clean_room_tmp_verified": True,
        "verify_sdk_stdout": ["UNCP_V03_SDK_VERIFY_PASS"],
        "zero_repo_path_refs": zero_path_refs,
        "all_uid_gid_zero": all_uid_gid_zero,
        "no_build_artifacts": no_build_artifacts,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    """CLI entrypoint generating c7_sdk_report.json."""
    report = generate_report()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

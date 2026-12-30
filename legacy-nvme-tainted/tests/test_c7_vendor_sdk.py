"""Stage 2C C7 verification for reproducible UNCP v0.3 Vendor SDK and clean-room unpack."""

from __future__ import annotations

import gzip
import hashlib
import io
import os
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import tempfile


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_sdk.sh"
DIST_TAR = REPO_ROOT / "dist" / "uncp-v0.3-sdk.tar.gz"
MANIFEST_PATH = REPO_ROOT / "sdk" / "MANIFEST.sha256"
REQUIRED_MEMBERS: tuple[str, ...] = (
    "uncp-v0.3-sdk/Makefile",
    "uncp-v0.3-sdk/LICENSE.md",
    "uncp-v0.3-sdk/REUSE.toml",
    "uncp-v0.3-sdk/LICENSES/Community-Spec-1.0.md",
    "uncp-v0.3-sdk/uncp-v0.3.md",
    "uncp-v0.3-sdk/include/uncp_abi.h",
    "uncp-v0.3-sdk/include/uapi/drm/uncp_drm.h",
    "uncp-v0.3-sdk/include/uncp_ioctl_validate.h",
    "uncp-v0.3-sdk/locks/stage2c-inputs.json",
    "uncp-v0.3-sdk/device/uncp_pci_dev.c",
    "uncp-v0.3-sdk/runtime/libuncp.c",
    "uncp-v0.3-sdk/driver/linux/uncp_accel.c",
    "uncp-v0.3-sdk/qemu/hw/misc/uncp_pci.c",
    "uncp-v0.3-sdk/backends/ggml-uncp/ggml-uncp.cpp",
    "uncp-v0.3-sdk/conformance/numerical_oracles.py",
    "uncp-v0.3-sdk/fuzz/fuzz_bar0_sqe.c",
    "uncp-v0.3-sdk/fuzz/fuzz_sgl_dma.c",
    "uncp-v0.3-sdk/fuzz/fuzz_graph_kv.c",
    "uncp-v0.3-sdk/fuzz/fuzz_rope_scale.c",
    "uncp-v0.3-sdk/fuzz/fuzz_drm_ioctl_validate.c",
    "uncp-v0.3-sdk/sdk/README.md",
    "uncp-v0.3-sdk/sdk/verify_sdk.sh",
    "uncp-v0.3-sdk/sdk/MANIFEST.sha256",
)
FORBIDDEN_SUFFIXES: tuple[str, ...] = (".pyc", ".ko", ".o", ".mod", ".mod.c", ".cmd")
FORBIDDEN_NAMES: frozenset[str] = frozenset({"Module.symvers", "modules.order"})
FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    str(REPO_ROOT),
    "projects/research/aipliance",
    "/home/",
    "/Users/",
)
EXPECTED_MTIME = 1700000000


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_manifest(manifest_text: str) -> set[str]:
    """Extract normalized relative paths from sdk/MANIFEST.sha256."""
    entries: set[str] = set()
    for raw_line in manifest_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        assert len(parts) == 2
        digest, rel = parts
        assert len(digest) == 64
        entries.add(rel.removeprefix("./"))
    return entries


def test_c7_sdk_deterministic_and_complete() -> None:
    """Verify read-only reproducibility under perturbed env, metadata hygiene, and bijection."""
    assert DIST_TAR.is_file(), "Missing dist/uncp-v0.3-sdk.tar.gz; run scripts/build_sdk.sh first"
    assert MANIFEST_PATH.is_file(), "Missing sdk/MANIFEST.sha256; run scripts/build_sdk.sh first"

    dist_sha_before = _sha256_file(DIST_TAR)
    manifest_sha_before = _sha256_file(MANIFEST_PATH)

    with tempfile.TemporaryDirectory(prefix="uncp_c7_det_", dir="/tmp") as td:
        tar_a = Path(td) / "a.tar.gz"
        tar_b = Path(td) / "b.tar.gz"
        env_a = os.environ.copy()
        env_b = os.environ.copy()
        env_a["TZ"] = "UTC"
        env_a["LC_ALL"] = "C"
        env_b["TZ"] = "America/New_York"
        env_b["LC_ALL"] = "en_US.UTF-8"
        env_b["TMPDIR"] = td

        subprocess.run([str(BUILD_SCRIPT), str(tar_a)], env=env_a, check=True, capture_output=True, text=True)
        subprocess.run([str(BUILD_SCRIPT), str(tar_b)], env=env_b, check=True, capture_output=True, text=True)
        sha_a = _sha256_file(tar_a)
        sha_b = _sha256_file(tar_b)
        assert sha_a == sha_b
        assert dist_sha_before == sha_a

        raw_gz = tar_a.read_bytes()
        assert raw_gz[:2] == b"\x1f\x8b"
        gz_flags = raw_gz[3]
        gz_mtime = struct.unpack_from("<I", raw_gz, 4)[0]
        assert (gz_flags & 0x08) == 0
        assert gz_mtime == 0

        with gzip.GzipFile(fileobj=io.BytesIO(raw_gz)) as gz:
            assert gz.name == ""

        with tarfile.open(tar_a, "r:gz") as tf:
            members = tf.getmembers()
            names = {info.name for info in members}
            for req in REQUIRED_MEMBERS:
                assert req in names, f"Missing SDK member: {req}"

            tar_files: set[str] = set()
            manifest_entries: set[str] = set()
            for info in members:
                assert not info.issym() and not info.islnk(), f"Forbidden link in SDK: {info.name}"
                assert info.uid == 0 and info.gid == 0
                assert info.uname == "" and info.gname == ""
                assert info.mtime == EXPECTED_MTIME
                assert "__pycache__" not in info.name
                base = Path(info.name).name
                assert base not in FORBIDDEN_NAMES
                for suf in FORBIDDEN_SUFFIXES:
                    assert not info.name.endswith(suf), f"Forbidden artifact in SDK: {info.name}"
                if info.isdir():
                    assert info.mode == 0o755, f"Bad dir mode on {info.name}: {oct(info.mode)}"
                elif info.isfile():
                    expected_mode = 0o755 if info.name == "uncp-v0.3-sdk/sdk/verify_sdk.sh" else 0o644
                    assert info.mode == expected_mode, f"Bad file mode on {info.name}: {oct(info.mode)}"
                    rel = info.name.removeprefix("uncp-v0.3-sdk/")
                    extracted = tf.extractfile(info)
                    assert extracted is not None
                    payload = extracted.read()
                    if rel == "sdk/MANIFEST.sha256":
                        manifest_entries = _parse_manifest(payload.decode("utf-8"))
                    else:
                        tar_files.add(rel)
                    text = payload.decode("utf-8", errors="ignore")
                    for bad in FORBIDDEN_SUBSTRINGS:
                        assert bad not in text, f"Forbidden path '{bad}' leaked into {info.name}"

            assert tar_files == manifest_entries, (
                f"Manifest mismatch: extra={sorted(tar_files - manifest_entries)} "
                f"missing={sorted(manifest_entries - tar_files)}"
            )

    assert _sha256_file(DIST_TAR) == dist_sha_before
    assert _sha256_file(MANIFEST_PATH) == manifest_sha_before
    if os.environ.get("UNCP_RELEASE_QUALIFY_VERIFY") == "1":
        import json

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.source_provenance import assert_qualify_report_fresh

        report_path = REPO_ROOT / "reviews" / "stage2c-c7" / "c7_sdk_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert_qualify_report_fresh(
            report.get("timestamp_utc"),
            report.get("source_git_head"),
            report.get("code_tree_sha256"),
            include_sdk_docs=True,
            repo_root=REPO_ROOT,
        )
        assert report.get("sha256") == dist_sha_before
        assert report.get("manifest_sha256") == manifest_sha_before


def test_c7_sdk_clean_room_verify_in_tmp() -> None:
    """Unpack dist/uncp-v0.3-sdk.tar.gz into isolated /tmp and run positive + negative verify checks."""
    assert DIST_TAR.is_file()
    with tempfile.TemporaryDirectory(prefix="uncp_c7_clean_", dir="/tmp") as td:
        with tarfile.open(DIST_TAR, "r:gz") as tf:
            tf.extractall(path=td, filter="data")
        sdk_root = Path(td) / "uncp-v0.3-sdk"
        proc = subprocess.run(
            ["./sdk/verify_sdk.sh"],
            cwd=sdk_root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"verify_sdk.sh failed:\n{proc.stdout}\n{proc.stderr}"
        assert "UNCP_V03_SDK_VERIFY_PASS" in proc.stdout

        extra = sdk_root / "unlisted_extra.txt"
        extra.write_text("rogue\n", encoding="utf-8")
        proc_extra = subprocess.run(
            ["./sdk/verify_sdk.sh"],
            cwd=sdk_root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc_extra.returncode != 0
        extra.unlink()

        target = sdk_root / "include" / "uncp_abi.h"
        orig = target.read_bytes()
        target.write_bytes(orig + b"\n")
        proc_tamper = subprocess.run(
            ["./sdk/verify_sdk.sh"],
            cwd=sdk_root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc_tamper.returncode != 0
        target.write_bytes(orig)

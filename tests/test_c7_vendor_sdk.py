"""Stage 2C C7 verification for reproducible UNCP v0.3 Vendor SDK and clean-room unpack."""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import tarfile
import tempfile


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_sdk.sh"
DIST_TAR = REPO_ROOT / "dist" / "uncp-v0.3-sdk.tar.gz"
REQUIRED_MEMBERS: tuple[str, ...] = (
    "uncp-v0.3-sdk/Makefile",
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
    "uncp-v0.3-sdk/fuzz/fuzz_drm_ioctl_validate.c",
    "uncp-v0.3-sdk/sdk/README.md",
    "uncp-v0.3-sdk/sdk/verify_sdk.sh",
    "uncp-v0.3-sdk/sdk/MANIFEST.sha256",
)


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_c7_sdk_deterministic_and_complete() -> None:
    """Verify two independent SDK builds yield bit-identical tarballs with all required entries."""
    with tempfile.TemporaryDirectory(prefix="uncp_c7_det_", dir="/tmp") as td:
        tar_a = Path(td) / "a.tar.gz"
        tar_b = Path(td) / "b.tar.gz"
        subprocess.run([str(BUILD_SCRIPT), str(tar_a)], check=True, capture_output=True, text=True)
        subprocess.run([str(BUILD_SCRIPT), str(tar_b)], check=True, capture_output=True, text=True)
        sha_a = _sha256_file(tar_a)
        sha_b = _sha256_file(tar_b)
        assert sha_a == sha_b

        with tarfile.open(tar_a, "r:gz") as tf:
            names = set(tf.getnames())
            for req in REQUIRED_MEMBERS:
                assert req in names, f"Missing SDK member: {req}"
            for name in names:
                assert "__pycache__" not in name
                assert not name.endswith(".pyc")
                assert not name.endswith(".ko")
                assert not name.endswith(".o")
            for info in tf.getmembers():
                assert info.uid == 0
                assert info.gid == 0

    subprocess.run([str(BUILD_SCRIPT), str(DIST_TAR)], check=True, capture_output=True, text=True)
    assert DIST_TAR.is_file()
    assert _sha256_file(DIST_TAR) == sha_a


def test_c7_sdk_clean_room_verify_in_tmp() -> None:
    """Unpack dist/uncp-v0.3-sdk.tar.gz into isolated /tmp and run sdk/verify_sdk.sh."""
    if not DIST_TAR.is_file():
        subprocess.run([str(BUILD_SCRIPT), str(DIST_TAR)], check=True, capture_output=True, text=True)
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
        assert str(REPO_ROOT) not in (sdk_root / "sdk" / "MANIFEST.sha256").read_text(encoding="utf-8")
        assert str(REPO_ROOT) not in (sdk_root / "sdk" / "verify_sdk.sh").read_text(encoding="utf-8")

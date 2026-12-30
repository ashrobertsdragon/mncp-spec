"""Work Package C1 tests: Dockerized QEMU 8.2 + Linux 6.8 guest enumeration, IOMMU, and hot-unplug."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import pytest

from scripts.vm.run_qemu_c1 import REPO_ROOT, run_scenario

_BAD_KERNEL_MARKERS: tuple[str, ...] = (
    "Oops:",
    "BUG:",
    "Call Trace:",
    "WARNING:",
    "Kernel panic",
)


def _archive_log(name: str, content: str) -> None:
    """Archive failed QEMU serial logs under reviews/stage2c-c1/logs/ without overwriting."""
    log_dir = REPO_ROOT / "reviews" / "stage2c-c1" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    uid = uuid.uuid4().hex[:8]
    (log_dir / f"{name}-{ts}-{uid}.log").write_text(content, encoding="utf-8")


def _assert_clean_scenario(scenario: str) -> str:
    """Run one QEMU scenario inside Docker and assert SCENARIO_PASS with zero kernel faults."""
    proc = run_scenario(scenario, timeout_s=180)
    combined = f"{proc.stdout}\n{proc.stderr}"
    if proc.returncode != 0 or "SCENARIO_PASS" not in proc.stdout:
        _archive_log(scenario, combined)
        raise AssertionError(f"QEMU scenario {scenario} failed (rc={proc.returncode}):\n{combined[-3000:]}")
    for marker in _BAD_KERNEL_MARKERS:
        if marker in proc.stdout:
            _archive_log(scenario, combined)
            raise AssertionError(f"Kernel fault marker '{marker}' found in {scenario}")
    return proc.stdout


def test_c1_lockfile_pins_present() -> None:
    """Verify locks/stage2c-inputs.json pins Docker base digest, image IDs, QEMU, Linux, and BusyBox."""
    import subprocess

    lock_path = REPO_ROOT / "locks" / "stage2c-inputs.json"
    assert lock_path.is_file()
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    assert "@sha256:" in data["docker_base_ubuntu_24_04"]
    assert len(data["qemu"]["sha256"]) == 64
    assert len(data["linux_kernel"]["sha256"]) == 64
    assert data["busybox_static"]["version"] not in ("", "pending-image-build")
    for key in ("qemu_runtime_image", "ggml_runtime_image", "security_runtime_image"):
        entry = data[key]
        proc = subprocess.run(
            ["docker", "image", "inspect", entry["tag"], "--format", "{{.Id}}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        assert proc.stdout.strip() == entry["id"], f"{key} ID mismatch for {entry['tag']}"


@pytest.mark.parametrize(
    "scenario",
    [
        "iommu_hotplug_del",
        "no_iommu_reject",
        "v02_peer_reject",
        "native_pci_enum",
    ],
)
def test_c1_qemu_linux68_scenarios(scenario: str) -> None:
    """Verify QEMU 8.2 Class 0x1200 enumeration, VSEC v0.3, IOMMU gate, and QMP device_del."""
    out = _assert_clean_scenario(scenario)
    assert "GUEST_BOOT_OK" in out
    assert "PCI_FOUND" in out
    assert "class=0x120000" in out
    assert "vid=0x1d0f did=0x0200" in out
    assert "cap=0001000b" in out
    assert "magic=50434e55" in out
    assert "MODULE_LOADED=yes" in out
    assert "SCENARIO_PASS" in out
    if scenario == "iommu_hotplug_del":
        assert "hdr=0183554e" in out
        assert "ver=00000300" in out
        assert "DRIVER_BOUND=yes" in out
        assert "ACCEL0_PRESENT" in out
        assert "ACCEL0_REMOVED" in out
        assert 'QMP_DEVICE_DEL_RESP={"return": {}}' in out
    elif scenario == "no_iommu_reject":
        assert "hdr=0183554e" in out
        assert "ver=00000300" in out
        assert "DRIVER_BOUND=no" in out
        assert "Rejecting hot-plug/tunneled UNCP device without active translating IOMMU domain" in out
        assert "failed with error -1" in out
    elif scenario == "v02_peer_reject":
        assert "hdr=0182554e" in out
        assert "ver=00000200" in out
        assert "DRIVER_BOUND=no" in out
    elif scenario == "native_pci_enum":
        assert "hdr=0183554e" in out
        assert "ver=00000300" in out
        assert "DRIVER_BOUND=yes" in out
        assert "ACCEL0_PRESENT" in out

"""Dockerized QEMU 8.2 + Linux 6.8 runner for Work Package C2 driver verification."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE = "aipliance-uncp-qemu:c1"

_SCENARIO_CONFIG: dict[str, dict[str, object]] = {
    "driver_suite": {
        "qemu_args": [
            "-device", "intel-iommu,intremap=on,caching-mode=on",
            "-device", "pcie-root-port,id=rp0,slot=1,chassis=1",
            "-device", "uncp-pci,id=uncp0,bus=rp0,ram-bytes=67108864",
        ],
        "mode": "driver_suite",
        "qmp_del_on": None,
        "expect_bound": True,
    },
    "sgl_chunk_native": {
        "qemu_args": [
            "-device", "uncp-pci,id=uncp0,ram-bytes=67108864",
        ],
        "mode": "sgl_chunk_native",
        "qmp_del_on": None,
        "expect_bound": True,
    },
    "sigkill_stress": {
        "qemu_args": [
            "-device", "intel-iommu,intremap=on,caching-mode=on",
            "-device", "pcie-root-port,id=rp0,slot=1,chassis=1",
            "-device", "uncp-pci,id=uncp0,bus=rp0,ram-bytes=67108864",
        ],
        "mode": "sigkill_stress",
        "qmp_del_on": None,
        "expect_bound": True,
    },
    "surprise_remove": {
        "qemu_args": [
            "-device", "intel-iommu,intremap=on,caching-mode=on",
            "-device", "pcie-root-port,id=rp0,slot=1,chassis=1",
            "-device", "uncp-pci,id=uncp0,bus=rp0,ram-bytes=67108864",
        ],
        "mode": "surprise_remove",
        "qmp_del_on": "READY_FOR_SURPRISE_DEL",
        "expect_bound": True,
    },
    "v02_peer_reject": {
        "qemu_args": [
            "-device", "intel-iommu,intremap=on,caching-mode=on",
            "-device", "pcie-root-port,id=rp0,slot=1,chassis=1",
            "-device", "uncp-pci,id=uncp0,bus=rp0,vsec-version=0x00000200",
        ],
        "mode": None,
        "qmp_del_on": None,
        "expect_bound": False,
        "append": "console=ttyS0 panic=1 oops=panic loglevel=7",
    },
    "iommu_pt_reject": {
        "qemu_args": [
            "-device", "intel-iommu,intremap=on,caching-mode=on",
            "-device", "pcie-root-port,id=rp0,slot=1,chassis=1",
            "-device", "uncp-pci,id=uncp0,bus=rp0,ram-bytes=67108864",
        ],
        "mode": None,
        "qmp_del_on": None,
        "expect_bound": False,
        "append": "console=ttyS0 panic=1 oops=panic loglevel=7 iommu=pt",
    },
}


def _guest_init_script(scenario: str) -> str:
    """Return BusyBox /init script for the requested C2 verification scenario."""
    cfg = _SCENARIO_CONFIG[scenario]
    mode = cfg["mode"]
    expect_bound = bool(cfg["expect_bound"])
    lines = [
        "#!/bin/sh",
        "mount -t proc proc /proc",
        "mount -t sysfs sysfs /sys",
        "mount -t devtmpfs devtmpfs /dev",
        "echo 'GUEST_BOOT_OK'",
        "insmod /uncp_accel.ko",
        "INSMOD_RC=$?",
        "if [ \"$INSMOD_RC\" -ne 0 ]; then",
        "  echo \"SCENARIO_FAIL: insmod rc=$INSMOD_RC\"",
        "  poweroff -f",
        "fi",
        "echo 'MODULE_LOADED=yes'",
        "sleep 1",
        "FOUND=''",
        "for d in /sys/bus/pci/devices/*; do",
        "  if [ -f \"$d/class\" ] && [ \"$(cat \"$d/class\")\" = \"0x120000\" ]; then",
        "    FOUND=\"$d\"",
        "    break",
        "  fi",
        "done",
        "if [ -z \"$FOUND\" ]; then",
        "  echo 'SCENARIO_FAIL: no class 0x120000 device'",
        "  poweroff -f",
        "fi",
        "if [ -L \"$FOUND/driver\" ]; then",
        "  echo 'DRIVER_BOUND=yes'",
        "else",
        "  echo 'DRIVER_BOUND=no'",
        "fi",
    ]
    if not expect_bound:
        lines.extend([
            "if [ -L \"$FOUND/driver\" ]; then",
            f"  echo 'SCENARIO_FAIL: {scenario} device unexpectedly bound'",
            "  poweroff -f",
            "fi",
            "echo 'SCENARIO_PASS'",
            "poweroff -f",
        ])
    else:
        lines.extend([
            "if [ ! -e /dev/accel/accel0 ]; then",
            "  echo 'SCENARIO_FAIL: /dev/accel/accel0 missing'",
            "  poweroff -f",
            "fi",
            "echo 'ACCEL0_PRESENT'",
            f"/test_uncp_driver {mode}",
            "TEST_RC=$?",
            "echo \"TEST_RC=$TEST_RC\"",
            "if [ \"$TEST_RC\" -ne 0 ]; then",
            "  echo \"SCENARIO_FAIL: test_uncp_driver rc=$TEST_RC\"",
            "  poweroff -f",
            "fi",
            "echo 'IRQS_END'",
            "grep -i uncp /proc/interrupts || true",
            "echo 'SCENARIO_PASS'",
            "poweroff -f",
        ])
    return "\n".join(lines) + "\n"


def _build_in_container_script(scenario: str, timeout_s: int) -> str:
    """Return Python script executed inside Docker to compile module + guest test and boot QEMU."""
    cfg = _SCENARIO_CONFIG[scenario]
    qemu_args = list(cfg["qemu_args"])
    qmp_del_on = cfg["qmp_del_on"]
    append_args = str(cfg.get("append", "console=ttyS0 panic=1 oops=panic loglevel=7"))
    init_script = _guest_init_script(scenario)
    return f"""
import json, os, select, shutil, socket, subprocess, tempfile, time

work = tempfile.mkdtemp(prefix='uncp_c2_')
try:
    shutil.copytree('/workspace/include', os.path.join(work, 'include'))
    shutil.copytree('/workspace/driver', os.path.join(work, 'driver'))
    subprocess.run(
        ['make', '-C', '/opt/linux-build', f'M={{work}}/driver/linux', 'modules'],
        check=True,
    )
    bin_path = os.path.join(work, 'test_uncp_driver')
    subprocess.run(
        [
            'gcc', '-std=c11', '-O2', '-static',
            '-Wall', '-Wextra', '-Werror',
            f'-I{{work}}/include',
            f'-I{{work}}/include/uapi',
            '/workspace/tests/guest/test_uncp_driver.c',
            '-o', bin_path,
        ],
        check=True,
    )
    root = os.path.join(work, 'rootfs')
    for d in ('bin', 'sbin', 'proc', 'sys', 'dev'):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    shutil.copy('/bin/busybox', os.path.join(root, 'bin/busybox'))
    for applet in ('sh', 'mount', 'cat', 'sleep', 'grep', 'poweroff', 'insmod', 'rmmod', 'ls'):
        dst = os.path.join(root, 'bin', applet)
        if not os.path.exists(dst):
            os.symlink('busybox', dst)
    shutil.copy(os.path.join(work, 'driver/linux/uncp_accel.ko'), os.path.join(root, 'uncp_accel.ko'))
    shutil.copy(bin_path, os.path.join(root, 'test_uncp_driver'))
    os.chmod(os.path.join(root, 'test_uncp_driver'), 0o755)
    init_path = os.path.join(root, 'init')
    with open(init_path, 'w') as f:
        f.write({init_script!r})
    os.chmod(init_path, 0o755)

    initrd_path = os.path.join(work, 'initrd.cpio.gz')
    with open(initrd_path, 'wb') as out_f:
        find_p = subprocess.Popen(['find', '.', '-print0'], cwd=root, stdout=subprocess.PIPE)
        cpio_p = subprocess.Popen(['cpio', '--null', '-ov', '--format=newc'], cwd=root, stdin=find_p.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        gzip_p = subprocess.Popen(['gzip', '-9'], stdin=cpio_p.stdout, stdout=out_f)
        find_p.stdout.close()
        cpio_p.stdout.close()
        rc_gzip = gzip_p.wait()
        rc_cpio = cpio_p.wait()
        rc_find = find_p.wait()
        if rc_find != 0 or rc_cpio != 0 or rc_gzip != 0:
            raise RuntimeError(f'initrd pack failed: find={{rc_find}} cpio={{rc_cpio}} gzip={{rc_gzip}}')

    qmp_sock = os.path.join(work, 'qmp.sock')
    cmd = [
        '/usr/local/bin/qemu-system-x86_64',
        '-machine', 'q35,kernel-irqchip=split',
        '-cpu', 'qemu64',
        '-smp', '2',
        '-m', '1024',
        '-nographic',
        '-no-reboot',
        '-kernel', '/opt/bzImage',
        '-initrd', initrd_path,
        '-append', {append_args!r},
        '-qmp', f'unix:{{qmp_sock}},server,nowait',
    ] + {qemu_args!r}

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    buf = bytearray()
    del_sent = False
    trigger = {qmp_del_on!r}
    deadline = time.monotonic() + {timeout_s}
    try:
        while time.monotonic() < deadline:
            rlist, _, _ = select.select([proc.stdout], [], [], 0.2)
            if rlist:
                chunk = os.read(proc.stdout.fileno(), 4096)
                if not chunk:
                    break
                buf.extend(chunk)
            elif proc.poll() is not None:
                break
            if trigger and not del_sent and trigger.encode() in buf:
                if os.path.exists(qmp_sock):
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.settimeout(10)
                    s.connect(qmp_sock)
                    s.recv(4096)
                    s.sendall(b'{{\"execute\":\"qmp_capabilities\"}}\\n')
                    caps_raw = s.recv(4096).decode('utf-8', errors='replace')
                    caps_ok = False
                    for ln in caps_raw.splitlines():
                        ln = ln.strip()
                        if not ln:
                            continue
                        obj = json.loads(ln)
                        if 'return' in obj:
                            caps_ok = True
                            break
                    if not caps_ok:
                        raise RuntimeError(f'qmp_capabilities failed: {{caps_raw}}')
                    s.sendall(b'{{\"execute\":\"device_del\",\"arguments\":{{\"id\":\"uncp0\"}}}}\\n')
                    del_raw = s.recv(4096).decode('utf-8', errors='replace')
                    del_resp = None
                    for ln in del_raw.splitlines():
                        ln = ln.strip()
                        if not ln:
                            continue
                        obj = json.loads(ln)
                        if 'return' in obj or 'error' in obj:
                            del_resp = obj
                            break
                    if del_resp is None or 'error' in del_resp or 'return' not in del_resp:
                        raise RuntimeError(f'device_del failed: {{del_raw}}')
                    print(f'QMP_DEVICE_DEL_RESP={{json.dumps(del_resp)}}')
                    s.close()
                    del_sent = True
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    out = buf.decode('utf-8', errors='replace')
    print(out)
    if 'SCENARIO_PASS' not in out:
        raise SystemExit(1)
finally:
    shutil.rmtree(work, ignore_errors=True)
"""


def run_scenario(scenario: str, image: str = DEFAULT_IMAGE, timeout_s: int = 240) -> subprocess.CompletedProcess[str]:
    """Run one C2 QEMU Linux 6.8 scenario inside Docker with 2 CPU / 4 GiB limits."""
    inner = _build_in_container_script(scenario, timeout_s)
    cmd = [
        "docker", "run", "--rm",
        "--memory=4g", "--cpus=2",
        "-v", f"{REPO_ROOT}:/workspace:ro",
        image,
        "python3", "-c", inner,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 90)


def main() -> int:
    """CLI entrypoint for running a single C2 QEMU driver scenario."""
    parser = argparse.ArgumentParser(description="Run C2 Linux 6.8 UNCP driver QEMU scenarios.")
    parser.add_argument("scenario", choices=sorted(_SCENARIO_CONFIG.keys()))
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    proc = run_scenario(args.scenario, image=args.image, timeout_s=args.timeout)
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

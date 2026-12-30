"""Dockerized QEMU 8.2 + Linux 6.8 runner executing C3 libuncp parity over /dev/accel/accel0."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE = "aipliance-uncp-qemu:c1"


def _build_in_container_script(timeout_s: int) -> str:
    """Return Python script executed inside Docker to build kmod + test_c3_parity and boot QEMU."""
    init_script = "\n".join([
        "#!/bin/sh",
        "mount -t proc proc /proc",
        "mount -t sysfs sysfs /sys",
        "mount -t devtmpfs devtmpfs /dev",
        "echo 'GUEST_BOOT_OK'",
        "insmod /uncp_accel.ko || { echo 'SCENARIO_FAIL: insmod failed'; poweroff -f; }",
        "sleep 1",
        "if [ ! -e /dev/accel/accel0 ]; then",
        "  echo 'SCENARIO_FAIL: /dev/accel/accel0 missing'",
        "  poweroff -f",
        "fi",
        "/test_c3_parity drm:///dev/accel/accel0",
        "TEST_RC=$?",
        "echo \"TEST_RC=$TEST_RC\"",
        "if [ \"$TEST_RC\" -ne 0 ]; then",
        "  echo \"SCENARIO_FAIL: test_c3_parity rc=$TEST_RC\"",
        "  poweroff -f",
        "fi",
        "BARE_OUT=$(UNCP_STAGING_POOL_BYTES=1048576 /test_c3_parity /dev/accel/accel0)",
        "BARE_RC=$?",
        "printf '%s\\n' \"$BARE_OUT\" | sed 's/^C3_PARITY_JSON=/C3_PARITY_BARE_JSON=/'",
        "echo \"BARE_RC=$BARE_RC\"",
        "if [ \"$BARE_RC\" -ne 0 ]; then",
        "  echo \"SCENARIO_FAIL: bare test_c3_parity rc=$BARE_RC\"",
        "  poweroff -f",
        "fi",
        "echo 'SCENARIO_PASS'",
        "poweroff -f",
    ]) + "\n"

    return f"""
import os, select, shutil, subprocess, tempfile, time

work = tempfile.mkdtemp(prefix='uncp_c3_')
try:
    shutil.copytree('/workspace/include', os.path.join(work, 'include'))
    shutil.copytree('/workspace/driver', os.path.join(work, 'driver'))
    subprocess.run(
        ['make', '-C', '/opt/linux-build', f'M={{work}}/driver/linux', 'modules'],
        check=True,
    )
    bin_path = os.path.join(work, 'test_c3_parity')
    subprocess.run(
        [
            'gcc', '-std=c11', '-O2', '-static',
            '-Wall', '-Wextra', '-Werror',
            f'-I{{work}}/include',
            f'-I{{work}}/include/uapi',
            '-I/workspace/device',
            '-I/workspace/runtime',
            '/workspace/runtime/libuncp.c',
            '/workspace/runtime/uncp_transport_ipc.c',
            '/workspace/runtime/uncp_transport_drm.c',
            '/workspace/tests/guest/test_c3_parity.c',
            '-o', bin_path, '-lm', '-pthread',
        ],
        check=True,
    )
    root = os.path.join(work, 'rootfs')
    for d in ('bin', 'sbin', 'proc', 'sys', 'dev'):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    shutil.copy('/bin/busybox', os.path.join(root, 'bin/busybox'))
    for applet in ('sh', 'mount', 'cat', 'sleep', 'poweroff', 'insmod'):
        dst = os.path.join(root, 'bin', applet)
        if not os.path.exists(dst):
            os.symlink('busybox', dst)
    shutil.copy(os.path.join(work, 'driver/linux/uncp_accel.ko'), os.path.join(root, 'uncp_accel.ko'))
    shutil.copy(bin_path, os.path.join(root, 'test_c3_parity'))
    os.chmod(os.path.join(root, 'test_c3_parity'), 0o755)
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
        '-append', 'console=ttyS0 panic=1 oops=panic loglevel=7',
        '-device', 'intel-iommu,intremap=on,caching-mode=on',
        '-device', 'pcie-root-port,id=rp0,slot=1,chassis=1',
        '-device', 'uncp-pci,id=uncp0,bus=rp0,ram-bytes=67108864',
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    buf = bytearray()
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


def run_drm_parity(image: str = DEFAULT_IMAGE, timeout_s: int = 240) -> subprocess.CompletedProcess[str]:
    """Run C3 libuncp parity suite against /dev/accel/accel0 inside QEMU Linux 6.8."""
    inner = _build_in_container_script(timeout_s)
    cmd = [
        "docker", "run", "--rm",
        "--memory=4g", "--cpus=2",
        "-v", f"{REPO_ROOT}:/workspace:ro",
        image,
        "python3", "-c", inner,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 90)


def main() -> int:
    """CLI entrypoint for running C3 DRM transport parity inside QEMU."""
    proc = run_drm_parity()
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

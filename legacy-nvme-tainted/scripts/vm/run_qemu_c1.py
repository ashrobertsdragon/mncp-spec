"""Dockerized QEMU 8.2 + Linux 6.8 guest integration runner for Work Package C1."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE = "aipliance-uncp-qemu:c1"

_SCENARIO_CMDS: dict[str, list[str]] = {
    "iommu_hotplug_del": [
        "-device", "intel-iommu,intremap=on,caching-mode=on",
        "-device", "pcie-root-port,id=rp0,slot=1,chassis=1",
        "-device", "uncp-pci,id=uncp0,bus=rp0,ram-bytes=67108864",
    ],
    "no_iommu_reject": [
        "-device", "pcie-root-port,id=rp0,slot=1,chassis=1",
        "-device", "uncp-pci,id=uncp0,bus=rp0,tunneled=on",
    ],
    "v02_peer_reject": [
        "-device", "intel-iommu,intremap=on,caching-mode=on",
        "-device", "pcie-root-port,id=rp0,slot=1,chassis=1",
        "-device", "uncp-pci,id=uncp0,bus=rp0,vsec-version=0x00000200",
    ],
    "native_pci_enum": [
        "-device", "uncp-pci,id=uncp0,ram-bytes=67108864",
    ],
}


def _guest_init_script(scenario: str) -> str:
    """Return the BusyBox /init shell script executed inside the Linux 6.8 guest."""
    base = [
        "#!/bin/sh",
        "mount -t proc proc /proc",
        "mount -t sysfs sysfs /sys",
        "mount -t devtmpfs devtmpfs /dev",
        "echo 'GUEST_BOOT_OK'",
        "FOUND=''",
        "for d in /sys/bus/pci/devices/*; do",
        "  if [ -f \"$d/class\" ] && [ \"$(cat \"$d/class\")\" = \"0x120000\" ]; then",
        "    FOUND=\"$d\"",
        "    break",
        "  fi",
        "done",
        "if [ -z \"$FOUND\" ]; then",
        "  echo 'SCENARIO_FAIL: no class 0x120000 device found'",
        "  poweroff -f",
        "fi",
        "CLS=$(cat \"$FOUND/class\")",
        "VID=$(cat \"$FOUND/vendor\")",
        "DID=$(cat \"$FOUND/device\")",
        "echo \"PCI_FOUND path=$FOUND class=$CLS vid=$VID did=$DID\"",
        "if [ \"$VID\" != \"0x1d0f\" ] || [ \"$DID\" != \"0x0200\" ]; then",
        "  echo 'SCENARIO_FAIL: unexpected VID/DID'",
        "  poweroff -f",
        "fi",
        "VSEC_CAP=$(od -An -tx4 -N4 -j256 \"$FOUND/config\" | tr -d ' \\n')",
        "VSEC_HDR=$(od -An -tx4 -N4 -j260 \"$FOUND/config\" | tr -d ' \\n')",
        "VSEC_MAGIC=$(od -An -tx4 -N4 -j264 \"$FOUND/config\" | tr -d ' \\n')",
        "VSEC_VER=$(od -An -tx4 -N4 -j268 \"$FOUND/config\" | tr -d ' \\n')",
        "printf '\\nVSEC cap=%s hdr=%s magic=%s ver=%s\\n' \"$VSEC_CAP\" \"$VSEC_HDR\" \"$VSEC_MAGIC\" \"$VSEC_VER\"",
        "if [ \"$VSEC_MAGIC\" != \"50434e55\" ]; then",
        "  echo 'SCENARIO_FAIL: bad VSEC magic'",
        "  poweroff -f",
        "fi",
        "if ! insmod /uncp_accel.ko; then",
        "  echo 'SCENARIO_FAIL: insmod failed'",
        "  dmesg",
        "  poweroff -f",
        "fi",
        "if [ -d /sys/module/uncp_accel ]; then echo 'MODULE_LOADED=yes'; else echo 'MODULE_LOADED=no'; fi",
        "sleep 1",
        "if [ -e \"$FOUND/driver\" ]; then echo 'DRIVER_BOUND=yes'; else echo 'DRIVER_BOUND=no'; fi",
    ]
    if scenario == "iommu_hotplug_del":
        base += [
            "if [ \"$VSEC_VER\" != \"00000300\" ]; then",
            "  echo 'SCENARIO_FAIL: expected v0.3 VSEC'",
            "  poweroff -f",
            "fi",
            "if [ ! -e /dev/accel/accel0 ]; then",
            "  echo 'SCENARIO_FAIL: /dev/accel/accel0 missing'",
            "  dmesg",
            "  poweroff -f",
            "fi",
            "echo 'ACCEL0_PRESENT'",
            "echo 'GUEST_READY_FOR_DEL'",
            "i=0",
            "while [ -e /dev/accel/accel0 ] && [ $i -lt 30 ]; do",
            "  sleep 1",
            "  i=$((i + 1))",
            "done",
            "if [ -e /dev/accel/accel0 ]; then",
            "  echo 'SCENARIO_FAIL: /dev/accel/accel0 still present after device_del'",
            "  dmesg",
            "  poweroff -f",
            "fi",
            "echo 'ACCEL0_REMOVED'",
            "dmesg",
            "echo 'SCENARIO_PASS'",
            "poweroff -f",
        ]
    elif scenario == "no_iommu_reject":
        base += [
            "if [ -e /dev/accel/accel0 ]; then",
            "  echo 'SCENARIO_FAIL: /dev/accel/accel0 created without IOMMU'",
            "  dmesg",
            "  poweroff -f",
            "fi",
            "dmesg",
            "if ! dmesg | grep -q 'Rejecting hot-plug/tunneled UNCP device without active translating IOMMU domain'; then",
            "  echo 'SCENARIO_FAIL: missing IOMMU rejection message'",
            "  poweroff -f",
            "fi",
            "echo 'SCENARIO_PASS'",
            "poweroff -f",
        ]
    elif scenario == "v02_peer_reject":
        base += [
            "if [ \"$VSEC_VER\" != \"00000200\" ]; then",
            "  echo 'SCENARIO_FAIL: expected v0.2 VSEC in negative test'",
            "  poweroff -f",
            "fi",
            "if [ -e /dev/accel/accel0 ]; then",
            "  echo 'SCENARIO_FAIL: /dev/accel/accel0 created for v0.2 peer'",
            "  dmesg",
            "  poweroff -f",
            "fi",
            "dmesg",
            "echo 'SCENARIO_PASS'",
            "poweroff -f",
        ]
    elif scenario == "native_pci_enum":
        base += [
            "if [ \"$VSEC_VER\" != \"00000300\" ]; then",
            "  echo 'SCENARIO_FAIL: expected v0.3 VSEC'",
            "  poweroff -f",
            "fi",
            "if [ ! -e /dev/accel/accel0 ]; then",
            "  echo 'SCENARIO_FAIL: /dev/accel/accel0 missing'",
            "  dmesg",
            "  poweroff -f",
            "fi",
            "echo 'ACCEL0_PRESENT'",
            "rmmod uncp_accel || { echo 'SCENARIO_FAIL: rmmod failed'; dmesg; poweroff -f; }",
            "if [ -e /dev/accel/accel0 ]; then",
            "  echo 'SCENARIO_FAIL: /dev/accel/accel0 persisted after rmmod'",
            "  poweroff -f",
            "fi",
            "dmesg",
            "echo 'SCENARIO_PASS'",
            "poweroff -f",
        ]
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return "\n".join(base) + "\n"


def _build_in_container_script(scenario: str, timeout_s: int) -> str:
    """Return the Python runner executed inside the aipliance-uncp-qemu:c1 container."""
    qemu_extra = json.dumps(_SCENARIO_CMDS[scenario])
    init_src = json.dumps(_guest_init_script(scenario))
    return f"""
import gzip, io, json, os, select, shutil, socket, subprocess, tempfile, time
from pathlib import Path

scenario = {json.dumps(scenario)}
timeout_s = {timeout_s}
qemu_extra = {qemu_extra}
init_src = {init_src}

with tempfile.TemporaryDirectory() as tmp:
    t = Path(tmp)
    src = Path('/workspace')
    kwork = t / 'kmod'
    shutil.copytree(src / 'driver' / 'linux', kwork)
    shutil.copytree(src / 'include', kwork / 'include')
    (kwork / 'Makefile').write_text(
        'obj-m += uncp_accel.o\\n'
        'ccflags-y := -I$(src)/include -I$(src)/include/uapi -Wall -Wextra -Werror -Wno-unused-parameter\\n',
        encoding='utf-8',
    )
    mk = subprocess.run(
        ['make', '-C', '/opt/linux-build', f'M={{kwork}}', 'modules'],
        capture_output=True, text=True,
    )
    if mk.returncode != 0:
        print('KMOD_BUILD_FAIL')
        print(mk.stdout)
        print(mk.stderr)
        raise SystemExit(2)

    root = t / 'initrd'
    for sub in ('bin', 'sbin', 'proc', 'sys', 'dev', 'dev/accel', 'etc', 'tmp'):
        (root / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2('/bin/busybox', root / 'bin' / 'busybox')
    os.chmod(root / 'bin' / 'busybox', 0o755)
    for applets_dir, names in [
        ('bin', ('sh', 'mount', 'cat', 'sleep', 'grep', 'tr', 'echo')),
        ('sbin', ('insmod', 'rmmod', 'poweroff')),
    ]:
        for name in names:
            os.symlink('/bin/busybox', root / applets_dir / name)
    os.symlink('/bin/busybox', root / 'bin' / 'od')
    shutil.copy2(kwork / 'uncp_accel.ko', root / 'uncp_accel.ko')
    init_path = root / 'init'
    init_path.write_text(init_src, encoding='utf-8')
    os.chmod(init_path, 0o755)

    cpio_path = t / 'initramfs.cpio.gz'
    find_p = subprocess.Popen(['find', '.'], cwd=root, stdout=subprocess.PIPE)
    cpio_p = subprocess.Popen(['cpio', '-o', '-H', 'newc'], cwd=root, stdin=find_p.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    find_p.stdout.close()
    raw_cpio, _ = cpio_p.communicate()
    rc_find = find_p.wait()
    assert rc_find == 0 and cpio_p.returncode == 0
    with gzip.open(cpio_path, 'wb') as gz:
        gz.write(raw_cpio)

    qmp_sock = t / 'qmp.sock'
    cmd = [
        '/usr/local/bin/qemu-system-x86_64',
        '-L', '/usr/local/share/qemu',
        '-M', 'q35,kernel-irqchip=split',
        '-smp', '2',
        '-m', '1024',
        '-nographic',
        '-no-reboot',
        '-kernel', '/opt/bzImage',
        '-initrd', str(cpio_path),
        '-append', 'console=ttyS0 panic=1 oops=panic loglevel=7',
        '-qmp', f'unix:{{qmp_sock}},server=on,wait=off',
        *qemu_extra,
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    buf = bytearray()
    del_sent = False
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                rem = proc.stdout.read()
                if rem:
                    buf.extend(rem)
                break
            rlist, _, _ = select.select([proc.stdout], [], [], 0.25)
            if rlist:
                chunk = os.read(proc.stdout.fileno(), 4096)
                if not chunk:
                    break
                buf.extend(chunk)
                text_now = buf.decode('utf-8', errors='replace')
                if scenario == 'iommu_hotplug_del' and not del_sent and 'GUEST_READY_FOR_DEL' in text_now:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.settimeout(5.0)
                    s.connect(str(qmp_sock))
                    s.recv(4096)
                    s.sendall(json.dumps({{'execute': 'qmp_capabilities'}}).encode() + b'\\n')
                    cap_resp = json.loads(s.recv(4096).decode('utf-8', errors='replace').strip().splitlines()[0])
                    if 'error' in cap_resp or 'return' not in cap_resp:
                        raise RuntimeError(f'QMP capabilities failed: {{cap_resp}}')
                    s.sendall(json.dumps({{'execute': 'device_del', 'arguments': {{'id': 'uncp0'}}}}).encode() + b'\\n')
                    del_lines = [ln for ln in s.recv(4096).decode('utf-8', errors='replace').splitlines() if ln.strip()]
                    del_resp = None
                    for ln in del_lines:
                        obj = json.loads(ln)
                        if 'return' in obj or 'error' in obj:
                            del_resp = obj
                            break
                    if del_resp is None or 'error' in del_resp or 'return' not in del_resp:
                        raise RuntimeError(f'QMP device_del failed: {{del_lines}}')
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
"""


def run_scenario(scenario: str, image: str = DEFAULT_IMAGE, timeout_s: int = 180) -> subprocess.CompletedProcess[str]:
    """Run one QEMU Linux 6.8 scenario inside Docker with fixed 2 CPU / 4 GiB limits."""
    inner = _build_in_container_script(scenario, timeout_s)
    cmd = [
        "docker", "run", "--rm",
        "--memory=4g", "--cpus=2",
        "-v", f"{REPO_ROOT}:/workspace:ro",
        image,
        "python3", "-c", inner,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 60)


def main() -> int:
    """CLI entrypoint for executing a named C1 QEMU integration scenario."""
    parser = argparse.ArgumentParser(description="Run C1 QEMU 8.2 + Linux 6.8 integration scenarios.")
    parser.add_argument("scenario", choices=sorted(_SCENARIO_CMDS.keys()))
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    proc = run_scenario(args.scenario, image=args.image, timeout_s=args.timeout)
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

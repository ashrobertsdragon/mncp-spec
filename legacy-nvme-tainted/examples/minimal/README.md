<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Minimal UNCP example

Connects to the reference device daemon over IPC and prints its
IDENTIFY descriptor. Needs only `gcc` and `make`.

```bash
# From the repo root:
make
./build/uncp-devd /tmp/uncp-demo.sock &
DEVD_PID=$!

cd examples/minimal && make
./minimal_identify /tmp/uncp-demo.sock

kill "$DEVD_PID"
```

Expected output is the reference bridge name, firmware revision, spec
version (`0x00000300`), and zeroed resource stats on a fresh daemon.

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# MNCP / UNCP

> MNCP is a proposed open hardware platform for modular, host-attached AI acceleration. Its goal is to bring the upgradeability, interoperability and competitive hardware ecosystem of the personal computer to local AI inference.

MNCP (Modular Neural Compute Platform) is the proposed peripheral: an
ATX-baseboard appliance with a Bridge Controller, a socketed compute
module, and replaceable local memory. UNCP (Universal Neural Compute
Protocol) is the vendor-neutral inference protocol it speaks — and the
part designed to outlive any single implementation of the platform.

A manufacturer with no interest in building a twelve-channel DDR5 box
can still implement UNCP. That split is deliberate.

## The problem

- **Memory capacity:** local inference is gated by VRAM. Monolithic
  accelerators force whole-card replacement to grow context or model size.
- **Proprietary ecosystems:** host software is coupled to per-vendor
  silicon, toolchains, and interconnects.
- **Upgradeability and cost:** PCs won by separating CPU, memory, and
  I/O into replaceable parts with competing suppliers. Local AI
  acceleration has none of that yet.

## Architecture

```text
+---------------------------+            +----------------------------------+
|         HOST PC           |            |        MNCP ATX BASEBOARD        |
|  llama.cpp / vLLM / App   |            |  +----------------------------+  |
|        libuncp            |            |  |    Rear Host-Link Stage    |  |
|  Linux drivers/accel      |            |  |  CopprLink + USB4 retimers |  |
+-------------+-------------+            |  +-------------+--------------+  |
              |                          |                |                 |
              |  CopprLink (PCIe 5/6)    |  +-------------v--------------+  |
              |  or USB4 (tunneled)      |  |      BRIDGE CONTROLLER     |  |
              +-------------------------->  |  UNCP queues / DMA engine  |  |
                                            |  Graph lowering / dispatch |  |
                                            +-------------+--------------+  |
                                                          |                 |
                                            Internal fabric (PCIe / AXI)    |
                                                          |                 |
                                            +-------------v--------------+  |
                                            |   SOCKETED COMPUTE MODULE  |  |
                                            |   (partner NPU for Gen-1)  |  |
                                            +-------------+--------------+  |
                                                          |                 |
                                            Direct memory channels          |
                                            (400-1000+ GB/s local)          |
                                                          |                 |
                                            +-------------v--------------+  |
                                            |   REPLACEABLE MEMORY ARRAY |  |
                                            |   12ch DDR5 RDIMM (Gen-1)  |  |
                                            +----------------------------+  |
                                                                          |
                                          Off-the-shelf ATX PSU / case / cooling
+----------------------------------+
```

The Bridge Controller never sits in the NPU's weight-streaming path.
The host link carries control queues, DMA weight loading, and
prompt/token traffic; inference runs between the NPU and its local RAM.

## What's already working

Implemented and exercised in this repo (software; physical hardware
validation is pending Gates 4-5):

- QEMU 8.2 virtual UNCP PCIe device (`qemu/hw/misc/uncp_pci.c`).
- Linux 6.8 `DRIVER_COMPUTE_ACCEL` PCIe driver with GEM/SGL DMA,
  MSI-X, and translating IOMMU (`driver/linux/uncp_accel.c`).
- Dual-transport `libuncp` runtime (`ipc://` and DRM) with 4 MB DMA
  staging pool and vertical-slice client (`runtime/`).
- Zero-patch `ggml-uncp` backend plugin for llama.cpp
  (`backends/ggml-uncp/`).
- Real-model inference parity: SmolLM2-135M-Instruct Q8_0 with dual
  IPC/QEMU DRM logit parity (`docs/stage2c-verification-report.md`).
- Independent FP64 oracles, ABI checks, model graph audit, mutation
  suite (`conformance/`), plus ASan/UBSan/LSan/TSan, five libFuzzer
  harnesses, and `qemu-user` aarch64/riscv64 conformance.

## What's theoretical

- Measured silicon throughput, power, and thermals on physical NPU
  hardware (Gates 4-5 qualification).
- Physical PCIe Gen5/CopprLink/USB4 PHY behavior, IOMMU/ATS revocation
  latency, DPC/hot-unplug safety, weak-memory ordering on real
  aarch64/riscv64 silicon.
- Manufacturing costs and yields beyond modeled estimates
  (`sims/outputs/sim6_*`): treat BOM/TCO figures as model outputs,
  not quotes.

## Try it yourself (five minutes)

Prerequisites: `gcc`, `make`, Python 3 with `numpy`.

```bash
make
./build/uncp_vertical_slice   # IPC transport end-to-end slice
./sdk/verify_sdk.sh           # clean-room rebuild + conformance; expect UNCP_V03_SDK_VERIFY_PASS
```

New to the repo? Start with [INSTALL.md](INSTALL.md) (clean-machine
setup) and [examples/minimal/](examples/minimal/README.md) (connect to
the reference device and print IDENTIFY in under a minute).
See [sdk/README.md](sdk/README.md) for the vendored SDK layout and
`docs/stage2c-verification-report.md` for what the verifier covers.

## Documentation index

- Software developers: start with [uncp-v0.3.md](uncp-v0.3.md), then
  [docs/vendor-implementation-guide.md](docs/vendor-implementation-guide.md),
  [docs/traceability-matrix.md](docs/traceability-matrix.md), and
  [sdk/README.md](sdk/README.md).
- Hardware engineers: start with
  [architecture-v0.1.md](architecture-v0.1.md), then
  [spec.md](spec.md), [prd-prototype.md](prd-prototype.md), and
  [sims/outputs/gate1-v2-report.md](sims/outputs/gate1-v2-report.md).
- Prospective partners: read "MNCP vs UNCP" below, then
  [docs/partner-brief.md](docs/partner-brief.md) for the executive
  summary, [docs/vendor-implementation-guide.md](docs/vendor-implementation-guide.md)
  for implementation detail, and [LICENSE.md](LICENSE.md) for the
  commercial licensing picture.

Historical review material lives in `reviews/` (Stage 2C gates) and
`reviews/historical/` (early modeling critiques). Current normative
targets are UNCP v0.3 and the Gate 1-locked PRD.

## MNCP vs UNCP: two projects

- **MNCP** is a hardware platform proposal: baseboard, Bridge
  Controller, compute module, memory array. It answers "what should we
  build?"
- **UNCP** is an interoperability standard: queues, DMA, opcodes,
  device model, driver ABI. It answers "how does any host talk to any
  accelerator?"

UNCP is specified so an independent silicon vendor can implement a
compatible device without reproducing the MNCP motherboard. The QEMU
device, `libuncp`, and `ggml-uncp` are the reference chain that proves
the standard is implementable in software today.

## Project status

| Capability | State |
| --- | --- |
| Gate 1 architecture trade-offs (Sims 1-6) | Modeled, 25/25 pytest gates passing |
| UNCP v0.3 wire spec, ABI, oracles | Implemented + independently conformed |
| QEMU device, kernel driver, libuncp, ggml-uncp | Emulated end-to-end, real-model parity |
| Physical PHY, power/thermal, DPC/surprise-removal | Not validated (Gates 4-5) |

## Licensing

Separate tracks; see [LICENSE.md](LICENSE.md) and `REUSE.toml`:

- UNCP spec + vendor guide: Community-Spec-1.0
- MNCP prose specs: CC-BY-4.0
- `include/`, `runtime/`: Apache-2.0 OR MIT
- `driver/linux/`: GPL-2.0-only
- `qemu/`: GPL-2.0-or-later
- Future schematics/PCB/RTL: CERN-OHL-W-2.0 (intent)

## Get involved

Useful now: UNCP review from silicon and driver people, additional
model parity runs through `ggml-uncp`, QEMU/driver edge-case reports,
and Gate 4 bench-validation partners (FPGA Bridge bring-up over real
CopprLink/USB4). Open an issue with what you tried, the commit hash,
and the log.

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# MNCP/UNCP partner brief

*Technical executive summary for silicon, FPGA, and motherboard
manufacturers. Figures marked "modeled" come from Gate 1 simulations
(`sims/outputs/`), not measured hardware.*

## 1. What this is

MNCP is a proposed open hardware platform for modular, host-attached AI
acceleration: an ATX baseboard with a Bridge Controller, a socketed
compute module, and replaceable local memory. UNCP is the
vendor-neutral protocol between host software and accelerator —
command queues, DMA, and inference opcodes, proven today by a QEMU
device, a Linux driver, a host runtime, and a llama.cpp backend.

The split is the point. A vendor can ignore our DDR5 appliance entirely
and still ship a UNCP-compatible device.

## 2. Market opportunity

Local inference demand is growing faster than VRAM capacity on
monolithic cards, and each capacity step today forces a whole-card
replacement inside a single-vendor software stack. A modular peripheral
where memory, compute, and interconnect upgrade independently recreates
the PC's competitive dynamic: multiple suppliers per layer, retail
memory channels, and host software that targets a stable protocol
instead of a chip. Whoever supplies an open compute module, baseboard,
or memory bundle gets a market where none of the layers are locked.

## 3. Architectural differentiation

The Bridge Controller terminates UNCP queues and DMA but never sits in
the NPU's weight-streaming path: after load-in over CopprLink/USB4,
inference runs entirely between the NPU and its local memory at
400–1,000+ GB/s. That keeps the bridge cheap and the memory bandwidth
uncompromised. The Gen-1 reference point is a 12-channel DDR5 RDIMM
array (768-bit, 614.4 GB/s peak) on a standard ATX footprint with
off-the-shelf PSU, case, and cooling — commodity parts carrying the
bill of materials, not custom mechanics.

## 4. Implementation maturity

Software exists and is independently conformed, not slideware. UNCP v0.3
is frozen with C11 ABI headers and static-layout assertions; the
reference chain (QEMU device, Linux 6.8 DRM Accel driver with GEM/SGL
DMA and IOMMU, dual-transport `libuncp`, zero-patch `ggml-uncp`
backend) runs real-model inference with IPC/QEMU logit parity on
SmolLM2-135M-Instruct Q8_0. Evidence: `docs/stage2c-verification-report.md`,
`docs/traceability-matrix.md`, FP64 oracles plus mutation suites in
`conformance/`, sanitizer and libFuzzer runs, and a reproducible SDK
with manifest and clean-room verifier (`sdk/verify_sdk.sh`).

Modeled Gate 1 results set expectations honestly: ~19.9 tok/s P50
(~48% pass) on MoE-235B-A22B Q4, ~$7,870 street at 1k units for 512 GB
(~$12.1k loaded 5-yr TCO; ~$7.4k BYO-RAM). Treat these as model outputs
with stated uncertainty, not quotes.

## 5. Outstanding engineering challenges

First, Gen-1 compute silicon: the reference design assumes partner NPU
silicon (250+ dense TOPS, 64+ MB SRAM, exposed memory channels), and
FPGAs validated only for bridge bring-up. Second, the 12-channel DDR5
route is electrically and mechanically tight — mandatory Aux PCIe 8-pin
memory feed, 20+ phase VRM, AIO plus ducted DIMM airflow for the
350 W tier, E-ATX fallback if rear I/O crowds. Third, physical-layer
qualification is entirely ahead: PHY behavior, IOMMU/ATS latency,
DPC/hot-unplug, and real power/thermal/acoustic validation (Gates 4–5).

## 6. Commercial opportunities

Reference baseboard productization, UNCP compute modules from
independent silicon, memory bundles and configurators, bring-up and
conformance services around the SDK suite, and protocol governance
participation as the standard outgrows the reference platform.

## 7. What we are seeking

- **NPU silicon partners:** small-quantity bare-package or module
  supply with exposed memory channels for EVT builds.
- **FPGA vendors:** PCIe Gen5 endpoint parts and support for Bridge
  Controller RTL bring-up on dev kits over real CopprLink/USB4.
- **Motherboard/ODM partners:** baseboard schematic, layout, and pilot
  manufacturing for 12-channel DDR5 EVT runs (5–25 units).

## 8. What a partner receives

The complete reference implementation (spec, ABI, device model, driver,
runtime, backend), the conformance and verification suite to prove
compatibility, public attribution in the standard's governance, and a
head start on a memory-modular product category with no incumbent.
Licensing is layered for this: Community-Spec-1.0 for the protocol,
permissive terms for host software, GPL-2.0 for kernel/QEMU code, and
CERN-OHL-W-2.0 intent for hardware (see `LICENSE.md`).

# MNCP Prototype Hardware Specification Roadmap

*Path from Concept & v0.1 Architecture to a Build-Ready Prototype Hardware Specification*

See also: [spec.md](spec.md), [architecture-v0.1.md](architecture-v0.1.md), and [gate1-modeling-plan.md](gate1-modeling-plan.md).

---

## Gate 1: In progress (PRD draft — see [prd-prototype.md](prd-prototype.md))

> Gate 1 proposes `12ch-DDR5-RDIMM`, USB4 in v1, NVMe deferred. The four
> decisions below are proposed, pending reproducible sim evidence; current work is Gate 2 (UNCP-W1 v1.0 +
> implementation evidence) and beyond.

## Gate 1 directive (open): Lock the Prototype PRD & Core Trade-Offs

Before specifying a single connector, PCB layer count, or VRM, four concrete hardware decisions must be locked because every downstream electrical, mechanical, and BOM choice depends on them:

1. **Quantitative Targets:** Target reference workload (e.g., 70B dense vs. 235B–671B MoE at Q4/FP8), target memory capacity range (e.g., 128 GB–512 GB), minimum sustained local memory bandwidth (GB/s), max board TDP (W), and target prototype vs. production BOM cost.
2. **Gen-1 Compute Silicon (What sits in the NPU slot on Prototype #1?):**
   - *Option A — High-Bandwidth FPGA Compute Module* (e.g., Altera Agilex 5/7 or AMD Versal with hardened DDR5/LPDDR5X controllers): easiest to source in low volume and validates the full memory-bandwidth + UNCP pipeline without taping out an ASIC.
   - *Option B — Partnered Third-Party NPU Silicon* (e.g., Tenstorrent or another open-friendly AI silicon vendor): requires confirming small-quantity availability of bare packages or modules with exposed memory channels.
   - *Option C — Existing Workstation/Edge SoC as a Rev 0 Stand-in:* fast for electrical/protocol bring-up, weaker for real NPU benchmarking.
3. **Rev 1 Memory Standard:** Commit Rev 1 to **JEDEC SOCAMM2 / LPCAMM2** (smaller ATX footprint, lower power, simpler quiet cooling) vs. **DDR5 RDIMM / MRDIMM** (broadest retail availability today, but pushes toward E-ATX, 16–22 PCB layers, and active DIMM airflow).
4. **Internal Bridge↔NPU Fabric:** Commit Rev 1 to an existing high-speed standard (recommended: internal **PCIe Gen5 x8/x16** so any FPGA or partner NPU drops in cleanly) rather than inventing a custom chip-to-chip bus on Day 1.

Use the local simulations in [gate1-modeling-plan.md](gate1-modeling-plan.md) to resolve these four decisions quantitatively before moving to Gate 2.

---

## All Gates From Here to Prototype Hardware Specification

### Gate 1: Product Requirements & Architectural Trade-Off Lock (PRD)

- Finalize the 4 decisions above into a 1–2 page **Prototype PRD** (`prd-prototype.md`).
- Define the exact scope of **Rev 1 ("EVT Prototype")** vs. future production:
  - Whether **USB4** is populated on Rev 1 or deferred to Rev 2 (CopprLink-only Rev 1).
  - Whether an optional host-enumerated pass-through **M.2 NVMe** slot is included behind a PCIe switch.

### Gate 2: Freeze UNCP-W1 Wire Spec & Protocol Implementation (Zero Hardware Cost)

*Complete this before freezing hardware—software bring-up reliably uncovers register, alignment, DMA, and reset edge cases that would otherwise force an expensive PCB/FPGA respin.*

- **Freeze binary wire formats** in `uncp-v1.0.md` ([UNCP-W1](uncp-v1.0.md)):
  - Exact byte offsets and bitfields for BAR0 registers (`0x0100..0x04FF`), 64-byte request/response slots, and 64-byte event records.
  - `QUERY_INFO` capability descriptor layout.
  - Registered bulk-region DMA descriptors and region-token lifecycle.
  - `UNCP_W1_KIND_*` request kinds, `UNCP_W1_OUTCOME_*` status codes, and Function-Level Reset (FLR) semantics.
- **Verify the frozen ABI** with the C11 header (`include/uncp_abi.h`), machine-readable manifest (`docs/uncp-abi-provenance.json`), deterministic verifier (`scripts/verify_wire_provenance.py`), and mutation suite (`tests/test_wire_v1_provenance.py`).
- **Defer software emulation** (QEMU virtual PCIe device, Linux driver, userspace runtime) to Phase 2 (`M1..M5` in `uncp-v1.0.md` §7); run a real model end-to-end against the emulated peripheral to validate the protocol, buffer allocator, and graph compiler before locking hardware requirements.

### Gate 3: Component Selection, Supply-Chain & Preliminary BOM

Select exact, purchasable part numbers (verifying lead times, NDA requirements, and prototype MOQs of 5–25 units):

- **Bridge Controller FPGA:** Hardened PCIe Gen5 EP + sufficient transceivers for CopprLink x16 + internal fabric to the NPU + soft/hard RISC-V/ARM core for UNCP slot/event management and supervisor tasks.
- **Host-Link Silicon & Connectors:** Exact PCI-SIG CopprLink receptacle, PCIe Gen5 redrivers/retimers, compatible off-the-shelf CopprLink cable + desktop PCIe HBA card, plus USB4 controller/retimer and PCIe mux/switch (if included in Rev 1).
- **Processor Interface Connector / Socket:** Exact high-speed mezzanine connector (e.g., Amphenol / TE / Samtec) for a replaceable Compute Module—or a semi-custom LGA socket quote—verified for 32 GT/s PCIe5 / DDR5 signal integrity and current rating.
- **Power & Board Support ICs:** Multi-phase PMBus VRMs (sized for inference `di/dt` load transients), `5VSB` standby supervisor MCU, SPI flash (dual/golden image), I2C/SMBus temperature and power monitors, PWM fan controllers, and `100 MHz` PCIe clock buffers/generators.
- **Preliminary BOM & Cost Roll-Up:** Confirm there are no unobtainable parts or hidden $100K+ tooling traps.

### Gate 4: Off-the-Shelf Dev-Kit Bench Validation (De-Risk Before PCB Layout)

*Before committing $50K–$200K+ to a multi-layer prototype board spin, prove the hardest links on off-the-shelf boards:*

- Synthesize the Bridge Controller RTL (PCIe EP + BAR0 + slot/event tables + split DMA arenas) onto an **off-the-shelf PCIe Gen5 FPGA dev kit**.
- Connect it to a real Linux/Windows PC over an **actual CopprLink HBA/cable** (and USB4 bridge) running the Gate 2 host driver.
- Measure real DMA throughput, doorbell latency, FLR recovery, and USB4 hot-unplug ("surprise removal") stability.

### Gate 5: Formal Prototype Hardware Specification Package

Once Gates 1–4 are verified, compile the concrete engineering handoff package required for schematic capture and PCB layout:

1. **System Electrical Block Diagram & Bus Map:** Every high-speed lane count, clock domain, reset tree, I2C/SMBus/SPI/JTAG/UART map, and voltage rail tree.
2. **Power Delivery & Sequencing Spec:** Per-rail power budget (min/typ/peak + transient `di/dt`), ATX 24-pin / EPS 12V / 12V-2x6 input limits, and millisecond-level timing diagrams for `5VSB → PS_ON# → PWR_OK → VRMs → NPU/Bridge Reset`.
3. **Processor Interface ICD (Interface Control Document):** The core of the open standard—exact pinout table, mechanical keep-outs, mating/retention hardware, I2C ID EEPROM format, and electrical tolerances between Baseboard and Compute Module.
4. **Mechanical & Thermal Spec (CAD ICD):** ATX/E-ATX board outline, standoff holes, rear I/O shield drawing, standardized PC cooler stud pattern & backplate keep-outs, per-zone thermal budgets (NPU, RAM, Bridge, VRM), and airflow requirements.
5. **High-Speed Signal Integrity (SI) & PCB Stackup Spec:** Layer count (e.g., 14–20 layers), low-loss laminate material (e.g., Megtron 6/7), impedance targets, channel insertion-loss budgets, trace length matching, and backdrilling rules.
6. **Firmware, Flash & Hardware Bring-Up/Debug Spec:** SPI flash layout (golden recovery image + active Bridge image + Translation Profiles), JTAG/UART debug headers, voltage test points, current-sense shunts, POST/fault LEDs, and hardware recovery jumper.
7. **EVT Bring-Up & Verification Plan:** Step-by-step smoke test procedure (rail shorts → `5VSB` → `PS_ON#` → FPGA load → PCIe enumeration → memory stress test → UNCP compliance suite → sustained thermal soak) plus pre-compliance EMI/EMC checklist for external high-speed cables.

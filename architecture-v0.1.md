<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# MNCP & Universal Neural Compute Protocol (UNCP) — Architecture v0.1

*Draft Architectural Specification — Companion to [spec.md](spec.md)*

> **Protocol status:** The §4 wire-protocol section below (v0.1 NVMe-derived register map, SQ/CQ queues, doorbells) is **superseded**. The normative wire protocol is the ground-up rewrite in [uncp-v1.0.md](uncp-v1.0.md) (`UNCP-W1`: session-and-slot shared-memory protocol, BAR0 blocks at `0x0100..0x04FF`, no SQ/CQ rings, no doorbells, no SGL descriptor reuse). This document is retained as the MNCP hardware/platform companion; its protocol tables are historical context only. The NVMe-derived v0.2/v0.3 implementation is preserved for provenance on the `tainted` branch and in `UNCP-NVMe.md`, not in this tree.

---

## 1. System Overview

The Modular Neural Compute Platform (MNCP) is a **host-attached, dumb neural compute peripheral** built on standard ATX/E-ATX PC hardware (off-the-shelf PC case, ATX PSU, PC cooling, and commodity replaceable memory).

To decouple host software from NPU silicon and eliminate the need for an embedded OS on the peripheral, all host-to-peripheral communication uses the **Universal Neural Compute Protocol (UNCP)**—the `UNCP-W1` session-and-slot shared-memory wire protocol defined by [uncp-v1.0.md](uncp-v1.0.md), terminated by an onboard **Bridge Controller** on the peripheral baseboard.

### 1.1 Architectural Boundary: Control/DMA Path vs. Inference Memory Path

A critical design invariant is that **the Bridge Controller never sits in the NPU's weight-streaming memory path**:

- **Host Link (CopprLink / USB4):** Used for control queues, DMA weight loading, prompt submission, and token/tensor readback (bursts or KB/s during decode).
- **Local Memory Array (DDR5 / MRDIMM / SOCAMM2):** Directly wired to the NPU's own parallel memory controllers (400–1,000+ GB/s). Once weights are loaded into local memory, autoregressive inference executes entirely between the NPU and its local RAM.

```text
+-----------------------------------+
|             HOST PC               |
|  llama.cpp / vLLM / ONNX / App    |
|            libuncp                |
|  OS Driver (Linux drivers/accel)  |
+-----------------+-----------------+
                  |
      CopprLink (Primary, PCIe 5.0/6.0)
         or USB4 (Secondary, Tunneled)
                  |
+-----------------v-----------------+
|       MNCP ATX BASEBOARD          |
|  +-----------------------------+  |
|  | Rear Host-Link I/O Stage    |  |
|  | (CopprLink + USB4 Retimers) |  |
|  +--------------+--------------+  |
|                 |                 |
|  +--------------v--------------+  |       +------------------------+
|  |      BRIDGE CONTROLLER      |  |       |   OFF-THE-SHELF PC     |
|  | - PCIe EP & DMA Engine      |<-------> |   - ATX / EPS PSU      |
|  | - UNCP-W1 Session/Slot Engine |  | 5VSB/ |   - Standard ATX Case  |
|  | - Graph Lowering & Dispatch |  | PS_ON#|   - PC Air/Liquid Cool |
|  | - NPU Translation Profile   |  |       +------------------------+
|  | - Thermal / Fan / Power Sup |  |
|  +--------------+--------------+  |
|                 |                 |
|     Internal Bridge-to-NPU Fabric |
|   (PCIe / AXI / Chip-to-Chip Bus) |
|                 |                 |
|  +--------------v--------------+  |
|  |   SOCKETED / MODULAR NPU    |  |
|  | (Tensor Cores + Mem Ctrlrs) |  |
|  +--------------+--------------+  |
|                 |                 |
|    Direct Parallel Mem Channels   |
|     (400 - 1,000+ GB/s Local)     |
|                 |                 |
|  +--------------v--------------+  |
|  | REPLACEABLE MEMORY ARRAY    |  |
|  | DDR5 RDIMM/MRDIMM or SOCAMM2|  |
|  +-----------------------------+  |
+-----------------------------------+
```

---

## 2. Physical, Power & Thermal Architecture

### 2.1 Form Factor & Mechanicals

- **Baseboard:** Standard **ATX** (305 × 244 mm) or **E-ATX** (305 × 330 mm) mounting hole pattern, compatible with commodity PC towers and 4U rackmount chassis.
- **Rear I/O:** Standard ATX rear I/O shield opening populated solely with host-link connectors (CopprLink receptacle(s), USB4 Type-C port, status LEDs, and a physical reset/recovery button). No video outputs or host USB/Ethernet ports.
- **Cooler Mounting:** Standardized server/workstation cooler mounting pattern (e.g., SP5 / sTR5 / LGA4677 keep-out and stud spacing) so off-the-shelf air towers and AIO liquid coolers bolt on without custom brackets.

### 2.2 ATX Power Sequencing & Wake State Machine

The Bridge Controller supervises the ATX PSU using standard `5VSB`, `PS_ON#`, and `PWR_OK` signals:

| State | `5VSB` | `PS_ON#` | Link Status | Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **G3 / Off** | Off | High-Z | Unpowered | AC disconnected or PSU rocker off. |
| **S5 / Standby** | On (3.3V reg) | High (Off) | Host asleep/unplugged | Bridge supervisor monitors CopprLink `WAKE#` / USB4 VBUS & link detect (~1–2W draw). |
| **Power-Up** | On | Low (Asserted) | Link training | Host asserts link / wake → Bridge pulls `PS_ON#` low → waits for `PWR_OK` → enables VRMs → releases NPU reset → asserts PCIe link ready. |
| **S0 / Active** | On | Low | L0 Active | Normal UNCP command execution; dynamic NPU DVFS and fan curves active. |
| **Fault / Over-Temp** | On | High (Deasserted) | Error / Down | Critical VRM/NPU/memory fault triggers hardware shutdown and logs fault code to Bridge NVRAM. |

### 2.3 Memory Form Factor Trade-off (Rev 1 Guidance)

- **DDR5 RDIMM / MRDIMM:** Maximum capacity per slot and broad retail availability, but 12 channels require E-ATX/SSI-EEB routing (16–22 PCB layers) and active DIMM airflow (MRDIMMs dissipate ~18–21W per module).
- **JEDEC SOCAMM2 / LPCAMM2:** Flat compression-mounted LPDDR5X modules deliver >2× bandwidth per board area at 55–75% lower power and allow a single quiet cooler or cold plate to cover NPU and memory. Recommended for evaluation as the preferred Rev 1 memory topology if module supply/pricing aligns.

---

## 3. Host Interconnect Layer

### 3.1 Primary: PCI-SIG CopprLink (Preferred)

- **Physical Layer:** External CopprLink copper cabling supporting **PCIe 5.0 (32 GT/s/lane)** and **PCIe 6.0 (64 GT/s/lane)** up to 2 m reach, scalable up to **x16** (~64 GB/s unidirectional on Gen5).
- **Desktop Host Integration:** Connects to a desktop host via a native CopprLink port or a low-cost passive/retimed **PCIe Host Bus Adapter (HBA)** card installed in a host x16 slot.
- **Sideband Signals:** Carries `PERST#`, `REFCLK` (or SRIS/SRNS independent clocking), `CLKREQ#`, and `WAKE#` for clean ATX power synchronization and PCIe enumeration.
- **Model Load Performance (Example):** Loading a 100 GB quantized model over PCIe 5.0 x16 (~55–60 GB/s effective DMA) completes in **~1.7–2.0 seconds**.

### 3.2 Secondary: USB4 (Laptop / Portable Host Support)

- **Physical Layer:** USB4 (40 Gbps, compatible with Thunderbolt 4) and USB4 v2 / Thunderbolt 5 (80 Gbps symmetric) using PCIe tunneling.
- **Inference Performance:** Once model weights and KV-cache are resident in the peripheral's local RAM, token generation requires minimal host-cable traffic, retaining **~90–95%** of native CopprLink decode throughput.
- **Model Load Performance:** Loading 100 GB takes **~30 seconds** at ~3.2 GB/s (USB4 40G) or **~13 seconds** at ~7.5 GB/s (USB4 80G / TB5).
- **Hot-Plug & Surprise Removal:** Because USB4 supports surprise unplugging, the host driver must gracefully fail in-flight fences and release pinned host DMA pages without kernel panics.
- **Transport-Agnostic Framing Note:** UNCP-W1 request slots and event records (64-byte cacheline-sized records) are self-contained so a thin framing layer over USB4-networking or RDMA can be added later for host OSes (e.g., Apple Silicon macOS) that restrict raw third-party PCIe DMA.

---

## 4. Universal Neural Compute Protocol (`UNCP-W1`)

Normative specification: [uncp-v1.0.md](uncp-v1.0.md). C ABI: [include/uncp_abi.h](include/uncp_abi.h). UNCP-W1 is a session-and-slot shared-memory protocol. It has no NVMe-derived register map, no SQ/CQ rings, no doorbell stride formula, no completion phase tag, and no SGL descriptor layout. (The v0.1 NVMe-derived tables are superseded; see the protocol-status note at the top of this document.)

### 4.1 PCIe Identification & Classification

- **PCIe Base Class:** `0x12` (*Processing Accelerators*), advertised as `UNCP_W1_PCIE_CLASS_ACCEL = 0x120000U`.
- **Discovery:** Standard PCIe Vendor-Specific Extended Capability (`UNCP_W1_VSEC_EXT_CAP_ID = 0x000BU`, `UNCP_W1_VSEC_ID = 0x5557U`, revision `1`, length `24`) carrying the `UPW1` magic (`UNCP_W1_MAGIC = 0x31575055U`), protocol version (`UNCP_W1_PROTO_VERSION = 0x00010000U`), BAR selector, and 4 KiB-aligned control-window offset.
- **BAR0:** 4 KiB control window (`UNCP_W1_BAR0_SIZE = 0x1000U`) with four 256-byte blocks at `0x0100`, `0x0200`, `0x0300`, `0x0400`; range `0x0000..0x00FF` is reserved zero. No queue doorbells.

### 4.2 BAR0 Register Map (Summary; normative table in `uncp-v1.0.md` §3.2)

| Block | Offset | Name | Access | Description |
| :--- | :--- | :--- | :--- | :--- |
| 0 | `0x0100` | `MAGIC` | RO | Protocol magic `0x31575055` (`UPW1`) |
| 0 | `0x0104` | `PROTO_VERSION` | RO | Protocol version (`0x00010000` for v1.0) |
| 0 | `0x0108` | `FEATURES` | RO | Atomicity, MSI-X, FLR, tunneled-link, coherent-DMA flags |
| 0 | `0x010C` | `LIMITS_SLOTS` | RO | Exact max request/event slot counts (no zero-based encoding) |
| 1 | `0x0200` | `DEV_STATE` | RO | Lifecycle state (`OFFLINE`/`IDLE`/`ACTIVE`/`QUIESCING`/`FAULT`) |
| 1 | `0x0204` | `FAULT_REASON` | RO | Deterministic fault attribution |
| 2 | `0x0300..0x0340` | Bootstrap registers | RW | Session ID, slot/event table addresses, counts, strides, MSI-X, control |
| 3 | `0x0400..0x0410` | Poke / epoch registers | WO/RO/RW | Wakeup hint, response/event epochs and arm registers |

### 4.3 Request Slots & Events (Normative: `uncp-v1.0.md` §§3.4–3.6)

- **Sessions:** The host driver attaches one nonzero 64-bit session ID per bootstrap; the device DMA-maps only the advertised slot, arena, event, and registered-region ranges while `ACTIVE`.
- **Request slots:** Fixed 64-byte `struct uncp_w1_slot` records in host-coherent memory (`FREE` → `REQUEST` → `RESPONSE`), each bound to per-slot request/response payload arenas. Slots complete in any order; there are no submission/completion ring pairs and no admin queue.
- **Events:** Fixed 64-byte `struct uncp_w1_event_slot` records for device-initiated health, thermal, power, and fault notifications, with a saturating dropped-event counter.

### 4.4 Capability Discovery (`UNCP_W1_KIND_QUERY_INFO`)

Issued as a request-slot command during driver probe. Returns board/bridge identity, NPU identity and translation-profile version, local-memory topology, supported numerical formats and operator profiles, and thermal/power envelope. See `uncp-v1.0.md` §3.10 for the normative constant and struct list.

### 4.5 Memory Regions & Request Kinds (Normative: `uncp-v1.0.md` §§3.5, 3.10)

| Request kind | Purpose |
| :--- | :--- |
| `QUERY_INFO` | Capability discovery (replaces `IDENTIFY`) |
| `REGION_REGISTER` / `REGION_UNREGISTER` | Register/unregister host bulk-memory regions by token (no raw wire SGL chains) |
| `CONTEXT_CREATE` / `CONTEXT_DESTROY` | Session-scoped execution contexts (replaces context/fence-domain queue fields) |
| `EXEC_COMMAND` | Enqueue a compute/graph operation referencing opaque region tokens |
| `CANCEL_REQUEST` | Cancel an in-flight slot |
| `POWER_CONTROL` / `TELEMETRY_READ` | Power envelope and sensor readout (replaces `NPU_STAT`/`THERM`/`PWR` MMIO registers) |
| `PING` | Liveness check |

### 4.6 Two-Tier Compute Execution Model

Submitting one PCIe command per matrix multiply would bottleneck on submission latency during autoregressive decode. UNCP therefore uses a **two-tier model**:

1. **Mandatory `UNCP_LLM_V1` Primitive Set (Direct or Graph Nodes):**
   - `OP_GEMM` / `OP_GEMV` (dense and quantized block-scaled matrix multiply)
   - `OP_RMS_NORM` / `OP_LAYER_NORM`
   - `OP_ROPE` (rotary position embeddings)
   - `OP_SDPA` (scaled dot-product / paged KV-cache attention)
   - `OP_ACT` (SiLU, GELU, ReLU) & `OP_SOFTMAX`
   - `OP_EMBED_LOOKUP` & `OP_ELEMWISE` (add, mul, scale)
   - `OP_MOE_ROUTE` (top-k gating & expert dispatch)
2. **Graph Compilation & Cached Execution (Primary Decode Path):**
   - Graph compile: Host submits a compact DAG of portable operators referencing tensor shapes and dtypes inside an `EXEC_COMMAND` payload. The Bridge Controller's translation layer lowers the DAG into NPU-native microcode/commands and returns a persistent graph handle.
   - Graph exec: Host submits a **single request slot** referencing the graph handle and a small runtime argument table (e.g., token position, KV-cache page table, input/output buffer handles) to execute an entire transformer block or full forward pass; completion returns in the same slot's response, with no doorbell ring.
   - **Graceful Fallback:** If an NPU/profile does not support a specific operator in a graph, `OP_GRAPH_COMPILE` returns `STATUS_UNSUPPORTED_OP` with the offending node index so the host runtime (`llama.cpp` / ONNX) can partition that op back to the host CPU without failing the entire model.

### 4.7 Synchronization, Errors & Recovery

- **Ordering:** Each slot carries its own session/request identity and length bounds; cancellation is per-slot (`CANCEL_REQUEST`). There are no cross-queue fence bits.
- **Async Events:** The device writes 64-byte event records into the host-owned event table and advances the event epoch; the host arms `HOST_ARM_EVENT_EPOCH` for lost-wakeup-free MSI-X or polls. No `ASYNC_EVENT_REQ` queueing.
- **Recovery:** Supports PCIe Function-Level Reset (**FLR**) and `BOOT_CTRL_HARD_RESET` / `QUIESCE_DETACH` to quiesce DMA and cleanly abort hung NPU kernels without power-cycling the ATX PSU.

---

## 5. Bridge Controller & Translation Profile Architecture

The Bridge Controller is the **core intellectual property and hardware wedge** of MNCP. Placing protocol translation on the baseboard keeps NPU silicon simple and makes existing FPGAs or third-party accelerators immediately UNCP-compliant.

### 5.1 Internal Functional Blocks

1. **PCIe Endpoint & Multi-Channel DMA Engine:** Terminates CopprLink (PCIe Gen5/6) or USB4 tunneled PCIe; services request slots, publishes responses/events, raises MSI-X, and executes DMA into registered regions only.
2. **UNCP-W1 Session & Context Processor:** Manages session attach/quiesce, slot ownership states, region-token tables, and per-slot cancellation.
3. **Graph Lowering & Dispatch Engine:** Parses `OP_GRAPH_COMPILE` DAGs and invokes the active Translation Profile to emit NPU-native command streams.
4. **NPU Translation Profile & Internal Fabric Master:** Speaks the internal Bridge-to-NPU bus (e.g., PCIe/AXI/chip-to-chip) to dispatch work and DMA weight buffers to/from the NPU.
5. **Board Supervisor (MCU / Soft Core):** Reads socket ID EEPROM over I2C/SMBus at boot, controls ATX `PS_ON#` and VRM sequencing, monitors thermal/voltage sensors, and drives PWM fans.

### 5.2 NPU Detection & Translation Profiles

- Every compliant NPU module includes a small **I2C/SMBus ID EEPROM** exposing its NPU Vendor/Device ID, power envelope, and memory channel map.
- At power-on, the Bridge Controller reads the EEPROM and loads the matching **Translation Profile** from onboard SPI flash.
- If a newer NPU is installed than the baseboard's flash contains, the host driver can push a signed/verified Translation Profile via a session request slot before attaching compute contexts.

### 5.3 Gen-1 vs. Gen-2 Implementation Path

- **Gen-1 (Initial Production / Dev Kit):** Implemented on a mid-range **FPGA** with hardened PCIe Gen5/6 SERDES (e.g., AMD Kintex/Versal or Altera Agilex 5/7). Allows rapid iteration of UNCP RTL and translation profiles in the field via flash updates.
- **Gen-2 (Volume Cost Optimization):** Once UNCP v1.0 stabilizes, harden the Bridge Controller into a low-cost **mature-node ASIC** (e.g., 12nm/16nm/22nm) with an embedded RISC-V control cluster to cut per-board BOM cost dramatically.

---

## 6. Host Software Stack

The universal protocol collapses host software maintenance to **one open-source stack**:

```text
+---------------------------------------------------------------+
|  Applications & Runtimes                                      |
|  llama.cpp (ggml-uncp)  |  vLLM  |  ONNX Runtime  |  PyTorch  |
+-----------------------------+---------------------------------+
                              |
+-----------------------------v---------------------------------+
|  libuncp (User-Space C/C++ Library, MIT/Apache-2.0)           |
|  - Buffer & KV-cache allocator   - Graph builder / partitioner|
|  - Direct user-mode slot/event mapping (optional)           |
+-----------------------------+---------------------------------+
                              |
+-----------------------------v---------------------------------+
|  Universal OS Kernel Driver (Open-Source)                     |
|  - Linux: drivers/accel/uncp  (/dev/accel/accelX, GPL-2.0)    |
|  - Windows: WDF Kernel Driver (signed)                        |
|  - Enumerates PCIe Class 0x12 + UNCP VSEC                     |
+-----------------------------+---------------------------------+
                              |
                CopprLink / USB4 (UNCP Wire)
```

---

## 7. Staged Prototyping & Ecosystem Validation Roadmap

| Phase | Goal | Hardware Required | Key Deliverable |
| :--- | :--- | :--- | :--- |
| **Phase 0: Virtual Bring-Up** | Prove UNCP wire protocol, driver, and `llama.cpp` integration before touching hardware. | None (QEMU on Linux) | Virtual PCIe `0x12` UNCP device in QEMU + Linux `drivers/accel/uncp` + `libuncp` + `ggml-uncp` running a real model on emulated device memory. |
| **Phase 1: FPGA Link & Protocol Bench** | Validate CopprLink/PCIe DMA, BAR0 session/slot bootstrap, and basic matrix kernels. | OTS PCIe Gen5 FPGA dev kit + CopprLink HBA/cable | Bridge RTL on FPGA executing region-registered DMA and `EXEC_COMMAND` graph requests from host `libuncp`. |
| **Phase 2: Initial MNCP ATX Baseboard** | Validate full commodity-PC peripheral experience (ATX PSU, case, cooler, replaceable RAM). | Custom ATX Baseboard + FPGA Bridge + Gen-1 FPGA or partnered NPU module | Working ATX peripheral running `llama.cpp` over CopprLink and USB4 with automatic `PS_ON#` wake. |
| **Phase 3: Open Standard & Ecosystem** | Enable third-party NPU modules and baseboards. | Compliance test suite + reference kits | Published UNCP v1.0 & Baseboard Mechanical/Electrical Specs; third-party Translation Profiles; optional Gen-2 Bridge ASIC. |

---

## 8. Open Design Decisions for v0.2

1. **Internal Bridge-to-NPU Fabric:** Standardize on internal **PCIe Gen5 x8/x16** (maximizes compatibility with existing third-party accelerator dies/FPGAs) vs. a custom high-efficiency **AXI / UCIe** chip-to-chip link.
2. **Rev 1 Memory Standard:** Commit Rev 1 reference baseboard to **JEDEC SOCAMM2** (smaller ATX footprint, lower power, simpler cooling) vs. **DDR5 RDIMM/MRDIMM** (broadest retail availability today).
3. **PCIe Vendor/Subclass Registration:** Reserve a formal PCI-SIG Vendor ID and propose a standardized Processing Accelerator (`0x12`) Subclass/ProgIF for UNCP.
4. **Optional P2P NVMe Slot:** Decide whether the Rev 1 baseboard includes a host-enumerated M.2 NVMe slot behind a PCIe switch for direct peer-to-peer weight loading.
5. **USB4 Surprise-Removal Semantics:** Define exact driver/controller timeout and fence-cancellation behavior for hot-unplug events.

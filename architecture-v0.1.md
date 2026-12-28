<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# MNCP & Universal Neural Compute Protocol (UNCP) — Architecture v0.1

*Draft Architectural Specification — Companion to [spec.md](spec.md)*

---

## 1. System Overview

The Modular Neural Compute Platform (MNCP) is a **host-attached, dumb neural compute peripheral** built on standard ATX/E-ATX PC hardware (off-the-shelf PC case, ATX PSU, PC cooling, and commodity replaceable memory).

To decouple host software from NPU silicon and eliminate the need for an embedded OS on the peripheral, all host-to-peripheral communication uses the **Universal Neural Compute Protocol (UNCP)**—an NVMe-inspired PCIe command-queue and DMA protocol terminated by an onboard **Bridge Controller** on the peripheral baseboard.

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
|  | - UNCP SQ/CQ Queue Engine   |  | 5VSB/ |   - Standard ATX Case  |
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
- **Transport-Agnostic Framing Note:** UNCP command packets (64-byte SQEs / 16-byte CQEs) are self-contained so a thin framing layer over USB4-networking or RDMA can be added later for host OSes (e.g., Apple Silicon macOS) that restrict raw third-party PCIe DMA.

---

## 4. Universal Neural Compute Protocol (UNCP v0.1)

UNCP borrows the proven queue-and-doorbell architecture of **NVMe** and **HSA AQL** and pairs it with portable tensor/graph execution primitives.

### 4.1 PCIe Identification & Classification

- **PCIe Base Class:** `0x12` (*Processing Accelerators*)
- **Subclass / ProgIF:** Defined UNCP identifier (e.g., `0x1200` with a **PCIe Vendor-Specific Extended Capability [VSEC]** advertising `"UNCP"` signature and protocol version `0x0001` until an official PCI-SIG subclass is assigned).
- **BAR0:** Memory-mapped register space (4 KB minimum, 64-bit prefetchable/non-prefetchable as appropriate) for controller setup, status, and queue doorbells.

### 4.2 BAR0 Register Map (Summary)

| Offset | Size | Name | Access | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0x00` | 8B | `CAP` | RO | Controller capabilities (max queue entries, doorbell stride, timeout, page sizes) |
| `0x08` | 4B | `VS` | RO | UNCP specification version (`0x000100` for v0.1) |
| `0x0C` | 4B | `INTMS` / `INTMC` | RW | Interrupt mask set / clear (fallback when MSI-X is disabled) |
| `0x14` | 4B | `CC` | RW | Controller configuration (`EN` enable, `CSS` command set, `SHN` shutdown) |
| `0x1C` | 4B | `CSTS` | RO | Controller status (`RDY` ready, `CFS` fatal status, `SHST` shutdown status, `NPU_RDY`) |
| `0x24` | 4B | `AQA` | RW | Admin Queue attributes (ASQ/ACQ depth) |
| `0x28` | 8B | `ASQ` | RW | Admin Submission Queue base physical/IOVA address |
| `0x30` | 8B | `ACQ` | RW | Admin Completion Queue base physical/IOVA address |
| `0x40` | 4B | `NPU_STAT` | RO | Socket presence, NPU ID valid, active Translation Profile ID |
| `0x44` | 4B | `THERM` | RO | Live temperatures (NPU, memory, VRM, Bridge) and throttle flags |
| `0x48` | 4B | `PWR` | RO | Live board/NPU power draw (mW) and configured TDP limit |
| `0x1000+` | 4B × N | `DOORBELL[q]` | WO | Submission Queue `q` Tail and Completion Queue `q` Head doorbells |

### 4.3 Queue Model & Wire Structures

- **Admin Queue (Queue 0):** Single SQ/CQ pair for `IDENTIFY`, I/O queue creation/deletion, profile management, and async event requests.
- **I/O Queues (Queues 1..N):** Multiple independent SQ/CQ pairs residing in host RAM, enabling lockless multi-threaded submission, separate DMA vs. Compute priority queues, and MSI-X vector affinity.

#### Submission Queue Entry (SQE — 64 Bytes, Little-Endian)

```c
struct uncp_sqe {
    uint8_t  opcode;      // Command opcode (Admin or I/O)
    uint8_t  flags;       // Bits [1:0] fuse/chain, [7:2] priority/hint
    uint16_t cid;         // Command ID (echoed in CQE)
    uint32_t ctx_id;      // Execution context / fence domain ID
    uint64_t dst_handle;  // Device buffer handle or target address
    uint64_t src_handle;  // Source handle / host SGL physical address
    uint64_t param_addr;  // Optional inline-ext or host parameter buffer SGL
    uint32_t length;      // Transfer byte count or op tensor/graph byte size
    uint32_t cdw10;       // Opcode-specific (e.g., dtype, dims, flags)
    uint32_t cdw11;       // Opcode-specific
    uint32_t cdw12;       // Opcode-specific
    uint32_t cdw13;       // Opcode-specific
    uint32_t cdw14;       // Opcode-specific
    uint32_t cdw15;       // Opcode-specific
};
```

#### Completion Queue Entry (CQE — 16 Bytes, Little-Endian)

```c
struct uncp_cqe {
    uint64_t result;      // Return value (e.g., allocated buffer_handle or graph_handle)
    uint16_t sq_head;     // Updated SQ head pointer
    uint16_t sq_id;       // SQ identifier
    uint16_t cid;         // Completed Command ID
    uint16_t status;      // Bit 0: Phase Tag; Bits [15:1]: UNCP Status Code
};
```

### 4.4 `IDENTIFY` Capability Descriptor

Issued on Admin Queue (`OP_ADMIN_IDENTIFY`) during driver probe. Returns a 4 KB page describing:

- **Board & Bridge Identity:** Bridge vendor/device ID, firmware version, hardware link width/speed.
- **Active NPU Identity:** Detected NPU vendor/device ID, socket/module revision, active Translation Profile ID and version.
- **Memory Topology:** Total local RAM (bytes), available RAM, ECC status, number of channels, theoretical & measured sustained local bandwidth (GB/s).
- **Compute Capabilities:**
  - Supported numerical formats bitmask (`FP32`, `BF16`, `FP16`, `FP8_E4M3`, `FP8_E5M2`, `INT8`, `INT4`, `MXFP4`, `GGUF_Q4_K`, `GGUF_Q8_0`, etc.).
  - Supported operator profile flags (e.g., `UNCP_LLM_V1`, `TOSA_V1`, `STABLEHLO_SUBSET`).
  - Maximum compiled graph nodes, scratchpad/SRAM size, and max tensor rank.
- **Thermal & Power Envelope:** Nominal TDP, max TDP, thermal throttle threshold, and current fan/cooling status.

### 4.5 Memory & DMA Command Set

| Opcode | Name | Description |
| :--- | :--- | :--- |
| `0x10` | `OP_MEM_ALLOC` | Allocate contiguous or paged local NPU memory; returns `buffer_handle` in CQE. |
| `0x11` | `OP_MEM_FREE` | Release `buffer_handle`. |
| `0x12` | `OP_DMA_H2D` | Scatter-gather DMA from host SGL/PRP list into `buffer_handle + offset`. |
| `0x13` | `OP_DMA_D2H` | Scatter-gather DMA from `buffer_handle + offset` into host SGL/PRP list. |
| `0x14` | `OP_MEM_COPY_D2D` | Local device-to-device copy / KV-cache page compaction (no host traffic). |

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
   - `OP_GRAPH_COMPILE`: Host submits a compact DAG of UNCP/TOSA/GGML operators referencing tensor shapes and dtypes. The Bridge Controller's translation layer lowers the DAG into NPU-native microcode/commands and returns a persistent `graph_handle`.
   - `OP_GRAPH_EXEC`: Host submits a **single 64-byte SQE** referencing `graph_handle` and a small runtime argument table (e.g., token position, KV-cache page table, input/output buffer handles) to execute an entire transformer block or full forward pass in one doorbell ring.
   - **Graceful Fallback:** If an NPU/profile does not support a specific operator in a graph, `OP_GRAPH_COMPILE` returns `STATUS_UNSUPPORTED_OP` with the offending node index so the host runtime (`llama.cpp` / ONNX) can partition that op back to the host CPU without failing the entire model.

### 4.7 Synchronization, Errors & Recovery

- **Fences & Barriers:** `flags` bit in SQE enforces in-order execution within an I/O queue; explicit `OP_FENCE` synchronizes across DMA and Compute queues.
- **Async Events:** Standard NVMe-style `OP_ASYNC_EVENT_REQ` posted by the driver allows the Bridge Controller to push immediate notifications for thermal throttling, ECC uncorrectable errors, or power-envelope changes.
- **Recovery:** Supports PCIe Function-Level Reset (**FLR**) and Controller Reset (`CC.EN = 0`) to cleanly abort hung NPU kernels without power-cycling the ATX PSU.

---

## 5. Bridge Controller & Translation Profile Architecture

The Bridge Controller is the **core intellectual property and hardware wedge** of MNCP. Placing protocol translation on the baseboard keeps NPU silicon simple and makes existing FPGAs or third-party accelerators immediately UNCP-compliant.

### 5.1 Internal Functional Blocks

1. **PCIe Endpoint & Multi-Channel DMA Engine:** Terminates CopprLink (PCIe Gen5/6) or USB4 tunneled PCIe; fetches SQEs, writes CQEs, raises MSI-X, and executes scatter-gather DMA.
2. **UNCP Queue & Context Processor:** Manages Admin/I/O ring buffers, `buffer_handle` memory tables, and fence dependencies.
3. **Graph Lowering & Dispatch Engine:** Parses `OP_GRAPH_COMPILE` DAGs and invokes the active Translation Profile to emit NPU-native command streams.
4. **NPU Translation Profile & Internal Fabric Master:** Speaks the internal Bridge-to-NPU bus (e.g., PCIe/AXI/chip-to-chip) to dispatch work and DMA weight buffers to/from the NPU.
5. **Board Supervisor (MCU / Soft Core):** Reads socket ID EEPROM over I2C/SMBus at boot, controls ATX `PS_ON#` and VRM sequencing, monitors thermal/voltage sensors, and drives PWM fans.

### 5.2 NPU Detection & Translation Profiles

- Every compliant NPU module includes a small **I2C/SMBus ID EEPROM** exposing its NPU Vendor/Device ID, power envelope, and memory channel map.
- At power-on, the Bridge Controller reads the EEPROM and loads the matching **Translation Profile** from onboard SPI flash.
- If a newer NPU is installed than the baseboard's flash contains, the host driver can push a signed/verified Translation Profile via `OP_PROFILE_LOAD` on the Admin Queue before initializing I/O queues.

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
|  - Direct user-mode doorbell/queue mapping (optional)         |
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
| **Phase 1: FPGA Link & Protocol Bench** | Validate CopprLink/PCIe DMA, BAR0, SQ/CQ doorbells, and basic matrix kernels. | OTS PCIe Gen5 FPGA dev kit + CopprLink HBA/cable | Bridge RTL on FPGA executing `OP_DMA_H2D` and `OP_GEMM` / `OP_GRAPH_EXEC` from host `libuncp`. |
| **Phase 2: Initial MNCP ATX Baseboard** | Validate full commodity-PC peripheral experience (ATX PSU, case, cooler, replaceable RAM). | Custom ATX Baseboard + FPGA Bridge + Gen-1 FPGA or partnered NPU module | Working ATX peripheral running `llama.cpp` over CopprLink and USB4 with automatic `PS_ON#` wake. |
| **Phase 3: Open Standard & Ecosystem** | Enable third-party NPU modules and baseboards. | Compliance test suite + reference kits | Published UNCP v1.0 & Baseboard Mechanical/Electrical Specs; third-party Translation Profiles; optional Gen-2 Bridge ASIC. |

---

## 8. Open Design Decisions for v0.2

1. **Internal Bridge-to-NPU Fabric:** Standardize on internal **PCIe Gen5 x8/x16** (maximizes compatibility with existing third-party accelerator dies/FPGAs) vs. a custom high-efficiency **AXI / UCIe** chip-to-chip link.
2. **Rev 1 Memory Standard:** Commit Rev 1 reference baseboard to **JEDEC SOCAMM2** (smaller ATX footprint, lower power, simpler cooling) vs. **DDR5 RDIMM/MRDIMM** (broadest retail availability today).
3. **PCIe Vendor/Subclass Registration:** Reserve a formal PCI-SIG Vendor ID and propose a standardized Processing Accelerator (`0x12`) Subclass/ProgIF for UNCP.
4. **Optional P2P NVMe Slot:** Decide whether the Rev 1 baseboard includes a host-enumerated M.2 NVMe slot behind a PCIe switch for direct peer-to-peer weight loading.
5. **USB4 Surprise-Removal Semantics:** Define exact driver/controller timeout and fence-cancellation behavior for hot-unplug events.

<!-- SPDX-License-Identifier: Community-Spec-1.0 -->

# Universal Neural Compute Protocol (UNCP) — Binary Wire Specification v0.3

**Status:** Stage 2C (`v0.3` — Parameterized RoPE Scaling Extension over Stage 2B `v0.2` Baseline; Software & Independent Conformance Target; Physical Hardware Validation Pending Gates 4–5)
**Traceability:** [docs/traceability-matrix.md](docs/traceability-matrix.md) | [docs/vendor-implementation-guide.md](docs/vendor-implementation-guide.md) | [docs/model-graph-audit.md](docs/model-graph-audit.md) | [prd-prototype.md](prd-prototype.md) | [architecture-v0.1.md](architecture-v0.1.md) | [prototype-roadmap.md](prototype-roadmap.md)

All wire structures are **little-endian**, naturally aligned, and explicitly padded so C compilers and FPGA/RTL decoders agree on every byte offset without compiler-specific packing attributes.

### Normative Governance
- The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHALL**, **SHALL NOT**, **SHOULD**, **SHOULD NOT**, **RECOMMENDED**, **MAY**, and **OPTIONAL** in this document are to be interpreted as described in RFC 2119.
- **Ambiguity Resolution Rule:** Every ambiguity discovered during reference emulator, kernel driver, runtime, conformance suite, or RTL implementation **MUST** result in an explicit normative clarification in this specification rather than an undocumented implementation convention.
- **Interoperability Goal:** Independent third-party hardware and software implementations **MUST** be able to interoperate solely from this specification without inspecting any reference implementation's source code.

### Evidence Category Boundaries
| Evidence Category | What It Establishes | Current Stage 2C (C0) Status |
| :--- | :--- | :--- |
| **Analytical model** | Behavior under stated mathematical assumptions | Complete (`conformance/fallback_model.py`, Sim 1–6 equations) |
| **Simulation** | Behavior under modeled link/thermal/PDN/fallback conditions | Complete (`sims/`, calibrated/held-out validated; not physical silicon perf) |
| **Emulator verification** | Functional correctness of virtual C11 implementation | Complete (`build/uncp-devd`, `build/uncp_vertical_slice`, `driver/linux/uncp_accel.ko` compile) |
| **Independent conformance** | Agreement with normative spec via independent fixtures & FP64 oracles | Complete (15 ABI structs, 15 `UNCP_LLM_V1` ops, 16 Wave D categories, 10/10 mutants killed) |
| **Physical validation** | Real silicon TLP drain, IOMMU/ATS/DPC, USB4 PHY, throughput, power, thermal | **Pending Gates 4–5** (explicitly not established by software/emulator tests) |

---

## 1. Scope, Platform Independence & Changes from v0.1

UNCP v0.3 is a **platform-independent, vendor-neutral** accelerator wire protocol. It does **not** require replicating the MNCP Gen-1 reference motherboard:
- **Silicon & Bridge Topology:** Implementations **MAY** use a discrete FPGA/ASIC bridge + socketed/mezzanine compute module, or a **monolithic integrated controller** (`transport_caps.INTEGRATED_CONTROLLER = 1`) with no internal fabric.
- **Memory Architecture:** Implementations **MAY** use DDR5 RDIMM/UDIMM/CUDIMM, MRDIMM, LPDDR5X/SOCAMM2, HBM3/HBM3E/HBM4, GDDR6/GDDR7, host-shared unified memory, or SRAM-only pools.
- **Host Transports & Form Factors:** Implementations **MAY** attach over native PCIe (add-in card, CopprLink, OCuLink), tunneled PCIe (USB4 / Thunderbolt), or future coherent/fabric extensions (`COHERENT_FABRIC_EXT`), with passive, air, AIO, or direct-liquid cooling.
- **Capability-Discovery Mandate:** Host drivers and runtimes **MUST** discover and negotiate memory type/channels/alignment, bridge topology, supported op profiles, numerical dtypes, transport mode, and optional power/thermal sensors dynamically via `VSEC`, `CAP`, and `IDENTIFY`, and **MUST NOT** hardcode MNCP reference-platform constants. (See **Appendix A** for the non-normative MNCP Gen-1 EVT Reference Profile.)

### Breaking Fixes Relative to Draft v0.1
1. **`BAR0` `INTMS` / `INTMC` Split:** v0.1 listed `INTMS` and `INTMC` at the same offset `0x0C`. v0.2 assigns **`INTMS` to `0x000C`** (RW1S) and **`INTMC` to `0x0010`** (RW1C).
2. **Exact 64-Byte `struct uncp_sqe`:** v0.1 summed to 60 bytes because `length` was `uint32_t`. v0.2 widens **`length` to `uint64_t`** at `0x20..0x27`, making `struct uncp_sqe` an exact, naturally aligned **64 bytes**.

---

## 2. PCIe Enumeration, VSEC & Interrupt Model

### 2.1 PCIe Identification
- **Base Class:** `0x12` (*Processing Accelerators*)
- **Subclass / ProgIF:** `0x00` / `0x00`
- **BAR0:** 64-bit Non-Prefetchable MMIO, minimum size **`16 KB` (`0x4000`)**.

### 2.2 PCIe Vendor-Specific Extended Capability (VSEC — 24 Bytes)
Located in PCIe Extended Configuration Space (`0x100..0xFFF`). Drivers **must** verify `magic == 0x50434E55` (`"UNCP"`) and `(spec_version >> 8) == 0x000003` before binding.

| Offset | Size | Field | Value / Description |
| :--- | :---: | :--- | :--- |
| `0x00` | 2B | `pcie_ext_cap_id` | `0x000B` (PCI-SIG VSEC) |
| `0x02` | 2B | `cap_ver_next` | `[3:0]` Cap Version (`0x1`), `[15:4]` Next Capability Offset |
| `0x04` | 4B | `vsec_hdr` | `[15:0] vsec_id = 0x554E`, `[19:16] vsec_rev = 0x3`, `[31:20] vsec_len = 0x018` |
| `0x08` | 4B | `magic` | `0x50434E55` (`"UNCP"` in ASCII little-endian) |
| `0x0C` | 4B | `spec_version` | `0x00000300` (Major `0`, Minor `3`, Patch `0`; `vsec_rev = 0x3`) |
| `0x10` | 4B | `bar_map` | `[2:0]` Control/Doorbell BAR index (`0` = BAR0), `[31:3]` Reserved (`0`) |
| `0x14` | 4B | `transport_caps` | Bit 0: `NATIVE_PCIE`; Bit 1: `TUNNELED_PCIE` (USB4/TB); Bit 2: `SURPRISE_REMOVAL_SAFE`; Bit 3: `FLR_SUPPORTED`; Bit 4: `COHERENT_FABRIC_EXT`; Bit 5: `INTEGRATED_CONTROLLER` (`1`=monolithic, `0`=discrete bridge); `[31:6]` Reserved (`0`) |

```c
struct uncp_vsec {
    uint16_t pcie_ext_cap_id;
    uint16_t cap_ver_next;
    uint32_t vsec_hdr;
    uint32_t magic;
    uint32_t spec_version;
    uint32_t bar_map;
    uint32_t transport_caps;
};
_Static_assert(sizeof(struct uncp_vsec) == 24, "uncp_vsec must be 24 bytes");
```

### 2.3 Interrupt Model
- **MSI-X (Primary):** Minimum 2 vectors; recommended `>= 17` vectors (Vector `0` = Admin CQ & Async Events; Vectors `1..N` = I/O CQs).
- **INTx Fallback:** Supported only when MSI-X is disabled, controlled via `INTMS` (`0x000C`) and `INTMC` (`0x0010`).

---

## 3. BAR0 Register Map & Bitfields

All BAR0 registers are little-endian. 64-bit registers support either a single 64-bit MMIO access or two 32-bit accesses (low dword first, high dword second). Reserved bits read as `0` and must be preserved or written as `0`.

| Offset | Size | Name | Access | Reset | Description |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `0x0000` | 8B | `CAP` | RO | HW | Controller capabilities |
| `0x0008` | 4B | `VS` | RO | `0x00000300` | UNCP version (`0.3.0`) |
| `0x000C` | 4B | `INTMS` | RW1S | `0` | Interrupt mask set (bit `i` masks vector `i`) |
| `0x0010` | 4B | `INTMC` | RW1C | `0` | Interrupt mask clear (write `1` to unmask) |
| `0x0014` | 4B | `CC` | RW | `0` | Controller configuration |
| `0x0018` | 4B | `RSVD0` | RO | `0` | Reserved |
| `0x001C` | 4B | `CSTS` | RO | `0` | Controller status |
| `0x0020` | 4B | `NSSR` | RW | `0` | Subsystem reset (`0x50434E55` triggers reset) |
| `0x0024` | 4B | `AQA` | RW | `0` | Admin Queue attributes (`ASQS`, `ACQS`) |
| `0x0028` | 8B | `ASQ` | RW | `0` | Admin SQ base physical/IOVA address (4 KB aligned) |
| `0x0030` | 8B | `ACQ` | RW | `0` | Admin CQ base physical/IOVA address (4 KB aligned) |
| `0x0038` | 8B | `LINK_STAT` | RO | HW | Host link, internal fabric, and Bridge SRAM watermark |
| `0x0040` | 4B | `NPU_STAT` | RO | HW | NPU socket presence, EEPROM validity, profile ID |
| `0x0044` | 4B | `THERM` | RO | HW | Live temperatures (`[7:0] NPU`, `[15:8] Mem`, `[23:16] VRM`, `[31:24] Bridge` in °C; `0xFE` = sensor not present, `0xFF` = sensor fault) |
| `0x0048` | 4B | `PWR_NOW` | RO | HW | Live total board power in mW (`uint32_t`) |
| `0x004C` | 4B | `PWR_CAP` | RO | HW | Active NPU TDP limit in mW (`uint32_t`) |
| `0x0050` | 4B | `THROT_STAT` | RO | `0` | Throttle flags, `AUX_PWR_FAULT`, and primary fan RPM |
| `0x0054` | 4B | `FAULT_CODE` | RO | `0` | Latched fatal error code (valid when `CSTS.CFS == 1`) |
| `0x0058` | 4B | `DEV_GEN` | RO | `1` | Monotonic device reset generation counter (never `0`) |
| `0x1000+` | 4B × 2N | `DOORBELL` | WO | `0` | Queue Tail/Head doorbells |

### 3.1 Key Register Bitfields

- **`CAP` (`0x0000`, 8B RO):**
  - `[15:0] MQES`: Maximum Queue Entries Supported (`0`-based; e.g., `4095` = `4096` entries).
  - `[16] CQR`: Contiguous Queues Required (`1` = physically contiguous queues required).
  - `[23:17] RSVD`
  - `[31:24] TO`: Timeout in `500 ms` units for `CC.EN` -> `CSTS.RDY` transition (e.g., `20` = `10 s`).
  - `[35:32] DSTRD`: Doorbell stride (`0` = 4-byte stride).
  - `[36] FLRS`: Function-Level Reset supported (`1`).
  - `[37] SRMS`: Hot-plug / tunneled-PCIe surprise-removal safe (`1`).
  - `[38] ATOMIC_CQE16`: `1` = Device supports optional single 16-byte aligned CQE publication (see `CC.EN_ATOMIC_CQE16` and §4.6.3).
  - `[39] RSVD`
  - `[43:40] MPSMIN`: Minimum host page size (`2^(12 + MPSMIN)`, `0` = 4 KB).
  - `[47:44] MPSMAX`: Maximum host page size (`2^(12 + MPSMAX)`).
  - `[63:48] MAX_QUEUES`: Maximum number of I/O SQ/CQ pairs (`>= 16`).

- **`CC` (`0x0014`, 4B RW):**
  - `[0] EN`: Controller Enable (`0 -> 1` starts controller; `1 -> 0` resets queues).
  - `[3:1] RSVD`
  - `[6:4] CSS`: Command Set (`000b` = `UNCP_LLM_V1`).
  - `[10:7] MPS`: Host Memory Page Size (`2^(12 + MPS)`; `0` = 4 KB).
  - `[13:11] AMS`: Arbitration Mechanism (`000b` = Round Robin).
  - `[15:14] SHN`: Shutdown Notification (`00b` = None, `01b` = Normal, `10b` = Abrupt).
  - `[19:16] IOSQES`: I/O SQ Entry Size (`log2`, **must be `6`** for 64B).
  - `[23:20] IOCQES`: I/O CQ Entry Size (`log2`, **must be `4`** for 16B).
  - `[24] EN_ATOMIC_CQE16`: Enable single 16B CQE write (Reset `0`; host **MAY** set `1` **ONLY** when `CAP.ATOMIC_CQE16 == 1` AND the host root complex guarantees non-tearing 16-byte aligned DMA writes).
  - `[31:25] RSVD`

- **`CSTS` (`0x001C`, 4B RO):**
  - `[0] RDY`: Ready (`1` when `CC.EN == 1` and queues are operational; `0` after `CC.EN = 0`).
  - `[1] CFS`: Controller Fatal Status (`1` on unrecoverable fault; inspect `FAULT_CODE`).
  - `[3:2] SHST`: Shutdown Status (`00b` = Normal, `01b` = In Progress, `10b` = Complete).
  - `[4] NPU_RDY`: `1` when the accelerator execution engine is initialized and ready (on integrated monolithic controllers without a separate internal fabric, asserted once controller init completes).
  - `[5] LINK_TUNNELED`: `1` when active host transport is tunneled/hot-pluggable (e.g., USB4/TB); `0` when native PCIe.
  - `[6] SURPRISE_RST`: `1` if the device recovered from a prior hot-plug or tunneled-PCIe surprise removal without cycling main power (cleared by `CC.EN 0 -> 1`).
  - `[31:7] RSVD`

- **`AQA` (`0x0024`, 4B RW):**
  - `[11:0] ASQS`: Admin SQ size (`0`-based, min `1` = 2 entries, max `4095`).
  - `[15:12] RSVD`
  - `[27:16] ACQS`: Admin CQ size (`0`-based, min `1` = 2 entries, max `4095`).
  - `[31:28] RSVD`

- **`LINK_STAT` (`0x0038`, 8B RO):**
  - `[3:0] HOST_GEN`: Host PCIe generation (`3..7+` for Gen3–Gen7+).
  - `[9:4] HOST_WIDTH`: Host active lanes (`1..32`).
  - `[10] HOST_IS_TUNNELED`: `1` = tunneled PCIe (e.g., USB4/TB), `0` = native PCIe.
  - `[14:11] INT_GEN`: Internal Bridge↔Compute PCIe generation (`0` if `INTEGRATED_CONTROLLER == 1`).
  - `[20:15] INT_WIDTH`: Internal Bridge↔Compute lanes (`0` if `INTEGRATED_CONTROLLER == 1`).
  - `[21] INT_UP`: `1` = Internal link in `L0` (always `1` if `INTEGRATED_CONTROLLER == 1`).
  - `[31:22] RSVD`
  - `[63:32] BRIDGE_SRAM_FREE_4K`: Free controller/bridge queue/descriptor SRAM in 4 KB pages.

- **`NPU_STAT` (`0x0040`, 4B RO):**
  - `[0] PRESENT`: `1` = Compute engine/module present (always `1` if `INTEGRATED_CONTROLLER == 1`).
  - `[1] EEPROM_OK`: `1` = ID EEPROM valid (always `1` if `INTEGRATED_CONTROLLER == 1`).
  - `[2] PROFILE_OK`: `1` = Active Translation Profile or native firmware loaded.
  - `[3] ECC_ACTIVE`: `1` = Local memory ECC/RAS enabled.
  - `[15:4] RSVD`
  - `[31:16] PROFILE_ID`: Active Translation Profile ID (`0` if native integrated).

- **`THROT_STAT` (`0x0050`, 4B RO):**
  - `[0] NPU_THERM_THROT`, `[1] MEM_THERM_THROT`, `[2] VRM_THERM_THROT`, `[3] PWR_CAP_THROT`.
  - `[4] AUX_PWR_FAULT`: `1` = Auxiliary/external power rail missing or under-voltage (`0` whenever `identify.pwr_caps_flags.AUX_PWR_MONITORED == 0`).
  - `[5] FAN_FAULT`: `1` = Active cooling tach fault (`0` whenever `identify.fan_count == 0`).
  - `[15:6] RSVD`
  - `[31:16] PRIMARY_FAN_RPM`: Primary fan/pump RPM (`0` if passive/liquid-unmonitored).

- **`FAULT_CODE` (`0x0054`, 4B RO):**
  - Latched fatal error code when `CSTS.CFS == 1`: `0x0000` = None, `0x0001` = `FAULT_NPU_WATCHDOG`, `0x0002` = `FAULT_ECC_UE`, `0x0003` = `FAULT_INVALID_DOORBELL`, `0x0004` = `FAULT_DMA_FATAL`, `0x0005` = `FAULT_AUX_PWR_LOSS`.

- **`DEV_GEN` (`0x0058`, 4B RO):**
  - Monotonic 32-bit device reset generation counter. Initialized to `1` on cold power-on; incremented by `1` (wrapping `0xFFFFFFFF -> 1`, never `0`) on every `CC.EN` `1 -> 0` reset, `NSSR`, PCIe FLR, or USB4 surprise-removal recovery.

- **`DOORBELL` (`0x1000+`, 4B WO):**
  - Queue `y` (`0` = Admin, `1..N` = I/O):
    - `SQ[y]` Tail Doorbell offset = `0x1000 + (2 * y) * (4 << CAP.DSTRD)`
    - `CQ[y]` Head Doorbell offset = `0x1000 + (2 * y + 1) * (4 << CAP.DSTRD)`
  - **Modular Advancement Legality (`Q0.1`):**
    - For `SQ[y]` of depth `D` (`2 <= D <= CAP.MQES + 1`), let `free_slots = (D - 1) - ((old_tail - sq_head) mod D)` and `delta = (new_tail - old_tail) mod D`. A `SQ[y].Tail` write is legal iff `new_tail < D` and `delta <= free_slots` (`delta == 0` is a no-op).
    - For `CQ[y]` of depth `D_cq`, let `pending_cqes = (cq_tail - old_cq_head) mod D_cq` and `delta_cq = (new_cq_head - old_cq_head) mod D_cq`. A `CQ[y].Head` write is legal iff `new_cq_head < D_cq` and `delta_cq <= pending_cqes` (`delta_cq == 0` is a no-op).
  - Any out-of-range index (`>= D`), illegal wraparound advancement (`delta > free_slots` or `delta_cq > pending_cqes`), inactive/non-existent queue ID, or out-of-aperture doorbell write **MUST NOT** index past or corrupt the ring; the device **MUST** ignore the illegal write, latch `FAULT_INVALID_DOORBELL` (`0x0003`) in `FAULT_CODE`, set `CSTS.CFS = 1`, and emit a critical `NPU_FAULT` async event if an `OP_ADMIN_ASYNC_EVENT_REQ` is pending.
  - Reading a doorbell returns undefined values (`0` recommended).

---

## 4. Queue Mechanics, 64B SQE, 16B CQE & 16B SGL

### 4.1 Ring Mechanics (`Q0.1`)
- Queue depth `D` **MUST** satisfy `2 <= D <= CAP.MQES + 1` (both power-of-two and non-power-of-two depths `D` are supported; all ring index arithmetic uses exact modulo `D`, never bitmasking `& (D - 1)` unless `D` is verified power-of-two). Host-allocated queues are physically contiguous (`CAP.CQR = 1`) and 4 KB aligned.
- **Modular Ownership & Full/Empty Disambiguation:**
  - **Empty:** `head == tail`.
  - **Full:** `(tail + 1) mod D == head` (maximum `D - 1` occupied entries).
  - **Device-Owned (Occupied) SQ Slots:** `{(sq_head + k) mod D : 0 <= k < ((sq_tail_obs - sq_head) mod D)}`.
  - **Host-Owned (Reusable) SQ Slots:** Strictly `[old_sq_head .. new_sq_head) (mod D)` released by CQE `sq_head` updates, plus any never-submitted free slots ahead of `sq_tail`.
- **Out-of-Order Execution Slot Reuse Guard:** `sq_head` (echoed in `cqe.sq_head`) **MUST** advance contiguously only past slots whose 64-byte SQEs have been fetched and snapshotted into device-internal storage (§4.7). Out-of-order completion of a later slot **MUST NOT** advance `sq_head` past an unfetched earlier slot.
- **CQ Backpressure:** When target `CQ[y]` is full (`(cq_tail + 1) mod D_cq == cq_head`), the device **MUST NOT** overwrite unconsumed CQEs; it **MUST** stall CQE publication and backpressure bound SQs until the host advances `DOORBELL.CQ[y].Head`.
- **Phase Tag:** CQs initialize to all-zeros in host RAM. The controller writes `Phase = 1` on the first pass (`0..D-1`) and inverts `Phase` (`1 -> 0 -> 1`) on every wrap-around. The host detects new completions when `(cqe.status & 1) == expected_phase`.

### 4.2 Submission Queue Entry (`struct uncp_sqe` — 64 Bytes)

| Offset | Size | Field | Description |
| :--- | :---: | :--- | :--- |
| `0x00` | 1B | `opcode` | Admin (`0x00–0x0F`), Memory/DMA (`0x10–0x1F`), `UNCP_LLM_V1` (`0x20–0x2F`), Graph/Sync (`0x30–0x3F`) |
| `0x01` | 1B | `flags` | `[0] FENCE` (drain prior queue ops before start), `[1] SGL_IN_PARAM` (`param_addr` is SGL), `[2] SRC_IS_SGL`, `[3] DST_IS_SGL`, `[5:4] PRIO` (`0`=Normal, `1`=High, `2`=Urgent), `[7:6] RSVD` |
| `0x02` | 2B | `cid` | Command ID (unique per in-flight queue entry; echoed in CQE) |
| `0x04` | 4B | `ctx_id` | Execution context ID (`0` for Admin commands) |
| `0x08` | 8B | `dst_handle` | Destination device `buffer_handle`, `graph_handle`, or host SGL IOVA |
| `0x10` | 8B | `src_handle` | Source device `buffer_handle` or host SGL IOVA |
| `0x18` | 8B | `param_addr` | Auxiliary host buffer/SGL IOVA or offset/argument pointer |
| `0x20` | 8B | `length` | Transfer byte length or payload size in bytes |
| `0x28` | 24B | `cdw10..cdw15` | Six 32-bit opcode-specific command dwords (`0x28, 0x2C, 0x30, 0x34, 0x38, 0x3C`) |

```c
struct uncp_sqe {
    uint8_t  opcode;
    uint8_t  flags;
    uint16_t cid;
    uint32_t ctx_id;
    uint64_t dst_handle;
    uint64_t src_handle;
    uint64_t param_addr;
    uint64_t length;
    uint32_t cdw10;
    uint32_t cdw11;
    uint32_t cdw12;
    uint32_t cdw13;
    uint32_t cdw14;
    uint32_t cdw15;
};
_Static_assert(sizeof(struct uncp_sqe) == 64, "uncp_sqe must be 64 bytes");
```

### 4.3 Completion Queue Entry (`struct uncp_cqe` — 16 Bytes)

```c
struct uncp_cqe {
    uint64_t result;
    uint16_t sq_head;
    uint16_t sq_id;
    uint16_t cid;
    uint16_t status;
};
_Static_assert(sizeof(struct uncp_cqe) == 16, "uncp_cqe must be 16 bytes");
```

- `status` layout: `[0] P` (Phase Tag), `[8:1] SC` (Status Code), `[11:9] SCT` (Status Code Type), `[13:12] RSVD`, `[14] M` (More), `[15] DNR` (Do Not Retry).

### 4.4 Scatter-Gather List Descriptor (`struct uncp_sgl_desc` — 16 Bytes)

Used for host DMA (`OP_DMA_H2D`, `OP_DMA_D2H`, `OP_GRAPH_COMPILE`, `OP_GRAPH_EXEC` args, `OP_ADMIN_IDENTIFY`, `OP_ADMIN_PROFILE_LOAD`).

```c
struct uncp_sgl_desc {
    uint64_t addr;
    uint32_t length;
    uint8_t  reserved[3];
    uint8_t  type_sub;
};
_Static_assert(sizeof(struct uncp_sgl_desc) == 16, "uncp_sgl_desc must be 16 bytes");
```

- `type_sub`: `[7:4]` = Descriptor Type, `[3]` = `SGL_LAST_DESC` (set on final descriptor of root/segment array), `[2:0]` = Subtype (`0x0` = Host Physical/IOVA Address):
  - `0x0`: `SGL_DATA_BLOCK` — Contiguous host DMA buffer (`addr`, `length > 0`).
  - `0x1`: `SGL_BIT_BUCKET` — Discard `length > 0` bytes on D2H or zero-fill on H2D (`addr` ignored).
  - `0x2`: `SGL_SEGMENT` — `addr` points to next array of `struct uncp_sgl_desc` of size `length` bytes (`length > 0`, multiple of 16).
  - `0x3`: `SGL_LAST_SEGMENT` — Final chained SGL array (`length > 0`, multiple of 16; no further `SEGMENT` descriptors permitted).
- **SGL Safety & Termination Rules:** `length == 0` on any SGL descriptor, `SGL_SEGMENT` chain depth `> 16`, or total descriptors `> 1024` fails immediately with `STATUS_SGL_INVALID` (`0x0109`, `DNR=1`). Parsing terminates when `accumulated_bytes == sqe.length` or `SGL_LAST_DESC` (`type_sub & 0x08`) is reached; if `accumulated_bytes != sqe.length` at termination, the command fails with `STATUS_DATA_XFER_ERR` (`DNR=1`).

### 4.5 `buffer_handle` Lifecycle, Isolation & Memory Safety
1. **Creation:** `OP_MEM_ALLOC` returns an opaque, non-zero 64-bit `buffer_handle` in `cqe.result` scoped to `(DEV_GEN, sqe.ctx_id)`. Handle `0` is permanently invalid.
2. **Alignment & Overflow-Safe Bounds:** Device allocations are rounded up to `mem_min_alloc_align` (`4096` bytes minimum; see Section 4.7.5). Every DMA/compute access **MUST** validate bounds using the overflow-safe formulation:
   `offset <= allocated_size && length <= allocated_size - offset`
   Any failure **MUST** reject with `STATUS_BOUNDS_VIOLATION` (`0x0104`, `DNR=1`).
3. **Reference Counting:** In-flight SQEs and compiled `graph_handle`s increment the target `buffer_handle` refcount. `OP_MEM_FREE` while `refcount > 0` **MUST** fail with `STATUS_HANDLE_BUSY` (`0x0103`).
4. **Cross-Context Isolation & Scrubbing:** Device memory allocated by `OP_MEM_ALLOC` **MUST** be zero-initialized before exposure to a different `ctx_id` (or scrubbed on `OP_MEM_FREE` / `OP_ADMIN_DESTROY_CTX`), preventing leakage of model weights, prompts, or KV-cache state across contexts.
5. **Epoch-Bound Invalidation & Reclamation:** All `buffer_handle` and `graph_handle` values are bound to the active `(DEV_GEN, ctx_id)` pair. Stale handles from freed allocations, destroyed contexts, or prior `DEV_GEN` epochs **MUST** fail with `STATUS_INVALID_HANDLE` (`0x0108`, `DNR=1`) or `STATUS_INVALID_CTX` (`0x0105`, `DNR=1`). `OP_ADMIN_DESTROY_CTX` aborts pending work for `ctx_id`, destroys its compiled graphs, and frees all remaining `buffer_handle`s. Controller Reset (`CC.EN = 0`), `NSSR`, PCIe FLR, and USB4 surprise removal reclaim **all** contexts and handles.

---

### 4.6 Formal Memory-Ordering Contract (Architecture-Independent)

Implementations **MUST NOT** rely on x86 Total Store Order (TSO) or QEMU's single-threaded execution behavior. The following ordering rules are normative across all host architectures (x86-64, ARM64, RISC-V, POWER) and device implementations (FPGA, ASIC, software emulator).

#### 4.6.1 Host Submission Ordering (`SQE -> Doorbell`)
Before notifying the device of new submissions on `SQ[y]`, the host **MUST**:
1. Complete all CPU writes (and cache cleans on non-coherent hosts; see 4.6.6) to host DMA payloads, SGL tables, `OP_GRAPH_COMPILE` DAG buffers, and `OP_GRAPH_EXEC` argument tables.
2. Write all 64 bytes of `struct uncp_sqe` into the host-resident `SQ[y]` slot.
3. Execute a **write-release DMA barrier** (`dma_wmb()`; e.g., ARM64 `dmb oshst`, RISC-V `fence w,w`) followed by an ordered MMIO write (`wmb()` — e.g., ARM64 `dsb st`, RISC-V `fence w,o` — + MMIO store / Linux `writel()`) to `DOORBELL.SQ[y].Tail`.

#### 4.6.2 Device SQE Fetch Ordering (`Q0.1`)
Upon receiving a legal `DOORBELL.SQ[y].Tail` Posted Write advancing `old_tail -> new_tail` on a queue of depth `D`, the newly published SQ indices are the modular interval `{(old_tail + k) mod D : 0 <= k < ((new_tail - old_tail) mod D)}`. The device **MUST** fetch only slots within this published occupied interval (`(sq_head .. sq_tail_obs)` modulo `D`) via PCIe Memory Reads causally ordered after receipt of that doorbell write, and **MUST NOT** speculatively fetch or execute slots outside `[sq_head .. sq_tail_obs) (mod D)`.

#### 4.6.3 Device Completion Publication (`Payload -> CQE Body -> Phase Tag -> IRQ`, `Q0.2`)
Before signaling command completion on `CQ[y]`, the device **MUST** follow the **Ordered Two-TLP Baseline** (mandatory whenever `CC.EN_ATOMIC_CQE16 == 0`):
1. Issue all command-produced D2H DMA, `OP_ADMIN_IDENTIFY`, and `OP_ADMIN_GET_LOG_PAGE` PCIe Memory Writes with **Relaxed Ordering cleared (`RO = 0`)** and **No Snoop cleared (`NS = 0`)** strictly ahead of any CQE write.
2. **First CQE TLP (`RO = 0`, `NS = 0`):** Publish CQE bytes `0x00..0x0B` (`result`, `sq_head`, `sq_id`).
3. **Second CQE TLP (`RO = 0`, `NS = 0`):** Publish naturally 4-byte-aligned CQE bytes `0x0C..0x0F` (`cid`, `status` containing Phase Tag bit `[0]`). Per PCIe Transaction Ordering (a Posted Write with `RO = 0` on the same Virtual Channel cannot pass a prior Posted Write), all D2H payloads and CQE body fields are globally visible before the Phase Tag flips.
4. **Optional Single-Write Optimization (`CC.EN_ATOMIC_CQE16 == 1`):** Permitted **ONLY** when `CAP.ATOMIC_CQE16 == 1` and explicitly enabled by the host after verifying root-complex 16-byte non-tearing DMA write atomicity; even then, `RO = 0` and `NS = 0` remain mandatory.
5. **Interrupt Assertion:** Issue the MSI-X Memory Write (or assert INTx) with `RO = 0`, `NS = 0` strictly **after** the CQE `status` write.

#### 4.6.4 Host Completion Consumption (Acquire Semantics)
1. When polling or handling an interrupt on `CQ[y]`, the host **MUST** read `cqe.status` and verify `(status & 1) == expected_phase`.
2. Immediately upon observing a matching Phase Tag, the host **MUST** execute a **read-acquire DMA barrier** (`dma_rmb()`; e.g., ARM64 `dmb oshld`, RISC-V `fence r,r`) **before** reading `cqe.result`, `cqe.sq_head`, `cqe.sq_id`, `cqe.cid`, or any host D2H buffer written by the completed command.
3. The host **MUST** complete all CQE reads and execute a **full load-before-MMIO-store barrier** (`mb()`; e.g., ARM64 `dsb sy`, RISC-V `fence r,o`) **before** writing `DOORBELL.CQ[y].Head` to recycle the CQ slot (`wmb()` / `dma_mb()` is insufficient because it does not order prior Normal-Memory loads before a `Device-nGnRE` MMIO store).

#### 4.6.5 MMIO Ordering & Posted-Write Rules
- BAR0 **MUST** be mapped by the host as uncacheable, non-speculative device memory (x86 `UC`, ARM64 `Device-nGnRE`; **never** Write-Combining).
- Because PCIe MMIO writes are posted, whenever the host requires a control register write (`CC.EN`, `CC.SHN`, `INTMS`, `INTMC`, `NSSR`) to have reached the device before starting a timeout loop, unmasking interrupts, or resetting host queues, the host **MUST** execute a BAR0 MMIO read-back (e.g., reading `CSTS` or `INTMS`) to flush the posted-write path.
- Split 32-bit access to 64-bit BAR0 registers:
  - Writable 64-bit registers (`ASQ`, `ACQ`) **MUST** only be written while `CC.EN == 0` and `CSTS.RDY == 0`, low dword (`+0`) first, high dword (`+4`) second.
  - Dynamic 64-bit RO registers (`CAP`, `LINK_STAT`) read via two 32-bit loads **MUST** use a `hi-lo-hi` retry loop until both high-dword reads match.

#### 4.6.6 DMA Coherency (Coherent vs. Non-Coherent Host Architectures)
- The device **MUST** clear the PCIe `No Snoop (NS = 0)` attribute on all DMA and MSI-X TLPs.
- **I/O-Coherent Hosts:** The DMA barriers in Sections 4.6.1 and 4.6.4 are sufficient.
- **Non-Coherent Hosts (e.g., non-coherent ARM64 / RISC-V SoCs):**
  - The host **MUST** allocate `ASQ`, `ACQ`, and all I/O `SQ`/`CQ` rings in uncached coherent DMA memory (`dma_alloc_coherent()`) to eliminate 16-byte CQE cache-line sharing hazards.
  - For streaming H2D payloads, SGL tables, DAGs, and `OP_GRAPH_EXEC` args, the host **MUST** clean (write-back) CPU D-cache lines **before** the 4.6.1 release barrier (`dma_sync_single_for_device(TO_DEVICE)`).
  - For streaming D2H payloads, `IDENTIFY`, and log buffers, the host **MUST** invalidate CPU D-cache lines **after** the 4.6.4 acquire barrier and before CPU reads (`dma_sync_single_for_cpu(FROM_DEVICE)`).

#### 4.6.7 Intra-Queue & Cross-Queue Ordering
- **Intra-Queue:** Commands submitted to the same `SQ[y]` **MAY** be fetched, executed, and completed out-of-order by the device unless `sqe.flags.FENCE` (bit `0`) is set or the command is `OP_FENCE (WAIT)`. When `FENCE == 1`, the device **MUST** drain and retire all prior commands on `SQ[y]` to device-memory visibility before starting the fenced command. `OP_FENCE (WAIT)` acts as an implicit intra-queue barrier for all subsequent commands on `SQ[y]` even when `sqe.flags.FENCE == 0`.
- **Cross-Queue:** No implicit ordering exists between distinct Submission Queues (`SQ[a]` vs. `SQ[b]`). Cross-queue ordering **MUST** be enforced either by:
  1. Host completion consumption (`dma_rmb()` on `CQ[a]`) followed by host submission (`dma_wmb()` on `SQ[b]`), **or**
  2. `OP_FENCE` (`0x33`) timeline `SIGNAL` on `SQ[a]` paired with `OP_FENCE` timeline `WAIT` on `SQ[b]` within the same `ctx_id` (Section 6.4).

---

### 4.7 Overflow-Safe Arithmetic, Descriptor Validation & TOCTOU Safety (`Q0.3`)

#### 4.7.0 Access Taxonomy & Snapshot-Then-Validate Mandate
To prevent Time-of-Check-to-Time-of-Use (TOCTOU) races while permitting descriptor fetches and error reporting, device memory/register accesses are partitioned into five categories:
1. **Authorized Descriptor-Validation Reads:** Permitted to fetch host-resident SQEs, SGL chains, `OP_GRAPH_COMPILE` DAGs, `OP_GRAPH_EXEC` argument tables, and device-resident KV-cache page tables into a **device-private immutable snapshot** before validation.
2. **Error Completion & Diagnostic Reporting:** Required CQE write (`status`, `cid`), `FAULT_CODE` latch, and async event reporting when validation fails.
3. **Execution-Related Memory Accesses:** Any H2D/D2H payload DMA or compute kernel read/write **MUST NOT** begin until snapshot validation succeeds.
4. **Unauthorized Accesses:** Out-of-bounds, cross-context, or unowned memory accesses are **MUST NOT** occur at any time.
5. **Persistent Execution-Related Side Effects:** Allocation, context, graph, or KV-pool mutations **MUST NOT** occur if validation fails.

**TOCTOU Prevention Mandate:** The device **MUST** capture an immutable device-private snapshot of (1) the 64B `uncp_sqe`, (2) all chained `uncp_sgl_desc` arrays, (3) `OP_GRAPH_COMPILE` serialized DAGs, (4) `OP_GRAPH_EXEC` runtime binding tables, and (5) `uncp_kv_page_table_hdr` / `uncp_kv_seq_desc` / `phys_block_ids[]` (protecting against concurrent host or cross-SQ writes) **before** validating any field, and **MUST** execute solely from that immutable snapshot.

All integer arithmetic in device firmware, RTL, emulator, and host driver **MUST** be overflow-safe. Any failed check **MUST** reject the command via Category 2 error completion without Category 3–5 accesses or side effects.

1. **Device Buffer Bounds:** Validate `offset <= allocated_size && length <= allocated_size - offset` (`STATUS_BOUNDS_VIOLATION`, `DNR=1`).
2. **Graph Serialization (`OP_GRAPH_COMPILE`):**
   - Validate `1 <= hdr.num_tensors <= max_graph_tensors` and `1 <= hdr.num_nodes <= max_graph_nodes`.
   - Compute in 64-bit unsigned arithmetic: `expected = 32ULL + (uint64_t)hdr.num_tensors * 64ULL + (uint64_t)hdr.num_nodes * 56ULL`.
   - Reject if `expected > UINT32_MAX || hdr.total_bytes != (uint32_t)expected || sqe.length != expected` (`STATUS_GRAPH_INVALID`, `DNR=1`).
3. **Tensor Dimensions, Strides & Byte Offsets (`uncp_tensor_desc`):**
   - Validate `1 <= rank <= min(max_tensor_rank, 4)`, `dims[d] >= 1` for `0 <= d < rank`, and `dims[d] == 0 && strides[d] == 0` for `d >= rank`.
   - Compute required byte span via overflow-checked 64-bit multiply-add:
     - For scalar dtypes (`block_size == 1`): starting from `span = elem_bytes`, for each `d` in `0..rank-1`, verify `strides[d] == 0` or `(dims[d] - 1) <= (UINT64_MAX - span) / strides[d]`, then `span += (dims[d] - 1) * strides[d]`.
     - For block-quantized dtypes (`block_size > 1`, `block_bytes` per block): require `dims[rank-1] % block_size == 0`, set `inner_blocks = dims[rank-1] / block_size`, start from `span = block_bytes`, add `(inner_blocks - 1) * strides[rank-1]` for `d = rank-1`, and `(dims[d] - 1) * strides[d]` for `d < rank-1` (all overflow-checked).
     - Require `span <= byte_size` (`STATUS_GRAPH_INVALID`, `DNR=1`).
   - If static `buf_handle != 0`, validate ownership and `byte_offset <= alloc_size && byte_size <= alloc_size - byte_offset` (`STATUS_BOUNDS_VIOLATION`, `DNR=1`).
   - Require `tensor[i].tensor_id == i` for all `0 <= i < num_tensors`, prohibiting duplicate or out-of-range tensor IDs (`STATUS_GRAPH_INVALID`, `DNR=1`).
   - Validate `1 <= node.num_inputs <= 4` and `1 <= node.num_outputs <= 2`, verify every node's `inputs[0..num_inputs-1]` and `outputs[0..num_outputs-1]` reference valid tensor IDs, and verify that every DAG edge is strictly forward (`producer_node_idx < consumer_node_idx`, prohibiting cyclic or malformed DAGs -> `STATUS_GRAPH_INVALID`, `DNR=1`).
4. **SGL Lengths, Accumulated Totals & Cycle Detection:**
   - Reject `sqe.length == 0` when any SGL flag is set (`STATUS_SGL_INVALID`, `DNR=1`).
   - For every `uncp_sgl_desc`, reject `desc.length == 0` (`STATUS_SGL_INVALID`, `DNR=1`) and `desc.addr > UINT64_MAX - desc.length` (`STATUS_SGL_INVALID`, `DNR=1`).
   - For `SGL_SEGMENT` / `SGL_LAST_SEGMENT`, reject `desc.length % 16 != 0`, `segment_depth > 16`, `total_descriptors > 1024`, or any repeated segment `addr` (cyclic SGL chain -> `STATUS_SGL_INVALID`, `DNR=1`).
   - For `SGL_DATA_BLOCK` / `SGL_BIT_BUCKET`, verify `desc.length <= sqe.length - accum_bytes` before adding; mismatch at `SGL_LAST_DESC` **MUST** fail with `STATUS_DATA_XFER_ERR` (`DNR=1`).
5. **Allocation Alignment & Rounding (`OP_MEM_ALLOC`):**
   - Reject `length == 0`, non-power-of-two `align`, `align < mem_min_alloc_align`, `align > (1ULL << 30)`, or `length > UINT64_MAX - (align - 1)` (`STATUS_INVALID_FIELD`, `DNR=1`).
   - Compute `aligned_size = (length + (align - 1)) & ~(align - 1)`.
6. **Queue Address & Doorbell Calculations:**
   - Validate `2 <= q_depth <= CAP.MQES + 1`, `base_addr % page_size == 0`, `ring_bytes = (uint64_t)q_depth * entry_size`, `base_addr <= UINT64_MAX - ring_bytes`, and `1 <= qid <= CAP.MAX_QUEUES` (`STATUS_INVALID_FIELD`, `DNR=1`).
7. **Runtime Binding Offsets (`OP_GRAPH_EXEC`):**
   - Compute `expected = 32ULL + (uint64_t)args.num_bindings * 24ULL`; reject if `expected > UINT64_MAX || sqe.length != expected || args.num_bindings > graph.num_tensors` (`STATUS_GRAPH_INVALID`, `DNR=1`).
   - Validate each `binding.tensor_id < graph.num_tensors`, uniqueness within the table, `DYNAMIC_BINDING_ALLOWED` flag set, all static-unbound (`buf_handle == 0`) tensors covered, and `binding.byte_offset <= alloc_size && tensor.byte_size <= alloc_size - binding.byte_offset` (`STATUS_BOUNDS_VIOLATION` / `STATUS_GRAPH_INVALID`).
8. **KV-Cache Page-Table Indexing:**
   - Validate `kv_page_table_handle` belongs to `ctx_id`, `32 <= kv_page_table_bytes <= alloc_size` (Section 7.3 `uncp_kv_page_table_hdr` / `uncp_kv_seq_desc` layout, `kv_entry_bytes = 4`), `32ULL + (uint64_t)num_seqs * 16ULL <= kv_page_table_bytes`, `rem = kv_page_table_bytes - 32ULL - (uint64_t)num_seqs * 16ULL` satisfies `rem % 4ULL == 0` with `total_entries = rem / 4ULL`, `block_table_offset <= total_entries && num_blocks <= total_entries - block_table_offset`, and for every `phys_blk`: if `k_pool_handle != v_pool_handle`, `phys_blk < k_pool_alloc_size / k_block_bytes` and `phys_blk < v_pool_alloc_size / v_block_bytes`; if `k_pool_handle == v_pool_handle`, `phys_blk < k_pool_alloc_size / (k_block_bytes + v_block_bytes)` (`STATUS_BOUNDS_VIOLATION`, `DNR=1`).
9. **Integer Narrowing & Type Conversions:**
   - Every wire-to-internal narrowing conversion (e.g., `uint64_t` to `uint32_t` or `size_t`) **MUST** range-check against the destination type's `[min, max]` before casting; silent truncation is prohibited (`STATUS_INVALID_FIELD`, `DNR=1`).
10. **Canonical Rejection Matrix:**

| Fault Condition | Required Status Code |
| :--- | :--- |
| Cyclic SGL, depth `> 16`, `> 1024` descs, or `desc.length == 0` | `STATUS_SGL_INVALID` (`0x0109`, `DNR=1`) |
| Malformed/cyclic DAG, bad `total_bytes`, duplicate/invalid `tensor_id` | `STATUS_GRAPH_INVALID` (`0x0107`, `DNR=1`) |
| Stale, freed, zero, or prior-`DEV_GEN` `buffer_handle`/`graph_handle` | `STATUS_INVALID_HANDLE` (`0x0108`, `DNR=1`) |
| Unknown `ctx_id` or cross-context handle reference | `STATUS_INVALID_CTX` (`0x0105`, `DNR=1`) |
| Arithmetic bounds violation on buffer, binding, or KV page table | `STATUS_BOUNDS_VIOLATION` (`0x0104`, `DNR=1`) |

---

## 5. 4096-Byte `IDENTIFY` Capability Descriptor

Returned by `OP_ADMIN_IDENTIFY` (`0x00`) into a 4 KB host buffer.

```c
struct uncp_identify {
    /* 0x0000 - 0x00FF: Bridge Identity (256 bytes) */
    uint16_t bridge_vid;
    uint16_t bridge_did;
    uint32_t bridge_fw_rev;
    uint32_t spec_version;
    uint32_t bridge_caps;
    uint32_t bridge_sram_bytes;
    uint8_t  max_host_link_gen;
    uint8_t  max_host_link_width;
    uint8_t  cur_host_link_gen;
    uint8_t  cur_host_link_width;
    uint8_t  internal_link_gen;
    uint8_t  internal_link_width;
    uint16_t max_io_queues;
    uint32_t max_queue_entries;
    char     bridge_name[64];
    uint8_t  rsvd_bridge[160];

    /* 0x0100 - 0x01FF: Active NPU Identity (256 bytes) */
    uint16_t npu_vid;
    uint16_t npu_did;
    uint32_t npu_rev;
    uint32_t active_profile_id;
    uint32_t active_profile_ver;
    uint32_t npu_sram_bytes;
    uint32_t npu_peak_tops_fp8;
    uint32_t npu_peak_tops_int4;
    uint32_t npu_vector_gops;
    uint32_t rsvd_npu0;
    char     npu_name[64];
    uint8_t  rsvd_npu1[156];

    /* 0x0200 - 0x02FF: Memory Topology (256 bytes) */
    uint64_t mem_total_bytes;
    uint64_t mem_avail_bytes;
    uint32_t mem_type;
    uint32_t mem_channels;
    uint32_t mem_bus_width_bits;
    uint32_t mem_ecc_flags;
    uint32_t mem_peak_bw_mbs;
    uint32_t mem_sustained_bw_mbs;
    uint32_t mem_min_alloc_align;
    uint32_t mem_max_handles;
    uint8_t  rsvd_mem[208];

    /* 0x0300 - 0x03FF: Compute & Graph Capabilities (256 bytes) */
    uint64_t dtype_mask;
    uint64_t op_profile_mask;
    uint64_t llm_v1_op_mask;
    uint32_t max_graph_nodes;
    uint32_t max_graph_tensors;
    uint32_t max_compiled_graphs;
    uint32_t max_tensor_rank;
    uint32_t max_ctx_count;
    uint32_t rsvd_comp0;
    uint8_t  rsvd_comp1[208];

    /* 0x0400 - 0x04FF: Thermal, Power & Aux-Feed Envelope (256 bytes) */
    uint32_t nominal_tdp_mw;
    uint32_t max_tdp_mw;
    uint32_t min_tdp_mw;
    uint32_t pwr_caps_flags;
    uint8_t  npu_throttle_c;
    uint8_t  npu_crit_c;
    uint8_t  mem_throttle_c;
    uint8_t  mem_crit_c;
    uint8_t  vrm_throttle_c;
    uint8_t  vrm_crit_c;
    uint8_t  fan_count;
    uint8_t  cooling_type;
    uint8_t  rsvd_therm[232];

    /* 0x0500 - 0x0FFF: Reserved (2816 bytes, zero-filled) */
    uint8_t  rsvd_tail[2816];
};
_Static_assert(sizeof(struct uncp_identify) == 4096, "uncp_identify must be 4096 bytes");
```

- **`bridge_caps` bits:** `[0] DISCRETE_BRIDGE`, `[1] SOCKETED_COMPUTE`, `[2] PROFILE_LOAD_SUPPORTED`, `[3] INTERNAL_FABRIC_PCIE`, `[4] SRAM_PINNING_SUPPORTED`, `[5] EXTERNAL_HOST_TRANSPORT`, `[6] FTZ_SUBNORMALS` (`1` = device flushes `FP16`/`BF16` subnormals to zero).
- **`mem_type` enum:** `0=UNKNOWN`, `1=DDR5_RDIMM`, `2=MRDIMM`, `3=SOCAMM2_LP5X`, `4=LPDDR5X_SOLDERED`, `5=DDR5_UDIMM_CUDIMM`, `6=HBM3_HBM3E`, `7=HBM4`, `8=GDDR6_GDDR7`, `9=UNIFIED_HOST_SHARED`, `10=SRAM_ONLY`, `0xFFFF=VENDOR_DEFINED`.
- **`dtype_mask` bits:** `0:FP32`, `1:BF16`, `2:FP16`, `3:FP8_E4M3`, `4:FP8_E5M2`, `5:INT8`, `6:INT4`, `7:MXFP4`, `8:GGUF_Q4_K`, `9:GGUF_Q8_0`, `10:GGUF_Q6_K`, `11:GGUF_Q5_K`, `12:INT32`, `13:UINT32`.
- **`op_profile_mask` bits:** `0:UNCP_LLM_V1`, `1:TOSA_V1`, `2:STABLEHLO_SUBSET`.
- **`pwr_caps_flags` bits:** `[0] AUX_PWR_REQUIRED`, `[1] AUX_PWR_PRESENT`, `[2] MULTI_RAIL_INPUT`, `[3] POWER_LIMIT_MUTABLE`, `[4] TELEMETRY_PWR_VALID`, `[5] AUX_PWR_MONITORED`.
- **`cooling_type` enum:** `0=UNKNOWN`, `1=AIR_OPEN`, `2=AIR_DUCTED`, `3=AIO_ONLY`, `4=AIO_DUCTED`, `5=PASSIVE`, `6=DIRECT_LIQUID_COLDPLATE`, `7=IMMERSION`.

---

## 6. Complete Command Sets

### 6.1 Admin Queue Commands (`SQ 0`)

| Opcode | Name | Key Inputs & `cqe.result` |
| :---: | :--- | :--- |
| `0x00` | `OP_ADMIN_IDENTIFY` | `dst_handle`: host 4 KB IOVA (or SGL if `flags.DST_IS_SGL`); `length=4096`; `cdw10=cns` (`0`=Controller/NPU). |
| `0x01` | `OP_ADMIN_CREATE_CQ` | `dst_handle`: CQ host IOVA; `cdw10=[31:16] q_depth-1, [15:0] qid`; `cdw11=[31:16] iv, [1] ien, [0] pc`. |
| `0x02` | `OP_ADMIN_DELETE_CQ` | `cdw10=[15:0] qid`. Fails if any SQ still bound to `qid`. |
| `0x03` | `OP_ADMIN_CREATE_SQ` | `dst_handle`: SQ host IOVA; `cdw10=[31:16] q_depth-1, [15:0] qid`; `cdw11=[31:16] cqid, [2:1] qprio, [0] pc`. |
| `0x04` | `OP_ADMIN_DELETE_SQ` | `cdw10=[15:0] qid`. Aborts remaining entries on `qid`. |
| `0x05` | `OP_ADMIN_CREATE_CTX` | Allocates isolated execution context; returns `ctx_id` (`!= 0`) in `cqe.result`. |
| `0x06` | `OP_ADMIN_DESTROY_CTX` | `cdw10=ctx_id`. Fails with `STATUS_HANDLE_BUSY` (`0x0103`) if any `buffer_handle` owned by `ctx_id` has `refcount > 0` (graphs referencing owned handles must be destroyed first). Otherwise aborts any stalled `OP_FENCE` waiters for `ctx_id` with `STATUS_ABORTED`, destroys remaining graphs owned by `ctx_id`, and frees all owned `buffer_handle`s. |
| `0x07` | `OP_ADMIN_ASYNC_EVENT_REQ` | Posted continuously by driver (up to 4 outstanding); completes only when async event occurs (`cqe.result` carries event payload). |
| `0x08` | `OP_ADMIN_PROFILE_LOAD` | `src_handle`: signed Translation Profile image IOVA/SGL; `length`: byte size; `cdw10`: profile ID. Fails with `STATUS_HANDLE_BUSY` (`0x0103`) if any active `ctx_id` or `graph_handle` exists. |
| `0x09` | `OP_ADMIN_SET_POWER_LIMIT` | `cdw10`: target TDP in mW (clamped to `[min_tdp_mw, max_tdp_mw]`); returns applied mW in `cqe.result`. |
| `0x0A` | `OP_ADMIN_GET_LOG_PAGE` | `dst_handle`: host IOVA/SGL; `length`: bytes; `cdw10`: log page ID (`1`=Error Log, `2`=Thermal/Power History). |
| `0x0B` | `OP_ADMIN_ABORT` | `cdw10=[31:16] target_cid, [15:0] target_sqid`. |
| `0x0C` | `OP_ADMIN_QUERY_OP_SUPPORT` | `cdw10=opcode (0x20..0x2E)`; `cdw11=[31:24] accum_dtype, [23:16] wt_dtype, [15:8] dst_dtype, [7:0] src_dtype`; `cdw12=op_flags` (or `act_type` for `0x26 OP_ACT`, `subop` for `0x29 OP_ELEMWISE`). Returns bitmask in `cqe.result`: `[0] SUPPORTED`, `[1] NATIVE_FAST_PATH`, `[2] EMULATED_MICROCODE`, `[3] SUPPORTS_DYNAMIC_SHAPE`, `[4] SUPPORTS_PAGED_KV`, `[31:5] RSVD`, `[63:32] max_supported_dim` (`0` = memory-limited). |
| `0x0D` | `OP_ADMIN_QUERY_OP_CAPS` | `dst_handle`: host 256 B IOVA (or SGL if `flags.DST_IS_SGL`); `length >= 256`; `cdw10=[31:16] RSVD (0), [15:8] cap_page (0), [7:0] opcode (0x20..0x2E)`; `cdw11=[31:24] accum_dtype, [23:16] wt_dtype, [15:8] dst_dtype, [7:0] src_dtype`; `cdw12=[31:1] RSVD (0), [0] FILTER_DTYPES`. Writes `struct uncp_op_cap_desc` (`256 B`) via DMA and returns `256` in `cqe.result`. |

#### 6.1.1 Extensible Per-Operator Capability Descriptor (`struct uncp_op_cap_desc`, `0x0D`)
```c
struct uncp_op_cap_desc {
    uint32_t magic;               /* 0x43504355 ("UCPC") */
    uint16_t struct_ver;          /* 0x0002 */
    uint16_t desc_bytes;          /* 256 */
    uint8_t  opcode;              /* Queried UNCP_LLM_V1 opcode (0x20..0x2E) */
    uint8_t  supported;           /* 0=UNSUPPORTED, 1=EMULATED, 2=NATIVE_FAST_PATH */
    uint8_t  max_rank;            /* Maximum tensor rank (e.g., 4) */
    uint8_t  layout_flags;        /* [0] CONTIG_ROW_MAJOR, [1] STRIDED_READ, [2] STRIDED_WRITE, [3] EXACT_INPLACE, [4] BROADCAST */
    uint32_t min_buf_align_bytes; /* Minimum buffer alignment in bytes */
    uint32_t min_stride_align;    /* Minimum innermost/row stride alignment in bytes */
    uint32_t dynamic_cap_flags;   /* [0] DYN_BATCH, [1] DYN_SEQ, [2] DYN_KV_LEN, [3] DYN_BINDING, [4] PAGED_KV, [5] HETERO_BATCH */
    uint32_t max_dims[4];         /* Per-axis max dimensions (0 = memory-limited) */
    uint32_t max_batch_size;      /* Maximum batch size (0 = memory-limited) */
    uint32_t quant_block_mask;    /* [0] 2_INT4, [1] 32_Q8_MXFP4, [2] 256_Q4K_Q5K_Q6K */
    uint64_t src_dtype_mask;      /* Supported source dtypes (bit index = dtype ID) */
    uint64_t dst_dtype_mask;      /* Supported destination dtypes */
    uint64_t wt_dtype_mask;       /* Supported weight/index dtypes */
    uint64_t accum_dtype_mask;    /* Supported accumulation dtypes */
    uint64_t op_feature_flags;    /* Opcode-specific feature bits (e.g., HAS_ROUTER_BIAS, FIXED_BATCH_EXPERTS) */
    uint64_t reserved[21];        /* Zero-filled for future extensible pages */
};
_Static_assert(sizeof(struct uncp_op_cap_desc) == 256, "uncp_op_cap_desc must be 256 bytes");
```

### 6.2 Memory & DMA Commands (`I/O Queues`)

| Opcode | Name | Key Inputs & `cqe.result` |
| :---: | :--- | :--- |
| `0x10` | `OP_MEM_ALLOC` | `length`: requested bytes; `cdw10`: alignment (`0`=default 4 KB); `cdw11`: flags (`[0] ZERO_INIT`, `[1] PIN_SRAM`); returns `buffer_handle` in `cqe.result`. |
| `0x11` | `OP_MEM_FREE` | `dst_handle`: `buffer_handle`. Fails with `STATUS_HANDLE_BUSY` if refcount > 0. |
| `0x12` | `OP_DMA_H2D` | `dst_handle`: device `buffer_handle`; `src_handle`: host SGL/IOVA (`flags.SRC_IS_SGL`); `param_addr`: device byte offset; `length`: bytes. |
| `0x13` | `OP_DMA_D2H` | `dst_handle`: host SGL/IOVA (`flags.DST_IS_SGL`); `src_handle`: device `buffer_handle`; `param_addr`: device byte offset; `length`: bytes. |
| `0x14` | `OP_MEM_COPY_D2D` | `dst_handle`/`src_handle`: device handles; `cdw10..11`: 64-bit `dst_offset`; `cdw12..13`: 64-bit `src_offset`; `length`: bytes. |
| `0x15` | `OP_MEM_FILL` | `dst_handle`: device handle; `param_addr`: byte offset; `length`: bytes; `cdw10`: 32-bit fill pattern. |

### 6.3 `UNCP_LLM_V1` Normative Primitive Semantics (`0x20–0x2E`)

- **Unchanged Sub-Structure Versions:** `uncp_graph_hdr.version` (`0x0002`), `uncp_kv_page_table_hdr.version` (`0x0002`), and `uncp_op_cap_desc.struct_ver` (`0x0002`) remain `0x0002` because their binary layouts are unchanged in v0.3. Protocol-level negotiation checks `VSEC.spec_version`, `BAR0.VS`, and `IDENTIFY.spec_version` (`0x00000300`), rejecting v0.2 peers (`0x00000200`).
- **Breaking Changes from v0.2:**
  1. `UNCP_SPEC_VERSION_0_3 = 0x00000300`, `UNCP_VSEC_REV = 0x3`.
  2. Added the 15th normative ABI struct: 32-byte `struct uncp_rope_scale_params` (`UNCP_ROPE_SCALE_MAGIC = 0x52504355`).
  3. Added graph-only `UNCP_ROPE_FLAG_SCALED` (`1 << 3`, `UNCP_ROPE_FLAG_RSVD_MASK = 0xF0`) on `0x24 OP_ROPE` covering `NONE`, `LINEAR`, `NTK`, `LLAMA3`, `YARN` (with precomputed linear `attn_factor`), and `FREQ_FACTORS`.

#### 6.3.4 Parameterized RoPE Scaling Descriptor (`struct uncp_rope_scale_params`, 32 Bytes)

| Offset | Size | Field | Type | Normative Definition & Validation |
| :---: | :---: | :--- | :--- | :--- |
| `0x00` | 4B | `magic` | `uint32_t` | Must equal `0x52504355` (`UNCP_ROPE_SCALE_MAGIC`). |
| `0x04` | 1B | `scaling_type` | `uint8_t` | `0=NONE`, `1=LINEAR`, `2=NTK`, `3=LLAMA3`, `4=YARN`, `5=FREQ_FACTORS` (`>5` fails with `STATUS_INVALID_FIELD`). |
| `0x05` | 1B | `flags` | `uint8_t` | Reserved; must be `0`. |
| `0x06` | 2B | `reserved0` | `uint16_t` | Reserved; must be `0`. |
| `0x08` | 4B | `factor` | `float` | Extension scale factor `s`. Modes `1..4`: finite `> 0.0f`. Mode `0`: `0.0f` or `1.0f`. Mode `5`: finite `>= 0.0f` (ignored). |
| `0x0C` | 4B | `low_freq_factor` | `float` | `LLAMA3`: `low_freq_factor` (`> 0`). `YARN`: `beta_slow` (`> 0`). Other modes: finite `>= 0.0f`. |
| `0x10` | 4B | `high_freq_factor` | `float` | `LLAMA3`: `high_freq_factor` (`> low_freq_factor`). `YARN`: `beta_fast` (`> beta_slow`). Other modes: finite `>= 0.0f`. |
| `0x14` | 4B | `orig_ctx_len` | `uint32_t` | Original training context length; required `> 0` for `LLAMA3` and `YARN`. |
| `0x18` | 4B | `attn_factor` | `float` | Precomputed linear scalar multiplier applied directly to `(cos(angle), sin(angle))`; `0.0f` means `1.0f` (required finite `>= 0.0f`). Never an HF `mscale` exponent. |
| `0x1C` | 4B | `reserved1` | `uint32_t` | Reserved; must be `0`. |

```c
struct uncp_rope_scale_params {
    uint32_t magic;
    uint8_t  scaling_type;
    uint8_t  flags;
    uint16_t reserved0;
    float    factor;
    float    low_freq_factor;
    float    high_freq_factor;
    uint32_t orig_ctx_len;
    float    attn_factor;
    uint32_t reserved1;
};
_Static_assert(sizeof(struct uncp_rope_scale_params) == 32, "uncp_rope_scale_params must be 32 bytes");
```

All `0x20–0x2E` opcodes are valid inside `struct uncp_graph_node` (`OP_GRAPH_COMPILE` + `OP_GRAPH_EXEC`). Standalone I/O SQE execution is restricted to simple contiguous offset-0 ops with `<= 2` inputs and `1` output (`dst_handle` = output, `src_handle` = `inputs[0]`, `param_addr` = `inputs[1]` handle or `0` if unused); standalone SQEs for multi-input/output or graph-only ops (`OP_SDPA`, `OP_MOE_ROUTE`, `OP_MOE_GROUPED_GEMM`, `OP_MOE_COMBINE`, `OP_TENSOR_CONCAT`, `OP_GEMM`/`OP_GEMV` with `HAS_BIAS=1`, `OP_LAYER_NORM` with `NO_WEIGHT=0 && NO_BIAS=0`, `OP_ROPE` with `USE_EXEC_SEQ_POS=1` or `UNCP_ROPE_FLAG_SCALED=1` or non-zero `sqe.length`, or any strided/broadcast/offset tensor) **MUST** fail with `STATUS_INVALID_FIELD` (`DNR=1`) and use `OP_GRAPH_COMPILE` + `OP_GRAPH_EXEC`.

#### 6.3.1 Normative Data Types, Quantization Blocks & Strides
- **Pinned External Format Standards (Normative References):**
  - `FP32` (id `0`), `FP16` (id `2`): **IEEE Std 754-2019** binary32 / binary16.
  - `BF16` (id `1`): 1-sign, 8-exponent, 7-mantissa truncated IEEE binary32 with IEEE NaN/Inf.
  - `FP8_E4M3` (id `3`), `FP8_E5M2` (id `4`): **OCP 8-bit Floating Point Specification (OFP8) v1.0** (`E4M3` finite max `±448.0`, `0x7F`/`0xFF` NaN, no Inf; `E5M2` IEEE Inf/NaN, finite max `±57344.0`).
  - `INT8` (id `5`), `INT32` (id `12`), `UINT32` (id `13`): Two's-complement signed (`INT8`/`INT32`) or unsigned (`UINT32`) integers.
  - `MXFP4` (id `7`, `17 B / 32 elements`): **OCP Microscaling Formats (MX) Specification v1.0**.
  - `GGUF_Q4_K` (id `8`, `144 B / 256 elements`), `GGUF_Q8_0` (id `9`, `34 B / 32 elements`), `GGUF_Q6_K` (id `10`, `210 B / 256 elements`), `GGUF_Q5_K` (id `11`, `176 B / 256 elements`): **GGUF Format Specification v3** (immutable format version 3; binary layouts and dequantization equations below are self-contained and normative).
  - **Self-Contained Specification Rule:** The binary byte layouts and dequantization equations below are **normative and self-contained**. An independent vendor **MUST NOT** need to inspect GGML or reference emulator source code to decode any supported quantized format.
- **Self-Contained Block Quantization Binary Layouts & Dequantization Equations:**
  - **`INT4` (id `6`, `1 byte / 2 elements`):** Element `2i` occupies low nibble `byte[i] & 0x0F`, element `2i+1` occupies high nibble `(byte[i] >> 4) & 0x0F`, sign-extended from 4-bit two's complement (`0..7 -> 0..7`, `8..15 -> -8..-1`). With tensor scalar `scale > 0`: `x[j] = (float)q[j] * scale`.
  - **`MXFP4` (id `7`, `17 bytes / 32 elements`):**
    - Byte `0`: `uint8_t e8m0` shared exponent (`0xFF -> NaN`, else `scale = 2^(e8m0 - 127)`).
    - Bytes `1..16`: 16 packed `E2M1` nibble pairs (`low = 2i`, `high = 2i+1`), where `E2M1` nibble `n` maps via sign bit `s = (n >> 3) & 1` and magnitude index `m = n & 0x7` to `{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}[m]` negated if `s == 1`.
    - Equation for `j in 0..31`: `x[j] = scale * e2m1(nibble[j])`.
  - **`GGUF_Q8_0` (id `9`, `34 bytes / 32 elements`):**
    - Bytes `0..1`: `fp16_le d` (IEEE 754 binary16 little-endian).
    - Bytes `2..33`: `int8_t qs[32]`.
    - Equation for `j in 0..31`: `x[j] = (float)d * (float)qs[j]`.
  - **`GGUF_Q4_K` (id `8`, `144 bytes / 256 elements`, 8 sub-blocks of 32):**
    - Bytes `0..1`: `fp16_le d`; Bytes `2..3`: `fp16_le dmin`.
    - Bytes `4..15`: `uint8_t scales[12]` encoding eight 6-bit scales `sc[0..7]` and eight 6-bit mins `m[0..7]`:
      - For `j in 0..3`: `sc[j] = scales[j] & 63`, `m[j] = scales[j + 4] & 63`.
      - For `j in 4..7`: `sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4)`, `m[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)`.
    - Bytes `16..143`: `uint8_t qs[128]`.
    - Equation for chunk `c in 0..3`, `l in 0..31`:
      - `x[64*c + l]      = (float)d * sc[2*c]     * (qs[32*c + l] & 0x0F) - (float)dmin * m[2*c]`
      - `x[64*c + 32 + l] = (float)d * sc[2*c + 1] * (qs[32*c + l] >> 4)   - (float)dmin * m[2*c + 1]`.
  - **`GGUF_Q5_K` (id `11`, `176 bytes / 256 elements`, 8 sub-blocks of 32):**
    - Bytes `0..1`: `fp16_le d`; Bytes `2..3`: `fp16_le dmin`; Bytes `4..15`: `uint8_t scales[12]` (identical 6-bit `sc[0..7]` / `m[0..7]` unpacking as `GGUF_Q4_K`).
    - Bytes `16..47`: `uint8_t qh[32]` (5th bit per element); Bytes `48..175`: `uint8_t qs[128]`.
    - Equation for chunk `c in 0..3`, `l in 0..31`:
      - `q_lo = (qs[32*c + l] & 0x0F) + ((qh[l] & (1U << (2*c)))     ? 16 : 0)`
      - `q_hi = (qs[32*c + l] >> 4)   + ((qh[l] & (1U << (2*c + 1))) ? 16 : 0)`
      - `x[64*c + l]      = (float)d * sc[2*c]     * q_lo - (float)dmin * m[2*c]`
      - `x[64*c + 32 + l] = (float)d * sc[2*c + 1] * q_hi - (float)dmin * m[2*c + 1]`.
  - **`GGUF_Q6_K` (id `10`, `210 bytes / 256 elements`, 16 sub-blocks of 16):**
    - Bytes `0..127`: `uint8_t ql[128]`; Bytes `128..191`: `uint8_t qh[64]`; Bytes `192..207`: `int8_t scales[16]`; Bytes `208..209`: `fp16_le d`.
    - Equation for half `h in 0..1` (`e_off = 128*h`, `ql_off = 64*h`, `qh_off = 32*h`, `sc_off = 8*h`), `l in 0..31`, `is = l / 16`:
      - `q1 = ((ql[ql_off + l]      & 0x0F) | (((qh[qh_off + l] >> 0) & 3) << 4)) - 32`
      - `q2 = ((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) - 32`
      - `q3 = ((ql[ql_off + l]      >> 4)   | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32`
      - `q4 = ((ql[ql_off + l + 32] >> 4)   | (((qh[qh_off + l] >> 6) & 3) << 4)) - 32`
      - `x[e_off + l +  0] = (float)d * scales[sc_off + is + 0] * q1`
      - `x[e_off + l + 32] = (float)d * scales[sc_off + is + 2] * q2`
      - `x[e_off + l + 64] = (float)d * scales[sc_off + is + 4] * q3`
      - `x[e_off + l + 96] = (float)d * scales[sc_off + is + 6] * q4`.
- **Storage-Format Compatibility vs. Quantization Algorithm Equivalence:**
  - **Decoding / Dequantization:** Bit-exact storage layout and exact dequantization equation are **normative** across all implementations (within output-dtype tolerances in §6.3.2).
  - **Scalar Integer & IEEE Float Casts:** `OP_QUANT_CAST` to/from `FP32`/`FP16`/`BF16`/`FP8`/`INT8`/`INT4` **MUST** follow deterministic IEEE RNE + saturation (bit-identical integer outputs).
  - **Block Quantization Encoding (`float -> MXFP4 / GGUF_*`):** Block scale/min fitting (`d`, `dmin`, `e8m0`) is **implementation-defined** (not required to be bit-identical across vendors), provided encoded blocks strictly obey the normative binary layout and reconstruct within `<= 25%` normalized RMSE (`<= 6.5%` for `GGUF_Q8_0`) on unit-variance inputs.
- **Tensor Layout & Stride Rules:** Row-major default; `strides[d]` are explicit byte strides (`strides[rank-1]` innermost). Non-contiguous scalar strided views are valid when validated under Section 4.7.3. For block-quantized dtypes (`MXFP4`, `GGUF_*`, packed `INT4`), the innermost dimension `dims[rank-1]` **MUST** be a multiple of the format's block size (`32`, `256`, or `2`) and contiguously packed (`strides[rank-1] == block_bytes` per block, `strides[d]` for `d < rank-1` a multiple of `block_bytes`).

#### 6.3.2 Accumulation, Rounding, NaN/Inf, Aliasing & Conformance Tolerances
- **Accumulation Precision:** All floating-point reductions (`OP_GEMM`, `OP_GEMV`, `OP_RMS_NORM`, `OP_LAYER_NORM`, `OP_SOFTMAX`, `OP_SDPA`) **MUST** accumulate in **`FP32` minimum** (`INT8 × INT8 -> INT32/INT8` MAY use `INT32` when `accum_dtype = INT32`). Specifying an `accum_dtype` narrower than `FP32` for floating-point reductions fails with `STATUS_INVALID_FIELD` (`DNR=1`).
- **Rounding, Saturation & Deterministic Integer Arithmetic:** Default floating-point rounding is **IEEE 754-2019 RNE** (Round-to-Nearest-Ties-to-Even). Integer outputs (`INT8`, `INT4`, `INT32`, `UINT32`) **MUST** round RNE then saturate to `[min, max]` (no modular wrap-around). `FP8_E4M3` saturates to `±448.0` when `SATURATE` is set, else emits `NaN` per OFP8 v1.0; `FP8_E5M2` saturates to `±57344.0` when `SATURATE` is set, else emits `±Inf`. Integer `OP_ELEMWISE` `DIV` by `0` deterministically returns `0`, and `INT32_MIN / -1` deterministically saturates to `INT32_MAX` (no signed overflow UB).
- **NaN, Inf, Overflow & Underflow:** Follow IEEE 754-2019 propagation (quiet `NaN` propagates; `+Inf` in `OP_SOFTMAX` produces `NaN`; `OP_SDPA` causal/explicit mask sets masked logits to `-Inf -> 0.0` weight, and an all-`-Inf` softmax row outputs `0.0` for standard softmax or `-Inf` for `LOG_SOFTMAX=1`). Subnormals **SHOULD** be preserved; FTZ on `FP16`/`BF16` subnormals is permitted only when `identify.bridge_caps.FTZ_SUBNORMALS == 1`.
- **Condition-Aware Conformance Tolerances (vs. Independent FP64 Reference Oracle):**
  - Elementwise / norm / RoPE / act / softmax:
    - `FP32`: `rtol <= 1e-5`, `atol <= 1e-6`.
    - `FP16`: `rtol <= 2e-3`, `atol <= 1e-3`; `BF16`: `rtol <= 1.6e-2`, `atol <= 1e-2`.
    - `FP8_E4M3` / `FP8_E5M2`: `rtol <= 6.25e-2` / `1.25e-1`, `atol <= 1e-2`.
  - Reductions (`OP_GEMM`, `OP_GEMV`, `OP_SDPA`) with reduction length `K`:
    `|actual - expected| <= atol_out + rtol_out * |expected| + gamma_accum * dot_abs`
    where `dot_abs = |alpha| * sum_k |A_ik| * |B_kj| + |bias_j|` (or `sum_j p_j * |V_j|` for `OP_SDPA`), `gamma_accum = c_accum * sqrt(max(K, 1)) * 2^-23` (`c_accum = 8.0` for `FP32`/`FP16`/`BF16`, `16.0` for block-quantized inputs), and `(rtol_out, atol_out)` are `(1e-4, 1e-5)` for `FP32` or the output-dtype tolerances above. When `dot_abs` is unavailable, fallback reduction `rtol` scales by `sqrt(max(K, 4096) / 4096)`.
  - `NaN` positions and signed `±Inf` positions must match the FP64 oracle after output-dtype casting.
- **Aliasing & In-Place Rules (`Q3.3` Stride-Aware):**
  - **Strictly Disjoint Required** (any byte overlap between output and any input **MUST** fail with `STATUS_INVALID_FIELD`, `DNR=1`): `OP_GEMM`, `OP_GEMV`, `OP_SDPA`, binary `OP_ACT` (`SwiGLU_Gated`, `GeGLU_Gated`), `OP_EMBED_LOOKUP`, `OP_MOE_ROUTE`, `OP_QUANT_CAST`, and broadcasting `OP_ELEMWISE`.
  - **Exact In-Place Permitted:** `OP_RMS_NORM`, `OP_LAYER_NORM`, `OP_ROPE` (`inputs[0]` / `X` only), unary `OP_ACT` (`SiLU`, `GELU_*`, `ReLU`), `OP_SOFTMAX`, and non-broadcasting `OP_ELEMWISE` **ONLY** when output and input have identical `(buf_handle, byte_offset, dtype, rank, dims[0..rank-1])`, identical `strides[d]` for every axis `d` with `dims[d] > 1`, **AND** a strictly bijective non-self-aliasing layout (`strides[d] >= elem_bytes` for `dims[d] > 1`, and sorted non-trivial axes satisfy `strides[a_next] >= dims[a_prev] * strides[a_prev]`). Partial overlap or mismatched/self-aliasing strides **MUST** fail with `STATUS_INVALID_FIELD` (`DNR=1`) or `STATUS_GRAPH_INVALID`.
- **Invalid-Input Handling:** Unsupported opcode/dtype -> `STATUS_UNSUPPORTED_OP` (`0x0101`); invalid dims, `alpha` non-finite, `eps` non-finite or `<= 0`, `theta` non-finite or `<= 0`, odd `rotary_dim` (or `rotary_dim == 0` with odd `head_dim`), `USE_POS_IDS_TENSOR && USE_EXEC_SEQ_POS` both set, non-finite/negative `scale`, `top_k > num_experts`, `num_q_heads % num_kv_heads != 0`, non-divisible quant block, or non-zero reserved flags -> `STATUS_INVALID_FIELD` (`0x0002`, `DNR=1`, or `STATUS_GRAPH_INVALID` in `OP_GRAPH_COMPILE`); runtime `token_id < 0 || token_id >= vocab_size` in `OP_EMBED_LOOKUP` -> `STATUS_BOUNDS_VIOLATION` (`0x0104`, `DNR=1`).

#### 6.3.3 Per-Opcode Normative Definitions (`0x20–0x2E`)

- **`0x20 OP_GEMM`:** `inputs=[A, B]` (or `[A, B, bias]` if `HAS_BIAS=1`, `bias` shape `[N]` or `[1, N]` in `dst_dtype` or `FP32`), `outputs=[Y]`. Computes `Y[M, N] = alpha * (op(A) @ op(B)) + bias` (`alpha` as IEEE FP32 bit pattern, e.g., `0x3F800000` = `1.0f`). Block-quantized `B` requires `TRANS_B=1` (`[N, K]` row-major, quantized along `K`).
  `cdw10=M (u32)`, `cdw11=N (u32)`, `cdw12=K (u32)`, `cdw13=[31:24] accum_dtype, [23:16] wt_dtype, [15:8] dst_dtype, [7:0] src_dtype`, `cdw14=alpha_fp32_bits`, `cdw15=flags` (`[0] TRANS_A`, `[1] TRANS_B`, `[2] HAS_BIAS`, `[3] SATURATE_OUT`).
- **`0x21 OP_GEMV`:** Decode specialization of `OP_GEMM` with `M == 1` (`cdw10 != 1` fails with `STATUS_INVALID_FIELD`). Identical `inputs`, `outputs`, and `cdw10..cdw15` layout.
- **`0x22 OP_RMS_NORM`:** `inputs=[X]` (`NO_WEIGHT=1`) or `[X, weight]` (`NO_WEIGHT=0`, `weight` shape `[hidden_dim]`, dtype `FP32` or `src_dtype`), `outputs=[Y]`. Supports rank `2..4` tensors normalized along the innermost axis `hidden_dim = dims[rank-1]` with `rows = prod(dims[0..rank-2])` (e.g., per-head QK-RMSNorm `[B, S, H, D]`). For each row `r in [0, rows)`: `y[r, i] = (x[r, i] / sqrt((1/D) * sum_j x[r, j]^2 + eps)) * (w[i] + unit_offset)` in `FP32` (`unit_offset = 1.0` if `UNIT_OFFSET_GEMMA=1`, else `0.0`; `w[i] = 1.0` if `NO_WEIGHT=1`).
  `cdw10=rows`, `cdw11=hidden_dim`, `cdw12=eps_fp32_bits` (`> 0`), `cdw13=[15:8] dst_dtype, [7:0] src_dtype`, `cdw14=flags` (`[0] NO_WEIGHT`, `[1] UNIT_OFFSET_GEMMA`).
- **`0x23 OP_LAYER_NORM`:** `inputs=[X, weight?, bias?]` (packed in order; e.g., if `NO_WEIGHT=1 && NO_BIAS=0`, `inputs=[X, bias]`; `weight`/`bias` shape `[hidden_dim]`, dtype `FP32` or `src_dtype`), `outputs=[Y]`. Supports rank `2..4` tensors normalized along the innermost axis `hidden_dim = dims[rank-1]`. For each row `r`: `mu = mean(x[r, :])`, `var = mean((x[r, :] - mu)^2)`, `y[r, i] = ((x[r, i] - mu) / sqrt(var + eps)) * w[i] + b[i]` in `FP32` (`w[i]=1` if `NO_WEIGHT=1`, `b[i]=0` if `NO_BIAS=1`).
  `cdw10=rows`, `cdw11=hidden_dim`, `cdw12=eps_fp32_bits` (`> 0`), `cdw13=[15:8] dst_dtype, [7:0] src_dtype`, `cdw14=flags` (`[0] NO_WEIGHT`, `[1] NO_BIAS`).
- **`0x24 OP_ROPE`:** `inputs=[X]` (or `[X, pos_ids]` when `USE_POS_IDS_TENSOR=1`, `pos_ids` `INT32`/`UINT32`). When graph-only `SCALED=1` (bit 3): appends `scale_params` (rank 1, `UINT32`, `dims=[8]`, `byte_size == 32`, `struct uncp_rope_scale_params`) and, for `scaling_type == FREQ_FACTORS (5)`, trailing `freq_factors` (rank 1, `FP32`, `dims=[d_r/2]`, finite `> 0.0f`), giving `[X, (pos_ids?), scale_params, (freq_factors?)]` (`<= 4` inputs). Exact in-place aliasing is permitted **strictly** for `outputs[0]` against `inputs[0]` (`X`) only. Canonical shape `[batch, seq_len, num_heads, head_dim]` (rank 3 implies `batch=1`). Rotates `rotary_dim` (`d_r`, even, `<= head_dim`; `0` means `head_dim`; dims `[d_r..head_dim-1]` pass through) using FP64 `base_inv_freq(j) = theta^(-2j / d_r)` and `attn_eff = (attn_factor == 0.0f) ? 1.0 : attn_factor`:
  - `NONE (0)`: `inv_freq(j) = base_inv_freq(j)` (`factor` `0.0f` or `1.0f`).
  - `LINEAR (1)`: `inv_freq(j) = base_inv_freq(j) / factor`.
  - `NTK (2)`: requires `d_r > 2`; `theta_eff = theta * factor^(d_r / (d_r - 2))`, `inv_freq(j) = theta_eff^(-2j / d_r)`.
  - `LLAMA3 (3)`: `wavelen = 2*pi / base_inv_freq(j)`, `low_w = orig_ctx_len / low_freq_factor`, `high_w = orig_ctx_len / high_freq_factor`; if `wavelen < high_w` keep `base_inv_freq`; else if `wavelen > low_w` divide by `factor`; else `smooth = (orig_ctx_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)`, `inv_freq = (1 - smooth) * (base_inv_freq / factor) + smooth * base_inv_freq`.
  - `YARN (4)`: requires `theta > 1.0f`, `beta_slow = low_freq_factor > 0`, `beta_fast = high_freq_factor > beta_slow`, `orig_ctx_len > 0`; `find_corr_dim(r) = (d_r * ln(orig_ctx_len / (r * 2*pi))) / (2 * ln(theta))`, `low = max(floor(find_corr_dim(beta_fast)), 0)`, `high = min(ceil(find_corr_dim(beta_slow)), d_r - 1)`, `denom = (high == low) ? 0.001 : (high - low)`, `ramp = clamp((j - low) / denom, 0, 1)`, `inv_freq = (base_inv_freq / factor) * ramp + base_inv_freq * (1 - ramp)`.
  - `FREQ_FACTORS (5)`: `inv_freq(j) = base_inv_freq(j) / freq_factors[j]`.
  Angle `angle(p, j) = p * inv_freq(j)`; `ca = (float)(cos(angle) * attn_eff)`, `sa = (float)(sin(angle) * attn_eff)`; interleaved `(2j, 2j+1)` if `NEOX_STYLE=0`, split-half `(j, j + d_r/2)` if `NEOX_STYLE=1`; `(x'_a, x'_b) = (x_a * ca - x_b * sa, x_a * sa + x_b * ca)` in `FP32`. Position `p = pos_ids[b, t]` if `USE_POS_IDS_TENSOR=1`, else `args.seq_pos + t` if `USE_EXEC_SEQ_POS=1`, else `(uint32_t)pos_offset + t`.
  `cdw10=seq_len`, `cdw11=num_heads`, `cdw12=head_dim`, `cdw13=theta_fp32_bits` (`> 0`), `cdw14=pos_offset (u32)`, `cdw15=[31:16] rotary_dim, [15:8] dtype, [3] SCALED (graph-only), [2] USE_EXEC_SEQ_POS, [1] USE_POS_IDS_TENSOR, [0] NEOX_STYLE`. `0x0D OP_ADMIN_QUERY_OP_CAPS` `op_feature_flags` advertises `[3..7]` for `LINEAR`/`NTK`/`LLAMA3`/`YARN`/`FREQ_FACTORS` (`0xFF`).
- **`0x25 OP_SDPA`:** Graph-only (`OP_GRAPH_COMPILE`/`OP_GRAPH_EXEC`). `inputs=[Q, K, V]` (or `[Q, K, V, attn_mask]` if `HAS_ATTN_MASK=1`, additive mask broadcastable to `[batch, num_q_heads, q_len, kv_len]`), `outputs=[O]`. Canonical tensor layout `[batch, seq_len, num_heads, head_dim]` (rank 3 implies `batch=1`); `batch` and `q_len` come from `Q.dims`. Computes `O = softmax(scale * Q K^T + mask) V` in `FP32` with GQA `kv_head = floor(q_head / (num_q_heads / num_kv_heads))` (`num_q_heads % num_kv_heads == 0`), supporting `qk_head_dim != v_head_dim` (MLA). If `CAUSAL=1`, keys at `j > q_abs_pos` receive `-Inf`, where `q_abs_pos = (PAGED_KV ? args.seq_pos : kv_len - q_len) + q_idx`. If `PAGED_KV=1`, K/V blocks are gathered via `args.kv_page_table_handle` (Section 7.3).
  `cdw10=num_q_heads`, `cdw11=num_kv_heads`, `cdw12=[31:16] v_head_dim (0=qk_head_dim), [15:0] qk_head_dim`, `cdw13=scale_fp32_bits` (`0` = `1/sqrt(qk_head_dim)`), `cdw14=kv_len`, `cdw15=flags` (`[0] CAUSAL`, `[1] PAGED_KV`, `[2] HAS_ATTN_MASK`).
- **`0x26 OP_ACT`:** Unary (`inputs=[X]`): `0=SiLU` (`x / (1 + exp(-x))`), `1=GELU_EXACT` (`0.5*x*(1 + erf(x/sqrt(2)))`), `2=GELU_TANH` (`0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))`), `3=ReLU` (`max(0, x)`). Binary gated (`inputs=[gate, up]`): `4=SwiGLU_Gated` (`SiLU(gate) * up`), `5=GeGLU_Gated` (`GELU_TANH(gate) * up`). `outputs=[Y]`.
  `cdw10=elem_count`, `cdw11=act_type`, `cdw12=[15:8] dst_dtype, [7:0] src_dtype`.
- **`0x27 OP_SOFTMAX`:** `inputs=[X]`, `outputs=[Y]`. Along last axis (`cols`) in `FP32`: `m = max_j x[r, j]`, `y[r, i] = exp(x[r, i] - m) / sum_j exp(x[r, j] - m)` (or `log_softmax = (x[r, i] - m) - log(sum_j exp(x[r, j] - m))` if `flags[0] LOG_SOFTMAX=1`). All-`-Inf` rows output `0.0` (or `-Inf` if `LOG_SOFTMAX=1`).
  `cdw10=rows`, `cdw11=cols`, `cdw12=[15:8] dst_dtype, [7:0] src_dtype`, `cdw13=flags`.
- **`0x28 OP_EMBED_LOOKUP`:** `inputs=[token_ids (INT32/UINT32), embed_table]`, `outputs=[Y]`. `Y[t, :] = Table[token_ids[t], :]` with optional dequantization from `table_dtype` to `dst_dtype`. Runtime `token_id < 0 || token_id >= vocab_size` fails with `STATUS_BOUNDS_VIOLATION`.
  `cdw10=num_tokens`, `cdw11=hidden_dim`, `cdw12=vocab_size`, `cdw13=[15:8] dst_dtype, [7:0] table_dtype`.
- **`0x29 OP_ELEMWISE`:** `inputs=[A, B]` (or `[A]` for `SCALE`), `outputs=[Y]`. `0=ADD`, `1=SUB`, `2=MUL`, `3=SCALE` (`a * scalar` promoted to `FP32` for float dtypes), `4=DIV` (integer `DIV` by `0` deterministically returns `0`), `5=MAX`, `6=MIN` using standard NumPy/ONNX right-aligned multidirectional broadcasting (`1` broadcasts to `D`). `cdw10=elem_count` is the **output** element count.
  `cdw10=elem_count`, `cdw11=subop`, `cdw12=[15:8] dst_dtype, [7:0] src_dtype`, `cdw13=scalar_fp32_bits`.
- **`0x2A OP_MOE_ROUTE`:** Graph-only (`OP_GRAPH_COMPILE`/`OP_GRAPH_EXEC`). `inputs=[logits]` (plus `inputs[1] = router_bias` `[num_experts]` when `flags[2] HAS_ROUTER_BIAS=1`), `outputs=[topk_weights (FP32, [M, top_k]), topk_indices (UINT32, [M, top_k])]`. Applies Softmax (`flags[1]=0`) or Sigmoid (`flags[1]=1`) across `num_experts` in `FP32` to form base scores `s`. Selection scores are `s_sel = s + router_bias` when `HAS_ROUTER_BIAS=1` (else `s`). If `n_group > 0` (`num_experts % n_group == 0`, `1 <= topk_group <= n_group`, `top_k <= topk_group * (num_experts / n_group)`), ranks groups by the sum of the top-2 `s_sel` values per group (`top-1` if group size `< 2`) and restricts candidate experts to the top `topk_group` groups. Selects `top_k` (`1 <= top_k <= num_experts`) largest `s_sel` values with **deterministic tie-breaking (lower expert index wins)**, gathers **unbiased** weights `w_i = s[chosen_i]`, optionally renormalizes `w_i / (sum(w) + eps)` when `flags[0] RENORM_WEIGHTS=1` (`eps` finite `>= 0.0f`), and scales by `route_scale` (`cdw15 == 0` -> `1.0f`, else finite `> 0.0f`).
  `cdw10=num_tokens`, `cdw11=num_experts`, `cdw12=[31:24] topk_group, [23:16] n_group, [15:0] top_k`, `cdw13=flags` (`[0] RENORM_WEIGHTS`, `[1] SIGMOID_GATE`, `[2] HAS_ROUTER_BIAS`), `cdw14=eps_fp32_bits`, `cdw15=route_scale_fp32_bits`.
- **`0x2B OP_QUANT_CAST`:** `inputs=[X]`, `outputs=[Y]`. Elementwise dtype conversion / quantization / dequantization between supported `dtype_mask` formats using RNE + integer saturation. For scalar `INT8`/`INT4`: quantizing (`float -> int`) computes `clamp_sat(round_rne(x / scale))` and dequantizing (`int -> float`) computes `(float)x * scale` (`scale` MUST be finite and `> 0.0f`); `scale` is ignored for `MXFP4`, `GGUF_*`, and float-to-float casts.
  `cdw10=elem_count`, `cdw11=src_dtype`, `cdw12=dst_dtype`, `cdw13=scale_fp32_bits`, `cdw14=flags` (`[0] SATURATE`).
- **`0x2C OP_MOE_GROUPED_GEMM`:** Graph-only (`OP_GRAPH_COMPILE`/`OP_GRAPH_EXEC`). Strictly disjoint output required. Two modes via `flags[4] FIXED_BATCH_EXPERTS`:
  - `FIXED_BATCH_EXPERTS=0` (Indexed MoE): `inputs=[A ([M, K] if INPUT_PER_TOPK=0 else [M, top_k, K]), B_experts ([num_experts, N, K] with TRANS_B=1), expert_indices ([M, top_k], UINT32)]`, `outputs=[Y ([M, top_k, N])]`. Computes `Y[t, r, :] = A_in[t, r, :] @ op(B_experts[expert_indices[t, r]])` in `FP32`. Runtime `expert_indices[t, r] >= num_experts` fails with `STATUS_BOUNDS_VIOLATION`.
  - `FIXED_BATCH_EXPERTS=1` (Static Batched GEMM for MLA `W_UK`/`W_UV` per-head absorption): `inputs=[A ([G, M, K]), B ([G, N, K] if TRANS_B=1 else [G, K, N])]`, `outputs=[Y ([G, M, N])]`. Computes `Y[g] = op(A[g]) @ op(B[g])` for `g in [0, G)`.
  - `cdw10=M`, `cdw11=N`, `cdw12=K`, `cdw13=[31:24] accum_dtype, [23:16] wt_dtype, [15:8] dst_dtype, [7:0] src_dtype`, `cdw14=[31:16] num_experts_or_G, [15:0] top_k`, `cdw15=flags` (`[0] TRANS_A`, `[1] TRANS_B`, `[3] SATURATE_OUT`, `[4] FIXED_BATCH_EXPERTS`, `[5] INPUT_PER_TOPK`).
- **`0x2D OP_MOE_COMBINE`:** Graph-only (`OP_GRAPH_COMPILE`/`OP_GRAPH_EXEC`). Strictly disjoint output required. `inputs=[expert_out ([M, top_k, hidden_dim]), topk_weights ([M, top_k], FP32)]` (plus `inputs[2] = shared_out ([M, hidden_dim])` if `flags[0] ADD_SHARED=1`), `outputs=[Y ([M, hidden_dim])]`. Computes `Y[t, d] = sum_{r=0..top_k-1} topk_weights[t, r] * expert_out[t, r, d] (+ shared_out[t, d])` in `FP32`.
  `cdw10=num_tokens`, `cdw11=top_k`, `cdw12=hidden_dim`, `cdw13=[15:8] dst_dtype, [7:0] src_dtype`, `cdw14=flags` (`[0] ADD_SHARED`).
- **`0x2E OP_TENSOR_CONCAT`:** Graph-only (`OP_GRAPH_COMPILE`/`OP_GRAPH_EXEC`). Strictly disjoint output required. `inputs=[A, B]` (matching rank `1..4`, matching dtype, matching dims except `concat_axis`), `outputs=[Y]`. Concatenates `A` and `B` along `concat_axis` (`Y[..., 0:a_axis_dim, ...] = A`, `Y[..., a_axis_dim:a_axis_dim+b_axis_dim, ...] = B`).
  `cdw10=outer_count`, `cdw11=a_axis_dim`, `cdw12=b_axis_dim`, `cdw13=inner_count`, `cdw14=[15:8] dtype, [7:0] concat_axis`, `cdw15=flags` (`0`).

### 6.4 Graph & Synchronization Commands (`0x30–0x34`)

| Opcode | Name | Key Inputs & `cqe.result` |
| :---: | :--- | :--- |
| `0x30` | `OP_GRAPH_COMPILE` | `src_handle`: host IOVA/SGL of serialized DAG; `length`: DAG byte length; returns `graph_handle` in `cqe.result` (or `STATUS_UNSUPPORTED_OP` with offending `node_idx` in `cqe.result`). |
| `0x31` | `OP_GRAPH_EXEC` | `dst_handle`: `graph_handle`; `param_addr`: host IOVA/SGL of `uncp_graph_exec_args`; `length`: args byte size. |
| `0x32` | `OP_GRAPH_DESTROY` | `dst_handle`: `graph_handle`. |
| `0x33` | `OP_FENCE` | Per-context 64-bit timeline fence (`fence_id` `0..15`, initialized to `0` on `OP_ADMIN_CREATE_CTX`): `cdw10=[16] OP (0=WAIT, 1=SIGNAL), [15:0] fence_id`; `cdw11=val_lo`; `cdw12=val_hi`. `fence_id > 15` or `OP > 1` fails with `STATUS_INVALID_FIELD` (`DNR=1`). `SIGNAL` drains prior ops on this SQ to device-memory visibility and sets `fence = max(fence, val)`; `WAIT` stalls itself and all subsequent SQ ops (even if `flags.FENCE == 0`) until `fence >= val` (aborts with `STATUS_ABORTED` on reset/FLR/`DESTROY_CTX`). |
| `0x34` | `OP_NOP` | No-op doorbell/round-trip latency probe; echoes `cdw10..11` in `cqe.result`. |

---

## 7. `OP_GRAPH_COMPILE` Binary DAG & `OP_GRAPH_EXEC` Runtime Arguments

### 7.1 Serialized DAG Layout (`OP_GRAPH_COMPILE`)
Buffer layout in host RAM: `[uncp_graph_hdr (32B)]` followed immediately by `num_tensors * uncp_tensor_desc (64B)` followed immediately by `num_nodes * uncp_graph_node (56B)`. Nodes **must** be topologically ordered (`node[i]` outputs may only feed `node[j]` where `j > i`).

```c
struct uncp_graph_hdr {
    uint32_t magic;       /* 0x47504355 ("UCPG") */
    uint16_t version;     /* 0x0002 */
    uint16_t flags;       /* Bit 0: CRC32C_VALID */
    uint32_t num_tensors;
    uint32_t num_nodes;
    uint32_t total_bytes; /* 32 + 64*num_tensors + 56*num_nodes */
    uint32_t crc32c;      /* CRC32C over bytes [0x20..total_bytes-1] */
    uint64_t reserved;
};
_Static_assert(sizeof(struct uncp_graph_hdr) == 32, "uncp_graph_hdr must be 32 bytes");

struct uncp_tensor_desc {
    uint32_t tensor_id;
    uint8_t  dtype;       /* Bit index matching identify.dtype_mask */
    uint8_t  rank;        /* 1..4 */
    uint8_t  role;        /* 0=WEIGHT, 1=ACT, 2=INPUT, 3=OUTPUT, 4=KV_CACHE, 5=SCRATCH */
    uint8_t  flags;       /* [0] DYNAMIC_BINDING_ALLOWED, [4:1] DYNAMIC_DIM_MASK, [7:5] RSVD */
    uint64_t buf_handle;  /* 0 if bound dynamically at OP_GRAPH_EXEC */
    uint64_t byte_offset;
    uint64_t byte_size;
    uint32_t dims[4];
    uint32_t strides[4];
};
_Static_assert(sizeof(struct uncp_tensor_desc) == 64, "uncp_tensor_desc must be 64 bytes");

struct uncp_graph_node {
    uint8_t  opcode;      /* UNCP_LLM_V1 opcode (0x20..0x2E) */
    uint8_t  flags;
    uint16_t num_inputs;  /* 1..4 */
    uint16_t num_outputs; /* 1..2 */
    uint16_t reserved;
    uint32_t inputs[4];   /* tensor_id indices */
    uint32_t outputs[2];  /* tensor_id indices */
    uint32_t op_params[6];/* maps to cdw10..cdw15 */
};
_Static_assert(sizeof(struct uncp_graph_node) == 56, "uncp_graph_node must be 56 bytes");
```

- **Graceful Fallback Contract:** If node `k` cannot be lowered by the active NPU Translation Profile, `OP_GRAPH_COMPILE` fails with `STATUS_UNSUPPORTED_OP` (`0x0101`) and sets `cqe.result = k` (`node_idx`). The host runtime (`ggml-uncp`) partitions node `k` to host CPU and recompiles the remaining subgraphs.

### 7.2 `OP_GRAPH_EXEC` Runtime Argument Table
Buffer layout: `[uncp_graph_exec_args_hdr (32B)]` followed by `num_bindings * uncp_binding_entry (24B)`, and when `args.flags[0] (EXEC_FLAG_HETERO_BATCH) == 1`, followed immediately by `batch_size * uncp_seq_exec_desc (16B)`.

```c
struct uncp_graph_exec_args_hdr {
    uint32_t seq_pos;
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t num_bindings;
    uint64_t kv_page_table_handle;
    uint32_t kv_page_table_bytes;
    uint32_t flags;       /* [0] EXEC_FLAG_HETERO_BATCH, [31:1] RSVD (0) */
};
_Static_assert(sizeof(struct uncp_graph_exec_args_hdr) == 32, "uncp_graph_exec_args_hdr must be 32 bytes");

struct uncp_binding_entry {
    uint32_t tensor_id;
    uint32_t reserved;
    uint64_t buf_handle;
    uint64_t byte_offset;
};
_Static_assert(sizeof(struct uncp_binding_entry) == 24, "uncp_binding_entry must be 24 bytes");

struct uncp_seq_exec_desc {
    uint32_t seq_pos;     /* Starting token position for this sequence */
    uint32_t q_len;       /* Active query tokens for this sequence (1 <= q_len <= args.seq_len) */
    uint32_t kv_len;      /* Total valid KV context length for this sequence */
    uint32_t flags;       /* Reserved (must be 0) */
};
_Static_assert(sizeof(struct uncp_seq_exec_desc) == 16, "uncp_seq_exec_desc must be 16 bytes");
```

#### 7.2.1 Heterogeneous Batch Semantics (`Q4.1`)
- **Homogeneous Mode (`EXEC_FLAG_HETERO_BATCH == 0`):** All `batch_size` sequences share `(args.seq_pos, args.seq_len)` and `kv_seq_desc[b].seq_kv_len` (or `OP_SDPA` `kv_len`).
- **Heterogeneous / Continuous-Batch Mode (`EXEC_FLAG_HETERO_BATCH == 1`):** `args.batch_size * uncp_seq_exec_desc (16B)` follows the binding table. Every `seq_desc[b]` **MUST** satisfy `1 <= seq_desc[b].q_len <= args.seq_len`, `seq_desc[b].flags == 0`, `seq_desc[b].kv_len >= 1`, and when `CAUSAL=1` (`OP_SDPA`), `seq_desc[b].kv_len >= seq_desc[b].seq_pos + seq_desc[b].q_len`. When `PAGED_KV=1`, `seq_desc[b].kv_len` **MUST** equal `kv_seq_desc[b].seq_kv_len`.
  - `OP_ROPE` (`USE_EXEC_SEQ_POS=1`): sequence `b`, token `t in [0, seq_desc[b].q_len)` uses position `seq_desc[b].seq_pos + t`.
  - `OP_SDPA`: sequence `b` executes attention over `q_len = seq_desc[b].q_len`, `kv_len = seq_desc[b].kv_len`, and `q_abs_pos = seq_desc[b].seq_pos + qi`.

#### 7.2.2 Dynamic Shape Envelopes, Recompilation Triggers & Concurrent Memory Access (`Q4.3`)
- **Static vs. Dynamic Dimensions (`DYNAMIC_DIM_MASK`):** In `uncp_tensor_desc.flags`, bits `[4:1]` form `DYNAMIC_DIM_MASK` (bit `1 + d` corresponds to axis `d`). Axes with bit `1 + d == 0` are **static** and immutable. Axes with bit `1 + d == 1` are **dynamic**, and `dims[d]` declares the **maximum shape envelope** `max_dim[d]` for which `strides[d]` and `byte_size` are pre-allocated and validated at `OP_GRAPH_COMPILE`. For dynamic axes, `args.batch_size`, `args.seq_len`, and `args.seq_pos` override compile-time `uncp_graph_node.op_params` (`M`, `rows`, `seq_len`, `num_tokens`, `elem_count`, `kv_len`) at `OP_GRAPH_EXEC` runtime.
- **Canonical Dynamic Axis Mapping (Fixed Compile-Time Strides):**
  - Rank-4 `[B, S, H, D]`: axis `0` = `args.batch_size` (`1 <= B <= dims[0]`), axis `1` = `args.seq_len` (`1 <= S <= dims[1]`), axes `2, 3` static. (Exception: `OP_SDPA` `attn_mask` `[B, H_q, S, kv_len]` maps axis `0` = `B`, axis `1` static `H_q`, axis `2` = `S`, axis `3` = `kv_len`.)
  - Rank-3 `[S, H, D]`: axis `0` = `args.seq_len` (`1 <= S <= dims[0]`), axes `1, 2` static (`args.batch_size` **MUST** equal `1`).
  - Rank-2 `[M, D]`: axis `0` = `args.batch_size * args.seq_len` (overflow-checked; `1 <= B * S <= dims[0]`), axis `1` static.
  - Rank-1 `[M]` (e.g., `token_ids` in `OP_EMBED_LOOKUP`): axis `0` = `args.batch_size * args.seq_len` (`1 <= B * S <= dims[0]`).
  - `OP_SDPA` with `PAGED_KV=1`: `inputs=[Q, K_new, V_new]` where `K_new`/`V_new` are `[B, q_len, H_kv, D]` new-token tensors (written into tail slots when `KV_WRITE_NEW_TOKENS=1`), while full context K/V history is read from `k_pool_handle`/`v_pool_handle`.
- **Permitted Without Recompilation:** Autoregressive decode graphs execute repeatedly across growing context lengths with **zero recompilation** while varying `args.seq_pos`, `args.seq_len` (`<= max_seq`), `args.batch_size` (`<= max_batch`), KV page-table contents/`block_tokens`, and dynamic `buf_handle`/`byte_offset` bindings (`DYNAMIC_BINDING_ALLOWED == 1`).
- **Recompilation Required (else `STATUS_GRAPH_INVALID`, `DNR=1`):** Exceeding any compile-time `max_dim[d]`, changing any static dimension or `dtype`, or violating node specialization (e.g., `OP_GEMV` node when `batch_size * seq_len > 1`).
- **Graph Cache Invalidation & Refcounting:** Compiled `graph_handle`s are immutable; invalidated only by `OP_GRAPH_DESTROY`, `OP_ADMIN_DESTROY_CTX`, `CC.EN=0`, `NSSR`, FLR, or surprise removal (`DEV_GEN++`). `OP_ADMIN_PROFILE_LOAD` is forbidden (`STATUS_HANDLE_BUSY`) while any `ctx_id` or `graph_handle` is active. Static `buf_handle != 0` tensors hold a refcount for the graph's lifetime; dynamic bindings, `kv_page_table_handle`, `k_pool_handle`, and `v_pool_handle` hold refcounts for the duration of `OP_GRAPH_EXEC`.
- **Concurrent Memory Access & Hazard Contract (`Q4.3`):**

| Hazard / Access Pattern | Responsibility Domain | Normative Rule |
| :--- | :--- | :--- |
| **WAW (overlapping `OUTPUT`, `SCRATCH`, or `KV_WRITE_NEW_TOKENS`)** | Host runtime across SQs; Device intra-batch KV | Host **MUST** serialize overlapping writes via `sqe.flags.FENCE` or `OP_FENCE (SIGNAL/WAIT)`. Device rejects intra-batch KV tail-block write collisions (`STATUS_GRAPH_INVALID`). |
| **RAW / WAR across SQs or DMA + Graph** | Host runtime (`OP_FENCE` / `sqe.flags.FENCE`) | Unsynchronized concurrent `OP_DMA_H2D`/`D2H` or `OP_GRAPH_EXEC` against a buffer being written produces undefined data unless serialized by `OP_FENCE (SIGNAL/WAIT)` or separate completion epochs. |
| **Page-table / Exec-args modification during execution** | Device (`Q0.3` snapshot) | Device **MUST** capture an immutable snapshot of `uncp_graph_exec_args_hdr`, `binding_entry[]`, `seq_exec_desc[]`, and `kv_page_table` before executing node `0`; subsequent host/DMA mutations do not affect the in-flight execution. |
| **Buffer / Pool / Graph reclamation during pending ops** | Device (`STATUS_HANDLE_BUSY`) + Host | Static `buf_handle`s hold a refcount for `graph_handle` lifetime; `OP_MEM_FREE` / `OP_GRAPH_DESTROY` while refcount `> 0` fails with `STATUS_HANDLE_BUSY` (`0x0103`). |

---

### 7.3 Binary Paged KV-Cache Page-Table Format & Lifecycle

When `OP_SDPA` has `PAGED_KV=1`, `args.kv_page_table_handle` points to a device-resident buffer (populated via `OP_DMA_H2D` before `OP_GRAPH_EXEC`) formatted as `[uncp_kv_page_table_hdr (32B)]`, followed by `num_seqs * uncp_kv_seq_desc (16B)`, followed by `uint32_t phys_block_ids[total_entries]` (`kv_entry_bytes = 4`).

```c
struct uncp_kv_page_table_hdr {
    uint32_t magic;              /* 0x50564B55 ("UKVP") */
    uint16_t version;            /* 0x0002 */
    uint16_t block_tokens;       /* Power of two >= 1 (e.g., 16, 32, 64) */
    uint32_t num_seqs;           /* Must equal args.batch_size */
    uint32_t max_blocks_per_seq;
    uint64_t k_pool_handle;      /* Device buffer_handle for K blocks */
    uint64_t v_pool_handle;      /* Device buffer_handle for V blocks (may equal k_pool_handle) */
};
_Static_assert(sizeof(struct uncp_kv_page_table_hdr) == 32, "uncp_kv_page_table_hdr must be 32 bytes");

struct uncp_kv_seq_desc {
    uint32_t seq_kv_len;         /* Total valid tokens for this sequence (>= 1) */
    uint32_t num_blocks;         /* ceil(seq_kv_len / block_tokens), <= max_blocks_per_seq */
    uint32_t block_table_offset; /* Element index into phys_block_ids[] */
    uint32_t flags;              /* [0] KV_WRITE_NEW_TOKENS, [31:1] RSVD */
};
_Static_assert(sizeof(struct uncp_kv_seq_desc) == 16, "uncp_kv_seq_desc must be 16 bytes");
```

- **Physical Pool Layout:**
  - **Separate Pools (`k_pool_handle != v_pool_handle`):** Physical block `p` in K pool resides at byte offset `p * k_block_bytes` with contiguous layout `[num_kv_heads, block_tokens, qk_head_dim]`; physical block `p` in V pool resides at `p * v_block_bytes` with layout `[num_kv_heads, block_tokens, v_head_dim]` (natively supporting MLA `qk_head_dim != v_head_dim`).
  - **Unified Pool (`k_pool_handle == v_pool_handle`):** Physical block `p` resides at `p * (k_block_bytes + v_block_bytes)` storing `[K_block, V_block]` contiguously.
- **Lifecycle & Shared Prefix Copy-on-Write (`Q4.2`):** The host allocates KV pools via `OP_MEM_ALLOC`, tracks `refcnt[phys_block_id]` in host slab tables, and shares read-only prefix blocks across sequences by referencing the same `phys_block_id`. When two sequences share a partially populated prefix block `p_shared` (e.g., `prev_len % block_tokens != 0`) and diverge:
  1. The host allocates a fresh physical block `p_new`, copies `p_shared` -> `p_new` via `OP_MEM_COPY_D2D` (before appending divergent tokens), decrements `refcnt[p_shared]`, and updates the diverging sequence's page-table entry to `p_new`.
  2. Host **MUST** serialize `OP_MEM_COPY_D2D` before the subsequent `OP_GRAPH_EXEC` using `sqe.flags.FENCE` or `OP_FENCE`.
  3. **Device-Side Write-Target Aliasing Guard:** If two distinct sequences in the same batch both set `KV_WRITE_NEW_TOKENS=1` and their writable tail physical block ranges `[seq_pos / block_tokens .. (seq_pos + q_len - 1) / block_tokens]` share any `phys_block_id`, the device **MUST** reject `OP_GRAPH_EXEC` with `STATUS_GRAPH_INVALID` (`DNR=1`) before modifying any KV pool bytes.
  4. **Safe Reclamation:** A freed physical block `p` may be reassigned only when host `refcnt[p] == 0` AND all `OP_GRAPH_EXEC` CQEs referencing `p` have been observed.
- **Validation:** Device **MUST** verify `32 <= args.kv_page_table_bytes <= alloc_size`, `magic == 0x50564B55`, `version == 0x0002`, `block_tokens` is a power of two `>= 1`, `num_seqs == args.batch_size`, `32ULL + (uint64_t)num_seqs * 16ULL <= args.kv_page_table_bytes`, `rem = args.kv_page_table_bytes - 32ULL - (uint64_t)num_seqs * 16ULL` has `rem % 4ULL == 0` with `total_entries = rem / 4ULL`, `k_pool_handle` and `v_pool_handle` belong to `ctx_id`, every `uncp_kv_seq_desc` satisfies `seq_kv_len >= 1`, `num_blocks == ((seq_kv_len - 1) / block_tokens) + 1`, `num_blocks <= max_blocks_per_seq`, `block_table_offset <= total_entries && num_blocks <= total_entries - block_table_offset`, and every `phys_block_id` satisfies separate/unified pool bounds (Section 4.7.8) before executing `OP_SDPA`.

---

### 7.4 Fallback Execution Tiers, Capability Discovery & Partitioning Cost Model

#### 7.4.1 Separated Runtime Execution Metrics & Summary Tiers (`Q6.2`)
Runtimes (`libuncp` / `ggml-uncp`) **MUST** report the following seven dimensions independently for every compiled workload, accompanied by explicit reference context (`model`, `mode`, `dtypes`, `host_cpu_profile`, `accelerator_profile`, `host_link`, `evidence_category`, and per-parameter provenance `measured` / `calibrated` / `calibrated_indirect` / `literature_estimate` / `assumed`):
1. **Functional Compatibility:** Boolean (`true` iff the workload fits device memory/shape envelopes and every node has a native or fallback execution path).
2. **Native Device Operation Coverage:** `native_op_instances / total_op_instances` (`0–100%`).
3. **Host Fallback Frequency:** `host_fallback_cuts_per_token` and `host_fallback_op_pct`.
4. **Directional Host-Device Transfer Volume:** Separate `d2h_mb_per_token` and `h2d_mb_per_token` (plus `total_xfer_mb_per_token`).
5. **Native Performance Retention:** Effective `tok/s` relative to unpartitioned local accelerator `tok/s` (`p10`/`p50`/`p90` under simulation).
6. **Host CPU-Relative Speedup:** Effective `tok/s` relative to the stated reference host CPU baseline (`p10`/`p50`/`p90`).
7. **Predicted vs. Measured Performance:** `predicted_tok_s` and `measured_tok_s` (strictly `null`/`None` until physically measured on hardware).

A simplified summary tier (`FULLY_ACCELERATED`, `PARTIALLY_ACCELERATED`, `FUNCTIONAL_COMPATIBILITY`, `UNSUPPORTED`) **MAY** be emitted as a user-facing summary **alongside** — never replacing — the seven independent metrics:

| Summary Tier | Normative Criteria | Runtime Reporting Requirement |
| :--- | :--- | :--- |
| **`FULLY_ACCELERATED`** | `0` CPU fallback cuts/step, retention `>= 90%`, **AND** CPU speedup `>= 1.5x` | Standard accelerated execution |
| **`PARTIALLY_ACCELERATED`** | `(retention >= 50% && speedup >= 1.5x)` **OR** `(speedup >= 2.0x && retention >= 25%)` **OR** `speedup >= 5.0x` | Flagged as degraded partial offload (still meaningful acceleration) |
| **`FUNCTIONAL_COMPATIBILITY`** | Executable, but `speedup < 1.2x` (even if `100%` native!), or `1.2x <= speedup < 1.5x`, or `(retention < 25% && speedup < 5.0x)`, or `(retention < 50% && speedup < 2.0x)` | **MUST** emit `UNCP_EXEC_COMPAT_DEGRADED`; **MUST NOT** advertise efficient acceleration |
| **`UNSUPPORTED`** | Exceeds device memory/shape envelope or unpartitionable op | Fail fast before execution |

#### 7.4.2 Pre-Execution Capability Discovery
Before compiling or running a model, the host runtime **MUST** inspect `IDENTIFY` (`op_profile_mask`, `llm_v1_op_mask`, `dtype_mask`) and issue `OP_ADMIN_QUERY_OP_CAPS` (`0x0D`, or `OP_ADMIN_QUERY_OP_SUPPORT` `0x0C` for lightweight probes) for every `(opcode, dtype_tuple, flags)` combination in the model graph so unsupported ops, axis limits, layout/alignment restrictions, or missing feature flags are detected and cost-modeled **before** `OP_GRAPH_COMPILE`.

#### 7.4.3 Graph-Partitioning Cost Model (`Q6.1`)
For `N_fb` host-CPU fallback cuts per decode step derived from real model graphs with **asymmetric** D2H (`B_d2h`) and H2D (`B_h2d`) transfer volumes (including paged KV-cache traffic for offloaded `OP_SDPA` and weight D2H traffic whenever `weights_replicated_on_host == false`) and subtracted offloaded device weight-streaming compute `T_dev_saved = T_dev_wt * offloaded_wt_frac`, effective step latency is:
`T_step = (T_dev_wt - T_dev_saved) + T_dev_fixed + T_host_overhead + (B_d2h + B_h2d) / BW_eff + N_sync * T_sync_barrier + sum_k(T_cpu_op_k) + N_fb * T_frag`
where `N_sync = N_fb` when the single final op (e.g., `lm_head`) executes on host without returning to device, else `N_fb + 1`, `offloaded_wt_frac = offloaded_weight_bytes / total_active_weight_bytes` (so zero-weight ops do not spuriously subtract device weight-streaming time), `BW_eff` is effective end-to-end link payload bandwidth, `T_sync_barrier` is host-device round-trip synchronization latency, `T_cpu_op_k` combines single-threaded measured host CPU operator latency (scaled by actual FLOP/element count) with offloaded DRAM streaming, and `T_frag` is subgraph relaunch fragmentation overhead. See **Sim 2** (`sims/sim_fabric.py`) and `conformance/fallback_model.py` for Monte Carlo uncertainty propagation across multiple decoupled host CPU and accelerator profiles.

---

## 8. Status Codes, Async Events, FLR & USB4 Surprise-Removal

### 8.1 Status Code Table (`SCT` + `SC`)

| `SCT` | `SC` | Name | Meaning |
| :---: | :---: | :--- | :--- |
| `0x0` | `0x00` | `STATUS_SUCCESS` | Command completed normally. |
| `0x0` | `0x01` | `STATUS_INVALID_OPCODE` | Unknown opcode (`DNR=1`). |
| `0x0` | `0x02` | `STATUS_INVALID_FIELD` | Bad alignment, bad queue ID, or reserved bits non-zero (`DNR=1`). |
| `0x0` | `0x04` | `STATUS_DATA_XFER_ERR` | PCIe/DMA or SGL read error. |
| `0x0` | `0x07` | `STATUS_ABORTED` | Command cancelled by `OP_ADMIN_ABORT`, queue delete, or FLR. |
| `0x1` | `0x01` | `STATUS_UNSUPPORTED_OP` | Graph node unsupported by NPU (`cqe.result = node_idx`). |
| `0x1` | `0x02` | `STATUS_OUT_OF_MEMORY` | Device RAM exhausted (`OP_MEM_ALLOC`). |
| `0x1` | `0x03` | `STATUS_HANDLE_BUSY` | `OP_MEM_FREE` / `OP_GRAPH_DESTROY` while refcount > 0. |
| `0x1` | `0x04` | `STATUS_BOUNDS_VIOLATION` | Offset + length exceeds allocation bounds (`DNR=1`). |
| `0x1` | `0x05` | `STATUS_INVALID_CTX` | Unknown `ctx_id` or cross-context handle access (`DNR=1`). |
| `0x1` | `0x06` | `STATUS_CRC_MISMATCH` | Graph DAG CRC32C check failed. |
| `0x1` | `0x07` | `STATUS_GRAPH_INVALID` | Malformed/cyclic DAG, bad `total_bytes`, invalid dims/strides, or duplicate `tensor_id` (`DNR=1`). |
| `0x1` | `0x08` | `STATUS_INVALID_HANDLE` | Stale, freed, zero, or prior-`DEV_GEN` `buffer_handle`/`graph_handle` (`DNR=1`). |
| `0x1` | `0x09` | `STATUS_SGL_INVALID` | Cyclic SGL, depth `> 16`, `> 1024` descriptors, or `desc.length == 0` (`DNR=1`). |
| `0x2` | `0x01` | `STATUS_NPU_FAULT` | Internal NPU hang/watchdog or ECC uncorrectable error (`CSTS.CFS` may assert). |
| `0x2` | `0x02` | `STATUS_AUX_PWR_FAULT` | Missing/under-voltage auxiliary/external power rail (`THROT_STAT.AUX_PWR_FAULT=1`). |

### 8.2 Async Event Payload (`OP_ADMIN_ASYNC_EVENT_REQ` `cqe.result`)
- `[7:0] event_type`: `1=THERMAL_THROTTLE`, `2=ECC_UE`, `3=AUX_PWR_FAULT`, `4=NPU_FAULT`, `5=LINK_DEGRADED`, `6=PROFILE_CHANGED`.
- `[15:8] severity`: `0=INFO`, `1=WARN`, `2=CRITICAL`.
- `[63:16] event_info`: Temperature / ECC address / Link speed detail.

### 8.3 DMA Safety During Reset, FLR & Surprise Removal (`Q0.4`)

#### 8.3.1 DMA Quiescence Prerequisite
The host driver **MUST NOT** call `dma_unmap_*()`, `dma_free_coherent()`, or `unpin_user_pages()` while the device can still issue PCIe Memory Reads/Writes to those host addresses. Fixed elapsed wall-clock delays (such as a `50 ms` wait) **NEVER** independently establish DMA quiescence. Host-page reclamation is permitted **only after** one of the following quiescence conditions holds:
1. Normal command completion (CQE observed + `dma_rmb()` acquire barrier),
2. Confirmed device reset (`CSTS.RDY == 0` via MMIO read-back, AND `PCI_COMMAND.BME == 0` with `PCI_EXP_DEVSTA_TRPND == 0`), **or**
3. Active hardware IOMMU isolation where Linux DMA API teardown (`dma_unmap_sgtable()` / `dma_unmap_single()` / `dma_free_coherent()`) revokes IOVAs and synchronously invalidates the IOTLB and PCIe ATS translation caches before returning.

#### 8.3.2 Hardware IOMMU Mandate for Hot-Plug / Tunneled PCIe
- **Mandatory IOMMU Isolation:** Hot-pluggable or tunneled UNCP deployments (`VSEC.TUNNELED_PCIE`, `CSTS.LINK_TUNNELED == 1`, or PCIe surprise-hotplug slots) **MUST** bind **only** behind a hardware IOMMU (`VT-d`, `AMD-Vi`, or `ARM SMMU`) providing an isolated per-device IOVA domain. If a hot-pluggable device probes on a host without an active hardware IOMMU (and without a separately validated platform hardware containment mechanism such as verified Downstream Port Containment), `probe()` **MUST** reject binding (`-EPERM` / `-ENODEV`).
- **Linux DMA Subsystem Ownership:** Where the Linux DMA/IOMMU subsystem owns device IOVA mappings, the driver **MUST** use standard DMA API unmap/free calls rather than bypassing the DMA layer with raw `iommu_unmap()`. Synchronous IOTLB and ATS invalidation are enforced by the DMA/IOMMU layer before `unpin_user_pages()`.
- **Non-Hotplug Non-IOMMU Quarantine:** For non-hotplug internal PCIe slots booted without an IOMMU (`iommu=off`), if a hung device fails to acknowledge `CC.EN=0` or FLR and `PCI_EXP_DEVSTA_TRPND == 0` cannot be confirmed, pinned host pages **MUST** be quarantined (leaked safely) rather than returned to the OS page allocator.

#### 8.3.3 Normative Host Removal & Unresponsive-Device Sequence
Upon `CC.EN` shutdown timeout (`CAP.TO * 500 ms`), FLR failure, PCIe AER `Surprise Down`, or MMIO `0xFFFFFFFF` read, the host driver **MUST** execute this exact sequence:
1. Atomically transition device state to `UNCP_DEV_DEAD` and reject all new user submissions immediately with `-ENODEV`.
2. **Prevent New DMA & Quiesce Races:** Clear `PCI_COMMAND.BME = 0` via `pci_clear_master()` (blocking new outbound DMA requests), cancel all deferred work/timers (`cancel_work_sync()`, `del_timer_sync()`), and drain all IRQ handlers (`synchronize_irq()` / `free_irq()`).
3. **Contain Previously Issued Transactions:** Attempt graceful/abrupt `CC.SHN` or FLR (`PCI_EXP_DEVSTA_TRPND == 0`). If the device cannot acknowledge (`0xFFFFFFFF` or timeout), rely on hardware IOMMU DMA-API unmap + synchronous IOTLB/ATS invalidation (§8.3.2) or quarantine (§8.3.2 non-IOMMU internal slot).
4. Unmap DMA SGLs (`dma_unmap_sgtable()`), unpin user pages (`unpin_user_pages()`), and free `ASQ`/`ACQ`/`SQ`/`CQ` rings (`dma_free_coherent()`).
5. Wake and fail all pending user-space fences/waiters with `-ENODEV` (no task may remain blocked in `D`-state).
6. Detach the `/dev/accel/accelX` instance cleanly.

- **Physical Validation Boundary:** QEMU virtual PCIe verification validates software state-machine ordering only and does **NOT** establish physical PCIe TLP drain timing, ATS invalidation latency, DPC containment, or USB4 PHY surprise-removal safety; physical hardware qualification remains mandatory in Gates 4–5.

#### 8.3.4 Outstanding PCIe Transactions, Controller Reset & FLR Interaction
- **Controller Enable (`0 -> 1`):** Host writes `AQA`, `ASQ`, `ACQ`, zeroes all `CQ` memory (`expected_phase = 1`), then sets `CC.EN = 1` (`IOSQES=6`, `IOCQES=4`). Device asserts `CSTS.RDY = 1` within `CAP.TO * 500 ms`.
- **Normal / Abrupt Shutdown & Controller Reset (`CC.EN: 1 -> 0`):** Device **MUST** halt all outbound PCIe DMA/MSI-X TLP generation and wait for internal fabric drain **before** setting `CSTS.SHST = 10b` or `CSTS.RDY = 0`. Host **MUST** poll `CSTS.RDY == 0` (via MMIO read-back) before unmapping or freeing rings.
- **PCIe Function-Level Reset (FLR):** Host **SHOULD** clear `BME = 0` and poll `Device Status.Transactions Pending == 0` before initiating FLR, then wait `>= 100 ms` (up to `1 s` if `Transactions Pending` remains set). Device **MUST** abort all accelerator kernels, halt DMA within `100 ms`, increment `DEV_GEN`, reclaim all `ctx_id`/`buffer_handle`/`graph_handle` state, reset BAR0 queues (`CSTS.RDY = 0`), and preserve main device power rail (e.g., S0 / slot power). Host buffers targeted by aborted D2H DMAs have undefined contents and **MUST** be discarded by the host.

#### 8.3.5 Protection Against Stale Completions & Cross-Generation Handle Reuse
1. **Ring Re-Zeroing:** On any reset/re-initialization, the host **MUST** wait for `CSTS.RDY == 0` and `synchronize_irq()`, re-zero all `SQ`/`CQ` host memory, and reset `expected_phase = 1` **before** setting `CC.EN = 1`.
2. **No Post-Reset CQE Writes:** The device **MUST NOT** emit any CQE write or MSI-X TLP for an epoch `g` after asserting `CSTS.RDY = 0`, completing FLR, or observing `DL_Down`.
3. **Epoch Validation:** Every `ctx_id`, `buffer_handle`, and `graph_handle` is invalidated on `DEV_GEN` increment; any attempt to use a pre-reset handle fails with `STATUS_INVALID_HANDLE` (`0x0108`) or `STATUS_INVALID_CTX` (`0x0105`).

#### 8.3.6 Host-Side Guarantees vs. Device-Side Responsibilities

| Responsibility Domain | Guaranteed Behavior |
| :--- | :--- |
| **Host Driver (`drivers/accel/uncp`)** | Enforces `DEAD -> BME=0 + cancel_work/sync_irq -> DMA-API unmap + synchronous IOTLB/ATS invalidation (or quarantine) -> unpin pages -> fail waiters (-ENODEV)` even if the device is physically unplugged or completely hung. |
| **Device Controller** | On `DL_Down` / tunneled-link drop / FLR / `CC.EN=0`: halts DMA (`<= 50 ms` hot-plug / `<= 100 ms` FLR), aborts active kernels, scrubs/reclaims all contexts & handles, increments `DEV_GEN`, sets `CSTS.SURPRISE_RST = 1` (hot-plug), and preserves clean replug without cycling main system power. |

---

## 9. Independent Conformance Architecture & Gate 2B Verification (`P1.4`)

### 9.1 Four Logically Independent Components
Gate 2B implementation **MUST** maintain four strictly decoupled components so a bug shared by the reference emulator and host stack is detected by independent specification-derived tests:
1. **Normative Specification (`uncp-v0.3.md`):** Sole source of truth for wire layouts, ordering, arithmetic bounds, and opcode semantics.
2. **Reference Device Implementation (QEMU PCIe Class `0x12`):** Independently implements the device side of `uncp-v0.3.md`.
3. **Host Driver & Runtime (`driver/linux/uncp_accel.c` + `runtime/libuncp.c`):** Independently implements the host side of `uncp-v0.3.md` without reading emulator internals.
4. **Specification-Derived Conformance Suite (`conformance/`):** Independently constructed from `uncp-v0.3.md` using golden binary fixtures and independent **FP64/NumPy/SciPy numerical oracles** — **never** generated by capturing outputs from the QEMU emulator (**Zero Circular Validation**).

### 9.2 Mandatory 16-Category Conformance Test Matrix

| # | Category | Required Conformance Verification |
| :---: | :--- | :--- |
| **1** | **Golden Binary Fixtures** | Byte-for-byte fixtures with exact expected offsets for all 15 C structs (`uncp_vsec` through `uncp_op_cap_desc`, `uncp_seq_exec_desc`, and `uncp_rope_scale_params`). |
| **2** | **Endianness & Alignment** | Little-endian wire encoding and zero hidden padding verified via `_Static_assert` and cross-endian/unaligned tests. |
| **3** | **Reserved-Bit Handling** | Non-zero reserved fields in `CC`, `SQE`, `SGL`, `GRAPH`, and `KV` descriptors rejected (`STATUS_INVALID_FIELD`, `DNR=1`). |
| **4** | **Queue Wraparound & Exhaustion** | Submit `> 2 * depth` ops (`OP_NOP`), full-ring `(tail + 1) % D == head` backpressure, and Phase Tag `1 -> 0 -> 1` wrap. |
| **5** | **Concurrent Contexts & Scrubbing** | Multiple active `ctx_id`s issuing overlapping allocations/execs; verify zero-scrubbing before cross-context memory reuse. |
| **6** | **Interrupt Races & Lost IRQs** | Coalesced MSI-X, masked `INTMS`/`INTMC` INTx fallback, and `OP_ADMIN_ASYNC_EVENT_REQ` race stress. |
| **7** | **Malformed Descriptors** | Bad `magic`, bad `CRC32C`, cyclic DAG, duplicate `tensor_id`, `rank > 4`, invalid `num_inputs`/`num_outputs` rejected cleanly. |
| **8** | **Integer Overflow Boundaries** | `UINT64_MAX` wrap-around probes on `offset + length`, `total_bytes`, tensor `strides`, `OP_MEM_ALLOC` align, and KV tables. |
| **9** | **Cyclic & Deep SGL Chains** | Cyclic `SGL_SEGMENT` loops, depth `> 16`, total descs `> 1024`, `length == 0`, and length mismatch (`STATUS_SGL_INVALID` / `DATA_XFER_ERR`). |
| **10** | **Cross-Context & Stale Handles** | Access with freed, zero, foreign-`ctx_id`, or prior-`DEV_GEN` handles rejected (`STATUS_INVALID_HANDLE` / `STATUS_INVALID_CTX`). |
| **11** | **Independent Numerical Oracles** | All 15 `UNCP_LLM_V1` opcodes (`0x20–0x2E`) + `FP32`/`FP16`/`BF16`/`FP8`/`MXFP4`/`GGUF_*` checked against standalone FP64 reference within §6.3.2 tolerances (`tests/test_q7_full_conformance.py`, `tests/test_q3_semantics_and_quant.py`). |
| **12** | **Dynamic Graph & Paged KV-Cache** | Repeated `OP_GRAPH_EXEC` across growing `seq_pos`/`seq_len`/`batch_size` and MLA/GQA `PAGED_KV` blocks without recompilation (`tests/test_q7_full_conformance.py`, `tests/test_q4_dynamic_graphs.py`). |
| **13** | **Reset / FLR During Active DMA** | Trigger `CC.EN=0`, `NSSR`, and PCIe FLR mid-operation; verify quiescence, `DEV_GEN++`, zero leaked pages, and discarded D2H buffers (`tests/test_q7_full_conformance.py`, `tests/test_q4_dynamic_graphs.py`). |
| **14** | **Device Surprise Removal** | Verify zero post-`DL_Down` CQEs/IRQs, `CSTS.SURPRISE_RST == 1`, and `uncp_accel.c` `uncp_pci_remove` teardown ordering (`dead -> pci_clear_master -> cancel_work_sync -> free_irq -> dma_free_coherent`); physical PCIe/IOMMU/ATS/DPC validation remains Gates 4–5. |
| **15** | **Resource Leak Detection** | `1,000`-cycle `CREATE_CTX -> MEM_ALLOC -> GRAPH_COMPILE -> EXEC -> DESTROY` + unfreed-handle `DESTROY_CTX` + pre-FLR zero-leak assertions (`tests/test_q7_full_conformance.py`). |
| **16** | **Recovery & Re-Enumeration** | Verify `CSTS.SURPRISE_RST == 1 -> CC.EN 0->1` clears it, `DEV_GEN` monotonic advance, post-reset `OP_GRAPH_EXEC`, 320-case live fuzzer, and 10/10 kill-site-verified mutant campaign (`conformance/mutation_suite.py`). |

### 9.3 Property-Based Testing & Descriptor Fuzzing
The conformance suite includes deterministic structure-aware descriptor fuzzing (`conformance/harness.py:run_descriptor_fuzz_conformance`, `>= 250` harness / `320` live C11 cases) covering SQE reserved flags/invalid opcodes, single-descriptor malformed SGLs, bad `uncp_graph_hdr` magic values, and `OP_GRAPH_EXEC` invalid-handle rejections (with targeted chained-SGL, DAG cycle/CRC/rank, runtime-binding, and `uncp_kv_page_table_hdr` negative tests in `tests/test_q4_dynamic_graphs.py` and `tests/test_q7_full_conformance.py`). Continuous coverage-guided fuzzing (`libFuzzer` / Atheris) and `Hypothesis` generators over chained SGLs, DAG edges, bindings, and KV tables remain recommended expansions for vendor RTL/silicon qualification.

---

## Appendix A (Informative): MNCP Gen-1 EVT Reference Profile

This appendix is **informative (non-normative)** and records how the Gate 1 Locked MNCP Gen-1 EVT hardware ([prd-prototype.md](prd-prototype.md)) populates UNCP v0.3 capabilities:

- **Controller & Bridge:** Discrete FPGA Bridge (`bridge_caps.DISCRETE_BRIDGE | PROFILE_LOAD_SUPPORTED | INTERNAL_FABRIC_PCIE | EXTERNAL_HOST_TRANSPORT`, `bridge_sram_bytes >= 8 MB`) over Internal PCIe Gen5 x16 (`INT_GEN=5`, `INT_WIDTH=16`).
- **Host Transports:** Primary CopprLink PCIe Gen5 x16 (`NATIVE_PCIE`) + Secondary USB4 (`TUNNELED_PCIE | SURPRISE_REMOVAL_SAFE`).
- **Memory & Cooling:** `mem_type = 1` (`DDR5_RDIMM`), `mem_channels = 12`, `mem_bus_width_bits = 768`, `mem_peak_bw_mbs = 614400`, `cooling_type = 4` (`AIO_DUCTED`), `pwr_caps_flags = AUX_PWR_REQUIRED | AUX_PWR_MONITORED` (mandatory Aux PCIe 8-pin `24 A` feed).

# Universal Neural Compute Protocol (UNCP) — Frozen Binary Wire Specification v0.2

**Status:** Gate 2A Frozen Wire Specification (Target for QEMU, Linux `drivers/accel/uncp`, `libuncp`, and Gate 4 Bridge RTL)
**Traceability:** [prd-prototype.md](prd-prototype.md) | [architecture-v0.1.md](architecture-v0.1.md) | [prototype-roadmap.md](prototype-roadmap.md)

All wire structures are **little-endian**, naturally aligned, and explicitly padded so C compilers and FPGA/RTL decoders agree on every byte offset without compiler-specific packing attributes.

---

## 1. Scope, Versioning & Changes from v0.1

UNCP v0.2 freezes the PCIe host-to-peripheral wire contract for the **Gate 1 Locked EVT Rev 1 Hardware**:
- **Local Memory:** `12ch-DDR5-RDIMM` (`768-bit`, `614.4 GB/s` peak, `256 GB–1,536 GB`, ECC-capable).
- **Host Interconnects (Dual v1):** Primary **PCI-SIG CopprLink PCIe Gen5 x16** + Secondary **USB4 (40G/80G PCIe tunneling)** with hot-unplug / surprise-removal semantics.
- **Bridge Controller:** Discrete FPGA (`>= 8 MB` Bridge SRAM for pipelined async ring buffering above the `5.8 MB` USB4-40G-TB4 watermark) over **Internal PCIe Gen5 x16** to the Partner NPU.
- **Power Telemetry:** Exposes `Aux PCIe 8-pin` (`24 A`) memory power-feed presence/fault status required for DDR5 baseboards.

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
Located in PCIe Extended Configuration Space (`0x100..0xFFF`). Drivers **must** verify `magic == 0x50434E55` (`"UNCP"`) and `(spec_version >> 8) == 0x000002` before binding.

| Offset | Size | Field | Value / Description |
| :--- | :---: | :--- | :--- |
| `0x00` | 2B | `pcie_ext_cap_id` | `0x000B` (PCI-SIG VSEC) |
| `0x02` | 2B | `cap_ver_next` | `[3:0]` Cap Version (`0x1`), `[15:4]` Next Capability Offset |
| `0x04` | 4B | `vsec_hdr` | `[15:0] vsec_id = 0x554E`, `[19:16] vsec_rev = 0x2`, `[31:20] vsec_len = 0x018` |
| `0x08` | 4B | `magic` | `0x50434E55` (`"UNCP"` in ASCII little-endian) |
| `0x0C` | 4B | `spec_version` | `0x00000200` (Major `0`, Minor `2`, Patch `0`) |
| `0x10` | 4B | `bar_map` | `[2:0]` Control/Doorbell BAR index (`0` = BAR0), `[31:3]` Reserved (`0`) |
| `0x14` | 4B | `transport_caps` | Bit 0: CopprLink capable; Bit 1: USB4-tunneled capable; Bit 2: Surprise-removal safe; Bit 3: FLR supported; `[31:4]` Reserved (`0`) |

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
| `0x0008` | 4B | `VS` | RO | `0x00000200` | UNCP version (`0.2.0`) |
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
| `0x0044` | 4B | `THERM` | RO | HW | Live temperatures (`[7:0] NPU`, `[15:8] Mem`, `[23:16] VRM`, `[31:24] Bridge` in °C; `0xFF` = sensor fault) |
| `0x0048` | 4B | `PWR_NOW` | RO | HW | Live total board power in mW (`uint32_t`) |
| `0x004C` | 4B | `PWR_CAP` | RO | HW | Active NPU TDP limit in mW (`uint32_t`) |
| `0x0050` | 4B | `THROT_STAT` | RO | `0` | Throttle flags, `AUX_PWR_FAULT`, and primary fan RPM |
| `0x0054` | 4B | `FAULT_CODE` | RO | `0` | Latched fatal error code (valid when `CSTS.CFS == 1`) |
| `0x1000+` | 4B × 2N | `DOORBELL` | WO | `0` | Queue Tail/Head doorbells |

### 3.1 Key Register Bitfields

- **`CAP` (`0x0000`, 8B RO):**
  - `[15:0] MQES`: Maximum Queue Entries Supported (`0`-based; e.g., `4095` = `4096` entries).
  - `[16] CQR`: Contiguous Queues Required (`1` = physically contiguous queues required).
  - `[23:17] RSVD`
  - `[31:24] TO`: Timeout in `500 ms` units for `CC.EN` -> `CSTS.RDY` transition (e.g., `20` = `10 s`).
  - `[35:32] DSTRD`: Doorbell stride (`0` = 4-byte stride).
  - `[36] FLRS`: Function-Level Reset supported (`1`).
  - `[37] SRMS`: USB4 Surprise-Removal safe (`1`).
  - `[39:38] RSVD`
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
  - `[31:24] RSVD`

- **`CSTS` (`0x001C`, 4B RO):**
  - `[0] RDY`: Ready (`1` when `CC.EN == 1` and queues are operational; `0` after `CC.EN = 0`).
  - `[1] CFS`: Controller Fatal Status (`1` on unrecoverable fault; inspect `FAULT_CODE`).
  - `[3:2] SHST`: Shutdown Status (`00b` = Normal, `01b` = In Progress, `10b` = Complete).
  - `[4] NPU_RDY`: `1` when internal PCIe Gen5 x16 link to NPU is trained and NPU boot/profile succeeded.
  - `[5] LINK_USB4`: `1` when host connection is active over tunneled USB4; `0` when native PCIe/CopprLink.
  - `[6] SURPRISE_RST`: `1` if the Bridge recovered from a prior USB4 surprise removal without AC power cycle (cleared by `CC.EN 0 -> 1`).
  - `[31:7] RSVD`

- **`AQA` (`0x0024`, 4B RW):**
  - `[11:0] ASQS`: Admin SQ size (`0`-based, min `1` = 2 entries, max `4095`).
  - `[15:12] RSVD`
  - `[27:16] ACQS`: Admin CQ size (`0`-based, min `1` = 2 entries, max `4095`).
  - `[31:28] RSVD`

- **`LINK_STAT` (`0x0038`, 8B RO):**
  - `[3:0] HOST_GEN`: Host PCIe generation (`5` = Gen5, `4` = Gen4, `3` = Gen3).
  - `[9:4] HOST_WIDTH`: Host active lanes (`16`, `8`, `4`).
  - `[10] HOST_IS_TUNNELED`: `1` = USB4 PCIe tunnel, `0` = native CopprLink/PCIe.
  - `[14:11] INT_GEN`: Internal Bridge↔NPU PCIe generation (`5` = Gen5).
  - `[20:15] INT_WIDTH`: Internal Bridge↔NPU lanes (`16`).
  - `[21] INT_UP`: `1` = Internal link in `L0`.
  - `[31:22] RSVD`
  - `[63:32] BRIDGE_SRAM_FREE_4K`: Free Bridge queue/descriptor SRAM in 4 KB pages.

- **`NPU_STAT` (`0x0040`, 4B RO):**
  - `[0] PRESENT`: `1` = Compute Module seated.
  - `[1] EEPROM_OK`: `1` = I2C ID EEPROM checksum valid.
  - `[2] PROFILE_OK`: `1` = Active Translation Profile loaded.
  - `[3] ECC_ACTIVE`: `1` = DDR5 RDIMM ECC enabled.
  - `[15:4] RSVD`
  - `[31:16] PROFILE_ID`: Active Translation Profile ID.

- **`THROT_STAT` (`0x0050`, 4B RO):**
  - `[0] NPU_THERM_THROT`, `[1] MEM_THERM_THROT`, `[2] VRM_THERM_THROT`, `[3] PWR_CAP_THROT`.
  - `[4] AUX_PWR_FAULT`: `1` = Mandatory Aux PCIe 8-pin (`24 A`) memory feed missing or under-voltage.
  - `[5] FAN_FAULT`: `1` = Ducted DIMM fan or AIO pump tach fault.
  - `[15:6] RSVD`
  - `[31:16] PRIMARY_FAN_RPM`: Primary fan/pump RPM.

- **`DOORBELL` (`0x1000+`, 4B WO):**
  - Queue `y` (`0` = Admin, `1..N` = I/O):
    - `SQ[y]` Tail Doorbell offset = `0x1000 + (2 * y) * (4 << CAP.DSTRD)`
    - `CQ[y]` Head Doorbell offset = `0x1000 + (2 * y + 1) * (4 << CAP.DSTRD)`
  - Reading a doorbell returns undefined values (`0` recommended).

---

## 4. Queue Mechanics, 64B SQE, 16B CQE & 16B SGL

### 4.1 Ring Mechanics
- Queue depth `D` must be `2 <= D <= CAP.MQES + 1`. Host-allocated queues are physically contiguous (`CAP.CQR = 1`) and 4 KB aligned.
- **Fullness / Emptiness:** A queue is empty when `head == tail` and full when `(tail + 1) % D == head` (maximum `D - 1` in-flight entries).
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
- **SGL Safety & Termination Rules:** `length == 0` on any SGL descriptor, `SGL_SEGMENT` chain depth `> 16`, or total descriptors `> 1024` fails immediately with `STATUS_INVALID_FIELD` (`DNR=1`). Parsing terminates when `accumulated_bytes == sqe.length` or `SGL_LAST_DESC` (`type_sub & 0x08`) is reached; if `accumulated_bytes != sqe.length` at termination, the command fails with `STATUS_DATA_XFER_ERR` (`DNR=1`).

### 4.5 `buffer_handle` Lifecycle & Memory Safety
1. **Creation:** `OP_MEM_ALLOC` returns an opaque, non-zero 64-bit `buffer_handle` in `cqe.result` scoped to `sqe.ctx_id`. Handle `0` is permanently invalid.
2. **Alignment & Bounds:** Device allocations are rounded up to `mem_min_alloc_align` (`4096` bytes minimum). Every DMA/compute access checks `(offset + length) <= allocated_size`; out-of-bounds accesses fail with `STATUS_BOUNDS_VIOLATION` (`0x0104`).
3. **Reference Counting:** In-flight SQEs and compiled `graph_handle`s increment the target `buffer_handle` refcount. `OP_MEM_FREE` while `refcount > 0` fails with `STATUS_HANDLE_BUSY` (`0x0103`).
4. **Reclamation:** `OP_ADMIN_DESTROY_CTX` aborts pending work for `ctx_id`, destroys its compiled graphs, and frees all remaining `buffer_handle`s. Controller Reset (`CC.EN = 0`), PCIe FLR, and USB4 surprise removal reclaim **all** contexts and handles.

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

- **`mem_type` enum:** `1 = UNCP_MEM_DDR5_RDIMM` (EVT Rev 1 locked), `2 = UNCP_MEM_MRDIMM`, `3 = UNCP_MEM_SOCAMM2_LP5X`.
- **`dtype_mask` bits:** `0:FP32`, `1:BF16`, `2:FP16`, `3:FP8_E4M3`, `4:FP8_E5M2`, `5:INT8`, `6:INT4`, `7:MXFP4`, `8:GGUF_Q4_K`, `9:GGUF_Q8_0`, `10:GGUF_Q6_K`, `11:GGUF_Q5_K`.
- **`op_profile_mask` bits:** `0:UNCP_LLM_V1`, `1:TOSA_V1`, `2:STABLEHLO_SUBSET`.
- **`pwr_caps_flags` bits:** `0:AUX_PCIE8_REQUIRED`, `1:AUX_PCIE8_PRESENT`, `2:EPS_DUAL_PRESENT`, `3:POWER_LIMIT_MUTABLE`.
- **`cooling_type` enum:** `0=UNKNOWN`, `1=AIR_OPEN`, `2=AIR_DUCTED`, `3=AIO_ONLY`, `4=AIO_DUCTED` (EVT Rev 1 baseline).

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
| `0x06` | `OP_ADMIN_DESTROY_CTX` | `cdw10=ctx_id`. Destroys graphs and frees all `buffer_handle`s owned by `ctx_id`. |
| `0x07` | `OP_ADMIN_ASYNC_EVENT_REQ` | Posted continuously by driver (up to 4 outstanding); completes only when async event occurs (`cqe.result` carries event payload). |
| `0x08` | `OP_ADMIN_PROFILE_LOAD` | `src_handle`: signed Translation Profile image IOVA/SGL; `length`: byte size; `cdw10`: profile ID. |
| `0x09` | `OP_ADMIN_SET_POWER_LIMIT` | `cdw10`: target TDP in mW (clamped to `[min_tdp_mw, max_tdp_mw]`); returns applied mW in `cqe.result`. |
| `0x0A` | `OP_ADMIN_GET_LOG_PAGE` | `dst_handle`: host IOVA/SGL; `length`: bytes; `cdw10`: log page ID (`1`=Error Log, `2`=Thermal/Power History). |
| `0x0B` | `OP_ADMIN_ABORT` | `cdw10=[31:16] target_cid, [15:0] target_sqid`. |

### 6.2 Memory & DMA Commands (`I/O Queues`)

| Opcode | Name | Key Inputs & `cqe.result` |
| :---: | :--- | :--- |
| `0x10` | `OP_MEM_ALLOC` | `length`: requested bytes; `cdw10`: alignment (`0`=default 4 KB); `cdw11`: flags (`[0] ZERO_INIT`, `[1] PIN_SRAM`); returns `buffer_handle` in `cqe.result`. |
| `0x11` | `OP_MEM_FREE` | `dst_handle`: `buffer_handle`. Fails with `STATUS_HANDLE_BUSY` if refcount > 0. |
| `0x12` | `OP_DMA_H2D` | `dst_handle`: device `buffer_handle`; `src_handle`: host SGL/IOVA (`flags.SRC_IS_SGL`); `param_addr`: device byte offset; `length`: bytes. |
| `0x13` | `OP_DMA_D2H` | `dst_handle`: host SGL/IOVA (`flags.DST_IS_SGL`); `src_handle`: device `buffer_handle`; `param_addr`: device byte offset; `length`: bytes. |
| `0x14` | `OP_MEM_COPY_D2D` | `dst_handle`/`src_handle`: device handles; `cdw10..11`: 64-bit `dst_offset`; `cdw12..13`: 64-bit `src_offset`; `length`: bytes. |
| `0x15` | `OP_MEM_FILL` | `dst_handle`: device handle; `param_addr`: byte offset; `length`: bytes; `cdw10`: 32-bit fill pattern. |

### 6.3 `UNCP_LLM_V1` Direct Primitives (`0x20–0x2B`)

Valid both as standalone I/O SQEs (with `dst_handle` = output, `src_handle` = primary input, `param_addr` = auxiliary input/weight handle or inline descriptor pointer) and as `opcode` inside `struct uncp_graph_node`:

- `0x20` `OP_GEMM`: `cdw10=[M, N]` (`16b/16b`), `cdw11=[K, flags]`, `cdw12=[src_dtype, dst_dtype, wt_dtype, accum_dtype]`, `cdw13=scale_bits`.
- `0x21` `OP_GEMV`: Vector-matrix decode specialization (`M=1`, same `cdw` packing as `OP_GEMM`).
- `0x22` `OP_RMS_NORM`: `cdw10=rows`, `cdw11=hidden_dim`, `cdw12=eps_fp32_bits`, `cdw13=dtype`.
- `0x23` `OP_LAYER_NORM`: `cdw10=rows`, `cdw11=hidden_dim`, `cdw12=eps_fp32_bits`, `cdw13=dtype`.
- `0x24` `OP_ROPE`: `cdw10=seq_len`, `cdw11=num_heads`, `cdw12=head_dim`, `cdw13=theta_fp32_bits`, `cdw14=pos_offset`, `cdw15=flags` (`[0] NEOX_STYLE`).
- `0x25` `OP_SDPA`: Paged KV-cache attention (`cdw10=num_q_heads`, `cdw11=num_kv_heads`, `cdw12=head_dim`, `cdw13=scale_fp32_bits`, `cdw14=kv_len`, `cdw15=flags` (`[0] CAUSAL`, `[1] PAGED_KV`)).
- `0x26` `OP_ACT`: `cdw10=elem_count`, `cdw11=act_type` (`0=SiLU`, `1=GELU`, `2=ReLU`, `3=SwiGLU_Gated`), `cdw12=dtype`.
- `0x27` `OP_SOFTMAX`: `cdw10=rows`, `cdw11=cols`, `cdw12=dtype`.
- `0x28` `OP_EMBED_LOOKUP`: `cdw10=num_tokens`, `cdw11=hidden_dim`, `cdw12=vocab_size`, `cdw13=dtype`.
- `0x29` `OP_ELEMWISE`: `cdw10=elem_count`, `cdw11=subop` (`0=ADD`, `1=SUB`, `2=MUL`, `3=SCALE`), `cdw12=dtype`, `cdw13=scalar_fp32_bits`.
- `0x2A` `OP_MOE_ROUTE`: `cdw10=num_tokens`, `cdw11=num_experts`, `cdw12=top_k`, `cdw13=flags` (`[0] RENORM_WEIGHTS`).
- `0x2B` `OP_QUANT_CAST`: `cdw10=elem_count`, `cdw11=src_dtype`, `cdw12=dst_dtype`.

### 6.4 Graph & Synchronization Commands (`0x30–0x34`)

| Opcode | Name | Key Inputs & `cqe.result` |
| :---: | :--- | :--- |
| `0x30` | `OP_GRAPH_COMPILE` | `src_handle`: host IOVA/SGL of serialized DAG; `length`: DAG byte length; returns `graph_handle` in `cqe.result` (or `STATUS_UNSUPPORTED_OP` with offending `node_idx` in `cqe.result`). |
| `0x31` | `OP_GRAPH_EXEC` | `dst_handle`: `graph_handle`; `param_addr`: host IOVA/SGL of `uncp_graph_exec_args`; `length`: args byte size. |
| `0x32` | `OP_GRAPH_DESTROY` | `dst_handle`: `graph_handle`. |
| `0x33` | `OP_FENCE` | Cross-queue barrier: `cdw10=target_sqid` (`0xFFFF` = all SQs in `ctx_id`), `cdw11=fence_seq`. |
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
    uint8_t  flags;       /* Bit 0: DYNAMIC_BINDING_ALLOWED */
    uint64_t buf_handle;  /* 0 if bound dynamically at OP_GRAPH_EXEC */
    uint64_t byte_offset;
    uint64_t byte_size;
    uint32_t dims[4];
    uint32_t strides[4];
};
_Static_assert(sizeof(struct uncp_tensor_desc) == 64, "uncp_tensor_desc must be 64 bytes");

struct uncp_graph_node {
    uint8_t  opcode;      /* UNCP_LLM_V1 opcode (0x20..0x2B) */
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
Buffer layout: `[uncp_graph_exec_args_hdr (32B)]` followed by `num_bindings * uncp_binding_entry (24B)`.

```c
struct uncp_graph_exec_args_hdr {
    uint32_t seq_pos;
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t num_bindings;
    uint64_t kv_page_table_handle;
    uint32_t kv_page_table_bytes;
    uint32_t flags;
};
_Static_assert(sizeof(struct uncp_graph_exec_args_hdr) == 32, "uncp_graph_exec_args_hdr must be 32 bytes");

struct uncp_binding_entry {
    uint32_t tensor_id;
    uint32_t reserved;
    uint64_t buf_handle;
    uint64_t byte_offset;
};
_Static_assert(sizeof(struct uncp_binding_entry) == 24, "uncp_binding_entry must be 24 bytes");
```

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
| `0x2` | `0x01` | `STATUS_NPU_FAULT` | Internal NPU hang/watchdog or ECC uncorrectable error (`CSTS.CFS` may assert). |
| `0x2` | `0x02` | `STATUS_AUX_PWR_FAULT` | Missing/under-voltage Aux PCIe 8-pin memory feed (`THROT_STAT.AUX_PWR_FAULT=1`). |

### 8.2 Async Event Payload (`OP_ADMIN_ASYNC_EVENT_REQ` `cqe.result`)
- `[7:0] event_type`: `1=THERMAL_THROTTLE`, `2=ECC_UE`, `3=AUX_PWR_FAULT`, `4=NPU_FAULT`, `5=LINK_DEGRADED`, `6=PROFILE_CHANGED`.
- `[15:8] severity`: `0=INFO`, `1=WARN`, `2=CRITICAL`.
- `[63:16] event_info`: Temperature / ECC address / Link speed detail.

### 8.3 Lifecycle State Machines
1. **Controller Enable (`0 -> 1`):** Host writes `AQA`, `ASQ`, `ACQ`, then sets `CC.EN = 1` (`IOSQES=6`, `IOCQES=4`). Bridge clears stale state and asserts `CSTS.RDY = 1` within `CAP.TO * 500 ms`.
2. **Normal / Abrupt Shutdown:** Host sets `CC.SHN = 01b` (or `10b`), polls `CSTS.SHST == 10b`, then sets `CC.EN = 0`.
3. **PCIe Function-Level Reset (FLR):** Bridge halts DMA within `100 ms`, aborts active NPU kernels, reclaims all `ctx_id` / `buffer_handle` / `graph_handle` state, resets BAR0 queues (`CSTS.RDY = 0`), preserves ATX `PS_ON#` S0 power rail.
4. **USB4 Hot-Unplug / Surprise Removal (Mandatory EVT v1 Behavior):**
   - **Host Driver (`drivers/accel/uncp`):** Upon PCIe AER `Surprise Down` or MMIO `0xFFFFFFFF` read, immediately marks device `DEAD`, completes all waiting user fences with `-ENODEV`, cancels timers, and unpins host DMA pages before returning `pci_driver.remove()`. Zero kernel panics or hung `D`-state tasks permitted.
   - **Bridge Controller:** On USB4 `DL_Down` / VBUS drop, asserts internal NPU abort within `<= 50 ms`, flushes DMA, reclaims all contexts and handles, sets `CSTS.SURPRISE_RST = 1`, and drops to quiet idle cooling (`PS_ON#` remains asserted or enters S5 after idle timeout) so immediate USB4 replug succeeds cleanly without cycling the ATX PSU.

---

## 9. Gate 2B Conformance & QEMU Verification Checklist

Every item below must pass against the Gate 2B **QEMU Virtual PCIe Class `0x12` UNCP Device** + `drivers/accel/uncp` + `libuncp`:
1. **PCIe Probe & VSEC:** Enumerate Class `0x120000`, parse 24B VSEC (`"UNCP"`), map BAR0, read `CAP`/`VS` (`0x00000200`), verify `INTMS`/`INTMC` isolation.
2. **Admin & I/O Ring Wrap:** Enable `CC.EN=1 -> CSTS.RDY=1`, run `OP_ADMIN_IDENTIFY` (4096B check), create SQ/CQ pair, submit `> 2 * depth` `OP_NOP`s to verify Phase Tag inversion and ring wrap-around.
3. **Chained SGL DMA & >4 GB Bounds:** Transfer multi-page host SGL (`SGL_SEGMENT` + `SGL_DATA_BLOCK`) via `OP_DMA_H2D` / `OP_DMA_D2H`; verify `STATUS_BOUNDS_VIOLATION` and `STATUS_HANDLE_BUSY` enforcement.
4. **`OP_GRAPH_COMPILE` Fallback & `OP_GRAPH_EXEC` Loop:** Inject an unsupported op at `node_idx = 3` and verify `STATUS_UNSUPPORTED_OP` returns `cqe.result == 3`; compile a valid subgraph and run a multi-step `OP_GRAPH_EXEC` token-generation loop.
5. **FLR & USB4 Surprise-Removal Stress:** Trigger FLR mid-DMA and hot-unplug the virtual PCIe device mid-`OP_GRAPH_EXEC`; verify `-ENODEV` clean completion, zero leaked pinned pages, and clean re-enumeration.

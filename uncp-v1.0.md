<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# UNCP Wire Protocol v1 (`UNCP-W1`) Architecture Specification

```text
Architecture Plan: UNCP Wire Protocol v1 (UNCP-W1) | revision: 1.18-draft
Approval: requested (Phase 1 planning review; Gate 1 = planning only, Gate 2 = implementation only, Gate 3 = results only; all findings blocking)
Normative C header: include/uncp_abi.h (legacy v0.3 header preserved on the `tainted` branch, not in this tree)
Provenance manifest: docs/uncp-abi-provenance.json
Verifier: scripts/verify_wire_provenance.py
```

> **Status and legal disclaimer:** This document specifies a redesigned Phase 1 wire protocol architecture (a ground-up rewrite, not a clean-room implementation of an existing specification) replacing the legacy UNCP v0.2/v0.3 transport (removed from this tree; preserved on the `tainted` branch) that was audited in `docs/transport-review.md` and `UNCP-NVMe.md`. No physical hardware, bridge silicon, DMA timing, or Phase 2 (`M1..M5`) implementation results exist yet. Per-symbol provenance notes, non-copying confirmations, and automated structural anti-cribbing checks are **engineering controls, not legal IP clearance** and do not replace counsel review.

## 1. System Context

### Facts, assumptions, and unknowns

| Category | Item | Status |
| --- | --- | --- |
| Fact | Legacy `include/uncp_abi.h` and `uncp-v0.3.md` on the `tainted` branch share register offsets (`0x00`, `0x08`, `0x0C`, `0x10`, `0x14`, `0x1C`, `0x20`, `0x24`, `0x28`, `0x30`, `0x1000`), bitfields, SQ/CQ rings, 64B/16B entry layouts, phase bit, and 16B SGL layout documented in `UNCP-NVMe.md`. | Preserved on the `tainted` branch |
| Fact | Legacy `runtime/uncp_transport.h` on the `tainted` branch isolates the host runtime behind a 13-hook vtable (`struct uncp_transport_ops`), showing an architectural boundary pattern for Phase 2 (`M4`) without reusing legacy transport framing. | Preserved on the `tainted` branch |
| Fact | Target host prototype is Linux (legacy prototype preserved at `driver/linux/uncp_accel.c` on the `tainted` branch); test vehicle is QEMU software emulation. Verified host toolchain: Python `3.15.2`, `gcc 16.2.1`. | Verified in repo |
| Assumption | Host CPU architectures include both TSO (`x86_64`) and weakly ordered (`AArch64`, including `ARCH_DMA_MINALIGN=128`) systems, and links include both native PCIe and tunneled PCIe (e.g., USB4/Thunderbolt). | Design requirement |
| Assumption | Future physical bridges may be non-cache-coherent DMA endpoints with or without PCIe FLR and MSI-X. | Design requirement |
| Unknown | Physical PCIe round-trip MMIO latency, DMA throughput, silicon area, power, interrupt coalescing behavior, and real-hardware IOMMU fault recovery latency. | Unmeasured; cannot be proven in QEMU |

### Hard constraints

1. **Zero cribbing from commercial standards:** No register offsets (semantic or numeric), bitfield packings, doorbell stride formulas, queue structures, completion status words, or scatter-gather descriptor layouts from NVMe or any other commercial peripheral protocol are reused or renamed. BAR0 registers begin at `0x0100` in 256-byte blocks (`0x0100..0x04FF`), leaving `0x0000..0x00FF` reserved zero and eliminating both numeric and semantic overlap with all 11 NVMe BAR0 offsets and the legacy v0.3 `include/uncp_abi.h` offsets on the `tainted` branch.
2. **Explicit provenance at file, struct, offset, and bitfield granularity:** Every `UNCP_W1_*` protocol macro, `struct uncp_w1_*`, and struct field in `include/uncp_abi.h` (excluding the bare `#ifndef`/`#define UNCP_ABI_H` header guard) carries canonical `Origin` (`ORIGINAL_UNCP`, `PCI_SIG_BASELINE`, or `COMPAT_SHIM`), `Design note`, and `Non-copying confirmation` metadata matched verbatim against `docs/uncp-abi-provenance.json`. `UNCP-W1` permits **zero** `COMPAT_SHIM` entries.
3. **Incompatible protocol versioning:** `UNCP_W1_MAGIC = 0x31575055U` (little-endian wire bytes `0x55, 0x50, 0x57, 0x31`, ASCII `"UPW1"`) and `UNCP_W1_PROTO_VERSION = 0x00010000U` (major `1`, minor `0`) forbid silent negotiation or fallback to legacy v0.2/v0.3 transports.
4. **Compute decoupling:** Tensor, graph, and model execution payloads ride inside `UNCP_W1_KIND_EXEC_COMMAND` envelopes referencing opaque session-scoped region tokens, never raw host physical addresses or wire-specific descriptor chains.
5. **Legacy quarantine:** All tainted v0.2/v0.3 files were removed from this tree and reside on the `tainted` branch strictly for historical provenance and anti-cribbing reference, never active builds or interoperability.

## 2. System Topology

```text
+-------------------------------------------------------------------------+
| Host OS (Linux prototype; x86_64 TSO or AArch64 weakly ordered)         |
|                                                                         |
|  application -> runtime (libuncp / uncp_transport vtable)               |
|                      |                                                  |
|                      v                                                  |
|              UNCP-W1 host driver                                        |
|                - Owns pinned host RAM, IOMMU mappings & region tokens   |
|                - Allocates coherent slot_tbl & event_tbl (64B records)  |
|                - Allocates separate req_arena (TO_DEV) & resp (FROM_DEV)|
|                - Owns BAR0 discovery, bootstrap, ISR latch, recovery    |
+----------------------+--------------------------------------------------+
                       | PCIe / tunneled PCIe
                       |  - Config space: Class 0x120000, VSEC ID 0x5557
                       |  - BAR0 4 KiB window (blocks at 0x0100..0x04FF)
                       |  - MSI-X vectors (optional; 0xFFFFFFFF = polling)
                       |  - Host-owned DMA: slots, split arenas, events,
                       |    and registered bulk regions
                       v
+-------------------------------------------------------------------------+
| Accelerator Bridge (QEMU software model in Phase 2; physical HW TBD)    |
|  - Exposes RO Block 0/1 regs, accepts Block 2 bootstrap & Block 3 pokes |
|  - Validates header, bounds, session, and permissions before DMA        |
|  - Serializes epoch increments/arms and enforces DMA-to-CSR ordering    |
|  - Executes compute commands via engine and publishes events/responses  |
+-------------------------------------------------------------------------+
```

**Ownership invariants:**

- The **host driver** exclusively allocates, pins, IOMMU-maps, and frees every byte of DMA-accessible host memory (coherent slot table, request arena, response arena, coherent event table, and bulk registered regions).
- The **device/bridge** may perform DMA reads/writes **only** while `UNCP_W1_REG_DEV_STATE == UNCP_W1_DEV_STATE_ACTIVE` (or finishing quiesce prior to acknowledging `UNCP_W1_BOOT_CTRL_QUIESCE_DETACH`) and **only** inside ranges explicitly advertised in Block 2 or granted by an active `UNCP_W1_KIND_REGION_REGISTER` token.
- No memory backing a session or region token may be unmapped or reused while device DMA remains unquiesced or unblocked by a verified platform IOMMU mechanism.

## 3. Protocol Specification (`UNCP-W1`)

All multi-byte wire integers are **little-endian**. `include/uncp_abi.h` enforces a compile-time little-endian byte-order guard (`__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__`); big-endian host bindings in Phase 2 must wrap wire fields with explicit byte-swapping accessors (`cpu_to_le*` / `le*_to_cpu`). Every struct has natural alignment and **zero implicit C padding**, enforced by C11 `_Static_assert` checks in `include/uncp_abi.h`.

### 3.1 PCIe Discovery (`PCI_SIG_BASELINE` + `ORIGINAL_UNCP`)

| Element | Value / Layout | Origin | Notes |
| --- | --- | --- | --- |
| Class code | `UNCP_W1_PCIE_CLASS_ACCEL = 0x120000U` | `PCI_SIG_BASELINE` | PCI Code & ID Assignment Spec: Processing Accelerators |
| Extended Cap ID | `UNCP_W1_VSEC_EXT_CAP_ID = 0x000BU` | `PCI_SIG_BASELINE` | PCIe Base Spec: Vendor-Specific Extended Capability |
| VSEC header shifts/masks | `UNCP_W1_VSEC_EXT_CAP_ID_MASK = 0x0000FFFFU`, `UNCP_W1_VSEC_HDR_ID_MASK = 0x0000FFFFU`, `UNCP_W1_VSEC_HDR_REV_SHIFT = 16U`, `UNCP_W1_VSEC_HDR_LEN_SHIFT = 20U` | `PCI_SIG_BASELINE` | PCIe Base Spec Extended Capability and VSEC header bitfields |
| `struct uncp_w1_vsec` (24B) | `@0 ext_cap_hdr` (4B), `@4 vsec_hdr` (4B), `@8 magic` (4B), `@12 proto_version` (4B), `@16 bar_and_flags` (4B), `@20 window_offset` (4B) | `PCI_SIG_BASELINE` (`@0..@7`), `ORIGINAL_UNCP` (`@8..@23`) | `UNCP_W1_VSEC_ID = 0x5557U` (LE wire bytes `0x57, 0x55`), `UNCP_W1_VSEC_REV = 1U`, `UNCP_W1_VSEC_LEN = 24U`, `bar_index = bar_and_flags & 7U`, `window_offset % 4096 == 0` |
| Interrupts / Reset | MSI-X and FLR advertised via `UNCP_W1_REG_FEATURES` | `PCI_SIG_BASELINE` capability mechanisms | Host queries PCIe capability structures natively; `UNCP-W1` does not duplicate PCIe config registers in BAR0 |

**Legacy shape disclosure:** `struct uncp_w1_vsec` (24 bytes total, offsets `0..23`) retains the 20-byte non-NVMe container prefix at offsets `0..19` seen in quarantined legacy UNCP v0.3 `struct uncp_vsec` (`ext_cap_hdr`, `vsec_hdr`, `magic`, `version`, `bar`), and adds `window_offset` at bytes `20..23`. It assigns fresh `UNCP-W1` identifiers (`UNCP_W1_VSEC_ID = 0x5557U`, `UNCP_W1_VSEC_REV = 1U`, `UNCP_W1_MAGIC = 0x31575055U`, `UNCP_W1_PROTO_VERSION = 0x00010000U`). None of this layout derives from NVMe.

**Mandatory discovery rejection rules:** Drivers **must** reject any function if any of the following holds:

1. `(vsec.ext_cap_hdr & UNCP_W1_VSEC_EXT_CAP_ID_MASK) != UNCP_W1_VSEC_EXT_CAP_ID`.
2. `(vsec.vsec_hdr & UNCP_W1_VSEC_HDR_ID_MASK) != UNCP_W1_VSEC_ID`, `((vsec.vsec_hdr >> UNCP_W1_VSEC_HDR_REV_SHIFT) & 0xFU) != UNCP_W1_VSEC_REV`, or `((vsec.vsec_hdr >> UNCP_W1_VSEC_HDR_LEN_SHIFT) & 0xFFFU) != UNCP_W1_VSEC_LEN`.
3. `vsec.magic != UNCP_W1_MAGIC` or `(vsec.proto_version >> UNCP_W1_PROTO_MAJOR_SHIFT) != 1U`.
4. `(vsec.bar_and_flags & ~UNCP_W1_VSEC_BAR_MASK) != 0U`, `bar_index > 5U`, the selected BAR is an I/O BAR or the upper 32-bit half of a 64-bit memory BAR, `bar_len < UNCP_W1_BAR0_SIZE`, `(vsec.window_offset & (UNCP_W1_WINDOW_ALIGN - 1U)) != 0U`, or `vsec.window_offset > bar_len - UNCP_W1_BAR0_SIZE`.
5. After mapping the 4 KiB control window: `UNCP_W1_REG_MAGIC != UNCP_W1_MAGIC`, `(UNCP_W1_REG_PROTO_VERSION >> UNCP_W1_PROTO_MAJOR_SHIFT) != 1U`, or `UNCP_W1_REG_PROTO_VERSION != vsec.proto_version`.
   - **Minor-version policy:** Within major version `1`, hosts accept any minor version (`UNCP_W1_REG_PROTO_VERSION & UNCP_W1_PROTO_MINOR_MASK`), ignore unknown higher feature bits in `UNCP_W1_REG_FEATURES`, and never write reserved register offsets.
6. `(UNCP_W1_REG_FEATURES & UNCP_W1_FEAT_ATOMIC_STATE32) == 0U`, `UNCP_W1_REG_TIMEOUT_MS == 0U || UNCP_W1_REG_TIMEOUT_MS > 600000U` (`10` minutes = `600,000 ms`, strictly `<= INT_MAX` and strictly `< MAX_JIFFY_OFFSET` at every standard `HZ` in `100..1000` on both 32-bit and 64-bit Linux kernels, preventing both `jiffies_to_msecs()` overflow and `msecs_to_jiffies()` `(int)m < 0` silent infinite timeouts; hosts **must refuse to attach** if out of range), `(((uint64_t)UNCP_W1_REG_MAX_REGION_BYTES_HI << 32) | (uint64_t)UNCP_W1_REG_MAX_REGION_BYTES_LO) == 0ULL`, `UNCP_W1_REG_MAX_REGIONS == 0U`, `max_slots == 0U || max_slots > UNCP_W1_MAX_SLOTS_BOUND` (where `max_slots = UNCP_W1_REG_LIMITS_SLOTS & UNCP_W1_LIMITS_MAX_SLOTS_MASK`), `max_events == 0U || max_events > UNCP_W1_MAX_EVENTS_BOUND` (where `max_events = (UNCP_W1_REG_LIMITS_SLOTS & UNCP_W1_LIMITS_MAX_EVENTS_MASK) >> UNCP_W1_LIMITS_MAX_EVENTS_SHIFT`), `UNCP_W1_REG_MAX_REQ_BYTES < max(UNCP_W1_PAYLOAD_STRIDE_ALIGN, ARCH_DMA_MINALIGN)`, or `UNCP_W1_REG_MAX_RESP_BYTES < max(UNCP_W1_PAYLOAD_STRIDE_ALIGN, ARCH_DMA_MINALIGN)`.

### 3.2 BAR0 4 KiB Control Window (`UNCP_W1_BAR0_SIZE = 0x1000U`)

Registers are partitioned into four 256-byte-aligned functional blocks at `0x0100`, `0x0200`, `0x0300`, and `0x0400`. Offset range `0x0000..0x00FF` is reserved zero so **zero** registers share numeric or semantic offsets with NVMe (`0x00, 0x08, 0x0C, 0x10, 0x14, 0x1C, 0x20, 0x24, 0x28, 0x30, 0x1000`) or the legacy v0.3 `include/uncp_abi.h` on the `tainted` branch (`0x00..0x58, 0x1000`). All 64-bit quantities are split into paired 32-bit registers for tear-free 32-bit MMIO.

| Block | Offset | Register Symbol | Width / Access | Reset Value | Origin |
| --- | --- | --- | --- | --- | --- |
| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` | 32 / RO | `0x31575055` | `ORIGINAL_UNCP` |
| 0 | `0x0104` | `UNCP_W1_REG_PROTO_VERSION` | 32 / RO | `0x00010000` | `ORIGINAL_UNCP` |
| 0 | `0x0108` | `UNCP_W1_REG_FEATURES` | 32 / RO | Device-specific | `ORIGINAL_UNCP` |
| 0 | `0x010C` | `UNCP_W1_REG_LIMITS_SLOTS` | 32 / RO | `(max_events << 16) \| max_slots` | `ORIGINAL_UNCP` |
| 0 | `0x0110` | `UNCP_W1_REG_MAX_REQ_BYTES` | 32 / RO | Device-specific | `ORIGINAL_UNCP` |
| 0 | `0x0114` | `UNCP_W1_REG_MAX_RESP_BYTES` | 32 / RO | Device-specific | `ORIGINAL_UNCP` |
| 0 | `0x0118` | `UNCP_W1_REG_MAX_REGIONS` | 32 / RO | Device-specific | `ORIGINAL_UNCP` |
| 0 | `0x011C` | `UNCP_W1_REG_TIMEOUT_MS` | 32 / RO | Device-specific (`1..600000` ms) | `ORIGINAL_UNCP` |
| 0 | `0x0120` | `UNCP_W1_REG_MAX_REGION_BYTES_LO` | 32 / RO | Device-specific | `ORIGINAL_UNCP` |
| 0 | `0x0124` | `UNCP_W1_REG_MAX_REGION_BYTES_HI` | 32 / RO | Device-specific | `ORIGINAL_UNCP` |
| 1 | `0x0200` | `UNCP_W1_REG_DEV_STATE` | 32 / RO | `0` (`OFFLINE`) then `1` (`IDLE`) | `ORIGINAL_UNCP` |
| 1 | `0x0204` | `UNCP_W1_REG_FAULT_REASON` | 32 / RO | `0` (`NONE`) | `ORIGINAL_UNCP` |
| 1 | `0x0208` | `UNCP_W1_REG_RESET_EPOCH` | 32 / RO | `0` at power-on; wraps mod `2^32` | `ORIGINAL_UNCP` |
| 1 | `0x020C` | `UNCP_W1_REG_ACTIVE_SESSION_LO` | 32 / RO | `0` | `ORIGINAL_UNCP` |
| 1 | `0x0210` | `UNCP_W1_REG_ACTIVE_SESSION_HI` | 32 / RO | `0` | `ORIGINAL_UNCP` |
| 1 | `0x0214` | `UNCP_W1_REG_EVENT_DROPPED` | 32 / RO | `0` (saturating at `UINT32_MAX`) | `ORIGINAL_UNCP` |
| 2 | `0x0300` | `UNCP_W1_REG_BOOT_SESSION_LO` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 2 | `0x0304` | `UNCP_W1_REG_BOOT_SESSION_HI` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 2 | `0x0308` | `UNCP_W1_REG_BOOT_SLOT_TBL_LO` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 2 | `0x030C` | `UNCP_W1_REG_BOOT_SLOT_TBL_HI` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 2 | `0x0310` | `UNCP_W1_REG_BOOT_REQ_ARENA_LO` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 2 | `0x0314` | `UNCP_W1_REG_BOOT_REQ_ARENA_HI` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 2 | `0x0318` | `UNCP_W1_REG_BOOT_RESP_ARENA_LO` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 2 | `0x031C` | `UNCP_W1_REG_BOOT_RESP_ARENA_HI` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 2 | `0x0320` | `UNCP_W1_REG_BOOT_EVENT_TBL_LO` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 2 | `0x0324` | `UNCP_W1_REG_BOOT_EVENT_TBL_HI` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 2 | `0x0328` | `UNCP_W1_REG_BOOT_SLOT_COUNT` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 2 | `0x032C` | `UNCP_W1_REG_BOOT_EVENT_COUNT` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 2 | `0x0330` | `UNCP_W1_REG_BOOT_REQ_STRIDE` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 2 | `0x0334` | `UNCP_W1_REG_BOOT_RESP_STRIDE` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 2 | `0x0338` | `UNCP_W1_REG_BOOT_MSIX_RESP` | 32 / RW | `0xFFFFFFFF` | `ORIGINAL_UNCP` |
| 2 | `0x033C` | `UNCP_W1_REG_BOOT_MSIX_EVENT` | 32 / RW | `0xFFFFFFFF` | `ORIGINAL_UNCP` |
| 2 | `0x0340` | `UNCP_W1_REG_BOOT_CONTROL` | 32 / RW | `0` (`NOP`, self-clearing) | `ORIGINAL_UNCP` |
| 3 | `0x0400` | `UNCP_W1_REG_HOST_POKE_SEQ` | 32 / WO | N/A | `ORIGINAL_UNCP` |
| 3 | `0x0404` | `UNCP_W1_REG_DEV_RESP_EPOCH` | 32 / RO | `0` | `ORIGINAL_UNCP` |
| 3 | `0x0408` | `UNCP_W1_REG_HOST_ARM_RESP_EPOCH` | 32 / RW | `0` | `ORIGINAL_UNCP` |
| 3 | `0x040C` | `UNCP_W1_REG_DEV_EVENT_EPOCH` | 32 / RO | `0` | `ORIGINAL_UNCP` |
| 3 | `0x0410` | `UNCP_W1_REG_HOST_ARM_EVENT_EPOCH` | 32 / RW | `0` | `ORIGINAL_UNCP` |

Offsets `0x0000..0x00FF`, `0x0128..0x01FF`, `0x0218..0x02FF`, `0x0344..0x03FF`, and `0x0414..0x0FFF` are reserved (reads return `0`, writes ignored).

### 3.3 Session Bootstrap FSM

```text
OFFLINE --> IDLE --(ATTACH_SESSION valid)--> ACTIVE
     \       ^  \                              |
      \      |   --(ATTACH_SESSION invalid)--> IDLE (FAULT_REASON=BOOTSTRAP_INVALID)
       \     |                                 |
        \    +---(quiesce done)--- QUIESCING <-+-(QUIESCE_DETACH)
         \                            |        |
          \                           +--(fatal error)---+
           --(self-test failure)-----> FAULT <-----------+-(fatal error)
                                       (FAULT_REASON=HW_INTERNAL on self-test failure)

ANY STATE (OFFLINE / IDLE / ACTIVE / QUIESCING / FAULT)
    --(HARD_RESET / FLR, RESET_EPOCH++)--> OFFLINE
```

_Diagram labels omit the `UNCP_W1_DEV_STATE_`, `UNCP_W1_BOOT_CTRL_`, `UNCP_W1_REG_`, and `UNCP_W1_FAULT_` prefixes solely to fit column width._

**Discovery & bootstrap validation rules:**

1. All §3.1 Rule 6 discovery checks must hold: `UNCP_W1_REG_FEATURES & UNCP_W1_FEAT_ATOMIC_STATE32` set, `0U < UNCP_W1_REG_TIMEOUT_MS <= 600000U` (cached as `cached_dev_timeout_ms` on attach), `max_region_bytes = ((uint64_t)UNCP_W1_REG_MAX_REGION_BYTES_HI << 32) | (uint64_t)UNCP_W1_REG_MAX_REGION_BYTES_LO > 0ULL`, `UNCP_W1_REG_MAX_REGIONS > 0U`, `1 <= max_slots <= UNCP_W1_MAX_SLOTS_BOUND`, `1 <= max_events <= UNCP_W1_MAX_EVENTS_BOUND`, and both `UNCP_W1_REG_MAX_REQ_BYTES` and `UNCP_W1_REG_MAX_RESP_BYTES` `>= max(UNCP_W1_PAYLOAD_STRIDE_ALIGN, ARCH_DMA_MINALIGN)`; otherwise the host must refuse to attach.
2. `boot_session = ((uint64_t)UNCP_W1_REG_BOOT_SESSION_HI << 32) | (uint64_t)UNCP_W1_REG_BOOT_SESSION_LO` must be nonzero. The host driver maintains a monotonic 64-bit session counter initialized from CSPRNG entropy once at module load (never re-seeded backward on device reset), incremented by `1` per attach attempt and skipping `0`.
3. `1 <= slot_count <= min(max_slots, UNCP_W1_MAX_SLOTS_BOUND)` (where `max_slots = UNCP_W1_REG_LIMITS_SLOTS & UNCP_W1_LIMITS_MAX_SLOTS_MASK` and `UNCP_W1_MAX_SLOTS_BOUND = 4096U`) and `1 <= event_count <= min(max_events, UNCP_W1_MAX_EVENTS_BOUND)` (where `max_events = (UNCP_W1_REG_LIMITS_SLOTS & UNCP_W1_LIMITS_MAX_EVENTS_MASK) >> UNCP_W1_LIMITS_MAX_EVENTS_SHIFT` and `UNCP_W1_MAX_EVENTS_BOUND = 1024U`).
4. Let `stride_align = max(UNCP_W1_PAYLOAD_STRIDE_ALIGN, ARCH_DMA_MINALIGN)` (where `UNCP_W1_PAYLOAD_STRIDE_ALIGN = 128U`). `req_stride` must be nonzero, a multiple of `stride_align`, and `<= UNCP_W1_REG_MAX_REQ_BYTES`. `resp_stride` must be `>= sizeof(struct uncp_w1_resp_hdr)` (`24`), a multiple of `stride_align`, and `<= UNCP_W1_REG_MAX_RESP_BYTES`. On a host with `ARCH_DMA_MINALIGN > 128`, if `UNCP_W1_REG_MAX_REQ_BYTES < ARCH_DMA_MINALIGN` or `UNCP_W1_REG_MAX_RESP_BYTES < ARCH_DMA_MINALIGN`, the host must refuse to attach rather than risk cross-slot cacheline clobbering.
5. `slot_tbl_addr`, `req_arena_addr`, `resp_arena_addr`, and `event_tbl_addr` must be nonzero and `4096`-byte aligned (`UNCP_W1_WINDOW_ALIGN = 0x1000U`).
6. Compute exact span sizes using checked 64-bit arithmetic (reject on overflow, asserting `span <= UINT64_MAX - base` for every span):
   - `slot_tbl_bytes = slot_count * 64`
   - `req_arena_bytes = slot_count * req_stride`
   - `resp_arena_bytes = slot_count * resp_stride`
   - `event_tbl_bytes = event_count * 64`
   - Verify all four intervals `[slot_tbl_addr, +slot_tbl_bytes)`, `[req_arena_addr, +req_arena_bytes)`, `[resp_arena_addr, +resp_arena_bytes)`, and `[event_tbl_addr, +event_tbl_bytes)` are pairwise disjoint and do not wrap past `UINT64_MAX`.
7. Request payload buffer for slot `i` lives at `req_arena_addr + i * req_stride` (`DMA_TO_DEVICE`); response payload buffer for slot `i` lives at `resp_arena_addr + i * resp_stride` (`DMA_FROM_DEVICE`). Split arenas permit least-privilege directional IOMMU mappings.
8. If `UNCP_W1_REG_BOOT_MSIX_RESP != UNCP_W1_MSIX_DISABLED` (`0xFFFFFFFFU`) or `UNCP_W1_REG_BOOT_MSIX_EVENT != UNCP_W1_MSIX_DISABLED`, `UNCP_W1_FEAT_MSIX` must be set and each enabled vector index must be strictly less than the device's configured MSI-X vector count.
9. Before issuing `UNCP_W1_BOOT_CTRL_ATTACH_SESSION`, the host initializes DMA memory in ownership-safe order (preventing stale cache lines and `CONFIG_DMA_API_DEBUG` ownership errors on non-coherent `AArch64` hosts): zero `req_arena` and `resp_arena` backing memory in CPU-owned RAM **prior to** calling `dma_map_single()` (`DMA_TO_DEVICE` for `req_arena`, `DMA_FROM_DEVICE` for `resp_arena`); then call `dma_sync_single_for_cpu(dev, req_dma, req_arena_bytes, DMA_TO_DEVICE)` so `req_arena` is CPU-owned prior to the first host request write while `resp_arena` remains device-owned after `dma_map_single(..., DMA_FROM_DEVICE)`; zero coherent `slot_tbl` (setting `state = UNCP_W1_SLOT_STATE_FREE`, `reserved0..3 = 0`) and coherent `event_tbl` (setting `state = UNCP_W1_EVENT_STATE_EMPTY`); execute `dma_wmb()` **after** buffer and DMA-mapping initialization and **before** writing all Block 2 config registers; then execute `wmb()` (same-CPU ordering of DMA/MMIO writes prior to the trigger write; cross-CPU spinlock MMIO ordering uses Linux's lock-integrated `mmiowb()` tracking) before writing `UNCP_W1_REG_BOOT_CONTROL = UNCP_W1_BOOT_CTRL_ATTACH_SESSION`.

**`UNCP_W1_REG_BOOT_CONTROL` handshake & edge-case state rules:**

- **Completion handshake:** For every accepted or ignored write to `UNCP_W1_REG_BOOT_CONTROL`, the device clears `UNCP_W1_REG_BOOT_CONTROL = UNCP_W1_BOOT_CTRL_NOP` (`0U`) **only after** the state transition (and any `UNCP_W1_REG_ACTIVE_SESSION_LO` / `UNCP_W1_REG_ACTIVE_SESSION_HI` / `UNCP_W1_REG_FAULT_REASON` updates) has completed. The host **must** poll `UNCP_W1_REG_BOOT_CONTROL == UNCP_W1_BOOT_CTRL_NOP` (bounded by `cached_dev_timeout_ms`) **before** inspecting `UNCP_W1_REG_DEV_STATE` and `UNCP_W1_REG_FAULT_REASON`. Any corroborated surprise removal (`0xFFFFFFFFU` per §3.9.2) observed during polling aborts immediately with `-ENODEV` and quarantines unquiesced mappings.
- **Re-entry while busy (`UNCP_W1_REG_BOOT_CONTROL != UNCP_W1_BOOT_CTRL_NOP`):** Only `UNCP_W1_BOOT_CTRL_HARD_RESET` preempts an in-progress or hung command; all other writes while `UNCP_W1_REG_BOOT_CONTROL != UNCP_W1_BOOT_CTRL_NOP` are ignored without altering the active command.
- **Valid `UNCP_W1_BOOT_CTRL_ATTACH_SESSION` (`1U`) (from `UNCP_W1_DEV_STATE_IDLE`):** Clears `UNCP_W1_REG_FAULT_REASON = UNCP_W1_FAULT_NONE`, zeroes `UNCP_W1_REG_EVENT_DROPPED`, `UNCP_W1_REG_DEV_RESP_EPOCH`, `UNCP_W1_REG_HOST_ARM_RESP_EPOCH`, `UNCP_W1_REG_DEV_EVENT_EPOCH`, and `UNCP_W1_REG_HOST_ARM_EVENT_EPOCH`, resets `event_seq = 1`, writes `UNCP_W1_REG_ACTIVE_SESSION_LO` and `UNCP_W1_REG_ACTIVE_SESSION_HI` from `boot_session` followed by an internal barrier, publishes `UNCP_W1_REG_DEV_STATE = UNCP_W1_DEV_STATE_ACTIVE`, and clears `UNCP_W1_REG_BOOT_CONTROL = UNCP_W1_BOOT_CTRL_NOP`. The host reads `UNCP_W1_REG_ACTIVE_SESSION_LO` and `UNCP_W1_REG_ACTIVE_SESSION_HI` **only after** observing `UNCP_W1_REG_BOOT_CONTROL == UNCP_W1_BOOT_CTRL_NOP` and `UNCP_W1_REG_DEV_STATE == UNCP_W1_DEV_STATE_ACTIVE` (guaranteed immutable while `UNCP_W1_DEV_STATE_ACTIVE`, preventing 64-bit tearing).
- **Invalid `UNCP_W1_BOOT_CTRL_ATTACH_SESSION` (from `UNCP_W1_DEV_STATE_IDLE`):** Leaves `UNCP_W1_REG_DEV_STATE == UNCP_W1_DEV_STATE_IDLE`, keeps `UNCP_W1_REG_ACTIVE_SESSION_LO = 0` and `UNCP_W1_REG_ACTIVE_SESSION_HI = 0`, sets `UNCP_W1_REG_FAULT_REASON = UNCP_W1_FAULT_BOOTSTRAP_INVALID`, and clears `UNCP_W1_REG_BOOT_CONTROL = UNCP_W1_BOOT_CTRL_NOP`.
- **`UNCP_W1_BOOT_CTRL_QUIESCE_DETACH` (`2U`) (from `UNCP_W1_DEV_STATE_ACTIVE`):** Immediately publishes `UNCP_W1_REG_DEV_STATE = UNCP_W1_DEV_STATE_QUIESCING`, stops accepting new `UNCP_W1_SLOT_STATE_REQUEST` slots, cancels/drains in-flight slots (emitting `UNCP_W1_OUTCOME_ERR_CANCELLED` where safe), waits until zero DMA operations remain active, invalidates all active contexts and registered region tokens, clears `UNCP_W1_REG_ACTIVE_SESSION_LO = 0` and `UNCP_W1_REG_ACTIVE_SESSION_HI = 0` followed by an internal barrier, publishes `UNCP_W1_REG_DEV_STATE = UNCP_W1_DEV_STATE_IDLE`, and clears `UNCP_W1_REG_BOOT_CONTROL = UNCP_W1_BOOT_CTRL_NOP`.
- **`UNCP_W1_BOOT_CTRL_HARD_RESET` (`3U`) (from any state):** Stops all DMA, invalidates all contexts and region tokens, resets internal tables and epochs to zero, zeroes `UNCP_W1_REG_EVENT_DROPPED = 0`, resets all Block 2 configuration registers (`0x0300..0x033C`) to their §3.2 reset values (`0`, and `0xFFFFFFFF` for `UNCP_W1_REG_BOOT_MSIX_RESP` and `UNCP_W1_REG_BOOT_MSIX_EVENT`), clears `UNCP_W1_REG_ACTIVE_SESSION_LO = 0`, `UNCP_W1_REG_ACTIVE_SESSION_HI = 0`, and `UNCP_W1_REG_FAULT_REASON = UNCP_W1_FAULT_NONE`, **persists and increments** `UNCP_W1_REG_RESET_EPOCH` modulo `2^32`, runs `UNCP_W1_DEV_STATE_OFFLINE` self-test (on self-test failure, transitions to `UNCP_W1_REG_DEV_STATE = UNCP_W1_DEV_STATE_FAULT` with `UNCP_W1_REG_FAULT_REASON = UNCP_W1_FAULT_HW_INTERNAL`; on success, transitions to `UNCP_W1_DEV_STATE_IDLE`), and clears `UNCP_W1_REG_BOOT_CONTROL = UNCP_W1_BOOT_CTRL_NOP`. The host waits for `UNCP_W1_REG_BOOT_CONTROL == UNCP_W1_BOOT_CTRL_NOP && (UNCP_W1_REG_DEV_STATE == UNCP_W1_DEV_STATE_IDLE || UNCP_W1_REG_DEV_STATE == UNCP_W1_DEV_STATE_FAULT) && new_reset_epoch != pre_reset_epoch` (bounded by `cached_dev_timeout_ms`), treating `UNCP_W1_REG_DEV_STATE == UNCP_W1_DEV_STATE_FAULT` as reset failure (quarantining mappings).
- **PCIe FLR:** Hardware **must** persist and increment `UNCP_W1_REG_RESET_EPOCH` modulo `2^32` across PCIe FLR (initialized to `0` at cold power-on and wrapping modulo `2^32`, so `0` may recur after `2^32` resets).
- **Invalid-state / unknown commands:** `UNCP_W1_BOOT_CTRL_ATTACH_SESSION` when `UNCP_W1_REG_DEV_STATE != UNCP_W1_DEV_STATE_IDLE`, `UNCP_W1_BOOT_CTRL_QUIESCE_DETACH` when `UNCP_W1_REG_DEV_STATE != UNCP_W1_DEV_STATE_ACTIVE`, or any command value `>= 4U` is ignored without altering `UNCP_W1_REG_DEV_STATE`, `UNCP_W1_REG_ACTIVE_SESSION_LO`, `UNCP_W1_REG_ACTIVE_SESSION_HI`, or `UNCP_W1_REG_FAULT_REASON`, and `UNCP_W1_REG_BOOT_CONTROL` is cleared back to `UNCP_W1_BOOT_CTRL_NOP`.

### 3.4 Request Slot State Machine & Payload Envelopes

Each `struct uncp_w1_slot` is **64 bytes** (`reserved0..3` explicitly zero-validated). Adjacent 64-byte slots never share a 64-byte cacheline (on hardware-coherent 128-byte-cacheline hosts, adjacent slots share a 128B line — a performance false-sharing trade-off, not a correctness hazard because `slot_tbl` is mandatory `dma_alloc_coherent()`). Each slot is strictly single-owner at every instant:

- **`UNCP_W1_SLOT_STATE_FREE` (`0U`) — Host owned:** Host populates request payload (`[0, request_bytes)`), writes `format = UNCP_W1_SLOT_FORMAT_V1` (`1U`), `kind`, `session_id`, `request_id` (nonzero, unique across all in-flight slots), `request_bytes <= req_stride`, `response_bytes = 0`, `reserved0..3 = 0`, performs platform DMA release ordering (§3.8), then stores `state = UNCP_W1_SLOT_STATE_REQUEST` (`1U`) with 32-bit release semantics, followed by optional `UNCP_W1_REG_HOST_POKE_SEQ` write.
- **`UNCP_W1_SLOT_STATE_REQUEST` (`1U`) — Device owned:** Device observes `state` via 32-bit acquire load:
  - Any `state >= 3U` triggers immediate `UNCP_W1_REG_DEV_STATE = UNCP_W1_DEV_STATE_FAULT` with `UNCP_W1_REG_FAULT_REASON = UNCP_W1_FAULT_SLOT_PROTOCOL`, halts processing, commits `UNCP_W1_DEV_STATE_FAULT` before incrementing both `UNCP_W1_REG_DEV_RESP_EPOCH` and `UNCP_W1_REG_DEV_EVENT_EPOCH`, and evaluates MSI-X arming (§3.7 Invariant 3).
  - On `state == UNCP_W1_SLOT_STATE_REQUEST` (`1U`), device snapshots **only the 64-byte slot header** into private device memory first. Device never modifies any host slot header field other than `response_bytes` and `state`.
  - **Header validation before payload DMA:** Device checks header fields in order:
    - **Fatal `UNCP_W1_DEV_STATE_FAULT` (`UNCP_W1_FAULT_SLOT_PROTOCOL`, no slot write, notify per §3.7 Invariant 3):** `reserved0 != 0 || reserved1 != 0 || reserved2 != 0 || reserved3 != 0`, `response_bytes != 0`, or `request_bytes > req_stride` (cannot trust slot bounds safely).
    - **Safely reportable `UNCP_W1_OUTCOME_ERR_*` (24-byte `struct uncp_w1_resp_hdr` written to `resp_arena[i]`, echoing `hdr.session_id` and `hdr.request_id`, `detail_code = 0U`, `response_bytes = 24`, DMA release ordering, `state = UNCP_W1_SLOT_STATE_RESPONSE` (`2U`), `UNCP_W1_REG_DEV_RESP_EPOCH += 1`, and MSI-X evaluation per §3.7):**
      - `format != UNCP_W1_SLOT_FORMAT_V1` -> `UNCP_W1_OUTCOME_ERR_BAD_FORMAT`
      - `session_id != active_session` (where `active_session = ((uint64_t)UNCP_W1_REG_ACTIVE_SESSION_HI << 32) | (uint64_t)UNCP_W1_REG_ACTIVE_SESSION_LO`) -> `UNCP_W1_OUTCOME_ERR_BAD_SESSION` (host-side `resp.session_id == active_session` check intentionally takes precedence and escalates to session-wide `UNCP_W1_BOOT_CTRL_HARD_RESET`)
      - `request_id == 0` -> `UNCP_W1_OUTCOME_ERR_BAD_FORMAT` (host-side `resp.request_id == expected_request_id` check intentionally takes precedence and escalates to session-wide `UNCP_W1_BOOT_CTRL_HARD_RESET`)
      - `request_id` duplicates any other currently in-flight `request_id` -> `UNCP_W1_OUTCOME_ERR_BUSY`
      - Unknown `kind` -> `UNCP_W1_OUTCOME_ERR_UNKNOWN_KIND`
  - **Payload snapshot (only after all header checks pass):** Device snapshots `[0, request_bytes)` from `req_arena[i]` into private device memory **once** (eliminating both OOB DMA reads and host mutation TOCTOU during execution).
  - Device executes the validated operation, writes response payload (`[0, response_bytes)` starting with `struct uncp_w1_resp_hdr`), sets `response_bytes` (`24 <= response_bytes <= resp_stride`), performs DMA release ordering (§3.8), publishes `state = UNCP_W1_SLOT_STATE_RESPONSE` (`2U`), increments `UNCP_W1_REG_DEV_RESP_EPOCH`, and evaluates MSI-X arming (§3.7).
- **`UNCP_W1_SLOT_STATE_RESPONSE` (`2U`) — Host owned:** Host observes `slot->state` via 32-bit acquire load plus `dma_rmb()`.
  - If the host observes corrupted `slot->state >= 3U`, it **must not** release the slot to `UNCP_W1_SLOT_STATE_FREE`; it calls `signal_session_dead(false)`, initiates `UNCP_W1_BOOT_CTRL_HARD_RESET` (or FLR / IOMMU quarantine), and fails every pending request once.
  - On `slot->state == UNCP_W1_SLOT_STATE_RESPONSE`, host syncs `resp_arena[i]` if non-coherent (§3.8), correlates strictly by **slot index** (not `request_id` alone, so `UNCP_W1_OUTCOME_ERR_BUSY` on duplicate slot B cannot prematurely complete original slot A), and validates `resp.session_id == active_session`, `resp.request_id == expected_request_id`, `resp.outcome <= UNCP_W1_OUTCOME_ERR_EXEC_FAILED` (`< 13U`; out-of-range outcomes fail response validation and trigger teardown), `(resp.outcome == UNCP_W1_OUTCOME_ERR_EXEC_FAILED || resp.detail_code == 0U)`, and `24 <= slot.response_bytes <= resp_stride`.
  - **`detail_code` contract:** `struct uncp_w1_resp_hdr.detail_code` must be `0U` on `UNCP_W1_OUTCOME_OK` and on all standard wire/protocol error outcomes (`UNCP_W1_OUTCOME_ERR_BAD_FORMAT` through `UNCP_W1_OUTCOME_ERR_DEVICE_FAULT`); any nonzero `resp.detail_code` on outcomes `0U..11U` fails the host validation check above and triggers teardown/`UNCP_W1_BOOT_CTRL_HARD_RESET`. Nonzero diagnostic subcodes are permitted **only** on `UNCP_W1_OUTCOME_ERR_EXEC_FAILED` (`12U`) when defined by a Phase 2 (`M1`) command-specific payload schema; host drivers must not branch protocol control flow on nonzero `UNCP_W1_OUTCOME_ERR_EXEC_FAILED` diagnostic `detail_code` values.
  - If any response validation check fails, the host **must not** return the slot to `UNCP_W1_SLOT_STATE_FREE`; it calls `signal_session_dead(false)`, issues `UNCP_W1_BOOT_CTRL_HARD_RESET` (or FLR / IOMMU quarantine — noting `UNCP_W1_BOOT_CTRL_QUIESCE_DETACH` is ignored if `UNCP_W1_REG_DEV_STATE == UNCP_W1_DEV_STATE_FAULT`), and fails every pending request once.
  - On valid response, host consumes bytes and completes the caller once; in polling mode it immediately performs the return-to-device/CPU syncs plus `mb()` (§3.8) and stores `state = UNCP_W1_SLOT_STATE_FREE` (`0U`), whereas in MSI-X epoch-arming mode it defers storing `UNCP_W1_SLOT_STATE_FREE` until after `writel(observed, BAR0 + UNCP_W1_REG_HOST_ARM_RESP_EPOCH)` and its flushing `readl(BAR0 + UNCP_W1_REG_DEV_STATE)` complete when proceeding to arm and sleep; early-exit returns that do not arm (`work_done()`, pre-arm deadline expiration, or post-timeout final drain relying on the current iteration's preceding `T2` before `wait_event_timeout()`) release valid drained slots immediately per §3.7.

**Request classes (`UNCP_W1_KIND_*`):** see §3.10 for numeric values. `UNCP_W1_KIND_PING` (`0x0001U`) requires `request_bytes == 0` (else `UNCP_W1_OUTCOME_ERR_BAD_LENGTH`) and returns a 24-byte `struct uncp_w1_resp_hdr` (`response_bytes = 24`, `outcome = UNCP_W1_OUTCOME_OK`, `detail_code = 0U`). Returning `UNCP_W1_OUTCOME_OK` from `UNCP_W1_KIND_CANCEL_REQUEST` means cancellation was accepted, **not** that DMA has quiesced. Payload schemas for the remaining non-region commands (`UNCP_W1_KIND_QUERY_INFO`, `UNCP_W1_KIND_CANCEL_REQUEST`, `UNCP_W1_KIND_CONTEXT_CREATE`, `UNCP_W1_KIND_CONTEXT_DESTROY`, `UNCP_W1_KIND_EXEC_COMMAND`, `UNCP_W1_KIND_POWER_CONTROL`, `UNCP_W1_KIND_TELEMETRY_READ`) are layered separately in Phase 2 (`M1`).

**Cross-slot execution and completion ordering:** Distinct in-flight slots are **unordered**: the device may execute and publish `UNCP_W1_SLOT_STATE_RESPONSE` (`2U`) in **any order** (including out of order relative to submission or `UNCP_W1_REG_HOST_POKE_SEQ` order), and the slot layer provides **no** implicit FIFO ordering, barrier, or request-level fence across slots. Concurrent `UNCP_W1_KIND_EXEC_COMMAND` requests referencing overlapping byte ranges of any writable region (`UNCP_W1_REGION_ACCESS_DEV_WRITE` set, alone or combined with `UNCP_W1_REGION_ACCESS_DEV_READ`) yield unspecified byte-level ordering; callers must wait for completion of any conflicting prior slot before submitting a dependent operation or overlapping write, whereas disjoint slices and concurrent reads of `UNCP_W1_REGION_ACCESS_DEV_READ`-only regions are independent. `UNCP_W1_KIND_CANCEL_REQUEST` orders with respect to its target slot only once the target slot transitions to `UNCP_W1_SLOT_STATE_RESPONSE` (`2U`). Any higher-level dependency or fence mechanism belongs in the Phase 2 (`M1`) `UNCP_W1_KIND_EXEC_COMMAND` payload schema, not the frozen `struct uncp_w1_slot` header.

### 3.5 Bulk Memory Region Registration & Context Isolation

Bulk data transfers never place raw DMA addresses inside `UNCP_W1_KIND_EXEC_COMMAND`:

1. Host pins and IOMMU-maps memory with matching direction (`DMA_TO_DEVICE` for `UNCP_W1_REGION_ACCESS_DEV_READ`, `DMA_FROM_DEVICE` for `UNCP_W1_REGION_ACCESS_DEV_WRITE`, `DMA_BIDIRECTIONAL` for both).
2. Host sends `UNCP_W1_KIND_REGION_REGISTER` carrying `struct uncp_w1_region_reg_req` (16B) followed by `extent_count` contiguous `struct uncp_w1_region_extent` (16B) entries. Inline trade-off: maximum `extent_count` per request equals `(req_stride - 16) / 16` (`7` extents at `req_stride = 128`). Device checks **in strict order** (all failures return `response_bytes = 24`, `detail_code = 0U`, with the listed code):
   - `request_bytes >= sizeof(struct uncp_w1_region_reg_req)` (`16U`) **before reading any field** of `struct uncp_w1_region_reg_req` (else `UNCP_W1_OUTCOME_ERR_BAD_LENGTH`)
   - `reserved == 0`, `(access_flags & ~(UNCP_W1_REGION_ACCESS_DEV_READ | UNCP_W1_REGION_ACCESS_DEV_WRITE)) == 0`, and `access_flags != 0` (else `UNCP_W1_OUTCOME_ERR_BAD_FORMAT`)
   - `extent_count >= 1` and `request_bytes == 16U + extent_count * 16U` checked against overflow (else `UNCP_W1_OUTCOME_ERR_BAD_LENGTH`)
   - Each extent satisfies `dma_addr != 0`, `byte_len > 0`, and `byte_len <= UINT64_MAX - dma_addr` (else `UNCP_W1_OUTCOME_ERR_OUT_OF_RANGE`)
   - **Acquire the shared atomic region-table/context lock** (shared across `UNCP_W1_KIND_REGION_REGISTER`, `UNCP_W1_KIND_EXEC_COMMAND`, `UNCP_W1_KIND_REGION_UNREGISTER`, `UNCP_W1_KIND_CONTEXT_CREATE`, and `UNCP_W1_KIND_CONTEXT_DESTROY`) prior to the remaining checks and region-token insertion so overlap checks, capacity limits, context validation, and insertion execute atomically:
   - No two extents inside the request overlap each other, and no extent overlaps any active registered region's extent within the same session (enforcing disjoint DMA ownership; else `UNCP_W1_OUTCOME_ERR_BUSY`)
   - No extent overlaps any of the four control-plane intervals (`slot_tbl`, `req_arena`, `resp_arena`, `event_tbl`; else `UNCP_W1_OUTCOME_ERR_ACCESS_DENIED`)
   - Aggregate `total_bytes` does not overflow and `total_bytes <= max_region_bytes` (else `UNCP_W1_OUTCOME_ERR_OUT_OF_RANGE`)
   - Active region count `< UNCP_W1_REG_MAX_REGIONS` (else `UNCP_W1_OUTCOME_ERR_NO_RESOURCES`), and `context_id` is either `0` (creating a session-shared region) or an active context ID (else `UNCP_W1_OUTCOME_ERR_ACCESS_DENIED`)
3. On success, device allocates an opaque nonzero monotonic 64-bit `region_token` (never reused within a session; if the session's `region_token` allocator is exhausted at `UINT64_MAX`, `UNCP_W1_KIND_REGION_REGISTER` fails without inserting and returns `UNCP_W1_OUTCOME_ERR_NO_RESOURCES` with `response_bytes = 24`, `detail_code = 0U`) and returns `struct uncp_w1_resp_hdr` (24B, `detail_code = 0U`) + `struct uncp_w1_region_reg_resp` (16B), with `response_bytes = 40`.
4. Compute requests (`UNCP_W1_KIND_EXEC_COMMAND`, whose payload schema in Phase 2 `M1` carries `caller_context_id`) reference zero or more `struct uncp_w1_region_slice` (24B: `region_token`, `byte_offset`, `byte_len`). Under the same **shared atomic region-table/context lock**, lookup validates `caller_context_id` (any nonzero invalid or destroyed `caller_context_id` returns `UNCP_W1_OUTCOME_ERR_ACCESS_DENIED`), checks the calling context's `uint32_t` active-execution counter for overflow if `caller_context_id != 0` (rejecting `UINT32_MAX` with `UNCP_W1_OUTCOME_ERR_BUSY` even for zero-slice commands), validates all slices, and checks each region's `uint32_t refcount` overflow accounting for repeated references to the same `region_token` within one command **before** committing any increments (or rolls back all slice increments on `0..k-1` and the context counter if slice `k` fails validation or saturates at `UINT32_MAX`, rejecting saturation with `UNCP_W1_OUTCOME_ERR_BUSY`), incrementing the context's `uint32_t` active-execution counter by `1` for every accepted `UNCP_W1_KIND_EXEC_COMMAND` with `caller_context_id != 0` (including zero-slice commands) before releasing the lock and starting DMA:
   - Token is active in the current session (not tombstoned); otherwise `UNCP_W1_OUTCOME_ERR_BAD_REGION`.
   - **Unambiguous isolation rule:** If `region.context_id == 0`, the region is session-shared and accessible to any valid calling context (`caller_context_id == 0` or an active nonzero `caller_context_id`). If `region.context_id != 0`, the region is private and accessible **only** when `caller_context_id == region.context_id` (a `caller_context_id == 0` never bypasses private region isolation); mismatch returns `UNCP_W1_OUTCOME_ERR_ACCESS_DENIED`.
   - Required direction (`UNCP_W1_REGION_ACCESS_DEV_READ` / `UNCP_W1_REGION_ACCESS_DEV_WRITE`) is granted in `access_flags`; otherwise `UNCP_W1_OUTCOME_ERR_ACCESS_DENIED`.
   - `byte_offset <= total_bytes`, `byte_len > 0`, and `byte_len <= total_bytes - byte_offset`; otherwise `UNCP_W1_OUTCOME_ERR_OUT_OF_RANGE`.
   - Device decrements `refcount` for each slice (and the calling context's `uint32_t` active-execution counter, if `caller_context_id != 0`) under the shared lock only after all DMA transfers referencing that command/slice complete.
5. `UNCP_W1_KIND_REGION_UNREGISTER` is a **session-privileged** control command (issued solely by the host kernel driver, which enforces per-process and per-context ownership before submitting on the wire). It carries `struct uncp_w1_region_unreg_req` (8B: `region_token` only), validates `request_bytes == 8` (else `UNCP_W1_OUTCOME_ERR_BAD_LENGTH`) and `region_token != 0` (else `UNCP_W1_OUTCOME_ERR_BAD_REGION`), acquires the same shared atomic region-table/context lock, returns `UNCP_W1_OUTCOME_ERR_BAD_REGION` if unknown/tombstoned, returns `UNCP_W1_OUTCOME_ERR_BUSY` if `refcount > 0`, else tombstones/removes the token and returns `response_bytes = 24` with `UNCP_W1_OUTCOME_OK` (`detail_code = 0U`). Host unmaps pages **only** after `UNCP_W1_OUTCOME_OK` or after quiesce/reset/IOMMU quarantine guarantees DMA cannot reach those addresses.
6. **Context lifecycle:** Under the same **shared atomic region-table/context lock**, `UNCP_W1_KIND_CONTEXT_CREATE` allocates nonzero monotonic `uint32_t` `context_id` identifiers never reused within a session and inserts them into the active-context table (returning `UNCP_W1_OUTCOME_ERR_NO_RESOURCES` if exhausted at `UINT32_MAX`). Under the same lock, `UNCP_W1_KIND_CONTEXT_DESTROY` returns `UNCP_W1_OUTCOME_ERR_BAD_FORMAT` if `target_ctx == 0`, returns `UNCP_W1_OUTCOME_ERR_ACCESS_DENIED` if nonzero `target_ctx` is unknown or already destroyed, and returns `UNCP_W1_OUTCOME_ERR_BUSY` if any active private region (`region.context_id == target_ctx`) still exists (whether `refcount == 0` or `refcount > 0`) **or** if the context's `uint32_t` active-execution counter is `> 0` (covering any in-flight `UNCP_W1_KIND_EXEC_COMMAND` with `caller_context_id == target_ctx`, including zero-slice and session-shared commands); callers must drain in-flight commands and unregister all private regions first.

### 3.6 Asynchronous Event Table

Events use a dedicated coherent array of `UNCP_W1_REG_BOOT_EVENT_COUNT` 64-byte `struct uncp_w1_event_slot` records (`UNCP_W1_EVENT_STATE_EMPTY = 0U`, `UNCP_W1_EVENT_STATE_DELIVERED = 1U`). No host-posted event request commands exist.

- Per-session `event_seq` is a `uint64_t` starting at **`1`** and incrementing by `1` for **every** generated event, including dropped events, so sequence gaps pinpoint exact drop positions alongside `UNCP_W1_REG_EVENT_DROPPED`. The event assigned `event_seq == UINT64_MAX` is delivered normally (or counted in `UNCP_W1_REG_EVENT_DROPPED` if no `UNCP_W1_EVENT_STATE_EMPTY` slot exists); immediately afterward — before any subsequent event could wrap — the device transitions to `UNCP_W1_REG_DEV_STATE = UNCP_W1_DEV_STATE_FAULT` (`UNCP_W1_REG_FAULT_REASON = UNCP_W1_FAULT_HW_INTERNAL`) and notifies per §3.7 Invariant 3. Because `UNCP_W1_DEV_STATE_FAULT` is committed immediately after the final event, the host `event_consumer_loop()` may observe `UNCP_W1_DEV_STATE_FAULT` and return `-EIO` before draining that final `event_seq == UINT64_MAX` event.
- Device scans for an `UNCP_W1_EVENT_STATE_EMPTY` slot; if none exists, it **must not** overwrite any `UNCP_W1_EVENT_STATE_DELIVERED` slot and instead increments saturating `UNCP_W1_REG_EVENT_DROPPED` (saturating at `UINT32_MAX`).
- When an `UNCP_W1_EVENT_STATE_EMPTY` slot is found, device fills `event_kind`, `reserved = 0`, `session_id`, `event_seq`, `timestamp_ns`, and `arg0..arg3`, executes DMA release ordering (§3.8), publishes `state = UNCP_W1_EVENT_STATE_DELIVERED` (`1U`), increments `UNCP_W1_REG_DEV_EVENT_EPOCH`, and evaluates MSI-X arming (§3.7).
- Host observes `state` via 32-bit acquire load plus `dma_rmb()`. If `event->state >= 2U`, `event->reserved != 0`, `event->session_id != active_session`, `event->event_seq == 0`, or `event->event_kind == 0U`, the host **must not** release the slot to `UNCP_W1_EVENT_STATE_EMPTY`; it calls `signal_session_dead(false)` immediately (unblocking both `resp_wq` and `event_wq` before any blocking reset poll), then initiates `UNCP_W1_BOOT_CTRL_HARD_RESET` (or FLR / quarantine). Unknown higher `event->event_kind > UNCP_W1_EVENT_SESSION_FAULT` (`> 5U`) values are logged, ignored for minor-version `1.x` forward compatibility (matching §3.1 Rule 5), and released cleanly back to `UNCP_W1_EVENT_STATE_EMPTY` (`0U`) using the same polling/MSI-X rules below. On valid event, host consumes fields; in polling mode it executes the ordering barrier (§3.8) and immediately stores `state = UNCP_W1_EVENT_STATE_EMPTY` (`0U`), whereas in MSI-X epoch-arming mode it defers storing `UNCP_W1_EVENT_STATE_EMPTY` until after `writel(observed, BAR0 + UNCP_W1_REG_HOST_ARM_EVENT_EPOCH)` and its flushing `readl(BAR0 + UNCP_W1_REG_DEV_STATE)` complete (§3.7).

### 3.7 Lost-Wakeup-Free Notification & Interrupt Arming Protocol

Interrupts use **level-semantic epoch mismatches** backed by three normative hardware/software guarantees. The same protocol governs responses (`UNCP_W1_REG_DEV_RESP_EPOCH` / `UNCP_W1_REG_HOST_ARM_RESP_EPOCH`) and events (`UNCP_W1_REG_DEV_EVENT_EPOCH` / `UNCP_W1_REG_HOST_ARM_EVENT_EPOCH`).

**Mandatory ordering and atomicity invariants:**

1. **PCIe DMA-to-CSR visibility:** Before incrementing `UNCP_W1_REG_DEV_RESP_EPOCH` or `UNCP_W1_REG_DEV_EVENT_EPOCH`, the endpoint **must** guarantee its posted DMA writes for the slot/event record and `state` word are globally host-visible ahead of any host `MRd` completion (`CplD`) reading that epoch register (via `RO=0`, same PCIe `TC`, no CSR bypass queue, or an upstream readback flush on the endpoint).
2. **Endpoint atomicity & cross-block CSR ordering:** On the endpoint, the response completion sequence (`UNCP_W1_REG_DEV_RESP_EPOCH += 1; arm = UNCP_W1_REG_HOST_ARM_RESP_EPOCH; if UNCP_W1_REG_DEV_RESP_EPOCH != arm -> trigger response MSI-X`) and the response CSR-write sequence (`UNCP_W1_REG_HOST_ARM_RESP_EPOCH = val; cur = UNCP_W1_REG_DEV_RESP_EPOCH; if cur != val -> trigger response MSI-X`) **must** be serialized atomically with respect to each other; the exact same atomic serialization applies to the event channel pair (`UNCP_W1_REG_DEV_EVENT_EPOCH`, `UNCP_W1_REG_HOST_ARM_EVENT_EPOCH`). Every write to `UNCP_W1_REG_HOST_ARM_RESP_EPOCH` (or `UNCP_W1_REG_HOST_ARM_EVENT_EPOCH`) that mismatches its paired device epoch triggers the corresponding MSI-X vector immediately (when MSI-X is enabled). Furthermore, **cross-block `MWr`-to-`MRd` CSR ordering** is mandatory: no subsequent host `MRd` completion (`CplD`, including reads of Block 1 `UNCP_W1_REG_DEV_STATE`) may complete before a prior Block 3 `UNCP_W1_REG_HOST_ARM_RESP_EPOCH` or `UNCP_W1_REG_HOST_ARM_EVENT_EPOCH` `MWr` write and its atomic epoch comparison commit on the endpoint.
3. **Fault reason ordering & wakeup even when event table is full:** On any transition to `UNCP_W1_REG_DEV_STATE = UNCP_W1_DEV_STATE_FAULT`, the endpoint **must** commit `UNCP_W1_REG_FAULT_REASON` **before** publishing `UNCP_W1_REG_DEV_STATE = UNCP_W1_DEV_STATE_FAULT`, and **must** commit `UNCP_W1_REG_DEV_STATE = UNCP_W1_DEV_STATE_FAULT` **before** incrementing both `UNCP_W1_REG_DEV_RESP_EPOCH` and `UNCP_W1_REG_DEV_EVENT_EPOCH`, and then evaluate MSI-X arming even if all event slots are `UNCP_W1_EVENT_STATE_DELIVERED`.

**Host ISRs and sleep loops (MSI-X mode, single serialized consumer per channel):**

Per-channel wakeup state is strictly isolated: `resp_irq_seen` and `resp_wq` belong to the response channel, and `event_irq_seen` and `event_wq` belong to the event channel. (If the device is configured to share a single MSI-X vector across both channels, its ISR sets both `resp_irq_seen` and `event_irq_seen` to `1` and wakes both `resp_wq` and `event_wq`; spurious wakeups are benign because each consumer re-checks its device epoch.) Session teardown state is encoded in a **single monotonic atomic bitmask** `session_state` (`SESSION_ALIVE = 0U`, `SESSION_DEAD_IO = (1U << 0)`, `SESSION_LINK_LOST = (1U << 1)`), eliminating multi-variable C11/LKMM release-sequence hazards across concurrent callers. **Single-consumer invariant:** only the serialized per-channel consumer may write `UNCP_W1_SLOT_STATE_FREE` (response slots) or `UNCP_W1_EVENT_STATE_EMPTY` (event slots).

```text
resp_isr_handler():
    atomic_set(&resp_irq_seen, 1)
    wake_up(&resp_wq)

event_isr_handler():
    atomic_set(&event_irq_seen, 1)
    wake_up(&event_wq)

signal_session_dead(is_link_lost):
    bits = SESSION_DEAD_IO | (is_link_lost ? SESSION_LINK_LOST : 0U)
    atomic_fetch_or(&session_state, bits)      // monotonic single-word RMW; LINK_LOST bit is sticky
    wake_up(&resp_wq)
    wake_up(&event_wq)

session_dead_rc(st):
    return (st & SESSION_LINK_LOST) ? -ENODEV : -EIO

resp_consumer_loop():                          // returns 0 if work_done, -ENODEV/-EIO if dead, -ETIMEDOUT on deadline
    dev_timeout_ms = cached_dev_timeout_ms     // validated 0U < x <= 600000U ms (§3.1 Rule 6)
    timeout_jiffies = msecs_to_jiffies(dev_timeout_ms)
    deadline = jiffies + timeout_jiffies
    loop:
        state = readl(BAR0 + UNCP_W1_REG_DEV_STATE)
        if state == 0xFFFFFFFFU:
            if corroborated_surprise_removal():
                signal_session_dead(true)
                return -ENODEV
            st = atomic_read_acquire(&session_state)
            if st != SESSION_ALIVE:
                return session_dead_rc(st)
            if time_after_eq(jiffies, deadline):
                return -ETIMEDOUT              // caller applies §3.9.1 quiesce/reset/quarantine
            cpu_relax()                        // or bounded usleep_range backoff
            continue                           // uncorroborated transient glitch
        st = atomic_read_acquire(&session_state)
        if st != SESSION_ALIVE:
            return session_dead_rc(st)
        if state != UNCP_W1_DEV_STATE_ACTIVE:
            signal_session_dead(false)
            return session_dead_rc(atomic_read_acquire(&session_state))
        observed = readl(BAR0 + UNCP_W1_REG_DEV_RESP_EPOCH)
        if observed == 0xFFFFFFFFU:
            if corroborated_surprise_removal():
                signal_session_dead(true)
                return -ENODEV
            recheck = readl(BAR0 + UNCP_W1_REG_DEV_RESP_EPOCH) // bracketed by MAGIC/Vendor-ID checks
            if recheck == 0xFFFFFFFFU and corroborated_surprise_removal():
                signal_session_dead(true)
                return -ENODEV
            observed = recheck
        drained = collect_response_slots()     // acquire load + dma_rmb(); does NOT store FREE yet
        st = atomic_read_acquire(&session_state)
        if st != SESSION_ALIVE:
            return session_dead_rc(st)
        if work_done():
            release_response_slots(drained)    // non-coherent syncs + mb() + store FREE (§3.8)
            return 0
        if time_after_eq(jiffies, deadline):
            release_response_slots(drained)
            return -ETIMEDOUT
        atomic_set(&resp_irq_seen, 0)
        smp_mb()                               // order flag clear before arm write
        writel(observed, BAR0 + UNCP_W1_REG_HOST_ARM_RESP_EPOCH)
        loop:                                  // bounded flush read before releasing slots
            state = readl(BAR0 + UNCP_W1_REG_DEV_STATE)
            if state == 0xFFFFFFFFU:
                if corroborated_surprise_removal():
                    signal_session_dead(true)
                    return -ENODEV
                st = atomic_read_acquire(&session_state)
                if st != SESSION_ALIVE:
                    return session_dead_rc(st)
                if time_after_eq(jiffies, deadline):
                    return -ETIMEDOUT          // T2 flush incomplete; plain retry forbidden — caller MUST reset/quarantine per §3.9.1
                cpu_relax()                    // or bounded usleep_range backoff
                continue
            break
        st = atomic_read_acquire(&session_state)
        if st != SESSION_ALIVE:
            return session_dead_rc(st)
        if state != UNCP_W1_DEV_STATE_ACTIVE:
            signal_session_dead(false)
            return session_dead_rc(atomic_read_acquire(&session_state))
        release_response_slots(drained)        // safe after T2 flush; non-coherent syncs + mb() + store FREE
        now = jiffies                          // single read prevents unsigned underflow
        if time_after_eq(now, deadline):
            return -ETIMEDOUT
        remaining = deadline - now             // mathematically > 0 and <= msecs_to_jiffies(600000U) < MAX_JIFFY_OFFSET
        wait_rc = wait_event_timeout(resp_wq,
            atomic_read(&resp_irq_seen) != 0 || atomic_read_acquire(&session_state) != SESSION_ALIVE,
            remaining)
        st = atomic_read_acquire(&session_state)
        if wait_rc == 0 and st == SESSION_ALIVE:
            drained = collect_response_slots()
            st = atomic_read_acquire(&session_state)
            if st != SESSION_ALIVE:
                return session_dead_rc(st)
            release_response_slots(drained)
            return work_done() ? 0 : -ETIMEDOUT

event_consumer_loop():                         // symmetric listener; idle wait never times out with error
    dev_timeout_ms = cached_dev_timeout_ms     // validated 0U < x <= 600000U ms (§3.1 Rule 6)
    glitch_deadline_valid = false
    loop:
        st = atomic_read_acquire(&session_state)
        if st != SESSION_ALIVE:
            return session_dead_rc(st)
        state = readl(BAR0 + UNCP_W1_REG_DEV_STATE)
        if state == 0xFFFFFFFFU:
            if corroborated_surprise_removal():
                signal_session_dead(true)
                return -ENODEV
            st = atomic_read_acquire(&session_state)
            if st != SESSION_ALIVE:
                return session_dead_rc(st)
            if !glitch_deadline_valid:
                glitch_deadline = jiffies + msecs_to_jiffies(dev_timeout_ms)
                glitch_deadline_valid = true
            if time_after_eq(jiffies, glitch_deadline):
                signal_session_dead(false)     // no per-request caller; escalate sustained glitch
                return -ETIMEDOUT
            cpu_relax()                        // or bounded usleep_range backoff
            continue
        glitch_deadline_valid = false
        if state != UNCP_W1_DEV_STATE_ACTIVE:
            signal_session_dead(false)
            return session_dead_rc(atomic_read_acquire(&session_state))
        observed = readl(BAR0 + UNCP_W1_REG_DEV_EVENT_EPOCH)
        if observed == 0xFFFFFFFFU:
            if corroborated_surprise_removal():
                signal_session_dead(true)
                return -ENODEV
            recheck = readl(BAR0 + UNCP_W1_REG_DEV_EVENT_EPOCH) // bracketed by MAGIC/Vendor-ID checks
            if recheck == 0xFFFFFFFFU and corroborated_surprise_removal():
                signal_session_dead(true)
                return -ENODEV
            observed = recheck
        drained = collect_event_slots()        // acquire load + dma_rmb(); does NOT store EMPTY yet
        st = atomic_read_acquire(&session_state)
        if st != SESSION_ALIVE:
            return session_dead_rc(st)
        atomic_set(&event_irq_seen, 0)
        smp_mb()
        writel(observed, BAR0 + UNCP_W1_REG_HOST_ARM_EVENT_EPOCH)
        loop:                                  // bounded flush read before releasing event slots
            state = readl(BAR0 + UNCP_W1_REG_DEV_STATE)
            if state == 0xFFFFFFFFU:
                if corroborated_surprise_removal():
                    signal_session_dead(true)
                    return -ENODEV
                st = atomic_read_acquire(&session_state)
                if st != SESSION_ALIVE:
                    return session_dead_rc(st)
                if !glitch_deadline_valid:
                    glitch_deadline = jiffies + msecs_to_jiffies(dev_timeout_ms)
                    glitch_deadline_valid = true
                if time_after_eq(jiffies, glitch_deadline):
                    signal_session_dead(false)
                    return -ETIMEDOUT
                cpu_relax()                    // or bounded usleep_range backoff
                continue
            glitch_deadline_valid = false
            break
        st = atomic_read_acquire(&session_state)
        if st != SESSION_ALIVE:
            return session_dead_rc(st)
        if state != UNCP_W1_DEV_STATE_ACTIVE:
            signal_session_dead(false)
            return session_dead_rc(atomic_read_acquire(&session_state))
        release_event_slots(drained)           // safe after T2 flush; mb() + store EMPTY (§3.8)
        wait_event(event_wq,
            atomic_read(&event_irq_seen) != 0 || atomic_read_acquire(&session_state) != SESSION_ALIVE)
```

_Intentional timeout-signaling asymmetry & transient glitch scope:_ On sustained uncorroborated `0xFFFFFFFFU` past `cached_dev_timeout_ms`, `resp_consumer_loop()` returns `-ETIMEDOUT` without calling `signal_session_dead(false)` so the submitting caller applies §3.9.1 (quiesce/reset/FLR/IOMMU quarantine — plain retry after an incomplete-`T2` `-ETIMEDOUT` where `drained` slots were left unreleased is **forbidden**), whereas `event_consumer_loop()` has no per-request caller and therefore calls `signal_session_dead(false)` and returns `-ETIMEDOUT` to unblock teardown. For epoch reads, the `MAGIC`/Vendor-ID-bracketed `recheck` filters single-read transient `0xFFFFFFFFU` epoch glitches while allowing a genuinely live epoch equal to `0xFFFFFFFFU` to proceed without stalling or returning false `-ENODEV` (sustained multi-read BAR0 corruption while `UNCP_W1_REG_MAGIC` remains valid falls outside single-read transient glitch recovery).

**Polling mode:** When `UNCP_W1_REG_BOOT_MSIX_RESP == UNCP_W1_MSIX_DISABLED`, omit `UNCP_W1_REG_HOST_ARM_RESP_EPOCH` writes and `wait_event_timeout`; repeat the `UNCP_W1_REG_DEV_STATE` check (distinguishing corroborated `SESSION_LINK_LOST` from transient `0xFFFFFFFFU` glitches) + `collect_response_slots()` + immediate `release_response_slots(drained)` (when `atomic_read_acquire(&session_state) == SESSION_ALIVE`) with bounded backoff (`cpu_relax()` / `usleep_range`) until `work_done()`, `atomic_read_acquire(&session_state) != SESSION_ALIVE`, or `deadline` (from `cached_dev_timeout_ms`) elapses (on expiry, caller applies §3.9.1). Symmetrically, when `UNCP_W1_REG_BOOT_MSIX_EVENT == UNCP_W1_MSIX_DISABLED`, omit `UNCP_W1_REG_HOST_ARM_EVENT_EPOCH` writes and poll `UNCP_W1_REG_DEV_STATE` + `collect_event_slots()` + immediate `release_event_slots(drained)` (when `atomic_read_acquire(&session_state) == SESSION_ALIVE`) with bounded backoff until `atomic_read_acquire(&session_state) != SESSION_ALIVE` or teardown (no idle timeout error; sustained uncorroborated `0xFFFFFFFFU` expiry past `cached_dev_timeout_ms` calls `signal_session_dead(false)` and returns `-ETIMEDOUT`).

Any teardown path marking the session dead **must** call `signal_session_dead(...)` (`atomic_fetch_or(&session_state, SESSION_DEAD_IO | (is_link_lost ? SESSION_LINK_LOST : 0U)); wake_up(&resp_wq); wake_up(&event_wq);`) so the sticky `SESSION_LINK_LOST` bit cannot be lost under concurrent callers on weakly ordered hosts and both consumers unblock promptly.

**Correctness / lost-wakeup-freedom proof sketch:**

- **Case A (Completion before arm write):** By Invariant 2, when `UNCP_W1_REG_HOST_ARM_RESP_EPOCH = observed` (or `UNCP_W1_REG_HOST_ARM_EVENT_EPOCH = observed`) lands, the device sees `cur >= E_new != observed` and triggers MSI-X immediately, setting `resp_irq_seen = 1` (or `event_irq_seen = 1`) and waking `resp_wq` (or `event_wq`).
- **Case B (Completion after arm write):** By Invariant 2, after incrementing `UNCP_W1_REG_DEV_RESP_EPOCH` (or `UNCP_W1_REG_DEV_EVENT_EPOCH`) to `E_new`, the device reads the matching `UNCP_W1_REG_HOST_ARM_RESP_EPOCH` (or `UNCP_W1_REG_HOST_ARM_EVENT_EPOCH`) `== observed`, sees `E_new != observed`, and triggers MSI-X, setting the channel's `*_irq_seen = 1` and waking its waitqueue.
- **Case C (MSI-X arrives between `writel` and wait):** Because `atomic_set(&resp_irq_seen, 0); smp_mb();` (or `event_irq_seen`) precedes `writel`, the ISR's `atomic_set(&*_irq_seen, 1)` cannot be lost; `wait_event_timeout` / `wait_event` observes `*_irq_seen != 0` immediately without sleeping.
- **Wraparound bound (preemption-safe via deferred release):** Let `T1` be `observed = readl(BAR0 + UNCP_W1_REG_DEV_*_EPOCH)` and `T2` be the completion of the flushing `readl(BAR0 + UNCP_W1_REG_DEV_STATE)` after `writel(observed, BAR0 + UNCP_W1_REG_HOST_ARM_*_EPOCH)`. Because only the single serialized per-channel consumer writes `UNCP_W1_SLOT_STATE_FREE` / `UNCP_W1_EVENT_STATE_EMPTY` and it defers releasing all `drained` slots until **after `T2`**, zero slots or events can be recycled during `[T1, T2]`, regardless of arbitrary OS preemption duration or concurrent submitters. Therefore, during `[T1, T2]`, `UNCP_W1_REG_DEV_RESP_EPOCH` can increment by at most `slot_count + 1 <= 4097 ≪ 2^32` (at most `UNCP_W1_MAX_SLOTS_BOUND = 4096` completions plus `1` terminal `UNCP_W1_DEV_STATE_FAULT` transition), and `UNCP_W1_REG_DEV_EVENT_EPOCH` can increment by at most `event_count + 1 <= 1025 ≪ 2^32` (at most `UNCP_W1_MAX_EVENTS_BOUND = 1024` non-dropped events plus `1` terminal `UNCP_W1_DEV_STATE_FAULT` transition; dropped events increment only `UNCP_W1_REG_EVENT_DROPPED`). Consequently, neither 32-bit epoch can wrap back to `observed` inside `[T1, T2]`, and after `T2` the arm comparison has already completed on the endpoint, so any subsequent reuse/completion triggers MSI-X and latches `*_irq_seen = 1`. `UNCP_W1_REG_HOST_POKE_SEQ` remains purely a latency hint.

### 3.8 Platform Memory Ordering & DMA Barrier Contract

`UNCP-W1` **mandates** `dma_alloc_coherent()` (non-cacheable or hardware-coherent DMA) for both `slot_tbl` and `event_tbl` on non-coherent hosts so adjacent 64-byte control records are never corrupted by streaming cacheline clean/invalidate operations. Streaming arenas (`req_arena`, `resp_arena`) are split into separate mappings with `max(UNCP_W1_PAYLOAD_STRIDE_ALIGN, ARCH_DMA_MINALIGN)`-aligned strides to prevent cross-direction sharing on `ARCH_DMA_MINALIGN=128` AArch64 hosts. Where sub-ranges of a single streaming arena mapping are synced, Linux drivers must use `dma_sync_single_range_for_{device,cpu}()`, never `dma_sync_single_for_*()` on an unmapped sub-offset (preserving the single-base contiguous arena addressing contract of §3.3 Rule 7 under SWIOTLB and dynamic IOMMU hosts).

| Transition | Coherent / `dma_alloc_coherent` (`x86_64` / `AArch64`) | Non-Coherent Streaming Arena Rule |
| --- | --- | --- |
| Host `slot FREE -> REQUEST` | Populate `req_arena[i]`; write slot fields (`reserved0..3 = 0`); `dma_wmb()`; `WRITE_ONCE(slot->state, UNCP_W1_SLOT_STATE_REQUEST)`; `wmb()` before `writel(seq, BAR0 + UNCP_W1_REG_HOST_POKE_SEQ)` | Call `dma_sync_single_range_for_device(dev, req_dma, i * req_stride, req_stride, DMA_TO_DEVICE)` **before** `dma_wmb()` and `slot->state = UNCP_W1_SLOT_STATE_REQUEST` (slot itself is coherent) |
| Device `slot REQUEST` consume | Acquire load of `slot->state == UNCP_W1_SLOT_STATE_REQUEST` before reading 64B header; validate header before reading `[0, request_bytes)` | Device invalidates streaming `req_arena[i]` cacheline before payload snapshot if endpoint caches DMA |
| Device `slot REQUEST -> RESPONSE` | Write `resp_arena[i]`; write `response_bytes`; DMA write fence; store `slot->state = UNCP_W1_SLOT_STATE_RESPONSE`; DMA-to-CSR flush (§3.7 Inv. 1); increment `UNCP_W1_REG_DEV_RESP_EPOCH` | Clean/flush streaming `resp_arena[i]` before `slot->state = UNCP_W1_SLOT_STATE_RESPONSE` |
| Host `slot RESPONSE` consume | 32-bit acquire load of `slot->state == UNCP_W1_SLOT_STATE_RESPONSE` (or `READ_ONCE(slot->state) == UNCP_W1_SLOT_STATE_RESPONSE; dma_rmb()`) strictly **before** reading `slot->response_bytes` and `resp_arena[i]` | Call `dma_sync_single_range_for_cpu(dev, resp_dma, i * resp_stride, resp_stride, DMA_FROM_DEVICE)` **before** reading response bytes |
| Host `slot RESPONSE -> FREE` | Finish all reads from `resp_arena[i]`; `mb()` (Outer-Shareable ordering prior loads before releasing to DMA); `WRITE_ONCE(slot->state, UNCP_W1_SLOT_STATE_FREE)` | Call `dma_sync_single_range_for_device(dev, resp_dma, i * resp_stride, resp_stride, DMA_FROM_DEVICE)` and `dma_sync_single_range_for_cpu(dev, req_dma, i * req_stride, req_stride, DMA_TO_DEVICE)` **before** `mb()` and `slot->state = UNCP_W1_SLOT_STATE_FREE` |
| Device `event EMPTY -> DELIVERED` | Write event fields (`event_kind`, `reserved=0`, `session_id`, `event_seq`, `timestamp_ns`, `arg0..3`); DMA write fence; store `event->state = UNCP_W1_EVENT_STATE_DELIVERED`; DMA-to-CSR flush; increment `UNCP_W1_REG_DEV_EVENT_EPOCH` | `event_tbl` is mandatory `dma_alloc_coherent()`; no streaming sync required |
| Host `event DELIVERED -> EMPTY` | `READ_ONCE(event->state) == UNCP_W1_EVENT_STATE_DELIVERED`; `dma_rmb()`; read event fields; finish reads; `mb()`; `WRITE_ONCE(event->state, UNCP_W1_EVENT_STATE_EMPTY)` | `event_tbl` is mandatory `dma_alloc_coherent()`; `UNCP_W1_EVENT_STATE_EMPTY` store is immediately visible to device DMA |

**Hardware prerequisite:** `UNCP_W1_FEAT_ATOMIC_STATE32` asserts aligned 32-bit PCIe reads/writes to host RAM execute without tearing.

### 3.9 Failure, Reset, Surprise Removal & DMA Quiesce

1. **Timeout is not quiesce:** If a request exceeds `UNCP_W1_REG_TIMEOUT_MS`, the host **must not** free or reuse its buffers or region tokens without completing `UNCP_W1_BOOT_CTRL_QUIESCE_DETACH` -> `UNCP_W1_DEV_STATE_IDLE`, `UNCP_W1_BOOT_CTRL_HARD_RESET` / PCIe FLR, or IOMMU quarantine.
2. **Corroborated surprise removal detection:** A BAR0 read returning `0xFFFFFFFFU` **alone** is **not** sufficient to declare disconnect because `UNCP_W1_REG_EVENT_DROPPED` saturates at `0xFFFFFFFFU`, 32-bit epochs wrap through `0xFFFFFFFFU`, and CSPRNG-seeded `UNCP_W1_REG_ACTIVE_SESSION_LO` / `UNCP_W1_REG_ACTIVE_SESSION_HI` may legitimately contain `0xFFFFFFFFU`. Whenever a BAR0 read returns `0xFFFFFFFFU`, the host **must** corroborate with a read of `UNCP_W1_REG_MAGIC` (`!= UNCP_W1_MAGIC`) or PCI config Vendor ID (`== 0xFFFF`). Only upon corroboration does the host disconnect, reject new submissions, fail every pending request at most once with `-ENODEV`, invalidate session tokens, and call `signal_session_dead(true)`.
3. **DMA quiesce invariant:** Mapped DMA buffers (`slot_tbl`, `req_arena`, `resp_arena`, `event_tbl`, and all registered regions) may be unmapped/unpinned **only** when one of the following holds:
   - `UNCP_W1_BOOT_CTRL_QUIESCE_DETACH` completed (`UNCP_W1_REG_BOOT_CONTROL == UNCP_W1_BOOT_CTRL_NOP`, `UNCP_W1_REG_DEV_STATE == UNCP_W1_DEV_STATE_IDLE`) with zero active DMA;
   - `UNCP_W1_BOOT_CTRL_HARD_RESET` completed (`UNCP_W1_REG_BOOT_CONTROL == UNCP_W1_BOOT_CTRL_NOP`, `UNCP_W1_REG_DEV_STATE == UNCP_W1_DEV_STATE_IDLE`, `new_reset_epoch != pre_reset_epoch`);
   - PCIe FLR completed (`UNCP_W1_FEAT_FLR` set, host cleared PCIe Bus Master Enable, FLR completion wait finished, `UNCP_W1_REG_DEV_STATE == UNCP_W1_DEV_STATE_IDLE`, and `new_reset_epoch != pre_reset_epoch`); or
   - The host IOMMU has revoked the device's translation domain and completed IOTLB invalidation.
   - Absent all four guarantees, the driver **retains (quarantines)** the mappings and logs a critical warning.
4. **Cross-session stale protection:** Every replacement session uses a fresh monotonic 64-bit `session_id`; old `session_id`, `request_id`, and `region_token` values are rejected automatically.

### 3.10 Complete Normative Constants, Encodings & Struct Layouts

**All 80 scalar constants & bitfields (full canonical `UNCP_W1_*` names; `38` BAR0 registers + `80` scalar constants = `118` protocol macros):**

- Discovery & alignment (17): `UNCP_W1_PCIE_CLASS_ACCEL = 0x120000U`, `UNCP_W1_VSEC_EXT_CAP_ID = 0x000BU`, `UNCP_W1_VSEC_EXT_CAP_ID_MASK = 0x0000FFFFU` (`15:0`), `UNCP_W1_VSEC_HDR_ID_MASK = 0x0000FFFFU` (`15:0`), `UNCP_W1_VSEC_HDR_REV_SHIFT = 16U` (`19:16`), `UNCP_W1_VSEC_HDR_LEN_SHIFT = 20U` (`31:20`), `UNCP_W1_VSEC_ID = 0x5557U`, `UNCP_W1_VSEC_REV = 1U`, `UNCP_W1_VSEC_LEN = 24U`, `UNCP_W1_VSEC_BAR_MASK = 0x00000007U` (`2:0`), `UNCP_W1_MAGIC = 0x31575055U`, `UNCP_W1_PROTO_VERSION = 0x00010000U`, `UNCP_W1_PROTO_MAJOR_SHIFT = 16U` (`31:16`), `UNCP_W1_PROTO_MINOR_MASK = 0x0000FFFFU` (`15:0`), `UNCP_W1_BAR0_SIZE = 0x1000U`, `UNCP_W1_WINDOW_ALIGN = 0x1000U`, `UNCP_W1_PAYLOAD_STRIDE_ALIGN = 128U`.
- Feature bits for `UNCP_W1_REG_FEATURES` (5): `UNCP_W1_FEAT_ATOMIC_STATE32 = (1U << 0)`, `UNCP_W1_FEAT_MSIX = (1U << 1)`, `UNCP_W1_FEAT_FLR = (1U << 2)`, `UNCP_W1_FEAT_TUNNELED_LINK = (1U << 3)`, `UNCP_W1_FEAT_COHERENT_DMA = (1U << 4)`.
- Capacity bounds for `UNCP_W1_REG_LIMITS_SLOTS` (5): `UNCP_W1_LIMITS_MAX_SLOTS_MASK = 0x0000FFFFU` (`15:0`), `UNCP_W1_LIMITS_MAX_EVENTS_SHIFT = 16U` (`31:16`), `UNCP_W1_LIMITS_MAX_EVENTS_MASK = 0xFFFF0000U` (`31:16`), `UNCP_W1_MAX_SLOTS_BOUND = 4096U`, `UNCP_W1_MAX_EVENTS_BOUND = 1024U`.
- Device states for `UNCP_W1_REG_DEV_STATE` (5): `UNCP_W1_DEV_STATE_OFFLINE = 0U`, `UNCP_W1_DEV_STATE_IDLE = 1U`, `UNCP_W1_DEV_STATE_ACTIVE = 2U`, `UNCP_W1_DEV_STATE_QUIESCING = 3U`, `UNCP_W1_DEV_STATE_FAULT = 4U`.
- Fault reasons for `UNCP_W1_REG_FAULT_REASON` (7): `UNCP_W1_FAULT_NONE = 0U`, `UNCP_W1_FAULT_BOOTSTRAP_INVALID = 1U`, `UNCP_W1_FAULT_SLOT_PROTOCOL = 2U`, `UNCP_W1_FAULT_DMA_FAULT = 3U`, `UNCP_W1_FAULT_WATCHDOG = 4U`, `UNCP_W1_FAULT_HW_INTERNAL = 5U`, `UNCP_W1_FAULT_POWER_LOSS = 6U`.
- Bootstrap & MSI-X (5): `UNCP_W1_MSIX_DISABLED = 0xFFFFFFFFU`, `UNCP_W1_BOOT_CTRL_NOP = 0U`, `UNCP_W1_BOOT_CTRL_ATTACH_SESSION = 1U`, `UNCP_W1_BOOT_CTRL_QUIESCE_DETACH = 2U`, `UNCP_W1_BOOT_CTRL_HARD_RESET = 3U`.
- Slots (4): `UNCP_W1_SLOT_FORMAT_V1 = 1U`, `UNCP_W1_SLOT_STATE_FREE = 0U`, `UNCP_W1_SLOT_STATE_REQUEST = 1U`, `UNCP_W1_SLOT_STATE_RESPONSE = 2U`.
- Request kinds (10): `UNCP_W1_KIND_PING = 0x0001U`, `UNCP_W1_KIND_QUERY_INFO = 0x0002U`, `UNCP_W1_KIND_REGION_REGISTER = 0x0003U`, `UNCP_W1_KIND_REGION_UNREGISTER = 0x0004U`, `UNCP_W1_KIND_CANCEL_REQUEST = 0x0005U`, `UNCP_W1_KIND_CONTEXT_CREATE = 0x0010U`, `UNCP_W1_KIND_CONTEXT_DESTROY = 0x0011U`, `UNCP_W1_KIND_EXEC_COMMAND = 0x0020U`, `UNCP_W1_KIND_POWER_CONTROL = 0x0030U`, `UNCP_W1_KIND_TELEMETRY_READ = 0x0031U`.
- Response outcomes (13): `UNCP_W1_OUTCOME_OK = 0U`, `UNCP_W1_OUTCOME_ERR_BAD_FORMAT = 1U`, `UNCP_W1_OUTCOME_ERR_UNKNOWN_KIND = 2U`, `UNCP_W1_OUTCOME_ERR_BAD_LENGTH = 3U`, `UNCP_W1_OUTCOME_ERR_BAD_SESSION = 4U`, `UNCP_W1_OUTCOME_ERR_BAD_REGION = 5U`, `UNCP_W1_OUTCOME_ERR_ACCESS_DENIED = 6U`, `UNCP_W1_OUTCOME_ERR_OUT_OF_RANGE = 7U`, `UNCP_W1_OUTCOME_ERR_NO_RESOURCES = 8U`, `UNCP_W1_OUTCOME_ERR_BUSY = 9U`, `UNCP_W1_OUTCOME_ERR_CANCELLED = 10U`, `UNCP_W1_OUTCOME_ERR_DEVICE_FAULT = 11U`, `UNCP_W1_OUTCOME_ERR_EXEC_FAILED = 12U`.
- Region access bits (2): `UNCP_W1_REGION_ACCESS_DEV_READ = (1U << 0)`, `UNCP_W1_REGION_ACCESS_DEV_WRITE = (1U << 1)`.
- Events (7): `UNCP_W1_EVENT_STATE_EMPTY = 0U`, `UNCP_W1_EVENT_STATE_DELIVERED = 1U`, `UNCP_W1_EVENT_HEALTH_WARNING = 1U`, `UNCP_W1_EVENT_THERMAL_THROTTLE = 2U`, `UNCP_W1_EVENT_POWER_LIMIT_CHANGE = 3U`, `UNCP_W1_EVENT_CONTEXT_FAULT = 4U`, `UNCP_W1_EVENT_SESSION_FAULT = 5U`.

**All 9 wire structures (43 fields total, zero implicit padding, little-endian):**

| Struct (Size, Align) | Fields (`@offset name: type (bytes)`) |
| --- | --- |
| `struct uncp_w1_vsec` (24B, 4) | `@0 ext_cap_hdr: uint32_t (4)`, `@4 vsec_hdr: uint32_t (4)`, `@8 magic: uint32_t (4)`, `@12 proto_version: uint32_t (4)`, `@16 bar_and_flags: uint32_t (4)`, `@20 window_offset: uint32_t (4)` |
| `struct uncp_w1_slot` (64B, 8) | `@0 state: uint32_t (4)`, `@4 format: uint16_t (2)`, `@6 kind: uint16_t (2)`, `@8 session_id: uint64_t (8)`, `@16 request_id: uint64_t (8)`, `@24 request_bytes: uint32_t (4)`, `@28 response_bytes: uint32_t (4)`, `@32 reserved0: uint64_t (8)`, `@40 reserved1: uint64_t (8)`, `@48 reserved2: uint64_t (8)`, `@56 reserved3: uint64_t (8)` |
| `struct uncp_w1_resp_hdr` (24B, 8) | `@0 session_id: uint64_t (8)`, `@8 request_id: uint64_t (8)`, `@16 outcome: uint32_t (4)`, `@20 detail_code: uint32_t (4)` |
| `struct uncp_w1_region_extent` (16B, 8) | `@0 dma_addr: uint64_t (8)`, `@8 byte_len: uint64_t (8)` |
| `struct uncp_w1_region_reg_req` (16B, 4) | `@0 access_flags: uint32_t (4)`, `@4 context_id: uint32_t (4)`, `@8 extent_count: uint32_t (4)`, `@12 reserved: uint32_t (4)` |
| `struct uncp_w1_region_reg_resp` (16B, 8) | `@0 region_token: uint64_t (8)`, `@8 total_bytes: uint64_t (8)` |
| `struct uncp_w1_region_unreg_req` (8B, 8) | `@0 region_token: uint64_t (8)` |
| `struct uncp_w1_region_slice` (24B, 8) | `@0 region_token: uint64_t (8)`, `@8 byte_offset: uint64_t (8)`, `@16 byte_len: uint64_t (8)` |
| `struct uncp_w1_event_slot` (64B, 8) | `@0 state: uint32_t (4)`, `@4 event_kind: uint16_t (2)`, `@6 reserved: uint16_t (2)`, `@8 session_id: uint64_t (8)`, `@16 event_seq: uint64_t (8)`, `@24 timestamp_ns: uint64_t (8)`, `@32 arg0: uint64_t (8)`, `@40 arg1: uint64_t (8)`, `@48 arg2: uint64_t (8)`, `@56 arg3: uint64_t (8)` |

## 4. Five-Axis Architecture Evaluation Matrix

| Option | Hardware efficiency | Complexity | Maintainability | Real-time behavior | Safety / robustness |
| --- | --- | --- | --- | --- | --- |
| **Option 1: MMIO mailbox only** | Problem: requires multiple high-latency PCIe MMIO transactions per command and cannot batch concurrent requests efficiently. | Good: smallest register state machine and no host slot table synchronization. | Trade-off: simple initially, but forces a redesign as soon as DMA throughput or concurrency matters. | Unknown: MMIO latency across tunneled PCIe is unmeasured. | Trade-off: fewer shared-memory states, but timeout, reset, and surprise removal still require quiesce logic. |
| **Option 2: Paired SQ/CQ rings + doorbell stride array** | Unknown: no hardware measurement proving dual rings beat fixed slots for AI batch workloads. | Problem: requires head/tail wraparound, phase bits, chained SGL parsing, admin/IO queue creation, and stride arithmetic. | Problem: high structural similarity to NVMe (`UNCP-NVMe.md`) creates unresolved provenance and maintenance burden. | Unknown: tail-latency jitter unmeasured on hardware. | Trade-off: mature industry pattern conceptually, but queue-wrap and chaining expand the malformed-input attack surface. |
| **Option 3: 64B coherent slots + split arenas + 0x0100..0x04FF BAR0 + epoch arming (Selected)** | Unknown: DMA and cacheline ping-pong cost (including 128B coherent-line sharing between adjacent 64B slots) requires real-hardware measurement. | Trade-off: introduces explicit bootstrap handshake, epoch-arming serialization, coherent control tables, and region refcounting. | Good: clean separation from compute payloads, zero numeric/semantic NVMe overlap, canonical three-way provenance enforcement. | Trade-off: bounded slot count and coalesced epoch interrupts avoid unbounded queues; WCET unmeasured on hardware. | Good: coherent 64B slots, `max(128, ARCH_DMA_MINALIGN)`-aligned split directional arenas, header-before-payload snapshotting, corroborated surprise removal, atomic region refcounting, and explicit quiesce rules. |

**Hardware abandonment criterion & Phase 3 evaluation protocol:** Revisit or abandon Option 3 in favor of a revised transport if physical-hardware evaluation on identical negotiated PCIe link generation/speed, link width, `MaxPayloadSize` (`MPS`), `MaxReadReqSize` (`MRRS`), and Read Completion Boundary (`RCB`, `64 B` or `128 B`) triggers **either** pre-registered condition across the `n >= 10` independent runs defined below: (a) **single-command latency:** at queue depth `QD = 1` and any matched sweep payload size (measured separately in each supported direction), comparing Option 3 separately against each supported baseline (`Option 1` where the payload fits Option 1's MMIO mailbox, and `Option 2` at all sweep payload sizes), Option 3's across-run sample median of per-run `p50` **or** across-run sample median of per-run `p99` exceeds `2.0x` that baseline's corresponding across-run sample median; or (b) **sustained unidirectional DMA bandwidth:** at peak swept queue depth `q_max = min(256, max_slots)` on registered buffers aligned to `max(4096, MPS, RCB)`, evaluated **separately** for unidirectional `UNCP_W1_REGION_ACCESS_DEV_WRITE` (`D2H`, posted `MWr` TLPs on the upstream `D2H` simplex lane) and unidirectional `UNCP_W1_REGION_ACCESS_DEV_READ` (`H2D`, payload-carrying `CplD` TLPs on the downstream `H2D` simplex lane), Option 3's across-run sample median sustained payload throughput fails to reach `>= 70%` of that direction's strict idealized unidirectional PCIe link payload ceiling `ceiling_dir` for **either** direction on **either** `1 MiB` **or** `4 MiB` registered-region transfers. For non-FLIT PCIe Gen1–Gen5, define `ceiling_dir = R_raw * eta_enc * (P_dir / (P_dir + H_hdr + B_prefix + B_ecrc + B_frame))`, where `P_dir = MPS` for `D2H` `MWr` and `P_dir = min(MPS, MRRS)` for `H2D` `CplD`, `R_raw = width * lane_rate_bps / 8` (bytes/s per simplex direction), `eta_enc = 8/10` (Gen1/Gen2 `8b/10b`) or `128/130` (Gen3–Gen5 `128b/130b`), `B_frame = 8` (`1 B STP + 2 B Seq + 4 B LCRC + 1 B END`, Gen1/Gen2 `8b/10b`; `4 B STP [incl. 12-bit SeqNum + 4-bit FCRC] + 4 B LCRC`, Gen3–Gen5 `128b/130b` non-FLIT), `H_hdr = 16` (`4DW`, or `12` if `< 4 GiB` `3DW` verified on trace) for `D2H` `MWr` and `H_hdr = 12` (`3DW`) for `H2D` `CplD`, `B_ecrc = 4` if ECRC (`TD=1`) is enabled else `0`, and `B_prefix` is the active TLP prefix length (`0` when absent). This primary denominator sets `f_skp = 0` and `f_dllp = 0` (preventing generous SKP/DLLP allowances from deflating `ceiling_dir`; measured SKP/DLLP overhead and, for `DEV_READ`, opposite-direction `D2H` `MRd` overhead plus `RTT`/max-outstanding-tag read-pipeline headroom are logged separately as diagnostics — because PCIe is dual-simplex, `MRd` TLPs traverse the upstream `D2H` lane and are **never** subtracted from `ceiling_H2D`). For PCIe Gen6 (`64 GT/s`) `256 B` FLIT mode, replace the Gen1–Gen5 equation before running Gate 3 with the PCIe Base 6.0 `256 B` FLIT payload fraction (`236 B` TLP bytes, `6 B` DLP, `8 B` CRC, `6 B` FEC) minus the exact TLP/OHC header bytes per FLIT. Unaligned transfers incur additional `RCB` splits and are excluded from the `ceiling_dir` `q_max` check (report separately if tested). For uncertainty reporting (without claiming family-wise control across the full sweep grid), flag a latency pair **inconclusive** pending larger `n` whenever `[L_opt3, U_opt3]` overlaps `[2.0 * L_base, 2.0 * U_base]` using per-arm exact binomial order-statistic CIs at `>= 97.5%` (yielding `>= 95%` per-pair joint coverage by union bound; at `n = 10`, `k = 2` yields `97.85%` per arm and `>= 95.70%` per pair; for `n = 12`, `k = 2` yields `99.37%` per arm), and flag a directional bandwidth point **inconclusive** pending larger `n` whenever `0.70 * ceiling_dir` lies inside its single-arm `>= 95%` exact binomial order-statistic CI `[L_bw, U_bw]`.

- **Sweep matrix (non-truncated operating range):** Evaluate Option 1, Option 2, and Option 3 across payload sizes `{64 B, 256 B, 1 KiB, 4 KiB, 64 KiB, 256 KiB, 512 KiB, 1 MiB, 4 MiB}` and the deduplicated sorted queue-depth set `{q in {1, 4, 16, 64, 256} : q <= max_slots} ∪ {min(256, max_slots)}` (where `max_slots = UNCP_W1_REG_LIMITS_SLOTS & UNCP_W1_LIMITS_MAX_SLOTS_MASK`; Option 1 evaluated at queue depth `1` and max payload supported by its MMIO mailbox, documented explicitly). **Baseline tuning parity:** Run all three options with identical host CPU pinning, IRQ affinity, DMA buffer alignment (`max(4096, MPS, RCB)`), and pre-registered bulk buffers (where applicable); match `Option 2` notification mode (MSI-X or polling), IRQ coalescing, and doorbell batching/shadow doorbells to the best setting tuned over the same sweep grid (reporting settings explicitly), and run `Option 1` at the widest supported MMIO transfer width with polling matched to its mailbox design. **Inline-vs-registered boundary:** let `max_inline_bytes = min(align_down(UNCP_W1_REG_MAX_REQ_BYTES, stride_align), align_down(UNCP_W1_REG_MAX_RESP_BYTES, stride_align) - 24U, 4096U)` (equivalently `min(req_stride, resp_stride - 24U, 4096U)` at maximum legal `stride_align`-aligned strides per §3.3 Rule 4; §3.1 Rule 6 guarantees both register maxima are `>= stride_align >= 128U > 24U`, so `align_down(..., stride_align) - 24U >= 104U` never underflows). Every sweep payload `<= max_inline_bytes` runs inline via `req_arena` / `resp_arena`, and every sweep payload `> max_inline_bytes` runs via registered bulk regions (`UNCP_W1_KIND_REGION_REGISTER`), leaving zero payload sizes unclassified and guaranteeing every inline payload satisfies `payload <= req_stride` and `payload + 24U <= resp_stride`. Evaluating the `4 KiB` inline-vs-registered crossover point (running `4 KiB` in both modes) requires a device configuration with `UNCP_W1_REG_MAX_REQ_BYTES >= 4096U` and `UNCP_W1_REG_MAX_RESP_BYTES >= align_up(4096U + 24U, stride_align)` (`4224U` at `128 B` alignment).
- **Statistical methodology (Gate 3 hardware runs):** Per operating point, execute `n >= 10` independent runs, each with `>= 1,000` warmup iterations followed by `>= 10,000` measured iterations (`>= 100` non-overlapping `100`-iteration blocks per run). **Failed-run treatment:** Crashed, hung, timed-out (`-ETIMEDOUT`), or `UNCP_W1_DEV_STATE_FAULT` runs are **never** silently dropped or replaced to reach `n = 10` passing runs; every attempted run is archived (§6) with `failed_runs / total_attempted` reported, and any non-zero `failed_runs` fails that operating point (blocking Gate 3 pass until root-caused, fixed, and re-run as a new archived series). Report two distinct, non-conflated summaries:
  - **Within-run uncertainty:** For each run independently (never pooled across runs, never naive i.i.d. per-iteration resampling), report `p50`, `p99`, and `95%` **percentile** bootstrap confidence intervals (`1,000` resamples, PRNG seed `2026`, `2.5th` / `97.5th` percentiles) over that run's non-overlapping `100`-iteration blocks to preserve temporal autocorrelation.
  - **Across-run summary and exact `>= 95%` CI:** Aggregate across the `n >= 10` independent runs using each run's `p50` and `p99` quantiles (explicitly reporting all per-run values, sample median, IQR, and min–max — never pooling raw iterations across runs). For the population median of per-run `p50` and per-run `p99`, report the **exact distribution-free binomial order-statistic interval** `[X_(k), X_(n+1-k)]`, choosing the largest symmetric integer `k >= 1` satisfying `1 - 2 * sum_{j=0}^{k-1} C(n, j) / 2^n >= 0.95` (at `n = 10`, `k = 2` yields `[X_(2), X_(9)]` with exact coverage `1 - 22/1024 = 97.85%`, avoiding small-`n` percentile bootstrap under-coverage and duplicate-multiset collapse).

**Component Ablation Ladder (Phase 3 / Gate 3):**

| Ablation Variant | Isolated Factor Changed | Expected Mechanism & Metric |
| --- | --- | --- |
| `ABL-0` (Baseline Option 3) | Full Option 3 (`UNCP_W1_REG_HOST_POKE_SEQ` enabled, MSI-X epoch arming, `64 B` slot stride) | Reference latency (`p50`/`p99`) and sustained throughput |
| `ABL-1` (No poke hint) | Disable `UNCP_W1_REG_HOST_POKE_SEQ` writes (device polls `slot_tbl`) | Isolates marginal latency/CPU-overhead contribution of `UNCP_W1_REG_HOST_POKE_SEQ` |
| `ABL-2` (Polling mode) | Set `UNCP_W1_REG_BOOT_MSIX_RESP = UNCP_W1_MSIX_DISABLED` and `UNCP_W1_REG_BOOT_MSIX_EVENT = UNCP_W1_MSIX_DISABLED` | Isolates MSI-X epoch-arming vs polling tail latency and host CPU utilization |
| `ABL-3c` (Matched-footprint control) | Realized on the frozen `UNCP-W1` ABI with `2 * N` slots (`N = min(q_max, floor(min(max_slots, UNCP_W1_MAX_SLOTS_BOUND) / 2))`), submitting only on contiguous indices `0, 1, ..., N - 1` (`64 B` active stride; unused slots `N..2N-1` remain `UNCP_W1_SLOT_STATE_FREE`). Marked `NOT_APPLICABLE` if `min(max_slots, UNCP_W1_MAX_SLOTS_BOUND) < 4` (`N < 2`, where only one slot would be active) | Matched `2 * N` slot-scan and `2x` arena-footprint control: `ABL-3c` vs `ABL-0` (run at the same active depth `N`) isolates the `2x` scan/arena-span cost |
| `ABL-3` (128B slot stride) | Same `2 * N` slot allocation and active depth `N` as `ABL-3c`, submitting only on even slot indices `0, 2, 4, ..., 2 * (N - 1)` (`128 B` active stride; odd indices remain `UNCP_W1_SLOT_STATE_FREE`; record `abl3_n = N` explicitly when `N < q_max`). Marked `NOT_APPLICABLE` if `min(max_slots, UNCP_W1_MAX_SLOTS_BOUND) < 4` (`N < 2`) | Comparing `ABL-3` vs `ABL-3c` isolates `64 B` vs `128 B` active slot-stride false sharing with **zero** `slot_count` or arena-allocation-span confound (report TLB/prefetch miss counters because even indices also span `2 * stride` in active `req_arena`/`resp_arena` lines) |

## 5. File / Struct / Offset / Bitfield Provenance Contract

Every protocol artifact follows a **true three-way binding** verified deterministically by `scripts/verify_wire_provenance.py`:

1. **C11 ABI header (`include/uncp_abi.h`):** Every `UNCP_W1_*` macro (strictly object-like; zero `#undef`, zero indented/unprefixed/function-like macros, zero quotes inside macro values, zero `typedef`/`union`/`enum`/`static`/`inline`/arrays/bitfields/nested structs; bare `#ifndef`/`#define UNCP_ABI_H` header guard excluded from provenance docstrings), every `struct uncp_w1_*`, and every struct field carries a Doxygen docstring (`/** ... */`) with canonical `Origin`, `PCI-SIG reference` (iff `PCI_SIG_BASELINE`), `Design note`, and `Non-copying confirmation`. Zero `//` or non-Doxygen `/*` comments.
2. **Machine-readable manifest (`docs/uncp-abi-provenance.json`):** Mirrors every file (2), register (38), bitfield/constant (80), struct (9), and field (43) with **exact canonical text equality** against the header docstrings, exact JSON key allowlists, repo-relative `files[]` paths, validated `width_bits`, `access`, `block` (matching offset range), unique 4-byte-aligned offsets `< UNCP_W1_BAR0_SIZE`, and semantically verified `bit_range`.
3. **Markdown spec (`uncp-v1.0.md` §3.2):** Register table parsed and verified bijectively against `docs/uncp-abi-provenance.json` (`symbol`, `offset`, `width_bits`, `access`, `reset`, `block`, `origin`) plus exact reserved-range sentence.
4. **Compiled C11 probe:** Evaluates both struct layouts (`sizeof`, `_Alignof`, field `offsetof`/`sizeof`, zero implicit padding) **and** every `UNCP_W1_*` macro's compiled integer value (catching parenthesized expressions and macro aliases).
5. **Anti-cribbing checks:** Unconditionally bans NVMe register/queue tokens (including `CAP` for all `UNCP_W1_REG_*` and `ORIGINAL_UNCP` symbols), bans all 11 NVMe BAR0 offsets `{0x0000, 0x0008, 0x000C, 0x0010, 0x0014, 0x001C, 0x0020, 0x0024, 0x0028, 0x0030, 0x1000}`, and bans LE/BE NVMe/UNCP magic integers `{0x454D564E, 0x654D564E, 0x4E564D45, 0x4E564D65, 0x50434E55, 0x554E4350}`.

## 6. Governance, Hostile Scientific Review Criteria & Falsification Plan

### Governance and gate policy

- **All findings blocking:** Every `CRITICAL`, `MAJOR`, and **`MINOR`** finding is blocking across Gates 1, 2, and 3. A gate passes only when deterministic enforcement reports `computed_verdict == "PASS"`, `critical == 0`, `major == 0`, and `minor == 0`.
- **Strict gate separation:**
  - **Gate 1 (`reviews/uncp-v1-gate1/`):** Audits **planning and specification ONLY** (`uncp-v1.0.md` and baseline planning/comparison docs). No C headers, scripts, or test code are audited at Gate 1.
  - **Gate 2 (`reviews/uncp-v1-gate2/`):** Audits **implementation ONLY** (`include/uncp_abi.h`, `docs/uncp-abi-provenance.json`, `scripts/verify_wire_provenance.py`, `tests/test_wire_v1_provenance.py`, `Makefile`, `REUSE.toml`, verified absence of the legacy v0.2/v0.3 tree (preserved on the `tainted` branch), and future `M1..M5` source code).
  - **Gate 3:** Audits **results ONLY** (empirical fuzz logs, TSan/litmus runs, fault-injection outputs, end-to-end parity reports, and hardware qualification records). Gate 3 is not executed until Phase 2 produces results.

### Reproducibility & archival plan

- **Pinning requirements (Gate 2 and Gate 3):** Every snapshot must pin Git commit SHA (clean tree preferred; dirty status explicitly recorded), immutable `snapshot_id`, configuration files, `uv.lock` and `pyproject.toml` SHA-256 digests, compiler version (`gcc --version`) and exact compile flags (`-std=c11 -O2 -Wall -Wextra -Werror`), deterministic seed **`2026`** for PRNG, libFuzzer, and bootstrap runs plus the explicit `16`-seed range **`2026..2041`** for the `AC-W1-6` stress harness, fixture SHA-256 digests, and exact execution commands.
- **Archival policy (never delete):** All superseded review rounds (`reviews/wire-v1-gate1/`, `reviews/uncp-v1-gate1/`, `reviews/uncp-v1-gate2/`) and all failed, crashed, or unfavorable Gate 1/2/3 audit attempts and Phase 2/3 fuzz, stress, fault-injection, and parity run outputs **must be archived with status metadata** under `reviews/uncp-v1-gate{1,2,3}/archive/` and never deleted. Removed legacy v0.2/v0.3 files live on the `tainted` branch strictly as historical reference.

### Domain-specific acceptance criteria

| ID | Gate | Criterion & Concrete Threshold | Verification Method |
| --- | --- | --- | --- |
| `AC-W1-1` | Gate 2 (Impl) | 100% bijective three-way provenance coverage across `include/uncp_abi.h` (`118` `UNCP_W1_*` protocol macros excluding bare include guard `UNCP_ABI_H`, `9` structs, `43` fields), `docs/uncp-abi-provenance.json`, and §3.2 table (`38` registers); exact canonical text equality; `0` `COMPAT_SHIM`; `0` `copied_from_commercial_standard != false`; `0` `//` or non-Doxygen `/*` comments; `0` orphaned docstrings. | `uv run scripts/verify_wire_provenance.py` exit 0 |
| `AC-W1-2` | Gate 2 (Impl) | Compiled C11 `sizeof`/`_Alignof`/`offsetof` probe and macro-value probe match `docs/uncp-abi-provenance.json` with `0` mismatches across all 9 structs, 43 fields, and 118 macros; zero implicit padding bytes; intact little-endian compile guard and `52` `_Static_assert`s. | `uv run scripts/verify_wire_provenance.py` exit 0 |
| `AC-W1-3` | Gate 1 (Plan) / Gate 2 (Impl) | Zero numeric or semantic register-offset overlap with the 11 NVMe BAR0 offsets `{0x0000, 0x0008, 0x000C, 0x0010, 0x0014, 0x001C, 0x0020, 0x0024, 0x0028, 0x0030, 0x1000}` and the legacy v0.3 `include/uncp_abi.h` on the `tainted` branch; zero structural collisions with `UNCP-NVMe.md` elements 1-38; legacy 20-byte non-NVMe `uncp_vsec` prefix (`0..19`) explicitly disclosed in §3.1 and header docstring. | Planning check (Gate 1) + `scripts/verify_wire_provenance.py` (Gate 2) |
| `AC-W1-4` | Gate 2 (Impl) | Disconfirming mutation suite in `tests/test_wire_v1_provenance.py` catches all `36` negative adversarial defects (`37` total tests including positive `test_real_uncp_w1_provenance_passes`): (1) missing field entry, (2) `copied_from_commercial_standard: true`, (3) `COMPAT_SHIM` origin, (4) missing `pci_sig_reference`, (5) injected NVMe `NSSR`, (6) mismatched struct offset, (7) unprefixed `#define` and `typedef` SQE, (8) indented `#define` `NSSR`, (9) parenthesized NVMe magic, (10) renamed NVMe offset `0x0014` and duplicate offset, (11) indented SGL array struct, (12) corrupted §3.2 markdown table, (13) function-like doorbell macro, (14) corrupted manifest metadata, (15) `typedef` fake CQE, (16) `static inline` encoder, (17) macro alias to `UNCP_W1_BAR0_SIZE` `0x1000`, (18) mismatched `pci_sig_reference` and design-note drift, (19) `#undef` override, (20) same-line docstring + NVMe `#define`, (21) same-line docstring + `#undef`/redef, (22) same-line docstring + `#include <stdlib.h>`, (23) same-line docstring + function-like doorbell macro, (24) `_Static_assert`-sandwiched `static inline`, (25) disabled endian guard, (26) disabled `_Static_assert` guard, (27) corrupted §3.2 reset value, (28) extra unbackticked §3.2 table row, (29) corrupted §3.2 reserved-range sentence, (30) manifest `bit_range` semantic mismatch, (31) duplicate manifest `files[]` entry, (32) duplicate docstring tag, (33) string-literal `"/**"` docstring bypass, (34) orphaned docstring and indented `_Static_assert`, (35) exact spec reset / shift range / extra JSON key check, (36) deleted endian guard. | `uv run pytest -p no:cacheprovider tests/test_wire_v1_provenance.py -v` exit 0 |
| `AC-W1-5` | Gate 2 (Impl) / Gate 3 (Results) | Pure-C `UNCP-W1` validator/codec handles malformed lengths, truncated `0..15B` `UNCP_W1_KIND_REGION_REGISTER` (`UNCP_W1_OUTCOME_ERR_BAD_LENGTH` before reading header fields), `request_bytes > req_stride` (header-only pre-validation snapshot), integer overflow in stride/extent arithmetic, `dma_addr==0`, intra-region/cross-token/control-plane-aliasing extents, duplicate in-flight `request_id`, `slot.state >= 3`, nonzero reserved fields, unauthorized/zero-length slices, multi-slice refcount rollback on slice `k` failure/saturation, invalid `caller_context_id`, `UNCP_W1_KIND_CONTEXT_DESTROY` with `target_ctx == 0` / unknown / live private regions / in-flight shared-region `UNCP_W1_KIND_EXEC_COMMAND`, `UNCP_W1_EVENT_STATE_DELIVERED` at `event_seq == UINT64_MAX`, and `UNCP_W1_KIND_REGION_UNREGISTER` races (ASan/UBSan/libFuzzer clean, `-seed=2026`, `>= 1M` execs/target, corpus pinned). | Deferred (`M1`: impl -> Gate 2, fuzz results -> Gate 3) |
| `AC-W1-6` | Gate 2 (Impl) / Gate 3 (Results) | Lost-wakeup race stress test and TSan/litmus model test run polling and epoch-arming modes across `>= 100,000` interleaved completions/events spanning `>= 16` distinct randomized schedules (seeds `2026..2041`) — including out-of-order slot completions, error completions, `UNCP_W1_DEV_STATE_FAULT` with full event table, `UNCP_W1_REG_DEV_STATE != UNCP_W1_DEV_STATE_ACTIVE`, hung `UNCP_W1_DEV_STATE_ACTIVE` timeout test returning `-ETIMEDOUT` in `resp_consumer_loop()`, DMA-to-CSR reordering, `CONFIG_DMA_API_DEBUG`-equivalent paired syncs and pre-map zeroing ownership checks, and 128B-cacheline non-coherent arena simulation — with `0` lost wakeups, `0` hangs, `0` cacheline clobbers, and `0` duplicate completions. | Deferred (`M2`/`M3`: impl -> Gate 2, stress results -> Gate 3) |
| `AC-W1-7` | Gate 2 (Impl) / Gate 3 (Results) | Corroborated surprise removal, healthy `0xFFFFFFFFU` non-disconnect regression (`UNCP_W1_REG_EVENT_DROPPED` saturation, epoch wrap, `UNCP_W1_REG_ACTIVE_SESSION_LO = 0xFFFFFFFFU` and `UNCP_W1_REG_ACTIVE_SESSION_HI = 0xFFFFFFFFU`), transient non-disconnect `0xFFFFFFFFU` link glitch test (bounded backoff without busy-spin), FLR invoked when `UNCP_W1_REG_RESET_EPOCH == 0` (and wrap from `0xFFFFFFFFU -> 0U`), failed reset, and mid-flight disconnect fault-injection tests confirm zero false `-ENODEV` on healthy states, exact once-per-request `-ENODEV` on real removal, and zero unquiesced DMA unmaps. | Deferred (`M2`/`M3`: impl -> Gate 2, fault results -> Gate 3) |
| `AC-W1-8` | Gate 3 (Results) | End-to-end `UNCP-W1` runtime parity matches reference outputs with zero silent fallback to legacy v0.2/v0.3 transport, plus explicit disclaimer separating QEMU evidence from physical PCIe/IOMMU/weak-memory hardware qualification and §4 hardware abandonment criterion, baseline sweep, statistical CI, and ablation ladder (`ABL-0..ABL-3`, including `ABL-3c`) checks when silicon is available. | Deferred to Gate 3 (`M4`/`M5`) |

### Falsification & competing explanations (Trigger 7)

| Competing Explanation / Failure Mode | Disconfirming Test | Assumption Audited |
| --- | --- | --- |
| "Provenance verifier still misses valid C11 constructs or cross-file drift." | `tests/test_wire_v1_provenance.py` exercises `36` negative adversarial mutations (`37` total; `AC-W1-4`). | Shared docstring-stripped single-pass preprocessor+body allowlist plus strict `_Static_assert` fullmatch and C11 evaluation probe closes the known parser differentials for `include/uncp_abi.h`; full multi-file repository AST scanning remains outside initial scope. |
| "Device reads past `req_arena[i]` before rejecting oversized `request_bytes`, or reads `UNCP_W1_KIND_REGION_REGISTER` header fields on truncated `0..15B` requests." | Header-first snapshot rule (§3.4), `request_bytes >= 16U` first check (§3.5 Rule 2), and `M1` fuzz test (`AC-W1-5`). | Prohibits trusting `request_bytes` prior to validating `request_bytes <= req_stride` and prohibits reading `struct uncp_w1_region_reg_req` before confirming `request_bytes >= 16U`. |
| "Epoch-arming loses a wakeup under PCIe reordering, error completions, non-atomic endpoint CSRs, or host ISR races, or hangs on a hung `UNCP_W1_DEV_STATE_ACTIVE` device." | Normative invariants (§3.4, §3.7 `resp_consumer_loop()` deadline + `event_consumer_loop()` symmetry) plus deferred `M2`/`M3` TSan/litmus stress tests (`AC-W1-6`, seeds `2026..2041`). | Assumes endpoint implements serialized epoch-arm logic, commits `UNCP_W1_REG_DEV_STATE = UNCP_W1_DEV_STATE_FAULT` before incrementing epochs, notifies on error completions, and guarantees DMA-to-CSR visibility (`RO=0`, same `TC`, or readback flush); requires physical silicon tests. |
| "Non-coherent DMA or SWIOTLB corrupts adjacent slots or split arenas." | Mandatory `dma_alloc_coherent()` for 64B `slot_tbl`/`event_tbl`, `max(128, ARCH_DMA_MINALIGN)`-aligned split `req_arena`/`resp_arena`, pre-map zeroing + ownership-safe attach (§3.3 Rule 9), paired `dma_sync_single_range_for_{device,cpu}()`, and Outer-Shareable `mb()`/`dma_rmb()` (§3.8), plus `AC-W1-6`. | Enforces attach-time refusal if `ARCH_DMA_MINALIGN > UNCP_W1_REG_MAX_REQ_BYTES` or `ARCH_DMA_MINALIGN > UNCP_W1_REG_MAX_RESP_BYTES`. |
| "Healthy or transient non-disconnect `0xFFFFFFFFU` reads trigger false disconnects, or FLR resets `UNCP_W1_REG_RESET_EPOCH` to `0`." | Corroboration via `UNCP_W1_REG_MAGIC` / PCI Vendor ID (§3.9.2), mandatory `UNCP_W1_REG_RESET_EPOCH` persistence across FLR (§3.3), and deferred `AC-W1-7` fault tests. | Assumes `UNCP_W1_REG_MAGIC` never legitimately reads `0xFFFFFFFFU` on a live link; transient D3hot/BAR-disabled/AER errors require platform recovery handling. |
| "Option 3 underperforms simpler MMIO or ring transports on real silicon." | Physical-hardware evaluation across §4 sweep matrix, statistical CIs, ablation ladder (`ABL-0..ABL-3`, with matched-footprint control `ABL-3c`), and pre-registered abandonment criterion (across-run median `p50` and `p99` `<= 2.0x` each supported baseline at `QD=1` on matched link gen/speed/width/`MPS`/`MRRS`/`RCB`, and across-run median unidirectional bandwidth `>= 70%` of each direction's closed-form dual-simplex `ceiling_dir` (`D2H` `MWr` lane or `H2D` `CplD` lane, `f_skp = f_dllp = 0`, `MRd` never deducted from `H2D`) at `q_max` on both `1 MiB` and `4 MiB` aligned registered-region transfers, with per-pair `>= 97.5%` / single-arm `>= 95%` CI overlap flagged inconclusive). | Prevents sunk-cost commitment if physical benchmarks falsify Option 3. |
| "Anti-cribbing pass implies legal IP clearance, or QEMU proves physical DMA safety." | Explicitly disclaimed in header, manifest, and spec (`AC-W1-8`). | Prevents false legal certainty and software-only overclaims. |

## 7. Phase 2 Dependency-Ordered Module Sequence & Decision Gate

| Module | Scope & Public Contract | Dependencies | Primary Verification |
| --- | --- | --- | --- |
| `M1` | Pure-C11 `UNCP-W1` codec/validator library (header-first snapshot, checked stride/extent/disjointness arithmetic, slot/event state guards, region-slice authorization, context lifecycle, non-region payload structs, big-endian accessors) + unit & libFuzzer targets. | Approved `include/uncp_abi.h` | `gcc -std=c11 -O2 -Wall -Wextra -Werror`, ASan/UBSan, libFuzzer `-seed=2026` (`AC-W1-5`) |
| `M2` | Software bridge / QEMU `UNCP-W1` endpoint implementing `0x0100..0x04FF` BAR0, bootstrap `UNCP_W1_REG_BOOT_CONTROL` handshake, coherent slot/event tables, serialized epoch arming, FLR `UNCP_W1_REG_RESET_EPOCH` persistence, and fault injection. | `M1` | QEMU integration + fault injection (`AC-W1-6`, `AC-W1-7`) |
| `M3` | Linux kernel driver `UNCP-W1` backend (VSEC/BAR discovery, coherent control tables, split directional arenas, paired `dma_sync_single_range_for_*`, IOMMU/DMA region management, barriers, ISR-latched epoch arming, polling mode, corroborated surprise removal & quarantine). | `M1`, `M2` | Kernel build + VM tests + reset/removal stress (`AC-W1-6`, `AC-W1-7`) |
| `M4` | Userspace runtime `struct uncp_transport_ops` backend for `UNCP-W1` with zero fallback to legacy v0.2/v0.3. | `M1`, `M3` | Dual-transport unit tests + concurrency tests |
| `M5` | Conformance suite, independently authored golden fixtures, model parity check, and SDK update / legacy deprecation notice. | `M2`, `M3`, `M4` | End-to-end parity & Gate 3 results audit (`AC-W1-8`) |

**Phase 1 Decision:** `Proceed` to Gate 1 (planning only), Gate 2 (implementation only), and user architecture approval — **do not** begin Phase 2 (`M1..M5`) until Gate 1 and Gate 2 both pass with `0` CRITICAL, `0` MAJOR, `0` MINOR findings **and** the user explicitly approves.

**Not yet implemented or tested:** None of `M1..M5`, QEMU `UNCP-W1` emulation, Linux `UNCP-W1` driver code, runtime transport binding, TSan/fuzz runs, Gate 3 results audit, or physical PCIe/AArch64/tunneled-link hardware tests have been built or executed.

**Approval:** `requested` (Phase 1 revision `1.18-draft`).

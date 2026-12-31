/**
 * @file uncp_abi.h
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 * @brief Redesigned UNCP Wire Protocol v1 (UNCP-W1) C11 binary wire ABI definitions.
 *
 * Origin: ORIGINAL_UNCP
 * Design note: Ground-up session-and-slot shared-memory wire protocol for UNCP v1.0. Little-endian integers with natural alignment, zero implicit padding, and 64-byte cacheline-sized slot and event records. BAR0 registers occupy 256-byte-aligned blocks at 0x0100, 0x0200, 0x0300, and 0x0400 with zero numeric or semantic overlap with NVMe or legacy UNCP v0.2/v0.3 BAR0 maps. Every register offset, bitfield, constant, struct, and field carries canonical provenance metadata matching docs/uncp-abi-provenance.json. Provenance notes and structural anti-cribbing checks are engineering controls, not legal IP clearance. Compile-time _Static_assert checks are enforced under C11 (-std=c11 or newer); C99 and C++17 consumers must verify layout via the C11 probe.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */

#ifndef UNCP_ABI_H
#define UNCP_ABI_H

#ifdef __KERNEL__
#include <linux/stddef.h>
#include <linux/types.h>
#else
#include <stddef.h>
#include <stdint.h>
#endif

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
#if (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)
#error "UNCP-W1 wire structs require little-endian byte order"
#endif
#else
#error "UNCP-W1 requires compiler byte-order macros (__BYTE_ORDER__ and __ORDER_LITTLE_ENDIAN__)"
#endif

/**
 * @brief PCIe Processing Accelerators base class, subclass, and programming interface code.
 * Origin: PCI_SIG_BASELINE
 * PCI-SIG reference: PCI Code and ID Assignment Specification, Base Class 12h (Processing Accelerators), Sub-Class 00h, Interface 00h.
 * Design note: Standard PCIe class triplet so host OS discovery identifies the function as an accelerator without reusing any storage class code.
 * Non-copying confirmation: Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline class identifier.
 */
#define UNCP_W1_PCIE_CLASS_ACCEL            0x120000U

/**
 * @brief PCIe Extended Capability ID for Designated Vendor-Specific Extended Capability (DVSEC).
 * Origin: PCI_SIG_BASELINE
 * PCI-SIG reference: PCI Express Base Specification, Designated Vendor-Specific Extended Capability ID 0023h.
 * Design note: Uses the standard PCIe DVSEC container so the UNCP-W1 identity is scoped beneath a PCI-SIG assigned Designated Vendor ID.
 * Non-copying confirmation: Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline capability identifier.
 */
#define UNCP_W1_DVSEC_EXT_CAP_ID            0x0023U

/**
 * @brief Bitmask extracting the 16-bit Extended Capability ID from uncp_w1_dvsec.ext_cap_hdr.
 * Origin: PCI_SIG_BASELINE
 * PCI-SIG reference: PCI Express Base Specification, Extended Capability Header bits 15:0.
 * Design note: Extracts the standard PCIe extended capability ID dword field without magic literals in discovery code.
 * Non-copying confirmation: Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline bitfield mask.
 */
#define UNCP_W1_DVSEC_EXT_CAP_ID_MASK       0x0000FFFFU

/**
 * @brief Bitmask extracting the 16-bit Designated Vendor ID from uncp_w1_dvsec.dvsec_hdr1.
 * Origin: PCI_SIG_BASELINE
 * PCI-SIG reference: PCI Express Base Specification, Designated Vendor-Specific Header 1 bits 15:0.
 * Design note: Masks the PCI-SIG assigned Designated Vendor ID that gives the DVSEC ID its meaning.
 * Non-copying confirmation: Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline bitfield mask.
 */
#define UNCP_W1_DVSEC_HDR1_VENDOR_ID_MASK   0x0000FFFFU

/**
 * @brief Bit shift locating the 4-bit DVSEC Revision field inside uncp_w1_dvsec.dvsec_hdr1.
 * Origin: PCI_SIG_BASELINE
 * PCI-SIG reference: PCI Express Base Specification, Designated Vendor-Specific Header 1 bits 19:16.
 * Design note: Extracts the 4-bit DVSEC revision field during PCIe config-space probing.
 * Non-copying confirmation: Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline bitfield shift.
 */
#define UNCP_W1_DVSEC_HDR1_REV_SHIFT        16U

/**
 * @brief Bit shift locating the 12-bit DVSEC Length field inside uncp_w1_dvsec.dvsec_hdr1.
 * Origin: PCI_SIG_BASELINE
 * PCI-SIG reference: PCI Express Base Specification, Designated Vendor-Specific Header 1 bits 31:20.
 * Design note: Extracts the total DVSEC structure byte length field during PCIe config-space probing.
 * Non-copying confirmation: Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline bitfield shift.
 */
#define UNCP_W1_DVSEC_HDR1_LEN_SHIFT        20U

/**
 * @brief Bitmask extracting the 16-bit DVSEC ID from uncp_w1_dvsec.dvsec_hdr2.
 * Origin: PCI_SIG_BASELINE
 * PCI-SIG reference: PCI Express Base Specification, Designated Vendor-Specific Header 2 bits 15:0.
 * Design note: Masks the vendor-assigned DVSEC identifier that is meaningful only together with the Designated Vendor ID.
 * Non-copying confirmation: Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline bitfield mask.
 */
#define UNCP_W1_DVSEC_HDR2_ID_MASK          0x0000FFFFU

/**
 * @brief Designated Vendor ID of the UNCP-W1 specification owner, or 0xFFFFU while the PCI-SIG assignment is pending.
 * Origin: ORIGINAL_UNCP
 * Design note: 0xFFFFU is never a valid Vendor ID, so the placeholder cannot match a real function; it remains through Phase 1 and its replacement is deferred to Phase 4.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_DVSEC_VENDOR_ID             0xFFFFU

/**
 * @brief UNCP-W1 DVSEC ID allocated by the specification owner beneath UNCP_W1_DVSEC_VENDOR_ID.
 * Origin: ORIGINAL_UNCP
 * Design note: Identifies the control-window locator only as a pair with the Designated Vendor ID; IDs 0x0002 through 0x00FF are reserved for future UNCP structures.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_DVSEC_ID                    0x0001U

/**
 * @brief UNCP-W1 DVSEC structure revision number.
 * Origin: ORIGINAL_UNCP
 * Design note: Starts at revision 1 for the DVSEC-based UNCP-W1 discovery layout.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_DVSEC_REV                   1U

/**
 * @brief Total byte length of struct uncp_w1_dvsec advertised in the PCIe DVSEC header.
 * Origin: ORIGINAL_UNCP
 * Design note: Seven 32-bit fields covering three PCIe header dwords plus UNCP-W1 magic, version, BAR selector, and aligned window offset.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_DVSEC_LEN                   28U

/**
 * @brief Bitmask extracting the 3-bit BAR index from uncp_w1_dvsec.bar_and_flags.
 * Origin: ORIGINAL_UNCP
 * Design note: Encodes PCIe BAR index 0 through 5 in bits 2:0 with higher bits reserved as zero in revision 1.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_DVSEC_BAR_MASK              0x00000007U

/**
 * @brief 32-bit little-endian protocol magic word representing ASCII UPW1.
 * Origin: ORIGINAL_UNCP
 * Design note: Unique magic value verified in both PCIe DVSEC discovery and BAR0 offset 0x0100 to reject legacy v0.2/v0.3 devices.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_MAGIC                       0x31575055U

/**
 * @brief Packed UNCP-W1 protocol version (major 1 in bits 31:16, minor 0 in bits 15:0).
 * Origin: ORIGINAL_UNCP
 * Design note: Incompatible major version encoding designed so drivers never fall back silently to legacy UNCP v0.2/v0.3 transports.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_PROTO_VERSION               0x00010000U

/**
 * @brief Bit shift extracting the 16-bit major version from UNCP_W1_PROTO_VERSION.
 * Origin: ORIGINAL_UNCP
 * Design note: Places major version in the upper 16 bits for direct unsigned integer comparison.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_PROTO_MAJOR_SHIFT           16U

/**
 * @brief Bitmask extracting the 16-bit minor version from UNCP_W1_PROTO_VERSION.
 * Origin: ORIGINAL_UNCP
 * Design note: Separates backward-compatible minor revisions from breaking major revisions.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_PROTO_MINOR_MASK            0x0000FFFFU

/**
 * @brief Minimum size in bytes of the UNCP-W1 BAR0 control window.
 * Origin: ORIGINAL_UNCP
 * Design note: Single 4 KiB page leaving 0x0000..0x00FF reserved zero and hosting four 256-byte register blocks at 0x0100..0x04FF.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_BAR0_SIZE                   0x1000U

/**
 * @brief Required byte alignment for BAR0 window offset and shared-memory base addresses.
 * Origin: ORIGINAL_UNCP
 * Design note: 4096-byte alignment matches common IOMMU page granularity and isolates DMA mappings from unrelated host pages.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_WINDOW_ALIGN                0x1000U

/**
 * @brief Required byte alignment for BOOT_REQ_STRIDE and BOOT_RESP_STRIDE arena entries.
 * Origin: ORIGINAL_UNCP
 * Design note: 128-byte stride alignment prevents false sharing and cacheline clobbering on ARCH_DMA_MINALIGN=128 AArch64 hosts.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_PAYLOAD_STRIDE_ALIGN        128U

/**
 * @brief BAR0 Block 0 RO register: protocol magic word (32-bit, value UNCP_W1_MAGIC).
 * Origin: ORIGINAL_UNCP
 * Design note: Placed at offset 0x0100 inside Block 0 to avoid any numeric overlap with NVMe or legacy BAR0 maps and corroborate surprise removal.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_MAGIC                   0x0100U

/**
 * @brief BAR0 Block 0 RO register: supported protocol version (32-bit, major.minor).
 * Origin: ORIGINAL_UNCP
 * Design note: Adjacent to MAGIC in Block 0 at 0x0104 so discovery reads identity and version in a single cacheline.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_PROTO_VERSION           0x0104U

/**
 * @brief BAR0 Block 0 RO register: 32-bit hardware feature bitfield.
 * Origin: ORIGINAL_UNCP
 * Design note: Distinct 32-bit feature flags register at 0x0108 conveying atomicity, MSI-X, FLR, tunneled link, and DMA coherency properties.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_FEATURES                0x0108U

/**
 * @brief BAR0 Block 0 RO register: maximum exact request slots (bits 15:0) and event slots (bits 31:16).
 * Origin: ORIGINAL_UNCP
 * Design note: Packs exact nonzero slot and event capacity bounds directly at 0x010C without zero-based offset arithmetic.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_LIMITS_SLOTS            0x010CU

/**
 * @brief BAR0 Block 0 RO register: maximum request payload bytes per slot (32-bit).
 * Origin: ORIGINAL_UNCP
 * Design note: Bounds per-slot request allocation size at 0x0110 before the host driver allocates DMA buffers during bootstrap.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_MAX_REQ_BYTES           0x0110U

/**
 * @brief BAR0 Block 0 RO register: maximum response payload bytes per slot (32-bit).
 * Origin: ORIGINAL_UNCP
 * Design note: Bounds per-slot response allocation size at 0x0114 independently from request size for asymmetric compute responses.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_MAX_RESP_BYTES          0x0114U

/**
 * @brief BAR0 Block 0 RO register: maximum concurrently registered bulk memory regions (32-bit).
 * Origin: ORIGINAL_UNCP
 * Design note: Advertises fixed device-side region table capacity at 0x0118 so hosts avoid over-registration storms.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_MAX_REGIONS             0x0118U

/**
 * @brief BAR0 Block 0 RO register: state-transition timeout in direct milliseconds (32-bit).
 * Origin: ORIGINAL_UNCP
 * Design note: Reports bootstrap, quiesce, and reset wait budget directly in milliseconds at 0x011C to eliminate unit scaling bugs.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_TIMEOUT_MS              0x011CU

/**
 * @brief BAR0 Block 0 RO register: lower 32 bits of maximum single registered region byte length.
 * Origin: ORIGINAL_UNCP
 * Design note: Split 32-bit MMIO pair at 0x0120 guarantees tear-free reads over PCIe links that do not issue atomic 64-bit MMIO transactions.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_MAX_REGION_BYTES_LO     0x0120U

/**
 * @brief BAR0 Block 0 RO register: upper 32 bits of maximum single registered region byte length.
 * Origin: ORIGINAL_UNCP
 * Design note: Pairs with MAX_REGION_BYTES_LO at 0x0120 to support regions exceeding 4 GiB safely via 32-bit MMIO.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_MAX_REGION_BYTES_HI     0x0124U

/**
 * @brief Feature flag: device guarantees non-tearing 32-bit atomic accesses to slot and event state words.
 * Origin: ORIGINAL_UNCP
 * Design note: Explicitly advertises the hardware atomicity prerequisite required before activating shared-memory slot transitions.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_FEAT_ATOMIC_STATE32         (1U << 0)

/**
 * @brief Feature flag: device supports MSI-X completion and event notifications.
 * Origin: ORIGINAL_UNCP
 * Design note: Signals whether the host may program MSI-X vectors during bootstrap or must operate in polling mode.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_FEAT_MSIX                   (1U << 1)

/**
 * @brief Feature flag: device supports PCIe Function-Level Reset for DMA quiesce.
 * Origin: ORIGINAL_UNCP
 * Design note: Informs the host recovery path whether FLR can be relied on to stop outstanding DMA prior to unmapping.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_FEAT_FLR                    (1U << 2)

/**
 * @brief Feature flag: device operates behind a tunneled PCIe interconnect.
 * Origin: ORIGINAL_UNCP
 * Design note: Allows host runtime policy to select conservative timeout and surprise-removal handling on tunneled links.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_FEAT_TUNNELED_LINK          (1U << 3)

/**
 * @brief Feature flag: platform provides hardware cache-coherent DMA between host and device.
 * Origin: ORIGINAL_UNCP
 * Design note: Lets drivers know whether streaming arenas require explicit cache clean/invalidate maintenance beyond ordering barriers.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_FEAT_COHERENT_DMA           (1U << 4)

/**
 * @brief Feature flag: device may run the optional periodic recovery scan of slot_tbl.
 * Origin: ORIGINAL_UNCP
 * Design note: Advertises the optional safety net for late or lost pokes so hosts can measure its idle cost; the mandatory poke path never depends on it.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_FEAT_RECOVERY_SCAN          (1U << 5)

/**
 * @brief Bitmask extracting maximum request slot count from UNCP_W1_REG_LIMITS_SLOTS.
 * Origin: ORIGINAL_UNCP
 * Design note: Exact unsigned 16-bit maximum count in range 1 through 4096 without off-by-one encoding.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_LIMITS_MAX_SLOTS_MASK       0x0000FFFFU

/**
 * @brief Bit shift extracting maximum event slot count from UNCP_W1_REG_LIMITS_SLOTS.
 * Origin: ORIGINAL_UNCP
 * Design note: Places exact event slot ceiling in the upper 16 bits of LIMITS_SLOTS.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_LIMITS_MAX_EVENTS_SHIFT     16U

/**
 * @brief Bitmask isolating maximum event slot count bits inside UNCP_W1_REG_LIMITS_SLOTS.
 * Origin: ORIGINAL_UNCP
 * Design note: Complements UNCP_W1_LIMITS_MAX_SLOTS_MASK across bits 31:16.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_LIMITS_MAX_EVENTS_MASK      0xFFFF0000U

/**
 * @brief Protocol ceiling for request slot count in any UNCP-W1 session.
 * Origin: ORIGINAL_UNCP
 * Design note: Bounds host and device table allocations to prevent arithmetic overflow and denial-of-service sizing.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_MAX_SLOTS_BOUND             4096U

/**
 * @brief Protocol ceiling for asynchronous event slot count in any UNCP-W1 session.
 * Origin: ORIGINAL_UNCP
 * Design note: Bounds device-to-host event table memory while covering bursty health and fault notifications.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_MAX_EVENTS_BOUND            1024U

/**
 * @brief Minimum number of extents per region every device must support across a multi-part registration.
 * Origin: ORIGINAL_UNCP
 * Design note: Covers a 4 MiB buffer scattered across 4 KiB pages without relying on IOMMU page merging.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_MIN_REGION_EXTENTS          1024U

/**
 * @brief BAR0 Block 1 RO register: live device lifecycle state (32-bit).
 * Origin: ORIGINAL_UNCP
 * Design note: Isolated in 256-byte Block 1 at 0x0200 to separate dynamic health telemetry from static discovery registers.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_DEV_STATE               0x0200U

/**
 * @brief BAR0 Block 1 RO register: fault diagnostic code valid when DEV_STATE is FAULT or after bootstrap rejection.
 * Origin: ORIGINAL_UNCP
 * Design note: Gives hosts deterministic failure attribution at 0x0204 without scraping device logs or overloading state bits.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_FAULT_REASON            0x0204U

/**
 * @brief BAR0 Block 1 RO register: monotonic hardware reset epoch counter (32-bit).
 * Origin: ORIGINAL_UNCP
 * Design note: Initializes to zero at power-on and increments modulo 2^32 on every completed hard reset or FLR at 0x0208.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_RESET_EPOCH             0x0208U

/**
 * @brief BAR0 Block 1 RO register: lower 32 bits of the currently attached session identifier.
 * Origin: ORIGINAL_UNCP
 * Design note: Readback register at 0x020C written before DEV_STATE=ACTIVE and cleared to zero before DEV_STATE=IDLE on detach.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_ACTIVE_SESSION_LO       0x020CU

/**
 * @brief BAR0 Block 1 RO register: upper 32 bits of the currently attached session identifier.
 * Origin: ORIGINAL_UNCP
 * Design note: Completes the 64-bit active session readback pair started at 0x020C.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_ACTIVE_SESSION_HI       0x0210U

/**
 * @brief BAR0 Block 1 RO register: saturating counter of dropped asynchronous events in the active session.
 * Origin: ORIGINAL_UNCP
 * Design note: Surfaces event-table overflow explicitly at 0x0214 without wrapping to zero or overwriting undelivered event slots.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_EVENT_DROPPED           0x0214U

/**
 * @brief Device state: firmware initializing or hardware not yet ready for session attach.
 * Origin: ORIGINAL_UNCP
 * Design note: Initial reset value before internal self-test transitions the device to IDLE.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_DEV_STATE_OFFLINE           0U

/**
 * @brief Device state: ready to accept bootstrap configuration and ATTACH_SESSION.
 * Origin: ORIGINAL_UNCP
 * Design note: Ensures no host DMA mappings are active before session parameters are validated.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_DEV_STATE_IDLE              1U

/**
 * @brief Device state: session attached and request/event slot processing enabled.
 * Origin: ORIGINAL_UNCP
 * Design note: Only state in which the device may access host slot, arena, event, or registered region memory.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_DEV_STATE_ACTIVE            2U

/**
 * @brief Device state: draining or aborting in-flight DMA before detaching the active session.
 * Origin: ORIGINAL_UNCP
 * Design note: Explicit barrier state; hosts may unmap session memory only after observing IDLE with DMA quiesce guarantee.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_DEV_STATE_QUIESCING         3U

/**
 * @brief Device state: unrecoverable session or hardware fault requiring reset recovery.
 * Origin: ORIGINAL_UNCP
 * Design note: Stops further slot processing cleanly, notifies host epochs, and preserves FAULT_REASON until HARD_RESET or FLR.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_DEV_STATE_FAULT             4U

/**
 * @brief Fault reason: no active fault recorded.
 * Origin: ORIGINAL_UNCP
 * Design note: Default cleared value when device operates nominally or after a valid ATTACH_SESSION transition.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_FAULT_NONE                  0U

/**
 * @brief Fault reason: bootstrap configuration failed bounds, alignment, overlap, or zero-check validation.
 * Origin: ORIGINAL_UNCP
 * Design note: Pinpoints rejected ATTACH_SESSION requests while keeping the device in IDLE safely.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_FAULT_BOOTSTRAP_INVALID     1U

/**
 * @brief Fault reason: host violated slot ownership, format, reserved-field, length, or session invariants unsafely.
 * Origin: ORIGINAL_UNCP
 * Design note: Used when a malformed slot state or header cannot be answered safely inside its bounded response buffer.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_FAULT_SLOT_PROTOCOL         2U

/**
 * @brief Fault reason: device encountered a fatal DMA completion error or IOMMU abort.
 * Origin: ORIGINAL_UNCP
 * Design note: Forces immediate transition to FAULT to halt further potentially corrupt memory accesses.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_FAULT_DMA_FAULT             3U

/**
 * @brief Fault reason: internal execution or firmware watchdog expired.
 * Origin: ORIGINAL_UNCP
 * Design note: Ensures hung compute operations transition to a host-observable terminal fault state.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_FAULT_WATCHDOG              4U

/**
 * @brief Fault reason: uncorrectable internal hardware or memory error.
 * Origin: ORIGINAL_UNCP
 * Design note: Covers ECC uncorrectable errors and internal bridge parity faults outside host protocol violations.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_FAULT_HW_INTERNAL           5U

/**
 * @brief Fault reason: auxiliary power loss or brownout detected.
 * Origin: ORIGINAL_UNCP
 * Design note: Reports power-rail collapse prior to host tearing down affected compute contexts.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_FAULT_POWER_LOSS            6U

/**
 * @brief BAR0 Block 2 RW register: lower 32 bits of host-chosen nonzero session ID for bootstrap.
 * Origin: ORIGINAL_UNCP
 * Design note: Placed in 256-byte Block 2 at 0x0300 to keep configuration writes isolated from telemetry and fast-path pokes.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_SESSION_LO         0x0300U

/**
 * @brief BAR0 Block 2 RW register: upper 32 bits of host-chosen nonzero session ID for bootstrap.
 * Origin: ORIGINAL_UNCP
 * Design note: Pairs with BOOT_SESSION_LO at 0x0300 to form a 64-bit session token preventing cross-session stale completion aliasing.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_SESSION_HI         0x0304U

/**
 * @brief BAR0 Block 2 RW register: lower 32 bits of 4 KiB-aligned DMA address for the coherent slot header array.
 * Origin: ORIGINAL_UNCP
 * Design note: Single unified cacheline-sized slot array at 0x0308 replaces separate host submission and completion rings.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_SLOT_TBL_LO        0x0308U

/**
 * @brief BAR0 Block 2 RW register: upper 32 bits of 4 KiB-aligned DMA address for the coherent slot header array.
 * Origin: ORIGINAL_UNCP
 * Design note: Enables full 64-bit IOMMU IOVA addressing via 32-bit MMIO registers.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_SLOT_TBL_HI        0x030CU

/**
 * @brief BAR0 Block 2 RW register: lower 32 bits of 4 KiB-aligned DMA address for the request-only payload arena.
 * Origin: ORIGINAL_UNCP
 * Design note: Separates DMA_TO_DEVICE request payloads from response payloads at 0x0310 for least-privilege IOMMU mappings.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_REQ_ARENA_LO       0x0310U

/**
 * @brief BAR0 Block 2 RW register: upper 32 bits of 4 KiB-aligned DMA address for the request-only payload arena.
 * Origin: ORIGINAL_UNCP
 * Design note: Completes 64-bit IOVA specification for the DMA_TO_DEVICE request payload arena.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_REQ_ARENA_HI       0x0314U

/**
 * @brief BAR0 Block 2 RW register: lower 32 bits of 4 KiB-aligned DMA address for the response-only payload arena.
 * Origin: ORIGINAL_UNCP
 * Design note: Separates DMA_FROM_DEVICE response payloads from request payloads at 0x0318 for least-privilege IOMMU mappings.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_RESP_ARENA_LO      0x0318U

/**
 * @brief BAR0 Block 2 RW register: upper 32 bits of 4 KiB-aligned DMA address for the response-only payload arena.
 * Origin: ORIGINAL_UNCP
 * Design note: Completes 64-bit IOVA specification for the DMA_FROM_DEVICE response payload arena.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_RESP_ARENA_HI      0x031CU

/**
 * @brief BAR0 Block 2 RW register: lower 32 bits of 4 KiB-aligned DMA address for the coherent asynchronous event slot table.
 * Origin: ORIGINAL_UNCP
 * Design note: Dedicates a bounded host-mapped coherent region at 0x0320 exclusively to device-initiated asynchronous events.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_EVENT_TBL_LO       0x0320U

/**
 * @brief BAR0 Block 2 RW register: upper 32 bits of 4 KiB-aligned DMA address for the coherent asynchronous event slot table.
 * Origin: ORIGINAL_UNCP
 * Design note: Completes 64-bit IOVA specification for the asynchronous event table.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_EVENT_TBL_HI       0x0324U

/**
 * @brief BAR0 Block 2 RW register: exact number of request slots configured for the session.
 * Origin: ORIGINAL_UNCP
 * Design note: Placed at 0x0328; must be in range [1, LIMITS_SLOTS.max_slots] using direct counts without off-by-one confusion.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_SLOT_COUNT         0x0328U

/**
 * @brief BAR0 Block 2 RW register: exact number of asynchronous event slots configured for the session.
 * Origin: ORIGINAL_UNCP
 * Design note: Placed at 0x032C; must be in range [1, LIMITS_SLOTS.max_events] to decouple event buffering from request slots.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_EVENT_COUNT        0x032CU

/**
 * @brief BAR0 Block 2 RW register: per-slot request payload arena stride in bytes.
 * Origin: ORIGINAL_UNCP
 * Design note: Placed at 0x0330; must be nonzero, a multiple of UNCP_W1_PAYLOAD_STRIDE_ALIGN (128B), and at most MAX_REQ_BYTES.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_REQ_STRIDE         0x0330U

/**
 * @brief BAR0 Block 2 RW register: per-slot response payload arena stride in bytes.
 * Origin: ORIGINAL_UNCP
 * Design note: Placed at 0x0334; must be at least sizeof(struct uncp_w1_resp_hdr), a multiple of 128B, and at most MAX_RESP_BYTES.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_RESP_STRIDE        0x0334U

/**
 * @brief BAR0 Block 2 RW register: MSI-X table vector index for response epoch notifications.
 * Origin: ORIGINAL_UNCP
 * Design note: Placed at 0x0338; value UNCP_W1_MSIX_DISABLED selects polling mode without separate interrupt-mask registers.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_MSIX_RESP          0x0338U

/**
 * @brief BAR0 Block 2 RW register: MSI-X table vector index for asynchronous event epoch notifications.
 * Origin: ORIGINAL_UNCP
 * Design note: Placed at 0x033C; separates event interrupts from response interrupts so hosts can prioritize fault events cleanly.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_MSIX_EVENT         0x033CU

/**
 * @brief BAR0 Block 2 RW register: session lifecycle command register self-clearing to NOP after completion.
 * Origin: ORIGINAL_UNCP
 * Design note: Placed at 0x0340; host writes a BOOT_CTRL command and polls until readback equals NOP before inspecting DEV_STATE and FAULT_REASON.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_BOOT_CONTROL            0x0340U

/**
 * @brief Sentinel value written to BOOT_MSIX_RESP or BOOT_MSIX_EVENT to disable MSI-X and use polling.
 * Origin: ORIGINAL_UNCP
 * Design note: Avoids colliding with valid MSI-X table index 0 while keeping register width 32 bits.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_MSIX_DISABLED               0xFFFFFFFFU

/**
 * @brief Bootstrap control command: no operation.
 * Origin: ORIGINAL_UNCP
 * Design note: Idle value written back after command completion or rejection so hosts detect handshake completion unambiguously.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_BOOT_CTRL_NOP               0U

/**
 * @brief Bootstrap control command: validate Block 2 parameters and attach a new ACTIVE session.
 * Origin: ORIGINAL_UNCP
 * Design note: Accepted only from IDLE; clears FAULT_REASON and epochs, sets ACTIVE_SESSION before DEV_STATE=ACTIVE, then clears to NOP.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_BOOT_CTRL_ATTACH_SESSION    1U

/**
 * @brief Bootstrap control command: quiesce in-flight operations and detach the active session back to IDLE.
 * Origin: ORIGINAL_UNCP
 * Design note: Accepted only from ACTIVE; cancels pending slots, waits for DMA quiesce, clears ACTIVE_SESSION before IDLE, then clears to NOP.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_BOOT_CTRL_QUIESCE_DETACH    2U

/**
 * @brief Bootstrap control command: initiate device-scoped hard reset and increment RESET_EPOCH.
 * Origin: ORIGINAL_UNCP
 * Design note: Accepted from any state using an integer command code completely independent of legacy ASCII subsystem reset triggers.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_BOOT_CTRL_HARD_RESET        3U

/**
 * @brief BAR0 Block 3 WO register: mandatory monotonic host publication counter written after every REQUEST publication.
 * Origin: ORIGINAL_UNCP
 * Design note: Mandatory doorbell at 0x0400 whose latest value tells the device how many REQUEST slots to claim; writes may coalesce because only the newest counter value matters.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_HOST_POKE_SEQ           0x0400U

/**
 * @brief BAR0 Block 3 RO register: monotonic device counter incremented after each RESPONSE publication or FAULT transition.
 * Origin: ORIGINAL_UNCP
 * Design note: Placed at 0x0404; enables the host to compare observed response progress against the armed epoch without lost wakeups.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_DEV_RESP_EPOCH          0x0404U

/**
 * @brief BAR0 Block 3 RW register: response epoch target armed by the host to request an MSI-X interrupt.
 * Origin: ORIGINAL_UNCP
 * Design note: Placed at 0x0408; endpoint atomically triggers MSI-X on any mismatch against DEV_RESP_EPOCH after arm writes or increments.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_HOST_ARM_RESP_EPOCH     0x0408U

/**
 * @brief BAR0 Block 3 RO register: monotonic device counter incremented after each event publication or FAULT transition.
 * Origin: ORIGINAL_UNCP
 * Design note: Placed at 0x040C; mirror of DEV_RESP_EPOCH dedicated to the independent coherent asynchronous event table.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_DEV_EVENT_EPOCH         0x040CU

/**
 * @brief BAR0 Block 3 RW register: event epoch target armed by the host to request an MSI-X interrupt.
 * Origin: ORIGINAL_UNCP
 * Design note: Placed at 0x0410; provides lost-wakeup-free interrupt arming for asynchronous events independent of request completions.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_HOST_ARM_EVENT_EPOCH    0x0410U

/**
 * @brief BAR0 Block 3 RO register: saturating count of REQUEST slots claimed by the optional recovery scan before their poke was observed.
 * Origin: ORIGINAL_UNCP
 * Design note: Placed at 0x0414; exposes late or lost pokes and the recovery scan activity so the mandatory poke path can be validated and its cost measured.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REG_POKE_RECOVERED          0x0414U

/**
 * @brief Current slot header format revision encoded in struct uncp_w1_slot.format.
 * Origin: ORIGINAL_UNCP
 * Design note: Allows strict rejection of unrecognized slot record revisions prior to interpreting payload metadata.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_SLOT_FORMAT_V1              1U

/**
 * @brief Slot publication state: host owns the slot header and both payload allocations.
 * Origin: ORIGINAL_UNCP
 * Design note: Initial state and post-consumption release state in the 3-state single-owner slot lifecycle.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_SLOT_STATE_FREE             0U

/**
 * @brief Slot publication state: device owns processing of the validated request in this slot.
 * Origin: ORIGINAL_UNCP
 * Design note: Published last by the host after DMA release ordering so the device observes consistent request fields.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_SLOT_STATE_REQUEST          1U

/**
 * @brief Slot publication state: host owns reading and validating the completed response in this slot.
 * Origin: ORIGINAL_UNCP
 * Design note: Published last by the device after DMA write ordering; device cannot touch the slot again until FREE.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_SLOT_STATE_RESPONSE         2U

/**
 * @brief Request kind: transport liveness check returning an empty OK response header.
 * Origin: ORIGINAL_UNCP
 * Design note: Minimal zero-payload round-trip probe for bootstrap verification and latency measurement.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_KIND_PING                   0x0001U

/**
 * @brief Request kind: query device capabilities, limits, and transport metadata.
 * Origin: ORIGINAL_UNCP
 * Design note: Replaces legacy Identify command naming and fixed 4096-byte storage-style buffer convention.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_KIND_QUERY_INFO             0x0002U

/**
 * @brief Request kind: register a bounded bulk DMA memory region scoped to the active session.
 * Origin: ORIGINAL_UNCP
 * Design note: Returns an opaque 64-bit token so compute requests never carry raw arbitrary DMA addresses.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_KIND_REGION_REGISTER        0x0003U

/**
 * @brief Request kind: invalidate and release a previously registered bulk DMA memory region.
 * Origin: ORIGINAL_UNCP
 * Design note: Requires device acknowledgment of quiesce before the host unpins or unmaps the underlying pages.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_KIND_REGION_UNREGISTER      0x0004U

/**
 * @brief Request kind: best-effort cancellation request targeting an in-flight request_id.
 * Origin: ORIGINAL_UNCP
 * Design note: Targets UNCP-W1 64-bit request identifiers; OK confirms request acceptance, not DMA quiesce.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_KIND_CANCEL_REQUEST         0x0005U

/**
 * @brief Request kind: append extents to an OPEN multi-part region registration.
 * Origin: ORIGINAL_UNCP
 * Design note: Lets scattered buffers exceed the inline extent limit of one slot payload without enlarging every slot stride.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_KIND_REGION_EXTEND          0x0006U

/**
 * @brief Request kind: allocate an isolated execution context within the active session.
 * Origin: ORIGINAL_UNCP
 * Design note: Groups context lifecycle commands cleanly in the 0x001x class range.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_KIND_CONTEXT_CREATE         0x0010U

/**
 * @brief Request kind: tear down an execution context and fence its owned resources.
 * Origin: ORIGINAL_UNCP
 * Design note: Pairs with CONTEXT_CREATE in the 0x001x class range for explicit multi-process isolation.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_KIND_CONTEXT_DESTROY        0x0011U

/**
 * @brief Request kind: submit a transport-independent compute or graph payload referencing registered region slices.
 * Origin: ORIGINAL_UNCP
 * Design note: Decouples tensor and graph semantics completely from wire transport framing and DMA descriptor layout.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_KIND_EXEC_COMMAND           0x0020U

/**
 * @brief Request kind: request device power envelope adjustment.
 * Origin: ORIGINAL_UNCP
 * Design note: Grouped under the 0x003x device-management class separate from compute execution.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_KIND_POWER_CONTROL          0x0030U

/**
 * @brief Request kind: read bounded device telemetry or health records.
 * Origin: ORIGINAL_UNCP
 * Design note: Replaces legacy log-page numbering with a general bounded telemetry envelope request.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_KIND_TELEMETRY_READ         0x0031U

/**
 * @brief Response outcome: request completed successfully.
 * Origin: ORIGINAL_UNCP
 * Design note: Flat 32-bit outcome enum replacing bit-packed status words and multi-field status code types.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_OUTCOME_OK                  0U

/**
 * @brief Response outcome: slot header format revision was unrecognized.
 * Origin: ORIGINAL_UNCP
 * Design note: Distinct diagnostic outcome for mismatched slot schema revisions.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_OUTCOME_ERR_BAD_FORMAT      1U

/**
 * @brief Response outcome: request kind value is unsupported or unassigned.
 * Origin: ORIGINAL_UNCP
 * Design note: Sequential UNCP-W1 error enum assigned independently from legacy status values.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_OUTCOME_ERR_UNKNOWN_KIND    2U

/**
 * @brief Response outcome: request payload length violates slot stride or message schema bounds.
 * Origin: ORIGINAL_UNCP
 * Design note: Explicitly catches truncated or oversized request envelopes prior to parsing body fields.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_OUTCOME_ERR_BAD_LENGTH      3U

/**
 * @brief Response outcome: slot session_id does not match the device's currently attached session.
 * Origin: ORIGINAL_UNCP
 * Design note: Defends against stale cross-session requests being accepted silently.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_OUTCOME_ERR_BAD_SESSION     4U

/**
 * @brief Response outcome: referenced region_token is unknown, inactive, or already unregistered.
 * Origin: ORIGINAL_UNCP
 * Design note: Enforces strict session-scoped token validation before any bulk DMA operation.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_OUTCOME_ERR_BAD_REGION      5U

/**
 * @brief Response outcome: caller context or access direction lacks permission for the requested region.
 * Origin: ORIGINAL_UNCP
 * Design note: Separates permission violations cleanly from missing-token or bounds errors.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_OUTCOME_ERR_ACCESS_DENIED   6U

/**
 * @brief Response outcome: region slice offset or length exceeds the registered extent bounds.
 * Origin: ORIGINAL_UNCP
 * Design note: Returned whenever overflow-safe offset or length checks fail or slice length is zero.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_OUTCOME_ERR_OUT_OF_RANGE    7U

/**
 * @brief Response outcome: device lacked capacity to allocate the requested region or context.
 * Origin: ORIGINAL_UNCP
 * Design note: Enables deterministic backpressure handling without dropping or corrupting existing state.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_OUTCOME_ERR_NO_RESOURCES    8U

/**
 * @brief Response outcome: target resource is currently in use or request_id duplicates an in-flight request.
 * Origin: ORIGINAL_UNCP
 * Design note: Prevents unregistering active regions, destroying busy contexts, or accepting duplicate in-flight request IDs.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_OUTCOME_ERR_BUSY            9U

/**
 * @brief Response outcome: operation was terminated by CANCEL_REQUEST or session quiesce.
 * Origin: ORIGINAL_UNCP
 * Design note: Distinguishes intentional cancellation from unexpected execution failure.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_OUTCOME_ERR_CANCELLED       10U

/**
 * @brief Response outcome: device entered FAULT state while processing the request.
 * Origin: ORIGINAL_UNCP
 * Design note: Signals the host to inspect BAR0 DEV_STATE and FAULT_REASON and begin recovery.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_OUTCOME_ERR_DEVICE_FAULT    11U

/**
 * @brief Response outcome: compute or management operation failed inside the backend engine.
 * Origin: ORIGINAL_UNCP
 * Design note: Carries engine-specific sub-status in struct uncp_w1_resp_hdr.detail_code.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_OUTCOME_ERR_EXEC_FAILED     12U

/**
 * @brief Region access flag permitting device-initiated DMA reads from host memory.
 * Origin: ORIGINAL_UNCP
 * Design note: Explicit directional bit checked on every slice reference to match host IOMMU mapping direction.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REGION_ACCESS_DEV_READ      (1U << 0)

/**
 * @brief Region access flag permitting device-initiated DMA writes into host memory.
 * Origin: ORIGINAL_UNCP
 * Design note: Independent write permission bit enforcing least-privilege read-only weight and input buffers.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REGION_ACCESS_DEV_WRITE     (1U << 1)

/**
 * @brief Part flag: more extent parts follow, so the region stays OPEN and unusable until a part clears it.
 * Origin: ORIGINAL_UNCP
 * Design note: Shared by region registration and extension requests so a region becomes ACTIVE only after its final part is acknowledged.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_REGION_PART_MORE            (1U << 0)

/**
 * @brief Event slot publication state: host owns the slot; device may write only after observing EMPTY.
 * Origin: ORIGINAL_UNCP
 * Design note: Guarantees undelivered events are never overwritten by the device.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_EVENT_STATE_EMPTY           0U

/**
 * @brief Event slot publication state: device has published an event ready for host consumption.
 * Origin: ORIGINAL_UNCP
 * Design note: Host consumes the record and resets state to EMPTY to return ownership.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_EVENT_STATE_DELIVERED       1U

/**
 * @brief Asynchronous event kind: non-fatal device health warning.
 * Origin: ORIGINAL_UNCP
 * Design note: Distinct sequential event class replacing host-posted async event request queues.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_EVENT_HEALTH_WARNING        1U

/**
 * @brief Asynchronous event kind: thermal throttling entered or exited.
 * Origin: ORIGINAL_UNCP
 * Design note: Reports dynamic clock and power throttling transitions with nanosecond timestamp.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_EVENT_THERMAL_THROTTLE      2U

/**
 * @brief Asynchronous event kind: active power limit changed autonomously by firmware.
 * Origin: ORIGINAL_UNCP
 * Design note: Informs host schedulers when external power limits change without a host request.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_EVENT_POWER_LIMIT_CHANGE    3U

/**
 * @brief Asynchronous event kind: fault isolated to a specific execution context.
 * Origin: ORIGINAL_UNCP
 * Design note: Enables per-context teardown without terminating unrelated contexts in the session.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_EVENT_CONTEXT_FAULT         4U

/**
 * @brief Asynchronous event kind: session-wide fatal fault requiring teardown or reset.
 * Origin: ORIGINAL_UNCP
 * Design note: Complements BAR0 DEV_STATE=FAULT by recording fault details inside the event stream when an EMPTY slot exists.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
#define UNCP_W1_EVENT_SESSION_FAULT         5U

/**
 * @brief PCIe Designated Vendor-Specific Extended Capability layout locating the UNCP-W1 BAR control window.
 * Origin: ORIGINAL_UNCP
 * Design note: Composes the three standard PCI-SIG DVSEC header dwords with four UNCP-W1 discovery fields in 28 bytes without padding; the Designated Vendor ID and DVSEC ID pair scopes the identity so a bare vendor-specific ID is never trusted.
 * Non-copying confirmation: Confirmed not copied from any commercial standard; its first three dwords adopt the cited PCI-SIG DVSEC header baseline.
 */
struct uncp_w1_dvsec {
    /**
     * @brief PCIe Extended Capability header (ID 0x0023, version, next capability offset).
     * Origin: PCI_SIG_BASELINE
     * PCI-SIG reference: PCI Express Base Specification, Extended Capability Header format (32-bit at offset 0x00).
     * Design note: Mandatory container dword linking this record in the PCIe extended capability list.
     * Non-copying confirmation: Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline header format.
     */
    uint32_t ext_cap_hdr;

    /**
     * @brief PCIe DVSEC Header 1 (Designated Vendor ID in bits 15:0, DVSEC Revision in bits 19:16, DVSEC Length in bits 31:20).
     * Origin: PCI_SIG_BASELINE
     * PCI-SIG reference: PCI Express Base Specification, Designated Vendor-Specific Header 1 format (32-bit at offset 0x04).
     * Design note: Mandatory dword carrying UNCP_W1_DVSEC_VENDOR_ID, UNCP_W1_DVSEC_REV, and UNCP_W1_DVSEC_LEN.
     * Non-copying confirmation: Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline header format.
     */
    uint32_t dvsec_hdr1;

    /**
     * @brief PCIe DVSEC Header 2 (DVSEC ID in bits 15:0, bits 31:16 reserved zero).
     * Origin: PCI_SIG_BASELINE
     * PCI-SIG reference: PCI Express Base Specification, Designated Vendor-Specific Header 2 format (32-bit at offset 0x08).
     * Design note: Mandatory dword carrying UNCP_W1_DVSEC_ID, meaningful only together with the Designated Vendor ID in dvsec_hdr1.
     * Non-copying confirmation: Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline header format.
     */
    uint32_t dvsec_hdr2;

    /**
     * @brief UNCP-W1 protocol magic word (must equal UNCP_W1_MAGIC).
     * Origin: ORIGINAL_UNCP
     * Design note: Allows config-space scanners to verify UNCP-W1 before mapping any BAR region.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t magic;

    /**
     * @brief UNCP-W1 protocol version advertised in config space (UNCP_W1_PROTO_VERSION).
     * Origin: ORIGINAL_UNCP
     * Design note: Enables early incompatibility rejection before BAR0 initialization.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t proto_version;

    /**
     * @brief Control window BAR index in bits 2:0 (mask UNCP_W1_DVSEC_BAR_MASK); bits 31:3 reserved zero.
     * Origin: ORIGINAL_UNCP
     * Design note: Decouples hardware BAR placement from fixed BAR0 assumptions while remaining compact.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t bar_and_flags;

    /**
     * @brief Byte offset within the selected BAR where the 4 KiB UNCP-W1 control window begins.
     * Origin: ORIGINAL_UNCP
     * Design note: Must be a multiple of UNCP_W1_WINDOW_ALIGN (4096 bytes) so mapping respects MMU page boundaries.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t window_offset;
};

/**
 * @brief Fixed 64-byte cacheline-sized shared-memory request/response slot header.
 * Origin: ORIGINAL_UNCP
 * Design note: Single-slot ownership record padded explicitly to 64 bytes to isolate adjacent slots per cacheline and replace dual rings, doorbells, and 64B/16B queue entries.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
struct uncp_w1_slot {
    /**
     * @brief Naturally aligned 32-bit atomic ownership publication word (FREE=0, REQUEST=1, RESPONSE=2).
     * Origin: ORIGINAL_UNCP
     * Design note: Placed at offset 0 for direct 32-bit atomic release/acquire synchronization between host and device.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t state;

    /**
     * @brief Slot header schema revision (must equal UNCP_W1_SLOT_FORMAT_V1).
     * Origin: ORIGINAL_UNCP
     * Design note: Lets devices validate slot format explicitly before reading subsequent metadata fields.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint16_t format;

    /**
     * @brief Request operation class (UNCP_W1_KIND_*).
     * Origin: ORIGINAL_UNCP
     * Design note: 16-bit kind space avoids packing flags or opcodes into dense legacy byte encodings.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint16_t kind;

    /**
     * @brief Nonzero 64-bit session identifier matching BAR0 ACTIVE_SESSION.
     * Origin: ORIGINAL_UNCP
     * Design note: Binds every slot transaction explicitly to one session lifetime to catch stale cross-session traffic.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t session_id;

    /**
     * @brief Nonzero 64-bit request identifier unique among in-flight requests within the session.
     * Origin: ORIGINAL_UNCP
     * Design note: 64-bit width avoids wraparound ambiguity without requiring ring-head correlation.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t request_id;

    /**
     * @brief Valid request payload byte count within this slot's BOOT_REQ_STRIDE allocation.
     * Origin: ORIGINAL_UNCP
     * Design note: Bounded length header validated before device reads any bytes from the request payload arena.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t request_bytes;

    /**
     * @brief Zero on REQUEST publication; valid response payload byte count on RESPONSE publication.
     * Origin: ORIGINAL_UNCP
     * Design note: Explicit response length checked against BOOT_RESP_STRIDE and sizeof(struct uncp_w1_resp_hdr) before host parsing.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t response_bytes;

    /**
     * @brief Reserved cacheline-isolation word 0; must be zero on publication.
     * Origin: ORIGINAL_UNCP
     * Design note: Expands struct uncp_w1_slot past 32 bytes to prevent adjacent slot false sharing; rejected if nonzero.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t reserved0;

    /**
     * @brief Reserved cacheline-isolation word 1; must be zero on publication.
     * Origin: ORIGINAL_UNCP
     * Design note: Explicit zero-validated word filling bytes 40..47 of the 64-byte slot record without implicit padding.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t reserved1;

    /**
     * @brief Reserved cacheline-isolation word 2; must be zero on publication.
     * Origin: ORIGINAL_UNCP
     * Design note: Explicit zero-validated word filling bytes 48..55 of the 64-byte slot record without implicit padding.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t reserved2;

    /**
     * @brief Reserved cacheline-isolation word 3; must be zero on publication.
     * Origin: ORIGINAL_UNCP
     * Design note: Completes the 64-byte cacheline-sized slot record with explicit zero validation.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t reserved3;
};

/**
 * @brief Fixed 24-byte header at byte offset 0 of every slot response payload.
 * Origin: ORIGINAL_UNCP
 * Design note: Echoes session and request identity inside the payload alongside a flat 32-bit outcome code.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
struct uncp_w1_resp_hdr {
    /**
     * @brief Echoed 64-bit session identifier of the completed request.
     * Origin: ORIGINAL_UNCP
     * Design note: Redundant payload-level echo lets the host detect torn or cross-session response buffers.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t session_id;

    /**
     * @brief Echoed 64-bit request identifier of the completed request.
     * Origin: ORIGINAL_UNCP
     * Design note: Verified against the slot header and host tracking table before accepting any response body.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t request_id;

    /**
     * @brief Flat 32-bit protocol outcome code (UNCP_W1_OUTCOME_*).
     * Origin: ORIGINAL_UNCP
     * Design note: Eliminates bit-packed status words, phase bits, and retry or more flags from completion encoding.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t outcome;

    /**
     * @brief Context- or operation-specific diagnostic sub-code accompanying outcome.
     * Origin: ORIGINAL_UNCP
     * Design note: Carries secondary fault details cleanly without overloading the primary outcome enum.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t detail_code;
};

/**
 * @brief Fixed 16-byte DMA extent entry passed inside REGION_REGISTER requests.
 * Origin: ORIGINAL_UNCP
 * Design note: Flat address-and-length pair with no chaining bit, reserved bytes, type nibble, or subtype field.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
struct uncp_w1_region_extent {
    /**
     * @brief Host-mapped nonzero IOMMU/DMA base address of this contiguous extent.
     * Origin: ORIGINAL_UNCP
     * Design note: Accepted only inside REGION_REGISTER; compute requests reference opaque region tokens instead.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t dma_addr;

    /**
     * @brief Exact nonzero byte length of this contiguous DMA extent.
     * Origin: ORIGINAL_UNCP
     * Design note: 64-bit width supports large weight and KV allocations without chaining descriptors.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t byte_len;
};

/**
 * @brief Fixed 16-byte header for UNCP_W1_KIND_REGION_REGISTER request payloads.
 * Origin: ORIGINAL_UNCP
 * Design note: Precedes extent_count contiguous struct uncp_w1_region_extent entries inside the slot request buffer.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
struct uncp_w1_region_reg_req {
    /**
     * @brief Permitted device DMA direction bitmask (UNCP_W1_REGION_ACCESS_DEV_READ or DEV_WRITE).
     * Origin: ORIGINAL_UNCP
     * Design note: Unknown upper bits must be zero; enforced before issuing any DMA transfer.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t access_flags;

    /**
     * @brief Owning execution context identifier (zero creates a session-shared region, never a privileged caller bypass).
     * Origin: ORIGINAL_UNCP
     * Design note: Enables per-context isolation so one context cannot access another context's private registered buffers.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t context_id;

    /**
     * @brief Number of struct uncp_w1_region_extent records immediately following this header.
     * Origin: ORIGINAL_UNCP
     * Design note: Request payload length must equal 16 + extent_count * 16 bytes using checked arithmetic.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t extent_count;

    /**
     * @brief Region registration part flags; only UNCP_W1_REGION_PART_MORE may be set, any other bit is rejected.
     * Origin: ORIGINAL_UNCP
     * Design note: Setting PART_MORE creates an OPEN region completed by later REGION_EXTEND requests; zero registers a sealed single-part region.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t reg_flags;
};

/**
 * @brief Fixed 16-byte body following struct uncp_w1_resp_hdr for REGION_REGISTER responses.
 * Origin: ORIGINAL_UNCP
 * Design note: Returns the opaque session-scoped region handle and validated aggregate byte length.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
struct uncp_w1_region_reg_resp {
    /**
     * @brief Opaque nonzero 64-bit token identifying the registered region within the active session.
     * Origin: ORIGINAL_UNCP
     * Design note: Prevents reuse of stale tokens across unregister or session replacement cycles.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t region_token;

    /**
     * @brief Sum of validated extent byte lengths recorded for this region.
     * Origin: ORIGINAL_UNCP
     * Design note: Confirms the device's overflow-checked total size matches the host mapping size.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t total_bytes;
};

/**
 * @brief Fixed 8-byte payload for UNCP_W1_KIND_REGION_UNREGISTER requests.
 * Origin: ORIGINAL_UNCP
 * Design note: Explicitly requests device release of one opaque region token prior to host unmapping.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
struct uncp_w1_region_unreg_req {
    /**
     * @brief Opaque nonzero 64-bit token of the region to unregister from the active session.
     * Origin: ORIGINAL_UNCP
     * Design note: Device returns ERR_BUSY if active operations still hold a reference to this token.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t region_token;
};

/**
 * @brief Fixed 16-byte header for UNCP_W1_KIND_REGION_EXTEND request payloads.
 * Origin: ORIGINAL_UNCP
 * Design note: Precedes extent_count contiguous struct uncp_w1_region_extent entries appended to an OPEN region in wire order so large scattered buffers need no oversized slot stride.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
struct uncp_w1_region_extend_req {
    /**
     * @brief Opaque nonzero token of the OPEN region receiving the appended extents.
     * Origin: ORIGINAL_UNCP
     * Design note: Identifies the region under construction; unknown, ACTIVE, or tombstoned tokens are rejected.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t region_token;

    /**
     * @brief Number of struct uncp_w1_region_extent records immediately following this header.
     * Origin: ORIGINAL_UNCP
     * Design note: Request payload length must equal 16 + extent_count * 16 bytes using checked arithmetic.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t extent_count;

    /**
     * @brief Part bitmask; only UNCP_W1_REGION_PART_MORE may be set, and clearing it seals the region as ACTIVE.
     * Origin: ORIGINAL_UNCP
     * Design note: Explicit final-part marker so the device never infers sealing from extent counts.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t part_flags;
};

/**
 * @brief Fixed 8-byte payload for UNCP_W1_KIND_CONTEXT_CREATE requests.
 * Origin: ORIGINAL_UNCP
 * Design note: Defines the create request now so context identifiers returned to the host fit the frozen region and isolation rules.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
struct uncp_w1_context_create_req {
    /**
     * @brief Reserved creation flags; must be zero in revision 1 and rejected if nonzero.
     * Origin: ORIGINAL_UNCP
     * Design note: Reserves room for future context attributes while keeping the request 8 bytes.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t flags;

    /**
     * @brief Reserved alignment field; must be zero on request and rejected if nonzero.
     * Origin: ORIGINAL_UNCP
     * Design note: Keeps struct size 8 bytes with explicit zeroing to prevent uninitialized host memory leaks.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t reserved;
};

/**
 * @brief Fixed 8-byte body following struct uncp_w1_resp_hdr for successful CONTEXT_CREATE responses.
 * Origin: ORIGINAL_UNCP
 * Design note: Returns the allocated context identifier to the host; error responses carry only the 24-byte response header.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
struct uncp_w1_context_create_resp {
    /**
     * @brief Nonzero monotonic context identifier valid until destroy, quiesce, reset, or session-ending fault.
     * Origin: ORIGINAL_UNCP
     * Design note: Never reused within a session so stale identifiers cannot alias a later context.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t context_id;

    /**
     * @brief Reserved alignment field; must be zero when published by the device.
     * Origin: ORIGINAL_UNCP
     * Design note: Keeps struct size 8 bytes with explicit zeroing to prevent uninitialized device memory leaks.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t reserved;
};

/**
 * @brief Fixed 8-byte payload for UNCP_W1_KIND_CONTEXT_DESTROY requests.
 * Origin: ORIGINAL_UNCP
 * Design note: Passes the identifier returned by CONTEXT_CREATE back to the device for teardown.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
struct uncp_w1_context_destroy_req {
    /**
     * @brief Nonzero context identifier to destroy; zero is rejected as malformed.
     * Origin: ORIGINAL_UNCP
     * Design note: Device returns BUSY while private regions or in-flight executions still reference this context.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t context_id;

    /**
     * @brief Reserved alignment field; must be zero on request and rejected if nonzero.
     * Origin: ORIGINAL_UNCP
     * Design note: Keeps struct size 8 bytes with explicit zeroing to prevent uninitialized host memory leaks.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t reserved;
};

/**
 * @brief Fixed 24-byte bounded slice descriptor referencing a previously registered memory region.
 * Origin: ORIGINAL_UNCP
 * Design note: Used by compute and graph payloads instead of raw physical addresses or chained scatter-gather lists.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
struct uncp_w1_region_slice {
    /**
     * @brief Opaque 64-bit session-scoped token returned by REGION_REGISTER.
     * Origin: ORIGINAL_UNCP
     * Design note: Looked up atomically in the device region table with session, context, and direction authorization checks.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t region_token;

    /**
     * @brief Byte offset relative to the start of the registered region (must satisfy byte_offset <= total_bytes).
     * Origin: ORIGINAL_UNCP
     * Design note: Enables sub-buffer tensor addressing while keeping validation strictly overflow-safe.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t byte_offset;

    /**
     * @brief Nonzero slice byte length (must satisfy byte_len <= total_bytes - byte_offset).
     * Origin: ORIGINAL_UNCP
     * Design note: Checked against remaining region bytes to prohibit zero-length ambiguity and wraparound out-of-bounds DMA.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t byte_len;
};

/**
 * @brief Fixed 64-byte cacheline-sized asynchronous device-to-host event record.
 * Origin: ORIGINAL_UNCP
 * Design note: Dedicated bounded coherent event slot table avoiding host-posted async event requests and preventing event overwrite.
 * Non-copying confirmation: Confirmed not copied from any commercial standard.
 */
struct uncp_w1_event_slot {
    /**
     * @brief Naturally aligned 32-bit atomic ownership word (EMPTY=0, DELIVERED=1).
     * Origin: ORIGINAL_UNCP
     * Design note: Device writes record bytes first and publishes DELIVERED last; host clears to EMPTY after consuming.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint32_t state;

    /**
     * @brief Asynchronous event class code (UNCP_W1_EVENT_*).
     * Origin: ORIGINAL_UNCP
     * Design note: Identifies the semantic meaning of arg0 through arg3 without overloading request outcomes.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint16_t event_kind;

    /**
     * @brief Count of events dropped after the previous delivered event and before this one, saturating at 0xFFFF.
     * Origin: ORIGINAL_UNCP
     * Design note: Pins each drop to an exact position in the delivered sequence without consuming sequence numbers; the BAR0 dropped counter supplies exact totals when this field saturates.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint16_t dropped_before;

    /**
     * @brief Active 64-bit session identifier when the event was generated.
     * Origin: ORIGINAL_UNCP
     * Design note: Lets the host discard stale events immediately after session teardown or reset.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t session_id;

    /**
     * @brief Strictly increasing per-session sequence number starting at 1 and incrementing even on dropped events.
     * Origin: ORIGINAL_UNCP
     * Design note: Lets the host order concurrent event slots and pinpoint exact drop gaps alongside BAR0 EVENT_DROPPED.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t event_seq;

    /**
     * @brief Device monotonic clock timestamp in nanoseconds when the event occurred.
     * Origin: ORIGINAL_UNCP
     * Design note: Provides hardware event ordering context independent of host interrupt latency.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t timestamp_ns;

    /**
     * @brief First event-kind-specific 64-bit payload argument.
     * Origin: ORIGINAL_UNCP
     * Design note: Generic fixed-width argument slot keeping the event record exactly 64 bytes (one cacheline).
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t arg0;

    /**
     * @brief Second event-kind-specific 64-bit payload argument.
     * Origin: ORIGINAL_UNCP
     * Design note: Generic fixed-width argument slot keeping the event record self-contained without DMA chasing.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t arg1;

    /**
     * @brief Third event-kind-specific 64-bit payload argument.
     * Origin: ORIGINAL_UNCP
     * Design note: Generic fixed-width argument slot for context IDs, fault addresses, or threshold values.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t arg2;

    /**
     * @brief Fourth event-kind-specific 64-bit payload argument.
     * Origin: ORIGINAL_UNCP
     * Design note: Completes the 64-byte cacheline event record with zero implicit padding.
     * Non-copying confirmation: Confirmed not copied from any commercial standard.
     */
    uint64_t arg3;
};

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(struct uncp_w1_dvsec) == 28U, "uncp_w1_dvsec size mismatch");
_Static_assert(offsetof(struct uncp_w1_dvsec, ext_cap_hdr) == 0U, "uncp_w1_dvsec.ext_cap_hdr offset");
_Static_assert(offsetof(struct uncp_w1_dvsec, dvsec_hdr1) == 4U, "uncp_w1_dvsec.dvsec_hdr1 offset");
_Static_assert(offsetof(struct uncp_w1_dvsec, dvsec_hdr2) == 8U, "uncp_w1_dvsec.dvsec_hdr2 offset");
_Static_assert(offsetof(struct uncp_w1_dvsec, magic) == 12U, "uncp_w1_dvsec.magic offset");
_Static_assert(offsetof(struct uncp_w1_dvsec, proto_version) == 16U, "uncp_w1_dvsec.proto_version offset");
_Static_assert(offsetof(struct uncp_w1_dvsec, bar_and_flags) == 20U, "uncp_w1_dvsec.bar_and_flags offset");
_Static_assert(offsetof(struct uncp_w1_dvsec, window_offset) == 24U, "uncp_w1_dvsec.window_offset offset");

_Static_assert(sizeof(struct uncp_w1_slot) == 64U, "uncp_w1_slot size mismatch");
_Static_assert(offsetof(struct uncp_w1_slot, state) == 0U, "uncp_w1_slot.state offset");
_Static_assert(offsetof(struct uncp_w1_slot, format) == 4U, "uncp_w1_slot.format offset");
_Static_assert(offsetof(struct uncp_w1_slot, kind) == 6U, "uncp_w1_slot.kind offset");
_Static_assert(offsetof(struct uncp_w1_slot, session_id) == 8U, "uncp_w1_slot.session_id offset");
_Static_assert(offsetof(struct uncp_w1_slot, request_id) == 16U, "uncp_w1_slot.request_id offset");
_Static_assert(offsetof(struct uncp_w1_slot, request_bytes) == 24U, "uncp_w1_slot.request_bytes offset");
_Static_assert(offsetof(struct uncp_w1_slot, response_bytes) == 28U, "uncp_w1_slot.response_bytes offset");
_Static_assert(offsetof(struct uncp_w1_slot, reserved0) == 32U, "uncp_w1_slot.reserved0 offset");
_Static_assert(offsetof(struct uncp_w1_slot, reserved1) == 40U, "uncp_w1_slot.reserved1 offset");
_Static_assert(offsetof(struct uncp_w1_slot, reserved2) == 48U, "uncp_w1_slot.reserved2 offset");
_Static_assert(offsetof(struct uncp_w1_slot, reserved3) == 56U, "uncp_w1_slot.reserved3 offset");

_Static_assert(sizeof(struct uncp_w1_resp_hdr) == 24U, "uncp_w1_resp_hdr size mismatch");
_Static_assert(offsetof(struct uncp_w1_resp_hdr, session_id) == 0U, "uncp_w1_resp_hdr.session_id offset");
_Static_assert(offsetof(struct uncp_w1_resp_hdr, request_id) == 8U, "uncp_w1_resp_hdr.request_id offset");
_Static_assert(offsetof(struct uncp_w1_resp_hdr, outcome) == 16U, "uncp_w1_resp_hdr.outcome offset");
_Static_assert(offsetof(struct uncp_w1_resp_hdr, detail_code) == 20U, "uncp_w1_resp_hdr.detail_code offset");

_Static_assert(sizeof(struct uncp_w1_region_extent) == 16U, "uncp_w1_region_extent size mismatch");
_Static_assert(offsetof(struct uncp_w1_region_extent, dma_addr) == 0U, "uncp_w1_region_extent.dma_addr offset");
_Static_assert(offsetof(struct uncp_w1_region_extent, byte_len) == 8U, "uncp_w1_region_extent.byte_len offset");

_Static_assert(sizeof(struct uncp_w1_region_reg_req) == 16U, "uncp_w1_region_reg_req size mismatch");
_Static_assert(offsetof(struct uncp_w1_region_reg_req, access_flags) == 0U, "uncp_w1_region_reg_req.access_flags offset");
_Static_assert(offsetof(struct uncp_w1_region_reg_req, context_id) == 4U, "uncp_w1_region_reg_req.context_id offset");
_Static_assert(offsetof(struct uncp_w1_region_reg_req, extent_count) == 8U, "uncp_w1_region_reg_req.extent_count offset");
_Static_assert(offsetof(struct uncp_w1_region_reg_req, reg_flags) == 12U, "uncp_w1_region_reg_req.reg_flags offset");

_Static_assert(sizeof(struct uncp_w1_region_reg_resp) == 16U, "uncp_w1_region_reg_resp size mismatch");
_Static_assert(offsetof(struct uncp_w1_region_reg_resp, region_token) == 0U, "uncp_w1_region_reg_resp.region_token offset");
_Static_assert(offsetof(struct uncp_w1_region_reg_resp, total_bytes) == 8U, "uncp_w1_region_reg_resp.total_bytes offset");

_Static_assert(sizeof(struct uncp_w1_region_unreg_req) == 8U, "uncp_w1_region_unreg_req size mismatch");
_Static_assert(offsetof(struct uncp_w1_region_unreg_req, region_token) == 0U, "uncp_w1_region_unreg_req.region_token offset");

_Static_assert(sizeof(struct uncp_w1_region_extend_req) == 16U, "uncp_w1_region_extend_req size mismatch");
_Static_assert(offsetof(struct uncp_w1_region_extend_req, region_token) == 0U, "uncp_w1_region_extend_req.region_token offset");
_Static_assert(offsetof(struct uncp_w1_region_extend_req, extent_count) == 8U, "uncp_w1_region_extend_req.extent_count offset");
_Static_assert(offsetof(struct uncp_w1_region_extend_req, part_flags) == 12U, "uncp_w1_region_extend_req.part_flags offset");

_Static_assert(sizeof(struct uncp_w1_context_create_req) == 8U, "uncp_w1_context_create_req size mismatch");
_Static_assert(offsetof(struct uncp_w1_context_create_req, flags) == 0U, "uncp_w1_context_create_req.flags offset");
_Static_assert(offsetof(struct uncp_w1_context_create_req, reserved) == 4U, "uncp_w1_context_create_req.reserved offset");

_Static_assert(sizeof(struct uncp_w1_context_create_resp) == 8U, "uncp_w1_context_create_resp size mismatch");
_Static_assert(offsetof(struct uncp_w1_context_create_resp, context_id) == 0U, "uncp_w1_context_create_resp.context_id offset");
_Static_assert(offsetof(struct uncp_w1_context_create_resp, reserved) == 4U, "uncp_w1_context_create_resp.reserved offset");

_Static_assert(sizeof(struct uncp_w1_context_destroy_req) == 8U, "uncp_w1_context_destroy_req size mismatch");
_Static_assert(offsetof(struct uncp_w1_context_destroy_req, context_id) == 0U, "uncp_w1_context_destroy_req.context_id offset");
_Static_assert(offsetof(struct uncp_w1_context_destroy_req, reserved) == 4U, "uncp_w1_context_destroy_req.reserved offset");

_Static_assert(sizeof(struct uncp_w1_region_slice) == 24U, "uncp_w1_region_slice size mismatch");
_Static_assert(offsetof(struct uncp_w1_region_slice, region_token) == 0U, "uncp_w1_region_slice.region_token offset");
_Static_assert(offsetof(struct uncp_w1_region_slice, byte_offset) == 8U, "uncp_w1_region_slice.byte_offset offset");
_Static_assert(offsetof(struct uncp_w1_region_slice, byte_len) == 16U, "uncp_w1_region_slice.byte_len offset");

_Static_assert(sizeof(struct uncp_w1_event_slot) == 64U, "uncp_w1_event_slot size mismatch");
_Static_assert(offsetof(struct uncp_w1_event_slot, state) == 0U, "uncp_w1_event_slot.state offset");
_Static_assert(offsetof(struct uncp_w1_event_slot, event_kind) == 4U, "uncp_w1_event_slot.event_kind offset");
_Static_assert(offsetof(struct uncp_w1_event_slot, dropped_before) == 6U, "uncp_w1_event_slot.dropped_before offset");
_Static_assert(offsetof(struct uncp_w1_event_slot, session_id) == 8U, "uncp_w1_event_slot.session_id offset");
_Static_assert(offsetof(struct uncp_w1_event_slot, event_seq) == 16U, "uncp_w1_event_slot.event_seq offset");
_Static_assert(offsetof(struct uncp_w1_event_slot, timestamp_ns) == 24U, "uncp_w1_event_slot.timestamp_ns offset");
_Static_assert(offsetof(struct uncp_w1_event_slot, arg0) == 32U, "uncp_w1_event_slot.arg0 offset");
_Static_assert(offsetof(struct uncp_w1_event_slot, arg1) == 40U, "uncp_w1_event_slot.arg1 offset");
_Static_assert(offsetof(struct uncp_w1_event_slot, arg2) == 48U, "uncp_w1_event_slot.arg2 offset");
_Static_assert(offsetof(struct uncp_w1_event_slot, arg3) == 56U, "uncp_w1_event_slot.arg3 offset");
#endif

#endif

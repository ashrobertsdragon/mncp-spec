"""Deterministic three-way provenance, ABI layout, and anti-cribbing verifier for UNCP-W1.

SPDX-License-Identifier: Apache-2.0 OR MIT

Enforces strict C11 header syntax hygiene, canonical bijective provenance
metadata between include/uncp_abi.h and docs/uncp-abi-provenance.json,
§3.2 register-table and §3.10 constant/struct agreement with uncp-v1.0.md,
preprocessor nesting integrity for include/endian/static-assert guards,
compiled C11 struct layout and macro value evaluation, negative compile checks
for big-endian and missing byte-order macro configurations, and anti-cribbing
separation from legacy NVMe-derived elements documented in UNCP-NVMe.md.
These checks are engineering controls, not legal IP clearance.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

VALID_ORIGINS: frozenset[str] = frozenset(
    {"ORIGINAL_UNCP", "PCI_SIG_BASELINE", "COMPAT_SHIM"}
)
VALID_ACCESS: frozenset[str] = frozenset({"RO", "RW", "WO"})
ALLOWED_ORIGINAL_NON_COPYING_CONFIRMATIONS: frozenset[str] = frozenset(
    {
        "Confirmed not copied from any commercial standard.",
        "Confirmed not copied from any commercial standard; PCI-SIG baseline discovery mechanisms are cited explicitly where referenced.",
        "Confirmed not copied from any commercial standard; its first three dwords adopt the cited PCI-SIG DVSEC header baseline.",
    }
)
ALLOWED_PCI_SIG_NON_COPYING_CONFIRMATIONS: frozenset[str] = frozenset(
    {
        "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline bitfield mask.",
        "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline bitfield shift.",
        "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline capability identifier.",
        "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline class identifier.",
        "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline header format.",
    }
)
ALLOWED_NON_COPYING_CONFIRMATIONS: frozenset[str] = (
    ALLOWED_ORIGINAL_NON_COPYING_CONFIRMATIONS
    | ALLOWED_PCI_SIG_NON_COPYING_CONFIRMATIONS
)
PLAIN_NON_COPYING_CONFIRMATION: str = (
    "Confirmed not copied from any commercial standard."
)
EXPECTED_SPECIAL_NON_COPYING_CONFIRMATIONS: dict[str, str] = {
    "file:uncp-v1.0.md": "Confirmed not copied from any commercial standard; PCI-SIG baseline discovery mechanisms are cited explicitly where referenced.",
    "constant:UNCP_W1_PCIE_CLASS_ACCEL": "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline class identifier.",
    "constant:UNCP_W1_DVSEC_EXT_CAP_ID": "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline capability identifier.",
    "constant:UNCP_W1_DVSEC_EXT_CAP_ID_MASK": "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline bitfield mask.",
    "constant:UNCP_W1_DVSEC_HDR1_VENDOR_ID_MASK": "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline bitfield mask.",
    "constant:UNCP_W1_DVSEC_HDR2_ID_MASK": "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline bitfield mask.",
    "constant:UNCP_W1_DVSEC_HDR1_REV_SHIFT": "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline bitfield shift.",
    "constant:UNCP_W1_DVSEC_HDR1_LEN_SHIFT": "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline bitfield shift.",
    "struct:uncp_w1_dvsec": "Confirmed not copied from any commercial standard; its first three dwords adopt the cited PCI-SIG DVSEC header baseline.",
    "field:uncp_w1_dvsec.ext_cap_hdr": "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline header format.",
    "field:uncp_w1_dvsec.dvsec_hdr1": "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline header format.",
    "field:uncp_w1_dvsec.dvsec_hdr2": "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline header format.",
}
ALLOWED_SPEC_NON_ASCII: frozenset[str] = frozenset(
    {"\u00a7", "\u2013", "\u2014", "\u222a", "\u226a"}
)
EXPECTED_PCI_SIG_BASELINE_ENTRIES: frozenset[str] = frozenset(
    {
        "constant:UNCP_W1_PCIE_CLASS_ACCEL",
        "constant:UNCP_W1_DVSEC_EXT_CAP_ID",
        "constant:UNCP_W1_DVSEC_EXT_CAP_ID_MASK",
        "constant:UNCP_W1_DVSEC_HDR1_VENDOR_ID_MASK",
        "constant:UNCP_W1_DVSEC_HDR1_REV_SHIFT",
        "constant:UNCP_W1_DVSEC_HDR1_LEN_SHIFT",
        "constant:UNCP_W1_DVSEC_HDR2_ID_MASK",
        "field:uncp_w1_dvsec.ext_cap_hdr",
        "field:uncp_w1_dvsec.dvsec_hdr1",
        "field:uncp_w1_dvsec.dvsec_hdr2",
    }
)
EXPECTED_FILE_SPDX: dict[str, str] = {
    "include/uncp_abi.h": "Apache-2.0 OR MIT",
    "uncp-v1.0.md": "CC-BY-4.0",
}
ALLOWED_EXT_CAP_PCI_SIG_SYMBOLS: frozenset[str] = frozenset(
    {
        "UNCP_W1_DVSEC_EXT_CAP_ID",
        "UNCP_W1_DVSEC_EXT_CAP_ID_MASK",
        "uncp_w1_dvsec.ext_cap_hdr",
    }
)
ALLOWED_INCLUDES: frozenset[str] = frozenset(
    {
        "<linux/stddef.h>",
        "<linux/types.h>",
        "<stddef.h>",
        "<stdint.h>",
    }
)
ENDIAN_ERR_BE: str = '#error "UNCP-W1 wire structs require little-endian byte order"'
ENDIAN_ERR_MISSING: str = (
    '#error "UNCP-W1 requires compiler byte-order macros (__BYTE_ORDER__ and __ORDER_LITTLE_ENDIAN__)"'
)
REQUIRED_ENDIAN_GUARD_SEQUENCE: tuple[str, ...] = (
    "#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)",
    "#if (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)",
    ENDIAN_ERR_BE,
    "#endif",
    "#else",
    ENDIAN_ERR_MISSING,
    "#endif",
)
KERNEL_GUARD_LINE: str = "#ifdef __KERNEL__"
STDC_C11_GUARD_LINE: str = "#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)"
STATIC_ASSERT_RE: re.Pattern[str] = re.compile(
    r'^_Static_assert\((?:sizeof|offsetof)\(struct uncp_w1_[a-z0-9_]+(?:, [a-z0-9_]+)?\) == (?:0|[1-9][0-9]*)U, "[a-z0-9_. ]+"\);$'
)
STATIC_ASSERT_SIZEOF_RE: re.Pattern[str] = re.compile(
    r'^_Static_assert\(sizeof\(struct (uncp_w1_[a-z0-9_]+)\) == (0|[1-9][0-9]*)U, "[a-z0-9_. ]+"\);$'
)
STATIC_ASSERT_OFFSETOF_RE: re.Pattern[str] = re.compile(
    r'^_Static_assert\(offsetof\(struct (uncp_w1_[a-z0-9_]+), ([a-z0-9_]+)\) == (0|[1-9][0-9]*)U, "[a-z0-9_. ]+"\);$'
)
ALLOWED_MACRO_VALUE_RE: re.Pattern[str] = re.compile(
    r"^(?:0[xX][0-9a-fA-F]+[uUlL]*|(?:0|[1-9][0-9]*)[uUlL]*|\((?:0[xX][0-9a-fA-F]+|(?:0|[1-9][0-9]*))[uUlL]*\)|\(1U << (?:0|[1-9][0-9]*)\)|UNCP_W1_[A-Z0-9_]+)$"
)
FORBIDDEN_MACRO_EXPR_IDENTIFIERS: tuple[str, ...] = (
    "_Generic",
    "__extension__",
    "__attribute__",
    "__typeof__",
    "typeof",
    "sizeof",
    "offsetof",
    "_Alignof",
    "_Static_assert",
)
EXPECTED_SPEC_ATX_HEADINGS: tuple[str, ...] = (
    "# UNCP Wire Protocol v1 (`UNCP-W1`) Architecture Specification",
    "## 1. System Context",
    "### Facts, assumptions, and unknowns",
    "### Hard constraints",
    "## 2. System Topology",
    "## 3. Protocol Specification (`UNCP-W1`)",
    "### 3.1 PCIe Discovery (`PCI_SIG_BASELINE` + `ORIGINAL_UNCP`)",
    "### 3.2 BAR0 4 KiB Control Window (`UNCP_W1_BAR0_SIZE = 0x1000U`)",
    "### 3.3 Session Bootstrap FSM",
    "### 3.4 Request Slot State Machine & Payload Envelopes",
    "### 3.5 Bulk Memory Region Registration & Context Isolation",
    "### 3.6 Asynchronous Event Table",
    "### 3.7 Lost-Wakeup-Free Notification & Interrupt Arming Protocol",
    "### 3.8 Platform Memory Ordering & DMA Barrier Contract",
    "### 3.9 Failure, Reset, Surprise Removal & DMA Quiesce",
    "### 3.10 Complete Normative Constants, Encodings & Struct Layouts",
    "## 4. Five-Axis Architecture Evaluation Matrix",
    "## 5. File / Struct / Offset / Bitfield Provenance Contract",
    "## 6. Governance, Hostile Scientific Review Criteria & Falsification Plan",
    "### Governance and gate policy",
    "### Reproducibility & archival plan",
    "### Domain-specific acceptance criteria",
    "### Falsification & competing explanations (Trigger 7)",
    "## 7. Phase 2 Dependency-Ordered Module Sequence & Decision Gate",
)
EXPECTED_SPEC_3_2_HEADING: str = (
    "### 3.2 BAR0 4 KiB Control Window (`UNCP_W1_BAR0_SIZE = 0x1000U`)"
)
EXPECTED_SPEC_3_10_HEADING: str = (
    "### 3.10 Complete Normative Constants, Encodings & Struct Layouts"
)
EXPECTED_SPEC_3_10_BULLET_LABELS: frozenset[str] = frozenset(
    {
        "Discovery & alignment (19)",
        "Feature bits for `UNCP_W1_REG_FEATURES` (6)",
        "Capacity bounds (6)",
        "Device states for `UNCP_W1_REG_DEV_STATE` (5)",
        "Fault reasons for `UNCP_W1_REG_FAULT_REASON` (7)",
        "Bootstrap & MSI-X (5)",
        "Slots (4)",
        "Request kinds (11)",
        "Response outcomes (13)",
        "Region access and part bits (3)",
        "Events (7)",
    }
)
EXPECTED_SPEC_3_10_CATEGORY_SYMBOLS: dict[str, frozenset[str]] = {
    "Discovery & alignment (19)": frozenset(
        {
            "UNCP_W1_PCIE_CLASS_ACCEL",
            "UNCP_W1_DVSEC_EXT_CAP_ID",
            "UNCP_W1_DVSEC_EXT_CAP_ID_MASK",
            "UNCP_W1_DVSEC_HDR1_VENDOR_ID_MASK",
            "UNCP_W1_DVSEC_HDR1_REV_SHIFT",
            "UNCP_W1_DVSEC_HDR1_LEN_SHIFT",
            "UNCP_W1_DVSEC_HDR2_ID_MASK",
            "UNCP_W1_DVSEC_VENDOR_ID",
            "UNCP_W1_DVSEC_ID",
            "UNCP_W1_DVSEC_REV",
            "UNCP_W1_DVSEC_LEN",
            "UNCP_W1_DVSEC_BAR_MASK",
            "UNCP_W1_MAGIC",
            "UNCP_W1_PROTO_VERSION",
            "UNCP_W1_PROTO_MAJOR_SHIFT",
            "UNCP_W1_PROTO_MINOR_MASK",
            "UNCP_W1_BAR0_SIZE",
            "UNCP_W1_WINDOW_ALIGN",
            "UNCP_W1_PAYLOAD_STRIDE_ALIGN",
        }
    ),
    "Feature bits for `UNCP_W1_REG_FEATURES` (6)": frozenset(
        {
            "UNCP_W1_FEAT_ATOMIC_STATE32",
            "UNCP_W1_FEAT_MSIX",
            "UNCP_W1_FEAT_FLR",
            "UNCP_W1_FEAT_TUNNELED_LINK",
            "UNCP_W1_FEAT_COHERENT_DMA",
            "UNCP_W1_FEAT_RECOVERY_SCAN",
        }
    ),
    "Capacity bounds (6)": frozenset(
        {
            "UNCP_W1_LIMITS_MAX_SLOTS_MASK",
            "UNCP_W1_LIMITS_MAX_EVENTS_SHIFT",
            "UNCP_W1_LIMITS_MAX_EVENTS_MASK",
            "UNCP_W1_MAX_SLOTS_BOUND",
            "UNCP_W1_MAX_EVENTS_BOUND",
            "UNCP_W1_MIN_REGION_EXTENTS",
        }
    ),
    "Device states for `UNCP_W1_REG_DEV_STATE` (5)": frozenset(
        {
            "UNCP_W1_DEV_STATE_OFFLINE",
            "UNCP_W1_DEV_STATE_IDLE",
            "UNCP_W1_DEV_STATE_ACTIVE",
            "UNCP_W1_DEV_STATE_QUIESCING",
            "UNCP_W1_DEV_STATE_FAULT",
        }
    ),
    "Fault reasons for `UNCP_W1_REG_FAULT_REASON` (7)": frozenset(
        {
            "UNCP_W1_FAULT_NONE",
            "UNCP_W1_FAULT_BOOTSTRAP_INVALID",
            "UNCP_W1_FAULT_SLOT_PROTOCOL",
            "UNCP_W1_FAULT_DMA_FAULT",
            "UNCP_W1_FAULT_WATCHDOG",
            "UNCP_W1_FAULT_HW_INTERNAL",
            "UNCP_W1_FAULT_POWER_LOSS",
        }
    ),
    "Bootstrap & MSI-X (5)": frozenset(
        {
            "UNCP_W1_MSIX_DISABLED",
            "UNCP_W1_BOOT_CTRL_NOP",
            "UNCP_W1_BOOT_CTRL_ATTACH_SESSION",
            "UNCP_W1_BOOT_CTRL_QUIESCE_DETACH",
            "UNCP_W1_BOOT_CTRL_HARD_RESET",
        }
    ),
    "Slots (4)": frozenset(
        {
            "UNCP_W1_SLOT_FORMAT_V1",
            "UNCP_W1_SLOT_STATE_FREE",
            "UNCP_W1_SLOT_STATE_REQUEST",
            "UNCP_W1_SLOT_STATE_RESPONSE",
        }
    ),
    "Request kinds (11)": frozenset(
        {
            "UNCP_W1_KIND_PING",
            "UNCP_W1_KIND_QUERY_INFO",
            "UNCP_W1_KIND_REGION_REGISTER",
            "UNCP_W1_KIND_REGION_UNREGISTER",
            "UNCP_W1_KIND_CANCEL_REQUEST",
            "UNCP_W1_KIND_REGION_EXTEND",
            "UNCP_W1_KIND_CONTEXT_CREATE",
            "UNCP_W1_KIND_CONTEXT_DESTROY",
            "UNCP_W1_KIND_EXEC_COMMAND",
            "UNCP_W1_KIND_POWER_CONTROL",
            "UNCP_W1_KIND_TELEMETRY_READ",
        }
    ),
    "Response outcomes (13)": frozenset(
        {
            "UNCP_W1_OUTCOME_OK",
            "UNCP_W1_OUTCOME_ERR_BAD_FORMAT",
            "UNCP_W1_OUTCOME_ERR_UNKNOWN_KIND",
            "UNCP_W1_OUTCOME_ERR_BAD_LENGTH",
            "UNCP_W1_OUTCOME_ERR_BAD_SESSION",
            "UNCP_W1_OUTCOME_ERR_BAD_REGION",
            "UNCP_W1_OUTCOME_ERR_ACCESS_DENIED",
            "UNCP_W1_OUTCOME_ERR_OUT_OF_RANGE",
            "UNCP_W1_OUTCOME_ERR_NO_RESOURCES",
            "UNCP_W1_OUTCOME_ERR_BUSY",
            "UNCP_W1_OUTCOME_ERR_CANCELLED",
            "UNCP_W1_OUTCOME_ERR_DEVICE_FAULT",
            "UNCP_W1_OUTCOME_ERR_EXEC_FAILED",
        }
    ),
    "Region access and part bits (3)": frozenset(
        {
            "UNCP_W1_REGION_ACCESS_DEV_READ",
            "UNCP_W1_REGION_ACCESS_DEV_WRITE",
            "UNCP_W1_REGION_PART_MORE",
        }
    ),
    "Events (7)": frozenset(
        {
            "UNCP_W1_EVENT_STATE_EMPTY",
            "UNCP_W1_EVENT_STATE_DELIVERED",
            "UNCP_W1_EVENT_HEALTH_WARNING",
            "UNCP_W1_EVENT_THERMAL_THROTTLE",
            "UNCP_W1_EVENT_POWER_LIMIT_CHANGE",
            "UNCP_W1_EVENT_CONTEXT_FAULT",
            "UNCP_W1_EVENT_SESSION_FAULT",
        }
    ),
}
EXPECTED_SPEC_3_2_INTRO: str = (
    "Registers are partitioned into four 256-byte-aligned functional blocks at `0x0100`, `0x0200`, `0x0300`, and `0x0400`. "
    "Offset range `0x0000..0x00FF` is reserved zero so **zero** registers share numeric or semantic offsets with NVMe "
    "(`0x00, 0x08, 0x0C, 0x10, 0x14, 0x1C, 0x20, 0x24, 0x28, 0x30, 0x1000`) or the legacy v0.3 "
    "`include/uncp_abi.h` on the `tainted` branch (`0x00..0x58, 0x1000`). All 64-bit quantities are split into paired 32-bit "
    "registers for tear-free 32-bit MMIO."
)
EXPECTED_SPEC_3_2_HEADER: str = (
    "| Block | Offset | Register Symbol | Width / Access | Reset Value | Origin |"
)
EXPECTED_SPEC_3_2_SEPARATOR: str = "| --- | --- | --- | --- | --- | --- |"
EXPECTED_SPEC_RESERVED_SENTENCE: str = (
    "Offsets `0x0000..0x00FF`, `0x0128..0x01FF`, `0x0218..0x02FF`, "
    "`0x0344..0x03FF`, and `0x0418..0x0FFF` are reserved (reads return `0`, writes ignored)."
)
EXPECTED_REG_RESET_EXACT: dict[str, str] = {
    "UNCP_W1_REG_MAGIC": "`0x31575055`",
    "UNCP_W1_REG_PROTO_VERSION": "`0x00010000`",
    "UNCP_W1_REG_FEATURES": "Device-specific",
    "UNCP_W1_REG_LIMITS_SLOTS": r"`(max_events << 16) \| max_slots`",
    "UNCP_W1_REG_MAX_REQ_BYTES": "Device-specific",
    "UNCP_W1_REG_MAX_RESP_BYTES": "Device-specific",
    "UNCP_W1_REG_MAX_REGIONS": "Device-specific",
    "UNCP_W1_REG_TIMEOUT_MS": "Device-specific (`1..600000` ms)",
    "UNCP_W1_REG_MAX_REGION_BYTES_LO": "Device-specific",
    "UNCP_W1_REG_MAX_REGION_BYTES_HI": "Device-specific",
    "UNCP_W1_REG_DEV_STATE": "`0` (`OFFLINE`) then `1` (`IDLE`)",
    "UNCP_W1_REG_FAULT_REASON": "`0` (`NONE`)",
    "UNCP_W1_REG_RESET_EPOCH": "`0` at power-on; wraps mod `2^32`",
    "UNCP_W1_REG_ACTIVE_SESSION_LO": "`0`",
    "UNCP_W1_REG_ACTIVE_SESSION_HI": "`0`",
    "UNCP_W1_REG_EVENT_DROPPED": "`0` (saturating at `UINT32_MAX`)",
    "UNCP_W1_REG_BOOT_SESSION_LO": "`0`",
    "UNCP_W1_REG_BOOT_SESSION_HI": "`0`",
    "UNCP_W1_REG_BOOT_SLOT_TBL_LO": "`0`",
    "UNCP_W1_REG_BOOT_SLOT_TBL_HI": "`0`",
    "UNCP_W1_REG_BOOT_REQ_ARENA_LO": "`0`",
    "UNCP_W1_REG_BOOT_REQ_ARENA_HI": "`0`",
    "UNCP_W1_REG_BOOT_RESP_ARENA_LO": "`0`",
    "UNCP_W1_REG_BOOT_RESP_ARENA_HI": "`0`",
    "UNCP_W1_REG_BOOT_EVENT_TBL_LO": "`0`",
    "UNCP_W1_REG_BOOT_EVENT_TBL_HI": "`0`",
    "UNCP_W1_REG_BOOT_SLOT_COUNT": "`0`",
    "UNCP_W1_REG_BOOT_EVENT_COUNT": "`0`",
    "UNCP_W1_REG_BOOT_REQ_STRIDE": "`0`",
    "UNCP_W1_REG_BOOT_RESP_STRIDE": "`0`",
    "UNCP_W1_REG_BOOT_MSIX_RESP": "`0xFFFFFFFF`",
    "UNCP_W1_REG_BOOT_MSIX_EVENT": "`0xFFFFFFFF`",
    "UNCP_W1_REG_BOOT_CONTROL": "`0` (`NOP`, self-clearing)",
    "UNCP_W1_REG_HOST_POKE_SEQ": "N/A",
    "UNCP_W1_REG_DEV_RESP_EPOCH": "`0`",
    "UNCP_W1_REG_HOST_ARM_RESP_EPOCH": "`0`",
    "UNCP_W1_REG_DEV_EVENT_EPOCH": "`0`",
    "UNCP_W1_REG_HOST_ARM_EVENT_EPOCH": "`0`",
    "UNCP_W1_REG_POKE_RECOVERED": "`0` (saturating at `UINT32_MAX`)",
}
EXPECTED_REG_ACCESS_EXACT: dict[str, str] = {
    "UNCP_W1_REG_MAGIC": "RO",
    "UNCP_W1_REG_PROTO_VERSION": "RO",
    "UNCP_W1_REG_FEATURES": "RO",
    "UNCP_W1_REG_LIMITS_SLOTS": "RO",
    "UNCP_W1_REG_MAX_REQ_BYTES": "RO",
    "UNCP_W1_REG_MAX_RESP_BYTES": "RO",
    "UNCP_W1_REG_MAX_REGIONS": "RO",
    "UNCP_W1_REG_TIMEOUT_MS": "RO",
    "UNCP_W1_REG_MAX_REGION_BYTES_LO": "RO",
    "UNCP_W1_REG_MAX_REGION_BYTES_HI": "RO",
    "UNCP_W1_REG_DEV_STATE": "RO",
    "UNCP_W1_REG_FAULT_REASON": "RO",
    "UNCP_W1_REG_RESET_EPOCH": "RO",
    "UNCP_W1_REG_ACTIVE_SESSION_LO": "RO",
    "UNCP_W1_REG_ACTIVE_SESSION_HI": "RO",
    "UNCP_W1_REG_EVENT_DROPPED": "RO",
    "UNCP_W1_REG_BOOT_SESSION_LO": "RW",
    "UNCP_W1_REG_BOOT_SESSION_HI": "RW",
    "UNCP_W1_REG_BOOT_SLOT_TBL_LO": "RW",
    "UNCP_W1_REG_BOOT_SLOT_TBL_HI": "RW",
    "UNCP_W1_REG_BOOT_REQ_ARENA_LO": "RW",
    "UNCP_W1_REG_BOOT_REQ_ARENA_HI": "RW",
    "UNCP_W1_REG_BOOT_RESP_ARENA_LO": "RW",
    "UNCP_W1_REG_BOOT_RESP_ARENA_HI": "RW",
    "UNCP_W1_REG_BOOT_EVENT_TBL_LO": "RW",
    "UNCP_W1_REG_BOOT_EVENT_TBL_HI": "RW",
    "UNCP_W1_REG_BOOT_SLOT_COUNT": "RW",
    "UNCP_W1_REG_BOOT_EVENT_COUNT": "RW",
    "UNCP_W1_REG_BOOT_REQ_STRIDE": "RW",
    "UNCP_W1_REG_BOOT_RESP_STRIDE": "RW",
    "UNCP_W1_REG_BOOT_MSIX_RESP": "RW",
    "UNCP_W1_REG_BOOT_MSIX_EVENT": "RW",
    "UNCP_W1_REG_BOOT_CONTROL": "RW",
    "UNCP_W1_REG_HOST_POKE_SEQ": "WO",
    "UNCP_W1_REG_DEV_RESP_EPOCH": "RO",
    "UNCP_W1_REG_HOST_ARM_RESP_EPOCH": "RW",
    "UNCP_W1_REG_DEV_EVENT_EPOCH": "RO",
    "UNCP_W1_REG_HOST_ARM_EVENT_EPOCH": "RW",
    "UNCP_W1_REG_POKE_RECOVERED": "RO",
}
C_TYPE_SIZES: dict[str, int] = {
    "uint8_t": 1,
    "uint16_t": 2,
    "uint32_t": 4,
    "uint64_t": 8,
}
EXPECTED_SHIFT_BIT_RANGES: dict[str, str] = {
    "UNCP_W1_DVSEC_HDR1_REV_SHIFT": "19:16",
    "UNCP_W1_DVSEC_HDR1_LEN_SHIFT": "31:20",
    "UNCP_W1_PROTO_MAJOR_SHIFT": "31:16",
    "UNCP_W1_LIMITS_MAX_EVENTS_SHIFT": "31:16",
}
ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "protocol_name",
        "protocol_version",
        "header_path",
        "spec_path",
        "legal_disclaimer",
        "files",
        "registers",
        "bitfields_and_constants",
        "structs",
    }
)
EXPECTED_HEADER_REL: str = "include/uncp_abi.h"
EXPECTED_SPEC_REL: str = "uncp-v1.0.md"
EXPECTED_SCHEMA_VERSION: str = "1.1"
EXPECTED_PROTOCOL_NAME: str = "UNCP-W1"
EXPECTED_PROTOCOL_VERSION: str = "1.0"
EXPECTED_LEGAL_DISCLAIMER: str = (
    "Engineering provenance attestation and structural anti-cribbing metadata only. "
    "This manifest is not a legal opinion and does not constitute IP clearance."
)
ALLOWED_FILE_KEYS: frozenset[str] = frozenset(
    {
        "path",
        "spdx_license",
        "origin",
        "pci_sig_reference",
        "design_note",
        "copied_from_commercial_standard",
        "non_copying_confirmation",
    }
)
ALLOWED_REG_KEYS: frozenset[str] = frozenset(
    {
        "symbol",
        "offset",
        "width_bits",
        "access",
        "block",
        "origin",
        "pci_sig_reference",
        "design_note",
        "copied_from_commercial_standard",
        "non_copying_confirmation",
    }
)
ALLOWED_CONST_KEYS: frozenset[str] = frozenset(
    {
        "symbol",
        "value",
        "bit_range",
        "origin",
        "pci_sig_reference",
        "design_note",
        "copied_from_commercial_standard",
        "non_copying_confirmation",
    }
)
ALLOWED_STRUCT_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "size_bytes",
        "alignment_bytes",
        "fields",
        "origin",
        "pci_sig_reference",
        "design_note",
        "copied_from_commercial_standard",
        "non_copying_confirmation",
    }
)
ALLOWED_FIELD_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "type",
        "offset",
        "size_bytes",
        "origin",
        "pci_sig_reference",
        "design_note",
        "copied_from_commercial_standard",
        "non_copying_confirmation",
    }
)
ALLOWED_FIELD_TYPES: frozenset[str] = frozenset(
    {"uint8_t", "uint16_t", "uint32_t", "uint64_t"}
)

MIN_NOTE_LEN: int = 20

FORBIDDEN_EXACT_REG_NAMES: frozenset[str] = frozenset(
    {
        "UNCP_W1_REG_CAP",
        "UNCP_W1_REG_VS",
        "UNCP_W1_REG_INTMS",
        "UNCP_W1_REG_INTMC",
        "UNCP_W1_REG_CC",
        "UNCP_W1_REG_CSTS",
        "UNCP_W1_REG_NSSR",
        "UNCP_W1_REG_AQA",
        "UNCP_W1_REG_ASQ",
        "UNCP_W1_REG_ACQ",
        "UNCP_W1_REG_DOORBELL_BASE",
    }
)

FORBIDDEN_TOKENS: frozenset[str] = frozenset(
    {
        "VS",
        "INTMS",
        "INTMC",
        "CC",
        "CSTS",
        "NSSR",
        "AQA",
        "ASQ",
        "ACQ",
        "DOORBELL",
        "SQE",
        "CQE",
        "SGL",
        "SQ",
        "CQ",
        "NVME",
        "SQID",
        "CQID",
        "ASQS",
        "ACQS",
        "IOSQES",
        "IOCQES",
        "MQES",
        "CQR",
        "DSTRD",
        "CDW10",
        "CDW11",
        "CDW12",
        "CDW13",
        "CDW14",
        "CDW15",
    }
)

FORBIDDEN_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "opcode",
        "sq_head",
        "sq_id",
        "cq_id",
        "cdw10",
        "cdw11",
        "cdw12",
        "cdw13",
        "cdw14",
        "cdw15",
        "phase",
        "sct",
        "sc",
        "dnr",
        "nsid",
    }
)

FORBIDDEN_KEYWORDS_IN_BODY: frozenset[str] = frozenset(
    {
        "typedef",
        "union",
        "enum",
        "static",
        "inline",
        "extern",
        "volatile",
        "register",
        "auto",
        "goto",
        "return",
        "for",
        "while",
        "if",
        "switch",
    }
)

FORBIDDEN_MAGIC_VALUES: frozenset[int] = frozenset(
    {
        0x454D564E,
        0x654D564E,
        0x4E564D45,
        0x4E564D65,
        0x50434E55,
        0x554E4350,
        0x47504355,
        0x55435047,
        0x50564B55,
        0x554B5650,
        0x43504355,
        0x55435043,
        0x52504355,
        0x55435052,
    }
)
FORBIDDEN_GLOBAL_LEGACY_CONSTANT_VALUES: frozenset[int] = frozenset(
    {0x554E, 0x00000200, 0x00000300}
)
FORBIDDEN_LEGACY_MACRO_VALUES: dict[str, frozenset[int]] = {
    "UNCP_W1_DVSEC_ID": frozenset({0x554E}),
    "UNCP_W1_PROTO_VERSION": frozenset({0x00000200, 0x00000300}),
}

FORBIDDEN_NVME_REG_OFFSETS: frozenset[int] = frozenset(
    {
        0x0000,
        0x0008,
        0x000C,
        0x0010,
        0x0014,
        0x001C,
        0x0020,
        0x0024,
        0x0028,
        0x0030,
        0x1000,
    }
)

REQUIRED_DOC_TAGS: tuple[str, ...] = (
    "Origin:",
    "Design note:",
    "Non-copying confirmation:",
)

BLOCK_RANGES: dict[int, tuple[int, int]] = {
    0: (0x0100, 0x01FF),
    1: (0x0200, 0x02FF),
    2: (0x0300, 0x03FF),
    3: (0x0400, 0x04FF),
}

RESERVED_REG_RANGES: tuple[tuple[int, int], ...] = (
    (0x0000, 0x00FF),
    (0x0128, 0x01FF),
    (0x0218, 0x02FF),
    (0x0344, 0x03FF),
    (0x0418, 0x0FFF),
)


@dataclass(frozen=True)
class ParsedMacro:
    """Represents a parsed UNCP_W1_* object-like macro and its docstring."""

    name: str
    value: str
    docstring: str


@dataclass(frozen=True)
class ParsedField:
    """Represents a parsed struct field and its preceding Doxygen docstring."""

    name: str
    c_type: str
    docstring: str


@dataclass(frozen=True)
class ParsedStruct:
    """Represents a parsed struct uncp_w1_* definition and its fields."""

    name: str
    docstring: str
    fields: tuple[ParsedField, ...]


def _is_strict_int(value: Any) -> bool:
    """Returns True only for non-boolean Python int values."""
    return isinstance(value, int) and not isinstance(value, bool)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Builds a dict from JSON object pairs while rejecting duplicate keys."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key '{key}' detected in manifest.")
        result[key] = value
    return result


def _reject_json_constant(token: str) -> Any:
    """Rejects non-standard JSON constants such as NaN and Infinity."""
    raise ValueError(f"Forbidden JSON constant: {token}")


def _validate_note_text(label: str, text: Any) -> list[str]:
    """Checks that provenance prose is substantive and free of invisible/control/blank filler chars."""
    if not isinstance(text, str):
        return [f"{label} must be a string."]
    bad_chars = [
        f"U+{ord(ch):04X}"
        for ch in text
        if unicodedata.category(ch) in {"Cf", "Cc", "Cs", "Co", "Cn"}
        or (unicodedata.category(ch).startswith("Z") and ch != " ")
    ]
    if bad_chars:
        return [
            f"{label} contains forbidden invisible or control character(s): {bad_chars[:5]}."
        ]
    non_ascii = [f"U+{ord(ch):04X}" for ch in text if not ch.isascii()]
    if non_ascii:
        return [
            f"{label} must contain only printable visible ASCII characters; found non-ASCII character(s): {non_ascii[:5]}."
        ]
    visible_ascii = sum(
        1 for ch in text if ch.isascii() and (ch.isalnum() or ch in ".,;:()-_/")
    )
    alpha_ascii = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    alpha_words = sum(
        1 for word in text.split() if any(ch.isascii() and ch.isalpha() for ch in word)
    )
    if (
        len(normalize_ws(text)) < MIN_NOTE_LEN
        or visible_ascii < MIN_NOTE_LEN
        or alpha_ascii < 10
        or alpha_words < 3
    ):
        return [
            f"{label} must contain at least {MIN_NOTE_LEN} visible ASCII characters, 10 ASCII letters, and 3 words."
        ]
    return []


def _validate_non_copying_text(
    label: str, text: Any, origin: Any = None, entry_id: str | None = None
) -> list[str]:
    """Ensures non-copying confirmation matches the exact approved canonical attestation string for the entry role."""
    if not isinstance(text, str):
        return []
    norm = normalize_ws(text)
    if entry_id is not None and entry_id in EXPECTED_SPECIAL_NON_COPYING_CONFIRMATIONS:
        expected = EXPECTED_SPECIAL_NON_COPYING_CONFIRMATIONS[entry_id]
        if norm != expected:
            return [
                f"{label} must match an approved canonical non-copying confirmation (exact canonical non-copying confirmation for '{entry_id}', origin '{origin}') without contradictory 'copied' claims."
            ]
        return []
    if origin == "ORIGINAL_UNCP":
        if norm != PLAIN_NON_COPYING_CONFIRMATION:
            return [
                f"{label} must match an approved canonical non-copying confirmation (plain ORIGINAL_UNCP non-copying confirmation for '{entry_id}') without contradictory 'copied' claims."
            ]
        return []
    if origin == "PCI_SIG_BASELINE":
        allowed = ALLOWED_PCI_SIG_NON_COPYING_CONFIRMATIONS
    else:
        allowed = ALLOWED_NON_COPYING_CONFIRMATIONS
    if norm not in allowed:
        return [
            f"{label} must match an approved canonical non-copying confirmation for origin '{origin}' without contradictory 'copied' claims."
        ]
    return []


FORBIDDEN_PROVENANCE_PATTERNS: tuple[str, ...] = (
    r"(?<![A-Za-z0-9])origin\s*:",
    r"(?<![A-Za-z0-9])pci[\s_./-]*sig[\s_./-]*reference\s*:",
    r"(?<![A-Za-z0-9])compat[\s_./-]*shim(?![A-Za-z0-9])",
    r"(?<![A-Za-z0-9])design[\s_./-]*note\s*:",
    r"(?<![A-Za-z0-9])non[\s_./-]*copying[\s_./-]*confirmation\s*:",
    r"(?<![A-Za-z0-9])spdx[\s_./-]*license[\s_./-]*identifier\s*:",
    r"(?<![A-Za-z0-9])(?:re)?co[\s_./-]*p(?:y|ies|ied|ying)",
    r"(?<![A-Za-z0-9])copy[\s_./-]*past(?:e|ed|ing)(?![A-Za-z0-9])",
    r"(?<![A-Za-z0-9])lifted[\s_./-]+verbatim(?![A-Za-z0-9])",
    r"(?<![A-Za-z0-9])nvm[\s_./-]+express(?![A-Za-z0-9])",
    r"(?<![A-Za-z0-9])plagiari(?:sm|st|ze|zed|zing|se|sed|sing)(?![A-Za-z0-9])",
    r"(?<![A-Za-z0-9])(?:not|non)(?:[\s_./-]+a)?[\s_./-]*clean[\s_./-]*room(?![A-Za-z0-9])",
)


def _validate_design_note_contradictions(label: str, text: Any) -> list[str]:
    """Rejects contradictory provenance claims and embedded metadata tags inside provenance prose."""
    if not isinstance(text, str):
        return []
    contradictions = [
        pat
        for pat in FORBIDDEN_PROVENANCE_PATTERNS
        if re.search(pat, text, re.IGNORECASE)
    ]
    if contradictions:
        return [
            f"{label} contains contradictory provenance claim(s): {contradictions}."
        ]
    return []


def normalize_ws(text: str) -> str:
    """Collapses all consecutive whitespace characters into single spaces."""
    return " ".join(text.split())


def parse_doc_tags(
    docstring: str, is_file_doc: bool = False
) -> tuple[dict[str, str], list[str]]:
    """Extracts canonical provenance tags and rejects unexpected or nested docstring lines."""
    tags: dict[str, str] = {}
    errors: list[str] = []
    if "\\" in docstring:
        errors.append("Doxygen docstring contains forbidden backslash character.")
    forbidden_brief_patterns = FORBIDDEN_PROVENANCE_PATTERNS + (
        r"(?<![A-Za-z0-9])nvme(?![A-Za-z0-9])",
    )
    tag_keys = (
        "Origin:",
        "PCI-SIG reference:",
        "Design note:",
        "Non-copying confirmation:",
    )
    brief_seen = False
    file_tag_seen = False
    spdx_tag_seen = False
    trimmed_doc = docstring
    if trimmed_doc.endswith("\r\n"):
        trimmed_doc = trimmed_doc[:-2]
    elif trimmed_doc.endswith(("\n", "\r")):
        trimmed_doc = trimmed_doc[:-1]
    lines = re.split(r"\r\n|\r|\n", trimmed_doc)
    last_idx = len(lines) - 1
    for idx, line in enumerate(lines):
        bad_line_chars = [
            f"U+{ord(ch):04X}" for ch in line if not (32 <= ord(ch) <= 126)
        ]
        if bad_line_chars:
            errors.append(
                f"Doxygen docstring line {idx + 1} contains forbidden invisible, control, or non-ASCII character(s): {bad_line_chars[:5]}."
            )
        s = line.strip(" ")
        if idx == 0 and s in ("", "/**"):
            continue
        if idx == last_idx and s in ("", "*/"):
            continue
        if s == "*":
            continue
        if s == "":
            errors.append("Blank line forbidden inside Doxygen docstring.")
            continue
        if "/**" in s:
            errors.append("Nested/interior '/**' forbidden inside Doxygen docstring.")
            continue
        if "/*" in s:
            errors.append("Nested/interior '/*' forbidden inside Doxygen docstring.")
            continue
        if "*/" in s:
            errors.append("Nested/interior '*/' forbidden inside Doxygen docstring.")
            continue
        if s.startswith("* "):
            body = s[2:]
        else:
            errors.append(f"Unexpected line in Doxygen docstring: '{s}'.")
            continue
        if body.startswith("@brief "):
            if brief_seen:
                errors.append("Duplicate '@brief' line in Doxygen docstring.")
            brief_seen = True
            if any(not (32 <= ord(ch) <= 126) for ch in body):
                errors.append(
                    "Doxygen @brief line must contain printable ASCII characters only."
                )
            bad_patterns = [
                pat
                for pat in forbidden_brief_patterns
                if re.search(pat, body, re.IGNORECASE)
            ]
            if bad_patterns:
                errors.append(
                    f"Forbidden metadata token(s) {bad_patterns} inside @brief line."
                )
            errors.extend(
                _validate_note_text("Doxygen @brief", body[len("@brief ") :])
            )
            continue
        if is_file_doc and body.startswith("@file "):
            if file_tag_seen:
                errors.append("Duplicate '@file' line in Doxygen file docstring.")
            file_tag_seen = True
            raw_file = body[len("@file ") :]
            bad_file_chars = [
                f"U+{ord(ch):04X}" for ch in raw_file if not (32 <= ord(ch) <= 126)
            ]
            if bad_file_chars:
                errors.append(
                    f"Doxygen file docstring '@file' contains forbidden invisible, control, or non-ASCII character(s): {bad_file_chars[:5]}."
                )
            file_val = raw_file.strip()
            if file_val != "uncp_abi.h":
                errors.append(
                    f"Doxygen file docstring '@file' must be 'uncp_abi.h', got '{file_val}'."
                )
            continue
        if is_file_doc and body.startswith("SPDX-License-Identifier:"):
            if spdx_tag_seen:
                errors.append(
                    "Duplicate 'SPDX-License-Identifier:' line in Doxygen file docstring."
                )
            spdx_tag_seen = True
            raw_spdx = body[len("SPDX-License-Identifier:") :]
            bad_spdx_chars = [
                f"U+{ord(ch):04X}" for ch in raw_spdx if not (32 <= ord(ch) <= 126)
            ]
            if bad_spdx_chars:
                errors.append(
                    f"Doxygen file docstring 'SPDX-License-Identifier:' contains forbidden invisible, control, or non-ASCII character(s): {bad_spdx_chars[:5]}."
                )
            spdx_val = raw_spdx.strip()
            if not spdx_val:
                errors.append(
                    "Doxygen file docstring 'SPDX-License-Identifier:' must not be empty."
                )
            continue
        matched_key = next((key for key in tag_keys if body.startswith(key)), None)
        if matched_key is None:
            errors.append(f"Unexpected line in Doxygen docstring: '{s}'.")
            continue
        name = matched_key[:-1]
        if name in tags:
            errors.append(f"Duplicate '{matched_key}' tag in Doxygen docstring.")
        else:
            raw_val = body[len(matched_key) :]
            bad_chars = [
                f"U+{ord(ch):04X}" for ch in raw_val if not (32 <= ord(ch) <= 126)
            ]
            if bad_chars:
                errors.append(
                    f"Doxygen '{matched_key}' contains forbidden invisible, control, or non-ASCII character(s): {bad_chars[:5]}."
                )
            tags[name] = normalize_ws(raw_val)
    if is_file_doc and not file_tag_seen:
        errors.append("Missing required '@file' line in Doxygen file docstring.")
    if is_file_doc and not spdx_tag_seen:
        errors.append(
            "Missing required 'SPDX-License-Identifier:' line in Doxygen file docstring."
        )
    if not brief_seen:
        errors.append("Missing required '@brief' line in Doxygen docstring.")
    return tags, errors


def normalize_c_int(value: str) -> int | None:
    """Parses decimal, hexadecimal, and octal C11 integer literal strings."""
    stripped = value.strip()
    if re.fullmatch(r"0[xX][0-9a-fA-F]+[uUlL]*", stripped):
        return int(stripped.rstrip("uUlL"), 16)
    if re.fullmatch(r"0[0-7]+[uUlL]*", stripped):
        return int(stripped.rstrip("uUlL"), 8)
    if re.fullmatch(r"0[uUlL]*", stripped):
        return 0
    if re.fullmatch(r"[1-9][0-9]*[uUlL]*", stripped):
        return int(stripped.rstrip("uUlL"), 10)
    return None


def _preceding_docstring(text: str, decl_start: int) -> str:
    """Returns the immediately preceding /** ... */ block before decl_start, or empty string."""
    idx = decl_start
    while idx > 0 and text[idx - 1] in " \t\r\n":
        idx -= 1
    if idx < 2 or text[idx - 2 : idx] != "*/":
        return ""
    doc_start = text.rfind("/**", 0, idx - 2)
    if doc_start == -1:
        return ""
    inner = text[doc_start + 3 : idx - 2]
    if "*/" in inner:
        return ""
    return inner


def find_inline_or_nondoc_comments(header_text: str) -> list[str]:
    """Detects forbidden double-slash and non-Doxygen block comments."""
    errors: list[str] = []
    double_slash = "/" + "/"
    if double_slash in header_text:
        for idx, line in enumerate(re.split(r"\r\n|\r|\n", header_text), start=1):
            if double_slash in line:
                errors.append(
                    f"Inline comment forbidden at line {idx}: {line.strip()}"
                )
    pos = 0
    line_no = 1
    line_idx = 0
    while True:
        found = header_text.find("/*", pos)
        if found == -1:
            break
        if (
            header_text[found : found + 3] != "/**"
            or header_text[found : found + 4] == "/**/"
        ):
            seg = header_text[line_idx:found]
            line_no += seg.count("\n") + seg.count("\r") - seg.count("\r\n")
            line_idx = found
            errors.append(f"Non-Doxygen block comment forbidden at line {line_no}")
            pos = found + (4 if header_text[found : found + 4] == "/**/" else 2)
            continue
        end = header_text.find("*/", found + 3)
        if end == -1:
            seg = header_text[line_idx:found]
            line_no += seg.count("\n") + seg.count("\r") - seg.count("\r\n")
            line_idx = found
            errors.append(f"Unclosed Doxygen block comment at line {line_no}")
            break
        nested = header_text.find("/*", found + 3, end)
        while nested != -1:
            seg = header_text[line_idx:nested]
            line_no += seg.count("\n") + seg.count("\r") - seg.count("\r\n")
            line_idx = nested
            errors.append(
                f"Nested block comment opener '/*' forbidden inside Doxygen comment at line {line_no}"
            )
            nested = header_text.find("/*", nested + 2, end)
        pos = end + 2
    return errors


def _strip_docstrings(text: str) -> tuple[str, int, list[str]]:
    """Replaces /** ... */ blocks outside C string/char literals while preserving lines."""
    out: list[str] = []
    errors: list[str] = []
    doc_count = 0
    pos = 0
    n = len(text)
    in_quote: str | None = None
    while pos < n:
        ch = text[pos]
        if in_quote is not None:
            out.append(ch)
            if ch == "\\" and pos + 1 < n:
                out.append(text[pos + 1])
                pos += 2
                continue
            if ch == in_quote:
                in_quote = None
            pos += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
            out.append(ch)
            pos += 1
            continue
        if text.startswith("/**", pos) and not text.startswith("/**/", pos):
            end = text.find("*/", pos + 3)
            if end == -1:
                errors.append("Unclosed Doxygen block comment encountered during stripping.")
                break
            if text.find("/*", pos + 3, end) != -1:
                errors.append(
                    "Nested block comment opener '/*' encountered inside Doxygen comment during stripping."
                )
            chunk = text[pos : end + 2]
            out.append("".join(re.findall(r"\r\n|\r|\n", chunk)))
            doc_count += 1
            pos = end + 2
            continue
        out.append(ch)
        pos += 1
    return "".join(out), doc_count, errors


def _validate_preprocessor_and_parse_macros(
    header_text: str, no_docs: str
) -> tuple[
    list[ParsedMacro],
    dict[str, int],
    dict[tuple[str, str], int],
    int,
    int,
    list[str],
]:
    """Enforces preprocessor nesting stack, include/endian/C11 guards, and parses macros and _Static_asserts."""
    errors: list[str] = []
    macros: list[ParsedMacro] = []
    seen_macros: set[str] = set()
    sizeof_asserts: dict[str, int] = {}
    offsetof_asserts: dict[tuple[str, str], int] = {}
    sizeof_total = 0
    offsetof_total = 0

    raw_lines = re.findall(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+", header_text)
    stripped_lines = re.findall(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+", no_docs)
    if len(raw_lines) != len(stripped_lines):
        errors.append("Internal parser invariant violated: docstring strip changed line count.")
        return macros, sizeof_asserts, offsetof_asserts, 0, 0, errors

    nonblank_stripped: list[tuple[int, str]] = [
        (idx, line.strip())
        for idx, line in enumerate(stripped_lines, start=1)
        if line.strip()
    ]
    if len(nonblank_stripped) < 3:
        errors.append("Header is missing required include guard structure.")
        return macros, sizeof_asserts, offsetof_asserts, 0, 0, errors

    if nonblank_stripped[0][1] != "#ifndef UNCP_ABI_H":
        errors.append(
            f"First directive must be '#ifndef UNCP_ABI_H', got line {nonblank_stripped[0][0]}: {nonblank_stripped[0][1]}"
        )
    if nonblank_stripped[1][1] != "#define UNCP_ABI_H":
        errors.append(
            f"Second directive must be '#define UNCP_ABI_H', got line {nonblank_stripped[1][0]}: {nonblank_stripped[1][1]}"
        )
    last_nonblank_line_no, last_nonblank_text = nonblank_stripped[-1]
    if last_nonblank_text != "#endif":
        errors.append(
            f"Final non-blank line must be closing '#endif' for UNCP_ABI_H, got line {last_nonblank_line_no}: {last_nonblank_text}"
        )

    stack: list[tuple[str, bool, int]] = []
    guard_define_seen = False
    guard_closed_at_line: int | None = None
    kernel_guard_count = 0
    stdc_c11_guard_count = 0
    kernel_if_includes: set[str] = set()
    kernel_else_includes: set[str] = set()
    endian_seq_matches = 0
    endian_lines_consumed: set[int] = set()
    guard_lines_only: list[tuple[int, str]] = [
        (idx, text) for idx, text in nonblank_stripped
    ]
    for pos_idx in range(len(guard_lines_only) - len(REQUIRED_ENDIAN_GUARD_SEQUENCE) + 1):
        window = tuple(
            guard_lines_only[pos_idx + off][1]
            for off in range(len(REQUIRED_ENDIAN_GUARD_SEQUENCE))
        )
        if window == REQUIRED_ENDIAN_GUARD_SEQUENCE:
            endian_seq_matches += 1
            for off in range(len(REQUIRED_ENDIAN_GUARD_SEQUENCE)):
                endian_lines_consumed.add(guard_lines_only[pos_idx + off][0])

    raw_offset = 0
    for line_no, (raw_line, doc_stripped_line) in enumerate(
        zip(raw_lines, stripped_lines), start=1
    ):
        stripped = doc_stripped_line.strip()
        if not stripped:
            raw_offset += len(raw_line)
            continue

        if stripped.startswith("#"):
            if doc_stripped_line[0] != "#" or raw_line[0] != "#":
                errors.append(
                    f"Indented or inline preprocessor directive forbidden at line {line_no}: {raw_line.strip()}"
                )
            if guard_closed_at_line is not None:
                errors.append(
                    f"Directive after closing UNCP_ABI_H #endif forbidden at line {line_no}: {stripped}"
                )

            if stripped == "#ifndef UNCP_ABI_H":
                if stack or line_no != nonblank_stripped[0][0]:
                    errors.append(f"Misplaced '#ifndef UNCP_ABI_H' at line {line_no}.")
                stack.append(("header_guard", True, line_no))
            elif stripped == "#define UNCP_ABI_H":
                if guard_define_seen or len(stack) != 1 or stack[0][0] != "header_guard":
                    errors.append(f"Duplicate or misplaced '#define UNCP_ABI_H' at line {line_no}.")
                guard_define_seen = True
            elif stripped.startswith("#undef"):
                errors.append(f"Forbidden #undef directive at line {line_no}: {stripped}")
            elif stripped.startswith("#define"):
                if len(stack) != 1 or stack[0][0] != "header_guard":
                    errors.append(
                        f"Macro directive outside unconditional UNCP_ABI_H scope at line {line_no}: {stripped}"
                    )
                if re.match(r"^#define\s+[A-Za-z_][A-Za-z0-9_]*\(", stripped):
                    errors.append(
                        f"Function-like macro forbidden at line {line_no}: {stripped}"
                    )
                else:
                    m = re.fullmatch(
                        r"#define\s+(UNCP_W1_[A-Z0-9_]+)\s+([^\s].*)", stripped
                    )
                    if not m:
                        errors.append(
                            f"Disallowed or unprefixed #define at line {line_no}: {stripped}"
                        )
                    else:
                        name, value = m.group(1), m.group(2).strip()
                        if '"' in value or "'" in value:
                            errors.append(
                                f"String or char literal forbidden in macro {name} at line {line_no}: {stripped}"
                            )
                        for bad_ident in FORBIDDEN_MACRO_EXPR_IDENTIFIERS:
                            if re.search(rf"\b{re.escape(bad_ident)}\b", value):
                                errors.append(
                                    f"Forbidden expression operator '{bad_ident}' in macro {name} at line {line_no}."
                                )
                        if not ALLOWED_MACRO_VALUE_RE.fullmatch(value):
                            errors.append(
                                f"Disallowed macro value syntax for {name} at line {line_no}: '{value}'."
                            )
                        if name in seen_macros:
                            errors.append(f"Duplicate #define {name} at line {line_no}.")
                        seen_macros.add(name)
                        doc = _preceding_docstring(header_text, raw_offset)
                        if not doc:
                            errors.append(
                                f"Macro {name} is missing a preceding Doxygen docstring."
                            )
                        macros.append(ParsedMacro(name=name, value=value, docstring=doc))
            elif stripped.startswith("#include"):
                if len(stack) != 2 or stack[0][0] != "header_guard" or stack[1][0] != "kernel":
                    errors.append(
                        f"Unexpected #include nesting at line {line_no}: {stripped}"
                    )
                inc = stripped[len("#include") :].strip()
                if inc not in ALLOWED_INCLUDES:
                    errors.append(f"Unexpected #include at line {line_no}: {stripped}")
                elif len(stack) == 2 and stack[1][0] == "kernel":
                    bucket = kernel_if_includes if stack[1][1] else kernel_else_includes
                    if inc in bucket:
                        errors.append(f"Duplicate #include {inc} at line {line_no}.")
                    bucket.add(inc)
            elif stripped == KERNEL_GUARD_LINE:
                if kernel_guard_count > 0 or len(stack) != 1 or stack[0][0] != "header_guard":
                    errors.append(f"Misplaced or duplicate '#ifdef __KERNEL__' at line {line_no}.")
                kernel_guard_count += 1
                stack.append(("kernel", True, line_no))
            elif stripped == "#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)":
                if len(stack) != 1 or stack[0][0] != "header_guard":
                    errors.append(f"Misplaced endian guard outer '#if' at line {line_no}.")
                elif macros or re.search(
                    r"\bstruct\s+uncp_w1_", "".join(stripped_lines[: line_no - 1])
                ):
                    errors.append(
                        f"Endian guard at line {line_no} must appear before any UNCP_W1_* macros or struct declarations."
                    )
                elif line_no not in endian_lines_consumed:
                    errors.append(
                        f"Endian guard at line {line_no} does not match exact required 7-line sequence."
                    )
                stack.append(("endian_outer", True, line_no))
            elif stripped == "#if (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)":
                if (
                    len(stack) != 2
                    or stack[0][0] != "header_guard"
                    or stack[1][0] != "endian_outer"
                    or not stack[1][1]
                    or line_no not in endian_lines_consumed
                ):
                    errors.append(f"Misplaced endian comparison '#if' at line {line_no}.")
                stack.append(("endian_inner", True, line_no))
            elif stripped == ENDIAN_ERR_BE:
                if (
                    len(stack) != 3
                    or stack[1][0] != "endian_outer"
                    or not stack[1][1]
                    or stack[2][0] != "endian_inner"
                    or not stack[2][1]
                ):
                    errors.append(f"Misplaced big-endian '#error' at line {line_no}.")
            elif stripped == ENDIAN_ERR_MISSING:
                if (
                    len(stack) != 2
                    or stack[1][0] != "endian_outer"
                    or stack[1][1]
                ):
                    errors.append(f"Misplaced missing-endian-macro '#error' at line {line_no}.")
            elif stripped == STDC_C11_GUARD_LINE:
                if len(stack) != 1 or stack[0][0] != "header_guard":
                    errors.append(
                        f"Misplaced C11 _Static_assert guard at line {line_no}."
                    )
                stdc_c11_guard_count += 1
                stack.append(("stdc_c11", True, line_no))
            elif stripped == "#else":
                if not stack:
                    errors.append(f"Unmatched '#else' at line {line_no}.")
                else:
                    kind, is_if_branch, open_line = stack[-1]
                    if not is_if_branch or kind not in {"kernel", "endian_outer"}:
                        errors.append(
                            f"Unexpected or duplicate '#else' for '{kind}' (opened line {open_line}) at line {line_no}."
                        )
                    stack[-1] = (kind, False, open_line)
            elif stripped == "#endif":
                if not stack:
                    errors.append(f"Unmatched '#endif' at line {line_no}.")
                else:
                    closed_kind, _, _ = stack.pop()
                    if closed_kind == "header_guard":
                        guard_closed_at_line = line_no
                        if line_no != last_nonblank_line_no:
                            errors.append(
                                f"Early closing '#endif' for UNCP_ABI_H at line {line_no} before final line {last_nonblank_line_no}."
                            )
            else:
                errors.append(
                    f"Unexpected preprocessor directive at line {line_no}: {stripped}"
                )
        else:
            if guard_closed_at_line is not None:
                errors.append(
                    f"Content after closing UNCP_ABI_H '#endif' forbidden at line {line_no}: {stripped}"
                )
            elif stripped.startswith("_Static_assert"):
                if (
                    len(stack) != 2
                    or stack[0][0] != "header_guard"
                    or stack[1][0] != "stdc_c11"
                    or not stack[1][1]
                ):
                    errors.append(
                        f"_Static_assert outside unconditional C11 guard at line {line_no}: {stripped}"
                    )
                if raw_line[0] != "_":
                    errors.append(f"Indented _Static_assert forbidden: {raw_line.rstrip()}")
                if not STATIC_ASSERT_RE.fullmatch(stripped):
                    errors.append(f"Malformed or compound _Static_assert line: {stripped}")
                else:
                    sm_size = STATIC_ASSERT_SIZEOF_RE.fullmatch(stripped)
                    sm_off = STATIC_ASSERT_OFFSETOF_RE.fullmatch(stripped)
                    if sm_size:
                        sizeof_total += 1
                        s_name, sz_val = sm_size.group(1), int(sm_size.group(2))
                        if s_name in sizeof_asserts:
                            errors.append(
                                f"Duplicate sizeof _Static_assert for struct {s_name} at line {line_no}."
                            )
                        sizeof_asserts[s_name] = sz_val
                    elif sm_off:
                        offsetof_total += 1
                        key = (sm_off.group(1), sm_off.group(2))
                        off_val = int(sm_off.group(3))
                        if key in offsetof_asserts:
                            errors.append(
                                f"Duplicate offsetof _Static_assert for {key[0]}.{key[1]} at line {line_no}."
                            )
                        offsetof_asserts[key] = off_val
            elif len(stack) != 1 or stack[0][0] != "header_guard":
                errors.append(
                    f"Body declaration outside unconditional UNCP_ABI_H scope at line {line_no}: {stripped}"
                )

        raw_offset += len(raw_line)

    if stack:
        errors.append(
            f"Unclosed preprocessor conditional(s) at EOF: {[item[0] for item in stack]}."
        )
    if not guard_define_seen:
        errors.append("Missing required include guard #define UNCP_ABI_H.")
    if endian_seq_matches != 1:
        errors.append(
            f"Expected exactly 1 contiguous 7-line little-endian guard block, found {endian_seq_matches}."
        )
    if kernel_guard_count != 1:
        errors.append(
            f"Expected exactly 1 '#ifdef __KERNEL__' include block, found {kernel_guard_count}."
        )
    if stdc_c11_guard_count != 1:
        errors.append(
            f"Expected exactly 1 C11 _Static_assert guard block, found {stdc_c11_guard_count}."
        )
    if kernel_if_includes != {"<linux/stddef.h>", "<linux/types.h>"}:
        errors.append(
            f"Kernel #ifdef __KERNEL__ includes must be exactly [<linux/stddef.h>, <linux/types.h>], got {sorted(kernel_if_includes)}."
        )
    if kernel_else_includes != {"<stddef.h>", "<stdint.h>"}:
        errors.append(
            f"Userspace #else includes must be exactly [<stddef.h>, <stdint.h>], got {sorted(kernel_else_includes)}."
        )
    return (
        macros,
        sizeof_asserts,
        offsetof_asserts,
        sizeof_total,
        offsetof_total,
        errors,
    )


def _validate_body_and_parse_structs(
    header_text: str, no_docs: str
) -> tuple[list[ParsedStruct], list[str]]:
    """Rejects forbidden C constructs and parses every struct uncp_w1_* definition."""
    errors: list[str] = []
    structs: list[ParsedStruct] = []
    seen_structs: set[str] = set()

    body_lines: list[str] = []
    compound_assert_lines: list[str] = []
    for raw_line in no_docs.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("#"):
            continue
        if "#" in stripped:
            errors.append(f"Unexpected preprocessor token '#' in body: {stripped}")
        if stripped.startswith("_Static_assert"):
            if not STATIC_ASSERT_RE.fullmatch(stripped):
                compound_assert_lines.append(stripped)
            continue
        body_lines.append(raw_line)
    body = "\n".join(body_lines)
    keyword_scan_text = body + ("\n" + "\n".join(compound_assert_lines) if compound_assert_lines else "")

    for kw in sorted(FORBIDDEN_KEYWORDS_IN_BODY):
        if re.search(rf"\b{kw}\b", keyword_scan_text):
            errors.append(f"Forbidden C keyword '{kw}' found in wire header body.")

    if "[" in body or "]" in body:
        errors.append("Array declarators are forbidden in UNCP-W1 wire header.")
    if ":" in body:
        errors.append("Bitfield declarators are forbidden in UNCP-W1 wire header.")

    residual_spans: list[tuple[int, int]] = []
    for sm in re.finditer(r"struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{(.*?)\}\s*;", body, re.DOTALL):
        line_start = body.rfind("\n", 0, sm.start()) + 1
        prefix = body[line_start : sm.start()]
        if prefix.strip() != "" or prefix != "":
            errors.append(
                f"Indented or inline struct declaration forbidden: struct {sm.group(1)}."
            )
        s_name = sm.group(1)
        s_body = sm.group(2)
        residual_spans.append((sm.start(), sm.end()))
        if not re.fullmatch(r"uncp_w1_[a-z0-9_]+", s_name):
            errors.append(f"Struct name '{s_name}' violates uncp_w1_* naming rule.")
        if s_name in seen_structs:
            errors.append(f"Duplicate struct definition '{s_name}'.")
        seen_structs.add(s_name)
        if "struct" in s_body or "{" in s_body or "}" in s_body:
            errors.append(f"Nested struct or block forbidden inside struct {s_name}.")

        orig_match = re.search(
            rf"^struct\s+{re.escape(s_name)}\s*\{{(.*?)\}}\s*;",
            header_text,
            re.MULTILINE | re.DOTALL,
        )
        s_doc = _preceding_docstring(header_text, orig_match.start()) if orig_match else ""
        if not s_doc:
            errors.append(f"Struct {s_name} is missing a preceding Doxygen docstring.")
        orig_body = orig_match.group(1) if orig_match else ""

        fields: list[ParsedField] = []
        seen_fields: set[str] = set()
        for stmt in s_body.split(";"):
            cleaned = stmt.strip()
            if not cleaned:
                continue
            fm = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)", cleaned)
            if not fm:
                errors.append(
                    f"Unsupported declaration inside struct {s_name}: '{cleaned}'."
                )
                continue
            f_type, f_name = fm.group(1), fm.group(2)
            if f_type not in ALLOWED_FIELD_TYPES:
                errors.append(
                    f"Field {s_name}.{f_name} uses disallowed type '{f_type}'."
                )
            if f_name in seen_fields:
                errors.append(f"Duplicate field {s_name}.{f_name}.")
            seen_fields.add(f_name)
            orig_fm = re.search(
                rf"^[ \t]*{re.escape(f_type)}\s+{re.escape(f_name)}\s*;",
                orig_body,
                re.MULTILINE,
            )
            f_doc = _preceding_docstring(orig_body, orig_fm.start()) if orig_fm else ""
            if not f_doc:
                errors.append(
                    f"Field {s_name}.{f_name} is missing a preceding Doxygen docstring."
                )
            fields.append(ParsedField(name=f_name, c_type=f_type, docstring=f_doc))
        structs.append(ParsedStruct(name=s_name, docstring=s_doc, fields=tuple(fields)))

    leftover_parts: list[str] = []
    cursor = 0
    for start, end in residual_spans:
        leftover_parts.append(body[cursor:start])
        cursor = end
    leftover_parts.append(body[cursor:])
    leftover = "".join(leftover_parts).strip()
    if leftover:
        snippet = normalize_ws(leftover)[:160]
        errors.append(f"Unexpected declarations outside struct uncp_w1_* blocks: {snippet}")

    return structs, errors


def parse_header(
    header_text: str,
) -> tuple[
    str,
    list[ParsedMacro],
    list[ParsedStruct],
    int,
    dict[str, int],
    dict[tuple[str, str], int],
    int,
    int,
    list[str],
]:
    """Parses file-level docstring, macros, structs, and _Static_assert maps."""
    file_doc = ""
    first_doc = header_text.find("/**")
    file_doc_pos_errors: list[str] = []
    if not header_text.lstrip().startswith("/**") or first_doc == -1:
        file_doc_pos_errors.append(
            "Header @file/SPDX Doxygen docstring must be the first token before '#ifndef UNCP_ABI_H'."
        )
    else:
        end_doc = header_text.find("*/", first_doc + 3)
        ifndef_pos = header_text.find("#ifndef UNCP_ABI_H")
        if end_doc != -1:
            file_doc = header_text[first_doc + 3 : end_doc]
            if ifndef_pos != -1 and end_doc >= ifndef_pos:
                file_doc_pos_errors.append(
                    "Header @file/SPDX Doxygen docstring must end before '#ifndef UNCP_ABI_H'."
                )
        else:
            file_doc_pos_errors.append("Unterminated header @file Doxygen docstring.")
    no_docs, doc_count, strip_errors = _strip_docstrings(header_text)
    strip_errors = file_doc_pos_errors + strip_errors
    (
        macros,
        sizeof_asserts,
        offsetof_asserts,
        sizeof_total,
        offsetof_total,
        macro_errors,
    ) = _validate_preprocessor_and_parse_macros(header_text, no_docs)
    structs, struct_errors = _validate_body_and_parse_structs(header_text, no_docs)
    return (
        file_doc,
        macros,
        structs,
        doc_count,
        sizeof_asserts,
        offsetof_asserts,
        sizeof_total,
        offsetof_total,
        strip_errors + macro_errors + struct_errors,
    )


def _extract_header_spdx(header_text: str, file_doc: str) -> tuple[str, list[str]]:
    """Extracts the sole SPDX-License-Identifier across the header and requires sole '@file uncp_abi.h'."""
    errors: list[str] = []
    all_matches = re.findall(
        r"SPDX-License-Identifier\s*:", header_text, re.IGNORECASE
    )
    if len(all_matches) != 1:
        return "", [
            f"Header must contain exactly 1 SPDX-License-Identifier tag, found {len(all_matches)}."
        ]
    at_file_lines: list[str] = []
    for line in header_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("*"):
            stripped = stripped[1:].strip()
        if re.search(r"@file\b", stripped):
            at_file_lines.append(stripped)
    if len(at_file_lines) != 1 or at_file_lines[0] != "@file uncp_abi.h":
        errors.append(
            f"Header must contain exactly 1 '@file uncp_abi.h' tag, found {at_file_lines!r}."
        )
    file_matches = re.findall(r"SPDX-License-Identifier:([^\r\n]*)", file_doc)
    if len(file_matches) != 1:
        errors.append(
            "Header SPDX-License-Identifier tag must appear inside the @file Doxygen docstring."
        )
        return "", errors
    raw_spdx = file_matches[0].strip()
    spdx = raw_spdx[:-2].strip() if raw_spdx.endswith("*/") else raw_spdx
    if not spdx:
        errors.append("Header SPDX-License-Identifier tag must not be empty.")
        return "", errors
    return spdx, errors


def _extract_spec_spdx(spec_text: str) -> tuple[str, list[str]]:
    """Extracts the sole SPDX-License-Identifier HTML comment required on line 1 of the spec."""
    all_matches = re.findall(
        r"SPDX-License-Identifier\s*:", spec_text, re.IGNORECASE
    )
    comment_matches = re.findall(
        r"<!--[ \t]*SPDX-License-Identifier:[ \t]*([^>]+?)[ \t]*-->", spec_text
    )
    if len(all_matches) != 1 or len(comment_matches) != 1:
        return "", [
            f"Spec must contain exactly 1 SPDX-License-Identifier comment, found {len(all_matches)} total and {len(comment_matches)} HTML comment(s)."
        ]
    lines = _split_commonmark_lines(spec_text)
    if not lines or not re.fullmatch(
        r"<!--[ \t]*SPDX-License-Identifier:[ \t]*[^>]+?[ \t]*-->[ \t]*", lines[0]
    ):
        return "", [
            "Spec SPDX-License-Identifier HTML comment must appear alone on line 1."
        ]
    spdx = comment_matches[0].strip()
    if not spdx:
        return "", ["Spec SPDX-License-Identifier HTML comment must not be empty."]
    return spdx, []


def validate_doc_provenance(
    label: str, docstring: str, is_file_doc: bool = False
) -> tuple[dict[str, str], list[str]]:
    """Checks required provenance tags inside a header Doxygen docstring."""
    tags, errors = parse_doc_tags(docstring, is_file_doc=is_file_doc)
    for tag in REQUIRED_DOC_TAGS:
        key = tag[:-1]
        if key not in tags or not tags[key]:
            errors.append(f"{label}: missing '{tag}' in Doxygen docstring.")
    origin = tags.get("Origin", "")
    expected_origin = (
        "PCI_SIG_BASELINE"
        if label in EXPECTED_PCI_SIG_BASELINE_ENTRIES
        else "ORIGINAL_UNCP"
    )
    if origin and origin not in VALID_ORIGINS:
        errors.append(f"{label}: invalid Origin '{origin}' in Doxygen docstring.")
    elif origin == "COMPAT_SHIM":
        errors.append(f"{label}: COMPAT_SHIM is forbidden in UNCP-W1.")
    elif origin and origin != expected_origin:
        errors.append(f"{label}: origin must be '{expected_origin}', got '{origin}'.")
    if origin == "PCI_SIG_BASELINE":
        errors.extend(
            _validate_note_text(
                f"{label}: 'PCI-SIG reference:'", tags.get("PCI-SIG reference", "")
            )
        )
        errors.extend(
            _validate_design_note_contradictions(
                f"{label}: 'PCI-SIG reference:'", tags.get("PCI-SIG reference")
            )
        )
    elif "PCI-SIG reference" in tags:
        errors.append(
            f"{label}: non-PCI_SIG_BASELINE entry must not carry 'PCI-SIG reference:'."
        )
    errors.extend(
        _validate_note_text(f"{label}: 'Design note:'", tags.get("Design note", ""))
    )
    errors.extend(
        _validate_design_note_contradictions(
            f"{label}: 'Design note:'", tags.get("Design note")
        )
    )
    errors.extend(
        _validate_note_text(
            f"{label}: 'Non-copying confirmation:'",
            tags.get("Non-copying confirmation", ""),
        )
    )
    errors.extend(
        _validate_non_copying_text(
            f"{label}: 'Non-copying confirmation:'",
            tags.get("Non-copying confirmation"),
            origin=tags.get("Origin"),
            entry_id=label,
        )
    )
    return tags, errors


def validate_manifest_entry(
    label: str, entry: dict[str, Any], allowed_keys: frozenset[str]
) -> list[str]:
    """Validates provenance metadata rules and exact key allowlist on a JSON entry."""
    errors: list[str] = []
    extra_keys = set(entry.keys()) - allowed_keys
    if extra_keys:
        errors.append(
            f"Manifest {label}: unexpected extra key(s) {sorted(extra_keys)}."
        )
    origin = entry.get("origin")
    expected_origin = (
        "PCI_SIG_BASELINE"
        if label in EXPECTED_PCI_SIG_BASELINE_ENTRIES
        else "ORIGINAL_UNCP"
    )
    if not isinstance(origin, str) or origin not in VALID_ORIGINS:
        errors.append(f"Manifest {label}: invalid origin '{origin}'.")
    elif origin == "COMPAT_SHIM":
        errors.append(f"Manifest {label}: COMPAT_SHIM is forbidden in UNCP-W1.")
    elif origin != expected_origin:
        errors.append(
            f"Manifest {label}: origin must be '{expected_origin}', got '{origin}'."
        )
    if entry.get("copied_from_commercial_standard") is not False:
        errors.append(
            f"Manifest {label}: copied_from_commercial_standard must be strictly false."
        )
    errors.extend(
        _validate_note_text(f"Manifest {label}: design_note", entry.get("design_note"))
    )
    errors.extend(
        _validate_design_note_contradictions(
            f"Manifest {label}: design_note", entry.get("design_note")
        )
    )
    errors.extend(
        _validate_note_text(
            f"Manifest {label}: non_copying_confirmation",
            entry.get("non_copying_confirmation"),
        )
    )
    errors.extend(
        _validate_non_copying_text(
            f"Manifest {label}: non_copying_confirmation",
            entry.get("non_copying_confirmation"),
            origin=origin,
            entry_id=label,
        )
    )
    pci_ref = entry.get("pci_sig_reference")
    if origin == "PCI_SIG_BASELINE":
        pci_errs = _validate_note_text(f"Manifest {label}: pci_sig_reference", pci_ref)
        if pci_errs:
            errors.append(
                f"Manifest {label}: PCI_SIG_BASELINE requires pci_sig_reference ({pci_errs[0]})"
            )
        errors.extend(
            _validate_design_note_contradictions(
                f"Manifest {label}: pci_sig_reference", pci_ref
            )
        )
    elif "pci_sig_reference" in entry:
        errors.append(
            f"Manifest {label}: non-PCI_SIG_BASELINE entry must not define pci_sig_reference."
        )
    return errors


def compare_canonical_text(
    label: str, tags: dict[str, str], entry: dict[str, Any]
) -> list[str]:
    """Enforces exact normalized text equality between header docstring and manifest."""
    errors: list[str] = []
    if tags.get("Origin") and tags.get("Origin") != entry.get("origin"):
        errors.append(f"Origin mismatch for {label}.")
    for doc_key, json_key in (
        ("Design note", "design_note"),
        ("Non-copying confirmation", "non_copying_confirmation"),
    ):
        h_text = normalize_ws(tags.get(doc_key, ""))
        m_text = normalize_ws(str(entry.get(json_key, "")))
        if h_text != m_text:
            errors.append(
                f"Canonical {json_key} mismatch for {label}: header='{h_text}' vs manifest='{m_text}'."
            )
    if entry.get("origin") == "PCI_SIG_BASELINE":
        h_ref = normalize_ws(tags.get("PCI-SIG reference", ""))
        m_ref = normalize_ws(str(entry.get("pci_sig_reference", "")))
        if h_ref != m_ref:
            errors.append(
                f"Canonical pci_sig_reference mismatch for {label}: header='{h_ref}' vs manifest='{m_ref}'."
            )
    return errors


def _verify_endian_negative_compiles(header_path: Path) -> list[str]:
    """Confirms standalone C11 compile passes and big-endian/undef byte-order builds fail."""
    errors: list[str] = []
    standalone = subprocess.run(
        [
            "gcc",
            "-x",
            "c",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-fsyntax-only",
            str(header_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if standalone.returncode != 0:
        errors.append(
            f"Standalone C11 header compile failed: rc={standalone.returncode}, stderr='{standalone.stderr.strip()}'."
        )
    checks = (
        (
            "forced big-endian",
            [
                "gcc",
                "-x",
                "c",
                "-std=c11",
                "-U__BYTE_ORDER__",
                "-D__BYTE_ORDER__=4321",
                "-D__ORDER_LITTLE_ENDIAN__=1234",
                "-fsyntax-only",
                str(header_path),
            ],
            "UNCP-W1 wire structs require little-endian byte order",
        ),
        (
            "undefined __BYTE_ORDER__",
            [
                "gcc",
                "-x",
                "c",
                "-std=c11",
                "-U__BYTE_ORDER__",
                "-fsyntax-only",
                str(header_path),
            ],
            "UNCP-W1 requires compiler byte-order macros",
        ),
    )
    for label, cmd, expected_msg in checks:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 or expected_msg not in res.stderr:
            errors.append(
                f"Negative compile check '{label}' failed: rc={res.returncode}, stderr='{res.stderr.strip()}'."
            )
    return errors


def run_c11_probe(
    header_path: Path, structs: list[ParsedStruct], macros: list[ParsedMacro]
) -> tuple[dict[str, dict[str, Any]], dict[str, int], list[str]]:
    """Compiles and executes a temporary C11 probe reporting struct layouts and macro values."""
    errors: list[str] = []
    if not structs:
        return {}, {}, ["No structs found to probe with C11 compiler."]

    lines: list[str] = [
        "#include <stdalign.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdio.h>",
        '#include "uncp_abi_probe_target.h"',
        "int main(void) {",
        '    printf("{\\"structs\\":{");',
    ]
    for s_idx, s in enumerate(structs):
        sep = "," if s_idx > 0 else ""
        lines.append(
            f'    printf("{sep}\\"{s.name}\\":{{\\"size\\":%zu,\\"align\\":%zu,\\"fields\\":{{", '
            f"sizeof(struct {s.name}), _Alignof(struct {s.name}));"
        )
        for f_idx, f in enumerate(s.fields):
            f_sep = "," if f_idx > 0 else ""
            lines.append(
                f'    printf("{f_sep}\\"{f.name}\\":{{\\"offset\\":%zu,\\"size\\":%zu}}", '
                f"offsetof(struct {s.name}, {f.name}), sizeof(((struct {s.name} *)0)->{f.name}));"
            )
        lines.append('    printf("}}");')
    lines.append('    printf("},\\"macros\\":{");')
    for m_idx, m in enumerate(macros):
        sep = "," if m_idx > 0 else ""
        lines.append(
            f'    printf("{sep}\\"{m.name}\\":%llu", (unsigned long long)({m.name}));'
        )
    lines.append('    printf("}}\\n");')
    lines.append("    return 0;")
    lines.append("}")
    source = "\n".join(lines) + "\n"

    with tempfile.TemporaryDirectory(prefix="uncp_w1_probe_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        staged_header = tmp_path / "uncp_abi_probe_target.h"
        staged_header.write_bytes(header_path.read_bytes())
        c_file = tmp_path / "probe.c"
        bin_file = tmp_path / "probe"
        c_file.write_text(source, encoding="utf-8")
        compile_res = subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-I",
                str(tmp_path),
                str(c_file),
                "-o",
                str(bin_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if compile_res.returncode != 0:
            errors.append(
                f"C11 probe compilation failed: {compile_res.stderr.strip()}"
            )
            return {}, {}, errors
        run_res = subprocess.run(
            [str(bin_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        if run_res.returncode != 0:
            errors.append(f"C11 probe execution failed: {run_res.stderr.strip()}")
            return {}, {}, errors
        try:
            payload: dict[str, Any] = json.loads(run_res.stdout)
        except json.JSONDecodeError as exc:
            errors.append(f"C11 probe produced invalid JSON: {exc}")
            return {}, {}, errors
        return payload.get("structs", {}), payload.get("macros", {}), errors


COMMONMARK_CONTAINER_PREFIX_RE = re.compile(
    r"[ \t]*(?:>[ \t]?|(?:[-*+]|[0-9]{1,9}[.)])[ \t]+)"
)


def _strip_container_prefixes(line: str) -> str:
    """Iteratively strips CommonMark blockquote and list-item container prefixes in O(n) time."""
    pos = 0
    while True:
        match = COMMONMARK_CONTAINER_PREFIX_RE.match(line, pos)
        if match is None or match.end() == pos:
            return line[pos:]
        pos = match.end()


COMMONMARK_OPEN_TAG_RE = re.compile(
    r"^<[A-Za-z][A-Za-z0-9-]*"
    r"(?:[ \t\r\n]+[A-Za-z_:][A-Za-z0-9_.:-]*"
    r"(?:[ \t\r\n]*=[ \t\r\n]*(?:[^ \t\r\n\"'=<>`]+|'[^']*'|\"[^\"]*\"))?)*"
    r"[ \t\r\n]*/?>$"
)
COMMONMARK_OPEN_TAG_PREFIX_RE = re.compile(
    r"<[A-Za-z][A-Za-z0-9-]*"
    r"(?:[ \t\r\n]+[A-Za-z_:][A-Za-z0-9_.:-]*"
    r"(?:[ \t\r\n]*=[ \t\r\n]*(?:[^ \t\r\n\"'=<>`]+|'[^']*'|\"[^\"]*\"))?)*"
    r"[ \t\r\n]*/?>"
)
COMMONMARK_CLOSE_TAG_PREFIX_RE = re.compile(r"</[A-Za-z][A-Za-z0-9-]*[ \t\r\n]*>")
COMMONMARK_DECL_PREFIX_RE = re.compile(r"<![A-Za-z][^>]*>")
COMMONMARK_URI_AUTOLINK_PREFIX_RE = re.compile(
    r"<[A-Za-z][A-Za-z0-9+.-]{1,31}:[^\x00-\x20<>]*>"
)
COMMONMARK_EMAIL_AUTOLINK_PREFIX_RE = re.compile(
    r"<[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*>"
)


class _HTMLTextExtractor(HTMLParser):
    """Extracts visible text from HTML fragments while suppressing non-rendered elements."""

    def __init__(self, *, boundary_sep: str = "") -> None:
        """Initializes the extractor with HTML5 character reference decoding."""
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._boundary_sep: str = boundary_sep
        self._suppressed_tags: frozenset[str] = frozenset(
            {"script", "style", "template", "iframe"}
        )
        self._suppress_depth: int = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Tracks entry into non-rendered HTML elements while keeping non-CommonMark angle text."""
        raw = self.get_starttag_text() or ""
        if raw and not COMMONMARK_OPEN_TAG_RE.fullmatch(raw):
            if self._suppress_depth == 0:
                self._parts.append(raw)
            return
        if self._boundary_sep and self._suppress_depth == 0:
            self._parts.append(self._boundary_sep)
        if tag.lower() in self._suppressed_tags:
            self._suppress_depth += 1

    def handle_endtag(self, tag: str) -> None:
        """Tracks exit from non-rendered HTML elements."""
        if tag.lower() in self._suppressed_tags and self._suppress_depth > 0:
            self._suppress_depth -= 1
        if self._boundary_sep and self._suppress_depth == 0:
            self._parts.append(self._boundary_sep)

    def handle_comment(self, data: str) -> None:
        """Emits optional word-boundary separator where an HTML comment was stripped."""
        if self._boundary_sep and self._suppress_depth == 0:
            self._parts.append(self._boundary_sep)

    def handle_decl(self, decl: str) -> None:
        """Emits optional word-boundary separator where an HTML declaration was stripped."""
        if self._boundary_sep and self._suppress_depth == 0:
            self._parts.append(self._boundary_sep)

    def handle_pi(self, data: str) -> None:
        """Emits optional word-boundary separator where a processing instruction was stripped."""
        if self._boundary_sep and self._suppress_depth == 0:
            self._parts.append(self._boundary_sep)

    def unknown_decl(self, data: str) -> None:
        """Emits optional word-boundary separator where an unknown declaration was stripped."""
        if self._boundary_sep and self._suppress_depth == 0:
            self._parts.append(self._boundary_sep)

    def handle_data(self, data: str) -> None:
        """Appends decoded visible text content outside tags, comments, and non-rendered elements."""
        if self._suppress_depth == 0:
            self._parts.append(data)

    def close(self) -> None:
        """Flushes unclosed angle-bracket text buffered by HTMLParser before closing."""
        if self.rawdata and self.rawdata.startswith("<"):
            if self._suppress_depth == 0:
                self._parts.append(self.rawdata)
            self.rawdata = ""
        super().close()

    def get_text(self) -> str:
        """Returns concatenated extracted text."""
        return "".join(self._parts)


class _HTMLHeadingExtractor(HTMLParser):
    """Extracts visible text inside HTML h1-h6 elements while suppressing non-rendered elements."""

    def __init__(self) -> None:
        """Initializes the heading extractor state."""
        super().__init__(convert_charrefs=True)
        self._heading_tags: frozenset[str] = frozenset(
            {"h1", "h2", "h3", "h4", "h5", "h6"}
        )
        self._suppressed_tags: frozenset[str] = frozenset(
            {"script", "style", "template", "iframe"}
        )
        self._heading_depth: int = 0
        self._suppress_depth: int = 0
        self._current: list[str] = []
        self.headings: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Enters heading or non-rendered HTML blocks."""
        low = tag.lower()
        if low in self._suppressed_tags:
            self._suppress_depth += 1
        elif low in self._heading_tags:
            if self._heading_depth == 0:
                self._current = []
            self._heading_depth += 1

    def handle_endtag(self, tag: str) -> None:
        """Closes heading or non-rendered HTML blocks."""
        low = tag.lower()
        if low in self._suppressed_tags and self._suppress_depth > 0:
            self._suppress_depth -= 1
        elif low in self._heading_tags and self._heading_depth > 0:
            self._heading_depth -= 1
            if self._heading_depth == 0:
                self.headings.append("".join(self._current))
                self._current = []

    def handle_data(self, data: str) -> None:
        """Accumulates visible text data inside active heading elements."""
        if self._heading_depth > 0 and self._suppress_depth == 0:
            self._current.append(data)

    def close(self) -> None:
        """Flushes any unclosed heading buffer at end of input."""
        super().close()
        if self._heading_depth > 0 and self._current:
            self.headings.append("".join(self._current))
            self._current = []
            self._heading_depth = 0


def _strip_html_text(text: str, *, boundary_sep: str = "") -> str:
    """Strips HTML tags, quoted attributes, and comments using HTMLParser."""
    parser = _HTMLTextExtractor(boundary_sep=boundary_sep)
    parser.feed(text)
    parser.close()
    return parser.get_text()


COMMONMARK_ASCII_PUNCT: frozenset[str] = frozenset(
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)


def _skip_commonmark_opt_eol(text: str, idx: int) -> tuple[int, bool]:
    """Skips spaces/tabs, at most one line ending, and spaces/tabs; returns False on a blank line."""
    n = len(text)
    while idx < n and text[idx] in " \t":
        idx += 1
    if idx < n and text[idx] in "\r\n":
        if text[idx] == "\r" and idx + 1 < n and text[idx + 1] == "\n":
            idx += 2
        else:
            idx += 1
        while idx < n and text[idx] in " \t":
            idx += 1
        if idx < n and text[idx] in "\r\n":
            return idx, False
    return idx, True


def _match_commonmark_angle_atom(
    text: str,
    idx: int,
    *,
    last_gt: int | None = None,
    closer_cursors: list[int] | None = None,
) -> int | None:
    """Matches an atomic CommonMark §6.5 autolink or §6.6 raw HTML tag/comment/PI/CDATA/declaration."""
    if last_gt is not None and idx > last_gt:
        return None
    n = len(text)
    if text.startswith("<!-->", idx):
        return idx + 5
    if text.startswith("<!--->", idx):
        return idx + 6
    if text.startswith("<!--", idx):
        if closer_cursors is None:
            end = text.find("-->", idx + 4)
        else:
            cur = closer_cursors[0]
            if cur != -1 and cur < idx + 4:
                cur = text.find("-->", idx + 4)
                closer_cursors[0] = cur
            end = cur
        return end + 3 if end != -1 else None
    if text.startswith("<?", idx):
        if closer_cursors is None:
            end = text.find("?>", idx + 2)
        else:
            cur = closer_cursors[1]
            if cur != -1 and cur < idx + 2:
                cur = text.find("?>", idx + 2)
                closer_cursors[1] = cur
            end = cur
        return end + 2 if end != -1 else None
    if text.startswith("<![CDATA[", idx):
        if closer_cursors is None:
            end = text.find("]]>", idx + 9)
        else:
            cur = closer_cursors[2]
            if cur != -1 and cur < idx + 9:
                cur = text.find("]]>", idx + 9)
                closer_cursors[2] = cur
            end = cur
        return end + 3 if end != -1 else None
    for pat in (
        COMMONMARK_DECL_PREFIX_RE,
        COMMONMARK_URI_AUTOLINK_PREFIX_RE,
        COMMONMARK_EMAIL_AUTOLINK_PREFIX_RE,
        COMMONMARK_OPEN_TAG_PREFIX_RE,
        COMMONMARK_CLOSE_TAG_PREFIX_RE,
    ):
        match = pat.match(text, idx)
        if match is not None and match.end() <= n:
            return match.end()
    return None


def _parse_inline_link_tail(text: str, paren_pos: int) -> int | None:
    """Parses a CommonMark §6.3 '(dest title?)' inline link suffix; returns end index or None."""
    n = len(text)
    j, open_ws_ok = _skip_commonmark_opt_eol(text, paren_pos + 1)
    if not open_ws_ok:
        return None
    valid_dest = False
    if j < n and text[j] == "<":
        j += 1
        while j < n:
            ch = text[j]
            if (
                ch == "\\"
                and j + 1 < n
                and text[j + 1] in COMMONMARK_ASCII_PUNCT
            ):
                j += 2
                continue
            if ch in "<\n\r":
                break
            if ch == ">":
                j += 1
                valid_dest = True
                break
            j += 1
    else:
        dest_depth = 0
        while j < n:
            ch = text[j]
            if (
                ch == "\\"
                and j + 1 < n
                and text[j + 1] in COMMONMARK_ASCII_PUNCT
            ):
                j += 2
                continue
            if ch in " \t\n\r":
                break
            if ord(ch) <= 0x20 or ord(ch) == 0x7F:
                dest_depth = -1
                break
            if ch == "(":
                dest_depth += 1
                if dest_depth > 32:
                    dest_depth = -1
                    break
            elif ch == ")":
                if dest_depth == 0:
                    break
                dest_depth -= 1
            j += 1
        valid_dest = dest_depth == 0
    if not valid_dest:
        return None
    ws_start = j
    j, mid_ws_ok = _skip_commonmark_opt_eol(text, j)
    if not mid_ws_ok:
        return None
    saw_ws = j > ws_start
    if saw_ws and j < n and text[j] in ('"', "'", "("):
        closer = ")" if text[j] == "(" else text[j]
        j += 1
        title_start = j
        closed = False
        while j < n:
            ch = text[j]
            if (
                ch == "\\"
                and j + 1 < n
                and text[j + 1] in COMMONMARK_ASCII_PUNCT
            ):
                j += 2
                continue
            if closer == ")" and ch == "(":
                return None
            if ch == closer:
                j += 1
                closed = True
                break
            j += 1
        if not closed:
            return None
        title_body = text[title_start : j - 1]
        if re.search(r"(?:\r\n|\r|\n)[ \t]*(?:\r\n|\r|\n)", title_body):
            return None
        j, tail_ws_ok = _skip_commonmark_opt_eol(text, j)
        if not tail_ws_ok:
            return None
    if j < n and text[j] == ")":
        return j + 1
    return None


def _parse_ref_label_tail(text: str, open_pos: int) -> int | None:
    """Parses a CommonMark §6.5 '[label]' reference suffix; returns end index or None."""
    n = len(text)
    pos = open_pos + 1
    while pos < n:
        ch = text[pos]
        if ch == "\\" and pos + 1 < n and text[pos + 1] in COMMONMARK_ASCII_PUNCT:
            pos += 2
            continue
        if ch == "[":
            return None
        if ch == "]":
            label_body = text[open_pos + 1 : pos]
            if re.search(r"(?:\r\n|\r|\n)[ \t]*(?:\r\n|\r|\n)", label_body):
                return None
            return pos + 1
        pos += 1
    return None


def _strip_commonmark_links_core(
    text: str,
    *,
    strip_inline: bool,
    strip_ref_and_shortcut: bool,
    boundary_sep: str = "",
) -> str:
    """Strips CommonMark links/images iteratively in O(n) via bracket stack, honoring §6.1/§6.3/§6.5/§6.6."""
    out: list[str] = []
    stack: list[list[Any]] = []
    active_link_indices: list[int] = []
    n = len(text)
    last_gt = text.rfind(">")
    closer_cursors = [
        text.find("-->"),
        text.find("?>"),
        text.find("]]>"),
    ]
    runs_by_len: dict[int, list[int]] = {}
    scan = 0
    while scan < n:
        if text[scan] == "`":
            end_run = scan
            while end_run < n and text[end_run] == "`":
                end_run += 1
            runs_by_len.setdefault(end_run - scan, []).append(scan)
            scan = end_run
            continue
        scan += 1
    cursor_by_len: dict[int, int] = {run_len: 0 for run_len in runs_by_len}
    i = 0
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in COMMONMARK_ASCII_PUNCT:
            out.append(text[i : i + 2])
            i += 2
            continue
        if ch == "`":
            end_open = i
            while end_open < n and text[end_open] == "`":
                end_open += 1
            run_len = end_open - i
            positions = runs_by_len[run_len]
            cursor = cursor_by_len[run_len]
            while cursor < len(positions) and positions[cursor] <= i:
                cursor += 1
            cursor_by_len[run_len] = cursor
            cs_end = positions[cursor] + run_len if cursor < len(positions) else None
            if cs_end is not None:
                out.append(text[i:cs_end])
                i = cs_end
                continue
            out.append(text[i:end_open])
            i = end_open
            continue
        if ch == "<":
            atom_end = _match_commonmark_angle_atom(
                text,
                i,
                last_gt=last_gt,
                closer_cursors=closer_cursors,
            )
            if atom_end is not None:
                out.append(text[i:atom_end])
                i = atom_end
                continue
        if ch == "!" and i + 1 < n and text[i + 1] == "[":
            stack.append([True, len(out), True])
            out.append("![")
            i += 2
            continue
        if ch == "[":
            active_link_indices.append(len(stack))
            stack.append([False, len(out), True])
            out.append("[")
            i += 1
            continue
        if ch == "]" and stack:
            is_img, out_idx, active = stack.pop()
            popped_idx = len(stack)
            if active_link_indices and active_link_indices[-1] == popped_idx:
                active_link_indices.pop()
            if not active:
                out.append("]")
                i += 1
                continue
            if strip_inline and i + 1 < n and text[i + 1] == "(":
                tail_end = _parse_inline_link_tail(text, i + 1)
                if tail_end is not None:
                    out[out_idx] = boundary_sep
                    if boundary_sep:
                        out.append(boundary_sep)
                    if not is_img:
                        while active_link_indices:
                            stack[active_link_indices.pop()][2] = False
                    i = tail_end
                    continue
            if strip_ref_and_shortcut:
                if i + 1 < n and text[i + 1] == "[":
                    ref_end = _parse_ref_label_tail(text, i + 1)
                    if ref_end is not None:
                        out[out_idx] = boundary_sep
                        if boundary_sep:
                            out.append(boundary_sep)
                        if not is_img:
                            while active_link_indices:
                                stack[active_link_indices.pop()][2] = False
                        i = ref_end
                        continue
                out[out_idx] = boundary_sep
                if boundary_sep:
                    out.append(boundary_sep)
                if not is_img:
                    while active_link_indices:
                        stack[active_link_indices.pop()][2] = False
                i += 1
                continue
            out.append("]")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_inline_links_once(text: str, *, boundary_sep: str = "") -> str:
    """Strips CommonMark §6.3 inline links/images in O(n) via iterative bracket stack."""
    return _strip_commonmark_links_core(
        text,
        strip_inline=True,
        strip_ref_and_shortcut=False,
        boundary_sep=boundary_sep,
    )


def _strip_markdown_links_no_shortcut(text: str, *, boundary_sep: str = "") -> str:
    """Strips CommonMark inline links/images without stripping reference or shortcut links."""
    return _strip_inline_links_once(text, boundary_sep=boundary_sep)


def _strip_markdown_links(text: str, *, boundary_sep: str = "") -> str:
    """Strips CommonMark inline, reference, and shortcut links/images while preserving §6.1 code spans."""
    step1 = _strip_commonmark_links_core(
        text,
        strip_inline=True,
        strip_ref_and_shortcut=False,
        boundary_sep=boundary_sep,
    )
    return _strip_commonmark_links_core(
        step1,
        strip_inline=False,
        strip_ref_and_shortcut=True,
        boundary_sep=boundary_sep,
    )


def _strip_html_outside_code_spans(text: str, *, boundary_sep: str = "") -> str:
    """Strips HTML tags/comments outside CommonMark §6.1 code spans in O(n) time."""
    n = len(text)
    if "`" not in text and r"\<" not in text:
        return _strip_html_text(text, boundary_sep=boundary_sep)
    runs_by_len: dict[int, list[int]] = {}
    if "`" in text:
        scan = 0
        while scan < n:
            if text[scan] == "`":
                end_run = scan
                while end_run < n and text[end_run] == "`":
                    end_run += 1
                runs_by_len.setdefault(end_run - scan, []).append(scan)
                scan = end_run
                continue
            scan += 1
    cursor_by_len: dict[int, int] = {run_len: 0 for run_len in runs_by_len}
    base_prefix = "\x00CS"
    max_underscores = -1
    p_idx = text.find(base_prefix)
    while p_idx != -1:
        u_end = p_idx + len(base_prefix)
        while u_end < n and text[u_end] == "_":
            u_end += 1
        run_u = u_end - (p_idx + len(base_prefix))
        max_underscores = max(max_underscores, run_u)
        p_idx = text.find(base_prefix, u_end)
    prefix = base_prefix + ("_" * (max_underscores + 1))
    spans: list[str] = []
    masked_parts: list[str] = []
    last_gt = text.rfind(">")
    closer_cursors = [
        text.find("-->"),
        text.find("?>"),
        text.find("]]>"),
    ]
    i = 0
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in COMMONMARK_ASCII_PUNCT:
            if text[i + 1] == "<":
                masked_parts.append(f"{prefix}{len(spans)}\x00")
                spans.append(text[i : i + 2])
            else:
                masked_parts.append(text[i : i + 2])
            i += 2
            continue
        if ch == "<":
            atom_end = _match_commonmark_angle_atom(
                text,
                i,
                last_gt=last_gt,
                closer_cursors=closer_cursors,
            )
            if atom_end is not None:
                masked_parts.append(text[i:atom_end])
                i = atom_end
                continue
        if ch == "`":
            end_open = i
            while end_open < n and text[end_open] == "`":
                end_open += 1
            run_len = end_open - i
            positions = runs_by_len[run_len]
            cursor = cursor_by_len[run_len]
            while cursor < len(positions) and positions[cursor] <= i:
                cursor += 1
            cursor_by_len[run_len] = cursor
            cs_end = positions[cursor] + run_len if cursor < len(positions) else None
            if cs_end is not None:
                masked_parts.append(f"{prefix}{len(spans)}\x00")
                spans.append(text[i:cs_end])
                i = cs_end
                continue
            masked_parts.append(text[i:end_open])
            i = end_open
            continue
        masked_parts.append(ch)
        i += 1
    stripped = _strip_html_text("".join(masked_parts), boundary_sep=boundary_sep)
    if not spans:
        return stripped
    return re.sub(
        rf"{re.escape(prefix)}(\d+)\x00",
        lambda match: spans[int(match.group(1))],
        stripped,
    )


def _normalize_heading_text(
    text: str,
    *,
    strip_shortcuts: bool = True,
    boundary_sep: str = "",
) -> str:
    """Normalizes CommonMark headings via link stripping, HTMLParser, NFKC, escapes, and inline markup removal."""
    normalized = text
    passes = 2 if strip_shortcuts else 1
    strip_fn = (
        _strip_markdown_links if strip_shortcuts else _strip_markdown_links_no_shortcut
    )
    for pass_idx in range(passes):
        normalized = unicodedata.normalize("NFKC", normalized)
        normalized = "".join(
            ch
            for ch in normalized
            if ch in "\n\t" or unicodedata.category(ch) not in {"Cf", "Cc"}
        )
        normalized = strip_fn(normalized, boundary_sep=boundary_sep)
        if pass_idx == 0:
            normalized = _strip_html_outside_code_spans(
                normalized, boundary_sep=boundary_sep
            )
        normalized = strip_fn(normalized, boundary_sep=boundary_sep)
        normalized = re.sub(
            r"""\\([!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~])""",
            r"\1",
            normalized,
        )
        if strip_shortcuts:
            normalized = strip_fn(normalized, boundary_sep=boundary_sep)
        if boundary_sep:
            normalized = normalized.replace("`", boundary_sep)
            normalized = re.sub(r"[*_~]", "", normalized)
        else:
            normalized = re.sub(r"[*_`~]", "", normalized)
        if "." in normalized:
            parts = normalized.split(".")
            normalized = ".".join(
                part.rstrip()
                if idx == 0
                else (part.lstrip() if idx == len(parts) - 1 else part.strip())
                for idx, part in enumerate(parts)
            )
    return normalized


def _split_commonmark_lines(spec_text: str) -> list[str]:
    """Splits Markdown lines strictly on CommonMark §2.2 line endings."""
    return re.split(r"\r\n|\r|\n", spec_text)


def _find_forbidden_spec_chars(spec_text: str) -> list[str]:
    """Returns sorted U+XXXX codes for any forbidden control, invisible, or non-ASCII spec chars."""
    return sorted(
        {
            f"U+{ord(ch):04X}"
            for ch in spec_text
            if not (
                ch in "\n\r\t"
                or (32 <= ord(ch) <= 126)
                or ch in ALLOWED_SPEC_NON_ASCII
            )
        }
    )


def _validate_spec_structure(spec_text: str) -> list[str]:
    """Enforces closed-world CommonMark line terminators, HTML bans, Setext bans, and exact ATX headings."""
    errors: list[str] = []
    bad_chars = _find_forbidden_spec_chars(spec_text)
    if bad_chars:
        errors.append(
            f"Specification contains forbidden control, invisible, or non-ASCII whitespace character(s): {bad_chars}."
        )
    if re.search(
        r"</?(?:h[1-6]|script|style|template|iframe)\b", spec_text, re.IGNORECASE
    ):
        errors.append(
            "Specification contains forbidden raw HTML heading or non-rendered element tag."
        )
    raw_lines = _split_commonmark_lines(spec_text)
    norm_lines = [_strip_container_prefixes(line).lstrip(" \t") for line in raw_lines]
    atx_any_re = re.compile(r"^#{1,6}(?:[ \t]+|$).*$")
    setext_underline_re = re.compile(r"^(?:=+|-+)[ \t]*$")
    atx_headings: list[str] = []
    for idx, (raw_line, norm_line) in enumerate(
        zip(raw_lines, norm_lines, strict=True)
    ):
        if atx_any_re.match(norm_line):
            atx_headings.append(raw_line)
            continue
        if (
            idx > 0
            and setext_underline_re.match(norm_line)
            and norm_lines[idx - 1].strip()
            and not atx_any_re.match(norm_lines[idx - 1])
        ):
            errors.append(
                f"Specification contains forbidden Setext heading underline after '{norm_lines[idx - 1][:60]}'."
            )
    if tuple(atx_headings) != EXPECTED_SPEC_ATX_HEADINGS:
        errors.append(
            "Specification ATX heading outline does not match the locked canonical UNCP-W1 heading list."
        )
    return errors


def _find_section_headings(spec_text: str, section_num: str) -> list[str]:
    """Finds all CommonMark ATX, Setext, container-nested, and raw HTML headings referencing a section number."""
    lines = [
        _strip_container_prefixes(line).lstrip(" \t")
        for line in _split_commonmark_lines(spec_text)
    ]
    atx_any_re = re.compile(r"^#{1,6}(?:[ \t]+|$)(.*)$")
    setext_underline_re = re.compile(r"^(?:=+|-+)[ \t]*$")
    section_re = re.compile(
        rf"(?<![0-9A-Za-z.]){re.escape(section_num)}(?![0-9])"
    )
    def _matches_section(raw_heading: str) -> bool:
        """Checks section match with/without shortcut stripping and boundary separators."""
        for strip_sc in (False, True):
            for sep in ("", " "):
                if section_re.search(
                    _normalize_heading_text(
                        raw_heading, strip_shortcuts=strip_sc, boundary_sep=sep
                    )
                ):
                    return True
        return False

    matches: list[str] = []
    for idx, line in enumerate(lines):
        atx_m = atx_any_re.match(line)
        if atx_m:
            raw_body = atx_m.group(1)
            no_trail_ws = raw_body.rstrip(" \t")
            no_trail_hashes = no_trail_ws.rstrip("#")
            if (
                no_trail_hashes != no_trail_ws
                and no_trail_hashes
                and no_trail_hashes[-1] in " \t"
            ):
                heading_body = no_trail_hashes.rstrip(" \t")
            else:
                heading_body = raw_body
            if _matches_section(heading_body):
                matches.append(line)
            continue
        if (
            idx > 0
            and setext_underline_re.match(line)
            and lines[idx - 1].strip()
            and not atx_any_re.match(lines[idx - 1])
            and not setext_underline_re.match(lines[idx - 1])
        ):
            block_start = idx - 1
            while (
                block_start > 0
                and lines[block_start - 1].strip()
                and not atx_any_re.match(lines[block_start - 1])
                and not setext_underline_re.match(lines[block_start - 1])
            ):
                block_start -= 1
            para_text = "\n".join(lines[block_start:idx])
            if _matches_section(para_text):
                matches.append(para_text)
    heading_parser = _HTMLHeadingExtractor()
    heading_parser.feed(spec_text)
    heading_parser.close()
    for html_heading in heading_parser.headings:
        if _matches_section(html_heading):
            matches.append(html_heading)
    return matches


def _contains_forbidden_magic(value: int) -> bool:
    """Checks whether any 32-bit window of value, abs(value), or two's-complement matches a forbidden magic."""
    if value in FORBIDDEN_MAGIC_VALUES or abs(value) in FORBIDDEN_MAGIC_VALUES:
        return True
    candidates = [value] if value >= 0 else [abs(value), value & ((1 << max(64, (value.bit_length() + 7) // 8 * 8)) - 1)]
    for magnitude in candidates:
        for bit_shift in range(max(1, magnitude.bit_length() - 30)):
            if ((magnitude >> bit_shift) & 0xFFFFFFFF) in FORBIDDEN_MAGIC_VALUES:
                return True
    return False


def parse_spec_register_table(
    spec_text: str, *, _validate_structure: bool = True
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Parses and exhaustively validates the sole §3.2 BAR0 section, table, and prose."""
    spec_text = "\n".join(_split_commonmark_lines(spec_text))
    errors: list[str] = (
        list(_validate_spec_structure(spec_text)) if _validate_structure else []
    )
    heading_matches = _find_section_headings(spec_text, "3.2")
    if len(heading_matches) != 1:
        errors.append(
            f"Specification must contain exactly 1 '3.2' heading, found {len(heading_matches)}."
        )
        return {}, errors
    section_match = re.search(
        rf"^{re.escape(EXPECTED_SPEC_3_2_HEADING)}$(.*?)(?=^### |^## |\Z)",
        spec_text,
        re.MULTILINE | re.DOTALL,
    )
    if not section_match:
        errors.append("Specification missing exact canonical §3.2 BAR0 heading line.")
        return {}, errors
    section = section_match.group(1)

    rows: dict[str, dict[str, Any]] = {}
    seen_offsets: set[int] = set()
    row_pattern = re.compile(
        r"^\|[ \t]*(0|[1-9][0-9]*)[ \t]*\|[ \t]*`(0x[0-9A-F]{4})`[ \t]*\|[ \t]*`(UNCP_W1_REG_[A-Z0-9_]+)`[ \t]*"
        r"\|[ \t]*(0|[1-9][0-9]*)[ \t]*/[ \t]*(RO|RW|WO)[ \t]*\|[ \t]*((?:\\.|[^\\|])*?)[ \t]*\|[ \t]*`([A-Z_]+)`[ \t]*\|$"
    )
    intro_seen = False
    header_seen = False
    sep_seen = False
    reserved_seen = False
    blank_in_rows = False
    phase = 0

    for line in _split_commonmark_lines(section):
        if line.strip(" \t") and line[0] in " \t":
            errors.append(f"Forbidden leading indentation in spec §3.2: {line!r}")
            continue
        s = line.strip(" \t")
        if not s:
            if phase in (2, 3):
                errors.append("Blank line inside spec §3.2 register table.")
            elif phase == 4:
                blank_in_rows = True
            continue
        if s == EXPECTED_SPEC_3_2_INTRO:
            if intro_seen:
                errors.append("Duplicate intro paragraph in spec §3.2.")
            elif phase != 0:
                errors.append("Out-of-order intro paragraph in spec §3.2.")
            intro_seen = True
            phase = max(phase, 1)
            continue
        if s == EXPECTED_SPEC_3_2_HEADER:
            if header_seen:
                errors.append("Duplicate table header in spec §3.2.")
            elif phase != 1:
                errors.append("Out-of-order table header in spec §3.2.")
            header_seen = True
            phase = max(phase, 2)
            continue
        if s == EXPECTED_SPEC_3_2_SEPARATOR:
            if sep_seen:
                errors.append("Duplicate table separator in spec §3.2.")
            elif phase != 2:
                errors.append("Out-of-order table separator in spec §3.2.")
            sep_seen = True
            phase = max(phase, 3)
            continue
        if s == EXPECTED_SPEC_RESERVED_SENTENCE:
            if reserved_seen:
                errors.append("Duplicate reserved-range sentence in spec §3.2.")
            elif phase != 4:
                errors.append("Out-of-order reserved-range sentence in spec §3.2.")
            reserved_seen = True
            phase = max(phase, 5)
            continue
        if s.startswith("|"):
            if phase not in (3, 4):
                errors.append(f"Out-of-order table row in spec §3.2: {s}")
            elif phase == 4 and blank_in_rows:
                errors.append("Blank line inside spec §3.2 register table.")
            phase = max(phase, 4)
            m = row_pattern.fullmatch(s)
            if not m:
                errors.append(f"Unparsed or malformed table row in spec §3.2: {s}")
                continue
            block = int(m.group(1))
            offset_hex = m.group(2)
            sym = m.group(3)
            width = int(m.group(4))
            access = m.group(5)
            reset_val = m.group(6).strip(" \t")
            origin = m.group(7)
            if sym in rows:
                errors.append(f"Duplicate register row in spec §3.2 table: {sym}.")
            if not reset_val:
                errors.append(f"Spec §3.2 register {sym} has empty Reset Value cell.")
            if origin != "ORIGINAL_UNCP":
                errors.append(
                    f"Spec §3.2 register {sym} must have origin 'ORIGINAL_UNCP', got '{origin}'."
                )
            expected_reset = EXPECTED_REG_RESET_EXACT.get(sym)
            if expected_reset is not None and reset_val != expected_reset:
                errors.append(
                    f"Spec §3.2 reset value mismatch for {sym}: got '{reset_val}', expected '{expected_reset}'."
                )
            if width != 32:
                errors.append(
                    f"Spec §3.2 register {sym} must have width 32 bits, got {width}."
                )
            off_val = normalize_c_int(offset_hex)
            if off_val is None or not (0x0100 <= off_val < 0x1000) or off_val % 4 != 0:
                errors.append(
                    f"Spec §3.2 register {sym} has invalid/reserved/unaligned offset '{offset_hex}'."
                )
            else:
                if off_val in FORBIDDEN_NVME_REG_OFFSETS:
                    errors.append(
                        f"Spec §3.2 register {sym} offset '{offset_hex}' overlaps forbidden NVMe offset."
                    )
                if off_val in seen_offsets:
                    errors.append(
                        f"Spec §3.2 register {sym} has duplicate offset '{offset_hex}'."
                    )
                else:
                    seen_offsets.add(off_val)
                for r_lo, r_hi in RESERVED_REG_RANGES:
                    if r_lo <= off_val <= r_hi:
                        errors.append(
                            f"Spec §3.2 register {sym} offset '{offset_hex}' falls in reserved register range 0x{r_lo:04X}-0x{r_hi:04X}."
                        )
                expected_block = (off_val >> 8) - 1
                if block != expected_block:
                    errors.append(
                        f"Spec §3.2 register {sym} block mismatch for '{offset_hex}': got {block}, expected {expected_block}."
                    )
            expected_access = EXPECTED_REG_ACCESS_EXACT.get(sym)
            if expected_access is not None and access != expected_access:
                errors.append(
                    f"Spec §3.2 register {sym} access mismatch: got '{access}', expected '{expected_access}'."
                )
            rows[sym] = {
                "block": block,
                "offset": offset_hex,
                "width_bits": width,
                "access": access,
                "reset": reset_val,
                "origin": origin,
            }
            continue
        errors.append(f"Unexpected prose line inside spec §3.2: {s}")

    if not intro_seen:
        errors.append("Spec §3.2 missing or altered canonical intro paragraph.")
    if not header_seen or not sep_seen:
        errors.append("Spec §3.2 missing canonical table header or separator.")
    if not reserved_seen:
        errors.append("Spec §3.2 missing or altered canonical reserved-range sentence.")
    if not rows:
        errors.append("No register rows parsed from spec §3.2 BAR0 table.")
    expected_regs = set(EXPECTED_REG_RESET_EXACT.keys())
    if set(rows.keys()) != expected_regs:
        errors.append(
            f"Spec §3.2 register set mismatch: unexpected={sorted(set(rows.keys()) - expected_regs)}, "
            f"missing={sorted(expected_regs - set(rows.keys()))}."
        )
    return rows, errors


def parse_spec_section_3_10(
    spec_text: str, *, _validate_structure: bool = True
) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, Any]], list[str]]:
    """Parses and strictly validates §3.10 headings, counts, scalar bullets, bit ranges, and struct table."""
    spec_text = "\n".join(_split_commonmark_lines(spec_text))
    errors: list[str] = (
        list(_validate_spec_structure(spec_text)) if _validate_structure else []
    )
    heading_matches = _find_section_headings(spec_text, "3.10")
    if len(heading_matches) != 1:
        errors.append(
            f"Specification must contain exactly 1 '3.10' heading, found {len(heading_matches)}."
        )
        return {}, {}, {}, errors
    section_match = re.search(
        rf"^{re.escape(EXPECTED_SPEC_3_10_HEADING)}$(.*?)(?=^### |^## |\Z)",
        spec_text,
        re.MULTILINE | re.DOTALL,
    )
    if not section_match:
        errors.append("Specification missing exact canonical §3.10 heading line.")
        return {}, {}, {}, errors
    section = section_match.group(1)

    expected_consts_banner = (
        "**All 86 scalar constants & bitfields (full canonical `UNCP_W1_*` names; "
        "`39` BAR0 registers + `86` scalar constants = `125` protocol macros):**"
    )
    expected_structs_banner = (
        "**All 13 wire structures (53 fields total, zero implicit padding, little-endian):**"
    )
    consts_banner_seen = False
    structs_banner_seen = False
    struct_hdr_seen = False
    struct_sep_seen = False
    blank_in_struct_rows = False
    phase = 0

    spec_consts: dict[str, str] = {}
    spec_const_bit_ranges: dict[str, str] = {}
    seen_bullet_labels: set[str] = set()
    const_item_re = re.compile(
        r"^`(UNCP_W1_[A-Z0-9_]+)[ \t]*=[ \t]*(0x[0-9A-Fa-f]+[uUlL]*|(?:0|[1-9][0-9]*)[uUlL]*|\(1U << (?:0|[1-9][0-9]*)\))`(?:[ \t]*\(`((?:0|[1-9][0-9]*):(?:0|[1-9][0-9]*))`\))?$"
    )
    bullet_hdr_re = re.compile(r"^-[ \t]+([^:]+ \(((?:0|[1-9][0-9]*))\)):[ \t]*(.+)\.$")
    spec_structs: dict[str, dict[str, Any]] = {}
    struct_row_re = re.compile(
        r"^\|[ \t]*`struct (uncp_w1_[a-z0-9_]+)`[ \t]*\((0|[1-9][0-9]*)B,[ \t]*(0|[1-9][0-9]*)\)[ \t]*\|[ \t]*(.*?)[ \t]*\|$"
    )
    field_item_re = re.compile(
        r"`@(0|[1-9][0-9]*)[ \t]+([a-z0-9_]+):[ \t]*(uint(?:8|16|32|64)_t)[ \t]*\((0|[1-9][0-9]*)\)`"
    )

    for line in _split_commonmark_lines(section):
        if line.strip(" \t") and line[0] in " \t":
            errors.append(f"Forbidden leading indentation in spec §3.10: {line!r}")
            continue
        s = line.strip(" \t")
        if not s:
            if phase in (4, 5):
                errors.append("Blank line inside spec §3.10 struct table.")
            elif phase == 6:
                blank_in_struct_rows = True
            continue
        if s == expected_consts_banner:
            if consts_banner_seen:
                errors.append("Duplicate constants banner in spec §3.10.")
            elif phase != 0:
                errors.append("Out-of-order constants banner in spec §3.10.")
            consts_banner_seen = True
            phase = max(phase, 1)
            continue
        if s == expected_structs_banner:
            if structs_banner_seen:
                errors.append("Duplicate structs banner in spec §3.10.")
            elif phase != 2:
                errors.append("Out-of-order structs banner in spec §3.10.")
            structs_banner_seen = True
            phase = max(phase, 3)
            continue
        if s.startswith("- "):
            if phase not in (1, 2):
                errors.append(f"Out-of-order scalar-constant bullet in spec §3.10: {s}")
            phase = max(phase, 2)
            bm = bullet_hdr_re.fullmatch(s)
            if not bm:
                errors.append(f"Malformed scalar-constant bullet in spec §3.10: {s}")
                continue
            bullet_label = bm.group(1)
            if bullet_label in seen_bullet_labels:
                errors.append(f"Duplicate bullet category '{bullet_label}' in spec §3.10.")
            seen_bullet_labels.add(bullet_label)
            declared_count = int(bm.group(2))
            raw_items = [item.strip() for item in bm.group(3).split(",")]
            if len(raw_items) != declared_count:
                errors.append(
                    f"Spec §3.10 bullet count mismatch: declared={declared_count}, parsed={len(raw_items)} in '{s[:60]}...'."
                )
            bullet_syms: set[str] = set()
            for item in raw_items:
                cm = const_item_re.fullmatch(item)
                if not cm:
                    errors.append(
                        f"Malformed constant assignment '{item}' in spec §3.10 bullet."
                    )
                    continue
                sym, val, spec_br = cm.group(1), cm.group(2), cm.group(3)
                bullet_syms.add(sym)
                if sym in spec_consts:
                    errors.append(f"Duplicate constant {sym} in spec §3.10.")
                spec_consts[sym] = val
                needs_br = sym.endswith(("_MASK", "_SHIFT"))
                if needs_br and spec_br is None:
                    errors.append(
                        f"Spec §3.10 constant {sym} requires an inline bit range."
                    )
                elif not needs_br and spec_br is not None:
                    errors.append(
                        f"Spec §3.10 scalar constant {sym} must not declare inline bit range '{spec_br}'."
                    )
                if spec_br is not None:
                    br_m = re.fullmatch(r"(0|[1-9][0-9]*):(0|[1-9][0-9]*)", spec_br)
                    if not br_m:
                        errors.append(
                            f"Spec §3.10 constant {sym} has malformed bit range '{spec_br}'."
                        )
                    else:
                        hi, lo = int(br_m.group(1)), int(br_m.group(2))
                        if not (0 <= lo <= hi <= 31):
                            errors.append(
                                f"Spec §3.10 constant {sym} has invalid/out-of-bounds bit range '{spec_br}'."
                            )
                        else:
                            val_int = normalize_c_int(val)
                            if sym.endswith("_MASK"):
                                expected_mask = ((1 << (hi - lo + 1)) - 1) << lo
                                if val_int is None or val_int != expected_mask:
                                    errors.append(
                                        f"Spec §3.10 mask {sym} value '{val}' does not match bit range '{spec_br}' (expected {hex(expected_mask)})."
                                    )
                            elif sym.endswith("_SHIFT"):
                                if val_int is None or lo != val_int:
                                    errors.append(
                                        f"Spec §3.10 shift {sym} value '{val}' does not match bit range lower bound '{spec_br}'."
                                    )
                                exp_shift_br = EXPECTED_SHIFT_BIT_RANGES.get(sym)
                                if exp_shift_br is not None and spec_br != exp_shift_br:
                                    errors.append(
                                        f"Spec §3.10 shift {sym} bit range '{spec_br}' does not match canonical '{exp_shift_br}'."
                                    )
                    spec_const_bit_ranges[sym] = spec_br
            expected_cat_syms = EXPECTED_SPEC_3_10_CATEGORY_SYMBOLS.get(bullet_label)
            if expected_cat_syms is not None and bullet_syms != expected_cat_syms:
                errors.append(
                    f"Spec §3.10 category '{bullet_label}' symbol mismatch: "
                    f"unexpected={sorted(bullet_syms - expected_cat_syms)}, "
                    f"missing={sorted(expected_cat_syms - bullet_syms)}."
                )
            continue
        if s.startswith("|"):
            if s == "| Struct (Size, Align) | Fields (`@offset name: type (bytes)`) |":
                if struct_hdr_seen:
                    errors.append("Duplicate struct table header in spec §3.10.")
                elif phase != 3:
                    errors.append("Out-of-order struct table header in spec §3.10.")
                struct_hdr_seen = True
                phase = max(phase, 4)
                continue
            if s == "| --- | --- |":
                if struct_sep_seen:
                    errors.append("Duplicate struct table separator in spec §3.10.")
                elif phase != 4:
                    errors.append("Out-of-order struct table separator in spec §3.10.")
                struct_sep_seen = True
                phase = max(phase, 5)
                continue
            if phase not in (5, 6):
                errors.append(f"Out-of-order struct summary row in spec §3.10: {s}")
            elif phase == 6 and blank_in_struct_rows:
                errors.append("Blank line inside spec §3.10 struct table.")
            phase = max(phase, 6)
            sm = struct_row_re.fullmatch(s)
            if not sm:
                errors.append(f"Malformed struct summary row in spec §3.10: {s}")
                continue
            s_name = sm.group(1)
            s_size = int(sm.group(2))
            s_align = int(sm.group(3))
            fields_cell = sm.group(4)
            parsed_fields: list[dict[str, Any]] = []
            raw_parts = [p.strip() for p in fields_cell.split(",")]
            for part in raw_parts:
                fm = field_item_re.fullmatch(part)
                if not fm:
                    errors.append(
                        f"Malformed field spec '{part}' for struct {s_name} in §3.10."
                    )
                    continue
                parsed_fields.append(
                    {
                        "offset": int(fm.group(1)),
                        "name": fm.group(2),
                        "type": fm.group(3),
                        "size_bytes": int(fm.group(4)),
                    }
                )
            if s_name in spec_structs:
                errors.append(f"Duplicate struct {s_name} in spec §3.10 table.")
            if s_align not in (1, 2, 4, 8):
                errors.append(
                    f"Spec §3.10 struct {s_name} has invalid alignment {s_align}."
                )
            elif s_size <= 0 or s_size % s_align != 0:
                errors.append(
                    f"Spec §3.10 struct {s_name} size {s_size} is not a positive multiple of alignment {s_align}."
                )
            if parsed_fields:
                expected_off = 0
                max_field_align = 1
                seen_field_names: set[str] = set()
                for pf in parsed_fields:
                    if pf["name"] in seen_field_names:
                        errors.append(
                            f"Spec §3.10 struct {s_name} has duplicate field name '{pf['name']}'."
                        )
                    else:
                        seen_field_names.add(pf["name"])
                    f_off = pf["offset"]
                    f_sz = pf["size_bytes"]
                    f_type = pf["type"]
                    expected_type_sz = C_TYPE_SIZES.get(f_type)
                    if expected_type_sz is None or f_sz != expected_type_sz:
                        errors.append(
                            f"Spec §3.10 field {s_name}.{pf['name']} type '{f_type}' does not match declared size {f_sz}."
                        )
                    if f_sz not in (1, 2, 4, 8):
                        errors.append(
                            f"Spec §3.10 field {s_name}.{pf['name']} has invalid size {f_sz}."
                        )
                        continue
                    if f_off % f_sz != 0:
                        errors.append(
                            f"Spec §3.10 field {s_name}.{pf['name']} offset {f_off} is misaligned for size {f_sz}."
                        )
                    if f_off != expected_off:
                        errors.append(
                            f"Spec §3.10 field {s_name}.{pf['name']} offset {f_off} does not match contiguous offset {expected_off}."
                        )
                    max_field_align = max(max_field_align, f_sz)
                    expected_off = f_off + f_sz
                if expected_off != s_size:
                    errors.append(
                        f"Spec §3.10 struct {s_name} field size sum {expected_off} does not match declared size {s_size}."
                    )
                if s_align != max_field_align:
                    errors.append(
                        f"Spec §3.10 struct {s_name} alignment {s_align} does not match max field alignment {max_field_align}."
                    )
            spec_structs[s_name] = {
                "size_bytes": s_size,
                "alignment_bytes": s_align,
                "fields": parsed_fields,
            }
            continue
        errors.append(f"Unexpected prose line inside spec §3.10: {s}")

    if not consts_banner_seen:
        errors.append("Spec §3.10 missing or altered scalar constants header banner.")
    if not structs_banner_seen:
        errors.append("Spec §3.10 missing or altered wire structures header banner.")
    if seen_bullet_labels != EXPECTED_SPEC_3_10_BULLET_LABELS:
        errors.append(
            f"Spec §3.10 bullet category mismatch: unexpected={sorted(seen_bullet_labels - EXPECTED_SPEC_3_10_BULLET_LABELS)}, "
            f"missing={sorted(EXPECTED_SPEC_3_10_BULLET_LABELS - seen_bullet_labels)}."
        )
    if not struct_hdr_seen or not struct_sep_seen:
        errors.append("Spec §3.10 missing struct table header or separator.")
    if len(spec_structs) != 13:
        errors.append(
            f"Spec §3.10 struct table must declare exactly 13 wire structures, found {len(spec_structs)}."
        )
    total_spec_fields = sum(len(s["fields"]) for s in spec_structs.values())
    if total_spec_fields != 53:
        errors.append(
            f"Spec §3.10 struct table must declare exactly 53 fields total, found {total_spec_fields}."
        )
    return spec_consts, spec_const_bit_ranges, spec_structs, errors


def check_anti_cribbing(
    macros: list[ParsedMacro],
    macro_values: dict[str, int],
    structs: list[ParsedStruct],
    struct_probes: dict[str, dict[str, Any]],
    manifest_regs: dict[str, dict[str, Any]],
    manifest_consts: dict[str, dict[str, Any]],
) -> list[str]:
    """Checks structural anti-cribbing invariants using evaluated C11 values."""
    errors: list[str] = []

    for m in macros:
        if m.name in FORBIDDEN_EXACT_REG_NAMES:
            errors.append(
                f"Anti-cribbing violation: forbidden NVMe register name {m.name}."
            )
        tokens = set(m.name.split("_"))
        bad_tokens = tokens & FORBIDDEN_TOKENS
        if bad_tokens:
            errors.append(
                f"Anti-cribbing violation: macro {m.name} uses forbidden token(s) {sorted(bad_tokens)}."
            )
        entry_origin = (
            manifest_regs.get(m.name, {}).get("origin")
            if m.name.startswith("UNCP_W1_REG_")
            else manifest_consts.get(m.name, {}).get("origin")
        )
        if "CAP" in tokens and (
            m.name.startswith("UNCP_W1_REG_")
            or not (
                entry_origin == "PCI_SIG_BASELINE"
                and m.name in ALLOWED_EXT_CAP_PCI_SIG_SYMBOLS
            )
        ):
            errors.append(
                f"Anti-cribbing violation: macro {m.name} uses forbidden token 'CAP'."
            )
        eval_val = macro_values.get(m.name)
        if eval_val is not None and _contains_forbidden_magic(eval_val):
            errors.append(
                f"Anti-cribbing violation: macro {m.name} evaluates to legacy/NVMe magic {hex(eval_val)}."
            )
        if eval_val is not None and (
            eval_val in FORBIDDEN_LEGACY_MACRO_VALUES.get(m.name, frozenset())
            or (
                not m.name.startswith("UNCP_W1_REG_")
                and eval_val in FORBIDDEN_GLOBAL_LEGACY_CONSTANT_VALUES
            )
        ):
            errors.append(
                f"Anti-cribbing violation: macro {m.name} evaluates to forbidden legacy UNCP v0.2/v0.3 value {hex(eval_val)}."
            )
        if m.name.startswith("UNCP_W1_REG_") and eval_val in FORBIDDEN_NVME_REG_OFFSETS:
            errors.append(
                f"Anti-cribbing violation: register {m.name} evaluates to forbidden NVMe offset {hex(eval_val)}."
            )

    for s in structs:
        s_tokens = set(s.name.upper().split("_"))
        bad_s_tokens = s_tokens & FORBIDDEN_TOKENS
        if bad_s_tokens:
            errors.append(
                f"Anti-cribbing violation: struct {s.name} uses forbidden token(s) {sorted(bad_s_tokens)}."
            )
        if "CAP" in s_tokens:
            errors.append(
                f"Anti-cribbing violation: struct {s.name} uses forbidden token 'CAP'."
            )
        field_names = {f.name for f in s.fields}
        bad_fields = field_names & FORBIDDEN_FIELD_NAMES
        if bad_fields:
            errors.append(
                f"Anti-cribbing violation: struct {s.name} contains forbidden field(s) {sorted(bad_fields)}."
            )
        for f in s.fields:
            f_tokens = set(f.name.upper().split("_"))
            bad_f_tokens = f_tokens & FORBIDDEN_TOKENS
            if bad_f_tokens:
                errors.append(
                    f"Anti-cribbing violation: field {s.name}.{f.name} uses forbidden token(s) {sorted(bad_f_tokens)}."
                )
            if "CAP" in f_tokens and f"{s.name}.{f.name}" not in ALLOWED_EXT_CAP_PCI_SIG_SYMBOLS:
                errors.append(
                    f"Anti-cribbing violation: field {s.name}.{f.name} uses forbidden token 'CAP'."
                )
        s_info = struct_probes.get(s.name)
        s_size = s_info.get("size") if s_info else None
        if s_size == 16 and {"type", "reserved"} <= field_names:
            errors.append(
                f"Anti-cribbing violation: struct {s.name} resembles NVMe 16B SGL descriptor."
            )

    return errors


def _validate_top_level_manifest(manifest: dict[str, Any]) -> list[str]:
    """Validates top-level manifest keys, expected identifiers, paths, and legal disclaimer."""
    errors: list[str] = []
    extra_keys = set(manifest.keys()) - ALLOWED_TOP_LEVEL_KEYS
    if extra_keys:
        errors.append(f"Manifest unexpected extra top-level key(s): {sorted(extra_keys)}.")
    missing_keys = ALLOWED_TOP_LEVEL_KEYS - set(manifest.keys())
    if missing_keys:
        errors.append(f"Manifest missing required top-level key(s): {sorted(missing_keys)}.")
    if manifest.get("schema_version") != EXPECTED_SCHEMA_VERSION:
        errors.append(
            f"Manifest schema_version must be '{EXPECTED_SCHEMA_VERSION}', got '{manifest.get('schema_version')}'."
        )
    if manifest.get("protocol_name") != EXPECTED_PROTOCOL_NAME:
        errors.append(
            f"Manifest protocol_name must be '{EXPECTED_PROTOCOL_NAME}', got '{manifest.get('protocol_name')}'."
        )
    if manifest.get("protocol_version") != EXPECTED_PROTOCOL_VERSION:
        errors.append(
            f"Manifest protocol_version must be '{EXPECTED_PROTOCOL_VERSION}', got '{manifest.get('protocol_version')}'."
        )
    if manifest.get("header_path") != EXPECTED_HEADER_REL:
        errors.append(
            f"Manifest header_path must be '{EXPECTED_HEADER_REL}', got '{manifest.get('header_path')}'."
        )
    if manifest.get("spec_path") != EXPECTED_SPEC_REL:
        errors.append(
            f"Manifest spec_path must be '{EXPECTED_SPEC_REL}', got '{manifest.get('spec_path')}'."
        )
    disclaimer = manifest.get("legal_disclaimer")
    errors.extend(_validate_note_text("Manifest legal_disclaimer", disclaimer))
    if disclaimer != EXPECTED_LEGAL_DISCLAIMER:
        errors.append(
            "Manifest legal_disclaimer must match the canonical disclaimer text exactly and must not claim legal IP clearance."
        )
    return errors


def verify(
    header_path: Path, manifest_path: Path, spec_path: Path
) -> tuple[bool, dict[str, Any]]:
    """Runs all three-way provenance, layout, metadata, guard, and anti-cribbing checks."""
    errors: list[str] = []

    if not header_path.is_file():
        return False, {"status": "FAIL", "errors": [f"Missing header: {header_path}"]}
    if not manifest_path.is_file():
        return False, {"status": "FAIL", "errors": [f"Missing manifest: {manifest_path}"]}
    if not spec_path.is_file():
        return False, {"status": "FAIL", "errors": [f"Missing spec: {spec_path}"]}

    try:
        header_text = header_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return False, {
            "status": "FAIL",
            "errors": [f"Unreadable or invalid UTF-8 header: {exc}"],
        }
    try:
        spec_text = spec_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return False, {
            "status": "FAIL",
            "errors": [f"Unreadable or invalid UTF-8 spec: {exc}"],
        }
    bad_hdr_chars = sorted(
        {
            f"U+{ord(ch):04X}"
            for ch in header_text
            if ch not in "\n\r\t" and not (32 <= ord(ch) <= 126)
        }
    )
    if bad_hdr_chars:
        errors.append(
            f"Header contains forbidden control, invisible, or non-ASCII character(s): {bad_hdr_chars[:10]}."
        )
    if "\\" in header_text:
        errors.append(
            "Header contains forbidden backslash character (C11 phase-2 line splicing is disallowed)."
        )
    errors.extend(find_inline_or_nondoc_comments(header_text))

    (
        file_doc,
        macros,
        structs,
        doc_count,
        sizeof_asserts,
        offsetof_asserts,
        sizeof_total,
        offsetof_total,
        parse_errors,
    ) = parse_header(header_text)
    errors.extend(parse_errors)
    file_tags, file_doc_errs = validate_doc_provenance(
        f"file:{header_path.name}", file_doc, is_file_doc=True
    )
    errors.extend(file_doc_errs)

    try:
        manifest_raw = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return False, {"status": "FAIL", "errors": [f"Invalid manifest JSON: {exc}"]}
    if not isinstance(manifest_raw, dict):
        return False, {"status": "FAIL", "errors": ["Manifest root must be a JSON object."]}
    manifest: dict[str, Any] = manifest_raw
    errors.extend(_validate_top_level_manifest(manifest))

    files_list = manifest.get("files", [])
    if not isinstance(files_list, list):
        errors.append("Manifest files must be a list.")
        files_list = []
    manifest_files_by_path = {
        str(entry["path"]): entry
        for entry in files_list
        if isinstance(entry, dict) and isinstance(entry.get("path"), str) and entry["path"]
    }
    if len(manifest_files_by_path) != len(files_list):
        errors.append("Manifest contains duplicate or unnamed files[] entries.")
    expected_file_paths = {EXPECTED_HEADER_REL, EXPECTED_SPEC_REL}
    if set(manifest_files_by_path) != expected_file_paths:
        errors.append(
            f"Manifest files path mismatch: expected={sorted(expected_file_paths)}, "
            f"actual={sorted(set(manifest_files_by_path))}"
        )
    for f_entry in files_list:
        if isinstance(f_entry, dict):
            f_path = f_entry.get("path")
            errors.extend(
                validate_manifest_entry(
                    f"file:{f_path}", f_entry, ALLOWED_FILE_KEYS
                )
            )
            if (
                isinstance(f_path, str)
                and f_path in EXPECTED_FILE_SPDX
                and f_entry.get("spdx_license") != EXPECTED_FILE_SPDX[f_path]
            ):
                errors.append(
                    f"Manifest file:{f_path} spdx_license must be '{EXPECTED_FILE_SPDX[f_path]}', got '{f_entry.get('spdx_license')}'."
                )
    hdr_file_entry = manifest_files_by_path.get(EXPECTED_HEADER_REL)
    if hdr_file_entry is not None:
        errors.extend(
            compare_canonical_text(f"file:{header_path.name}", file_tags, hdr_file_entry)
        )
        actual_hdr_spdx, hdr_spdx_errs = _extract_header_spdx(header_text, file_doc)
        errors.extend(hdr_spdx_errs)
        if actual_hdr_spdx and actual_hdr_spdx != hdr_file_entry.get("spdx_license"):
            errors.append(
                f"Header SPDX mismatch: header='{actual_hdr_spdx}', manifest='{hdr_file_entry.get('spdx_license')}'."
            )
        if actual_hdr_spdx and actual_hdr_spdx != EXPECTED_FILE_SPDX[EXPECTED_HEADER_REL]:
            errors.append(
                f"Header SPDX must be '{EXPECTED_FILE_SPDX[EXPECTED_HEADER_REL]}', got '{actual_hdr_spdx}'."
            )
    spec_file_entry = manifest_files_by_path.get(EXPECTED_SPEC_REL)
    if spec_file_entry is not None:
        actual_spec_spdx, spec_spdx_errs = _extract_spec_spdx(spec_text)
        errors.extend(spec_spdx_errs)
        if not spec_spdx_errs and actual_spec_spdx != spec_file_entry.get("spdx_license"):
            errors.append(
                f"Spec SPDX mismatch: spec='{actual_spec_spdx}', manifest='{spec_file_entry.get('spdx_license')}'."
            )
        if (
            not spec_spdx_errs
            and actual_spec_spdx != EXPECTED_FILE_SPDX[EXPECTED_SPEC_REL]
        ):
            errors.append(
                f"Spec SPDX must be '{EXPECTED_FILE_SPDX[EXPECTED_SPEC_REL]}', got '{actual_spec_spdx}'."
            )

    header_regs = {m.name: m for m in macros if m.name.startswith("UNCP_W1_REG_")}
    header_consts = {m.name: m for m in macros if not m.name.startswith("UNCP_W1_REG_")}

    regs_list = manifest.get("registers", [])
    if not isinstance(regs_list, list):
        errors.append("Manifest registers must be a list.")
        regs_list = []
    consts_list = manifest.get("bitfields_and_constants", [])
    if not isinstance(consts_list, list):
        errors.append("Manifest bitfields_and_constants must be a list.")
        consts_list = []
    structs_list = manifest.get("structs", [])
    if not isinstance(structs_list, list):
        errors.append("Manifest structs must be a list.")
        structs_list = []

    manifest_regs = {
        e["symbol"]: e
        for e in regs_list
        if isinstance(e, dict) and isinstance(e.get("symbol"), str) and e["symbol"]
    }
    manifest_consts = {
        e["symbol"]: e
        for e in consts_list
        if isinstance(e, dict) and isinstance(e.get("symbol"), str) and e["symbol"]
    }
    manifest_structs = {
        e["name"]: e
        for e in structs_list
        if isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"]
    }

    if len(manifest_regs) != len(regs_list):
        errors.append("Manifest contains duplicate or unnamed register entries.")
    if len(manifest_consts) != len(consts_list):
        errors.append("Manifest contains duplicate or unnamed bitfield/constant entries.")
    if len(manifest_structs) != len(structs_list):
        errors.append("Manifest contains duplicate or unnamed struct entries.")

    if set(header_regs) != set(manifest_regs):
        errors.append(
            f"Register bijection mismatch: header_only={sorted(set(header_regs) - set(manifest_regs))}, "
            f"manifest_only={sorted(set(manifest_regs) - set(header_regs))}"
        )
    if set(header_consts) != set(manifest_consts):
        errors.append(
            f"Constant bijection mismatch: header_only={sorted(set(header_consts) - set(manifest_consts))}, "
            f"manifest_only={sorted(set(manifest_consts) - set(header_consts))}"
        )

    header_struct_map = {s.name: s for s in structs}
    if set(header_struct_map) != set(manifest_structs):
        errors.append(
            f"Struct bijection mismatch: header_only={sorted(set(header_struct_map) - set(manifest_structs))}, "
            f"manifest_only={sorted(set(manifest_structs) - set(header_struct_map))}"
        )

    struct_probes, macro_values, probe_errors = run_c11_probe(header_path, structs, macros)
    errors.extend(probe_errors)
    errors.extend(_verify_endian_negative_compiles(header_path))

    bar0_size = macro_values.get("UNCP_W1_BAR0_SIZE", 0x1000)
    seen_reg_offsets: dict[int, str] = {}

    for name, m in header_regs.items():
        tags, doc_errs = validate_doc_provenance(f"register:{name}", m.docstring)
        errors.extend(doc_errs)
        eval_off = macro_values.get(name)
        if eval_off is not None:
            if eval_off in seen_reg_offsets:
                errors.append(
                    f"Duplicate register offset {hex(eval_off)} shared by {seen_reg_offsets[eval_off]} and {name}."
                )
            seen_reg_offsets[eval_off] = name
            if eval_off % 4 != 0:
                errors.append(f"Register {name} offset {hex(eval_off)} is not 4-byte aligned.")
            if eval_off >= bar0_size:
                errors.append(
                    f"Register {name} offset {hex(eval_off)} exceeds BAR0 size {hex(bar0_size)}."
                )
            for r_lo, r_hi in RESERVED_REG_RANGES:
                if r_lo <= eval_off <= r_hi:
                    errors.append(
                        f"Register {name}: offset {hex(eval_off)} falls inside reserved range [{hex(r_lo)}, {hex(r_hi)}]."
                    )
        entry = manifest_regs.get(name)
        if entry is not None:
            errors.extend(
                validate_manifest_entry(f"register:{name}", entry, ALLOWED_REG_KEYS)
            )
            if entry.get("origin") != "ORIGINAL_UNCP":
                errors.append(
                    f"Manifest register:{name} must have origin 'ORIGINAL_UNCP', got '{entry.get('origin')}'."
                )
            errors.extend(compare_canonical_text(f"register:{name}", tags, entry))
            offset_raw = entry.get("offset")
            if not isinstance(offset_raw, str) or not re.fullmatch(
                r"0x[0-9A-F]{4}", offset_raw
            ):
                errors.append(
                    f"Register {name}: offset must be a 4-hex-digit string (e.g. '0x0100'), got {offset_raw!r}."
                )
                m_val = None
            else:
                m_val = int(offset_raw, 16)
                expected_reg_literal = f"{offset_raw}U"
                if m.value != expected_reg_literal:
                    errors.append(
                        f"Register {name}: macro literal must be canonical '{expected_reg_literal}', got '{m.value}'."
                    )
            if eval_off is None or m_val is None or eval_off != m_val:
                errors.append(
                    f"Offset mismatch for register {name}: c11={eval_off}, manifest={offset_raw!r}."
                )
            width_bits = entry.get("width_bits")
            if not _is_strict_int(width_bits) or width_bits != 32:
                errors.append(
                    f"Register {name}: width_bits must be 32, got {width_bits!r}."
                )
            access = entry.get("access")
            if not isinstance(access, str) or access not in VALID_ACCESS:
                errors.append(f"Register {name}: invalid access '{access}'.")
            expected_access = EXPECTED_REG_ACCESS_EXACT.get(name)
            if (
                expected_access is not None
                and isinstance(access, str)
                and access != expected_access
            ):
                errors.append(
                    f"Register {name}: manifest access '{access}' does not match canonical '{expected_access}'."
                )
            block = entry.get("block")
            if not _is_strict_int(block) or block not in BLOCK_RANGES:
                errors.append(f"Register {name}: invalid block {block!r}.")
            elif eval_off is not None:
                lo, hi = BLOCK_RANGES[block]
                if not (lo <= eval_off <= hi):
                    errors.append(
                        f"Register {name}: offset {hex(eval_off)} outside block {block} range [{hex(lo)}, {hex(hi)}]."
                    )
            brief_m = re.search(
                r"@brief BAR0 Block (\d+) (RO|RW|WO) register:", m.docstring
            )
            if brief_m is None:
                errors.append(
                    f"Register {name}: @brief must declare 'BAR0 Block <n> <RO|RW|WO> register:'."
                )
            else:
                brief_block, brief_access = int(brief_m.group(1)), brief_m.group(2)
                if _is_strict_int(block) and brief_block != block:
                    errors.append(
                        f"Register {name}: @brief block {brief_block} mismatches manifest block {block}."
                    )
                if isinstance(access, str) and brief_access != access:
                    errors.append(
                        f"Register {name}: @brief access '{brief_access}' mismatches manifest access '{access}'."
                    )

    for name, m in header_consts.items():
        tags, doc_errs = validate_doc_provenance(f"constant:{name}", m.docstring)
        errors.extend(doc_errs)
        entry = manifest_consts.get(name)
        if entry is not None:
            errors.extend(
                validate_manifest_entry(f"constant:{name}", entry, ALLOWED_CONST_KEYS)
            )
            errors.extend(compare_canonical_text(f"constant:{name}", tags, entry))
            c_val = entry.get("value")
            if not isinstance(c_val, str):
                errors.append(
                    f"Manifest constant:{name}: value must be a string, got {type(c_val).__name__}."
                )
            elif m.value != c_val:
                errors.append(
                    f"Value mismatch for constant {name}: header='{m.value}', manifest='{c_val}'."
                )
            if "bit_range" not in entry:
                errors.append(
                    f"Manifest constant:{name}: missing required key 'bit_range'."
                )
            br = entry.get("bit_range")
            shift_m = re.fullmatch(r"\(1U << (0|[1-9][0-9]*)\)", m.value)
            is_bitfield_flag = name.startswith(
                ("UNCP_W1_FEAT_", "UNCP_W1_REGION_ACCESS_")
            )
            if is_bitfield_flag and shift_m is None:
                errors.append(
                    f"Constant {name}: bitfield flag must use canonical '(1U << k)' shift form, got '{m.value}'."
                )
            requires_bit_range = (
                shift_m is not None
                or is_bitfield_flag
                or name.endswith(("_SHIFT", "_MASK"))
            )
            if requires_bit_range and br is None:
                errors.append(
                    f"Constant {name}: bit_range is required and must not be null."
                )
            elif not requires_bit_range and br is not None:
                errors.append(
                    f"Constant {name}: non-bitfield constant must have bit_range null, got '{br}'."
                )
            elif br is not None:
                if not isinstance(br, str):
                    errors.append(f"Constant {name}: invalid bit_range {br!r}.")
                else:
                    bm = re.fullmatch(r"(0|[1-9][0-9]*):(0|[1-9][0-9]*)", br)
                    if not bm or not (31 >= int(bm.group(1)) >= int(bm.group(2)) >= 0):
                        errors.append(f"Constant {name}: invalid bit_range '{br}'.")
                    else:
                        hi_bit, lo_bit = int(bm.group(1)), int(bm.group(2))
                        eval_val = macro_values.get(name)
                        if shift_m:
                            bit_idx = int(shift_m.group(1))
                            if (hi_bit, lo_bit) != (bit_idx, bit_idx):
                                errors.append(
                                    f"Constant {name}: bit_range '{br}' mismatches bit shift '{bit_idx}:{bit_idx}'."
                                )
                        elif name.endswith("_SHIFT") and eval_val is not None:
                            if lo_bit != eval_val:
                                errors.append(
                                    f"Constant {name}: bit_range '{br}' low bit does not match shift value {eval_val}."
                                )
                            exp_shift_br = EXPECTED_SHIFT_BIT_RANGES.get(name)
                            if exp_shift_br is not None and br != exp_shift_br:
                                errors.append(
                                    f"Constant {name}: bit_range '{br}' mismatches canonical range '{exp_shift_br}'."
                                )
                        elif name.endswith("_MASK") and eval_val is not None:
                            expected_mask = ((1 << (hi_bit - lo_bit + 1)) - 1) << lo_bit
                            if eval_val != expected_mask:
                                errors.append(
                                    f"Constant {name}: bit_range '{br}' mask {hex(expected_mask)} mismatches {hex(eval_val)}."
                                )

    total_fields = 0
    expected_sizeof: dict[str, int] = {}
    expected_offsetof: dict[tuple[str, str], int] = {}

    for s_name, s in header_struct_map.items():
        s_tags, s_doc_errs = validate_doc_provenance(f"struct:{s_name}", s.docstring)
        errors.extend(s_doc_errs)
        m_struct = manifest_structs.get(s_name)
        if m_struct is not None:
            errors.extend(
                validate_manifest_entry(f"struct:{s_name}", m_struct, ALLOWED_STRUCT_KEYS)
            )
            errors.extend(compare_canonical_text(f"struct:{s_name}", s_tags, m_struct))
        p_struct = struct_probes.get(s_name)
        if p_struct is not None:
            expected_sizeof[s_name] = int(p_struct["size"])
        if m_struct is not None and p_struct is not None:
            m_size = m_struct.get("size_bytes")
            if not _is_strict_int(m_size) or m_size != p_struct.get("size"):
                errors.append(
                    f"Size mismatch for struct {s_name}: manifest={m_size!r}, c11={p_struct.get('size')}."
                )
            m_align = m_struct.get("alignment_bytes")
            if not _is_strict_int(m_align) or m_align != p_struct.get("align"):
                errors.append(
                    f"Alignment mismatch for struct {s_name}: manifest={m_align!r}, c11={p_struct.get('align')}."
                )

        raw_m_fields = m_struct.get("fields", []) if m_struct else []
        if not isinstance(raw_m_fields, list):
            errors.append(f"Manifest struct {s_name}: fields must be a list.")
            raw_m_fields = []
        m_fields = {
            f["name"]: f
            for f in raw_m_fields
            if isinstance(f, dict) and isinstance(f.get("name"), str) and f["name"]
        }
        if m_struct is not None and len(m_fields) != len(raw_m_fields):
            errors.append(
                f"Manifest struct {s_name} contains duplicate or unnamed fields[] entries."
            )
        h_field_names = [f.name for f in s.fields]
        if set(h_field_names) != set(m_fields):
            errors.append(
                f"Field bijection mismatch for struct {s_name}: "
                f"header_only={sorted(set(h_field_names) - set(m_fields))}, "
                f"manifest_only={sorted(set(m_fields) - set(h_field_names))}."
            )
        hdr_field_order = tuple(h_field_names)
        man_field_order = tuple(
            mf.get("name") for mf in raw_m_fields if isinstance(mf, dict)
        )
        if hdr_field_order != man_field_order:
            errors.append(
                f"Field order mismatch for struct {s_name}: header={hdr_field_order}, manifest={man_field_order}."
            )

        sum_field_sizes = 0
        for f in s.fields:
            total_fields += 1
            f_tags, f_doc_errs = validate_doc_provenance(
                f"field:{s_name}.{f.name}", f.docstring
            )
            errors.extend(f_doc_errs)
            mf = m_fields.get(f.name)
            pf = p_struct.get("fields", {}).get(f.name) if p_struct else None
            if pf is not None:
                sum_field_sizes += int(pf["size"])
                expected_offsetof[(s_name, f.name)] = int(pf["offset"])
            if mf is not None:
                errors.extend(
                    validate_manifest_entry(
                        f"field:{s_name}.{f.name}", mf, ALLOWED_FIELD_KEYS
                    )
                )
                errors.extend(
                    compare_canonical_text(f"field:{s_name}.{f.name}", f_tags, mf)
                )
                if mf.get("type") != f.c_type:
                    errors.append(
                        f"Type mismatch for field {s_name}.{f.name}: header='{f.c_type}', manifest='{mf.get('type')}'."
                    )
                if pf is not None:
                    mf_off = mf.get("offset")
                    if not _is_strict_int(mf_off) or mf_off != pf.get("offset"):
                        errors.append(
                            f"Offset mismatch for field {s_name}.{f.name}: "
                            f"manifest={mf_off!r}, c11={pf.get('offset')}."
                        )
                    mf_size = mf.get("size_bytes")
                    if not _is_strict_int(mf_size) or mf_size != pf.get("size"):
                        errors.append(
                            f"Size mismatch for field {s_name}.{f.name}: "
                            f"manifest={mf_size!r}, c11={pf.get('size')}."
                        )
        if p_struct is not None and sum_field_sizes != int(p_struct["size"]):
            errors.append(
                f"Implicit padding detected in struct {s_name}: sum_fields={sum_field_sizes}, sizeof={p_struct['size']}."
            )

    expected_docs = 1 + len(macros) + len(structs) + total_fields
    if doc_count != expected_docs:
        errors.append(
            f"Orphaned or missing Doxygen docstring count mismatch: found={doc_count}, expected={expected_docs}."
        )
    if sizeof_total != len(structs) or sizeof_asserts != expected_sizeof:
        errors.append(
            f"sizeof _Static_assert coverage mismatch: found_total={sizeof_total}, "
            f"distinct={len(sizeof_asserts)}, expected={len(structs)}."
        )
    if offsetof_total != total_fields or offsetof_asserts != expected_offsetof:
        errors.append(
            f"offsetof _Static_assert coverage mismatch: found_total={offsetof_total}, "
            f"distinct={len(offsetof_asserts)}, expected={total_fields}."
        )

    errors.extend(_validate_spec_structure(spec_text))
    spec_rows, spec_errors = parse_spec_register_table(
        spec_text, _validate_structure=False
    )
    errors.extend(spec_errors)
    if set(spec_rows) != set(manifest_regs):
        errors.append(
            f"Spec §3.2 register table mismatch: spec_only={sorted(set(spec_rows) - set(manifest_regs))}, "
            f"manifest_only={sorted(set(manifest_regs) - set(spec_rows))}"
        )
    for sym, srow in spec_rows.items():
        mrow = manifest_regs.get(sym)
        if mrow is None:
            continue
        for key in ("block", "width_bits", "access", "origin"):
            if srow[key] != mrow.get(key):
                errors.append(
                    f"Spec §3.2 mismatch for {sym}.{key}: spec={srow[key]}, manifest={mrow.get(key)}."
                )
        s_off = normalize_c_int(srow["offset"])
        m_off = normalize_c_int(str(mrow.get("offset", "")))
        if s_off != m_off:
            errors.append(
                f"Spec §3.2 offset mismatch for {sym}: spec={srow['offset']}, manifest={mrow.get('offset')}."
            )

    spec_consts, spec_const_bit_ranges, spec_structs, spec_310_errors = (
        parse_spec_section_3_10(spec_text, _validate_structure=False)
    )
    errors.extend(spec_310_errors)
    if set(spec_consts) != set(manifest_consts):
        errors.append(
            f"Spec §3.10 constant bijection mismatch: spec_only={sorted(set(spec_consts) - set(manifest_consts))}, "
            f"manifest_only={sorted(set(manifest_consts) - set(spec_consts))}."
        )
    for sym, sval in spec_consts.items():
        mrow = manifest_consts.get(sym)
        if (
            mrow is not None
            and isinstance(mrow.get("value"), str)
            and sval != mrow["value"]
        ):
            errors.append(
                f"Spec §3.10 constant value mismatch for {sym}: spec='{sval}', manifest='{mrow['value']}'."
            )
    for sym, mrow in manifest_consts.items():
        m_br = mrow.get("bit_range")
        m_val = mrow.get("value")
        if (
            m_br is not None
            and isinstance(m_val, str)
            and not re.fullmatch(r"\(1U << [0-9]+\)", m_val)
            and sym not in spec_const_bit_ranges
        ):
            errors.append(
                f"Spec §3.10 missing required bit_range '({m_br})' for {sym}."
            )
    for sym, s_br in spec_const_bit_ranges.items():
        mrow = manifest_consts.get(sym)
        if mrow is None:
            continue
        m_br = mrow.get("bit_range")
        if m_br is None:
            errors.append(
                f"Spec §3.10 spurious bit_range '({s_br})' on non-bitfield constant {sym}."
            )
        elif s_br != m_br:
            errors.append(
                f"Spec §3.10 bit_range mismatch for {sym}: spec='{s_br}', manifest='{m_br}'."
            )
    if set(spec_structs) != set(manifest_structs):
        errors.append(
            f"Spec §3.10 struct bijection mismatch: spec_only={sorted(set(spec_structs) - set(manifest_structs))}, "
            f"manifest_only={sorted(set(manifest_structs) - set(spec_structs))}."
        )
    for s_name, s_spec in spec_structs.items():
        mrow = manifest_structs.get(s_name)
        if mrow is None:
            continue
        if s_spec["size_bytes"] != mrow.get("size_bytes"):
            errors.append(
                f"Spec §3.10 size mismatch for struct {s_name}: spec={s_spec['size_bytes']}, manifest={mrow.get('size_bytes')}."
            )
        if s_spec["alignment_bytes"] != mrow.get("alignment_bytes"):
            errors.append(
                f"Spec §3.10 alignment mismatch for struct {s_name}: spec={s_spec['alignment_bytes']}, manifest={mrow.get('alignment_bytes')}."
            )
        m_fields_list = mrow.get("fields", [])
        m_field_tuples = [
            (f.get("offset"), f.get("name"), f.get("type"), f.get("size_bytes"))
            for f in (m_fields_list if isinstance(m_fields_list, list) else [])
            if isinstance(f, dict)
        ]
        s_field_tuples = [
            (f["offset"], f["name"], f["type"], f["size_bytes"])
            for f in s_spec["fields"]
        ]
        if s_field_tuples != m_field_tuples:
            errors.append(
                f"Spec §3.10 field list mismatch for struct {s_name}: spec={s_field_tuples} vs manifest={m_field_tuples}."
            )

    errors.extend(
        check_anti_cribbing(
            macros, macro_values, structs, struct_probes, manifest_regs, manifest_consts
        )
    )

    report: dict[str, Any] = {
        "status": "PASS" if not errors else "FAIL",
        "header_path": str(header_path),
        "manifest_path": str(manifest_path),
        "spec_path": str(spec_path),
        "counts": {
            "registers": len(header_regs),
            "bitfields_and_constants": len(header_consts),
            "structs": len(structs),
            "fields": total_fields,
            "files": len(files_list),
            "spec_table_rows": len(spec_rows),
            "spec_3_10_constants": len(spec_consts),
            "spec_3_10_structs": len(spec_structs),
            "errors": len(errors),
        },
        "errors": errors,
    }
    return len(errors) == 0, report


def main() -> int:
    """CLI entry point for UNCP-W1 three-way provenance verification."""
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Verify UNCP-W1 file/struct/offset/bitfield provenance and anti-cribbing rules."
    )
    parser.add_argument(
        "--header",
        type=Path,
        default=repo_root / "include" / "uncp_abi.h",
        help="Path to uncp_abi.h header file.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=repo_root / "docs" / "uncp-abi-provenance.json",
        help="Path to uncp-abi-provenance.json manifest file.",
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=repo_root / "uncp-v1.0.md",
        help="Path to uncp-v1.0.md specification file.",
    )
    args = parser.parse_args()
    passed, report = verify(args.header, args.manifest, args.spec)
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

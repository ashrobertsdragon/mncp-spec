"""Executable reference model for UNCP-W1 discovery, regions, contexts, events, and poke.

SPDX-License-Identifier: Apache-2.0 OR MIT

The model is deliberately written from the normative text of uncp-v1.0.md
(sections 3.1, 3.4.1, 3.5, 3.6) and shares no code with the header or the
provenance verifier. It exists so the rules that two implementations could
read differently have one executable reading that tests can attack.
"""

from __future__ import annotations

import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

DVSEC_EXT_CAP_ID = 0x0023
DVSEC_VENDOR_ID_PLACEHOLDER = 0xFFFF
DVSEC_ID = 0x0001
DVSEC_REV = 1
DVSEC_LEN = 28
MIN_REGION_EXTENTS = 1024
REGION_PART_MORE = 1 << 0
ACCESS_DEV_READ = 1 << 0
ACCESS_DEV_WRITE = 1 << 1
MAX_EXT_CAP_ENTRIES = 480
EXT_CAP_BASE = 0x100
EXT_CAP_END = 0x1000

OUTCOME_OK = 0
OUTCOME_BAD_FORMAT = 1
OUTCOME_BAD_LENGTH = 3
OUTCOME_BAD_REGION = 5
OUTCOME_ACCESS_DENIED = 6
OUTCOME_OUT_OF_RANGE = 7
OUTCOME_NO_RESOURCES = 8
OUTCOME_BUSY = 9

EVENT_EMPTY = 0
EVENT_DELIVERED = 1
DROPPED_BEFORE_MAX = 0xFFFF
U32_MAX = 0xFFFFFFFF
U64_MAX = 0xFFFFFFFFFFFFFFFF


class DiscoveryError(Exception):
    """Raised when DVSEC discovery must reject the function."""


class ProtocolViolation(Exception):
    """Raised when a peer breaks a normative protocol rule."""


def _dword(config: bytes, offset: int) -> int:
    """Reads one little-endian dword from config space."""
    return struct.unpack_from("<I", config, offset)[0]


def walk_ext_caps(config: bytes) -> list[int]:
    """Returns extended capability header offsets, enforcing the section 3.1 walk bounds."""
    if len(config) < EXT_CAP_BASE + 4:
        raise DiscoveryError("config space too small for extended capabilities")
    first = _dword(config, EXT_CAP_BASE)
    if first in (0x00000000, 0xFFFFFFFF):
        return []
    offsets: list[int] = []
    seen: set[int] = set()
    offset = EXT_CAP_BASE
    while True:
        if offset % 4 != 0 or offset < EXT_CAP_BASE or offset >= EXT_CAP_END:
            raise DiscoveryError("invalid capability offset")
        if offset + 4 > len(config):
            raise DiscoveryError("capability offset beyond config space")
        if offset in seen:
            raise DiscoveryError("capability list loops")
        if len(offsets) >= MAX_EXT_CAP_ENTRIES:
            raise DiscoveryError("capability list exceeds 480 entries")
        seen.add(offset)
        offsets.append(offset)
        nxt = (_dword(config, offset) >> 20) & 0xFFF
        if nxt == 0:
            return offsets
        if nxt % 4 != 0 or nxt < EXT_CAP_BASE or nxt >= EXT_CAP_END:
            raise DiscoveryError("invalid next capability pointer")
        offset = nxt


def find_uncp_dvsec(
    config: bytes, designated_vendor_id: int, *, production: bool = False
) -> int:
    """Returns the offset of the single DVSEC matching (designated_vendor_id, DVSEC_ID)."""
    if production and designated_vendor_id == DVSEC_VENDOR_ID_PLACEHOLDER:
        raise DiscoveryError("UNCP_W1_DVSEC_VENDOR_ID is still the unassigned placeholder")
    matches: list[int] = []
    for off in walk_ext_caps(config):
        if _dword(config, off) & 0xFFFF != DVSEC_EXT_CAP_ID:
            continue
        if off + 12 > len(config):
            raise DiscoveryError("truncated DVSEC header")
        hdr1 = _dword(config, off + 4)
        hdr2 = _dword(config, off + 8)
        if hdr1 & 0xFFFF == designated_vendor_id and hdr2 & 0xFFFF == DVSEC_ID:
            matches.append(off)
    if not matches:
        raise DiscoveryError("no matching DVSEC")
    if len(matches) > 1:
        raise DiscoveryError("more than one matching DVSEC")
    off = matches[0]
    hdr1 = _dword(config, off + 4)
    if (hdr1 >> 16) & 0xF != DVSEC_REV or (hdr1 >> 20) & 0xFFF != DVSEC_LEN:
        raise DiscoveryError("DVSEC revision or length mismatch")
    if _dword(config, off + 8) >> 16 != 0:
        raise DiscoveryError("DVSEC header 2 reserved bits set")
    return off


@dataclass(frozen=True)
class Extent:
    """One DMA extent of a region in wire order."""

    dma_addr: int
    byte_len: int


@dataclass(frozen=True)
class Segment:
    """One contiguous DMA run produced by resolving a slice."""

    dma_addr: int
    byte_len: int


def resolve_slice(
    extents: list[Extent], byte_offset: int, byte_len: int
) -> list[Segment]:
    """Resolves a logical slice to ordered DMA segments (section 3.5 step 2a)."""
    total = sum(e.byte_len for e in extents)
    if byte_len <= 0 or byte_offset > total or byte_len > total - byte_offset:
        raise ValueError("slice out of range")
    end = byte_offset + byte_len
    segments: list[Segment] = []
    prefix = 0
    for ext in extents:
        lo = max(byte_offset, prefix)
        hi = min(end, prefix + ext.byte_len)
        if lo < hi:
            segments.append(Segment(ext.dma_addr + (lo - prefix), hi - lo))
        prefix += ext.byte_len
    return segments


def format_segments(segments: list[Segment]) -> str:
    """Formats segments the way the specification's worked examples do."""
    return ", ".join(f"[0x{s.dma_addr:08X}, +0x{s.byte_len:X})" for s in segments)


class RegionState(Enum):
    """Lifecycle of a registered region."""

    OPEN = "open"
    ACTIVE = "active"


@dataclass
class _Region:
    token: int
    access_flags: int
    context_id: int
    extents: list[Extent]
    state: RegionState
    refcount: int = 0


@dataclass(frozen=True)
class RegionResult:
    """Outcome of a region registration step."""

    outcome: int
    token: int = 0
    total_bytes: int = 0


def _overlaps(a: Extent, b: Extent) -> bool:
    """Returns whether two extents share any DMA byte."""
    return a.dma_addr < b.dma_addr + b.byte_len and b.dma_addr < a.dma_addr + a.byte_len


class RegionTable:
    """Device-side region table covering single-part and multi-part registration."""

    def __init__(
        self,
        *,
        max_region_bytes: int = 1 << 32,
        max_regions: int = 64,
        extent_capacity: int = MIN_REGION_EXTENTS,
        control_plane: tuple[Extent, ...] = (),
        contexts: set[int] | None = None,
    ) -> None:
        self.max_region_bytes = max_region_bytes
        self.max_regions = max_regions
        self.extent_capacity = extent_capacity
        self.control_plane = control_plane
        self.contexts = contexts if contexts is not None else set()
        self.regions: dict[int, _Region] = {}
        self._next_token = 1

    def _validate_extents(
        self, new: list[Extent], existing: list[Extent], skip_token: int | None
    ) -> int:
        """Applies the per-extent, overlap, control-plane, size, and capacity checks."""
        for e in new:
            if e.dma_addr == 0 or e.byte_len <= 0 or e.byte_len > U64_MAX - e.dma_addr:
                return OUTCOME_OUT_OF_RANGE
        for i, a in enumerate(new):
            for b in new[i + 1 :]:
                if _overlaps(a, b):
                    return OUTCOME_BUSY
        others = [
            x
            for r in self.regions.values()
            if r.token != skip_token
            for x in r.extents
        ]
        for a in new:
            if any(_overlaps(a, x) for x in others + existing):
                return OUTCOME_BUSY
        for a in new:
            if any(_overlaps(a, c) for c in self.control_plane):
                return OUTCOME_ACCESS_DENIED
        if sum(e.byte_len for e in existing + new) > self.max_region_bytes:
            return OUTCOME_OUT_OF_RANGE
        if len(existing) + len(new) > self.extent_capacity:
            return OUTCOME_NO_RESOURCES
        return OUTCOME_OK

    def register(
        self,
        access_flags: int,
        context_id: int,
        extents: list[Extent],
        *,
        more: bool = False,
    ) -> RegionResult:
        """Registers the first part of a region; more=True leaves it OPEN."""
        code = self._validate_extents(extents, [], None)
        if code != OUTCOME_OK:
            return RegionResult(code)
        if len(self.regions) >= self.max_regions:
            return RegionResult(OUTCOME_NO_RESOURCES)
        if context_id != 0 and context_id not in self.contexts:
            return RegionResult(OUTCOME_ACCESS_DENIED)
        token = self._next_token
        self._next_token += 1
        state = RegionState.OPEN if more else RegionState.ACTIVE
        self.regions[token] = _Region(
            token, access_flags, context_id, list(extents), state
        )
        return RegionResult(OUTCOME_OK, token, sum(e.byte_len for e in extents))

    def extend(
        self, token: int, extents: list[Extent], *, more: bool = False
    ) -> RegionResult:
        """Appends a part to an OPEN region; a failed part changes nothing."""
        for e in extents:
            if e.dma_addr == 0 or e.byte_len <= 0 or e.byte_len > U64_MAX - e.dma_addr:
                return RegionResult(OUTCOME_OUT_OF_RANGE)
        region = self.regions.get(token)
        if region is None or region.state is not RegionState.OPEN:
            return RegionResult(OUTCOME_BAD_REGION)
        code = self._validate_extents(extents, region.extents, token)
        if code != OUTCOME_OK:
            return RegionResult(code)
        region.extents.extend(extents)
        if not more:
            region.state = RegionState.ACTIVE
        return RegionResult(
            OUTCOME_OK, token, sum(e.byte_len for e in region.extents)
        )

    def unregister(self, token: int) -> int:
        """Removes an OPEN or ACTIVE region with no outstanding references."""
        region = self.regions.get(token)
        if region is None:
            return OUTCOME_BAD_REGION
        if region.refcount > 0:
            return OUTCOME_BUSY
        del self.regions[token]
        return OUTCOME_OK

    def resolve(
        self, token: int, byte_offset: int, byte_len: int
    ) -> tuple[int, list[Segment]]:
        """Resolves a slice of an ACTIVE region to DMA segments."""
        region = self.regions.get(token)
        if region is None or region.state is not RegionState.ACTIVE:
            return OUTCOME_BAD_REGION, []
        try:
            return OUTCOME_OK, resolve_slice(region.extents, byte_offset, byte_len)
        except ValueError:
            return OUTCOME_OUT_OF_RANGE, []


def pack_extents(extents: list[Extent]) -> bytes:
    """Packs extents as consecutive struct uncp_w1_region_extent records."""
    return b"".join(struct.pack("<QQ", e.dma_addr, e.byte_len) for e in extents)


def pack_region_reg_req(
    access_flags: int, context_id: int, extents: list[Extent], reg_flags: int = 0
) -> bytes:
    """Packs a REGION_REGISTER payload (16-byte header plus extents)."""
    head = struct.pack("<IIII", access_flags, context_id, len(extents), reg_flags)
    return head + pack_extents(extents)


def pack_region_extend_req(
    token: int, extents: list[Extent], part_flags: int = 0
) -> bytes:
    """Packs a REGION_EXTEND payload (16-byte header plus extents)."""
    return struct.pack("<QII", token, len(extents), part_flags) + pack_extents(extents)


def _unpack_extents(body: bytes, count: int) -> list[Extent]:
    """Unpacks count extents from body."""
    return [
        Extent(*struct.unpack_from("<QQ", body, 16 * i)) for i in range(count)
    ]


def handle_region_register(table: RegionTable, payload: bytes) -> RegionResult:
    """Applies the section 3.5 step 2 wire checks, then registers."""
    if len(payload) < 16:
        return RegionResult(OUTCOME_BAD_LENGTH)
    access, ctx, count, reg_flags = struct.unpack_from("<IIII", payload, 0)
    if (
        reg_flags & ~REGION_PART_MORE
        or access & ~(ACCESS_DEV_READ | ACCESS_DEV_WRITE)
        or access == 0
    ):
        return RegionResult(OUTCOME_BAD_FORMAT)
    if count < 1 or len(payload) != 16 + count * 16:
        return RegionResult(OUTCOME_BAD_LENGTH)
    return table.register(
        access,
        ctx,
        _unpack_extents(payload[16:], count),
        more=bool(reg_flags & REGION_PART_MORE),
    )


def handle_region_extend(table: RegionTable, payload: bytes) -> RegionResult:
    """Applies the REGION_EXTEND wire checks in the order the specification lists."""
    if len(payload) < 16:
        return RegionResult(OUTCOME_BAD_LENGTH)
    token, count, part_flags = struct.unpack_from("<QII", payload, 0)
    if part_flags & ~REGION_PART_MORE:
        return RegionResult(OUTCOME_BAD_FORMAT)
    if count < 1 or len(payload) != 16 + count * 16:
        return RegionResult(OUTCOME_BAD_LENGTH)
    return table.extend(
        token,
        _unpack_extents(payload[16:], count),
        more=bool(part_flags & REGION_PART_MORE),
    )


class ContextTable:
    """Device-side context table implementing the create and destroy wire contract."""

    def __init__(self, *, capacity: int = 16, exhausted_at: int = U32_MAX) -> None:
        self.capacity = capacity
        self.exhausted_at = exhausted_at
        self.active: dict[int, int] = {}
        self.tombstones: set[int] = set()
        self.private_regions: dict[int, int] = {}
        self._next_id = 1

    def create(self, payload: bytes) -> tuple[int, bytes]:
        """Returns (outcome, response body) for CONTEXT_CREATE."""
        if len(payload) != 8:
            return OUTCOME_BAD_LENGTH, b""
        flags, reserved = struct.unpack("<II", payload)
        if flags != 0 or reserved != 0:
            return OUTCOME_BAD_FORMAT, b""
        if len(self.active) >= self.capacity or self._next_id > self.exhausted_at:
            return OUTCOME_NO_RESOURCES, b""
        ctx = self._next_id
        self._next_id += 1
        self.active[ctx] = 0
        return OUTCOME_OK, struct.pack("<II", ctx, 0)

    def destroy(self, payload: bytes) -> tuple[int, bytes]:
        """Returns (outcome, response body) for CONTEXT_DESTROY."""
        if len(payload) != 8:
            return OUTCOME_BAD_LENGTH, b""
        ctx, reserved = struct.unpack("<II", payload)
        if reserved != 0:
            return OUTCOME_BAD_FORMAT, b""
        if ctx == 0:
            return OUTCOME_BAD_FORMAT, b""
        if ctx not in self.active:
            return OUTCOME_ACCESS_DENIED, b""
        if self.active[ctx] > 0 or self.private_regions.get(ctx, 0) > 0:
            return OUTCOME_BUSY, b""
        del self.active[ctx]
        self.tombstones.add(ctx)
        return OUTCOME_OK, b""

    def reset(self) -> None:
        """Models quiesce, hard reset, FLR, or a session-ending fault."""
        self.active.clear()
        self.tombstones.clear()
        self.private_regions.clear()
        self._next_id = 1


def response_valid(kind: str, outcome: int, response_bytes: int, body: bytes) -> bool:
    """Applies the host-side response validation for context commands."""
    if kind == "create" and outcome == OUTCOME_OK:
        if response_bytes != 32 or len(body) != 8:
            return False
        return struct.unpack("<II", body)[0] != 0
    return response_bytes == 24


@dataclass
class EventSlot:
    """One 64-byte event record, reduced to the fields the ordering rules use."""

    state: int = EVENT_EMPTY
    event_kind: int = 0
    dropped_before: int = 0
    event_seq: int = 0
    timestamp_ns: int = 0


class EventDevice:
    """Device event ring with a single atomic commit point."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.slots = [EventSlot() for _ in range(count)]
        self.lock = threading.Lock()
        self.event_seq = 1
        self.dropped_since_delivered = 0
        self.event_dropped = 0
        self.drop_dirty = False
        self.dev_event_epoch = 0
        self.host_arm_epoch = 0
        self.msi_count = 0
        self._last_ts = 0

    def _evaluate_msi(self) -> None:
        """Triggers MSI-X when the device epoch differs from the armed epoch."""
        if self.dev_event_epoch != self.host_arm_epoch:
            self.msi_count += 1

    def _timestamp(self) -> int:
        """Returns a non-decreasing timestamp read inside the commit lock."""
        self._last_ts = max(self._last_ts, time.monotonic_ns())
        return self._last_ts

    def commit(self, event_kind: int) -> int | None:
        """Raises one event; returns its sequence number, or None when dropped."""
        with self.lock:
            seq = self.event_seq
            slot = self.slots[(seq - 1) % self.count]
            if slot.state != EVENT_EMPTY:
                self.dropped_since_delivered = min(
                    self.dropped_since_delivered + 1, U32_MAX
                )
                self.event_dropped = min(self.event_dropped + 1, U32_MAX)
                if not self.drop_dirty:
                    self.drop_dirty = True
                    self.dev_event_epoch = (self.dev_event_epoch + 1) & U32_MAX
                    self._evaluate_msi()
                return None
            slot.event_kind = event_kind
            slot.dropped_before = min(self.dropped_since_delivered, DROPPED_BEFORE_MAX)
            slot.event_seq = seq
            slot.timestamp_ns = self._timestamp()
            self.dropped_since_delivered = 0
            slot.state = EVENT_DELIVERED
            self.event_seq = seq + 1
            self.dev_event_epoch = (self.dev_event_epoch + 1) & U32_MAX
            self._evaluate_msi()
            return seq

    def arm(self, observed: int) -> None:
        """Models the atomic host write to HOST_ARM_EVENT_EPOCH."""
        with self.lock:
            self.host_arm_epoch = observed
            self.drop_dirty = False
            self._evaluate_msi()


class UnsafeEventDevice(EventDevice):
    """Negative model: sequence allocation and publication are separate steps."""

    def reserve(self) -> int:
        """Allocates a sequence number outside the publication critical section."""
        seq = self.event_seq
        self.event_seq += 1
        return seq

    def publish(self, seq: int, event_kind: int) -> None:
        """Publishes a previously reserved sequence number."""
        slot = self.slots[(seq - 1) % self.count]
        slot.event_kind = event_kind
        slot.event_seq = seq
        slot.state = EVENT_DELIVERED


class EventHost:
    """Single-consumer host side of the event ring (section 3.6)."""

    def __init__(self, device: EventDevice) -> None:
        self.device = device
        self.expected_seq = 1
        self.drops_accounted = 0
        self.consumed: list[EventSlot] = []
        self.drop_positions: list[tuple[int, int]] = []

    def _check(self, slot: EventSlot) -> None:
        """Validates one DELIVERED record against the consumption rule."""
        if slot.event_kind == 0 or slot.event_seq == 0:
            raise ProtocolViolation("invalid event record")
        if slot.event_seq != self.expected_seq:
            raise ProtocolViolation(
                f"event_seq {slot.event_seq} found where {self.expected_seq} was expected"
            )

    def _take(self, slot: EventSlot) -> None:
        """Consumes one validated record and advances the expected sequence."""
        self.consumed.append(
            EventSlot(
                slot.state,
                slot.event_kind,
                slot.dropped_before,
                slot.event_seq,
                slot.timestamp_ns,
            )
        )
        if slot.dropped_before:
            self.drop_positions.append((slot.event_seq, slot.dropped_before))
        self.drops_accounted += slot.dropped_before
        self.expected_seq += 1

    def _release(self, indices: list[int]) -> None:
        """Stores EMPTY into consumed slots."""
        for idx in indices:
            self.device.slots[idx].state = EVENT_EMPTY

    def drain_forward(self) -> int:
        """Consumes the contiguous run by examining only the slot for expected_seq."""
        taken = 0
        while True:
            idx = (self.expected_seq - 1) % self.device.count
            slot = self.device.slots[idx]
            if slot.state != EVENT_DELIVERED:
                return taken
            self._check(slot)
            self._take(slot)
            self._release([idx])
            taken += 1

    def drain_scan(
        self,
        order: str = "reversed",
        between_reads: Callable[[int], None] | None = None,
    ) -> int:
        """Reads the whole ring in the given order, then consumes the contiguous run.

        A hole followed by a later-numbered DELIVERED record is re-read once
        before it is treated as a violation.
        """
        count = self.device.count
        indices = list(range(count))
        if order == "reversed":
            indices.reverse()
        snapshot: dict[int, EventSlot] = {}
        for idx in indices:
            if between_reads is not None:
                between_reads(idx)
            slot = self.device.slots[idx]
            if slot.state == EVENT_DELIVERED:
                snapshot[slot.event_seq] = EventSlot(
                    slot.state,
                    slot.event_kind,
                    slot.dropped_before,
                    slot.event_seq,
                    slot.timestamp_ns,
                )
        if any(seq < self.expected_seq for seq in snapshot):
            raise ProtocolViolation("stale sequence number in ring")
        taken = 0
        released: list[int] = []
        seq = self.expected_seq
        while True:
            record = snapshot.get(seq)
            if record is None:
                later = [s for s in snapshot if s > seq]
                if not later:
                    break
                idx = (seq - 1) % count
                reread = self.device.slots[idx]
                if reread.state != EVENT_DELIVERED or reread.event_seq != seq:
                    raise ProtocolViolation(
                        f"event {seq} not visible although a later event is"
                    )
                record = reread
            self._check(record)
            self._take(record)
            released.append((seq - 1) % count)
            seq += 1
            taken += 1
        self._release(released)
        return taken

    def unattributed_drops(self) -> int:
        """BAR0 total minus consumed dropped_before: tail drops plus saturated excess."""
        return self.device.event_dropped - self.drops_accounted

    def saturated_gaps(self) -> int:
        """Number of consumed events whose dropped_before is the 0xFFFF lower bound."""
        return sum(1 for e in self.consumed if e.dropped_before == DROPPED_BEFORE_MAX)


def naive_gap_drop_count(seqs: list[int]) -> int:
    """Counts a sequence gap as a drop, the interpretation the old rule invited."""
    return sum(max(b - a - 1, 0) for a, b in zip(seqs, seqs[1:]))


class PokeDevice:
    """Device request discovery driven by the mandatory poke counter."""

    def __init__(self, slot_count: int, *, recovery_scan: bool = False) -> None:
        self.slot_count = slot_count
        self.slot_state = [0] * slot_count
        self.claimed = [False] * slot_count
        self.poke_seq = 0
        self.claimed_total = 0
        self.cursor = 0
        self.poke_recovered = 0
        self.fault = False
        self.scans = 0
        self.slot_reads = 0
        self.recovery_scan = recovery_scan

    @staticmethod
    def _signed(value: int) -> int:
        """Interprets a modulo 2^32 difference as a signed 32-bit integer."""
        value &= U32_MAX
        return value - (1 << 32) if value & 0x80000000 else value

    def outstanding(self) -> int:
        """Returns the signed number of announced but unclaimed publications."""
        return self._signed(self.poke_seq - self.claimed_total)

    def write_poke(self, value: int) -> None:
        """Latches the newest poke value; earlier values may be coalesced away."""
        self.poke_seq = value & U32_MAX

    def should_sleep(self) -> bool:
        """The sleep predicate is evaluated on the counters, never on an edge."""
        return self.poke_seq == self.claimed_total

    def service(
        self, between_reads: Callable[[int], None] | None = None
    ) -> int:
        """Claims announced slots from the rotating cursor; faults on an unresolved pass.

        Each pass snapshots the outstanding count on entry so pokes arriving
        mid-pass start a further pass instead of faulting the current one.
        `between_reads` is test-only (defaults None; production calls omit it).
        """
        if self.outstanding() <= 0:
            return 0
        claimed = 0
        while self.outstanding() > 0:
            required = self.outstanding()
            self.scans += 1
            start = self.cursor
            last_claimed: int | None = None
            for _step in range(self.slot_count):
                if required <= 0:
                    break
                idx = (start + _step) % self.slot_count
                self.slot_reads += 1
                if between_reads is not None:
                    between_reads(idx)
                if self.slot_state[idx] == 1 and not self.claimed[idx]:
                    self.claimed[idx] = True
                    self.claimed_total = (self.claimed_total + 1) & U32_MAX
                    required -= 1
                    last_claimed = idx
                    claimed += 1
            if last_claimed is not None:
                self.cursor = (last_claimed + 1) % self.slot_count
            if required > 0:
                self.fault = True
                break
        return claimed

    def recovery(self) -> int:
        """Optional full scan that claims unannounced REQUEST slots."""
        found = 0
        for idx in range(self.slot_count):
            self.slot_reads += 1
            if self.slot_state[idx] == 1 and not self.claimed[idx]:
                if self.outstanding() <= 0:
                    self.poke_recovered = min(self.poke_recovered + 1, U32_MAX)
                self.claimed[idx] = True
                self.claimed_total = (self.claimed_total + 1) & U32_MAX
                found += 1
        return found

    def respond(self, idx: int) -> None:
        """Publishes RESPONSE and clears the internal claimed bit."""
        self.claimed[idx] = False
        self.slot_state[idx] = 2


@dataclass
class PokeHost:
    """Host publication sequence performed under one submission lock."""

    device: PokeDevice
    pub_seq: int = 0
    pending_pokes: list[int] = field(default_factory=list)

    def store_request(self, idx: int) -> None:
        """Stores state = REQUEST for one slot."""
        self.device.slot_state[idx] = 1

    def bump_and_poke(self, *, deliver: bool = True) -> int:
        """Increments host_pub_seq and issues the poke write."""
        self.pub_seq = (self.pub_seq + 1) & U32_MAX
        self.pending_pokes.append(self.pub_seq)
        if deliver:
            self.device.write_poke(self.pub_seq)
        return self.pub_seq

    def publish(self, idx: int, *, deliver: bool = True) -> int:
        """Runs the full mandatory publish sequence for one slot."""
        self.store_request(idx)
        return self.bump_and_poke(deliver=deliver)

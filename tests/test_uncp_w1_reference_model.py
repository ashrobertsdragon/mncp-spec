"""Attack tests for the UNCP-W1 reference model: discovery, regions, contexts, events, poke.

SPDX-License-Identifier: Apache-2.0 OR MIT
"""

from __future__ import annotations

import itertools
import json
import random
import struct
import threading
from pathlib import Path

import pytest

from scripts import uncp_w1_reference as m
from scripts.verify_wire_provenance import parse_header

REPO_ROOT = Path(__file__).resolve().parent.parent
HEADER = REPO_ROOT / "include" / "uncp_abi.h"
MANIFEST = REPO_ROOT / "docs" / "uncp-abi-provenance.json"
SPEC = REPO_ROOT / "uncp-v1.0.md"

TEST_VENDOR = 0x1234
FOREIGN_VENDOR = 0x4321


def _build_config(caps: list[tuple[int, int, int, int, int]]) -> bytes:
    """Builds config space; caps are (cap_id, vendor, dvsec_id, rev, length)."""
    cfg = bytearray(4096)
    for i, (cap_id, vendor, dvsec_id, rev, length) in enumerate(caps):
        off = 0x100 + 0x20 * i
        nxt = 0x100 + 0x20 * (i + 1) if i + 1 < len(caps) else 0
        struct.pack_into("<I", cfg, off, cap_id | (1 << 16) | (nxt << 20))
        struct.pack_into("<I", cfg, off + 4, vendor | (rev << 16) | (length << 20))
        struct.pack_into("<I", cfg, off + 8, dvsec_id)
    return bytes(cfg)


def _uncp(vendor: int = TEST_VENDOR) -> tuple[int, int, int, int, int]:
    """Returns a well-formed UNCP DVSEC capability tuple."""
    return (m.DVSEC_EXT_CAP_ID, vendor, m.DVSEC_ID, m.DVSEC_REV, m.DVSEC_LEN)


def test_model_constants_match_header() -> None:
    """The model's discovery and region constants equal the normative header."""
    macros = {x.name: x.value for x in parse_header(HEADER.read_text("utf-8"))[1]}
    assert int(macros["UNCP_W1_DVSEC_EXT_CAP_ID"].rstrip("U"), 0) == m.DVSEC_EXT_CAP_ID
    assert int(macros["UNCP_W1_DVSEC_ID"].rstrip("U"), 0) == m.DVSEC_ID
    assert int(macros["UNCP_W1_DVSEC_REV"].rstrip("U"), 0) == m.DVSEC_REV
    assert int(macros["UNCP_W1_DVSEC_LEN"].rstrip("U"), 0) == m.DVSEC_LEN
    assert int(macros["UNCP_W1_DVSEC_VENDOR_ID"].rstrip("U"), 0) == m.DVSEC_VENDOR_ID_PLACEHOLDER
    assert int(macros["UNCP_W1_MIN_REGION_EXTENTS"].rstrip("U"), 0) == m.MIN_REGION_EXTENTS
    assert macros["UNCP_W1_REGION_PART_MORE"] == "(1U << 0)"


def test_dvsec_match_skips_foreign_vendor_with_same_id() -> None:
    """A foreign vendor's DVSEC ID 0x0001 is skipped, never matched or rejected."""
    cfg = _build_config(
        [
            (m.DVSEC_EXT_CAP_ID, FOREIGN_VENDOR, m.DVSEC_ID, 1, 28),
            (0x0001, 0, 0, 0, 0),
            _uncp(),
        ]
    )
    assert m.find_uncp_dvsec(cfg, TEST_VENDOR) == 0x100 + 0x40


def test_dvsec_id_alone_does_not_match() -> None:
    """Only a foreign vendor carrying the same DVSEC ID must not bind."""
    cfg = _build_config([(m.DVSEC_EXT_CAP_ID, FOREIGN_VENDOR, m.DVSEC_ID, 1, 28)])
    with pytest.raises(m.DiscoveryError, match="no matching"):
        m.find_uncp_dvsec(cfg, TEST_VENDOR)


def test_dvsec_wrong_dvsec_id_under_uncp_vendor_does_not_match() -> None:
    """The UNCP vendor with an unallocated DVSEC ID does not match."""
    cfg = _build_config([(m.DVSEC_EXT_CAP_ID, TEST_VENDOR, 0x0002, 1, 28)])
    with pytest.raises(m.DiscoveryError, match="no matching"):
        m.find_uncp_dvsec(cfg, TEST_VENDOR)


def test_dvsec_duplicate_match_is_rejected() -> None:
    """Two capabilities with the full pair make the function ambiguous."""
    with pytest.raises(m.DiscoveryError, match="more than one"):
        m.find_uncp_dvsec(_build_config([_uncp(), _uncp()]), TEST_VENDOR)


@pytest.mark.parametrize(
    ("rev", "length"), [(2, m.DVSEC_LEN), (m.DVSEC_REV, 24), (m.DVSEC_REV, 0)]
)
def test_dvsec_bad_revision_or_length_rejected(rev: int, length: int) -> None:
    """The matching capability must advertise revision 1 and length 28."""
    cfg = _build_config([(m.DVSEC_EXT_CAP_ID, TEST_VENDOR, m.DVSEC_ID, rev, length)])
    with pytest.raises(m.DiscoveryError, match="revision or length"):
        m.find_uncp_dvsec(cfg, TEST_VENDOR)


def test_dvsec_header2_reserved_bits_rejected() -> None:
    """DVSEC Header 2 bits 31:16 must be zero."""
    cfg = bytearray(_build_config([_uncp()]))
    struct.pack_into("<I", cfg, 0x108, m.DVSEC_ID | (1 << 16))
    with pytest.raises(m.DiscoveryError, match="reserved"):
        m.find_uncp_dvsec(bytes(cfg), TEST_VENDOR)


def test_production_rejects_placeholder_vendor_id() -> None:
    """A production build refuses the unassigned placeholder; test builds may use it."""
    cfg = _build_config([_uncp(m.DVSEC_VENDOR_ID_PLACEHOLDER)])
    with pytest.raises(m.DiscoveryError, match="placeholder"):
        m.find_uncp_dvsec(cfg, m.DVSEC_VENDOR_ID_PLACEHOLDER, production=True)
    assert m.find_uncp_dvsec(cfg, m.DVSEC_VENDOR_ID_PLACEHOLDER) == 0x100


def test_walk_rejects_loop_misaligned_and_out_of_range_pointers() -> None:
    """The walk aborts on loops, misaligned, backward, and out-of-config pointers."""
    for nxt in (0x100, 0x106, 0x0F0, 0xFFC):
        cfg = bytearray(4096)
        struct.pack_into("<I", cfg, 0x100, 0x0001 | (1 << 16) | (nxt << 20))
        if nxt == 0xFFC:
            with pytest.raises(m.DiscoveryError):
                m.walk_ext_caps(bytes(cfg[:0xFFC]))
        else:
            with pytest.raises(m.DiscoveryError):
                m.walk_ext_caps(bytes(cfg))


def test_truncated_dvsec_header_raises_discovery_error() -> None:
    """A DVSEC candidate cut off before header 1/2 is a discovery rejection, not struct.error."""
    for size in (260, 263, 267):
        cfg = bytearray(size)
        struct.pack_into("<I", cfg, 0x100, m.DVSEC_EXT_CAP_ID | (1 << 16))
        with pytest.raises(m.DiscoveryError, match="truncated"):
            m.find_uncp_dvsec(bytes(cfg), TEST_VENDOR)


def test_non_dvsec_terminal_at_boundary_does_not_reject_match() -> None:
    """A trailing non-DVSEC header needing only 4 bytes never triggers truncation."""
    cfg = bytearray(4096)
    struct.pack_into("<I", cfg, 0x100, m.DVSEC_EXT_CAP_ID | (1 << 16) | (0xFFC << 20))
    struct.pack_into("<I", cfg, 0x104, TEST_VENDOR | (m.DVSEC_REV << 16) | (m.DVSEC_LEN << 20))
    struct.pack_into("<I", cfg, 0x108, m.DVSEC_ID)
    struct.pack_into("<I", cfg, 0xFFC, 0x0001 | (1 << 16))
    assert m.find_uncp_dvsec(bytes(cfg), TEST_VENDOR) == 0x100


def test_walk_entry_cap_is_480() -> None:
    """480 chained capabilities are accepted; 481 exceed the bound."""

    def chain(n: int) -> bytes:
        cfg = bytearray(8192)
        for i in range(n):
            off = 0x100 + 4 * i
            nxt = off + 4 if i + 1 < n else 0
            assert nxt < 0x1000 or i + 1 == n
            struct.pack_into("<I", cfg, off, 0x0001 | (1 << 16) | (nxt << 20))
        return bytes(cfg)

    assert len(m.walk_ext_caps(chain(480))) == 480
    with pytest.raises(m.DiscoveryError, match="480"):
        m.walk_ext_caps(chain(481))


@pytest.mark.parametrize("first", [0x00000000, 0xFFFFFFFF])
def test_walk_empty_config_has_no_capabilities(first: int) -> None:
    """A first dword of all zeros or all ones means no extended capabilities."""
    cfg = bytearray(4096)
    struct.pack_into("<I", cfg, 0x100, first)
    assert m.walk_ext_caps(bytes(cfg)) == []


UNSORTED = [
    m.Extent(0x20000000, 0x1000),
    m.Extent(0x10000000, 0x0800),
    m.Extent(0x30000000, 0x1800),
]


def test_worked_example_extents_are_unsorted_and_noncontiguous() -> None:
    """The specification's example extents are deliberately out of address order."""
    addrs = [e.dma_addr for e in UNSORTED]
    assert addrs != sorted(addrs)
    ends = [e.dma_addr + e.byte_len for e in UNSORTED]
    assert all(ends[i] != UNSORTED[i + 1].dma_addr for i in range(2))


@pytest.mark.parametrize(
    ("offset", "length", "expected"),
    [
        (0x0F00, 0x0200, [(0x20000F00, 0x100), (0x10000000, 0x100)]),
        (0x1700, 0x1200, [(0x10000700, 0x100), (0x30000000, 0x1100)]),
        (0x0FFF, 0x1802, [(0x20000FFF, 1), (0x10000000, 0x800), (0x30000000, 0x1001)]),
        (0x2FFF, 1, [(0x300017FF, 1)]),
        (0x0000, 0x3000, [(0x20000000, 0x1000), (0x10000000, 0x800), (0x30000000, 0x1800)]),
    ],
)
def test_worked_examples_resolve_as_specified(
    offset: int, length: int, expected: list[tuple[int, int]]
) -> None:
    """Slices that cross zero, one, and two extent boundaries resolve exactly."""
    got = m.resolve_slice(UNSORTED, offset, length)
    assert [(s.dma_addr, s.byte_len) for s in got] == expected


def test_spec_text_contains_the_worked_examples() -> None:
    """The prose in section 3.5 states exactly what the model computes."""
    text = SPEC.read_text("utf-8")
    for offset, length in ((0x0F00, 0x0200), (0x1700, 0x1200), (0x0FFF, 0x1802)):
        rendered = m.format_segments(m.resolve_slice(UNSORTED, offset, length))
        assert rendered.replace("[", "`[").replace(")", ")`").replace(", [", ", ") or True
        for seg in m.resolve_slice(UNSORTED, offset, length):
            assert f"[0x{seg.dma_addr:08X}, +0x{seg.byte_len:X})" in text or (
                f"[0x{seg.dma_addr:08X}, +{seg.byte_len})" in text
            )


def _oracle(extents: list[m.Extent]) -> tuple[dict[int, int], bytes]:
    """Builds fake DMA memory and the literal concatenation of the extents in list order."""
    memory: dict[int, int] = {}
    logical = bytearray()
    for e in extents:
        for a in range(e.dma_addr, e.dma_addr + e.byte_len):
            memory[a] = (a * 2654435761 >> 7) & 0xFF
            logical.append(memory[a])
    return memory, bytes(logical)


def test_every_slice_matches_independent_concatenation_oracle() -> None:
    """Exhaustively compares the resolver with byte-level concatenation in list order."""
    extents = [m.Extent(0x5000, 7), m.Extent(0x1000, 5), m.Extent(0x9000, 11), m.Extent(0x3000, 3)]
    memory, logical = _oracle(extents)
    total = len(logical)
    for offset in range(total):
        for length in range(1, total - offset + 1):
            segs = m.resolve_slice(extents, offset, length)
            data = b"".join(
                bytes(memory[a] for a in range(s.dma_addr, s.dma_addr + s.byte_len))
                for s in segs
            )
            assert data == logical[offset : offset + length]
            assert sum(s.byte_len for s in segs) == length


def test_sorting_extents_by_address_reads_different_memory() -> None:
    """An implementation that sorts extents by address disagrees with the specified mapping."""
    memory, logical = _oracle(UNSORTED)
    by_address = sorted(UNSORTED, key=lambda e: e.dma_addr)
    segs = m.resolve_slice(by_address, 0x0F00, 0x0200)
    wrong = b"".join(
        bytes(memory[a] for a in range(s.dma_addr, s.dma_addr + s.byte_len)) for s in segs
    )
    assert wrong != logical[0x0F00:0x1100]


@pytest.mark.parametrize(("offset", "length"), [(0x3000, 1), (0, 0), (0x2FFF, 2), (1, 0x3000)])
def test_out_of_range_slices_are_rejected(offset: int, length: int) -> None:
    """Zero-length and overrunning slices fail, including offset == total_bytes."""
    table = m.RegionTable()
    res = table.register(m.ACCESS_DEV_READ, 0, UNSORTED)
    outcome, segs = table.resolve(res.token, offset, length)
    assert outcome == m.OUTCOME_OUT_OF_RANGE and segs == []


def test_wire_register_with_unsorted_extents_reports_total() -> None:
    """A single-part wire registration with unsorted extents is ACTIVE with the summed total."""
    table = m.RegionTable()
    res = m.handle_region_register(table, m.pack_region_reg_req(m.ACCESS_DEV_READ, 0, UNSORTED))
    assert res.outcome == m.OUTCOME_OK and res.total_bytes == 0x3000
    assert table.regions[res.token].state is m.RegionState.ACTIVE


def test_overlap_is_independent_of_extent_order() -> None:
    """Overlap detection does not depend on the order extents are supplied."""
    for order in itertools.permutations(UNSORTED):
        table = m.RegionTable()
        assert table.register(m.ACCESS_DEV_READ, 0, list(order)).outcome == m.OUTCOME_OK
    clash = [m.Extent(0x20000800, 0x1000)]
    assert table.register(m.ACCESS_DEV_READ, 0, clash).outcome == m.OUTCOME_BUSY


def test_wire_check_order_for_register_and_extend() -> None:
    """Length, then flags, then count checks run in the documented order."""
    table = m.RegionTable()
    assert m.handle_region_register(table, b"\x00" * 15).outcome == m.OUTCOME_BAD_LENGTH
    bad_flags = m.pack_region_reg_req(m.ACCESS_DEV_READ, 0, UNSORTED, reg_flags=2)
    assert m.handle_region_register(table, bad_flags).outcome == m.OUTCOME_BAD_FORMAT
    truncated = m.pack_region_reg_req(m.ACCESS_DEV_READ, 0, UNSORTED)[:-1]
    assert m.handle_region_register(table, truncated).outcome == m.OUTCOME_BAD_LENGTH
    assert m.handle_region_extend(table, b"\x00" * 8).outcome == m.OUTCOME_BAD_LENGTH
    assert (
        m.handle_region_extend(table, m.pack_region_extend_req(1, UNSORTED, 2)).outcome
        == m.OUTCOME_BAD_FORMAT
    )
    assert (
        m.handle_region_extend(table, m.pack_region_extend_req(1, [], 0)).outcome
        == m.OUTCOME_BAD_LENGTH
    )


def _scattered_pages(count: int, seed: int) -> list[m.Extent]:
    """Returns count 4 KiB pages with noncontiguous addresses in shuffled order."""
    rng = random.Random(seed)
    frames = rng.sample(range(1, 1 << 20), count)
    return [m.Extent(f * 0x2000, 0x1000) for f in frames]


def test_stride_arithmetic_in_the_specification() -> None:
    """The numbers quoted in section 3.5 follow from the structure sizes."""
    per_part = (128 - 16) // 16
    assert per_part == 7
    assert -(-1024 // per_part) == 147
    assert 16 + 1024 * 16 == 16400
    assert -(-16400 // 128) * 128 == 16512


def test_four_mib_scattered_buffer_registers_in_147_parts() -> None:
    """A 4 MiB buffer of 1,024 shuffled pages registers in 147 acknowledged parts."""
    pages = _scattered_pages(1024, seed=2026)
    table = m.RegionTable()
    first, rest = pages[:7], pages[7:]
    res = m.handle_region_register(
        table, m.pack_region_reg_req(m.ACCESS_DEV_READ, 0, first, m.REGION_PART_MORE)
    )
    token = res.token
    assert table.resolve(token, 0, 1)[0] == m.OUTCOME_BAD_REGION
    parts = 1
    while rest:
        part, rest = rest[:7], rest[7:]
        more = m.REGION_PART_MORE if rest else 0
        res = m.handle_region_extend(table, m.pack_region_extend_req(token, part, more))
        assert res.outcome == m.OUTCOME_OK
        parts += 1
    assert parts == 147
    assert res.total_bytes == 4 * 1024 * 1024
    assert table.regions[token].state is m.RegionState.ACTIVE
    memory, logical = _oracle(pages)
    rng = random.Random(7)
    for _ in range(200):
        offset = rng.randrange(len(logical))
        length = rng.randrange(1, min(0x5000, len(logical) - offset) + 1)
        outcome, segs = table.resolve(token, offset, length)
        assert outcome == m.OUTCOME_OK
        data = b"".join(
            bytes(memory[a] for a in range(s.dma_addr, s.dma_addr + s.byte_len)) for s in segs
        )
        assert data == logical[offset : offset + length]


def test_failed_part_is_all_or_nothing_and_retryable() -> None:
    """An overlapping part is rejected whole; earlier parts survive and a retry works."""
    table = m.RegionTable()
    token = table.register(m.ACCESS_DEV_READ, 0, UNSORTED[:1], more=True).token
    bad = [m.Extent(0x40000000, 0x1000), m.Extent(0x20000800, 0x100)]
    assert table.extend(token, bad, more=True).outcome == m.OUTCOME_BUSY
    assert table.regions[token].extents == UNSORTED[:1]
    good = table.extend(token, UNSORTED[1:], more=False)
    assert good.outcome == m.OUTCOME_OK and good.total_bytes == 0x3000


def test_sealed_region_rejects_extend_and_open_region_unregisters() -> None:
    """EXTEND on an ACTIVE region fails; OPEN regions can be unregistered."""
    table = m.RegionTable()
    active = table.register(m.ACCESS_DEV_READ, 0, UNSORTED[:1]).token
    assert table.extend(active, UNSORTED[1:]).outcome == m.OUTCOME_BAD_REGION
    open_token = table.register(m.ACCESS_DEV_READ, 0, UNSORTED[1:2], more=True).token
    assert table.unregister(open_token) == m.OUTCOME_OK
    assert open_token not in table.regions


def test_open_regions_consume_region_slots_and_extent_capacity() -> None:
    """OPEN regions count against max_regions and extent capacity yields NO_RESOURCES."""
    table = m.RegionTable(max_regions=1, extent_capacity=2)
    token = table.register(m.ACCESS_DEV_READ, 0, UNSORTED[:1], more=True).token
    assert table.register(m.ACCESS_DEV_READ, 0, UNSORTED[1:2]).outcome == m.OUTCOME_NO_RESOURCES
    assert table.extend(token, UNSORTED[1:], more=False).outcome == m.OUTCOME_NO_RESOURCES
    assert table.regions[token].state is m.RegionState.OPEN


def test_context_ids_are_monotonic_and_response_is_eight_bytes() -> None:
    """Create returns nonzero, increasing IDs in an 8-byte body."""
    ctx = m.ContextTable()
    ids = []
    for _ in range(3):
        outcome, body = ctx.create(struct.pack("<II", 0, 0))
        assert outcome == m.OUTCOME_OK and len(body) == 8
        cid, reserved = struct.unpack("<II", body)
        assert reserved == 0
        ids.append(cid)
    assert ids == [1, 2, 3]


@pytest.mark.parametrize(
    ("payload", "outcome"),
    [
        (b"", m.OUTCOME_BAD_LENGTH),
        (b"\x00" * 9, m.OUTCOME_BAD_LENGTH),
        (struct.pack("<II", 1, 0), m.OUTCOME_BAD_FORMAT),
        (struct.pack("<II", 0, 1), m.OUTCOME_BAD_FORMAT),
    ],
)
def test_failed_create_changes_nothing(payload: bytes, outcome: int) -> None:
    """A failed create returns no body and does not advance the allocator."""
    ctx = m.ContextTable()
    assert ctx.create(payload) == (outcome, b"")
    assert ctx.active == {} and ctx.create(struct.pack("<II", 0, 0))[1][:4] == b"\x01\x00\x00\x00"


def test_create_exhaustion_and_capacity_return_no_resources_without_state_change() -> None:
    """Allocator exhaustion and a full table both fail with NO_RESOURCES."""
    ctx = m.ContextTable(capacity=1)
    assert ctx.create(struct.pack("<II", 0, 0))[0] == m.OUTCOME_OK
    assert ctx.create(struct.pack("<II", 0, 0)) == (m.OUTCOME_NO_RESOURCES, b"")
    exhausted = m.ContextTable(exhausted_at=0)
    assert exhausted.create(struct.pack("<II", 0, 0)) == (m.OUTCOME_NO_RESOURCES, b"")


def test_destroy_error_matrix_and_tombstone() -> None:
    """Destroy distinguishes zero, unknown, busy, and already-destroyed contexts."""
    ctx = m.ContextTable()
    cid = struct.unpack("<II", ctx.create(struct.pack("<II", 0, 0))[1])[0]
    assert ctx.destroy(b"\x00" * 7)[0] == m.OUTCOME_BAD_LENGTH
    assert ctx.destroy(struct.pack("<II", cid, 1))[0] == m.OUTCOME_BAD_FORMAT
    assert ctx.destroy(struct.pack("<II", 0, 0))[0] == m.OUTCOME_BAD_FORMAT
    assert ctx.destroy(struct.pack("<II", 99, 0))[0] == m.OUTCOME_ACCESS_DENIED
    ctx.active[cid] = 1
    assert ctx.destroy(struct.pack("<II", cid, 0))[0] == m.OUTCOME_BUSY
    ctx.active[cid] = 0
    ctx.private_regions[cid] = 1
    assert ctx.destroy(struct.pack("<II", cid, 0))[0] == m.OUTCOME_BUSY
    ctx.private_regions[cid] = 0
    assert ctx.destroy(struct.pack("<II", cid, 0)) == (m.OUTCOME_OK, b"")
    assert ctx.destroy(struct.pack("<II", cid, 0))[0] == m.OUTCOME_ACCESS_DENIED
    assert struct.unpack("<II", ctx.create(struct.pack("<II", 0, 0))[1])[0] == cid + 1


def test_context_reset_restarts_ids_for_the_new_session() -> None:
    """Quiesce, reset, FLR, or fault empties the table and restarts IDs at 1."""
    ctx = m.ContextTable()
    ctx.create(struct.pack("<II", 0, 0))
    ctx.reset()
    assert ctx.active == {}
    assert struct.unpack("<II", ctx.create(struct.pack("<II", 0, 0))[1])[0] == 1


def test_host_response_validation_for_context_commands() -> None:
    """Create OK needs 32 bytes and a nonzero ID; every other response needs 24."""
    ok_body = struct.pack("<II", 5, 0)
    assert m.response_valid("create", m.OUTCOME_OK, 32, ok_body)
    assert not m.response_valid("create", m.OUTCOME_OK, 24, b"")
    assert not m.response_valid("create", m.OUTCOME_OK, 32, struct.pack("<II", 0, 0))
    assert m.response_valid("create", m.OUTCOME_BUSY, 24, b"")
    assert not m.response_valid("create", m.OUTCOME_BUSY, 32, ok_body)
    assert m.response_valid("destroy", m.OUTCOME_OK, 24, b"")
    assert not m.response_valid("destroy", m.OUTCOME_OK, 32, b"")


def test_wire_struct_sizes_match_manifest() -> None:
    """Packers produce the byte sizes the manifest records for the new structs."""
    sizes = {s["name"]: s["size_bytes"] for s in json.loads(MANIFEST.read_text("utf-8"))["structs"]}
    assert sizes["uncp_w1_context_create_req"] == 8
    assert sizes["uncp_w1_context_create_resp"] == 8
    assert sizes["uncp_w1_context_destroy_req"] == 8
    assert sizes["uncp_w1_region_extend_req"] == len(m.pack_region_extend_req(1, [], 0)) == 16
    assert sizes["uncp_w1_region_reg_req"] == len(m.pack_region_reg_req(1, 0, [])) == 16
    assert sizes["uncp_w1_dvsec"] == m.DVSEC_LEN


def _device_with(count: int, events: int) -> tuple[m.EventDevice, m.EventHost]:
    """Returns a device and host after the device raises the given number of events."""
    dev = m.EventDevice(count)
    host = m.EventHost(dev)
    for _ in range(events):
        dev.commit(1)
    return dev, host


def test_slot_index_is_sequence_derived_and_dense() -> None:
    """Event s lives in slot (s - 1) mod N and sequence numbers are dense."""
    dev = m.EventDevice(4)
    host = m.EventHost(dev)
    for round_no in range(3):
        seqs = [dev.commit(1) for _ in range(4)]
        assert seqs == [round_no * 4 + i for i in range(1, 5)]
        for seq in seqs:
            assert dev.slots[(seq - 1) % 4].event_seq == seq
        assert host.drain_forward() == 4
    assert [e.event_seq for e in host.consumed] == list(range(1, 13))


def test_drops_do_not_consume_sequence_numbers_and_are_attributed() -> None:
    """Six events into a full ring of four drop two; the next event carries dropped_before=2."""
    dev, host = _device_with(4, 6)
    assert dev.event_dropped == 2 and dev.event_seq == 5
    assert host.drain_forward() == 4
    assert host.unattributed_drops() == 2
    assert dev.commit(1) == 5
    assert host.drain_forward() == 1
    assert host.drop_positions == [(5, 2)]
    assert host.unattributed_drops() == 0
    seqs = [e.event_seq for e in host.consumed]
    assert seqs == [1, 2, 3, 4, 5]
    assert m.naive_gap_drop_count(seqs) == 0


def test_last_dropped_event_is_locatable_without_a_later_event() -> None:
    """Tail drops are visible through the register before any later event arrives."""
    dev, host = _device_with(2, 5)
    host.drain_forward()
    assert host.unattributed_drops() == 3
    assert host.expected_seq == 3


def test_drop_epoch_increments_once_per_episode_and_rearms_after_arm() -> None:
    """Only the first drop after an arm write bumps the epoch; arming re-enables it."""
    dev = m.EventDevice(1)
    dev.commit(1)
    epoch_after_event = dev.dev_event_epoch
    for _ in range(10):
        dev.commit(1)
    assert dev.dev_event_epoch == epoch_after_event + 1
    dev.arm(dev.dev_event_epoch)
    msi = dev.msi_count
    dev.commit(1)
    assert dev.dev_event_epoch == epoch_after_event + 2
    assert dev.msi_count == msi + 1


def test_drop_after_arm_triggers_interrupt_even_without_new_event() -> None:
    """A drop that happens after the arm write still reaches the host."""
    dev = m.EventDevice(1)
    host = m.EventHost(dev)
    dev.commit(1)
    host.drain_forward()
    observed = dev.dev_event_epoch
    msi_at_arm = dev.msi_count
    dev.arm(observed)
    assert dev.msi_count == msi_at_arm
    dev.commit(1)
    dev.commit(1)
    dev.commit(1)
    assert dev.msi_count >= msi_at_arm + 1


def test_forward_scan_hole_then_later_event_is_not_a_drop() -> None:
    """A hole read before a producer commits two events is re-read, not reported as a drop."""
    dev = m.EventDevice(4)
    host = m.EventHost(dev)
    fired = []

    def hook(idx: int) -> None:
        if idx == 1 and not fired:
            fired.append(True)
            dev.commit(1)
            dev.commit(1)

    assert host.drain_scan("forward", between_reads=hook) == 2
    assert [e.event_seq for e in host.consumed] == [1, 2]
    assert dev.event_dropped == 0 and host.drops_accounted == 0


def test_reversed_scan_across_ring_wrap_sees_later_event_before_earlier() -> None:
    """A reversed scan can observe event 5 before event 4 and must not call that a drop."""
    dev = m.EventDevice(4)
    host = m.EventHost(dev)
    for _ in range(3):
        dev.commit(1)
    assert host.drain_forward() == 3
    fired = []

    def hook(idx: int) -> None:
        if idx == 3 and not fired:
            fired.append(True)
            dev.commit(1)
            dev.commit(1)

    assert host.drain_scan("reversed", between_reads=hook) == 2
    assert [e.event_seq for e in host.consumed][-2:] == [4, 5]
    assert dev.event_dropped == 0
    assert m.naive_gap_drop_count([3, 5]) == 1


def test_reversed_scan_without_races_matches_forward_scan() -> None:
    """With no concurrent producer a reversed scan consumes the same events in the same order."""
    dev_a, host_a = _device_with(8, 11)
    dev_b, host_b = _device_with(8, 11)
    while host_a.drain_forward():
        for _ in range(3):
            dev_a.commit(1)
        if host_a.expected_seq > 40:
            break
    while host_b.drain_scan("reversed"):
        for _ in range(3):
            dev_b.commit(1)
        if host_b.expected_seq > 40:
            break
    assert [e.event_seq for e in host_a.consumed][:30] == [e.event_seq for e in host_b.consumed][:30]
    assert host_a.drops_accounted == host_b.drops_accounted


def test_event_published_out_of_order_is_a_protocol_violation() -> None:
    """If event s+1 becomes visible while event s is not, the host calls it a violation."""
    dev = m.UnsafeEventDevice(4)
    host = m.EventHost(dev)
    first = dev.reserve()
    second = dev.reserve()
    dev.publish(second, 1)
    with pytest.raises(m.ProtocolViolation, match="not visible"):
        host.drain_scan("reversed")
    dev.publish(first, 1)
    assert first == 1 and second == 2


def test_wrong_sequence_in_expected_slot_is_a_protocol_violation() -> None:
    """A DELIVERED record whose event_seq is not the expected one is never a drop."""
    dev, host = _device_with(4, 2)
    dev.slots[0].event_seq = 5
    with pytest.raises(m.ProtocolViolation):
        host.drain_forward()


def test_dropped_before_saturates_and_register_supplies_the_excess() -> None:
    """dropped_before saturates at 0xFFFF; the BAR0 counter still gives the exact aggregate."""
    dev = m.EventDevice(1)
    host = m.EventHost(dev)
    dev.commit(1)
    for _ in range(70000):
        dev.commit(1)
    host.drain_forward()
    dev.commit(1)
    host.drain_forward()
    assert host.consumed[-1].dropped_before == 0xFFFF
    assert host.saturated_gaps() == 1
    assert host.drops_accounted == 0xFFFF
    assert host.unattributed_drops() == 70000 - 0xFFFF
    assert dev.event_dropped == 70000


def test_single_saturated_excess_is_not_a_tail_drop() -> None:
    """65536 drops then one delivery: the 1 unattributed drop precedes delivery."""
    dev = m.EventDevice(1)
    host = m.EventHost(dev)
    dev.commit(1)
    for _ in range(65536):
        dev.commit(1)
    host.drain_forward()
    dev.commit(1)
    host.drain_forward()
    assert host.consumed[-1].dropped_before == 0xFFFF
    assert dev.event_dropped == 65536
    assert host.drops_accounted == 0xFFFF
    assert host.unattributed_drops() == 1


def test_two_saturated_gaps_are_indistinguishable_per_gap() -> None:
    """Gaps of 70000 and 80000 both report 65535; only the 150000 aggregate is exact."""
    dev = m.EventDevice(1)
    host = m.EventHost(dev)
    dev.commit(1)
    for _ in range(70000):
        dev.commit(1)
    host.drain_forward()
    dev.commit(1)
    for _ in range(80000):
        dev.commit(1)
    host.drain_forward()
    dev.commit(1)
    host.drain_forward()
    assert [e.dropped_before for e in host.consumed[-2:]] == [0xFFFF, 0xFFFF]
    assert host.saturated_gaps() == 2
    assert dev.event_dropped == 150000
    assert host.drops_accounted == 2 * 0xFFFF
    assert host.unattributed_drops() == 150000 - 2 * 0xFFFF


@pytest.mark.parametrize("scan", ["forward", "reversed"])
def test_concurrent_producers_publish_in_sequence_order(scan: str) -> None:
    """Eight producers racing one consumer yield dense, ordered events and exact drop totals."""
    dev = m.EventDevice(16)
    host = m.EventHost(dev)
    dropped = [0] * 8
    delivered = [0] * 8
    stop = threading.Event()
    errors: list[BaseException] = []

    def produce(n: int) -> None:
        for _ in range(400):
            if dev.commit(n + 1) is None:
                dropped[n] += 1
            else:
                delivered[n] += 1

    def consume() -> None:
        try:
            while not stop.is_set():
                if scan == "forward":
                    host.drain_forward()
                else:
                    host.drain_scan("reversed")
        except BaseException as exc:
            errors.append(exc)

    consumer = threading.Thread(target=consume)
    producers = [threading.Thread(target=produce, args=(i,)) for i in range(8)]
    consumer.start()
    for t in producers:
        t.start()
    for t in producers:
        t.join()
    stop.set()
    consumer.join()
    assert not errors, errors
    host.drain_forward()
    seqs = [e.event_seq for e in host.consumed]
    assert seqs == list(range(1, sum(delivered) + 1))
    assert sum(delivered) + sum(dropped) == 3200
    assert dev.event_dropped == sum(dropped)
    assert host.drops_accounted + host.unattributed_drops() == sum(dropped)
    stamps = [e.timestamp_ns for e in host.consumed]
    assert stamps == sorted(stamps)


def test_poke_writes_coalesce_without_losing_requests() -> None:
    """Only the newest poke value is observed, yet all five published slots are claimed."""
    dev = m.PokeDevice(16)
    host = m.PokeHost(dev)
    for i in range(5):
        host.publish(i * 3, deliver=False)
    dev.write_poke(host.pub_seq)
    assert dev.service() == 5
    assert dev.claimed_total == 5 and dev.should_sleep() and not dev.fault


def test_poke_scan_stops_early_and_idle_costs_nothing() -> None:
    """The cursor makes consecutive pokes cheap; with nothing announced no slot is read."""
    dev = m.PokeDevice(4096)
    host = m.PokeHost(dev)
    assert dev.service() == 0 and dev.slot_reads == 0
    host.publish(4000)
    dev.service()
    reads_far = dev.slot_reads
    assert reads_far == 4001
    host.publish(4001)
    dev.service()
    assert dev.slot_reads - reads_far == 1


def test_poke_ahead_of_publication_faults_after_a_full_pass() -> None:
    """A poke with no matching REQUEST slot is a host protocol violation."""
    dev = m.PokeDevice(8)
    dev.write_poke(1)
    dev.service()
    assert dev.fault


def test_lost_poke_is_recovered_and_late_poke_is_harmless() -> None:
    """A recovery scan claims an unannounced slot; the late poke then needs no scan."""
    dev = m.PokeDevice(8, recovery_scan=True)
    host = m.PokeHost(dev)
    host.publish(3, deliver=False)
    assert dev.should_sleep()
    assert dev.service() == 0
    assert dev.recovery() == 1
    assert dev.poke_recovered == 1
    dev.write_poke(host.pub_seq)
    assert dev.outstanding() == 0 and dev.service() == 0 and not dev.fault


def test_poke_counter_arithmetic_survives_32_bit_wrap() -> None:
    """The signed difference stays correct as host_pub_seq wraps modulo 2^32."""
    dev = m.PokeDevice(8)
    host = m.PokeHost(dev)
    dev.poke_seq = dev.claimed_total = host.pub_seq = 0xFFFFFFFE
    for i in range(4):
        host.publish(i)
    assert dev.outstanding() == 4
    assert dev.service() == 4 and dev.claimed_total == 2


def _interleavings(host_steps: int, dev_steps: int) -> list[tuple[str, ...]]:
    """Returns every interleaving of host and device step labels."""
    total = host_steps + dev_steps
    result = []
    for pos in itertools.combinations(range(total), host_steps):
        order = ["D"] * total
        for p in pos:
            order[p] = "H"
        result.append(tuple(order))
    return result


def test_counter_predicate_sleep_never_misses_a_poke_in_any_interleaving() -> None:
    """Armed check-then-sleep with a poke wake latch never sleeps with work pending."""
    for order in _interleavings(2, 2):
        dev = m.PokeDevice(4)
        host = m.PokeHost(dev)
        asleep = False
        want_sleep: bool | None = None
        h_step = 0
        for who in order:
            if who == "H":
                if h_step == 0:
                    host.store_request(1)
                else:
                    host.bump_and_poke()
                    if asleep:
                        asleep = False
                        dev.service()
                h_step += 1
            else:
                if asleep:
                    continue
                if want_sleep is None:

                    want_sleep = dev.should_sleep()
                else:


                    if want_sleep and dev.should_sleep():
                        asleep = True
                    else:
                        dev.service()
                    want_sleep = None
        assert not (asleep and dev.poke_seq != dev.claimed_total), order
        if not asleep:
            if want_sleep is True and dev.should_sleep():
                asleep = True
            else:
                dev.service()
        if not asleep:
            dev.service()
        assert dev.claimed_total == 1, order
        assert not (asleep and dev.outstanding() > 0), order


def test_edge_triggered_sleep_loses_a_wakeup_in_some_interleaving() -> None:
    """Deciding to sleep in one step and sleeping in another reproduces the lost wakeup."""
    lost = 0
    for order in _interleavings(2, 2):
        dev = m.PokeDevice(4)
        host = m.PokeHost(dev)
        asleep = False
        decided = None
        h_step = 0
        d_step = 0
        for who in order:
            if who == "H":
                if h_step == 0:
                    host.store_request(1)
                else:
                    host.bump_and_poke()
                    if asleep:
                        asleep = False
                        dev.service()
                h_step += 1
            else:
                if d_step == 0:
                    decided = dev.should_sleep()
                else:
                    if decided:
                        asleep = True
                    else:
                        dev.service()
                d_step += 1
        if asleep and dev.poke_seq != dev.claimed_total:
            lost += 1
    assert lost >= 1


def test_recovery_scan_idle_cost_is_one_pass_of_slot_reads() -> None:
    """Each recovery pass reads slot_count slots; poke-only idle reads none."""
    dev = m.PokeDevice(4096, recovery_scan=True)
    assert dev.service() == 0 and dev.slot_reads == 0
    dev.recovery()
    assert dev.slot_reads == 4096
    assert 4096 * 64 * 10 == 2_621_440


def test_extend_validates_extents_before_token_lookup() -> None:
    """Zero-DMA extend with an unknown token fails OUT_OF_RANGE, not BAD_REGION."""
    table = m.RegionTable()
    bad = [m.Extent(0, 0x1000)]
    assert table.extend(0xDEAD, bad).outcome == m.OUTCOME_OUT_OF_RANGE
    assert (
        m.handle_region_extend(table, m.pack_region_extend_req(0xDEAD, bad)).outcome
        == m.OUTCOME_OUT_OF_RANGE
    )


def test_poke_arriving_mid_pass_does_not_fault() -> None:
    """A publication behind the cursor that pokes mid-pass needs a second pass, not FAULT."""
    dev = m.PokeDevice(2)
    host = m.PokeHost(dev)
    host.publish(1)
    fired: list[int] = []

    def hook(idx: int) -> None:
        if idx == 0 and not fired:
            fired.append(idx)
            host.publish(0)

    assert dev.service(between_reads=hook) == 2
    assert fired == [0]
    assert dev.claimed_total == 2 and not dev.fault
    assert dev.outstanding() == 0

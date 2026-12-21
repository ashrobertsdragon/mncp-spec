"""Independent hand-derived golden binary fixtures for all 15 UNCP v0.3 wire structures."""

from __future__ import annotations

import struct
from dataclasses import dataclass

from .abi_spec import (
    DTYPE_FP32,
    GRAPH_MAGIC,
    KV_TABLE_MAGIC,
    OP_CAP_MAGIC,
    OP_DMA_H2D,
    OP_GEMM,
    ROPE_SCALE_MAGIC,
    ROPE_SCALE_YARN,
    SPEC_VERSION_0_3,
    STRUCT_SPECS,
    UNCP_BINDING_ENTRY_LAYOUT,
    UNCP_CQE_LAYOUT,
    UNCP_GRAPH_EXEC_ARGS_HDR_LAYOUT,
    UNCP_GRAPH_HDR_LAYOUT,
    UNCP_GRAPH_NODE_LAYOUT,
    UNCP_IDENTIFY_LAYOUT,
    UNCP_KV_PAGE_TABLE_HDR_LAYOUT,
    UNCP_KV_SEQ_DESC_LAYOUT,
    UNCP_OP_CAP_DESC_LAYOUT,
    UNCP_ROPE_SCALE_PARAMS_LAYOUT,
    UNCP_SEQ_EXEC_DESC_LAYOUT,
    UNCP_SGL_DESC_LAYOUT,
    UNCP_SQE_LAYOUT,
    UNCP_TENSOR_DESC_LAYOUT,
    UNCP_VSEC_LAYOUT,
    VSEC_MAGIC,
    encode_cqe_status,
)


@dataclass(frozen=True)
class GoldenFixture:
    """Independently derived binary wire fixture and expected field values."""

    struct_name: str
    raw_bytes: bytes
    expected_offsets: dict[str, int]
    negative_reserved_bytes: bytes | None = None


def _build_vsec_fixture() -> GoldenFixture:
    """Build 24-byte VSEC fixture directly from Section 2.2 little-endian offsets."""
    raw = (
        (0x000B).to_bytes(2, "little")
        + (0x1401).to_bytes(2, "little")
        + (0x0183554E).to_bytes(4, "little")
        + VSEC_MAGIC.to_bytes(4, "little")
        + SPEC_VERSION_0_3.to_bytes(4, "little")
        + (0x00000000).to_bytes(4, "little")
        + (0x0000000F).to_bytes(4, "little")
    )
    assert len(raw) == 24
    return GoldenFixture("uncp_vsec", raw, UNCP_VSEC_LAYOUT.field_offsets())


def _build_sqe_fixture() -> GoldenFixture:
    """Build 64-byte SQE fixture for OP_DMA_H2D from Section 4.2 offsets."""
    raw = (
        bytes([OP_DMA_H2D, 0x05])
        + (0x0042).to_bytes(2, "little")
        + (0x00000001).to_bytes(4, "little")
        + (0x1000000000000001).to_bytes(8, "little")
        + (0x0000000200001000).to_bytes(8, "little")
        + (0x0000000000002000).to_bytes(8, "little")
        + (0x0000000000010000).to_bytes(8, "little")
        + (0x0).to_bytes(24, "little")
    )
    bad = bytearray(raw)
    bad[1] = 0x85
    assert len(raw) == 64
    return GoldenFixture("uncp_sqe", raw, UNCP_SQE_LAYOUT.field_offsets(), bytes(bad))


def _build_cqe_fixture() -> GoldenFixture:
    """Build 16-byte CQE fixture from Section 4.3 offsets."""
    status = encode_cqe_status(sct=0x1, sc=0x04, phase=1, more=0, dnr=1)
    raw = (
        (0xDEADBEEFCAFEBABE).to_bytes(8, "little")
        + (17).to_bytes(2, "little")
        + (2).to_bytes(2, "little")
        + (0x0042).to_bytes(2, "little")
        + status.to_bytes(2, "little")
    )
    assert len(raw) == 16
    return GoldenFixture("uncp_cqe", raw, UNCP_CQE_LAYOUT.field_offsets())


def _build_sgl_fixture() -> GoldenFixture:
    """Build 16-byte SGL descriptor fixture from Section 4.4 offsets."""
    raw = (
        (0x0000000412345000).to_bytes(8, "little")
        + (4096).to_bytes(4, "little")
        + b"\x00\x00\x00"
        + bytes([0x08])
    )
    bad = bytearray(raw)
    bad[12] = 0x01
    assert len(raw) == 16
    return GoldenFixture("uncp_sgl_desc", raw, UNCP_SGL_DESC_LAYOUT.field_offsets(), bytes(bad))


def _build_identify_fixture() -> GoldenFixture:
    """Build 4096-byte IDENTIFY descriptor fixture from Section 5 offsets."""
    buf = bytearray(4096)
    buf[0x0000:0x0002] = (0x1D0F).to_bytes(2, "little")
    buf[0x0002:0x0004] = (0x0200).to_bytes(2, "little")
    buf[0x0004:0x0008] = (0x00010002).to_bytes(4, "little")
    buf[0x0008:0x000C] = SPEC_VERSION_0_3.to_bytes(4, "little")
    buf[0x000C:0x0010] = (0x0000002F).to_bytes(4, "little")
    buf[0x0010:0x0014] = (8 * 1024 * 1024).to_bytes(4, "little")
    buf[0x0014:0x001A] = bytes([5, 16, 5, 16, 5, 16])
    buf[0x001A:0x001C] = (16).to_bytes(2, "little")
    buf[0x001C:0x0020] = (4096).to_bytes(4, "little")
    name = b"UNCP-REF-BRIDGE"
    buf[0x0020 : 0x0020 + len(name)] = name

    buf[0x0100:0x0102] = (0xCAFE).to_bytes(2, "little")
    buf[0x0102:0x0104] = (0x0001).to_bytes(2, "little")
    npu_name = b"GENERIC-NPU-V1"
    buf[0x0128 : 0x0128 + len(npu_name)] = npu_name

    buf[0x0200:0x0208] = (512 * 1024**3).to_bytes(8, "little")
    buf[0x0208:0x0210] = (512 * 1024**3).to_bytes(8, "little")
    buf[0x0210:0x0214] = (1).to_bytes(4, "little")
    buf[0x0214:0x0218] = (12).to_bytes(4, "little")
    buf[0x0218:0x021C] = (768).to_bytes(4, "little")
    buf[0x0228:0x022C] = (4096).to_bytes(4, "little")

    buf[0x0300:0x0308] = (0x3FFF).to_bytes(8, "little")
    buf[0x0308:0x0310] = (0x1).to_bytes(8, "little")
    buf[0x0310:0x0318] = (0xFFF).to_bytes(8, "little")
    buf[0x0324:0x0328] = (4).to_bytes(4, "little")

    buf[0x0400:0x0404] = (350000).to_bytes(4, "little")
    buf[0x0410:0x0418] = bytes([85, 95, 80, 90, 100, 110, 2, 4])

    raw = bytes(buf)
    assert len(raw) == 4096
    return GoldenFixture("uncp_identify", raw, UNCP_IDENTIFY_LAYOUT.field_offsets())


def _build_graph_hdr_fixture() -> GoldenFixture:
    """Build 32-byte graph header fixture from Section 7.1 offsets."""
    raw = (
        GRAPH_MAGIC.to_bytes(4, "little")
        + (0x0002).to_bytes(2, "little")
        + (0x0001).to_bytes(2, "little")
        + (3).to_bytes(4, "little")
        + (1).to_bytes(4, "little")
        + (32 + 3 * 64 + 56).to_bytes(4, "little")
        + (0x12345678).to_bytes(4, "little")
        + (0).to_bytes(8, "little")
    )
    bad = bytearray(raw)
    bad[6] = 0x03
    assert len(raw) == 32
    return GoldenFixture("uncp_graph_hdr", raw, UNCP_GRAPH_HDR_LAYOUT.field_offsets(), bytes(bad))


def _build_tensor_desc_fixture() -> GoldenFixture:
    """Build 64-byte tensor descriptor fixture from Section 7.1 offsets."""
    raw = (
        (0).to_bytes(4, "little")
        + bytes([DTYPE_FP32, 2, 2, 0x03])
        + (1).to_bytes(8, "little")
        + (4096).to_bytes(8, "little")
        + (16384).to_bytes(8, "little")
        + (64).to_bytes(4, "little")
        + (64).to_bytes(4, "little")
        + (0).to_bytes(8, "little")
        + (256).to_bytes(4, "little")
        + (4).to_bytes(4, "little")
        + (0).to_bytes(8, "little")
    )
    assert len(raw) == 64
    return GoldenFixture("uncp_tensor_desc", raw, UNCP_TENSOR_DESC_LAYOUT.field_offsets())


def _build_graph_node_fixture() -> GoldenFixture:
    """Build 56-byte graph node fixture for OP_GEMM from Section 7.1 offsets."""
    raw = (
        bytes([OP_GEMM, 0])
        + (2).to_bytes(2, "little")
        + (1).to_bytes(2, "little")
        + (0).to_bytes(2, "little")
        + (0).to_bytes(4, "little")
        + (1).to_bytes(4, "little")
        + (0).to_bytes(8, "little")
        + (2).to_bytes(4, "little")
        + (0).to_bytes(4, "little")
        + (64).to_bytes(4, "little")
        + (64).to_bytes(4, "little")
        + (64).to_bytes(4, "little")
        + (0).to_bytes(4, "little")
        + (0x3F800000).to_bytes(4, "little")
        + (0x02).to_bytes(4, "little")
    )
    assert len(raw) == 56
    return GoldenFixture("uncp_graph_node", raw, UNCP_GRAPH_NODE_LAYOUT.field_offsets())


def _build_exec_args_hdr_fixture() -> GoldenFixture:
    """Build 32-byte graph exec args header fixture from Section 7.2 offsets."""
    raw = (
        (128).to_bytes(4, "little")
        + (2).to_bytes(4, "little")
        + (1).to_bytes(4, "little")
        + (3).to_bytes(4, "little")
        + (0x99).to_bytes(8, "little")
        + (128).to_bytes(4, "little")
        + (0).to_bytes(4, "little")
    )
    assert len(raw) == 32
    return GoldenFixture("uncp_graph_exec_args_hdr", raw, UNCP_GRAPH_EXEC_ARGS_HDR_LAYOUT.field_offsets())


def _build_binding_entry_fixture() -> GoldenFixture:
    """Build 24-byte binding entry fixture from Section 7.2 offsets."""
    raw = (
        (2).to_bytes(4, "little")
        + (0).to_bytes(4, "little")
        + (0x44).to_bytes(8, "little")
        + (8192).to_bytes(8, "little")
    )
    assert len(raw) == 24
    return GoldenFixture("uncp_binding_entry", raw, UNCP_BINDING_ENTRY_LAYOUT.field_offsets())


def _build_kv_hdr_fixture() -> GoldenFixture:
    """Build 32-byte KV page-table header fixture from Section 7.3 offsets."""
    raw = (
        KV_TABLE_MAGIC.to_bytes(4, "little")
        + (0x0002).to_bytes(2, "little")
        + (16).to_bytes(2, "little")
        + (2).to_bytes(4, "little")
        + (64).to_bytes(4, "little")
        + (0x10).to_bytes(8, "little")
        + (0x11).to_bytes(8, "little")
    )
    assert len(raw) == 32
    return GoldenFixture("uncp_kv_page_table_hdr", raw, UNCP_KV_PAGE_TABLE_HDR_LAYOUT.field_offsets())


def _build_kv_seq_fixture() -> GoldenFixture:
    """Build 16-byte KV sequence descriptor fixture from Section 7.3 offsets."""
    raw = (
        (129).to_bytes(4, "little")
        + (9).to_bytes(4, "little")
        + (0).to_bytes(4, "little")
        + (1).to_bytes(4, "little")
    )
    bad = bytearray(raw)
    bad[15] = 0x80
    assert len(raw) == 16
    return GoldenFixture("uncp_kv_seq_desc", raw, UNCP_KV_SEQ_DESC_LAYOUT.field_offsets(), bytes(bad))


def _build_op_cap_desc_fixture() -> GoldenFixture:
    """Build 256-byte uncp_op_cap_desc fixture from Section 6.1.1 offsets."""
    raw = (
        OP_CAP_MAGIC.to_bytes(4, "little")
        + (0x0002).to_bytes(2, "little")
        + (256).to_bytes(2, "little")
        + bytes([OP_GEMM, 2, 4, 0x0F])
        + (16).to_bytes(4, "little")
        + (4).to_bytes(4, "little")
        + (0x0F).to_bytes(4, "little")
        + (0).to_bytes(16, "little")
        + (0).to_bytes(4, "little")
        + (0x06).to_bytes(4, "little")
        + (0x0007).to_bytes(8, "little")
        + (0x001F).to_bytes(8, "little")
        + (0x0FC7).to_bytes(8, "little")
        + (0x0001).to_bytes(8, "little")
        + (0x000F).to_bytes(8, "little")
        + b"\x00" * 168
    )
    bad = bytearray(raw)
    bad[88] = 0x01
    assert len(raw) == 256
    return GoldenFixture("uncp_op_cap_desc", raw, UNCP_OP_CAP_DESC_LAYOUT.field_offsets(), bytes(bad))


def _build_seq_exec_desc_fixture() -> GoldenFixture:
    """Build 16-byte uncp_seq_exec_desc fixture from Section 7.2 offsets."""
    raw = (
        (17).to_bytes(4, "little")
        + (1).to_bytes(4, "little")
        + (18).to_bytes(4, "little")
        + (0).to_bytes(4, "little")
    )
    bad = bytearray(raw)
    bad[12] = 0x01
    assert len(raw) == 16
    return GoldenFixture("uncp_seq_exec_desc", raw, UNCP_SEQ_EXEC_DESC_LAYOUT.field_offsets(), bytes(bad))


def _build_rope_scale_params_fixture() -> GoldenFixture:
    """Build 32-byte uncp_rope_scale_params fixture from UNCP v0.3 Section 6.3.4 offsets."""
    raw = struct.pack(
        "<IBBHfffIfI",
        ROPE_SCALE_MAGIC,
        ROPE_SCALE_YARN,
        0,
        0,
        40.0,
        1.0,
        32.0,
        4096,
        1.3688879,
        0,
    )
    bad = bytearray(raw)
    bad[5] = 0x01
    assert len(raw) == 32
    return GoldenFixture(
        "uncp_rope_scale_params",
        raw,
        UNCP_ROPE_SCALE_PARAMS_LAYOUT.field_offsets(),
        bytes(bad),
    )


def build_all_golden_fixtures() -> dict[str, GoldenFixture]:
    """Return independently constructed golden binary fixtures for all 15 UNCP v0.3 structs."""
    fixtures = [
        _build_vsec_fixture(),
        _build_sqe_fixture(),
        _build_cqe_fixture(),
        _build_sgl_fixture(),
        _build_identify_fixture(),
        _build_graph_hdr_fixture(),
        _build_tensor_desc_fixture(),
        _build_graph_node_fixture(),
        _build_exec_args_hdr_fixture(),
        _build_binding_entry_fixture(),
        _build_kv_hdr_fixture(),
        _build_kv_seq_fixture(),
        _build_seq_exec_desc_fixture(),
        _build_op_cap_desc_fixture(),
        _build_rope_scale_params_fixture(),
    ]
    result = {f.struct_name: f for f in fixtures}
    assert set(result.keys()) == set(STRUCT_SPECS.keys())
    return result

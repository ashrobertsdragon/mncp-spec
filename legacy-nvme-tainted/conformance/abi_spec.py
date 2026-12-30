"""Normative UNCP v0.3 binary ABI layout, constants, reserved-bit checks, and C11 GCC cross-check."""

from __future__ import annotations

import re
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VSEC_MAGIC = 0x50434E55
SPEC_VERSION_0_2 = 0x00000200
SPEC_VERSION_0_3 = 0x00000300
GRAPH_MAGIC = 0x47504355
KV_TABLE_MAGIC = 0x50564B55
OP_CAP_MAGIC = 0x43504355
ROPE_SCALE_MAGIC = 0x52504355

ROPE_FLAG_NEOX = 1 << 0
ROPE_FLAG_POS_IDS = 1 << 1
ROPE_FLAG_EXEC_SEQ_POS = 1 << 2
ROPE_FLAG_SCALED = 1 << 3
ROPE_FLAG_RSVD_MASK = 0xF0

ROPE_SCALE_NONE = 0
ROPE_SCALE_LINEAR = 1
ROPE_SCALE_NTK = 2
ROPE_SCALE_LLAMA3 = 3
ROPE_SCALE_YARN = 4
ROPE_SCALE_FREQ_FACTORS = 5

ROPE_CAP_SCALE_LINEAR = 1 << 3
ROPE_CAP_SCALE_NTK = 1 << 4
ROPE_CAP_SCALE_LLAMA3 = 1 << 5
ROPE_CAP_SCALE_YARN = 1 << 6
ROPE_CAP_SCALE_FREQ_FACTORS = 1 << 7

BAR0_OFFSETS: dict[str, int] = {
    "CAP": 0x0000,
    "VS": 0x0008,
    "INTMS": 0x000C,
    "INTMC": 0x0010,
    "CC": 0x0014,
    "RSVD0": 0x0018,
    "CSTS": 0x001C,
    "NSSR": 0x0020,
    "AQA": 0x0024,
    "ASQ": 0x0028,
    "ACQ": 0x0030,
    "LINK_STAT": 0x0038,
    "NPU_STAT": 0x0040,
    "THERM": 0x0044,
    "PWR_NOW": 0x0048,
    "PWR_CAP": 0x004C,
    "THROT_STAT": 0x0050,
    "FAULT_CODE": 0x0054,
    "DEV_GEN": 0x0058,
    "DOORBELL_BASE": 0x1000,
}

OP_ADMIN_IDENTIFY = 0x00
OP_ADMIN_CREATE_CQ = 0x01
OP_ADMIN_DELETE_CQ = 0x02
OP_ADMIN_CREATE_SQ = 0x03
OP_ADMIN_DELETE_SQ = 0x04
OP_ADMIN_CREATE_CTX = 0x05
OP_ADMIN_DESTROY_CTX = 0x06
OP_ADMIN_ASYNC_EVENT_REQ = 0x07
OP_ADMIN_PROFILE_LOAD = 0x08
OP_ADMIN_SET_POWER_LIMIT = 0x09
OP_ADMIN_GET_LOG_PAGE = 0x0A
OP_ADMIN_ABORT = 0x0B
OP_ADMIN_QUERY_OP_SUPPORT = 0x0C
OP_ADMIN_QUERY_OP_CAPS = 0x0D

OP_MEM_ALLOC = 0x10
OP_MEM_FREE = 0x11
OP_DMA_H2D = 0x12
OP_DMA_D2H = 0x13
OP_MEM_COPY_D2D = 0x14
OP_MEM_FILL = 0x15

OP_GEMM = 0x20
OP_GEMV = 0x21
OP_RMS_NORM = 0x22
OP_LAYER_NORM = 0x23
OP_ROPE = 0x24
OP_SDPA = 0x25
OP_ACT = 0x26
OP_SOFTMAX = 0x27
OP_EMBED_LOOKUP = 0x28
OP_ELEMWISE = 0x29
OP_MOE_ROUTE = 0x2A
OP_QUANT_CAST = 0x2B
OP_MOE_GROUPED_GEMM = 0x2C
OP_MOE_COMBINE = 0x2D
OP_TENSOR_CONCAT = 0x2E

OP_GRAPH_COMPILE = 0x30
OP_GRAPH_EXEC = 0x31
OP_GRAPH_DESTROY = 0x32
OP_FENCE = 0x33
OP_NOP = 0x34

STATUS_SUCCESS = (0x0, 0x00)
STATUS_INVALID_OPCODE = (0x0, 0x01)
STATUS_INVALID_FIELD = (0x0, 0x02)
STATUS_DATA_XFER_ERR = (0x0, 0x04)
STATUS_ABORTED = (0x0, 0x07)
STATUS_UNSUPPORTED_OP = (0x1, 0x01)
STATUS_OUT_OF_MEMORY = (0x1, 0x02)
STATUS_HANDLE_BUSY = (0x1, 0x03)
STATUS_BOUNDS_VIOLATION = (0x1, 0x04)
STATUS_INVALID_CTX = (0x1, 0x05)
STATUS_CRC_MISMATCH = (0x1, 0x06)
STATUS_GRAPH_INVALID = (0x1, 0x07)
STATUS_INVALID_HANDLE = (0x1, 0x08)
STATUS_SGL_INVALID = (0x1, 0x09)
STATUS_NPU_FAULT = (0x2, 0x01)
STATUS_AUX_PWR_FAULT = (0x2, 0x02)

DTYPE_FP32 = 0
DTYPE_BF16 = 1
DTYPE_FP16 = 2
DTYPE_FP8_E4M3 = 3
DTYPE_FP8_E5M2 = 4
DTYPE_INT8 = 5
DTYPE_INT4 = 6
DTYPE_MXFP4 = 7
DTYPE_GGUF_Q4_K = 8
DTYPE_GGUF_Q8_0 = 9
DTYPE_GGUF_Q6_K = 10
DTYPE_GGUF_Q5_K = 11
DTYPE_INT32 = 12
DTYPE_UINT32 = 13

NSSR_TRIGGER = 0x50434E55

SGL_TYPE_DATA_BLOCK = 0x0
SGL_TYPE_BIT_BUCKET = 0x1
SGL_TYPE_SEGMENT = 0x2
SGL_TYPE_LAST_SEGMENT = 0x3
SGL_LAST_DESC = 1 << 3
SGL_TYPE_SHIFT = 4
SGL_SUBTYPE_MASK = 0x07

SQE_FLAG_FENCE = 1 << 0
SQE_FLAG_SGL_IN_PARAM = 1 << 1
SQE_FLAG_SGL_PARAM = SQE_FLAG_SGL_IN_PARAM
SQE_FLAG_SRC_SGL = 1 << 2
SQE_FLAG_DST_SGL = 1 << 3
SQE_PRIO_SHIFT = 4
SQE_PRIO_MASK = 0x30
SQE_FLAG_RSVD_MASK = 0xC0

TENSOR_ROLE_WEIGHT = 0
TENSOR_ROLE_ACT = 1
TENSOR_ROLE_INPUT = 2
TENSOR_ROLE_OUTPUT = 3
TENSOR_ROLE_KV_CACHE = 4
TENSOR_ROLE_SCRATCH = 5

TENSOR_FLAG_DYN_BIND = 1 << 0
TENSOR_FLAG_DYN_DIM_MASK = 0x1E

BRIDGE_CAP_DISCRETE_BRIDGE = 1 << 0
BRIDGE_CAP_SOCKETED_COMPUTE = 1 << 1
BRIDGE_CAP_PROFILE_LOAD_SUPPORTED = 1 << 2
BRIDGE_CAP_INTERNAL_FABRIC_PCIE = 1 << 3
BRIDGE_CAP_SRAM_PINNING_SUPPORTED = 1 << 4
BRIDGE_CAP_EXTERNAL_HOST_XPORT = 1 << 5
BRIDGE_CAP_FTZ_SUBNORMALS = 1 << 6

MEM_TYPE_UNKNOWN = 0
MEM_TYPE_DDR5_RDIMM = 1
MEM_TYPE_MRDIMM = 2
MEM_TYPE_SOCAMM2_LP5X = 3
MEM_TYPE_LPDDR5X_SOLDERED = 4
MEM_TYPE_DDR5_UDIMM_CUDIMM = 5
MEM_TYPE_HBM3_HBM3E = 6
MEM_TYPE_HBM4 = 7
MEM_TYPE_GDDR6_GDDR7 = 8
MEM_TYPE_UNIFIED_SHARED = 9
MEM_TYPE_SRAM_ONLY = 10
MEM_TYPE_VENDOR_DEFINED = 0xFFFF

COOLING_UNKNOWN = 0
COOLING_AIR_OPEN = 1
COOLING_AIR_DUCTED = 2
COOLING_AIO_ONLY = 3
COOLING_AIO_DUCTED = 4
COOLING_PASSIVE = 5
COOLING_DIRECT_LIQUID = 6
COOLING_IMMERSION = 7

AER_EVENT_THERMAL_THROTTLE = 1
AER_EVENT_ECC_UE = 2
AER_EVENT_AUX_PWR_FAULT = 3
AER_EVENT_NPU_FAULT = 4
AER_EVENT_LINK_DEGRADED = 5
AER_EVENT_PROFILE_CHANGED = 6

AER_SEV_INFO = 0
AER_SEV_WARN = 1
AER_SEV_CRITICAL = 2

LOG_PAGE_ERROR = 1
LOG_PAGE_THERMAL_PWR = 2


@dataclass(frozen=True)
class FieldLayout:
    """Single field offset, byte width, and struct format character."""

    name: str
    offset: int
    size: int
    fmt: str


@dataclass(frozen=True)
class StructLayout:
    """Complete normative binary layout of a UNCP wire structure."""

    name: str
    size: int
    fields: tuple[FieldLayout, ...]

    @property
    def packer(self) -> struct.Struct:
        """Return little-endian struct.Struct matching the exact normative layout."""
        return struct.Struct("<" + "".join(f.fmt for f in self.fields))

    def field_offsets(self) -> dict[str, int]:
        """Return mapping of field name to byte offset."""
        return {f.name: f.offset for f in self.fields}


def _build_layout(name: str, expected_size: int, specs: list[tuple[str, int, str]]) -> StructLayout:
    """Construct StructLayout while verifying natural alignment and zero hidden padding."""
    fields: list[FieldLayout] = []
    offset = 0
    for fname, sz, fmt in specs:
        fields.append(FieldLayout(name=fname, offset=offset, size=sz, fmt=fmt))
        offset += sz
    if offset != expected_size:
        raise ValueError(f"{name}: computed size {offset} != expected {expected_size}")
    packer = struct.Struct("<" + "".join(f.fmt for f in fields))
    if packer.size != expected_size:
        raise ValueError(f"{name}: packer size {packer.size} != expected {expected_size}")
    return StructLayout(name=name, size=expected_size, fields=tuple(fields))


UNCP_VSEC_LAYOUT = _build_layout(
    "uncp_vsec",
    24,
    [
        ("pcie_ext_cap_id", 2, "H"),
        ("cap_ver_next", 2, "H"),
        ("vsec_hdr", 4, "I"),
        ("magic", 4, "I"),
        ("spec_version", 4, "I"),
        ("bar_map", 4, "I"),
        ("transport_caps", 4, "I"),
    ],
)

UNCP_SQE_LAYOUT = _build_layout(
    "uncp_sqe",
    64,
    [
        ("opcode", 1, "B"),
        ("flags", 1, "B"),
        ("cid", 2, "H"),
        ("ctx_id", 4, "I"),
        ("dst_handle", 8, "Q"),
        ("src_handle", 8, "Q"),
        ("param_addr", 8, "Q"),
        ("length", 8, "Q"),
        ("cdw10", 4, "I"),
        ("cdw11", 4, "I"),
        ("cdw12", 4, "I"),
        ("cdw13", 4, "I"),
        ("cdw14", 4, "I"),
        ("cdw15", 4, "I"),
    ],
)

UNCP_CQE_LAYOUT = _build_layout(
    "uncp_cqe",
    16,
    [
        ("result", 8, "Q"),
        ("sq_head", 2, "H"),
        ("sq_id", 2, "H"),
        ("cid", 2, "H"),
        ("status", 2, "H"),
    ],
)

UNCP_SGL_DESC_LAYOUT = _build_layout(
    "uncp_sgl_desc",
    16,
    [
        ("addr", 8, "Q"),
        ("length", 4, "I"),
        ("reserved", 3, "3s"),
        ("type_sub", 1, "B"),
    ],
)

UNCP_IDENTIFY_LAYOUT = _build_layout(
    "uncp_identify",
    4096,
    [
        ("bridge_vid", 2, "H"),
        ("bridge_did", 2, "H"),
        ("bridge_fw_rev", 4, "I"),
        ("spec_version", 4, "I"),
        ("bridge_caps", 4, "I"),
        ("bridge_sram_bytes", 4, "I"),
        ("max_host_link_gen", 1, "B"),
        ("max_host_link_width", 1, "B"),
        ("cur_host_link_gen", 1, "B"),
        ("cur_host_link_width", 1, "B"),
        ("internal_link_gen", 1, "B"),
        ("internal_link_width", 1, "B"),
        ("max_io_queues", 2, "H"),
        ("max_queue_entries", 4, "I"),
        ("bridge_name", 64, "64s"),
        ("rsvd_bridge", 160, "160s"),
        ("npu_vid", 2, "H"),
        ("npu_did", 2, "H"),
        ("npu_rev", 4, "I"),
        ("active_profile_id", 4, "I"),
        ("active_profile_ver", 4, "I"),
        ("npu_sram_bytes", 4, "I"),
        ("npu_peak_tops_fp8", 4, "I"),
        ("npu_peak_tops_int4", 4, "I"),
        ("npu_vector_gops", 4, "I"),
        ("rsvd_npu0", 4, "I"),
        ("npu_name", 64, "64s"),
        ("rsvd_npu1", 156, "156s"),
        ("mem_total_bytes", 8, "Q"),
        ("mem_avail_bytes", 8, "Q"),
        ("mem_type", 4, "I"),
        ("mem_channels", 4, "I"),
        ("mem_bus_width_bits", 4, "I"),
        ("mem_ecc_flags", 4, "I"),
        ("mem_peak_bw_mbs", 4, "I"),
        ("mem_sustained_bw_mbs", 4, "I"),
        ("mem_min_alloc_align", 4, "I"),
        ("mem_max_handles", 4, "I"),
        ("rsvd_mem", 208, "208s"),
        ("dtype_mask", 8, "Q"),
        ("op_profile_mask", 8, "Q"),
        ("llm_v1_op_mask", 8, "Q"),
        ("max_graph_nodes", 4, "I"),
        ("max_graph_tensors", 4, "I"),
        ("max_compiled_graphs", 4, "I"),
        ("max_tensor_rank", 4, "I"),
        ("max_ctx_count", 4, "I"),
        ("rsvd_comp0", 4, "I"),
        ("rsvd_comp1", 208, "208s"),
        ("nominal_tdp_mw", 4, "I"),
        ("max_tdp_mw", 4, "I"),
        ("min_tdp_mw", 4, "I"),
        ("pwr_caps_flags", 4, "I"),
        ("npu_throttle_c", 1, "B"),
        ("npu_crit_c", 1, "B"),
        ("mem_throttle_c", 1, "B"),
        ("mem_crit_c", 1, "B"),
        ("vrm_throttle_c", 1, "B"),
        ("vrm_crit_c", 1, "B"),
        ("fan_count", 1, "B"),
        ("cooling_type", 1, "B"),
        ("rsvd_therm", 232, "232s"),
        ("rsvd_tail", 2816, "2816s"),
    ],
)

UNCP_GRAPH_HDR_LAYOUT = _build_layout(
    "uncp_graph_hdr",
    32,
    [
        ("magic", 4, "I"),
        ("version", 2, "H"),
        ("flags", 2, "H"),
        ("num_tensors", 4, "I"),
        ("num_nodes", 4, "I"),
        ("total_bytes", 4, "I"),
        ("crc32c", 4, "I"),
        ("reserved", 8, "Q"),
    ],
)

UNCP_TENSOR_DESC_LAYOUT = _build_layout(
    "uncp_tensor_desc",
    64,
    [
        ("tensor_id", 4, "I"),
        ("dtype", 1, "B"),
        ("rank", 1, "B"),
        ("role", 1, "B"),
        ("flags", 1, "B"),
        ("buf_handle", 8, "Q"),
        ("byte_offset", 8, "Q"),
        ("byte_size", 8, "Q"),
        ("dims", 16, "4I"),
        ("strides", 16, "4I"),
    ],
)

UNCP_GRAPH_NODE_LAYOUT = _build_layout(
    "uncp_graph_node",
    56,
    [
        ("opcode", 1, "B"),
        ("flags", 1, "B"),
        ("num_inputs", 2, "H"),
        ("num_outputs", 2, "H"),
        ("reserved", 2, "H"),
        ("inputs", 16, "4I"),
        ("outputs", 8, "2I"),
        ("op_params", 24, "6I"),
    ],
)

UNCP_GRAPH_EXEC_ARGS_HDR_LAYOUT = _build_layout(
    "uncp_graph_exec_args_hdr",
    32,
    [
        ("seq_pos", 4, "I"),
        ("batch_size", 4, "I"),
        ("seq_len", 4, "I"),
        ("num_bindings", 4, "I"),
        ("kv_page_table_handle", 8, "Q"),
        ("kv_page_table_bytes", 4, "I"),
        ("flags", 4, "I"),
    ],
)

UNCP_BINDING_ENTRY_LAYOUT = _build_layout(
    "uncp_binding_entry",
    24,
    [
        ("tensor_id", 4, "I"),
        ("reserved", 4, "I"),
        ("buf_handle", 8, "Q"),
        ("byte_offset", 8, "Q"),
    ],
)

UNCP_KV_PAGE_TABLE_HDR_LAYOUT = _build_layout(
    "uncp_kv_page_table_hdr",
    32,
    [
        ("magic", 4, "I"),
        ("version", 2, "H"),
        ("block_tokens", 2, "H"),
        ("num_seqs", 4, "I"),
        ("max_blocks_per_seq", 4, "I"),
        ("k_pool_handle", 8, "Q"),
        ("v_pool_handle", 8, "Q"),
    ],
)

UNCP_KV_SEQ_DESC_LAYOUT = _build_layout(
    "uncp_kv_seq_desc",
    16,
    [
        ("seq_kv_len", 4, "I"),
        ("num_blocks", 4, "I"),
        ("block_table_offset", 4, "I"),
        ("flags", 4, "I"),
    ],
)

UNCP_SEQ_EXEC_DESC_LAYOUT = _build_layout(
    "uncp_seq_exec_desc",
    16,
    [
        ("seq_pos", 4, "I"),
        ("q_len", 4, "I"),
        ("kv_len", 4, "I"),
        ("flags", 4, "I"),
    ],
)

UNCP_OP_CAP_DESC_LAYOUT = _build_layout(
    "uncp_op_cap_desc",
    256,
    [
        ("magic", 4, "I"),
        ("struct_ver", 2, "H"),
        ("desc_bytes", 2, "H"),
        ("opcode", 1, "B"),
        ("supported", 1, "B"),
        ("max_rank", 1, "B"),
        ("layout_flags", 1, "B"),
        ("min_buf_align_bytes", 4, "I"),
        ("min_stride_align", 4, "I"),
        ("dynamic_cap_flags", 4, "I"),
        ("max_dims", 16, "4I"),
        ("max_batch_size", 4, "I"),
        ("quant_block_mask", 4, "I"),
        ("src_dtype_mask", 8, "Q"),
        ("dst_dtype_mask", 8, "Q"),
        ("wt_dtype_mask", 8, "Q"),
        ("accum_dtype_mask", 8, "Q"),
        ("op_feature_flags", 8, "Q"),
        ("reserved", 168, "168s"),
    ],
)

UNCP_ROPE_SCALE_PARAMS_LAYOUT = _build_layout(
    "uncp_rope_scale_params",
    32,
    [
        ("magic", 4, "I"),
        ("scaling_type", 1, "B"),
        ("flags", 1, "B"),
        ("reserved0", 2, "H"),
        ("factor", 4, "f"),
        ("low_freq_factor", 4, "f"),
        ("high_freq_factor", 4, "f"),
        ("orig_ctx_len", 4, "I"),
        ("attn_factor", 4, "f"),
        ("reserved1", 4, "I"),
    ],
)

STRUCT_SPECS: dict[str, StructLayout] = {
    layout.name: layout
    for layout in (
        UNCP_VSEC_LAYOUT,
        UNCP_SQE_LAYOUT,
        UNCP_CQE_LAYOUT,
        UNCP_SGL_DESC_LAYOUT,
        UNCP_IDENTIFY_LAYOUT,
        UNCP_GRAPH_HDR_LAYOUT,
        UNCP_TENSOR_DESC_LAYOUT,
        UNCP_GRAPH_NODE_LAYOUT,
        UNCP_GRAPH_EXEC_ARGS_HDR_LAYOUT,
        UNCP_BINDING_ENTRY_LAYOUT,
        UNCP_KV_PAGE_TABLE_HDR_LAYOUT,
        UNCP_KV_SEQ_DESC_LAYOUT,
        UNCP_SEQ_EXEC_DESC_LAYOUT,
        UNCP_OP_CAP_DESC_LAYOUT,
        UNCP_ROPE_SCALE_PARAMS_LAYOUT,
    )
}


def encode_cqe_status(sct: int, sc: int, phase: int, more: int = 0, dnr: int = 0) -> int:
    """Encode 16-bit CQE status word from SCT, SC, phase, more, and DNR bits."""
    return (
        (phase & 0x1)
        | ((sc & 0xFF) << 1)
        | ((sct & 0x7) << 9)
        | ((more & 0x1) << 14)
        | ((dnr & 0x1) << 15)
    )


def decode_cqe_status(status: int) -> dict[str, int]:
    """Decode 16-bit CQE status word into phase, sc, sct, reserved, more, and dnr."""
    return {
        "phase": status & 0x1,
        "sc": (status >> 1) & 0xFF,
        "sct": (status >> 9) & 0x7,
        "reserved": (status >> 12) & 0x3,
        "more": (status >> 14) & 0x1,
        "dnr": (status >> 15) & 0x1,
    }


def validate_sqe_reserved(sqe_bytes: bytes) -> bool:
    """Return True iff SQE flags reserved bits [7:6] are zero."""
    if len(sqe_bytes) != 64:
        return False
    flags = sqe_bytes[1]
    return (flags & 0xC0) == 0


def validate_sgl_reserved(sgl_bytes: bytes) -> bool:
    """Return True iff SGL descriptor reserved bytes and subtype bits [2:0] are zero."""
    if len(sgl_bytes) != 16:
        return False
    return sgl_bytes[12:15] == b"\x00\x00\x00" and (sgl_bytes[15] & 0x07) == 0


def validate_graph_hdr_reserved(hdr_bytes: bytes) -> bool:
    """Return True iff graph header reserved u64 and flags[15:1] are zero."""
    if len(hdr_bytes) != 32:
        return False
    _, _, flags, _, _, _, _, reserved = UNCP_GRAPH_HDR_LAYOUT.packer.unpack(hdr_bytes)
    return (flags & 0xFFFE) == 0 and reserved == 0


def validate_kv_seq_reserved(seq_bytes: bytes) -> bool:
    """Return True iff KV sequence descriptor flags[31:1] are zero."""
    if len(seq_bytes) != 16:
        return False
    _, _, _, flags = UNCP_KV_SEQ_DESC_LAYOUT.packer.unpack(seq_bytes)
    return (flags & 0xFFFFFFFE) == 0


def validate_op_cap_desc_reserved(cap_bytes: bytes) -> bool:
    """Return True iff uncp_op_cap_desc trailing reserved[21] u64 array is all zero."""
    if len(cap_bytes) != 256:
        return False
    return cap_bytes[88:256] == b"\x00" * 168


def validate_seq_exec_desc_reserved(seq_bytes: bytes) -> bool:
    """Return True iff uncp_seq_exec_desc flags field is zero."""
    if len(seq_bytes) != 16:
        return False
    _, _, _, flags = UNCP_SEQ_EXEC_DESC_LAYOUT.packer.unpack(seq_bytes)
    return flags == 0


def validate_rope_scale_params_reserved(raw_bytes: bytes) -> bool:
    """Return True iff uncp_rope_scale_params magic matches and flags/reserved fields are zero."""
    if len(raw_bytes) != 32:
        return False
    magic, scaling_type, flags, reserved0, _, _, _, _, _, reserved1 = (
        UNCP_ROPE_SCALE_PARAMS_LAYOUT.packer.unpack(raw_bytes)
    )
    return (
        magic == ROPE_SCALE_MAGIC
        and scaling_type <= ROPE_SCALE_FREQ_FACTORS
        and flags == 0
        and reserved0 == 0
        and reserved1 == 0
    )


def extract_c11_structs_from_spec(spec_path: Path | None = None) -> str:
    """Extract all normative C struct blocks and _Static_asserts from uncp-v0.3.md."""
    if spec_path is None:
        spec_path = Path(__file__).resolve().parent.parent / "uncp-v0.3.md"
    txt = spec_path.read_text(encoding="utf-8")
    blocks = re.findall(r"```c\n(.*?)```", txt, re.S)
    if not blocks:
        raise ValueError(f"No C blocks found in {spec_path}")
    return "\n\n".join(blocks)


def verify_c11_abi_with_gcc(spec_path: Path | None = None) -> dict[str, Any]:
    """Compile extracted C11 structs with gcc -std=c11 and assert exact sizeof/offsetof match."""
    c_defs = extract_c11_structs_from_spec(spec_path)
    lines = [
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdio.h>",
        "",
        c_defs,
        "",
        "int main(void) {",
    ]
    for sname, layout in STRUCT_SPECS.items():
        lines.append(f'    printf("SIZE {sname} %zu\\n", sizeof(struct {sname}));')
        for field in layout.fields:
            lines.append(
                f'    printf("OFF {sname}.{field.name} %zu\\n", offsetof(struct {sname}, {field.name}));'
            )
    lines.append("    return 0;")
    lines.append("}")
    src = "\n".join(lines)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        c_file = tmp_path / "abi_probe.c"
        bin_file = tmp_path / "abi_probe"
        c_file.write_text(src, encoding="utf-8")
        subprocess.run(
            ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", str(c_file), "-o", str(bin_file)],
            check=True,
            capture_output=True,
            text=True,
        )
        proc = subprocess.run([str(bin_file)], check=True, capture_output=True, text=True)

    sizes: dict[str, int] = {}
    offsets: dict[str, int] = {}
    for line in proc.stdout.strip().splitlines():
        parts = line.split()
        if parts[0] == "SIZE":
            sizes[parts[1]] = int(parts[2])
        elif parts[0] == "OFF":
            offsets[parts[1]] = int(parts[2])

    for sname, layout in STRUCT_SPECS.items():
        if sizes.get(sname) != layout.size:
            raise AssertionError(f"C11 sizeof(struct {sname})={sizes.get(sname)} != {layout.size}")
        for field in layout.fields:
            key = f"{sname}.{field.name}"
            if offsets.get(key) != field.offset:
                raise AssertionError(f"C11 offsetof({key})={offsets.get(key)} != {field.offset}")

    return {"sizes": sizes, "offsets_checked": len(offsets)}

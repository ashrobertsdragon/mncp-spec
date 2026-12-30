"""Losslessly dequantize Q8_0 tensors in a GGUF v3 model to exact FP32."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slice_gguf_layers as sgl


def dequant_q8_0_bytes(raw_bytes: bytes) -> bytes:
    """Unpack packed Q8_0 blocks (FP16 scale + 32 int8 quants) to little-endian FP32."""
    if len(raw_bytes) % 34 != 0:
        raise ValueError(f"Q8_0 buffer length {len(raw_bytes)} is not a multiple of 34")
    nblk = len(raw_bytes) // 34
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((nblk, 34))
    scales = blocks[:, :2].copy().view(np.dtype("<f2")).astype(np.float32)
    quants = blocks[:, 2:].view(np.int8).astype(np.float32)
    out = (quants * scales).astype("<f4", copy=False)
    return out.tobytes()


def dequant_gguf_to_f32(src_path: Path, dst_path: Path) -> dict[str, Any]:
    """Write a GGUF v3 file with every Q8_0 tensor losslessly unpacked to FP32."""
    data = src_path.read_bytes()
    mv = memoryview(data)
    magic, version, n_tensors, n_kv = struct.unpack_from("<4sIQQ", mv, 0)
    if magic != b"GGUF" or version != 3:
        raise ValueError(f"Expected GGUF v3, got magic={magic!r} version={version}")

    offset = 24
    kv_raws: list[bytes] = []
    alignment = 32
    for _ in range(n_kv):
        start_key = offset
        key, offset = sgl.read_gguf_string(mv, offset)
        (vtype,) = struct.unpack_from("<I", mv, offset)
        val_start = offset + 4
        val_end = sgl.skip_gguf_value(mv, val_start, vtype)
        raw_entry = bytes(mv[start_key:val_end])
        if key == "general.alignment" and vtype == 4:
            (alignment,) = struct.unpack_from("<I", mv, val_start)
        if key == "general.file_type" and vtype == 4:
            key_bytes = key.encode("utf-8")
            raw_entry = (
                struct.pack("<Q", len(key_bytes))
                + key_bytes
                + struct.pack("<II", 4, 0)
            )
        kv_raws.append(raw_entry)
        offset = val_end

    tensors: list[tuple[str, tuple[int, ...], int, int, int]] = []
    for _ in range(n_tensors):
        name, offset = sgl.read_gguf_string(mv, offset)
        (ndims,) = struct.unpack_from("<I", mv, offset)
        offset += 4
        dims = struct.unpack_from(f"<{ndims}Q", mv, offset)
        offset += 8 * ndims
        ttype, t_rel_off = struct.unpack_from("<IQ", mv, offset)
        offset += 12
        nbytes = sgl.tensor_nbytes(dims, ttype)
        tensors.append((name, dims, ttype, t_rel_off, nbytes))

    data_base = sgl.align_up(offset, alignment)
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_raws)))
    for raw_entry in kv_raws:
        header.extend(raw_entry)

    payload_plan: list[tuple[int, int, int, int]] = []
    out_cursor = 0
    dequantized_count = 0
    for name, dims, ttype, src_rel_off, src_nbytes in tensors:
        out_cursor = sgl.align_up(out_cursor, alignment)
        if ttype == 8:
            out_ttype = 0
            out_nbytes = (src_nbytes // 34) * 32 * 4
            dequantized_count += 1
        elif ttype == 0:
            out_ttype = 0
            out_nbytes = src_nbytes
        else:
            raise ValueError(f"Unsupported tensor type {ttype} for {name}")
        name_bytes = name.encode("utf-8")
        header.extend(struct.pack("<Q", len(name_bytes)))
        header.extend(name_bytes)
        header.extend(struct.pack("<I", len(dims)))
        for d in dims:
            header.extend(struct.pack("<Q", d))
        header.extend(struct.pack("<IQ", out_ttype, out_cursor))
        payload_plan.append((ttype, data_base + src_rel_off, src_nbytes, out_cursor))
        out_cursor += out_nbytes

    pad_header = sgl.align_up(len(header), alignment) - len(header)
    header.extend(b"\x00" * pad_header)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with dst_path.open("wb") as out_f:
        out_f.write(header)
        digest.update(header)
        written = 0
        for orig_ttype, src_abs_off, src_nbytes, dst_rel_off in payload_plan:
            gap = dst_rel_off - written
            if gap > 0:
                zeros = b"\x00" * gap
                out_f.write(zeros)
                digest.update(zeros)
                written += gap
            raw_t = bytes(mv[src_abs_off : src_abs_off + src_nbytes])
            if orig_ttype == 8:
                raw_t = dequant_q8_0_bytes(raw_t)
            out_f.write(raw_t)
            digest.update(raw_t)
            written += len(raw_t)

    return {
        "src_path": str(src_path),
        "dst_path": str(dst_path),
        "n_tensors": len(tensors),
        "dequantized_q8_0_tensors": dequantized_count,
        "size_bytes": dst_path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def main() -> int:
    """CLI entrypoint for lossless Q8_0 -> FP32 GGUF conversion."""
    parser = argparse.ArgumentParser(description="Dequantize Q8_0 GGUF v3 model to exact FP32")
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    args = parser.parse_args()
    summary = dequant_gguf_to_f32(args.src, args.dst)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

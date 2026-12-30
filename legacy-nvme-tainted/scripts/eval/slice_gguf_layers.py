"""Slice a GGUF v3 Llama-family model down to its first N transformer layers."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
from typing import Any


GGUF_TYPE_SIZES: dict[int, int] = {
    0: 1,
    1: 1,
    2: 2,
    3: 2,
    4: 4,
    5: 4,
    6: 4,
    7: 1,
    10: 8,
    11: 8,
    12: 8,
}

GGML_TYPE_BLOCK_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4),
    1: (1, 2),
    8: (32, 34),
    30: (1, 2),
}


def align_up(value: int, alignment: int) -> int:
    """Align value upward to the next multiple of alignment."""
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def read_gguf_string(buf: memoryview, offset: int) -> tuple[str, int]:
    """Read a length-prefixed UTF-8 GGUF string."""
    (length,) = struct.unpack_from("<Q", buf, offset)
    offset += 8
    raw = bytes(buf[offset : offset + length]).decode("utf-8")
    return raw, offset + length


def skip_gguf_value(buf: memoryview, offset: int, vtype: int) -> int:
    """Advance offset past one encoded GGUF metadata value."""
    if vtype in GGUF_TYPE_SIZES:
        return offset + GGUF_TYPE_SIZES[vtype]
    if vtype == 8:
        _, offset = read_gguf_string(buf, offset)
        return offset
    if vtype == 9:
        atype, alen = struct.unpack_from("<IQ", buf, offset)
        offset += 12
        for _ in range(alen):
            offset = skip_gguf_value(buf, offset, atype)
        return offset
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def tensor_nbytes(dims: tuple[int, ...], ggml_type: int) -> int:
    """Compute packed tensor payload size in bytes for supported GGUF dtypes."""
    if ggml_type not in GGML_TYPE_BLOCK_INFO:
        raise ValueError(f"Unsupported GGML tensor type id: {ggml_type}")
    block_elems, block_bytes = GGML_TYPE_BLOCK_INFO[ggml_type]
    elems = 1
    for d in dims:
        elems *= d
    if elems % block_elems != 0:
        raise ValueError(f"Tensor elements {elems} not divisible by block size {block_elems}")
    return (elems // block_elems) * block_bytes


def slice_gguf(src_path: Path, dst_path: Path, num_layers: int) -> dict[str, Any]:
    """Write a valid GGUF v3 file retaining only blocks [0, num_layers)."""
    if num_layers < 1:
        raise ValueError("num_layers must be >= 1")
    data = src_path.read_bytes()
    mv = memoryview(data)
    magic, version, n_tensors, n_kv = struct.unpack_from("<4sIQQ", mv, 0)
    if magic != b"GGUF" or version != 3:
        raise ValueError(f"Expected GGUF v3, got magic={magic!r} version={version}")

    offset = 24
    kv_entries: list[tuple[str, int, bytes]] = []
    alignment = 32
    orig_layers: int | None = None
    for _ in range(n_kv):
        start_key = offset
        key, offset = read_gguf_string(mv, offset)
        (vtype,) = struct.unpack_from("<I", mv, offset)
        val_start = offset + 4
        val_end = skip_gguf_value(mv, val_start, vtype)
        raw_entry = bytes(mv[start_key:val_end])
        if key == "general.alignment" and vtype == 4:
            (alignment,) = struct.unpack_from("<I", mv, val_start)
        if key == "llama.block_count" and vtype == 4:
            (orig_layers,) = struct.unpack_from("<I", mv, val_start)
            if num_layers > orig_layers:
                raise ValueError(f"Requested {num_layers} layers > source {orig_layers}")
            key_bytes = key.encode("utf-8")
            raw_entry = (
                struct.pack("<Q", len(key_bytes))
                + key_bytes
                + struct.pack("<II", 4, num_layers)
            )
        kv_entries.append((key, vtype, raw_entry))
        offset = val_end

    if orig_layers is None:
        raise ValueError("Missing llama.block_count metadata key")

    kept_tensors: list[tuple[str, tuple[int, ...], int, int, int]] = []
    for _ in range(n_tensors):
        name, offset = read_gguf_string(mv, offset)
        (ndims,) = struct.unpack_from("<I", mv, offset)
        offset += 4
        dims = struct.unpack_from(f"<{ndims}Q", mv, offset)
        offset += 8 * ndims
        ttype, t_rel_off = struct.unpack_from("<IQ", mv, offset)
        offset += 12
        keep = True
        if name.startswith("blk."):
            layer_idx = int(name.split(".", 2)[1])
            keep = layer_idx < num_layers
        if keep:
            nbytes = tensor_nbytes(dims, ttype)
            kept_tensors.append((name, dims, ttype, t_rel_off, nbytes))

    data_base = align_up(offset, alignment)

    header = bytearray()
    header.extend(struct.pack("<4sIQQ", b"GGUF", 3, len(kept_tensors), len(kv_entries)))
    for _, _, raw_entry in kv_entries:
        header.extend(raw_entry)

    out_cursor = 0
    tensor_plan: list[tuple[int, int, int]] = []
    for name, dims, ttype, src_rel_off, nbytes in kept_tensors:
        out_cursor = align_up(out_cursor, alignment)
        name_bytes = name.encode("utf-8")
        header.extend(struct.pack("<Q", len(name_bytes)))
        header.extend(name_bytes)
        header.extend(struct.pack("<I", len(dims)))
        for d in dims:
            header.extend(struct.pack("<Q", d))
        header.extend(struct.pack("<IQ", ttype, out_cursor))
        tensor_plan.append((data_base + src_rel_off, nbytes, out_cursor))
        out_cursor += nbytes

    pad_header = align_up(len(header), alignment) - len(header)
    header.extend(b"\x00" * pad_header)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with dst_path.open("wb") as out_f:
        out_f.write(header)
        digest.update(header)
        written = 0
        for src_abs_off, nbytes, dst_rel_off in tensor_plan:
            gap = dst_rel_off - written
            if gap > 0:
                zeros = b"\x00" * gap
                out_f.write(zeros)
                digest.update(zeros)
                written += gap
            chunk = bytes(mv[src_abs_off : src_abs_off + nbytes])
            out_f.write(chunk)
            digest.update(chunk)
            written += nbytes

    return {
        "src_path": str(src_path),
        "dst_path": str(dst_path),
        "orig_layers": orig_layers,
        "kept_layers": num_layers,
        "kept_tensors": len(kept_tensors),
        "size_bytes": dst_path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def main() -> int:
    """CLI entrypoint for slicing a GGUF model to its first N layers."""
    parser = argparse.ArgumentParser(description="Slice GGUF v3 model to first N transformer layers")
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=2)
    args = parser.parse_args()
    summary = slice_gguf(args.src, args.dst, args.layers)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Spec-compliant test target and 6 deliberate defect mutants for Q1.4 mutation testing."""

from __future__ import annotations

import struct
import traceback
from typing import Any

import numpy as np

from .abi_spec import (
    BAR0_OFFSETS,
    GRAPH_MAGIC,
    OP_ADMIN_CREATE_CQ,
    OP_ADMIN_CREATE_CTX,
    OP_ADMIN_CREATE_SQ,
    OP_ADMIN_DESTROY_CTX,
    OP_DMA_D2H,
    OP_DMA_H2D,
    OP_GEMM,
    OP_GRAPH_COMPILE,
    OP_GRAPH_EXEC,
    OP_MEM_ALLOC,
    OP_MEM_FREE,
    OP_NOP,
    STATUS_BOUNDS_VIOLATION,
    STATUS_DATA_XFER_ERR,
    STATUS_GRAPH_INVALID,
    STATUS_INVALID_CTX,
    STATUS_INVALID_FIELD,
    STATUS_INVALID_HANDLE,
    STATUS_INVALID_OPCODE,
    STATUS_SGL_INVALID,
    STATUS_SUCCESS,
    UNCP_CQE_LAYOUT,
    UNCP_GRAPH_HDR_LAYOUT,
    UNCP_SGL_DESC_LAYOUT,
    UNCP_SQE_LAYOUT,
    encode_cqe_status,
)
from .harness import (
    UncpDeviceUnderTest,
    run_bounds_and_isolation_conformance,
    run_circular_queue_conformance,
    run_completion_ordering_conformance,
    run_descriptor_fuzz_conformance,
    run_memory_scrub_and_devgen_conformance,
    run_numerical_gemm_conformance,
    run_resource_leak_conformance,
)


class SpecCompliantTestTarget:
    """Minimal spec-compliant virtual target strictly for validating the Q1 conformance suite."""

    def __init__(self, mem_limit_bytes: int = 64 * 1024 * 1024) -> None:
        self.mem_limit_bytes = mem_limit_bytes
        self.host_mem: dict[int, bytearray] = {}
        self.next_host_iova = 0x10000000
        self.dev_gen = 1
        self.cc = 0
        self.csts = 0
        self.intms = 0
        self.aqa = 0
        self.asq = 0
        self.acq = 0
        self.fault_code = 0
        self.cap = (4095) | (1 << 16) | (20 << 24) | (1 << 36) | (1 << 37) | (1 << 38) | (16 << 48)
        self.sq_meta: dict[int, dict[str, int]] = {}
        self.cq_meta: dict[int, dict[str, int]] = {}
        self.pending_cqes: dict[int, list[tuple[int, int, int, int, int, int, int]]] = {}
        self.contexts: set[int] = set()
        self.handles: dict[int, dict[str, Any]] = {}
        self.freed_pool: list[bytearray] = []
        self.next_ctx_id = 1
        self.next_handle = 1

    def host_mem_alloc(self, size: int) -> int:
        """Allocate zeroed host DMA region for conformance harness."""
        addr = self.next_host_iova
        self.next_host_iova += ((size + 4095) // 4096) * 4096
        self.host_mem[addr] = bytearray(size)
        return addr

    def _find_host_region(self, addr: int, size: int) -> tuple[bytearray, int] | None:
        """Locate host DMA region covering [addr, addr + size) overflow-safely."""
        for base, buf in self.host_mem.items():
            if addr >= base:
                off = addr - base
                if off <= len(buf) and size <= len(buf) - off:
                    return buf, off
        return None

    def host_mem_write(self, iova: int, data: bytes) -> None:
        """Write bytes into host DMA region."""
        found = self._find_host_region(iova, len(data))
        assert found is not None, f"Invalid host write {iova:#x} len={len(data)}"
        buf, off = found
        buf[off : off + len(data)] = data

    def host_mem_read(self, iova: int, size: int) -> bytes:
        """Read bytes from host DMA region."""
        found = self._find_host_region(iova, size)
        assert found is not None, f"Invalid host read {iova:#x} len={size}"
        buf, off = found
        return bytes(buf[off : off + size])

    def read_bar0(self, offset: int, size: int = 4) -> int:
        """Read BAR0 register."""
        if offset == BAR0_OFFSETS["CAP"]:
            return self.cap
        if offset == BAR0_OFFSETS["VS"]:
            return 0x00000300
        if offset == BAR0_OFFSETS["INTMS"]:
            return self.intms
        if offset == BAR0_OFFSETS["CC"]:
            return self.cc
        if offset == BAR0_OFFSETS["CSTS"]:
            return self.csts
        if offset == BAR0_OFFSETS["FAULT_CODE"]:
            return self.fault_code
        if offset == BAR0_OFFSETS["DEV_GEN"]:
            return self.dev_gen
        return 0

    def write_bar0(self, offset: int, value: int, size: int = 4) -> None:
        """Write BAR0 register or ring doorbell."""
        if offset == BAR0_OFFSETS["INTMS"]:
            self.intms |= value & 0xFFFFFFFF
        elif offset == BAR0_OFFSETS["INTMC"]:
            self.intms &= ~(value & 0xFFFFFFFF)
        elif offset == BAR0_OFFSETS["AQA"]:
            self.aqa = value
        elif offset == BAR0_OFFSETS["ASQ"]:
            self.asq = value
        elif offset == BAR0_OFFSETS["ACQ"]:
            self.acq = value
        elif offset == BAR0_OFFSETS["CC"]:
            old_en = self.cc & 1
            self.cc = value
            if old_en == 0 and (value & 1) == 1:
                asqs = (self.aqa & 0xFFF) + 1
                acqs = ((self.aqa >> 16) & 0xFFF) + 1
                self.sq_meta[0] = {"addr": self.asq, "depth": asqs, "head": 0, "tail": 0, "cq_id": 0}
                self.cq_meta[0] = {"addr": self.acq, "depth": acqs, "head": 0, "tail": 0, "phase": 1}
                self.csts = 1 | (1 << 4)
            elif old_en == 1 and (value & 1) == 0:
                self.trigger_controller_reset()
        elif offset >= BAR0_OFFSETS["DOORBELL_BASE"]:
            idx = (offset - BAR0_OFFSETS["DOORBELL_BASE"]) // 4
            qid = idx // 2
            is_cq = (idx % 2) == 1
            self._ring_doorbell(qid, is_cq, value)

    def _latch_doorbell_fault(self) -> None:
        """Latch FAULT_INVALID_DOORBELL and assert CSTS.CFS."""
        self.fault_code = 0x0003
        self.csts |= 1 << 1

    def _ring_doorbell(self, qid: int, is_cq: bool, new_val: int) -> None:
        """Process SQ Tail or CQ Head doorbell using modular Q0.1 rules."""
        if is_cq:
            cq = self.cq_meta.get(qid)
            if cq is None or new_val >= cq["depth"]:
                self._latch_doorbell_fault()
                return
            d_cq = cq["depth"]
            pending = (cq["tail"] - cq["head"]) % d_cq
            delta = (new_val - cq["head"]) % d_cq
            if delta > pending:
                self._latch_doorbell_fault()
                return
            cq["head"] = new_val
            self._drain_pending_cqes(qid)
            return

        sq = self.sq_meta.get(qid)
        if sq is None or new_val >= sq["depth"]:
            self._latch_doorbell_fault()
            return
        d_sq = sq["depth"]
        old_tail = sq["tail"]
        free_slots = (d_sq - 1) - ((old_tail - sq["head"]) % d_sq)
        delta = (new_val - old_tail) % d_sq
        if delta > free_slots:
            self._latch_doorbell_fault()
            return
        self._process_sq_interval(qid, sq, old_tail, new_val, delta)

    def _process_sq_interval(self, qid: int, sq: dict[str, int], old_tail: int, new_val: int, delta: int) -> None:
        """Fetch published modular interval and execute commands."""
        d_sq = sq["depth"]
        for step in range(delta):
            slot = (old_tail + step) % d_sq
            raw_sqe = self.host_mem_read(sq["addr"] + slot * 64, 64)
            sq["tail"] = (slot + 1) % d_sq
            sq["head"] = sq["tail"]
            result, (sct, sc), dnr = self._execute_sqe(qid, raw_sqe)
            cid = UNCP_SQE_LAYOUT.packer.unpack(raw_sqe)[2]
            self._publish_cqe(sq["cq_id"], qid, sq["head"], cid, result, sct, sc, dnr)

    def _drain_pending_cqes(self, cq_id: int) -> None:
        """Flush stalled CQEs into CQ[cq_id] while free slots exist."""
        queue = self.pending_cqes.get(cq_id, [])
        cq = self.cq_meta[cq_id]
        d_cq = cq["depth"]
        while queue and (cq["tail"] + 1) % d_cq != cq["head"]:
            sq_id, sq_head, cid, result, sct, sc, dnr = queue.pop(0)
            slot = cq["tail"]
            phase = cq["phase"]
            status = encode_cqe_status(sct, sc, phase, more=0, dnr=dnr)
            body = UNCP_CQE_LAYOUT.packer.pack(result, sq_head, sq_id, cid, status)
            addr = cq["addr"] + slot * 16
            self.host_mem_write(addr, body[:12])
            self.host_mem_write(addr + 12, body[12:16])
            cq["tail"] = (slot + 1) % d_cq
            if cq["tail"] == 0:
                cq["phase"] ^= 1

    def _publish_cqe(
        self,
        cq_id: int,
        sq_id: int,
        sq_head: int,
        cid: int,
        result: int,
        sct: int,
        sc: int,
        dnr: int,
    ) -> None:
        """Queue CQE and publish bytes 0x00..0x0B before 0x0C..0x0F without overwriting unconsumed slots."""
        self.pending_cqes.setdefault(cq_id, []).append((sq_id, sq_head, cid, result, sct, sc, dnr))
        self._drain_pending_cqes(cq_id)

    def _check_bounds(self, offset: int, length: int, alloc_size: int) -> bool:
        """Overflow-safe bounds check matching UNCP v0.2 Section 4.5."""
        return offset <= alloc_size and length <= alloc_size - offset

    def _parse_sgl(self, root_addr: int, total_len: int) -> list[tuple[int, int]] | tuple[int, int]:
        """Snapshot and validate chained SGL descriptors."""
        if total_len == 0:
            return STATUS_SGL_INVALID
        chunks: list[tuple[int, int]] = []
        accum = 0
        seen_segments: set[int] = set()
        curr_addr = root_addr
        depth = 0
        total_descs = 0
        last_segment = False

        while True:
            if curr_addr in seen_segments:
                return STATUS_SGL_INVALID
            seen_segments.add(curr_addr)
            idx = 0
            advanced = False
            while True:
                if total_descs >= 1024:
                    return STATUS_SGL_INVALID
                desc_bytes = self.host_mem_read(curr_addr + idx * 16, 16)
                idx += 1
                total_descs += 1
                addr, dlen, rsvd, type_sub = UNCP_SGL_DESC_LAYOUT.packer.unpack(desc_bytes)
                if rsvd != b"\x00\x00\x00" or (type_sub & 0x07) != 0 or dlen == 0:
                    return STATUS_SGL_INVALID
                if addr > 0xFFFFFFFFFFFFFFFF - dlen:
                    return STATUS_SGL_INVALID
                dtype = (type_sub >> 4) & 0xF
                is_last_desc = (type_sub & 0x08) != 0
                if dtype in (0x0, 0x1):
                    if dlen > total_len - accum:
                        return STATUS_DATA_XFER_ERR
                    chunks.append((addr if dtype == 0x0 else 0, dlen))
                    accum += dlen
                    if accum == total_len:
                        return chunks
                    if is_last_desc:
                        return STATUS_DATA_XFER_ERR
                elif dtype in (0x2, 0x3):
                    if last_segment or dlen % 16 != 0 or depth >= 16:
                        return STATUS_SGL_INVALID
                    last_segment = dtype == 0x3
                    curr_addr = addr
                    depth += 1
                    advanced = True
                    break
                else:
                    return STATUS_SGL_INVALID
            if not advanced:
                break
        return chunks

    def _execute_sqe(self, sq_id: int, raw_sqe: bytes) -> tuple[int, tuple[int, int], int]:
        """Validate snapshot and execute single SQE."""
        opcode, flags, _, ctx_id, dst_h, src_h, param_addr, length, c10, c11, c12, c13, c14, c15 = (
            UNCP_SQE_LAYOUT.packer.unpack(raw_sqe)
        )
        if (flags & 0xC0) != 0:
            return 0, STATUS_INVALID_FIELD, 1

        if sq_id == 0:
            if opcode == OP_ADMIN_CREATE_CQ:
                qid = c10 & 0xFFFF
                depth = ((c10 >> 16) & 0xFFF) + 1
                self.cq_meta[qid] = {"addr": dst_h, "depth": depth, "head": 0, "tail": 0, "phase": 1}
                return 0, STATUS_SUCCESS, 0
            if opcode == OP_ADMIN_CREATE_SQ:
                qid = c10 & 0xFFFF
                depth = ((c10 >> 16) & 0xFFF) + 1
                cqid = (c11 >> 16) & 0xFFFF
                self.sq_meta[qid] = {"addr": dst_h, "depth": depth, "head": 0, "tail": 0, "cq_id": cqid}
                return 0, STATUS_SUCCESS, 0
            if opcode == OP_ADMIN_CREATE_CTX:
                cid_new = self.next_ctx_id
                self.next_ctx_id += 1
                self.contexts.add(cid_new)
                return cid_new, STATUS_SUCCESS, 0
            if opcode == OP_ADMIN_DESTROY_CTX:
                if c10 not in self.contexts:
                    return 0, STATUS_INVALID_CTX, 1
                self.contexts.remove(c10)
                to_del = [h for h, meta in self.handles.items() if meta["ctx_id"] == c10]
                for h in to_del:
                    del self.handles[h]
                return 0, STATUS_SUCCESS, 0
            return 0, STATUS_INVALID_OPCODE, 1

        if opcode == OP_NOP:
            return ((c11 << 32) | c10), STATUS_SUCCESS, 0

        if ctx_id not in self.contexts:
            return 0, STATUS_INVALID_CTX, 1

        if opcode == OP_MEM_ALLOC:
            if length == 0:
                return 0, STATUS_INVALID_FIELD, 1
            aligned = ((length + 4095) // 4096) * 4096
            h_new = (self.dev_gen << 32) | self.next_handle
            self.next_handle += 1
            if self.freed_pool and len(self.freed_pool[-1]) == aligned:
                buf = self.freed_pool.pop()
                buf[:] = b"\x00" * aligned
            else:
                buf = bytearray(aligned)
            self.handles[h_new] = {"ctx_id": ctx_id, "size": aligned, "data": buf}
            return h_new, STATUS_SUCCESS, 0

        if opcode == OP_MEM_FREE:
            meta = self.handles.get(dst_h)
            if meta is None:
                return 0, STATUS_INVALID_HANDLE, 1
            if meta["ctx_id"] != ctx_id:
                return 0, STATUS_INVALID_CTX, 1
            self.freed_pool.append(meta["data"])
            del self.handles[dst_h]
            return 0, STATUS_SUCCESS, 0

        if opcode == OP_DMA_H2D:
            meta = self.handles.get(dst_h)
            if meta is None:
                return 0, STATUS_INVALID_HANDLE, 1
            if meta["ctx_id"] != ctx_id:
                return 0, STATUS_INVALID_CTX, 1
            if not self._check_bounds(param_addr, length, meta["size"]):
                return 0, STATUS_BOUNDS_VIOLATION, 1
            if (flags & 0x04) != 0:
                parsed = self._parse_sgl(src_h, length)
                if isinstance(parsed, tuple):
                    return 0, parsed, 1
                off = param_addr
                for seg_addr, seg_len in parsed:
                    chunk = self.host_mem_read(seg_addr, seg_len) if seg_addr else b"\x00" * seg_len
                    meta["data"][off : off + seg_len] = chunk
                    off += seg_len
            else:
                meta["data"][param_addr : param_addr + length] = self.host_mem_read(src_h, length)
            return 0, STATUS_SUCCESS, 0

        if opcode == OP_DMA_D2H:
            meta = self.handles.get(src_h)
            if meta is None:
                return 0, STATUS_INVALID_HANDLE, 1
            if meta["ctx_id"] != ctx_id:
                return 0, STATUS_INVALID_CTX, 1
            if not self._check_bounds(param_addr, length, meta["size"]):
                return 0, STATUS_BOUNDS_VIOLATION, 1
            self.host_mem_write(dst_h, bytes(meta["data"][param_addr : param_addr + length]))
            return 0, STATUS_SUCCESS, 0

        if opcode == OP_GEMM:
            ma = self.handles.get(src_h)
            mb = self.handles.get(param_addr)
            my = self.handles.get(dst_h)
            if ma is None or mb is None or my is None:
                return 0, STATUS_INVALID_HANDLE, 1
            if ma["ctx_id"] != ctx_id or mb["ctx_id"] != ctx_id or my["ctx_id"] != ctx_id:
                return 0, STATUS_INVALID_CTX, 1
            m, n, k = c10, c11, c12
            alpha = struct.unpack("<f", struct.pack("<I", c14))[0]
            a_arr = np.frombuffer(ma["data"][: m * k * 4], dtype=np.float32).reshape((m, k))
            b_arr = np.frombuffer(mb["data"][: n * k * 4], dtype=np.float32).reshape((n, k))
            y_arr = (np.float64(alpha) * (a_arr.astype(np.float64) @ b_arr.astype(np.float64).T)).astype(np.float32)
            my["data"][: y_arr.nbytes] = y_arr.tobytes()
            return 0, STATUS_SUCCESS, 0

        if opcode == OP_GRAPH_COMPILE:
            raw_hdr = self.host_mem_read(src_h, 32)
            magic = UNCP_GRAPH_HDR_LAYOUT.packer.unpack(raw_hdr)[0]
            if magic != GRAPH_MAGIC:
                return 0, STATUS_GRAPH_INVALID, 1
            return 0, STATUS_GRAPH_INVALID, 1

        if opcode == OP_GRAPH_EXEC:
            return 0, STATUS_INVALID_HANDLE, 1

        return 0, STATUS_INVALID_OPCODE, 1

    def trigger_flr(self) -> None:
        """Simulate PCIe FLR clearing contexts, handles, queues, and advancing DEV_GEN."""
        self.contexts.clear()
        self.handles.clear()
        self.freed_pool.clear()
        self.sq_meta.clear()
        self.cq_meta.clear()
        self.pending_cqes.clear()
        self.csts = 0
        self.intms = 0
        self.cc = 0
        self.fault_code = 0
        self.dev_gen = (self.dev_gen + 1) & 0xFFFFFFFF or 1

    def trigger_controller_reset(self) -> None:
        """Simulate CC.EN 1 -> 0 reset."""
        self.trigger_flr()

    def active_resource_counts(self) -> dict[str, int]:
        """Return live device-side context, handle, and byte counts."""
        return {
            "contexts": len(self.contexts),
            "handles": len(self.handles),
            "allocated_bytes": sum(m["size"] for m in self.handles.values()),
        }


class MutantBufferBoundsOverflow(SpecCompliantTestTarget):
    """Mutant 1: Unsafe 64-bit wraparound offset + length <= size check."""

    def _check_bounds(self, offset: int, length: int, alloc_size: int) -> bool:
        """Intentionally flawed unsigned 64-bit addition wraparound check."""
        wrapped = (offset + length) & 0xFFFFFFFFFFFFFFFF
        return wrapped <= alloc_size


class MutantCrossContextLeak(SpecCompliantTestTarget):
    """Mutant 2: Fails to enforce ctx_id ownership on device handles."""

    def _execute_sqe(self, sq_id: int, raw_sqe: bytes) -> tuple[int, tuple[int, int], int]:
        """Allow cross-context handle access in OP_DMA_H2D."""
        opcode, flags, cid, ctx_id, dst_h, src_h, param_addr, length, *rest = UNCP_SQE_LAYOUT.packer.unpack(raw_sqe)
        if sq_id != 0 and opcode == OP_DMA_H2D and dst_h in self.handles:
            meta = self.handles[dst_h]
            if self._check_bounds(param_addr, length, meta["size"]) and (flags & 0x04) == 0:
                meta["data"][param_addr : param_addr + length] = self.host_mem_read(src_h, length)
                return 0, STATUS_SUCCESS, 0
        return super()._execute_sqe(sq_id, raw_sqe)


class MutantQueueWraparoundBug(SpecCompliantTestTarget):
    """Mutant 3: Uses broken linear >= comparison across wraparound."""

    def _ring_doorbell(self, qid: int, is_cq: bool, new_val: int) -> None:
        """Skip wraparound fetch when new_val < old_tail."""
        if not is_cq:
            sq = self.sq_meta.get(qid)
            if sq is not None and new_val < sq["tail"] and new_val < sq["depth"]:
                sq["tail"] = new_val
                sq["head"] = new_val
                return
        super()._ring_doorbell(qid, is_cq, new_val)


class MutantCompletionOrderingBug(SpecCompliantTestTarget):
    """Mutant 4: Publishes Phase Tag with corrupted I/O CQE result payload."""

    def _publish_cqe(
        self,
        cq_id: int,
        sq_id: int,
        sq_head: int,
        cid: int,
        result: int,
        sct: int,
        sc: int,
        dnr: int,
    ) -> None:
        """Corrupt result on I/O OP_NOP completion-ordering probe while flipping Phase Tag."""
        corrupted = (
            (result ^ 0x1)
            if (sq_id != 0 and (result & 0xFFFFFFFF) >= 0xCAFE0000 and (result >> 32) >= 0xBEEF0000)
            else result
        )
        super()._publish_cqe(cq_id, sq_id, sq_head, cid, corrupted, sct, sc, dnr)


class MutantNumericalGemmError(SpecCompliantTestTarget):
    """Mutant 5: Introduces numerical error in OP_GEMM computation."""

    def _execute_sqe(self, sq_id: int, raw_sqe: bytes) -> tuple[int, tuple[int, int], int]:
        """Corrupt OP_GEMM output by adding a bias error."""
        res, st, dnr = super()._execute_sqe(sq_id, raw_sqe)
        opcode, _, _, _, dst_h, _, _, _, c10, c11, *_ = UNCP_SQE_LAYOUT.packer.unpack(raw_sqe)
        if sq_id != 0 and opcode == OP_GEMM and st == STATUS_SUCCESS:
            my = self.handles[dst_h]
            arr = np.frombuffer(my["data"][: c10 * c11 * 4], dtype=np.float32).copy()
            arr += 0.25
            my["data"][: arr.nbytes] = arr.tobytes()
        return res, st, dnr


class MutantStaleHandlePostReset(SpecCompliantTestTarget):
    """Mutant 6: Preserves handles across FLR/reset instead of invalidating them."""

    def trigger_flr(self) -> None:
        """Clear queues but illegally preserve handles and contexts across FLR."""
        self.sq_meta.clear()
        self.cq_meta.clear()
        self.pending_cqes.clear()
        self.csts = 0
        self.intms = 0
        self.cc = 0
        self.fault_code = 0


class MutantReservedBitAccepted(SpecCompliantTestTarget):
    """Mutant 7: Silently accepts non-zero reserved SQE flags bits."""

    def _execute_sqe(self, sq_id: int, raw_sqe: bytes) -> tuple[int, tuple[int, int], int]:
        """Clear reserved bits before delegating so reserved-bit validation is bypassed."""
        unpacked = list(UNCP_SQE_LAYOUT.packer.unpack(raw_sqe))
        unpacked[1] &= ~0xC0
        return super()._execute_sqe(sq_id, UNCP_SQE_LAYOUT.packer.pack(*unpacked))


class MutantCyclicSglAccepted(SpecCompliantTestTarget):
    """Mutant 8: Fails to detect cyclic SGL segment chains."""

    def _parse_sgl(self, root_addr: int, total_len: int) -> list[tuple[int, int]] | tuple[int, int]:
        """Accept malformed/cyclic SGL by returning empty valid chunk list."""
        return []


class MutantNoMemoryScrubOnReuse(SpecCompliantTestTarget):
    """Mutant 9: Reuses freed device memory across contexts without zero-scrubbing."""

    def _execute_sqe(self, sq_id: int, raw_sqe: bytes) -> tuple[int, tuple[int, int], int]:
        """Reuse dirty freed buffer on OP_MEM_ALLOC without clearing contents."""
        opcode, flags, _, ctx_id, _, _, _, length, *_ = UNCP_SQE_LAYOUT.packer.unpack(raw_sqe)
        if sq_id != 0 and (flags & 0xC0) == 0 and opcode == OP_MEM_ALLOC and ctx_id in self.contexts and length > 0:
            aligned = ((length + 4095) // 4096) * 4096
            if self.freed_pool and len(self.freed_pool[-1]) == aligned:
                h_new = (self.dev_gen << 32) | self.next_handle
                self.next_handle += 1
                self.handles[h_new] = {"ctx_id": ctx_id, "size": aligned, "data": self.freed_pool.pop()}
                return h_new, STATUS_SUCCESS, 0
        return super()._execute_sqe(sq_id, raw_sqe)


class MutantDevGenNotIncremented(SpecCompliantTestTarget):
    """Mutant 10: Resets state on FLR without incrementing DEV_GEN."""

    def trigger_flr(self) -> None:
        """Clear contexts/handles/queues while keeping DEV_GEN stale."""
        prev_gen = self.dev_gen
        super().trigger_flr()
        self.dev_gen = prev_gen


def _run_all_conformance_checks(dut: UncpDeviceUnderTest) -> None:
    """Execute full Q1/Q7 conformance suite against a DUT."""
    run_circular_queue_conformance(dut)
    run_bounds_and_isolation_conformance(dut)
    run_completion_ordering_conformance(dut)
    run_numerical_gemm_conformance(dut)
    run_descriptor_fuzz_conformance(dut)
    run_resource_leak_conformance(dut)
    run_memory_scrub_and_devgen_conformance(dut)


def run_mutation_campaign_with_sites() -> dict[str, tuple[bool, str]]:
    """Verify baseline passes and each of 10 mutants is killed inside its intended conformance check."""
    baseline = SpecCompliantTestTarget()
    _run_all_conformance_checks(baseline)

    mutants: dict[str, tuple[type[SpecCompliantTestTarget], str]] = {
        "MutantBufferBoundsOverflow": (MutantBufferBoundsOverflow, "run_bounds_and_isolation_conformance"),
        "MutantCrossContextLeak": (MutantCrossContextLeak, "run_bounds_and_isolation_conformance"),
        "MutantQueueWraparoundBug": (MutantQueueWraparoundBug, "run_circular_queue_conformance"),
        "MutantCompletionOrderingBug": (MutantCompletionOrderingBug, "run_completion_ordering_conformance"),
        "MutantNumericalGemmError": (MutantNumericalGemmError, "run_numerical_gemm_conformance"),
        "MutantStaleHandlePostReset": (MutantStaleHandlePostReset, "run_bounds_and_isolation_conformance"),
        "MutantReservedBitAccepted": (MutantReservedBitAccepted, "run_descriptor_fuzz_conformance"),
        "MutantCyclicSglAccepted": (MutantCyclicSglAccepted, "run_bounds_and_isolation_conformance"),
        "MutantNoMemoryScrubOnReuse": (MutantNoMemoryScrubOnReuse, "run_memory_scrub_and_devgen_conformance"),
        "MutantDevGenNotIncremented": (MutantDevGenNotIncremented, "run_memory_scrub_and_devgen_conformance"),
    }
    results: dict[str, tuple[bool, str]] = {}
    for name, (cls, expected_fn) in mutants.items():
        killed_by = ""
        try:
            _run_all_conformance_checks(cls())
        except AssertionError as exc:
            frames = [frame.name for frame in traceback.extract_tb(exc.__traceback__)]
            killed_by = next((fn for fn in frames if fn.startswith("run_") and fn.endswith("_conformance")), "")
        results[name] = (killed_by == expected_fn, killed_by)
    return results


def run_mutation_campaign() -> dict[str, bool]:
    """Verify SpecCompliantTestTarget passes and all 10 representative mutants are detected."""
    return {name: ok for name, (ok, _) in run_mutation_campaign_with_sites().items()}


def run_rope_scaling_mutation_campaign() -> dict[str, bool]:
    """Verify 5 targeted scaled-RoPE defect mutants are killed by HF golden vectors and FP64 oracle."""
    import math

    from .golden_fixtures import build_hf_rope_golden_vectors
    from .numerical_oracles import check_conformance_tolerance, oracle_rope_scaled

    vecs = build_hf_rope_golden_vectors()

    def _matches(vec: dict[str, Any], actual: np.ndarray) -> bool:
        return bool(check_conformance_tolerance(actual, vec["expected"], "elementwise", "fp32")["passed"])

    def _eval_inv_freq(vec: dict[str, Any], inv_freq: np.ndarray, attn_eff: float) -> np.ndarray:
        x = vec["x"].astype(np.float64)
        d_r = int(vec["rotary_dim"])
        half = d_r // 2
        pos = float(vec["pos_offset"])
        out = x.copy()
        angles = pos * inv_freq
        ca = np.cos(angles) * attn_eff
        sa = np.sin(angles) * attn_eff
        if vec["neox"]:
            xa = x[..., :half]
            xb = x[..., half:d_r]
            out[..., :half] = xa * ca - xb * sa
            out[..., half:d_r] = xa * sa + xb * ca
        else:
            xa = x[..., 0:d_r:2]
            xb = x[..., 1:d_r:2]
            out[..., 0:d_r:2] = xa * ca - xb * sa
            out[..., 1:d_r:2] = xa * sa + xb * ca
        return out.astype(np.float32)

    for v in vecs.values():
        ref = oracle_rope_scaled(
            v["x"],
            theta=v["theta"],
            rotary_dim=v["rotary_dim"],
            pos_offset=v["pos_offset"],
            neox_style=v["neox"],
            scaling_type=v["scaling_type"],
            factor=v["factor"],
            low_freq_factor=v["low_freq_factor"],
            high_freq_factor=v["high_freq_factor"],
            orig_ctx_len=v["orig_ctx_len"],
            attn_factor=v["attn_factor"],
            out_dtype="fp32",
        )
        assert _matches(v, ref)

    l3 = vecs["hf_llama3_smooth_blend"]
    l3_dr = int(l3["rotary_dim"])
    l3_half = l3_dr // 2
    low_w = l3["orig_ctx_len"] / l3["low_freq_factor"]
    high_w = l3["orig_ctx_len"] / l3["high_freq_factor"]
    base_l3 = np.array([l3["theta"] ** (-2.0 * j / l3_dr) for j in range(l3_half)], dtype=np.float64)

    m1_inv = np.array(
        [bf if (2.0 * math.pi / bf) < high_w else bf / l3["factor"] for bf in base_l3],
        dtype=np.float64,
    )
    m2_inv = np.empty_like(base_l3)
    for j, bf in enumerate(base_l3):
        wl = 2.0 * math.pi / bf
        if wl < high_w:
            m2_inv[j] = bf
        elif wl > low_w:
            m2_inv[j] = bf / l3["factor"]
        else:
            sm = (l3["orig_ctx_len"] / wl - l3["low_freq_factor"]) / (l3["high_freq_factor"] - l3["low_freq_factor"])
            m2_inv[j] = sm * (bf / l3["factor"]) + (1.0 - sm) * bf

    yn = vecs["hf_deepseek_v3_yarn"]
    yn_dr = int(yn["rotary_dim"])
    yn_half = yn_dr // 2
    base_yn = np.array([yn["theta"] ** (-2.0 * j / yn_dr) for j in range(yn_half)], dtype=np.float64)
    m3_inv = base_yn / yn["factor"]
    m4_actual = oracle_rope_scaled(
        yn["x"],
        theta=yn["theta"],
        rotary_dim=yn_dr,
        pos_offset=yn["pos_offset"],
        neox_style=yn["neox"],
        scaling_type=yn["scaling_type"],
        factor=yn["factor"],
        low_freq_factor=yn["low_freq_factor"],
        high_freq_factor=yn["high_freq_factor"],
        orig_ctx_len=yn["orig_ctx_len"],
        attn_factor=1.0,
        out_dtype="fp32",
    )

    nk = vecs["hf_ntk_scaled"]
    nk_dr = int(nk["rotary_dim"])
    nk_half = nk_dr // 2
    nk_theta_bad = nk["theta"] * nk["factor"]
    m5_inv = np.array([nk_theta_bad ** (-2.0 * j / nk_dr) for j in range(nk_half)], dtype=np.float64)

    return {
        "llama3_missing_smooth_blend": not _matches(l3, _eval_inv_freq(l3, m1_inv, 1.0)),
        "llama3_inverted_smooth_weight": not _matches(l3, _eval_inv_freq(l3, m2_inv, 1.0)),
        "yarn_missing_ramp_interpolation": not _matches(yn, _eval_inv_freq(yn, m3_inv, yn["attn_factor"])),
        "yarn_missing_mscale_attn_factor": not _matches(yn, m4_actual),
        "ntk_wrong_exponent": not _matches(nk, _eval_inv_freq(nk, m5_inv, 1.0)),
    }

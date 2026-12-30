# UNCP elements taken from NVMe (historical record: v0.2/v0.3 only)

> Historical inventory only. The legacy UNCP v0.2/v0.3 transport (removed from this tree; preserved on the `tainted` branch) reused NVMe's register map, queue mechanics, completion format and scatter-gather descriptor. It defined its own command set and payloads. The redesigned `UNCP-W1` specification ([uncp-v1.0.md](uncp-v1.0.md)) is a ground-up rewrite with zero register, queue, doorbell, or descriptor reuse — not a clean-room implementation of an existing specification.

## Basis

- Repo: [ashrobertsdragon/mncp-spec](https://github.com/ashrobertsdragon/mncp-spec), commit `73b3f21`. The main text is `uncp-v0.3.md` and `include/uncp_abi.h`.
- NVMe side: the [Linux](https://github.com/torvalds/linux/blob/master/include/linux/nvme.h) and [QEMU](https://github.com/qemu/qemu/blob/master/include/block/nvme.h) headers that implement the specification. The specification’s own tables and prose were not compared.
- “Matching” means the same layout, value or rule. It does not show how the material got there, or that it is protected.

## Matching elements

### Registers and bit fields (BAR0)

| # | Element | Match between NVMe and UNCP |
| --- | --- | --- |
| 1 | CAP register | Offset `0x00`, 64 bits |
| 2 | VS register | Offset `0x08` |
| 3 | INTMS register | Offset `0x0C`, interrupt mask set |
| 4 | INTMC register | Offset `0x10`, interrupt mask clear |
| 5 | CC register | Offset `0x14` |
| 6 | CSTS register | Offset `0x1C` |
| 7 | NSSR register | Offset `0x20`, name and subsystem reset role |
| 8 | AQA register | Offset `0x24` |
| 9 | ASQ register | Offset `0x28` |
| 10 | ACQ register | Offset `0x30` |
| 11 | Doorbell base | Offset `0x1000` |
| 12 | Reset magic | A 32-bit ASCII protocol name written to NSSR (`NVMe` / `UNCP`) |
| 13 | CAP.MQES, CQR | Bits 15:0 and 16. MQES counts from zero |
| 14 | CAP.TO | Bits 31:24, in 500 ms units |
| 15 | CAP.DSTRD | Bits 35:32 |
| 16 | CC.EN, CSS, MPS | Bits 0, 6:4, 10:7 |
| 17 | CC.AMS, SHN | Bits 13:11, 15:14. Round robin and shutdown values match |
| 18 | CC.IOSQES, IOCQES | Bits 19:16, 23:20, as powers of two |
| 19 | CSTS.RDY, CFS, SHST | Bits 0, 1, 3:2, with the same shutdown states |
| 20 | AQA.ASQS, ACQS | Bits 11:0 and 27:16 |

### Queues and wire structures

| # | Element | Match between NVMe and UNCP |
| --- | --- | --- |
| 21 | Queue model | Paired submission and completion rings in host memory, with doorbells |
| 22 | Admin and I/O queues | Queue 0 is the admin pair. Others are I/O queues |
| 23 | Doorbell formula | SQ tail at `0x1000 + 2y * stride`, CQ head at `(2y+1) * stride` |
| 24 | Entry sizes | 64-byte submission entry, 16-byte completion entry |
| 25 | Submission header | `opcode` (1 byte), `flags` (1), `cid` (2) |
| 26 | Command dwords | `cdw10` to `cdw15` at bytes 40 to 63, same names |
| 27 | Completion layout | `result`, `sq_head`, `sq_id`, `cid`, `status`, in that order |
| 28 | Status word | Phase bit 0, SC 8:1, SCT 11:9, More 14, Do Not Retry 15 |
| 29 | Phase tag | The bit flips on each pass through the completion ring |
| 30 | SGL descriptor | 16 bytes: address (8), length (4), reserved (3), type (1) |
| 31 | SGL type byte | Type in the high nibble, subtype in the low bits |
| 32 | SGL type codes | 0 data block, 1 bit bucket, 2 segment, 3 last segment |

### Commands and status codes

| # | Element | Match between NVMe and UNCP |
| --- | --- | --- |
| 33 | Create CQ fields | cdw10: size minus 1 and queue ID. cdw11: vector, IEN, PC |
| 34 | Create SQ fields | cdw10: size minus 1 and queue ID. cdw11: CQ ID, priority, PC |
| 35 | Delete queue fields | Queue ID in cdw10 bits 15:0 |
| 36 | Abort fields | cdw10: command ID in 31:16, queue ID in 15:0 |
| 37 | Generic status codes | 0x00 success, 0x01 bad opcode, 0x02 bad field, 0x04 transfer error, 0x07 aborted |
| 38 | Status code types | 0 generic, 1 command specific, 2 hardware or media |

## Partial matches and differences

| Area | Shared | Different in UNCP |
| --- | --- | --- |
| Submission entry body | 64-byte frame | `ctx_id` sits in the namespace ID slot. Bytes 8 to 39 hold handles, a parameter address and a length |
| Submission flags | One flags byte | Fence, SGL and priority bits |
| Identify | Admin command that returns 4096 bytes, selected by `cns` | The structure’s contents and `cns` values |
| Async Event Request | Host posts it and it completes on an event | Event types and result layout |
| Get Log Page | Command concept, log 1 is an error log, log 2 is health data | Field encoding |
| Admin opcodes | Command names such as Create CQ and Delete SQ | All opcode numbers were assigned by UNCP’s own order |
| CAP and CSTS upper bits | Register frame | New capability and status bits, moved page size fields |

Commands for memory, DMA, compute, graphs, fences, contexts and power have UNCP’s own definitions. So do the KV page table and most status codes above the generic set. This is not a claim that they are free of other prior art.

PCIe features such as MSI-X, function-level reset and vendor capabilities come from PCI-SIG specifications, not NVMe.


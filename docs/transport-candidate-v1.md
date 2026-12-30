<!-- SPDX-License-Identifier: CC-BY-4.0 -->

> **Superseded by [uncp-v1.0.md](../uncp-v1.0.md):** The 32-byte slot draft below
> was replaced by the 64-byte cacheline-sized `struct uncp_w1_slot` design in
> `uncp-v1.0.md`. Preserved as historical design record only.

# Candidate shared-memory transport, revision 1

Status: design for review, not a released specification or an implementation.
The user approved development of the shared-memory candidate described in
`transport-review.md`. This document makes its proposed interfaces concrete;
unresolved bootstrap, platform and provenance issues below block a final ABI.
Names and values here are provisional and have not received IP clearance.

## Design goals and boundaries

The host driver establishes an isolated session with the bridge. Each session
has a finite set of independent request slots in host memory. A slot remains
occupied until the host has consumed its response. The device may complete
slots in any order; it never owns a host buffer outside a live registration.
This design does not use separate submission and completion rings, chained
scatter-gather descriptors, an admin queue, or the old register layout.
Compute commands and tensor formats are separate from this envelope and are
not approved for reuse merely by appearing in the old implementation.

```text
application -> runtime -> host driver -> session and registered host memory
                                              |       ^
                                     request slots / responses
                                              v       |
                                         bridge -> compute engine
```

PCIe and tunneled PCIe are intended transports. Linux is the existing host
prototype, not a required device OS. No physical bridge or DMA behavior has
been verified. The initial goal is correctness, not a throughput claim.

## Session and slot contract

All integer fields in this candidate are little-endian. The bootstrap exchange
selects exactly one supported transport version, a nonzero session identifier,
slot count, and maximum payload size. Each session has a distinct host-owned
array of slot records and request/response payload storage. The driver maps
these before activation and checks all sizes and address arithmetic. How the
bootstrap is discovered, encoded, notified, timed out and recovered remains an
open design item; no old register offsets or binary encodings are adopted.

The candidate slot header is 32 bytes, with no C structure padding:

| Byte offset | Bytes | Field | Meaning |
| --- | --- | --- | --- |
| 0 | 4 | state | Publication word: FREE=0, REQUEST=1, RESPONSE=2 |
| 4 | 2 | format | Slot format revision, initially 1 |
| 6 | 2 | kind | Request class, assigned separately from the former opcode set |
| 8 | 8 | session | Nonzero session identifier |
| 16 | 8 | request | Nonzero identifier, unique among in-flight requests in the session |
| 24 | 4 | request_bytes | Length of request payload within this slot's allocation |
| 28 | 4 | response_bytes | Zero on request; response length on completion |

Request and response payloads are separate, bounded allocations tied to the
slot. An explicit response envelope in the response payload carries an outcome
and any result; its detailed encoding, operation classes and event delivery
are not yet defined. The device checks format, session, lengths, allocation
bounds and reserved values before processing. A malformed request is rejected
without accessing outside the slot; if it cannot be reported safely, the
session transitions to fault and the host fails pending requests. The host
checks the response identifier, session, length and outcome before use.

Ownership transitions for each slot are:

1. **FREE:** host owns the record and payloads. It writes the request and
   header, sets `response_bytes` to zero, and publishes REQUEST last.
2. **REQUEST:** device owns processing of that slot. The host must not alter
   its request or reuse its storage. The device snapshots validated inputs,
   executes, writes the response and response length, then publishes RESPONSE
   last. The device must never overwrite an unconsumed response.
3. **RESPONSE:** host observes publication, reads and validates the response,
   completes the request and publishes FREE. Device must not modify the slot
   until a later REQUEST publication.

An operation cannot reuse a request identifier while it is in flight. A
session must be replaced before identifier reuse can make a stale completion
indistinguishable. A device may use a notification to prompt scanning, and a
host may poll or receive an interrupt; notifications are hints, and correctness
must not depend on one notification per request or response. A lost wakeup
avoidance protocol remains to be specified before an interrupt-driven driver
can be implemented.

## Memory ordering and DMA

The publication word must be naturally aligned and support non-tearing
32-bit accesses from both participants under the selected platform contract.
This property is a prerequisite, not something C atomics or QEMU alone prove.
The host must perform the platform's DMA release operation after writing the
request and before publishing REQUEST; the device must observe REQUEST before
reading the rest with the corresponding acquire behavior. The device must
publish all response bytes and DMA writes before RESPONSE; the host must
perform the corresponding DMA acquire before reading response or DMA output.
The host must not publish FREE until it has finished reading the response.
MMIO notification writes, CPU caches, IOMMU translations and device DMA
ordering require explicit platform-specific mappings and tests; coherent
memory is not assumed merely because the host is Linux.

Bulk data use independently registered regions: each registration binds an
opaque session-scoped token to a finite mapped region, length and allowed
direction. Requests reference token, offset and length, not arbitrary device
addresses. Validate `offset <= size` and `length <= size - offset`, permissions
and lifetime before access. Registration encoding, mapping representation,
pinning limits and invalidation acknowledgments remain open. The driver must
not unmap or unpin memory while the device can access it.

## Failure, reset and event requirements

On session fault, reset or removal, reject new requests and fail all pending
operations at most once. Old session identifiers and region tokens must never
be accepted in a new session. Do not release or reuse mapped memory until DMA
has been quiesced or access has been blocked by a platform mechanism with the
necessary guarantees. Surprise removal, a failed reset, late DMA and session-ID
generation require a platform-specific recovery design; absent such a
guarantee, retain the mappings rather than assume safety. A timed-out request
is not proof that DMA has stopped.

Asynchronous events require a bounded mechanism and explicit overflow behavior.
Its ownership, flow control and whether it shares slots remain open. The
device must not overwrite undelivered events. Cancellation, ordering between
operations, event loss reporting and multiple-process isolation also require
specific contracts before their implementation.

## Review and acceptance gates

- Derive bootstrap and region registration from requirements, then define exact
  bytes, limits, failure states and synchronization; compare against old and
  external designs without claiming that difference proves legal clearance.
- Check each state transition for simultaneous access, tearing, stale DMA,
  duplicate completion, reset and resource exhaustion; document a platform
  memory-model mapping and lost-wakeup-free notification protocol.
- Create separately authored fixtures and tests for malformed lengths,
  duplicate IDs, out-of-order completion, full capacity, reset and removal.
- Build host/device integration and establish functional parity before making
  performance claims. QEMU cannot establish physical ordering or DMA safety.
- Review dependencies and provenance before carrying forward compute code,
  tests or documentation. No old v0.2/v0.3 transport fallback is implied.

**Decision: Revise.** The state model is suitable for detailed review, but the
unresolved bootstrap, wakeup and hardware-ordering contracts block a safe
production transport. No wire code should be represented as interoperable until
those contracts and their validation are complete.

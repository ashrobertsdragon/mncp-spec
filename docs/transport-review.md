<!-- SPDX-License-Identifier: CC-BY-4.0 -->

> **Superseded by [uncp-v1.0.md](../uncp-v1.0.md):** Legacy v0.2/v0.3 files cited
> below were removed from this tree and are preserved on the `tainted` branch. This document is
> preserved as historical architecture review record only.

# UNCP transport review and replacement proposal

Status: architecture proposal, not an implemented protocol or an IP clearance.
Baseline: `73b3f21`. The existing comparison `UNCP-NVMe.md` is local and
untracked; this review does not depend on it being published.

The user approved development of option B. Its initial interface and remaining
blockers are recorded in [candidate revision 1](transport-candidate-v1.md).

## Finding and scope

The original v0.2 commit `7e11293` already specified the existing register
layout, queue doorbell arithmetic, completion format and scatter-gather
descriptor. The v0.3 specification carries these forward. Similarity does
not establish how the design arose, whether material was copied, or the
legal status of any element. The originating session was unavailable during
this review. Preserve existing Git and session history for provenance.

The transport is embedded across more than the two specification files:

| Area | Principal artifacts to review |
| --- | --- |
| Normative protocol and ABI | `uncp-v0.2.md`, `uncp-v0.3.md`, `include/uncp_abi.h`, `include/uncp_ioctl_validate.h` |
| Device and host | `device/uncp_pci_dev.c`, `qemu/hw/misc/uncp_pci.c`, `driver/linux/uncp_accel.c`, `runtime/libuncp.c`, `runtime/uncp_transport*.c` |
| Conformance and security checks | `conformance/abi_spec.py`, `conformance/golden_fixtures.py`, `conformance/harness.py`, `conformance/mutation_suite.py`, `fuzz/`, `tests/` |
| Distribution and claims | `sdk/`, `scripts/build_sdk.sh`, `dist/` where present, vendor guide, traceability matrix, README, partner brief and archived reports |

This is an entry-point inventory, not an exhaustive file-level clearance.
The computation kernels, graph semantics, model tooling and hardware studies
may be reusable, but require their own dependency and provenance review.
Prior conformance evidence applies to the old protocol only.

## Context and requirements

The intended system has a host runtime and Linux driver communicating over
PCIe, including tunneled links, with an accelerator bridge and device-local
memory. The bridge and physical hardware remain proposals; QEMU is a software
test environment. The replacement must support discovery, bounded command and
completion delivery, DMA, contexts, asynchronous events, reset, hot removal,
and ordering across weak-memory hosts. Tensor and graph behavior should remain
transport-independent where review supports reuse. No device timing, silicon
area, bandwidth, power or real hardware behavior has been established here.

## Options

| Option | Hardware efficiency | Complexity | Maintainability | Timing | Robustness |
| --- | --- | --- | --- | --- | --- |
| A: Keep existing ABI | Unknown: no hardware measurement | Good: implemented | Problem: unresolved provenance and design concern | Unknown | Trade-off: existing tests do not resolve provenance |
| B: New message transport, shared host memory | Unknown: DMA and cache costs need measurement | Trade-off: new lifecycle and validation | Good: separate transport from compute | Unknown: needs measured bounds | Trade-off: ownership and reset need explicit proofs and tests |
| C: MMIO mailbox only | Trade-off: potentially many MMIO transactions | Good: small initial state machine | Trade-off: simpler interface but limited batching | Unknown: host-link latency unmeasured | Trade-off: fewer shared-memory states, but timeout and removal still matter |

**Decision: Revise.** Develop option B as a candidate, retaining C as a
bootstrap or fallback only if the cost is justified. Do not treat the
following interface sketch as a frozen binary specification.

## Candidate interface and lifecycle

The host driver owns pinned host buffers and IOMMU mappings; the bridge
owns device-side execution and reports completion. A minimal versioned
bootstrap interface discovers supported transport versions and limits,
establishes a session and registers bounded shared-memory regions. A session
is distinct from the former admin/I/O queue layout. Commands and events use
versioned, length-delimited messages with explicit request identifiers;
completion identifies the request and reports a protocol-defined outcome.
Use independently designed encodings and offsets, not renaming or shuffling
of the old fields. Exact layouts, notification mechanisms, descriptor format,
byte order, capacities and error values remain open until a complete design
and independent comparison exist.

Each shared buffer has a defined owner at every point, a length and explicit
lifetime. Validate all lengths, arithmetic, mappings, access directions and
per-context permissions before DMA. The host must publish message contents
before notifying the device; the device must publish results before notifying
the host. Specify the actual DMA and MMIO barriers for each supported platform
before implementation. Backpressure must prevent overwrites and bound memory
use. The host must be able to cancel or fail outstanding operations on device
reset, link loss or removal; stale completions and handles must not be accepted
in a new session. A reset cannot release mappings until device DMA is known to
be quiesced or blocked by the platform. Exact shutdown and recovery guarantees
need platform-specific evidence.

## Delivery and evidence

1. Inventory uses and sources more thoroughly, including packaged artifacts
   and Git/session history. Separate observed facts from assumptions.
2. Define a requirements-derived transport contract and fresh binary layouts;
   compare the result against the old ABI and relevant external interfaces.
   Similarity checks are engineering checks, not legal clearance.
3. Implement serialization and validation, then device, host driver/runtime,
   and finally integration and SDK. Version the new protocol incompatibly;
   no implicit negotiation into the old ABI.
4. Verify ownership, message bounds, malformed inputs, concurrency, backpressure,
   resets, removal and DMA ordering; add independent fixtures and mutation
   checks. Run software integration and model parity against the new transport.
   Physical PCIe, IOMMU, weak-memory and performance behavior require separate
   hardware testing and cannot be established by QEMU alone.
5. Reassess publication and repository history after the replacement is
   reviewed. A new branch or rewritten Git history does not make reused
   content independently designed and cannot recall external copies.

The project has not selected exact wire structures or validated this candidate.
Existing v0.2/v0.3 code remains available solely for investigation and historical
testing, not as the specification for new implementations.

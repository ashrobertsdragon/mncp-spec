<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# MNCP / UNCP

> **Clean-room wire protocol rebuild in progress:** Legacy UNCP v0.2/v0.3
> files have been quarantined under
> [legacy-nvme-tainted/](legacy-nvme-tainted/README.md) due to NVMe
> register and wire-format similarities documented in
> [UNCP-NVMe.md](UNCP-NVMe.md) and
> [docs/transport-review.md](docs/transport-review.md). The ground-up
> replacement specification is [uncp-v1.0.md](uncp-v1.0.md), with
> clean-room C11 ABI header [include/uncp_abi.h](include/uncp_abi.h),
> provenance manifest
> [docs/uncp-abi-provenance.json](docs/uncp-abi-provenance.json), and
> deterministic verifier
> [scripts/verify_wire_provenance.py](scripts/verify_wire_provenance.py).
> Provenance notes and structural anti-cribbing checks are **engineering
> controls, not legal IP clearance**.

MNCP (Modular Neural Compute Platform) is a proposed ATX-baseboard AI
accelerator appliance with a Bridge Controller, socketed compute module,
and replaceable local memory. UNCP (Universal Neural Compute Protocol)
is the vendor-neutral host-link protocol designed to outlive any single
platform implementation.

## Current status (Phase 1 — `UNCP-W1`)

| Capability | State |
| --- | --- |
| `UNCP-W1` planning & specification ([uncp-v1.0.md](uncp-v1.0.md) rev `1.18-draft`) | Gate 1 (planning-only) passed (`0/0/0`) |
| Clean-room C11 ABI header, manifest, verifier, mutation suite | Phase 1 implementation under Gate 2 review |
| Phase 2 runtime/driver/bridge modules (`M1..M5`) | **Not started** (gated behind Gate 1, Gate 2, and explicit approval) |
| Legacy UNCP v0.2/v0.3 software chain (QEMU, driver, `libuncp`, `ggml-uncp`) | **Quarantined** in [legacy-nvme-tainted/](legacy-nvme-tainted/README.md); not active |
| Physical PCIe/IOMMU/weak-memory silicon, power/thermal, DPC/hot-unplug | **Not validated** (QEMU is not physical hardware qualification) |
| Gate 1 hardware/platform trade-off models ([sims/outputs/](sims/outputs/gate1-v2-report.md)) | Modeled (`make test-sims`); BOM/TCO figures (`sims/outputs/sim6_*`) are model outputs, not quotes |

## Active repository layout

- [uncp-v1.0.md](uncp-v1.0.md) — Ground-up `UNCP-W1` architecture and protocol specification (Gate 1 locked).
- [include/uncp_abi.h](include/uncp_abi.h) — Clean-room C11 wire ABI header (`0x0100..0x0413`, `0x0000..0x00FF` reserved zero, 38 registers, 80 constants, 9 structs, 43 fields, 52 `_Static_assert`s).
- [docs/uncp-abi-provenance.json](docs/uncp-abi-provenance.json) — Machine-readable three-way provenance manifest matching `include/uncp_abi.h` and `uncp-v1.0.md`.
- [scripts/verify_wire_provenance.py](scripts/verify_wire_provenance.py) — Deterministic provenance, C11 layout/macro probe, header-guard, and anti-cribbing verifier.
- [tests/test_wire_v1_provenance.py](tests/test_wire_v1_provenance.py) — Positive and adversarial disconfirming mutation suite.
- [Makefile](Makefile) — Active verification targets (`verify-provenance`, `check-header`, `test-provenance`, `check`, `test-sims`).
- [UNCP-NVMe.md](UNCP-NVMe.md) — Historical inventory of the 38 NVMe-matching elements in the quarantined v0.2/v0.3 design.
- [docs/transport-review.md](docs/transport-review.md), [docs/transport-candidate-v1.md](docs/transport-candidate-v1.md) — Historical review documents (superseded by `uncp-v1.0.md`).
- [legacy-nvme-tainted/](legacy-nvme-tainted/README.md) — Quarantined v0.2/v0.3 specs, QEMU model, Linux driver, runtime, backend, conformance suite, SDK, and examples (retained strictly for provenance history).
- [reviews/](reviews/) — Immutable review snapshots, audits, decisions, and archived rejected rounds (`reviews/uncp-v1-gate1/`, `reviews/uncp-v1-gate2/`, `reviews/wire-v1-gate1/`).

## Quickstart (Phase 1 verification)

Prerequisites: `gcc`, `make`, and `uv` (Python `3.15` managed by `uv`).

```bash
make check
```

Individual targets in [Makefile](Makefile):

```bash
uv run scripts/verify_wire_provenance.py
gcc -x c -std=c11 -Wall -Wextra -Werror -Wpedantic -fsyntax-only include/uncp_abi.h
uv run pytest -p no:cacheprovider tests/test_wire_v1_provenance.py -v
make test-sims
```

Note: `_Static_assert` checks inside [include/uncp_abi.h](include/uncp_abi.h)
are enforced under C11 (`-std=c11` or newer). C99 and C++17 consumers
must verify layout via the C11 probe above.

## Documentation index

- **Protocol & ABI:** [uncp-v1.0.md](uncp-v1.0.md), [include/uncp_abi.h](include/uncp_abi.h), [docs/uncp-abi-provenance.json](docs/uncp-abi-provenance.json), [scripts/verify_wire_provenance.py](scripts/verify_wire_provenance.py).
- **Platform hardware:** [architecture-v0.1.md](architecture-v0.1.md), [spec.md](spec.md), [prd-prototype.md](prd-prototype.md), [sims/outputs/gate1-v2-report.md](sims/outputs/gate1-v2-report.md).
- **Quarantine & history:** [legacy-nvme-tainted/README.md](legacy-nvme-tainted/README.md), [UNCP-NVMe.md](UNCP-NVMe.md), [docs/transport-review.md](docs/transport-review.md), [docs/transport-candidate-v1.md](docs/transport-candidate-v1.md).
- **Licensing:** [LICENSE.md](LICENSE.md) and [REUSE.toml](REUSE.toml).

## MNCP vs UNCP

- **MNCP** is the proposed hardware platform (baseboard, Bridge
  Controller, compute module, memory array).
- **UNCP** is the vendor-neutral host-link wire protocol so independent
  silicon vendors can interoperate without reproducing the MNCP
  baseboard.

## Licensing

Separate tracks; see [LICENSE.md](LICENSE.md) and [REUSE.toml](REUSE.toml):

- `uncp-v1.0.md`, `spec.md`, `architecture-v0.1.md`, `UNCP-NVMe.md`, prose: `CC-BY-4.0`
- `Makefile`, `include/`, `docs/uncp-abi-provenance.json`, `scripts/verify_wire_provenance.py`, `tests/test_wire_v1_provenance.py`: `Apache-2.0 OR MIT`
- Quarantined legacy specs and vendor guide (`legacy-nvme-tainted/`): `LicenseRef-Community-Spec-1.0`
- Quarantined legacy Linux driver (`legacy-nvme-tainted/driver/linux/`): `GPL-2.0-only`
- Quarantined legacy QEMU device model (`legacy-nvme-tainted/qemu/`): `GPL-2.0-or-later`
- Future schematics, PCB, and RTL (no files yet): `CERN-OHL-W-2.0` (intent)

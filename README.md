<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# MNCP / UNCP

MNCP (Modular Neural Compute Platform) is a proposed ATX-baseboard AI
accelerator appliance with a Bridge Controller, socketed compute module,
and replaceable local memory. UNCP (Universal Neural Compute Protocol)
is the vendor-neutral host-link protocol designed to outlive any single
platform implementation.

## Repository scope

This tree holds the `UNCP-W1` specification, C11 ABI header,
machine-readable manifest, deterministic verifier, mutation suite,
hardware companion documents, and simulation models. Software, driver,
and bridge implementation work lands in this tree as it is built.
`make check` verifies the specification, header, and manifest agree.

## Active repository layout

- [uncp-v1.0.md](uncp-v1.0.md) — `UNCP-W1` architecture and protocol specification.
- [include/uncp_abi.h](include/uncp_abi.h) — C11 wire ABI header (`0x0100..0x04FF` blocks, `0x0000..0x00FF` reserved zero, 39 registers, 86 constants, 13 structs, 53 fields, 66 `_Static_assert`s).
- [docs/uncp-abi-provenance.json](docs/uncp-abi-provenance.json) — Machine-readable manifest matching `include/uncp_abi.h` and `uncp-v1.0.md`.
- [scripts/verify_wire_provenance.py](scripts/verify_wire_provenance.py) — Deterministic provenance, C11 layout/macro probe, and header-guard verifier.
- [scripts/uncp_w1_reference.py](scripts/uncp_w1_reference.py) — Executable reference model for discovery, regions, contexts, events, and poke.
- [tests/test_wire_v1_provenance.py](tests/test_wire_v1_provenance.py) — Positive and adversarial disconfirming mutation suite.
- [tests/test_uncp_w1_reference_model.py](tests/test_uncp_w1_reference_model.py) — Attack tests for the reference model (72 tests).
- [Makefile](Makefile) — Verification targets (`verify-provenance`, `check-header`, `test-provenance`, `test-reference-model`, `check`, `test-sims`).
- [reviews/](reviews/) — Review snapshots, audits, and decisions (`reviews/uncp-v1-gate1/`, `reviews/uncp-v1-gate2/`, `reviews/wire-v1-gate1/`).

## Quickstart (verification)

Prerequisites: `gcc`, `make`, and `uv` (Python `3.15` managed by `uv`).

```bash
make check
```

Individual targets in [Makefile](Makefile):

```bash
uv run scripts/verify_wire_provenance.py
gcc -x c -std=c11 -Wall -Wextra -Werror -Wpedantic -fsyntax-only include/uncp_abi.h
uv run pytest -p no:cacheprovider tests/test_wire_v1_provenance.py -v
uv run pytest -p no:cacheprovider tests/test_uncp_w1_reference_model.py -v
make test-sims
```

Note: `_Static_assert` checks inside [include/uncp_abi.h](include/uncp_abi.h)
are enforced under C11 (`-std=c11` or newer). C99 and C++17 consumers
must verify layout via the C11 probe above.

## Documentation index

- **Protocol & ABI:** [uncp-v1.0.md](uncp-v1.0.md), [include/uncp_abi.h](include/uncp_abi.h), [docs/uncp-abi-provenance.json](docs/uncp-abi-provenance.json), [scripts/verify_wire_provenance.py](scripts/verify_wire_provenance.py).
- **Platform hardware:** [architecture-v0.1.md](architecture-v0.1.md), [spec.md](spec.md), [prd-prototype.md](prd-prototype.md), [sims/outputs/gate1-v2-report.md](sims/outputs/gate1-v2-report.md).
- **Licensing:** [LICENSE.md](LICENSE.md) and [REUSE.toml](REUSE.toml).

## MNCP vs UNCP

- **MNCP** is the proposed hardware platform (baseboard, Bridge
  Controller, compute module, memory array).
- **UNCP** is the vendor-neutral host-link wire protocol so independent
  silicon vendors can interoperate without reproducing the MNCP
  baseboard.

## Licensing

Separate tracks; see [LICENSE.md](LICENSE.md) and [REUSE.toml](REUSE.toml):

- `uncp-v1.0.md`, `spec.md`, `architecture-v0.1.md`, prose: `CC-BY-4.0`
- `Makefile`, `include/`, `docs/uncp-abi-provenance.json`, `scripts/verify_wire_provenance.py`, `scripts/uncp_w1_reference.py`, `tests/test_wire_v1_provenance.py`, `tests/test_uncp_w1_reference_model.py`: `Apache-2.0 OR MIT`
- Future schematics, PCB, and RTL (no files yet): `CERN-OHL-W-2.0` (intent)

# Licensing and Intellectual Property

MNCP/UNCP uses separate licensing tracks for specifications, software,
and hardware. Full license texts live in [LICENSES/](LICENSES/).

| Track | Paths | License | License file |
| --- | --- | --- | --- |
| UNCP v1.0 specification and MNCP prose | `uncp-v1.0.md`, `spec.md`, `architecture-v0.1.md` | CC-BY-4.0 | [LICENSES/CC-BY-4.0.txt](LICENSES/CC-BY-4.0.txt) |
| Active ABI header, manifest, build, and tooling | `Makefile`, `include/`, `docs/uncp-abi-provenance.json`, `scripts/verify_wire_provenance.py`, `tests/test_wire_v1_provenance.py` | Apache-2.0 OR MIT (dual) | [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt), [LICENSES/MIT.txt](LICENSES/MIT.txt) |
| Vendored AI agent skill (`castor`) | `.agents/skills/castor/` | MIT | [LICENSES/MIT.txt](LICENSES/MIT.txt) |
| Other vendored AI agent skills (tooling only; see [skills-lock.json](skills-lock.json)) | `.agents/skills/{designing-hardware-products,embedded-architect,embedded-developer,embedded-qa,fpga,physics-simulation}/` | LicenseRef-Third-Party-Agent-Skills | [LICENSES/LicenseRef-Third-Party-Agent-Skills.txt](LICENSES/LicenseRef-Third-Party-Agent-Skills.txt) |
| Future schematics, PCB, and RTL (no files yet) | — | CERN-OHL-W-2.0 (intent) | [LICENSES/CERN-OHL-W-2.0.txt](LICENSES/CERN-OHL-W-2.0.txt) |

Additional project prose (`README.md`, `INSTALL.md`, `LICENSE.md`,
and `reviews/` audit records) is likewise CC-BY-4.0.

Machine-readable path mapping is in [REUSE.toml](REUSE.toml).
Files that carry in-file `SPDX-License-Identifier` headers follow the same table (except `reviews/` audit records, where `REUSE.toml` uses `precedence = "override"` so quoted SPDX strings inside review logs/JSON are not treated as in-file headers); files without in-file headers (such as `Makefile`, JSON manifests, lockfiles, and prose documents) are covered by [REUSE.toml](REUSE.toml).

Provenance notes and automated consistency checks in this repository
are engineering controls, not legal IP clearance. Patent and
implementation rights beyond these copyright licenses are not granted
here and remain to be documented before manufacturer engagement.

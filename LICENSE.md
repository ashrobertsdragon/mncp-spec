# Licensing and Intellectual Property

MNCP/UNCP uses separate licensing tracks for specifications, software,
and hardware. Full license texts live in [LICENSES/](LICENSES/).

| Track | Paths | License | License file |
| --- | --- | --- | --- |
| UNCP v1.0 specification and MNCP prose | `uncp-v1.0.md`, `spec.md`, `architecture-v0.1.md`, `UNCP-NVMe.md` | CC-BY-4.0 | [LICENSES/CC-BY-4.0.txt](LICENSES/CC-BY-4.0.txt) |
| Active ABI header, manifest, build, and tooling | `Makefile`, `include/`, `docs/uncp-abi-provenance.json`, `scripts/verify_wire_provenance.py`, `tests/test_wire_v1_provenance.py` | Apache-2.0 OR MIT (dual) | [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt), [LICENSES/MIT.txt](LICENSES/MIT.txt) |
| Quarantined legacy UNCP v0.2/v0.3 spec and vendor guide | `legacy-nvme-tainted/uncp-v0.2.md`, `legacy-nvme-tainted/uncp-v0.3.md`, `legacy-nvme-tainted/docs/vendor-implementation-guide.md` | LicenseRef-Community-Spec-1.0 | [LICENSES/LicenseRef-Community-Spec-1.0.txt](LICENSES/LicenseRef-Community-Spec-1.0.txt) |
| Quarantined legacy software, runtime, and tests | `legacy-nvme-tainted/{Makefile,include,runtime,backends,conformance,device,examples,fuzz,scripts,sdk,tests}/` | Apache-2.0 OR MIT (dual) | [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt), [LICENSES/MIT.txt](LICENSES/MIT.txt) |
| Quarantined legacy Linux kernel driver | `legacy-nvme-tainted/driver/linux/` | GPL-2.0-only | [LICENSES/GPL-2.0-only.txt](LICENSES/GPL-2.0-only.txt) |
| Quarantined legacy QEMU device model | `legacy-nvme-tainted/qemu/` | GPL-2.0-or-later | [LICENSES/GPL-2.0-or-later.txt](LICENSES/GPL-2.0-or-later.txt) |
| Vendored AI agent skill (`castor`) | `.agents/skills/castor/` | MIT | [LICENSES/MIT.txt](LICENSES/MIT.txt) |
| Other vendored AI agent skills (tooling only; see [skills-lock.json](skills-lock.json)) | `.agents/skills/{designing-hardware-products,embedded-architect,embedded-developer,embedded-qa,fpga,physics-simulation}/` | LicenseRef-Third-Party-Agent-Skills | [LICENSES/LicenseRef-Third-Party-Agent-Skills.txt](LICENSES/LicenseRef-Third-Party-Agent-Skills.txt) |
| Future schematics, PCB, and RTL (no files yet) | — | CERN-OHL-W-2.0 (intent) | [LICENSES/CERN-OHL-W-2.0.txt](LICENSES/CERN-OHL-W-2.0.txt) |

Additional project prose (`README.md`, `INSTALL.md`, `LICENSE.md`,
`docs/transport-review.md`, `docs/transport-candidate-v1.md`,
`legacy-nvme-tainted/README.md`, `legacy-nvme-tainted/docs/model-graph-audit.md`,
`legacy-nvme-tainted/docs/partner-brief.md`, `legacy-nvme-tainted/docs/stage2c-plan.md`,
`legacy-nvme-tainted/docs/stage2c-verification-report.md`,
`legacy-nvme-tainted/docs/traceability-matrix.md`,
`legacy-nvme-tainted/examples/minimal/README.md`, and `reviews/` audit records) is likewise CC-BY-4.0.

Machine-readable path mapping is in [REUSE.toml](REUSE.toml).
Files that carry in-file `SPDX-License-Identifier` headers follow the same table (except the three read-only quarantined legacy specs, whose legacy `Community-Spec-1.0` headers are overridden via `REUSE.toml` `precedence = "override"` to `LicenseRef-Community-Spec-1.0`, and `reviews/` audit records, where `REUSE.toml` uses `precedence = "override"` so quoted SPDX strings inside review logs/JSON are not treated as in-file headers); files without in-file headers (such as `Makefile`, JSON manifests, lockfiles, and prose documents) are covered by [REUSE.toml](REUSE.toml).

Provenance notes and automated anti-cribbing checks in this repository
are engineering controls, not legal IP clearance. Patent and
implementation rights beyond these copyright licenses are not granted
here and remain to be documented before manufacturer engagement.

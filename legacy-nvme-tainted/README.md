<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Quarantined Legacy UNCP v0.2 / v0.3 Files (`legacy-nvme-tainted/`)

All files in this directory are quarantined legacy UNCP v0.2/v0.3 artifacts whose wire protocol shares substantial register, queue, completion, and scatter-gather details with NVMe (documented in [UNCP-NVMe.md](../UNCP-NVMe.md) and [transport-review.md](../docs/transport-review.md)).

They are preserved strictly for historical provenance, audit traceability, and structural anti-cribbing comparison. They are **not** active build targets, **not** recommended interoperability targets, and **must not** be copied into the ground-up `UNCP-W1` protocol (`uncp-v1.0.md`, `include/uncp_abi.h`, `docs/uncp-abi-provenance.json`).

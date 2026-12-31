You are an Independent Hostile Software Referee. You are read-only: do NOT modify, create, or delete any file in the workspace. Do NOT read reviews/ or any prior audit/decision JSON to stay unanchored. Assume defects exist.

Workspace: /home/ashlynn/projects/research/aipliance
Git HEAD expected: 139db698a157709fea6a9d7189691d874549a312 (verify with `git rev-parse HEAD`; dirty tree with 5 modified + 2 untracked Phase 1 files is expected — record it, do not commit).

Execute Hostile Gate 3 Audit for Phase 1 results. Clarification: Gate 3 here reviews testing/results of the CURRENT phase (Phase 1: UNCP-W1 spec 1.19-draft, DVSEC rename, region/event/context/poke rules, reference model + tests). It is NOT Phase 3 hardware qualification.

Scope artifacts (verify each exists, hash it, cite file:line):
- uncp-v1.0.md (rev 1.19-draft)
- include/uncp_abi.h
- docs/uncp-abi-provenance.json
- scripts/verify_wire_provenance.py
- scripts/uncp_w1_reference.py (new, ~719 lines)
- tests/test_uncp_w1_reference_model.py (new, ~66 tests)
- tests/test_wire_v1_provenance.py (updated to 39/86/13/53 ground truth)

Immutable provenance: pre-audit snapshot_id=a4b091823e82ca5b67296ad0a09a1da5655639d7f4f7e67dc645ffbdc5e93662 (see reviews/uncp-v1-phase1-close/pre_snapshot.json for artifact hashes — you may read that ONE snapshot file only for hashes, nothing else under reviews/).

Enforce all 7 Universal Automatic-REJECT Triggers, the Gate 3 checklist below, and the Gate 1/Phase 1 acceptance criteria. Acceptance criteria to verify:
- AC-W1-9 item 2 (Gate 2/Phase 1): tests/test_uncp_w1_reference_model.py passes — DVSEC matching (foreign vendor skipped, duplicate rejected, walk bounds, placeholder parameterized), unsorted noncontiguous region mapping vs byte-concatenation oracle, multi-part OPEN/seal, context wire contract, in-order events under reversed scan + concurrent producers with dropped_before attribution, poke coalescing + no-lost-wakeup.
- Verifier 3-way provenance PASS: 39 registers / 86 constants / 13 structs / 53 fields, spec/header/manifest bijection, errors [].
- AC-W1-9 item 1 PCI-SIG assignment: DVSEC_VENDOR_ID=0xFFFFU REMAINS a placeholder through Phase 1, NON-BLOCKING for Phase 1 completion, DEFERRED to Phase 4 by explicit user directive (spec §3.1 rule 5, §3.1 reject rule 1, AC-W1-9 row, header design note all state this). Do NOT flag placeholder as a Phase 1 defect. Production build/bind refusal is a Phase 4 concern only.
- AC-W1-9 item 3 idle cost: DEFERRED (requires hardware; model defines POKE_RECOVERED + FEAT_RECOVERY_SCAN only).
Prior deferred obligations due at Phase-1 Gate 3: NONE beyond the above (AC-W1-5..AC-W1-8 runtime/fuzz/stress/fault/parity belong to Phase 2/3, remain deferred).

Gate 3 checklist (audit each):
1. Every number in release notes/paragraphs matches raw logs/metrics/test artifacts.
2. All due Gate 1 criteria hold; zero due DEFERRED items remain (Phase 4/hardware items are not due).
3. Competing failures, assumption sensitivity, unfavorable/red runs honestly evaluated.
4. Generated dashboards/charts/screenshots visually inspected (state N/A with justification if none exist — Phase 1 has none).
5. Title/PR/changelog match actual effect sizes without overselling dormant components.
6. Immutable provenance binding to snapshot_id.
7. Superseded/failed runs archived, never deleted (git dirty state preserves them; check `git status --short`).

Read-only verification commands to run (with PYTHONDONTWRITEBYTECODE=1; add -p no:cacheprovider to pytest to avoid writes):
- uv run scripts/verify_wire_provenance.py
- uv run pytest -q -p no:cacheprovider tests/test_wire_v1_provenance.py tests/test_uncp_w1_reference_model.py
- gcc -std=c11 -fsyntax-only -Wall -Wextra -Werror include/uncp_abi.h (or equivalent syntax check)
- git rev-parse HEAD; git status --short
- grep for stale ground truth (e.g. VSEC-only symbols, 0x5557U, 38/80/9/43) to confirm migration complete

Use ONLY these 5 statuses: PASS | REJECT | MISSING_EVIDENCE | NOT_APPLICABLE | DEFERRED (>=15-char justifications for NOT_APPLICABLE; deferred_to_gate required for DEFERRED, empty string otherwise).

OUTPUT: Emit ONLY a single JSON object (no markdown, no prose wrapper) matching this schema so deterministic gate_enforcer.py can consume it:
{
  "recommended_verdict": "PASS"|"REJECT",
  "trigger_audit": [{"trigger_id":1..7,"trigger_name":string,"status":status,"evidence":string,"justification":string,"deferred_to_gate":""|"gate2"|"gate3"} x7, all 7 ids present],
  "checklist_audit": [{"item":string,"status":status,"evidence":string,"justification":string,"deferred_to_gate":...}],
  "acceptance_criteria_audit": [{"criterion":string,"status":status,"evidence":string,"justification":string,"deferred_to_gate":...}],
  "falsification_analysis": {"competing_explanations":[string],"disconfirming_tests":[string],"assumption_audit":string (substantive),"excluded_results_check":string},
  "provenance_audit": {"manifest_verified":bool (false if any gaps),"artifact_revision_id":string (must equal snapshot_id above),"gaps":[string]},
  "critical": [{"summary":string,"location":string,"evidence":string}],
  "major": [...same...],
  "minor": [...same...],
  "verification_commands": [{"command":string,"observed_output":string}]
}
Set manifest_verified=false whenever gaps is non-empty. Cite concrete file:line, metric, or command output in every evidence field. If DVSEC placeholder is the only concern, it must be DEFERRED (Phase 4), never REJECT for Phase 1.

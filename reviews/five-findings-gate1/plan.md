# Five-findings fix plan v2 (Gate 1 — plan only, no code yet)

## Scope and file set
Fix the five reported majors against clean HEAD `cfe470d5a57f4676d4e760559ed6edb890c0b849`.
Touched set (8 files, enumerated): `uncp-v1.0.md`, `include/uncp_abi.h`,
`docs/uncp-abi-provenance.json`, `scripts/uncp_w1_reference.py`,
`tests/test_uncp_w1_reference_model.py`, `README.md`, `Makefile`, `REUSE.toml`.
Gate 1 covers this plan and current spec text only. No code edits under Gate 1.
Provenance binding is the manifest at `reviews/five-findings-gate1/pre_snapshot_final2.json`; the pins below are authoritative and must match it.

## Proposed changes with verbatim targets
- M1 (spec `uncp-v1.0.md:236` step 3): replace the `outstanding`-in-loop rule with:
  "At the beginning of each pass it snapshots `required = (int32_t)(poke_seq - claimed_total)`. While `required > 0`, it scans `slot_tbl` from a rotating cursor, claims each unclaimed `REQUEST` slot (`claimed_total += 1`, `required -= 1`), and stops as soon as `required` reaches `0`. Pokes arriving mid-pass update `poke_seq` but do not change the current pass's `required`; after the pass the device starts another pass whenever `(int32_t)(poke_seq - claimed_total) > 0`. If a complete pass over `slot_count` slots ends with its snapshot `required > 0`, the host broke rule 1; the device enters `UNCP_W1_DEV_STATE_FAULT`."
  Wrap stays signed 32-bit; cursor restarts at `last_claimed + 1`; recovery scan (`uncp-v1.0.md:239`) composes because `claimed[]` bits prevent double-claim and a poke covering a recovery-claimed slot yields `outstanding <= 0`.
  Model: `scripts/uncp_w1_reference.py:PokeDevice.service` loops passes with snapshot; add hook param for the regression test only.
- M2 (spec `uncp-v1.0.md:291`): replace attribution paragraph with:
  "The host keeps `drops_accounted`, the sum of consumed `dropped_before` values. A gap with `dropped_before < 0xFFFFU` is exact; `0xFFFFU` is a lower bound of at least `65535` drops in that gap. While `D < UINT32_MAX`, `D` is the exact aggregate and `D - drops_accounted` is tail drops plus unrepresentable excess above `65535` per saturated gap. The per-gap split across two or more saturated gaps is not reconstructible (gaps `70000` and `80000` both report `65535` with `D = 150000`). Once `D` saturates exact accounting ends."
  Header + manifest identical reword for `dropped_before` design note:
  "Pins each drop gap to its position in the delivered sequence without consuming sequence numbers; 0xFFFF is a lower bound and the BAR0 dropped counter supplies the exact aggregate."
- M3: spec `uncp-v1.0.md:262` already requires per-extent checks before token lookup, so spec is unchanged; fix is code-only in `scripts/uncp_w1_reference.py:RegionTable.extend` to validate `dma_addr != 0`, `byte_len > 0`, overflow before `regions.get(token)`, then run full `_validate_extents`.
- M4 (spec-only): §3.5 step 5 appends "A successful unregister establishes region-specific DMA quiescence for that token's extents: with `refcount == 0` at removal the device holds no outstanding DMA to them and starts none afterwards, so the host may reclaim those pages without full session quiescence." §3.9 step 3 changes "all registered regions" to "all still-registered regions" and adds "Successfully unregistered regions are exempt: per §3.5 step 5 a successful `UNCP_W1_KIND_REGION_UNREGISTER` already establishes region-specific quiescence, so those extents may be reclaimed without full session quiescence." Endpoint translation-alias risk is out of scope for the wire contract; host IOMMU revocation remains the alias remedy per §3.9.
- M5: `README.md:22` becomes "`0x0100..0x04FF` blocks, `0x0000..0x00FF` reserved zero, 39 registers, 86 constants, 13 structs, 53 fields, 66 `_Static_assert`s" (66 = 13 sizeof + 53 offsetof; `grep -c` shows 67 because `include/uncp_abi.h:7` mentions the token in prose). `Makefile:14` becomes `check: verify-provenance check-header test-provenance test-reference-model` with new `test-reference-model` target running the reference suite. README layout adds `scripts/uncp_w1_reference.py` and `tests/test_uncp_w1_reference_model.py` (72 tests); licensing line and `REUSE.toml:9` add `scripts/uncp_w1_reference.py`.

## Falsifiable requirements with sweeps
- R1: 2-slot interleaving claims 2, fault false. Sweep `slot_count` in {2, 8, 4096}, wrap case `poke_seq = claimed_total = 0xFFFFFFFE` + 4 publishes, coalesced 5-publish single poke, unmatched poke still faults.
- R2: 70000 → `dropped_before 0xFFFF`, `D 70000`, accounted `65535`, unattributed `4465` as excess; 65536 → unattributed `1` with zero tail; 70k+80k → both `0xFFFF`, `D 150000`, unattributed `18930`, per-gap split unknowable. Sweep `N` in {1, 4, 16}, concurrent 8 producers x 400 commits, unsaturated gaps stay exact.
- R3: `extend(0xDEAD, [dma 0])` and wire `pack_region_extend_req(0xDEAD, [dma 0])` both `OUT_OF_RANGE`; valid OPEN extend succeeds; ACTIVE extend stays `BAD_REGION`.
- R4: byte-compare both exemption sentences; no residual "all registered regions" prohibition; still-registered regions still gated.
- R5: `make check` runs all four targets; counts match header (`39` REG defines, `125` total macros, `66` asserts) / manifest / spec §3.10.

## Competing hypotheses, negatives, leakage barrier (full text, no external refs)
- H-alt-1: race is host misuse, not device bug. Refutation: rule-1-compliant pokes (slot stored, wmb, poke) still fault when the second poke lands mid-pass; R1 kills it.
- H-alt-2: per-event cumulative counter required. Rejection: ABI freeze favors weakened aggregate-exact/lower-bound guarantee; no struct change.
- H-alt-3: token-first intended. Refutation: `uncp-v1.0.md:262` orders per-extent checks before token lookup; R3 kills token-first.
- H-alt-4: full-session quiesce always required. Refutation: `refcount == 0` at removal plus tombstone means no outstanding and no future DMA to those extents; R4 plus N4b kills over/under-exemption.
- H-alt-5: README non-normative. Rejection: counts gate conformance tooling; R5 kills drift.
- Wrap alias: `(int32_t)` wrap mishandled. Refutation: R1 wrap case `0xFFFFFFFE` + 4 must claim 4.
- Recovery alias: recovery-claimed slot double-counted. Refutation: `claimed[]` bit prevents double-claim; R1 plus existing recovery test kills it.
- Saturation alias: saturated excess misread as tail. Refutation: 65536 case pins excess-before-delivery; R2 kills it.
- N1: unmatched poke faults after full pass. N2: unsaturated gaps exact; `D == UINT32_MAX` ends exactness. N3: valid OPEN extend succeeds; ACTIVE extend stays `BAD_REGION`. N4: still-registered regions still require quiesce/FLR/IOMMU. N4b (safety): `refcount > 0` unregister returns `BUSY` and pages stay pinned. N5: header/manifest drift fails verifier.
- Hook isolation: `between_reads` defaults `None`; production `service()` calls use no hook; hook fires only inside the test's pass loop and changes no device state except via explicit host publish.
- Zero-leakage: deterministic paths require identical behavior; oracle `_oracle` (`tests/test_uncp_w1_reference_model.py:218`) is independent byte-concatenation over `UNSORTED` (`:173-177`) and `_scattered_pages` (`:301`, seed 2026); drop/region fixtures are fixed counts; `170` adversarial provenance mutations plus order-swap tests guard circularity.
- Fixtures: `UNSORTED` 3 extents (`:173-177`), `_oracle` (`:218`), `_scattered_pages` (`:301`, seed 2026), `_device_with` (`:469`), drop counts 65536/70000/80000, `TEST_VENDOR 0x1234` (`:25`).
- Four new tests by name: `test_poke_arriving_mid_pass_does_not_fault`, `test_extend_validates_extents_before_token_lookup`, `test_single_saturated_excess_is_not_a_tail_drop`, `test_two_saturated_gaps_are_indistinguishable_per_gap`. Baseline is 54 test functions / 68 collected cases (parametrization) + 171 wire cases; after: 58 functions / 72 cases.

## Reproducibility and archival (pinned)
- git HEAD `cfe470d5a57f4676d4e760559ed6edb890c0b849` (binding manifest is the latest `pre_snapshot_final*.json` in this dir; tree is dirty only by untracked `reviews/five-findings-gate1/` review files).
- `uv.lock` sha `92205534ac9bb1775d3cec3d4583c19ffe45cd190dc6c76cde33be1a7653c4fa`, `pyproject.toml` sha `0f600647f34baf9a72d4bac596adbf60150b6cead3a326357bdffaf86466d5bc`.
- `gcc 16.2.1`, flags `-std=c11 -O2 -Wall -Wextra -Werror` (probe uses `-std=c11 -Wall -Wextra -Werror -Wpedantic -fsyntax-only`).
- Counts: `grep -c "#define UNCP_W1_"` = 125 UNCP macros (126 `#define` incl `UNCP_ABI_H` guard); `grep -c "#define UNCP_W1_REG_"` = 39; `_Static_assert` = 66 (67 `grep -c` incl prose mention at `include/uncp_abi.h:7`); reference tests 54 functions / 68 cases; wire 171 cases.
- Seeds: `2026` fixed; determinism criterion identical behavior on deterministic paths.
- Commands: `make check`, `make verify-provenance`, `make check-header`, `uv run pytest -p no:cacheprovider tests/test_wire_v1_provenance.py -q`, `uv run pytest -p no:cacheprovider tests/test_uncp_w1_reference_model.py -q`.
- Archive-only under `reviews/five-findings-gate1/archive/`, `reviews/five-findings-gate2/archive/`, `reviews/five-findings-gate3/archive/`; never delete red runs.

## Gate 1 acceptance criteria
- AC-FIX-1..5, AC-REPRO as v1, with this v2 supplying verbatim sentences, pinned values, sweep matrix, leakage barrier, 4 test names, 8-file enumeration, and Makefile line.
- Gate 2 executes code + `make check` (provenance 0 errors, wire 171, reference 72). Gate 3 reruns and byte-compares release numbers.

# Gate 2C independent review of UNCP v0.3

**Calder · December 26, 2026 · aipliance at `c7c3fb9` · C0–C9**

**Verdict — Conditional pass. Hold the vendor SDK freeze.** I agree with most of Pax’s coverage findings. Two issues change the release decision. The public capability query returns different answers across transports, and the successful inference experiment uses a different CPU reference from the one specified in the locked plan.

The evidence supports continuing with this architecture. I recommend a focused C10 corrective pass. The existing gate decisions and failed experiments should remain available as the historical record.

## 1. Major — The compact support query returns incorrect capability bits

I instrumented a temporary copy of [the C3 guest parity test](../tests/guest/test_c3_parity.c) and ran the same public `uncp_query_op_support()` calls through IPC and a Linux 6.8 QEMU guest using DRM. I used FP32 source, destination and accumulation, INT32 position IDs for RoPE, FP32 weights elsewhere, and zero operation flags. All eight calls returned success.

| Operator | IPC | QEMU DRM |
| --- | --- | --- |
| GEMM | `0x0B` | `0x0F` |
| RoPE | `0x0B` | `0xFF` |
| SDPA | `0x1B` | `0x0F` |
| RMSNorm | `0x0B` | `0x03` |

[UNCP v0.3](../uncp-v0.3.md), line 501, defines the meaning of each bit in the compact `0x0C` response. [The DRM transport](../runtime/uncp_transport_drm.c), lines 122–145, substitutes the operator-specific feature bits from a `0x0D` descriptor. A caller interpreting bit 4 as specified would infer paged KV support for RoPE and miss it for SDPA. The RoPE response also sets reserved bits.

Pax identified the dropped flags and rated the issue low. The discrepancy occurs even with zero flags. Separately, [IPC](../runtime/uncp_transport_ipc.c) forwards the flags in `cdw12`, but [the emulator](../device/uncp_pci_dev.c), lines 1078–1085, ignores them when computing the mask.

The existing C3 test checks `uncp_query_op_caps()`. That explains how transport parity passed. [The ggml backend](../backends/ggml-uncp/ggml-uncp.cpp), around line 2453, also uses the descriptor query, so this defect does not invalidate the SmolLM2 results.

**Closure.** Return the specified compact mask on both transports. Test both against independently defined expected values for supported and unsupported dtype combinations, operation flags, activation types and elementwise suboperations. Include reserved-bit checks. Agreement between transports alone cannot detect a shared mistake.

## 2. Major — The successful inference comparison answers a different question

[The Stage 2C plan](../docs/stage2c-plan.md), section 3.3, line 149, requires the CPU and UNCP runs to use the same GGUF SHA-256. I verified that requirement in the locked plan at `449b809` and in the reviewed revision.

The successful C5 experiment uses Q8_0 weights on UNCP and a separate FP32 GGUF on the CPU. The CPU’s ordinary Q8 path also quantizes activations. UNCP multiplies the dequantized weights by FP32 activations. An FP32 reference is a defensible way to isolate the numerical behavior of the intended arithmetic.

I verified both model hashes and independently unpacked the source weights. **All 134,515,008 values across 211 Q8_0 and 61 FP32 tensors matched the FP32 reference bit-for-bit after dequantization.**

I also recomputed the metrics from the [archived same-GGUF comparison](stage2c-c5/runs/20261222T144514Z_p1_qa/) over four rows of 49,152 logits each.

| Metric | Same-GGUF result | Planned threshold |
| --- | ---: | ---: |
| Minimum cosine similarity | 0.99897486 | ≥ 0.9999 |
| Maximum forward KL divergence | 0.00476371 | ≤ 0.0005 |
| Greedy top-1 matches | 4/4 | 157/160 for the full suite |

The maximum KL divergence reached 9.5 times the limit. The four-row sample establishes a numerical failure on those inputs. It cannot establish a full-suite top-1 rate.

The [C5 report](stage2c-c5/c5_parity_report.json) discloses the difference and preserves the failed comparison. The unresolved issue is how the gate counts that result.

**Closure.** Record two distinct outcomes. Mathematical parity against the exact FP32 reference passes the archived 160-row campaign. Upstream same-GGUF execution misses the numerical limits in the four-row diagnostic. Either meet the original criterion or explicitly amend it with the rationale, decision date, and retained original result. Keep both comparisons in future reports.

## 3. Medium — The removal test can pass without outstanding work

I instrumented [the driver’s removal path](../driver/linux/uncp_accel.c) to count active requests and DMA mappings after setting the dead flag and before aborting requests. Three QEMU runs produced the following observations.

| Run | Active requests | Active mappings | Drained IRQs | Post-quiescence IRQs | Leaked mappings |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 1 | 0 | 0 |
| 2 | 0 | 0 | 0 | 0 | 0 |
| 3 | 1 | 1 | 1 | 0 | 0 |

All three passed. Two exercised outstanding work and cleaned up successfully. The second did not establish mid-flight behavior. [The guest](../tests/guest/test_uncp_driver.c), around line 937, prints its ready marker before entering the submission loop. [The host runner](../scripts/vm/run_qemu_c2.py) triggers removal on that marker.

I also strengthened the guest’s SIGKILL checks in a temporary copy. I required a valid child acknowledgment, successful signal delivery, and confirmation from the wait status that SIGKILL terminated the child. All 100 cycles passed. Active contexts and mappings returned to zero, and all device memory was available.

**Closure.** Synchronize removal with a confirmed outstanding request and assert that condition in the test. Retain the stronger child checks. Report drained interrupts separately from interrupts observed after quiescence. Physical link-down timing remains a hardware qualification question.

## 4. Medium — The evidence does not support automatic NTK or Llama-3 fallback

Pax inferred CPU fallback from the absence of named branches in `plan_rope_op()`. The pinned llama.cpp converter emits a frequency-factor tensor for Llama-3. The backend accepts that representation. A fixed NTK transformation can also be represented through an adjusted frequency base.

I added two synthetic cases to a temporary copy of [the C4 backend test](../tests/test_c4_rope_and_caps.cpp). Both executed through UNCP. At positions starting at 128, the NTK-equivalent case had maximum absolute error 0.00002372 against ggml-cpu. The Llama-3 frequency-factor case reached 0.00001709. Both passed the existing 0.00005 tolerance. These tests establish operator behavior only. Full flagship-model execution remains unverified.

### Long-context numerical accuracy

I repeated the backend comparison with eight positions spaced 17 tokens apart, starting at 32,768 and 131,072. The disagreement exceeded the C4 tolerance. I then compared both implementations with an independent FP64 calculation using the same inputs and the original unscaled and truncated YaRN cases.

| Starting position | Case | ggml-cpu maximum absolute error | UNCP maximum absolute error |
| ---: | --- | ---: | ---: |
| 32,768 | Unscaled | 0.00378068 | 0.000000229186 |
| 32,768 | Truncated YaRN | 0.00459565 | 0.000000323321 |
| 131,072 | Unscaled | 0.0123912 | 0.000000228649 |
| 131,072 | Truncated YaRN | 0.0160056 | 0.000000310062 |

In the last case, the CPU’s maximum error was about 51,600 times UNCP’s. This particular fixture supports retaining FP64 angle calculations. The ratio is specific to the tested inputs and says nothing about throughput or model-wide accuracy.

**Closure.** Preserve the NTK-equivalent and Llama-3 fixtures, the high-position inputs and the independent FP64 calculation. Report upstream agreement and mathematical accuracy separately. Investigate discrepancies before adjusting tolerances.

## 5. Other findings from Pax’s review

- **RoPE mutation coverage.** The ten existing mutation sites predate scaled RoPE. C5 changes a configuration parameter and detects a logit change. Add targeted mutations of the Llama-3 blend and YaRN ramp, plus the independent reference vectors called for by AC-C0-2. The checked-in C0 loop tests all five dtypes at offsets 0 and 131,072, with FP32 alone at 127 and 32,768. My expanded run covered all five at all four offsets and passed.
- **Fuzzing.** The archived five targets completed one million executions each with zero recorded crashes. The SGL target added zero units to its 13-file corpus. The DRM target added four and exercises classification and validation only. Measure which intended behaviors the existing structured inputs reach before interpreting corpus growth as coverage.
- **ThreadSanitizer.** [The hardening runner](../scripts/security/run_c6_hardening.py), lines 338–359, instruments libuncp and both transport source files in the concurrency binary. Pax understated this coverage. The test executes the IPC pool workload. Live DRM and ggml concurrency remain unverified under TSan.
- **Cross-architecture coverage.** The archived AArch64 and RISC-V runs match on the 20 GEMM values in the vertical slice. Wider conformance and physical weak-memory behavior remain open.
- **Null checks.** Both transport submission wrappers copy `*in_sqe` before checking the pointer. Move the copy below the guard. The reviewed public wrappers supply valid pointers.
- **Saved reports.** Default C5 and C6 tests can reuse persisted reports. Require fresh evidence for release qualification and distinguish it from ordinary regression checks.
- **Gate record.** The [verification report](../docs/stage2c-verification-report.md) still labels C9 pending. Its [final decision](stage2c-c9/final_decision.json) records PASS, six minor findings and no deferred obligations. All C0–C9 decision files record PASS.

## Independent verification and limits

The unmodified repository suite completed in one isolated run on ashperiment with **96 passed in 258.26 seconds**. This included live Docker image checks, QEMU guest integration, driver and transport tests, the ggml backend suite, perturbed-environment SDK rebuilds and clean-room SDK verification. The archived C4 total of 1,426 covers the selected upstream cases, including a restricted matrix-multiplication shape filter.

I separately reran two-layer QEMU DRM inference. All four greedy predictions matched with zero compute fallback across 192 operations. The model hashes, metrics, operator counts and plugin statistics matched the [archived QEMU report](stage2c-c5/c5_qemu_2layer_report.json). A fresh four-token, 30-layer IPC arithmetic run matched all four predictions with zero compute fallback across 2,544 operations.

I checked the archived full IPC result of 160/160 top-1 matches, minimum cosine 0.9999992678, maximum KL 0.0000043564 and zero compute fallback across 101,760 operations. I did not rerun the entire 160-token campaign or the full C6 sanitizer and five-million-execution fuzzing campaign. The additional probes ran in temporary copies. Their results are recorded here, and the probes have yet to be incorporated into the repository.

## Recommended C10 sequence

1. Correct and independently test the compact capability query on both transports.
2. Resolve the C5 baseline decision and record separate mathematical and upstream comparisons.
3. Make mid-flight removal deterministic and enforce the stronger SIGKILL checks.
4. Preserve the extended RoPE tests and add independent reference vectors and targeted mutations.
5. Close the remaining coverage and defensive-programming items, and reconcile the C9 ledger.
6. Regenerate live evidence, rebuild the SDK, and obtain independent acceptance against the revised, explicit criteria.

The software stack demonstrated real model execution through the emulated device and Linux driver. The two major findings warrant a release hold. Nothing in this review warrants restarting Stage 2C.

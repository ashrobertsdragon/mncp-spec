# Sim 5 (ATX Power Delivery & PDN `di/dt` Load-Transient Model) — Adversarial Audit Summary

**Target files:** `sims/configs/pdn_params.toml` (Rev 2.2), `sims/sim_pdn.py` (Rev 2.2), `tests/test_sim5_pdn.py` (Rev 2.2)  
**Verification:** `uv run pytest -v` — **20/20 passed** in 82.10s (`tests/test_sim5_pdn.py`: 2/2 passed); `uv run sims/sim_pdn.py` exited with code 0.

---

## Rev 2.2 Refactoring (Eliminating Memory vs. Phase-Count Confounders)

In Rev 2.1, `npu_tdp_w`, `n_phases`, and `mem_fed_by_aux_pcie` varied simultaneously across a single 7-row scenario table, confounding memory power/connector comparisons with core VRM phase sizing. Rev 2.2 separates Sim 5 into two controlled, orthogonal experiments:

1. **Experiment A — Controlled 1:1 Memory & Connector Power Matrix (`npu_tdp_tiers` × `memory_configs` × `feed_mode`):**
   - Evaluates matched bus widths (`512-bit`: `8ch-DDR5-RDIMM`, `8ch-MRDIMM-8800`, `4x-SOCAMM2-LP5X`; `768-bit`: `12ch-DDR5-RDIMM`, `12ch-MRDIMM-8800`, `6x-SOCAMM2-LP5X`; plus `1024-bit`: `8x-SOCAMM2-LP5X`) at **both** `250 W` (1x EPS) and `350 W` (2x EPS) NPU TDP.
   - Evaluates **both** `atx24_only` and `aux_12v_mem_feed` (dedicated Aux PCIe 8-pin 24 A memory feed) across **three distinct physical 12V connector domains** (`ATX 24-pin`, `EPS 8-pin`, `Aux PCIe 8-pin`).
   - Derives `VDDQ_MEM_IO` per memory interface (`1.1 V` DDR5/MRDIMM vs. `0.5 V` LPDDR5X/SOCAMM2) rather than a flat 8% of NPU TDP.
2. **Experiment B — Independent NPU Core PDN Sizing Matrix (`npu_tdp_tiers` × `vrm_phase_tiers`):**
   - Sweeps `{250 W, 350 W}` × `{12, 16, 20}` phases independently of DRAM choice, with bulk decoupling scaled proportionally to phase count (`c_bulk * (n_ph / 16)`, `r_esr_bulk / (n_ph / 16)`) while keeping socket-cavity MLCC fixed.

---

## Adversarial Audit Findings & Fixes Applied

### Rev 2.0 -> Rev 2.1
1. **Remote-Sense Node Placement:** Moved feedback sensing from `v_m` (behind `r_esr_mlcc`) to `v_board`, eliminating artificial `r_m * c_m` lag and restoring MLCC capacitance monotonicity.
2. **5×5 Piecewise-LTI Backward Euler Solver & PWM Clamp:** Replaced slow `solve_ivp` with exact 5×5 piecewise-LTI Backward Euler + `[0, 12] V` PWM saturation clamp.
3. **Load-Release Overshoot + `f_sw_khz` Coupling + 5VSB & Per-Phase Checks:** Added 2-phase (`idle -> peak -> decode`) waveform tracking, `f_sw_khz` ripple/gain scaling, and `5VSB` / DrMOS continuous current checks.

### Rev 2.1 -> Rev 2.2 (Including Post-Audit Fixes)
4. **Unconfounded Two-Experiment Structure:** Split confounded scenarios into Experiment A (`28` rows) and Experiment B (`6` rows), removed duplicate `core_tdp_frac` and `vrm_core_eff` TOML keys, and enforced 3-domain current conservation (`i_atx24 + i_eps + i_aux_mem == i_12v_total`).
5. **PSU Optimal Load-Window Selection Fix:** Fixed `eval_atx_power_budget` so `optimal_load_frac_low` (`0.45`) is checked across all PSU tiers first before falling back to `<= optimal_load_frac_high`.
6. **Calibration Bulk-Scaling Guard:** Applied `cal_scale = cal_n_ph / ref_phases` in the calibration loop so non-16-phase benchmarks remain dimensionally consistent.
7. **Finer Time-Step Discretization:** Increased `n_steps` from `800` to `1600` (`dt = 50 ns` over `80 us`) to halve Backward Euler numerical damping, and added explicit 3-domain current conservation assertions in `tests/test_sim5_pdn.py`.

---

## Observed Rev 2.2 Results (`uv run sims/sim_pdn.py`)

### Calibration
- `VR14-SVI3-200A-Step`: Predicted droop = **39.04 mV** (target range `[20.0, 45.0]` mV, measured `32.0` mV) -> **PASS**

### Experiment A: Controlled 1:1 Memory & Connector Power Matrix
| Tier | Memory Config | Bus | Mem (W) | VDDQ (W) | P_sys (W) | ATX24-only Util | ATX24-only OK | Aux-12V ATX24 | Aux-12V AuxPCIe | Aux-12V EPS | Aux-12V OK |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `250W` | `8ch-DDR5-RDIMM` | 512b | 88.0 | 16.0 | 416.3 | 102.9% | **False** | 52.5% | 33.6% | 75.9% | **True** |
| `250W` | `8ch-MRDIMM-8800` | 512b | 156.0 | 19.2 | 494.5 | 143.6% | **False** | 54.3% | 59.5% | 75.9% | **True** |
| `250W` | `4x-SOCAMM2-LP5X` | 512b | 28.0 | 7.2 | 340.6 | 63.5% | **True** | 47.5% | 10.7% | 75.9% | **True** |
| `250W` | `12ch-DDR5-RDIMM` | 768b | 132.0 | 24.0 | 473.4 | 132.6% | **False** | 57.1% | 50.4% | 75.9% | **True** |
| `250W` | `12ch-MRDIMM-8800` | 768b | 234.0 | 28.8 | 590.8 | 193.8% | **False** | 59.8% | 89.3% | 75.9% | **True** |
| `250W` | `6x-SOCAMM2-LP5X` | 768b | 42.0 | 10.8 | 360.0 | 73.6% | **True** | 49.5% | 16.0% | 75.9% | **True** |
| `250W` | `8x-SOCAMM2-LP5X` | 1024b | 56.0 | 14.4 | 379.3 | 83.6% | **True** | 51.6% | 21.4% | 75.9% | **True** |
| `350W` | `8ch-DDR5-RDIMM` | 512b | 88.0 | 16.0 | 519.1 | 110.9% | **False** | 60.5% | 33.6% | 53.2% | **True** |
| `350W` | `8ch-MRDIMM-8800` | 512b | 156.0 | 19.2 | 597.4 | 151.6% | **False** | 62.4% | 59.5% | 53.2% | **True** |
| `350W` | `4x-SOCAMM2-LP5X` | 512b | 28.0 | 7.2 | 443.5 | 71.5% | **True** | 55.5% | 10.7% | 53.2% | **True** |
| `350W` | `12ch-DDR5-RDIMM` | 768b | 132.0 | 24.0 | 576.3 | 140.7% | **False** | 65.1% | 50.4% | 53.2% | **True** |
| `350W` | `12ch-MRDIMM-8800` | 768b | 234.0 | 28.8 | 693.6 | 201.8% | **False** | 67.9% | 89.3% | 53.2% | **True** |
| `350W` | `6x-SOCAMM2-LP5X` | 768b | 42.0 | 10.8 | 462.9 | 81.6% | **True** | 57.5% | 16.0% | 53.2% | **True** |
| `350W` | `8x-SOCAMM2-LP5X` | 1024b | 56.0 | 14.4 | 482.2 | 91.7% | **True** | 59.6% | 21.4% | 53.2% | **True** |

### Experiment B: Independent NPU Core PDN Sizing (200 MC Samples, `±40.0 mV` Limit)
| Config | Bulk Cap (`uF`) | `I_phase` (`A`) | Phase OK | P50 Droop (mV) | P90 Droop (mV) | P50 Overshoot (mV) | Pass Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `250W-12ph` | 3525 | 17.2 | **True** | 32.5 | 40.7 | 2.0 | 88.0% |
| `250W-16ph` | 4700 | 12.9 | **True** | 28.2 | 34.7 | 0.0 | 99.5% |
| `250W-20ph` | 5875 | 10.3 | **True** | 25.8 | 31.1 | 0.0 | 100.0% |
| `350W-12ph` | 3525 | 24.1 | **True** | 45.4 | 56.9 | 4.0 | 26.0% |
| `350W-16ph` | 4700 | 18.0 | **True** | 39.5 | 48.6 | 0.0 | 53.0% |
| `350W-20ph` | 5875 | 14.4 | **True** | 36.2 | 43.6 | 0.0 | 75.0% |

**Key Engineering Takeaways:**
1. **1:1 Memory Power & Connector Routing:** Every DDR5 RDIMM and MRDIMM-8800 configuration (`8ch` and `12ch`, at both `250 W` and `350 W`) exceeds the 16 A ATX 24-pin 12V limit (`102.9%`–`201.8%`) unless memory power is routed to a dedicated Aux PCIe 8-pin (`24 A`) connector (`Aux-12V`: `ok = True` across all configs, though `12ch-MRDIMM` hits `89.3%` on a single 8-pin). Every SOCAMM2 configuration (`4x`, `6x`, `8x`) passes on ATX 24-pin alone (`63.5%`–`91.7%`).
2. **Core PDN Sizing:** At `250 W` NPU TDP, `16 phases` achieves `99.5%` MC pass (`P90 = 34.7 mV` < `40 mV`). At `350 W` NPU TDP, `12 phases` fails (`26.0%` pass), `16 phases` is marginal (`53.0%` pass), and even `20 phases` (`75.0%` pass, `P90 = 43.6 mV`) requires tighter AVP load-line or additional bulk/MLCC decoupling to hit >95% yield.

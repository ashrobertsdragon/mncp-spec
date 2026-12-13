# Sim 6 (Calibrated Competitive Economics, Bridge Counterfactual & Multi-Gen TCO) — Adversarial Audit Summary

**Target files:** `sims/configs/economics_params.toml` (Rev 2.2), `sims/sim_economics.py` (Rev 2.2), `tests/test_sim6_economics.py` (Rev 2.2)  
**Verification:** `uv run pytest -v` — **22/22 passed** in 82.98s (`tests/test_sim6_economics.py`: 2/2 passed); `uv run sims/sim_economics.py` exited with code 0.

---

## `wave1_rev1_critique` Corrective Actions & Adversarial Audit Fixes

1. **Eliminated Case-Sensitive String Sniffing (`"SOCAMM2" in dram_key`)**
   - Replaced all string-based architecture detection with explicit typed TOML properties (`mem_family` = `"ddr5"` | `"lpddr5x"`, `compute_tier.kind` = `"fpga"` | `"npu"`, `bus_width_bits`, `bridge_mode`, `can_reuse_existing_dimms`, `upgrade_type`).
2. **Connected Directly to Calibrated Sim 1 Rev 2.2**
   - `eval_mncp_perf_samples` loads `ModelSpec`, `QuantSpec`, `MemoryTier`, `ComputeTier`, and `uncertainty_params` directly from `sims/configs/inference_params.toml` and calls `evaluate_inference_point`.
   - Every competitive row explicitly tags `perf_source` as `"empirical_measured"` (competitors on Track 1 & Track 2 from Sim 1 calibration benchmarks) or `"analytical_sim1_calibrated"` (MNCP and Track 3 estimates).
3. **Separated Recurring BOM/Street Price, NRE/Unit, Barebones/BYO-RAM, and 5-Yr OpEx**
   - `compute_unit_economics_sample` cleanly separates `barebones_platform_street_usd`, `byo_ram_street_usd`, `turnkey_recurring_street_usd`, `nre_per_unit_usd` (`total_nre / volume`), and `fully_loaded_street_usd` without double-counting gross margin.
   - Sweeps all 7 MNCP architectures across all 4 production volumes (`[100, 1000, 10000, 25000]`) via continuous Wright's-law scaling (`volume_multiplier`).
4. **Adversarial Audit Fixes Applied Before Final Verification**
   - **Critical `_print_summary` `NameError`:** Fixed `{ref_vol}` -> `{ref_v}` in `sims/sim_economics.py`.
   - **Externalized ASIC Volume Scaling & Exact Break-Even:** Moved `asic_ref_vol`, `asic_slope`, `asic_floor` into `[volume_scaling]` in `economics_params.toml` and replaced the fixed-10k break-even approximation with 40-step bisection on recurring + NRE/V (`~24,994 units`).
   - **Median-of-Sum TCO & NRE Visibility:** Computed `total_5yr_2gen_tco_usd` as `np.median(gen1_arr + gen2_arr + opex_5yr)` and exposed `gen1_nre_per_unit_usd` explicitly.
   - **Track 3 Test Coverage:** Added assertions on `track3_interactive_235b` (`256 GB` & `512 GB`, `MoE-235B-A22B`, `Q4_K_M`, `analytical_sim1_calibrated`) in `tests/test_sim6_economics.py`.

---

## Observed Rev 2.2 Results (`uv run sims/sim_economics.py`, `ref_vol = 1000`)

### Track 1: Frontier `MoE-671B-A37B-MLA` `Q4_K_M` @ `512 GB`
| System | Source | Street Price (P50) | Decode (tok/s) | $/tok/s |
| :--- | :---: | :---: | :---: | :---: |
| `8ch-DDR5-HighFPGA` | `analytical_sim1_calibrated` | $8,849 | 9.1 | $965 |
| `8ch-DDR5-PartnerNPU` | `analytical_sim1_calibrated` | $7,713 | 9.1 | $856 |
| `4x-SOCAMM2-PartnerNPU` | `analytical_sim1_calibrated` | $9,061 | 14.4 | $633 |
| `12ch-DDR5-PartnerNPU` | `analytical_sim1_calibrated` | $7,870 | 13.5 | $587 |
| `12ch-MRDIMM-PartnerNPU` | `analytical_sim1_calibrated` | $11,356 | 18.4 | $615 |
| `6x-SOCAMM2-PartnerNPU` | `analytical_sim1_calibrated` | $9,107 | 21.3 | $431 |
| `8x-SOCAMM2-PartnerNPU` | `analytical_sim1_calibrated` | $9,123 | 28.0 | $328 |
| `Mac-Studio-M3-Ultra-512GB` | `empirical_measured` | $9,499 | 16.0 | $594 |
| `EPYC-Turin-1S-12ch-DDR5-512GB` | `empirical_measured` | $10,200 | 6.5 | $1,569 |
| `Xeon6-1S-12ch-MRDIMM-512GB` | `empirical_measured` | $12,500 | 7.7 | $1,623 |

### Track 2: Entry `Dense-70B` `Q4_K_M` @ `128 GB`
| System | Source | Street Price (P50) | Decode (tok/s) | $/tok/s |
| :--- | :---: | :---: | :---: | :---: |
| `8ch-DDR5-HighFPGA` | `analytical_sim1_calibrated` | $5,327 | 6.9 | $770 |
| `8ch-DDR5-PartnerNPU` | `analytical_sim1_calibrated` | $4,254 | 6.9 | $614 |
| `4x-SOCAMM2-PartnerNPU` | `analytical_sim1_calibrated` | $4,581 | 10.9 | $421 |
| `AMD-Strix-Halo-128GB` | `empirical_measured` | $2,199 | 5.3 | $415 |
| `NVIDIA-DGX-Spark-128GB` | `empirical_measured` | $3,999 | 5.5 | $727 |

### Bridge Architecture Counterfactual (`6x-SOCAMM2-PartnerNPU` @ `512 GB`)
- **ASIC vs. FPGA break-even volume:** **~24,994 units** (`discrete_asic` loaded price is `$82,684` at `100u`, `$16,238` at `1,000u`, `$9,332` at `10,000u`, and `$8,749` at `25,000u` vs. `discrete_fpga` `$8,702` at `25,000u`).
- **Integrated Host Link (No Discrete Bridge) savings @ 1,000 units:** **$495/unit** (`$9,966` loaded vs. `$10,462` discrete FPGA).

### 5-Year / 2-Generation Modular TCO @ `512 GB` (`ref_vol = 1000`)
| System | Gen-1 Acq | `256->512` Total | Gen-2 Upgrade | 5-Yr OpEx | 5-Yr / 2-Gen TCO |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `12ch-DDR5-PartnerNPU (BYO-RAM)` | $3,203 | $3,203 | $1,252 | $1,610 | **$6,052** |
| `12ch-DDR5-PartnerNPU (Turnkey)` | $7,870 | $7,870 | $1,252 | $1,610 | **$10,763** |
| `6x-SOCAMM2-NoBridge` | $8,767 | $8,767 | $1,252 | $1,268 | **$11,323** |
| `6x-SOCAMM2-PartnerNPU` | $9,107 | $9,107 | $1,252 | $1,268 | **$11,678** |
| `8x-SOCAMM2-PartnerNPU` | $9,123 | $9,123 | $1,252 | $1,336 | **$11,761** |
| `12ch-MRDIMM-PartnerNPU` | $11,356 | $11,356 | $1,252 | $1,930 | **$14,531** |
| `Mac-Studio-M3-Ultra-512GB` | $9,499 | $13,184 | $5,224 | $621 | **$15,345** |
| `EPYC-Turin-1S-12ch-DDR5-512GB` | $10,200 | $10,200 | $4,200 | $1,676 | **$16,076** |
| `Xeon6-1S-12ch-MRDIMM-512GB` | $12,500 | $12,500 | $4,800 | $2,032 | **$19,332** |

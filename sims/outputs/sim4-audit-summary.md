# Sim 4 (Rev 2.3) — Thermal, Airflow Distribution & Acoustics Audit Summary

- **Config:** [thermal_params.toml](../configs/thermal_params.toml)
- **Simulation:** [sim_thermal.py](../sim_thermal.py)
- **Tests:** [test_sim4_thermal.py](../../tests/test_sim4_thermal.py) (`uv run pytest -v`: 16/16 passed)
- **Outputs:** [sim4_results.json](sim4_results.json), [sim4_thermal_acoustic.png](sim4_thermal_acoustic.png)

## 1. Adversarial Audit Findings & Fixes Applied

1. **Added Unified Coldplate Memory-to-NPU Coupling:** Added `unified_coldplate_coupling_frac = 0.35` on `Optimized-Unified-AIO-Liquid` so memory power warms the shared coolant loop and NPU junction temperature.
2. **Removed Non-Conservative Airflow Clamps:** Eliminated arbitrary per-branch CFM minimums; chassis active airflow splits strictly via `npu_flow_share + mem_flow_share + vrm_bridge_flow_share == 1.0` (`max_mass_balance_err_cfm = 5.68e-14 CFM`, `max_energy_balance_err_w = 4.55e-13 W`).
3. **Sensible Air Heating for All Nodes & Total VRM Power:** Coupled `t_npu_j`, `t_vrm`, `t_bridge`, `t_mem_bulk`, and `t_mem_hotspot` to their own local heated air and total board VRM losses (`NPU + memory + bridge`).
4. **Decoupled Independent DIMM Duct Fan (`AIO-NPU-Plus-Ducted-DIMM-Air`):** Added `independent_mem_fan_cfm_at_ref = 24.0 CFM` and `19.5 dBA` so the DIMM duct is independent of NPU radiator airflow and includes its fan's acoustic power.
5. **Fixed Obstruction Turbulence & 5-Node Transient ODE:** Applied `obstruction_turbulence_dba_penalty` as a relative dB penalty on `dba_fans`, added `t_bridge` and externalized `thermal_capacitances` to `eval_transient_thermal` (`max_step = 1.0`), and separated `feasibility_prob` from `conditional_min_dba_given_feasible` (`None` for 0%-feasible cases).
6. **Expanded Controlled Scenario Matrix:** Covered 512-bit/250W, 768-bit/350W, and 1024-bit/350W across `Equivalent-Open-ATX-Air`, `Optimized-Ducted-DIMM-Air`, `AIO-NPU-Plus-Ducted-DIMM-Air`, `Optimized-Unified-AIO-Liquid`, and `Noctua-iPPC-3000-PWM`.

## 2. Key Results (`20–35°C` Ambient Uncertainty)

| Scenario | T_mem Hotspot P50 | T_npu P50 | Feasibility Prob | Cond. Min dBA [P10–P90] |
| :--- | ---: | ---: | ---: | :--- |
| `8ch-DDR5-Equiv-Air-2000` (250W) | 54.6°C | 70.4°C | 100.0% | 26.1 [24.8–27.7] |
| `4x-SOCAMM2-Equiv-Air-250W-2000` (250W) | 40.2°C | 70.1°C | 100.0% | 26.0 [24.7–27.6] |
| `12ch-MRDIMM-Equiv-Air-2000` (350W) | 98.0°C | 88.0°C | 4.0% | 31.2 [30.3–32.3] |
| `12ch-MRDIMM-Ducted-Air-2000` (350W) | 70.8°C | 95.1°C | 0.0% | INFEASIBLE (`None`) |
| `12ch-MRDIMM-AIO-Ducted-2000` (350W) | 66.3°C | 81.5°C | 74.6% | 31.3 [29.7–32.9] |
| `6x-SOCAMM2-Unified-AIO-2000` (350W) | 37.4°C | 80.0°C | 86.8% | 30.7 [29.2–32.4] |
| `8x-SOCAMM2-Unified-AIO-2000` (350W) | 38.2°C | 80.3°C | 84.6% | 30.7 [29.3–32.5] |
| `12ch-MRDIMM-Ducted-iPPC3000` (350W) | 60.2°C | 82.5°C | 67.8% | 46.0 [41.7–50.9] |

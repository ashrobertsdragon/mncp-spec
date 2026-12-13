# Sim 3 (Rev 2.3) — Board Geometry, Multi-Rail Pins & SI Audit Summary

- **Config:** [pcb_si_params.toml](../configs/pcb_si_params.toml)
- **Simulation:** [sim_pcb_si.py](../sim_pcb_si.py)
- **Tests:** [test_sim3_pcb_si.py](../../tests/test_sim3_pcb_si.py) (`uv run pytest -v`: 12/12 passed)
- **Outputs:** [sim3_results.json](sim3_results.json), [sim3_floorplans.png](sim3_floorplans.png), [sim3_si_loss.png](sim3_si_loss.png)

## 1. Adversarial Audit Findings & Fixes Applied

1. **Tracked `Bridge -> NPU` PCIe 5.0 SI & Joint Retimer Probability:** Exposed `bridge_to_npu_in`, weighted `Bridge->I/O` and `Bridge->NPU` equally (`2.0` each) in placement optimization, and computed `pcie5_joint_no_retimer_prob` across both links.
2. **Added Crosstalk & Timing-Skew Limits to RAM SI:** Added interface-specific `crosstalk_penalty_db_per_in` and `skew_limit_in` for `FR-4` vs. low-loss laminates across all 4 interfaces (`PCIe-5.0-CopprLink`, `DDR5-6400-RDIMM`, `MRDIMM-8800`, `LPDDR5X-9600-SOCAMM2`), eliminating false 100% FR-4 pass rates for MRDIMM and LPDDR5X.
3. **Eliminated Remaining Substring Sniffing:** Replaced `"MRDIMM" in mem_interface` with explicit `needs_mrdimm_isolation: bool` in `pcb_si_params.toml`.
4. **Improved Geometry & Trace-Length Realism:** Fixed VRM overhang clearance for `SOCAMM2` (`90 mm > 72 mm` AIO keep-out), placed `n_channels > 4` SOCAMM2 modules relative to the NPU, included slot fanout + 8% length-matching meander in `max_ram_trace_in`, separated `min_edge_margin_mm` from `min_component_clearance_mm`, sized VRM for 350W (`116×28 mm`), and positioned `EPS_12V_x2` at top-center/right (`x=174 mm`).
5. **Externalized Routing-Density Layer Model & Calibrated Reference Boards:** Derived `[min_layers, max_layers]` from wire count, pin-scaled escape perimeter, and plane ratios; added `reserved_mech_gnd_frac = 0.10` and `socket_channels = 12` (for ASRock SP5 8-DIMM board).
6. **Focused OAT Sensitivity:** Computed non-zero OAT sensitivity on `FR408HR` for both `PCIe 5.0` and `LPDDR5X-9600` attenuation budgets.

## 2. Reference Server Motherboard Calibration

| Reference Board | Actual Pins | Derived Pins | Rel Error | Actual Layers | Derived Layers | Geom Fit |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `Supermicro-H13SSL-SP5-ATX` | 6096 | 5964 | -2.2% | 16L | 16–22L | True |
| `ASRock-Rack-GENOAD8X-2T-ATX` | 6096 | 5738 | -5.9% | 14L | 14–20L | True |
| `Xeon6-LGA7529-Server-EEB` | 7529 | 7633 | +1.4% | 20L | 18–24L | True |

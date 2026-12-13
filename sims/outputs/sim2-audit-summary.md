# Sim 2 (Rev 2.1) — Host-Link & Internal Fabric Audit Summary

- **Config:** [fabric_params.toml](../configs/fabric_params.toml)
- **Simulation:** [sim_fabric.py](../sim_fabric.py)
- **Tests:** [test_sim2_fabric.py](../../tests/test_sim2_fabric.py) (`uv run pytest tests/test_sim2_fabric.py -v`: 2/2 passed)
- **Outputs:** [sim2_results.json](sim2_results.json), [sim2_fabric.png](sim2_fabric.png)

## 1. Adversarial Audit Findings & Fixes Applied

1. **Discrete-Event Queueing with Jitter & Link Contention:** Upgraded `simulate_decode_stream` to track link/NPU busy timelines, NPU execution jitter, and concurrent background DMA contention bursts (`bg_contention_prob`), reporting `p99_token_ms` and `mean_queue_wait_us`.
2. **True Unbatched Sync Hops:** Removed `min(sqes_per_token, n_layers)` clamp so `Per-Op-Dispatch` (`658` SQEs) properly incurs per-hop RTT, driver doorbell, and Bridge latency (`78.29%` retention on TB4 vs `96.95%` for `OP_GRAPH_EXEC`).
3. **End-to-End Bottleneck Cold Loads:** Coupled `host_links` with `internal_fabrics` (`min(host_bw, internal_bw)`), showing `Internal-PCIe5-x8` bottlenecks `CopprLink-PCIe5-x16` by ~1.9× on 150 GB model loads (`~5.5s` vs `~2.9s`).
4. **Calibrated Overhead % Directly:** Replaced permissive retention check with direct `decode_overhead_pct` calibration on `Per-Layer-Dispatch` TB4 eGPU (`5.0%` measured vs `4.43%` predicted, `-11.3%` err).
5. **Fixed `No-Bridge` SRAM & Full Matrix Coverage:** `required_bridge_sram_mb` returns `0.0` when `has_discrete_bridge = false`; evaluated full `host_links × internal_fabrics × submission_modes × wake_modes` matrix; split MSI-X vs Poll OAT sensitivity cleanly.

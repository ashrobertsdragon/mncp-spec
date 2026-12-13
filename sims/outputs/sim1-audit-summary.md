# Sim 1 (Rev 2.2) — Calibration & Adversarial Audit Summary

- **Config:** [inference_params.toml](../configs/inference_params.toml)
- **Simulation:** [sim_inference.py](../sim_inference.py)
- **Tests:** [test_sim1_inference.py](../../tests/test_sim1_inference.py) (`uv run pytest -v`: 9/9 passed)
- **Outputs:** [sim1_results.json](sim1_results.json), [sim1_inference_roofline.png](sim1_inference_roofline.png)

## 1. Adversarial Audit Findings & Fixes Applied

1. **Eliminated metadata double-counting & asymmetric prefill/decode traffic:** Replaced `dequant_overhead_frac` with `activation_traffic_overhead_frac` applied symmetrically to both prefill (`p_bytes`) and decode (`d_bytes`), since `QuantSpec.bytes_per_param` already accounts for quantization scale metadata.
2. **Activated SRAM working-set spill physics:** Updated `act_tile_mb` to reflect per-layer QKV + MLP tile working sets (`2048 * d_attn * 4 + d_attn * 16`), so `sram_mb` binds realistically at `32 MB` vs `64 MB` vs `256 MB` even at `batch_size = 1`, and matched `vector_gops` between `High-Versal-FPGA-Est` and `High-SRAM-FPGA-Counterfactual` to isolate SRAM cleanly.
3. **Fixed `dram_eff` routing & `fits_ram` in sweeps:** `sweeps` now routes `dram_eff_ddr5` vs `dram_eff_lpddr5x` via typed `MemoryTier.mem_family` and reports `fits_ram` across context and batch sweeps.
4. **Expanded calibration to prefill TTFT and `batch_size = 4`:** Added `Strix-Halo-Dense-70B-Q4-Prefill`, `RTX-5090-Dense-32B-Q4-Prefill`, and `Xeon6-2S-MRDIMM-DeepSeek-R1-INT8-SGLang-Batch4`, plus per-benchmark `vector_gops` and `measured_range_tok_s` verification.
5. **Added explicit `matched_comparisons` & `Interactive-Chat-FP8`:** Exposed matched 512-bit (`8ch-DDR5` vs `4x-SOCAMM2`), matched 768-bit (`12ch-DDR5` vs `12ch-MRDIMM` vs `6x-SOCAMM2`), and matched 614.4 GB/s (`12ch-DDR5` vs `4x-SOCAMM2`) comparisons.
6. **Dual-regime OAT sensitivity:** Ran OAT sensitivity on both `(DDR5, FPGA prefill)` and `(LPDDR5X, NPU decode)` regimes.

## 2. Empirical Calibration Results (12 Benchmarks, 3 Shared Execution Profiles)

| Benchmark | Profile | Metric | Measured | Predicted | Rel Error | Status |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `Strix-Halo-Dense-70B-Q4-Decode` | `gpu_unified_runtime` | `decode_tok_s` | 5.3 | 4.7 | -11.5% | PASS |
| `Strix-Halo-Dense-70B-Q4-Prefill` | `gpu_unified_runtime` | `prefill_tok_s` | 155.0 | 134.4 | -13.3% | PASS |
| `Strix-Halo-Dense-8B-Q4-Decode` | `gpu_unified_runtime` | `decode_tok_s` | 41.5 | 39.2 | -5.5% | PASS |
| `DGX-Spark-Dense-70B-Q4-Decode` | `gpu_unified_runtime` | `decode_tok_s` | 5.5 | 5.0 | -9.1% | PASS |
| `RTX-5090-Dense-32B-Q4-Decode` | `gpu_unified_runtime` | `decode_tok_s` | 66.0 | 62.1 | -6.0% | PASS |
| `RTX-5090-Dense-32B-Q4-Prefill` | `gpu_unified_runtime` | `prefill_tok_s` | 3600.0 | 3841.2 | +6.7% | PASS |
| `RTX-5090-Dense-8B-Q4-Decode` | `gpu_unified_runtime` | `decode_tok_s` | 200.4 | 217.2 | +8.4% | PASS |
| `M3-Ultra-DeepSeek-R1-Q4-Decode` | `gpu_unified_runtime` | `decode_tok_s` | 16.0 | 17.2 | +7.3% | PASS |
| `EPYC-Turin-1S-DeepSeek-R1-Q4-llamacpp` | `cpu_llamacpp_generic` | `decode_tok_s` | 6.5 | 6.5 | -0.0% | PASS |
| `Xeon6-1S-MRDIMM-DeepSeek-R1-Q4-llamacpp` | `cpu_llamacpp_generic` | `decode_tok_s` | 7.7 | 8.4 | +8.8% | PASS |
| `Xeon6-2S-MRDIMM-DeepSeek-R1-INT8-SGLang` | `cpu_tuned_amx_sglang` | `decode_tok_s` | 14.5 | 14.4 | -0.8% | PASS |
| `Xeon6-2S-MRDIMM-DeepSeek-R1-INT8-SGLang-Batch4` | `cpu_tuned_amx_sglang` | `decode_tok_s` | 36.0 | 35.1 | -2.5% | PASS |

# Gate 1 Rev 2.3 — Unified Simulation & Calibration Report (Sim 1–Sim 6)

Generated via `uv run sims/run_gate1_v2.py` from `sims/configs/architectures.toml` and `sims/configs/*.toml`.

## Executive Calibration & Validation Dashboard

| Simulation | Calibration & Held-Out Validation Gates | Status |
| :--- | :--- | :---: |
| **Sim 1** (Inference Roofline) | Cal 7/7 (MAPE 5.8%); Held-Out Val 7/7 (MAPE 5.77%) | PASS |
| **Sim 2** (Host & Internal Fabric) | Cal 3/3; Held-Out Val 4/4 | PASS |
| **Sim 3** (PCB Placement & SI) | 3/3 reference boards (layers + geom fit) | PASS |
| **Sim 4** (Thermal & Acoustics) | 2/2 fans; 5/5 physical val; E-err=4.55e-13 W | PASS |
| **Sim 5** (ATX Power & PDN) | Cal 1/1; Held-Out Val 3/3 + Z_pdn(f) | PASS |
| **Sim 6** (Competitive Economics) | Empirical vs. calibrated analytical provenance separated | PASS |

## 1. Sim 1 — LLM Inference Calibration & Interactive Chat (`MoE-235B-A22B`, `Q4_K_M`)

Chart: [sim1_inference_roofline.png](sim1_inference_roofline.png) | Raw: [sim1_results.json](sim1_results.json)

| Memory + Compute | Fits RAM | TTFT P50 [P10–P90] | Decode P50 [P10–P90] | Pass Prob |
| :--- | :---: | :--- | :--- | ---: |
| 8ch-DDR5-6400 + Agilex7-M-FPGA-Est | True | 5.24s [4.69–5.95] | 13.5 [11.5–15.8] | 0.0% |
| 8ch-DDR5-6400 + High-Versal-FPGA-Est | True | 2.27s [2.05–2.56] | 13.5 [11.5–15.9] | 0.0% |
| 8ch-DDR5-6400 + Entry-Partner-NPU | True | 0.90s [0.82–1.01] | 13.5 [11.5–15.9] | 0.0% |
| 12ch-DDR5-6400 + Agilex7-M-FPGA-Est | True | 5.24s [4.69–5.95] | 19.8 [16.9–23.3] | 0.0% |
| 12ch-DDR5-6400 + High-Versal-FPGA-Est | True | 2.27s [2.05–2.56] | 19.9 [17.0–23.4] | 0.0% |
| 12ch-DDR5-6400 + Entry-Partner-NPU | True | 0.90s [0.82–1.01] | 19.9 [17.0–23.4] | 48.2% |
| 12ch-MRDIMM-8800 + Agilex7-M-FPGA-Est | True | 5.24s [4.69–5.95] | 26.7 [22.9–31.5] | 0.0% |
| 12ch-MRDIMM-8800 + High-Versal-FPGA-Est | True | 2.27s [2.05–2.56] | 26.8 [22.9–31.5] | 0.0% |
| 12ch-MRDIMM-8800 + Entry-Partner-NPU | True | 0.90s [0.82–1.01] | 26.8 [22.9–31.5] | 99.2% |
| 4x-SOCAMM2-LP5X-9600 + Agilex7-M-FPGA-Est | True | 5.24s [4.69–5.95] | 21.2 [17.9–24.5] | 0.0% |
| 4x-SOCAMM2-LP5X-9600 + High-Versal-FPGA-Est | True | 2.27s [2.05–2.56] | 21.2 [18.0–24.5] | 0.0% |
| 4x-SOCAMM2-LP5X-9600 + Entry-Partner-NPU | True | 0.90s [0.82–1.01] | 21.2 [18.0–24.5] | 67.8% |
| 6x-SOCAMM2-LP5X-9600 + Agilex7-M-FPGA-Est | True | 5.24s [4.69–5.95] | 30.8 [26.1–35.6] | 0.0% |
| 6x-SOCAMM2-LP5X-9600 + High-Versal-FPGA-Est | True | 2.27s [2.05–2.56] | 30.9 [26.1–35.7] | 0.0% |
| 6x-SOCAMM2-LP5X-9600 + Entry-Partner-NPU | True | 0.90s [0.82–1.01] | 30.9 [26.1–35.7] | 100.0% |
| 8x-SOCAMM2-LP5X-9600 + Agilex7-M-FPGA-Est | True | 5.24s [4.69–5.95] | 39.7 [34.0–46.4] | 0.0% |
| 8x-SOCAMM2-LP5X-9600 + High-Versal-FPGA-Est | True | 2.27s [2.05–2.56] | 39.8 [34.1–46.5] | 0.0% |
| 8x-SOCAMM2-LP5X-9600 + Entry-Partner-NPU | True | 0.90s [0.82–1.01] | 39.8 [34.1–46.5] | 100.0% |

## 2. Sim 2 — Host-Link & Internal Fabric Queue (`MoE-235B`, `Internal-PCIe5-x16`, Poll)

Chart: [sim2_fabric.png](sim2_fabric.png) | Raw: [sim2_results.json](sim2_results.json)

| Host Link | Submission Mode | Retention P50 | P99 Token (ms) | Bridge SRAM (MB) |
| :--- | :--- | ---: | ---: | ---: |
| CopprLink-PCIe5-x16 | OP_GRAPH_EXEC | 99.53% | 35.7 | 4.2 |
| CopprLink-PCIe5-x16 | Per-Layer-Dispatch | 99.53% | 35.7 | 4.2 |
| CopprLink-PCIe5-x16 | Per-Op-Dispatch | 99.52% | 35.7 | 4.2 |
| CopprLink-PCIe5-x16 | Per-Layer-Sync-Barrier | 97.33% | 36.4 | 4.2 |
| CopprLink-PCIe5-x8 | OP_GRAPH_EXEC | 99.52% | 35.7 | 4.2 |
| CopprLink-PCIe5-x8 | Per-Layer-Dispatch | 99.52% | 35.7 | 4.2 |
| CopprLink-PCIe5-x8 | Per-Op-Dispatch | 99.52% | 35.7 | 4.2 |
| CopprLink-PCIe5-x8 | Per-Layer-Sync-Barrier | 97.28% | 36.4 | 4.2 |
| USB4-80G-TB5 | OP_GRAPH_EXEC | 99.45% | 35.7 | 5.1 |
| USB4-80G-TB5 | Per-Layer-Dispatch | 99.45% | 35.7 | 5.1 |
| USB4-80G-TB5 | Per-Op-Dispatch | 99.45% | 35.7 | 5.1 |
| USB4-80G-TB5 | Per-Layer-Sync-Barrier | 95.02% | 37.3 | 5.1 |
| USB4-40G-TB4 | OP_GRAPH_EXEC | 99.38% | 35.7 | 5.8 |
| USB4-40G-TB4 | Per-Layer-Dispatch | 99.38% | 35.7 | 5.8 |
| USB4-40G-TB4 | Per-Op-Dispatch | 99.37% | 35.7 | 5.8 |
| USB4-40G-TB4 | Per-Layer-Sync-Barrier | 93.39% | 37.9 | 5.8 |

## 3. Sim 3 — Constrained Placement Search, Pin Budgets & Conditional SI

Charts: [sim3_floorplans.png](sim3_floorplans.png), [sim3_si_loss.png](sim3_si_loss.png) | Raw: [sim3_results.json](sim3_results.json)

| Configuration | Board | Status | Pin Budget Range | Layers | RAM SI (FR408HR) |
| :--- | :--- | :--- | :--- | :--- | ---: |
| ATX-8ch-DDR5-RDIMM | 244x305 | FIT (split_lr_vert) | 2814–3509 | 12–18L | 100.0% |
| ATX-4x-SOCAMM2 | 244x305 | FIT (split_lr_vert) | 2891–3637 | 12–18L | 100.0% |
| ATX-12ch-DDR5-RDIMM | 244x305 | FIT (split_lr_vert) | 3975–4974 | 12–20L | 100.0% |
| ATX-12ch-MRDIMM-8800 | 244x305 | FIT (split_lr_vert) | 3975–4974 | 14–22L | 100.0% |
| ATX-6x-SOCAMM2 | 244x305 | FIT (quad_split) | 4083–5155 | 12–20L | 0.0% |
| E-ATX-12ch-MRDIMM-8800 | 330x305 | FIT (split_lr_vert) | 3975–4974 | 14–22L | 100.0% |
| SSI-EEB-12ch-MRDIMM-8800 | 330x330 | FIT (split_lr_vert) | 3975–4974 | 14–22L | 100.0% |
| ATX-8x-SOCAMM2 | 244x305 | FIT (split_lr_vert) | 4765–5969 | 14–22L | 0.0% |
| ATX-12ch-MRDIMM-NoBridge-Counterfactual | 244x305 | FIT (split_tb_horiz) | 3975–4974 | 14–22L | 100.0% |

## 4. Sim 4 — Energy-Conserving Thermal & Conditional Acoustics (20–35°C Ambient)

Chart: [sim4_thermal_acoustic.png](sim4_thermal_acoustic.png) | Raw: [sim4_results.json](sim4_results.json)

| Scenario | T_mem Hotspot @ Max RPM [P10–P90] | Feasibility | Conditional dBA (<=85°C) |
| :--- | :--- | ---: | :--- |
| 8ch-DDR5-Equiv-Air-2000 | 54.6°C [47.8–61.2] | 100.0% | 26.1 dBA |
| 4x-SOCAMM2-Equiv-Air-250W-2000 | 40.2°C [34.4–46.1] | 100.0% | 26.0 dBA |
| 4x-SOCAMM2-Equiv-Air-350W-2000 | 42.8°C [36.6–48.7] | 36.8% | 29.7 dBA |
| 12ch-DDR5-Equiv-Air-2000 | 63.9°C [56.7–72.0] | 32.2% | 30.3 dBA |
| 12ch-MRDIMM-Equiv-Air-2000 | 98.0°C [88.3–108.1] | 4.0% | 31.2 dBA |
| 6x-SOCAMM2-Equiv-Air-2000 | 44.5°C [38.5–50.8] | 36.6% | 29.7 dBA |
| 8x-SOCAMM2-Equiv-Air-2000 | 46.5°C [40.2–52.5] | 36.4% | 29.8 dBA |
| 12ch-DDR5-Ducted-Air-2000 | 46.2°C [39.7–53.0] | 0.2% | 32.7 dBA |
| 12ch-MRDIMM-Ducted-Air-2000 | 70.8°C [63.0–78.6] | 0.0% | INFEASIBLE |
| 12ch-DDR5-AIO-Ducted-2000 | 42.9°C [36.7–48.9] | 75.4% | 31.2 dBA |
| 12ch-MRDIMM-AIO-Ducted-2000 | 66.3°C [59.4–73.5] | 74.6% | 31.3 dBA |
| 6x-SOCAMM2-Unified-AIO-2000 | 37.4°C [31.5–43.3] | 86.8% | 30.7 dBA |
| 8x-SOCAMM2-Unified-AIO-2000 | 38.2°C [32.1–43.8] | 84.6% | 30.7 dBA |
| 12ch-MRDIMM-Ducted-iPPC3000 | 60.2°C [53.3–67.4] | 67.8% | 46.0 dBA |

## 5. Sim 5 — Controlled 1:1 Memory/Connector Matrix (`350W`) & Core PDN Sizing

Chart: [sim5_pdn.png](sim5_pdn.png) | Raw: [sim5_results.json](sim5_results.json)

| Memory Config (350W TDP) | Bus | Mem + VDDQ (W) | P_sys (W) | ATX24-only | Aux-12V OK |
| :--- | :---: | ---: | ---: | :---: | :---: |
| 8ch-DDR5-RDIMM | 512b | 104.0 W | 519.1 W | 110.9% (False) | True |
| 8ch-MRDIMM-8800 | 512b | 175.2 W | 597.4 W | 151.6% (False) | True |
| 4x-SOCAMM2-LP5X | 512b | 35.2 W | 443.5 W | 71.5% (True) | True |
| 12ch-DDR5-RDIMM | 768b | 156.0 W | 576.3 W | 140.7% (False) | True |
| 12ch-MRDIMM-8800 | 768b | 262.8 W | 693.6 W | 201.8% (False) | True |
| 6x-SOCAMM2-LP5X | 768b | 52.8 W | 462.9 W | 81.6% (True) | True |
| 8x-SOCAMM2-LP5X | 1024b | 70.4 W | 482.2 W | 91.7% (True) | True |

| Core PDN Config | Bulk Cap | I_phase | Droop P50 [P90] | Overshoot P50 | Pass Prob |
| :--- | ---: | ---: | :--- | ---: | ---: |
| 250W-12ph | 3525 uF | 17.2 A | 32.5 mV [40.7] | 8.8 mV | 88.0% |
| 250W-16ph | 4700 uF | 12.9 A | 28.2 mV [34.7] | 5.8 mV | 99.5% |
| 250W-20ph | 5875 uF | 10.3 A | 25.8 mV [31.1] | 4.3 mV | 100.0% |
| 350W-12ph | 3525 uF | 24.1 A | 45.4 mV [56.9] | 13.1 mV | 26.0% |
| 350W-16ph | 4700 uF | 18.0 A | 39.5 mV [48.6] | 8.2 mV | 53.0% |
| 350W-20ph | 5875 uF | 14.4 A | 36.2 mV [43.6] | 6.1 mV | 75.0% |

## 6. Sim 6 — Calibrated Economics, Bridge Counterfactual & 5-Yr / 2-Gen TCO (`512 GB`, `1k` Vol)

Chart: [sim6_economics_pareto.png](sim6_economics_pareto.png) | Raw: [sim6_results.json](sim6_results.json)

- **Bridge Counterfactual:** ASIC vs. FPGA break-even at **~24,994 units**; Integrated Host Link (No Discrete Bridge) saves **$495/unit** at 1k volume.

| System | Gen-1 Rec | NRE/u | 256->512 (1DPC) | Gen-2 Upg | 5-Yr OpEx | TCO (Rec) | TCO (Loaded) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12ch-DDR5-PartnerNPU (Turnkey) | $7,953 | $1,309 | $8,117 | $1,263 | $1,610 | $10,826 | $12,135 |
| 12ch-DDR5-PartnerNPU (BYO-RAM) | $3,223 | $1,309 | $5,753 | $1,263 | $1,610 | $6,097 | $7,406 |
| 12ch-MRDIMM-PartnerNPU | $11,382 | $1,309 | $11,661 | $1,263 | $1,930 | $14,575 | $15,885 |
| 6x-SOCAMM2-PartnerNPU | $9,134 | $1,309 | $9,554 | $1,263 | $1,268 | $11,665 | $12,974 |
| 6x-SOCAMM2-NoBridge | $8,769 | $1,208 | $9,188 | $1,263 | $1,268 | $11,300 | $12,508 |
| 8x-SOCAMM2-PartnerNPU | $9,149 | $1,309 | $9,569 | $1,263 | $1,336 | $11,748 | $13,058 |
| Mac-Studio-M3-Ultra-512GB | $9,499 | $0 | $13,184 | $5,224 | $621 | $15,345 | $15,345 |
| EPYC-Turin-1S-12ch-DDR5-512GB | $10,200 | $0 | $11,032 | $4,200 | $1,676 | $16,076 | $16,076 |
| Xeon6-1S-12ch-MRDIMM-512GB | $12,500 | $0 | $13,908 | $4,800 | $2,032 | $19,332 | $19,332 |

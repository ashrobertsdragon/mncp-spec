# Gate 1 Local Simulation & Modeling Plan

*Physics-based analytical, discrete-event, and lumped-parameter models to inform Gate 1 decisions before hardware spend*

See also: [prototype-roadmap.md](prototype-roadmap.md), [spec.md](spec.md), and [architecture-v0.1.md](architecture-v0.1.md).

---

## 1. Local Compute Environment Baseline

Checked on the current workstation:

- **CPU:** 4 cores
- **RAM:** 15 GiB system memory
- **GPU:** None (no discrete CUDA GPU)
- **Available Toolchain:** `uv`, `python3`, `gcc`, `qemu-system-x86_64`

Because Gate 1 is an **architectural trade-space exploration** (sweeping memory standards, channel counts, FPGA vs. NPU compute, form factors, and BOM economics), fast **analytical, discrete-event, and lumped-parameter ODE models** in Python (`uv` + `numpy`, `scipy`, `matplotlib`, `simpy`) are far more informative—and orders of magnitude faster—than heavyweight 3D CFD or full-wave EM solvers. Every simulation below runs in seconds to minutes on 4 CPU cores.

---

## 2. Decision-to-Simulation Matrix

| Gate 1 Decision | Primary Questions to Answer | Resolving Simulation(s) |
| :--- | :--- | :--- |
| **1. Quantitative Targets** | What `tok/s` (decode) and TTFT (prefill) are achievable for 70B Dense vs. 235B–671B MoE at 128–512 GB? | **Sim 1** (Roofline Inference), **Sim 2** (Host-Link/Fabric) |
| **2. Gen-1 Compute Silicon** | Can a mid/high-end FPGA hit acceptable prefill TTFT, or is partnered NPU silicon mandatory? | **Sim 1** (Prefill Roofline), **Sim 6** (BOM & Unit Economics) |
| **3. Rev 1 Memory Standard** | Does 12-ch DDR5/MRDIMM even fit on ATX, can it be cooled quietly, and how does SOCAMM2 compare? | **Sim 3** (2D Floorplan + SI), **Sim 4** (Thermal/Acoustic), **Sim 6** (RAM $/GB) |
| **4. Internal Bridge↔NPU Fabric** | Is internal PCIe Gen5 x8 enough, or is x16 required for weight loading / multi-op graphs? | **Sim 2** (Fabric Queue Model), **Sim 3** (PCB Routing/Loss) |

---

## 3. Recommended Local Simulations

### Sim 1 — Roofline & Autoregressive LLM Inference Physics (`sim_inference.py`)

- **Physics Model:** Separate **Prefill** (compute-bound until arithmetic intensity crosses the ridge point) and **Decode** (memory-bandwidth-bound across active weights + KV-cache per token), using analytical FLOPs/byte counts for Transformer GQA/MLA and sparse MoE layers.
- **Inputs / Sweep Parameters:**
  - Models: Dense 8B, 32B, 70B; MoE 120B (e.g., ~15B active), 235B (~22B active), 671B (~37B active).
  - Quantization: `Q4_K_M`, `FP8`, `MXFP4`, `Q8_0`; Context lengths: `4K`, `32K`, `128K`.
  - Memory configurations: 4/8/12-ch DDR5-6400, 8/12-ch MRDIMM-8800, 4/8-module SOCAMM2 (LPDDR5X-9600), sustained DRAM efficiency `65%–93%`.
  - Compute tiers: FPGA DSP/LUT fabric (`10–60 INT8/FP8 TOPS`) vs. NPU ASIC/partner chip (`100–500+ TOPS`).
- **Outputs:**
  - Prefill Time-to-First-Token (TTFT) heatmaps vs. prompt length (`512`–`32K` tokens).
  - Decode `tok/s` vs. context length (showing KV-cache bandwidth tax).
  - Exact **knee/ridge point** showing the minimum TFLOPS required so prefill isn't painfully slow—**directly testing whether an FPGA Gen-1 compute module is viable**.

### Sim 2 — Host-Link & Internal Fabric Discrete-Event Queue Model (`sim_fabric.py`)

- **Physics Model:** Discrete-event simulation (`simpy`) modeling host `libuncp` submission → PCIe/USB4 TLP framing + round-trip latency → Bridge SQ/CQ doorbell processing → scatter-gather DMA → internal Bridge↔NPU fabric → NPU execution.
- **Inputs / Sweep Parameters:**
  - Host links: CopprLink PCIe 5.0 x16 (~60 GB/s), CopprLink x8 (~30 GB/s), USB4 80G/TB5 (~7.5 GB/s), USB4 40G (~3.2 GB/s).
  - Submission modes: Per-operator SQE submission vs. compiled `OP_GRAPH_EXEC` (single SQE per layer/forward pass).
  - Internal Bridge↔NPU link: PCIe Gen5 x8 vs. x16; optional P2P M.2 NVMe Gen5 x4.
- **Outputs:**
  - Model cold-load time vs. model size (10 GB–500 GB).
  - Effective decode overhead (`%` slowdown vs. zero-overhead local execution) proving how much `OP_GRAPH_EXEC` matters over USB4 vs. CopprLink.
  - Queue depth and Bridge SRAM buffer sizing requirements.

### Sim 3 — 2D ATX/E-ATX Floorplan, Pin-Count & Channel Insertion-Loss Model (`sim_pcb_si.py`)

- **Physics Model:**
  1. **Parametric 2D Geometry & Keep-Out Solver:** Places standardized ATX (`305 × 244 mm`) / E-ATX (`305 × 330 mm`) mounting holes, rear I/O zone, cooler keep-out zone, NPU socket/module, Bridge FPGA, VRMs, ATX 24-pin + EPS headers, and either 8–12 vertical DDR5 DIMMs or 4–8 flat SOCAMM2 modules.
  2. **Pin-Count & Escape Estimator:** Sums signal pins + differential return grounds + power/ground pins (`I_max / I_per_pin`) to estimate minimum socket/mezzanine pin count and required PCB signal/plane layers.
  3. **Analytical Transmission-Line Loss:** Models microstrip/stripline skin-effect + dielectric loss (`dB/inch` at Nyquist: `16 GHz` for PCIe 5.0, `3.2–4.4 GHz` for DDR5/MRDIMM, `4.8 GHz` for LPDDR5X) across FR-4 vs. mid-loss vs. Megtron 6/7 laminates, including connector/via insertion loss budgets.
- **Outputs:**
  - Scaled SVG/PNG 2D board layouts showing immediately whether 12-channel DDR5 + Bridge + VRMs physically fit on ATX vs. E-ATX.
  - Minimum PCB layer count estimate and maximum trace length before PCIe 5.0 retimers become mandatory.

### Sim 4 — Lumped-Parameter Thermal & Acoustic Airflow Network (`sim_thermal.py`)

- **Physics Model:** Multi-node RC thermal network (`scipy.integrate.solve_ivp`) coupling NPU die/package, local memory modules (DIMM or SOCAMM2), VRMs, and Bridge Controller to chassis airflow. Includes:
  - Fan static-pressure vs. CFM curve intersected against case + heatsink + DIMM-bank airflow impedance.
  - Upstream-to-downstream air pre-heating (`ΔT = P / (ṁ · c_p)`).
  - Transient prefill-to-decode power spikes and empirical fan-RPM-to-dBA acoustic curve.
- **Outputs:**
  - Steady-state and transient component temperatures (`T_junction`, `T_case` for DRAM/MRCD/MDB).
  - Minimum CFM and estimated **dBA noise floor** at 100% sustained inference for **DDR5 RDIMM (10–12W/DIMM)** vs. **MRDIMM (18–21W/DIMM)** vs. **SOCAMM2**—directly testing the "quiet desktop peripheral" goal.

### Sim 5 — ATX Power Delivery & `di/dt` Load-Transient Model (`sim_pdn.py` + optional `ngspice`)

- **Physics Model:** DC rail & connector current-rating budget (`24-pin ATX + EPS 8-pin + 12V-2x6`), VRM multi-phase loss/efficiency curves, and lumped RLC PDN impedance model (`ΔV_droop = L_eff · (di/dt) + I_step · R_pdn`) for abrupt idle → prefill current steps.
- **Outputs:**
  - Required VRM phase count, decoupling capacitance target, and connector pin margin.
  - `5VSB` standby power budget verification for the Bridge supervisor + host-link wake detection.

### Sim 6 — Parametric BOM, NRE & Competitive Unit-Economics Model (`sim_economics.py`)

- **Physics/Cost Model:** Parametric BOM roll-up sweeping production volume (`10 / 100 / 1,000 / 10,000` units), PCB layer count/laminate, Bridge FPGA vs. Gen-2 ASIC, Compute Module options, and 2026 DRAM `$/GB` sensitivity.
- **Outputs:**
  - Barebones board/peripheral BOM + fully populated street price across `128 GB / 256 GB / 512 GB`.
  - **Pareto frontier plots** (`Total Price vs. Memory Capacity` and `$/tok/s`) comparing MNCP directly against 2026 off-the-shelf alternatives (Mac Studio Ultra, AMD Strix Halo, NVIDIA DGX Spark, used/new 12-ch EPYC/Xeon 6, RTX 5090).

---

## 4. What NOT to Simulate at Gate 1 (Defer to Gates 4–5)

Avoid spending Gate 1 time on heavy tools that require finalized 3D CAD or RTL and can stall on a 4-core / 15 GiB laptop:

- **Full 3D CFD (e.g., OpenFOAM):** Overkill before a physical chassis and heatsink CAD exist; lumped-parameter RC + airflow networks capture 90% of the Gate 1 thermal/acoustic trade-offs in seconds.
- **3D Full-Wave EM Solvers (e.g., OpenEMS / HFSS):** Only needed in Gate 5 once exact PCB stackup, via anti-pads, and connector footprints are chosen.
- **Cycle-Accurate RTL Simulation (e.g., Verilator):** Belongs in Gates 2–4 after UNCP-W1 wire formats are frozen (`uncp-v1.0.md`); use the UNCP-W1 reference model and verifier for Gate 2 software validation first.

---

## 5. Recommended Build Order

1. **First Wave (Kill/Keep Filters):** Build **Sim 1** (`sim_inference.py`), **Sim 3** (`sim_pcb_si.py`), and **Sim 4** (`sim_thermal.py`). These immediately answer the two existential Gate 1 questions: *Is an FPGA Gen-1 compute module fast enough on prefill?* and *Does DDR5/MRDIMM break ATX size/acoustics compared to SOCAMM2?*
2. **Second Wave (Economic Reality Check):** Build **Sim 6** (`sim_economics.py`) using the layer counts, retimer counts, and cooling hardware identified in Wave 1.
3. **Third Wave (Interface Sizing):** Build **Sim 2** (`sim_fabric.py`) and **Sim 5** (`sim_pdn.py`) to lock internal PCIe Gen5 lane widths, CopprLink vs. USB4 targets, and ATX power/VRM specs for the Prototype PRD.

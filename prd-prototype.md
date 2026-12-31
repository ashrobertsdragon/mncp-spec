# MNCP Prototype PRD & Gate 1 Architectural Decision Lock

**Status:** Gate 1 DRAFT (NOT locked — `12ch-DDR5-RDIMM`, `USB4` in v1, `NVMe` deferred are proposed selections pending reproducible sim evidence)
**Traceability:** [spec.md](spec.md) | [architecture-v0.1.md](architecture-v0.1.md) | [prototype-roadmap.md](prototype-roadmap.md) | [gate1-modeling-plan.md](gate1-modeling-plan.md) | [Gate 1 Rev 2.3 Report](sims/outputs/gate1-v2-report.md)

Gate 1 simulation evidence is incomplete: 21 sim tests pass, but the Sim 2 fabric suite and the unified runner cannot execute (`make test-sims` fails at collection — `sims/sim_fabric.py` depends on the quarantined `conformance` package, which lives on the `tainted` branch only). The four hardware selections below are therefore PROPOSED, not locked, and define a candidate EVT Rev 1 scope for **Gate 2** (UNCP-W1 v1.0 specification, C11 ABI header, and protocol verifier) once evidence reproduces.

---

## 1. Quantitative EVT & Product Targets

| Parameter | EVT / Gen-1 Target | Verified Gate 1 Evidence (`Sim 1–Sim 6`) |
| :--- | :--- | :--- |
| **Primary Interactive Workload** | `MoE-235B-A22B` (`Q4_K_M`, 2K prompt) | Target: `TTFT <= 1.5 s`, `Decode >= 20 tok/s` |
| **Frontier Capacity Workload** | `MoE-671B-A37B-MLA` (`Q4_K_M`, 512 GB) | Fits modular `512 GB` 1DPC configurations |
| **Memory Capacity Range** | `256 GB – 512 GB` (modular, 1DPC; up to `1,536 GB` max) | `12ch-DDR5-RDIMM` (`768-bit`, `12` channels, `1DPC` modular) |
| **Local Memory Bandwidth** | `>= 600 GB/s` peak (`~420+ GB/s` sustained) | `12ch-DDR5-6400` (`614.4 GB/s` peak) hits `19.9 tok/s [17.0–23.4]` (`48.2%` pass) on `MoE-235B` and `13.5 tok/s` P50 on `MoE-671B` |
| **Compute TDP Tiers** | `350 W` NPU upper tier (nominal) / `250 W` mid-tier supported | `350 W` uses mandatory `AIO + ducted DIMM airflow` (`31.2 dBA`, `75.4%` feasibility @ `20–35 °C`, `T_mem = 42.9 °C [36.7–48.9]`); `250 W` mid-tier supported with `1x EPS 8-pin` + `16-phase` VRM |
| **Desktop Acoustic Ceiling** | `<= 35 dBA` (`20–35 °C` ambient) | `31.2 dBA` (`12ch-DDR5-AIO-Ducted-2000`, `350 W`) |
| **Prototype vs. Production Cost (`12ch-DDR5`, `512 GB`)** | Low-vol EVT/pilot (`100 u`) vs. `1k u` production | `100 u`: `$8,282` P50 recurring / `$21,461` mean NRE-loaded (`$13,092` mean NRE/u). `1k u`: `$7,870` P50 (`$7,953` mean) recurring / `$9,262` mean NRE-loaded (`$1,309` mean NRE/u) |
| **Target Street & 5-Yr TCO (`512 GB`, `1k` vol)** | Beat Mac Studio M3 Ultra (`$9,499` / `$15,345` TCO) & 1S server workstations (`$10,200–$12,500` / `$16,076–$19,332` TCO) | `12ch-DDR5` turnkey `$7,870` P50 (`$7,953` mean) / `$12,135` mean (`$12,073` P50) loaded 5-yr TCO; **`$7,406` mean (`$7,390` P50) BYO-RAM 5-yr loaded TCO** (`$3,223` mean Gen-1 acquisition) |

---

## 2. Decision 1: Gen-1 Compute Silicon (**PROPOSED**)

- **Decision:** Propose **Partner Third-Party NPU Silicon** (`>= 250 TOPS` dense prefill compute, `>= 64 MB` on-die SRAM, exposed multi-channel memory + PCIe Gen5 x16) as the EVT Rev 1 and commercial Gen-1 Compute Module.
- **Evidence (`Sim 1`):** On `MoE-235B-A22B Q4_K_M`, `Entry-Partner-NPU` achieves `TTFT = 0.90 s [0.82–1.01 s]`, whereas `Agilex7-M-FPGA-Est` (`5.24 s [4.69–5.95 s]`) and `High-Versal-FPGA-Est` (`2.27 s [2.05–2.56 s]`) both score **0.0% pass probability** across every memory tier.
- **Role of FPGAs:** Off-the-shelf PCIe Gen5 FPGA dev kits are restricted strictly to **Gate 4 Bridge/UNCP RTL bring-up** and the **Rev 1 Baseboard Bridge Controller**—never as the commercial Gen-1 compute module.

---

## 3. Decision 2: Rev 1 Memory Standard (**PROPOSED: Track B — `12ch-DDR5-RDIMM`**)

- **Decision:** Propose **Track B: `12ch-DDR5-RDIMM`** (`768-bit`, `614.4 GB/s` peak, ATX `244x305 mm` baseline with `E-ATX 330x305 mm` mechanical fallback if USB4 + PCIe Gen5 mux crowds rear I/O) for EVT Rev 1 and Gen-1 product.
- **Deferred / Eliminated Options:**
  - `4x-SOCAMM2` / `6x-SOCAMM2`: **Deferred to Rev 2 evaluation** (no existing-DIMM reuse; `6x-SOCAMM2` fails Sim 3 RAM SI at `0.0%` due to `6.02 in > 5.5 in` max trace length).
  - `8ch-DDR5-6400`: **Eliminated** (`13.5 tok/s` P50, `0.0%` MoE-235B pass).
  - `12ch-MRDIMM-8800`: **Eliminated** as quiet-desktop default (`98.0 °C` open-air, `4.0%` feasibility; `46.0 dBA` `iPPC3000`; `$11,382` mean / `$11,356` P50 recurring turnkey / `$15,885` mean loaded 5-yr TCO).

| Criterion | Track B (PROPOSED): `12ch-DDR5-RDIMM` (`350 W`) | Reference (Deferred Rev 2): `4x-SOCAMM2` (`250 W`) | Reference (Deferred Rev 2): `6x-SOCAMM2` (`350 W`) |
| :--- | :--- | :--- | :--- |
| **Bus / Peak BW** | 768-bit / `614.4 GB/s` | 512-bit / `614.4 GB/s` | 768-bit / `921.6 GB/s` |
| **MoE-235B Decode & Pass** | `19.9 tok/s [17.0–23.4]` (`48.2%`) | `21.2 tok/s [18.0–24.5]` (`67.8%`) | `30.9 tok/s [26.1–35.7]` (`100.0%`) |
| **MoE-671B Decode / `$/tok/s`** | `13.5 tok/s` / `$587` P50 | `14.4 tok/s` / `$633` P50 | `21.3 tok/s` / `$431` P50 |
| **PCB Fit / Trace / Layers** | ATX (`6.36 in`), `12–20L`, `3,975–4,974` pins | ATX (`4.63 in`), `12–18L`, `2,891–3,637` pins | ATX (`6.02 in`), `12–20L`, `4,083–5,155` pins |
| **RAM SI (`Sim 3`)** | **100.0%** FR-4 / FR408HR / Megtron-6 | **100.0%** FR408HR / Megtron-6 (`0.0%` FR-4) | **0.0%** FR-4 / FR408HR / Megtron-6 (`>5.5 in`) |
| **Thermal (`20–35 °C`)** | `75.4%` AIO + Ducted (`42.9 °C`, `31.2 dBA`) | **100.0%** open-air (`40.2 °C`, `26.0 dBA`) | `86.8%` Unified AIO (`37.4 °C`, `30.7 dBA`) |
| **Power Connectors (`Sim 5`)** | **Aux PCIe 8-pin mandatory** (`140.7%` ATX24-only fail) | ATX24-only OK (`63.5%`, `P_sys = 340.6 W`) | ATX24-only OK (`81.6%`, `P_sys = 462.9 W`) |
| **512 GB Street (`1k` vol)** | **`$7,870` P50** (`$12,135` mean loaded / **`$7,406` mean BYO-RAM** 5-yr TCO) | `$9,061` P50 turnkey | `$9,107` P50 turnkey (`$12,975` mean loaded 5-yr TCO) |

- **Accepted Engineering Constraints (`12ch-DDR5-RDIMM`):**
  1. **Interactive Decode Margin:** `19.9 tok/s` P50 (`48.2%` pass prob) sits right on the `20 tok/s` target for `MoE-235B-A22B`.
  2. **Cooling Mandate:** Requires AIO liquid cooling on the NPU plus a **ducted DIMM fan** (`75.4%` feasibility at `20–35 °C`, `31.2 dBA`).
  3. **Power & PDN:** Mandatory Aux PCIe 8-pin (`24 A`) memory feed + `>= 20-phase` VRM with tightened AVP/on-package decoupling for `350 W` NPU (`75.0%` pass in Sim 5).
  4. **Board Area Fallback:** Baseline fits ATX (`244x305 mm`), with `E-ATX (330x305 mm)` authorized in Gate 5 if USB4 controller + PCIe Gen5 mux routing crowds rear I/O.

---

## 4. Decision 3: Internal Fabric, Host Link & Bridge Architecture (**PROPOSED**)

- **Internal Bridge↔NPU Fabric:** Propose **Internal PCIe Gen5 x16** (`2.87 s` for 150 GB / `7.66 s` for 400 GB cold load over CopprLink x16 vs. `5.44 s` / `14.50 s` on Internal x8).
- **UNCP Queueing & Graph Execution:** Propose **pipelined asynchronous dispatch + `OP_GRAPH_EXEC`** (mechanism to be re-validated against UNCP-W1 slots in Phase 2; the SQE/CQE ring software vehicle was quarantined with the v0.2/v0.3 chain) (`99.53%` decode retention on CopprLink x16 and `99.38%` on USB4-40G-TB4, avoiding the `6.61%` stall / `93.39%` retention of `Per-Layer-Sync-Barrier` on TB4). Provision **Bridge SRAM `>= 8 MB`** to provide margin above Sim 2's `5.8 MB` USB4-40G-TB4 queue watermark (`4.2 MB` CopprLink, `5.1 MB` USB4-80G-TB5).
- **Bridge Controller Silicon:** Propose **Discrete Bridge FPGA** for EVT Rev 1 and early production (Sim 6 proves Bridge ASIC vs. FPGA break-even is **~24,994 units**). Keep the **Processor Interface ICD** forward-compatible with a Rev 2 integrated-host-link Compute Module (`No-Bridge` saves **$495/unit** P50 at `1,000` units and lowers `6x-SOCAMM2` 5-yr loaded TCO from `$12,975` mean / `$12,951` P50 to `$12,508` mean / `$12,496` P50).
- **PCB Laminate:** Propose **FR408HR** minimum (Megtron-6 optional) to guarantee `100.0%` joint PCIe Gen5 no-retimer SI across all ATX and E-ATX candidate boards (`SSI-EEB-12ch-MRDIMM-8800` scores `99.4%` on FR408HR, `100.0%` on Megtron-6).

---

## 5. Decision 4: Power, PDN & EVT Rev 1 Scope (Proposed)

- **Board Power Rules (`Sim 5`, proposed):** `1x EPS 8-pin` (`24 A`) for `250 W` NPU (`75.9%` util, `P_sys = 473.4 W`, `ATX24 = 57.1%`, `Aux = 50.4%`, `650 W` PSU) or `2x EPS 8-pin` for `350 W` NPU (`53.2%` util, `P_sys = 576.3 W`, `ATX24 = 65.1%`, `Aux = 50.4%`, `850 W` PSU). Lock **mandatory Aux PCIe 8-pin (`24 A`) memory feed** on the `12ch-DDR5-RDIMM` EVT Rev 1 baseboard (`132.6%` @ `250 W` / `140.7%` @ `350 W` ATX24-only overload without it).
- **Core VRM Sizing (`±40 mV` budget):** Propose **16-phase VRM (`4,700 uF` bulk)** for `250 W` NPU (`99.5%` pass, `28.2 mV` P50 / `34.7 mV` P90 droop, `5.8 mV` overshoot). `350 W` NPU requires `>= 20-phase` (`75.0%` pass, `36.2 mV` P50 / `43.6 mV` P90) plus tighter AVP/on-package decoupling.
- **Gate 5 PI/SI Co-Simulation Mandate:** `Z_pdn(f)` shows `Z_dc = 0.100 mOhm` vs. a **`7.39 mOhm` (`7.42 mOhm` on 20ph) `L_pkg–C_die` resonance peak at `7.34 MHz`** (`7,337.5 kHz`), exceeding flat `Z_target` (`0.228 mOhm` @ `250 W`, `0.163 mOhm` @ `350 W`). Gate 5 must validate package/interposer MLCC damping.
- **EVT Rev 1 Host & Storage I/O (**PROPOSED**):**
  - **Primary Host Link:** External PCI-SIG **CopprLink PCIe Gen5 x16** (`2.87 s` / 150 GB, `7.66 s` / 400 GB).
  - **Secondary Host Link (`USB4` — PROPOSED FOR V1):** Populate **USB4 controller/retimer + PCIe Gen5 mux/switch** on EVT Rev 1 (`99.45%` TB5 / `99.38%` TB4 decode retention with `OP_GRAPH_EXEC`; USB4 hot-unplug / surprise-removal semantics are mandatory Gate 2 & Gate 4 verification items).
  - **Optional M.2 NVMe Gen5 x4 Pass-Through (DEFERRED TO REV 2):** Omitted from EVT Rev 1 (`23.34 s` TB5 / `47.57 s` TB4 150 GB cold-load accepted when host-attached over USB4 vs. `2.87 s` over CopprLink x16).

---

## 6. Gate 1 Record (Unsigned) & Gate 2 Entry Criteria

All Gate 1 decisions are **PROPOSED** for **Gate 2** (entry blocked until sim evidence reproduces) (UNCP-W1 v1.0 frozen wire spec -> C11 ABI header + manifest + verifier; QEMU virtual device, Linux driver, and runtime deferred to Phase 2 `M1..M5`):

| # | Gate 1 Decision | Locked Choice |
| :---: | :--- | :--- |
| **1** | **Rev 1 Memory Standard** | **Track B: `12ch-DDR5-RDIMM`** (`350 W` AIO+Ducted, mandatory Aux PCIe 8-pin; `4x/6x-SOCAMM2` deferred to Rev 2) |
| **2** | **EVT Rev 1 USB4 Port** | **Populated in v1** (USB4 controller/retimer + PCIe Gen5 mux; surprise-removal mandatory in Gate 2/4) |
| **3** | **EVT Rev 1 M.2 NVMe Slot** | **Deferred to Rev 2** (omitted from EVT Rev 1) |

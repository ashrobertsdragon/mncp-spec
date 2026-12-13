# MNCP Prototype PRD & Gate 1 Architectural Decision Lock

**Status:** Gate 1 Draft (Pending User Sign-Off on 3 Scope Choices)
**Traceability:** [spec.md](spec.md) | [architecture-v0.1.md](architecture-v0.1.md) | [prototype-roadmap.md](prototype-roadmap.md) | [gate1-modeling-plan.md](gate1-modeling-plan.md) | [Gate 1 Rev 2.3 Report](sims/outputs/gate1-v2-report.md)

All 6 Gate 1 physics, fabric, PCB/SI, thermal, PDN, and economic simulations (`Sim 1–Sim 6`) pass their calibration and held-out validation gates (`25/25` `pytest` tests passing). This document locks the four foundational hardware decisions and defines the EVT Rev 1 scope required to enter **Gate 2** (`uncp-v0.2.md` + QEMU virtual UNCP device).

---

## 1. Quantitative EVT & Product Targets

| Parameter | EVT / Gen-1 Target | Verified Gate 1 Evidence (`Sim 1–Sim 6`) |
| :--- | :--- | :--- |
| **Primary Interactive Workload** | `MoE-235B-A22B` (`Q4_K_M`, 2K prompt) | Target: `TTFT <= 1.5 s`, `Decode >= 20 tok/s` |
| **Frontier Capacity Workload** | `MoE-671B-A37B-MLA` (`Q4_K_M`, 512 GB) | Fits modular `512 GB` 1DPC configurations |
| **Memory Capacity Range** | `256 GB – 512 GB` (modular, 1DPC) | Supports 1-to-2 tier capacity upgrades |
| **Local Memory Bandwidth** | `>= 600 GB/s` peak (`~420+ GB/s` sustained) | `4x-SOCAMM2` (`614.4 GB/s` peak) hits `21.2 tok/s`; `12ch-DDR5` (`614.4 GB/s` peak) hits `19.9 tok/s`; `6x-SOCAMM2` (`921.6 GB/s` peak) hits `30.9 tok/s` |
| **Compute TDP Tiers** | `250 W` nominal / `350 W` upper tier | `250 W` achieves quiet open-air (`26.0 dBA`); `350 W` requires `Unified AIO` (`6x-SOCAMM2`, `30.7 dBA`) or `AIO + ducted DIMM airflow` (`12ch-DDR5`, `31.2 dBA`) |
| **Desktop Acoustic Ceiling** | `<= 35 dBA` (`20–35 °C` ambient) | `26.0 dBA` (`4x-SOCAMM2`, `250 W`); `30.7–31.2 dBA` (`350 W` AIO configs) |
| **Prototype vs. Production Cost (`512 GB`)** | Low-vol EVT/pilot (`100 u`) vs. `1k u` production | `100 u`: `$9,464` P50 recurring / `$22,562` mean NRE-loaded (`4x-SOCAMM2`), `$8,282` P50 / `$21,461` mean loaded (`12ch-DDR5`, `$13,092` mean NRE/u). `1k u`: `$9,061` P50 / `$10,386` mean loaded (`4x-SOCAMM2`), `$7,870` P50 / `$9,262` mean loaded (`12ch-DDR5`) |
| **Target Street & 5-Yr TCO (`512 GB`, `1k` vol)** | Beat Mac Studio M3 Ultra (`$9,499` / `$15,345` TCO) & 1S server workstations (`$10,200–$12,500` / `$16,076–$19,332` TCO) | `12ch-DDR5` turnkey `$7,870` P50 (`$12,135` mean loaded 5-yr TCO; `$7,406` mean BYO-RAM 5-yr loaded TCO / `$3,223` mean Gen-1 acquisition); `4x-SOCAMM2` `$9,061` P50; `6x-SOCAMM2` `$9,107` P50 (`$12,975` mean loaded 5-yr TCO) |

---

## 2. Decision 1: Gen-1 Compute Silicon (**LOCKED**)

- **Decision:** Lock **Partner Third-Party NPU Silicon** (`>= 250 TOPS` dense prefill compute, `>= 64 MB` on-die SRAM, exposed multi-channel memory + PCIe Gen5 x16) as the EVT Rev 1 and commercial Gen-1 Compute Module.
- **Evidence (`Sim 1`):** On `MoE-235B-A22B Q4_K_M`, `Entry-Partner-NPU` achieves `TTFT = 0.90 s [0.82–1.01 s]`, whereas `Agilex7-M-FPGA-Est` (`5.24 s [4.69–5.95 s]`) and `High-Versal-FPGA-Est` (`2.27 s [2.05–2.56 s]`) both score **0.0% pass probability** across every memory tier.
- **Role of FPGAs:** Off-the-shelf PCIe Gen5 FPGA dev kits are restricted strictly to **Gate 4 Bridge/UNCP RTL bring-up** and the **Rev 1 Baseboard Bridge Controller**—never as the commercial Gen-1 compute module.

---

## 3. Decision 2: Rev 1 Memory Standard (**MRDIMM ELIMINATED; TWO FINALISTS FOR SIGN-OFF**)

- **Eliminated Options:**
  - `8ch-DDR5-6400`: `13.5 tok/s` P50 (`0.0%` MoE-235B pass).
  - `12ch-MRDIMM-8800` (eliminated as quiet-desktop default): Fails open-air thermal (`98.0 °C`, `4.0%` feasibility), requires `46.0 dBA` (`iPPC3000`) on ducted air or AIO+ducted (`66.3 °C`, `74.6%` feasibility), requires mandatory Aux PCIe 8-pin (`201.8%` ATX24 overload), and costs `$11,382` mean (`$11,356` P50) recurring turnkey / `$15,885` mean loaded 5-yr TCO—losing to both DDR5 and SOCAMM2.

| Criterion | Track A1: `4x-SOCAMM2` (`250 W`) | Track A2: `6x-SOCAMM2` (`350 W`, Conditional) | Track B: `12ch-DDR5-RDIMM` (`350 W`) |
| :--- | :--- | :--- | :--- |
| **Bus / Peak BW** | 512-bit / `614.4 GB/s` | 768-bit / `921.6 GB/s` | 768-bit / `614.4 GB/s` |
| **MoE-235B Decode & Pass** | `21.2 tok/s [18.0–24.5]` (`67.8%`) | `30.9 tok/s [26.1–35.7]` (`100.0%`) | `19.9 tok/s [17.0–23.4]` (`48.2%`) |
| **MoE-671B Decode / `$/tok/s`** | `14.4 tok/s` / `$633` | `21.3 tok/s` / `$431` | `13.5 tok/s` / `$587` |
| **PCB Fit / Trace / Layers** | ATX (`4.63 in`), `12–18L`, `2,891–3,637` pins | ATX (`6.02 in`), `12–20L`, `4,083–5,155` pins | ATX (`6.36 in`), `12–20L`, `3,975–4,974` pins |
| **RAM SI (`Sim 3`)** | **100.0%** FR408HR / Megtron-6 (`0.0%` FR-4) | **0.0%** FR-4 / FR408HR / Megtron-6 (`>5.5 in`) | **100.0%** FR-4 / FR408HR / Megtron-6 |
| **Thermal (`20–35 °C`)** | **100.0%** open-air (`40.2 °C`, `26.0 dBA`) | `86.8%` Unified AIO (`37.4 °C`, `30.7 dBA`) | `75.4%` AIO + Ducted (`42.9 °C`, `31.2 dBA`) |
| **Power Connectors (`Sim 5`)** | ATX24-only OK (`63.5%`, `P_sys = 340.6 W`) | ATX24-only OK (`81.6%`, `P_sys = 462.9 W`) | **Aux PCIe 8-pin mandatory** (`140.7%` ATX24-only fail) |
| **512 GB Street (`1k` vol)** | `$9,061` P50 turnkey | `$9,107` P50 turnkey (`$12,975` mean loaded 5-yr TCO) | **`$7,870` P50** (`$12,135` mean loaded / **`$7,406` mean BYO-RAM** 5-yr TCO) |

- **Gate 1 Recommendation (Sign-Off #1):** Adopt **Track A (`4x-SOCAMM2` baseline on ATX at `250 W` for zero-risk EVT SI/thermal/power; upgradeable to `6x-SOCAMM2` *only if* Gate 3/5 packaging shrinks max RAM trace `< 5.5 in` and clears low-volume SOCAMM2 procurement)** as primary product direction, with **Track B (`12ch-DDR5-RDIMM`)** as the immediate fallback if SOCAMM2 MOQ/pricing blocks Gate 3.

---

## 4. Decision 3: Internal Fabric, Host Link & Bridge Architecture (**LOCKED**)

- **Internal Bridge↔NPU Fabric:** Lock **Internal PCIe Gen5 x16** (`2.87 s` for 150 GB / `7.66 s` for 400 GB cold load over CopprLink x16 vs. `5.44 s` / `14.50 s` on Internal x8).
- **UNCP Queueing & Graph Execution:** Lock **pipelined asynchronous SQE/CQE ring + `OP_GRAPH_EXEC`** (`99.53%` decode retention on CopprLink x16 and `99.38%` on USB4-40G-TB4 with `4.2–5.8 MB` Bridge SRAM, avoiding the `6.61%` stall / `93.39%` retention of `Per-Layer-Sync-Barrier` on TB4).
- **Bridge Controller Silicon:** Lock **Discrete Bridge FPGA** for EVT Rev 1 and early production (Sim 6 proves Bridge ASIC vs. FPGA break-even is **~24,994 units**). Keep the **Processor Interface ICD** forward-compatible with a Rev 2 integrated-host-link Compute Module (`No-Bridge` saves **$495/unit** P50 at `1,000` units and lowers `6x-SOCAMM2` 5-yr loaded TCO from `$12,975` mean / `$12,951` P50 to `$12,508` mean / `$12,496` P50).
- **PCB Laminate:** Lock **FR408HR** minimum (Megtron-6 optional) to guarantee `100.0%` joint PCIe Gen5 no-retimer SI across all ATX and E-ATX candidate boards (`SSI-EEB-12ch-MRDIMM-8800` scores `99.4%` on FR408HR, `100.0%` on Megtron-6).

---

## 5. Decision 4: Power, PDN & EVT Rev 1 Scope Lock

- **Board Power Rules (`Sim 5`):** `1x EPS 8-pin` (`24 A`) for `250 W` NPU (`75.9%` util) or `2x EPS 8-pin` for `350 W` NPU. Any DDR5/MRDIMM board **must** include a dedicated Aux PCIe 8-pin (`24 A`) memory feed (`102.9%–201.8%` ATX24-only overload without it). SOCAMM2 boards operate safely on ATX 24-pin alone (`63.5%–91.7%`).
- **Core VRM Sizing (`±40 mV` budget):** Lock **16-phase VRM (`4,700 uF` bulk)** for `250 W` NPU (`99.5%` pass, `28.2 mV` P50 / `34.7 mV` P90 droop, `5.8 mV` overshoot). `350 W` NPU requires `>= 20-phase` (`75.0%` pass, `36.2 mV` P50 / `43.6 mV` P90) plus tighter AVP/on-package decoupling.
- **Gate 5 PI/SI Co-Simulation Mandate:** `Z_pdn(f)` shows `Z_dc = 0.100 mOhm` vs. a **`7.39 mOhm` (`7.42 mOhm` on 20ph) `L_pkg–C_die` resonance peak at `7.34 MHz`** (`7,337.5 kHz`), exceeding flat `Z_target` (`0.228 mOhm` @ `250 W`, `0.163 mOhm` @ `350 W`). Gate 5 must validate package/interposer MLCC damping.
- **EVT Rev 1 Host & Storage I/O:**
  - **Primary Host Link (LOCKED):** External PCI-SIG **CopprLink PCIe Gen5 x16**.
  - **USB4 Secondary Port (Sign-Off #2):** Recommend **deferring physical USB4 controller/mux population to Rev 2** (CopprLink-only EVT Rev 1) while keeping UNCP wire protocol USB4-ready (`Sim 2`: USB4-40G-TB4 retains `99.38%` decode efficiency, but cold-load is `47.57 s` / `126.86 s`).
  - **Optional M.2 NVMe Gen5 x4 Pass-Through (Sign-Off #3):** `Local-P2P-NVMe-Gen5-x4` loads `150 GB` in `11.67 s` (`4.1x` faster than USB4-40G-TB4), vs. `2.87 s` on CopprLink x16. Recommend **deferring/depopulating on CopprLink-only EVT Rev 1**.

---

## 6. Gate 2 Entry Criteria & Open Sign-Off Decisions

Before freezing `uncp-v0.2.md` and launching the Gate 2 **QEMU Virtual PCIe Class `0x12` UNCP Device**, confirm these three choices:

| # | Gate 1 Open Choice | Recommended Option | Alternative Option |
| :---: | :--- | :--- | :--- |
| **1** | **Rev 1 Memory Track** | **Track A:** `4x-SOCAMM2` (`250 W` ATX baseline; `6x-SOCAMM2` if `< 5.5 in` SI + MOQ clear) | **Track B:** `12ch-DDR5-RDIMM` (`350 W` AIO+Ducted + Aux PCIe 8-pin; lowest turnkey & BYO-RAM TCO) |
| **2** | **EVT Rev 1 USB4 Port** | **Defer to Rev 2** (CopprLink-only EVT; protocol stays USB4-ready) | Populate USB4 controller/mux on EVT Rev 1 |
| **3** | **EVT Rev 1 M.2 NVMe Slot** | **Defer/depopulate on EVT Rev 1** (unneeded with `2.87 s` CopprLink load) | Populate pass-through M.2 Gen5 x4 behind PCIe switch |

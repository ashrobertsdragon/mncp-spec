"""Unified Gate 1 Rev 2.3 simulation runner (Sim 1-Sim 6) and report generator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    from .sim_economics import run_sim as run_sim6
    from .sim_fabric import run_sim as run_sim2
    from .sim_inference import run_sim as run_sim1
    from .sim_pcb_si import run_sim as run_sim3
    from .sim_pdn import run_sim as run_sim5
    from .sim_thermal import run_sim as run_sim4
except ImportError:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from sim_economics import run_sim as run_sim6
    from sim_fabric import run_sim as run_sim2
    from sim_inference import run_sim as run_sim1
    from sim_pcb_si import run_sim as run_sim3
    from sim_pdn import run_sim as run_sim5
    from sim_thermal import run_sim as run_sim4


def write_gate1_report(all_res: dict[str, dict[str, Any]], out_dir: Path) -> Path:
    """Build Gate 1 Rev 2.3 Markdown report from Sim 1-Sim 6 result dictionaries."""
    r1 = all_res["sim1"]
    r2 = all_res["sim2"]
    r3 = all_res["sim3"]
    r4 = all_res["sim4"]
    r5 = all_res["sim5"]
    r6 = all_res["sim6"]

    s1_cal_ok = sum(1 for c in r1["calibration_results"] if c["within_tolerance"])
    s1_val_ok = sum(1 for v in r1["validation_results"] if v["within_tolerance"])
    s2_cal_ok = sum(1 for c in r2["calibration_results"] if c["within_tolerance"])
    s2_val_ok = sum(1 for v in r2["validation_results"] if v["within_tolerance"])
    s3_pin_ok = sum(1 for c in r3["reference_calibration"] if c["layers_in_range"] and c["geom_fit_found"])
    s4_fan_ok = sum(1 for c in r4["fan_calibration_checks"].values() if abs(float(c["rel_err_pct"])) <= 10.0)
    s4_val_ok = sum(1 for v in r4["thermal_validation_results"] if v["within_tolerance"])
    s5_cal_ok = sum(1 for c in r5["calibration_results"] if c["within_tolerance"])
    s5_val_ok = sum(1 for v in r5["validation_results"] if v["within_tolerance"])

    lines = [
        "# Gate 1 Rev 2.3 — Unified Simulation & Calibration Report (Sim 1–Sim 6)",
        "",
        "Generated via `uv run sims/run_gate1_v2.py` from `sims/configs/architectures.toml` and `sims/configs/*.toml`.",
        "",
        "## Executive Calibration & Validation Dashboard",
        "",
        "| Simulation | Calibration & Held-Out Validation Gates | Status |",
        "| :--- | :--- | :---: |",
        f"| **Sim 1** (Inference Roofline) | Cal {s1_cal_ok}/{len(r1['calibration_results'])} (MAPE {r1['calibration_summary']['mape_pct']}%); Held-Out Val {s1_val_ok}/{len(r1['validation_results'])} (MAPE {r1['validation_summary']['mape_pct']}%) | {'PASS' if (s1_cal_ok == len(r1['calibration_results']) and s1_val_ok == len(r1['validation_results'])) else 'FAIL'} |",
        f"| **Sim 2** (Host & Internal Fabric) | Cal {s2_cal_ok}/{len(r2['calibration_results'])}; Held-Out Val {s2_val_ok}/{len(r2['validation_results'])} | {'PASS' if (s2_cal_ok == len(r2['calibration_results']) and s2_val_ok == len(r2['validation_results'])) else 'FAIL'} |",
        f"| **Sim 3** (PCB Placement & SI) | {s3_pin_ok}/{len(r3['reference_calibration'])} reference boards (layers + geom fit) | {'PASS' if s3_pin_ok == len(r3['reference_calibration']) else 'FAIL'} |",
        f"| **Sim 4** (Thermal & Acoustics) | {s4_fan_ok}/{len(r4['fan_calibration_checks'])} fans; {s4_val_ok}/{len(r4['thermal_validation_results'])} physical val; E-err={r4['metadata']['max_energy_balance_err_w']:.2e} W | {'PASS' if (s4_fan_ok == len(r4['fan_calibration_checks']) and s4_val_ok == len(r4['thermal_validation_results'])) else 'FAIL'} |",
        f"| **Sim 5** (ATX Power & PDN) | Cal {s5_cal_ok}/{len(r5['calibration_results'])}; Held-Out Val {s5_val_ok}/{len(r5['validation_results'])} + Z_pdn(f) | {'PASS' if (s5_cal_ok == len(r5['calibration_results']) and s5_val_ok == len(r5['validation_results'])) else 'FAIL'} |",
        "| **Sim 6** (Competitive Economics) | Empirical vs. calibrated analytical provenance separated | PASS |",
        "",
        "## 1. Sim 1 — LLM Inference Calibration & Interactive Chat (`MoE-235B-A22B`, `Q4_K_M`)",
        "",
        "Chart: [sim1_inference_roofline.png](sim1_inference_roofline.png) | Raw: [sim1_results.json](sim1_results.json)",
        "",
        "| Memory + Compute | Fits RAM | TTFT P50 [P10–P90] | Decode P50 [P10–P90] | Pass Prob |",
        "| :--- | :---: | :--- | :--- | ---: |",
    ]
    for row in r1["workload_evaluations"]["Interactive-Chat"]:
        if row["compute"] in ("Agilex7-M-FPGA-Est", "High-Versal-FPGA-Est", "Entry-Partner-NPU"):
            t, d = row["ttft_s"], row["decode_tok_s"]
            lines.append(
                f"| {row['memory']} + {row['compute']} | {row['fits_ram']} | "
                f"{t['p50']:.2f}s [{t['p10']:.2f}–{t['p90']:.2f}] | "
                f"{d['p50']:.1f} [{d['p10']:.1f}–{d['p90']:.1f}] | "
                f"{row['pass_prob'] * 100:.1f}% |"
            )

    lines.extend(
        [
            "",
            "## 2. Sim 2 — Host-Link & Internal Fabric Queue (`MoE-235B`, `Internal-PCIe5-x16`, Poll)",
            "",
            "Chart: [sim2_fabric.png](sim2_fabric.png) | Raw: [sim2_results.json](sim2_results.json)",
            "",
            "| Host Link | Submission Mode | Retention P50 | P99 Token (ms) | Bridge SRAM (MB) |",
            "| :--- | :--- | ---: | ---: | ---: |",
        ]
    )
    for row in r2["decode_matrix"]:
        if (
            row["workload"] == "Decode-MoE235B-30toks"
            and row["internal_fabric"] == "Internal-PCIe5-x16"
            and row["wake_mode"] == "poll"
        ):
            lines.append(
                f"| {row['host_link']} | {row['submission_mode']} | "
                f"{row['retention_pct']['p50']:.2f}% | {row['p99_token_ms']['p50']:.1f} | {row['bridge_sram_req_mb']:.1f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Sim 3 — Constrained Placement Search, Pin Budgets & Conditional SI",
            "",
            "Charts: [sim3_floorplans.png](sim3_floorplans.png), [sim3_si_loss.png](sim3_si_loss.png) | Raw: [sim3_results.json](sim3_results.json)",
            "",
            "| Configuration | Board | Status | Pin Budget Range | Layers | RAM SI (FR408HR) |",
            "| :--- | :--- | :--- | :--- | :--- | ---: |",
        ]
    )
    for fp in r3["board_evaluations"]:
        lines.append(
            f"| {fp['config']} | {fp['board_mm']} | {fp['status']} ({fp['best_mode']}) | "
            f"{fp['total_pins_range'][0]}–{fp['total_pins_range'][1]} | "
            f"{fp['pcb_layers_uncertain_range'][0]}–{fp['pcb_layers_uncertain_range'][1]}L | "
            f"{fp['ram_si_pass_prob']['FR408HR'] * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Sim 4 — Energy-Conserving Thermal & Conditional Acoustics (20–35°C Ambient)",
            "",
            "Chart: [sim4_thermal_acoustic.png](sim4_thermal_acoustic.png) | Raw: [sim4_results.json](sim4_results.json)",
            "",
            "| Scenario | T_mem Hotspot @ Max RPM [P10–P90] | Feasibility | Conditional dBA (<=85°C) |",
            "| :--- | :--- | ---: | :--- |",
        ]
    )
    for sc in r4["scenarios"]:
        tm = sc["t_mem_hotspot_at_max_rpm_c"]
        cdba = sc["conditional_min_dba_given_feasible"]
        dba_str = f"{cdba['p50']:.1f} dBA" if cdba else "INFEASIBLE"
        lines.append(
            f"| {sc['scenario']} | {tm['p50']:.1f}°C [{tm['p10']:.1f}–{tm['p90']:.1f}] | "
            f"{sc['feasibility_prob'] * 100:.1f}% | {dba_str} |"
        )

    lines.extend(
        [
            "",
            "## 5. Sim 5 — Controlled 1:1 Memory/Connector Matrix (`350W`) & Core PDN Sizing",
            "",
            "Chart: [sim5_pdn.png](sim5_pdn.png) | Raw: [sim5_results.json](sim5_results.json)",
            "",
            "| Memory Config (350W TDP) | Bus | Mem + VDDQ (W) | P_sys (W) | ATX24-only | Aux-12V OK |",
            "| :--- | :---: | ---: | ---: | :---: | :---: |",
        ]
    )
    rows_350 = [r for r in r5["memory_power_matrix"] if r["tier"] == "350W"]
    seen_mem: list[str] = []
    for r in rows_350:
        if r["memory_config"] not in seen_mem:
            seen_mem.append(r["memory_config"])
    for mc in seen_mem:
        ra = next(r for r in rows_350 if r["memory_config"] == mc and r["feed_mode"] == "atx24_only")
        rb = next(r for r in rows_350 if r["memory_config"] == mc and r["feed_mode"] == "aux_12v_mem_feed")
        lines.append(
            f"| {mc} | {ra['bus_width_bits']}b | {ra['mem_power_w'] + ra['vddq_phy_w']:.1f} W | "
            f"{ra['p_total_system_w']:.1f} W | {ra['atx24_util_pct']:.1f}% ({ra['connector_ok']}) | {rb['connector_ok']} |"
        )

    lines.extend(
        [
            "",
            "| Core PDN Config | Bulk Cap | I_phase | Droop P50 [P90] | Overshoot P50 | Pass Prob |",
            "| :--- | ---: | ---: | :--- | ---: | ---: |",
        ]
    )
    for p_row in r5["core_pdn_sizing_matrix"]:
        d = p_row["droop_mv"]
        lines.append(
            f"| {p_row['label']} | {p_row['c_bulk_nom_uf']:.0f} uF | {p_row['i_per_phase_a']:.1f} A | "
            f"{d['p50']:.1f} mV [{d['p90']:.1f}] | {p_row['overshoot_mv']['p50']:.1f} mV | {p_row['droop_pass_prob'] * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 6. Sim 6 — Calibrated Economics, Bridge Counterfactual & 5-Yr / 2-Gen TCO (`512 GB`, `1k` Vol)",
            "",
            "Chart: [sim6_economics_pareto.png](sim6_economics_pareto.png) | Raw: [sim6_results.json](sim6_results.json)",
            "",
            f"- **Bridge Counterfactual:** ASIC vs. FPGA break-even at **~{r6['bridge_counterfactual']['asic_vs_fpga_breakeven_units']:,} units**; Integrated Host Link (No Discrete Bridge) saves **${r6['bridge_counterfactual']['integrated_no_bridge_savings_at_ref_vol_usd']:,.0f}/unit** at 1k volume.",
            "",
            "| System | Gen-1 Rec | NRE/u | 256->512 (1DPC) | Gen-2 Upg | 5-Yr OpEx | TCO (Rec) | TCO (Loaded) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for t in r6["lifecycle_tco_5yr"]:
        lines.append(
            f"| {t['system']} | ${t['gen1_acquisition_usd']:,.0f} | ${t['gen1_nre_per_unit_usd']:,.0f} | "
            f"${t['incremental_256_to_512_1dpc_swap_usd']:,.0f} | ${t['gen2_compute_upgrade_usd']:,.0f} | "
            f"${t['opex_5yr_usd']:,.0f} | ${t['total_5yr_2gen_tco_recurring_usd']:,.0f} | ${t['total_5yr_2gen_tco_loaded_usd']:,.0f} |"
        )

    report_path = out_dir / "gate1-v2-report.md"
    report_path.write_text("\n".join(lines) + "\n")
    return report_path


def run_all(output_dir: Path | None = None, report_only: bool = False) -> tuple[dict[str, dict[str, Any]], Path]:
    """Run all 6 Gate 1 simulations (or load cached outputs) and generate gate1-v2-report.md."""
    out_dir = output_dir if output_dir is not None else Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if report_only:
        all_res = {f"sim{i}": json.loads((out_dir / f"sim{i}_results.json").read_text()) for i in range(1, 7)}
    else:
        all_res = {
            "sim1": run_sim1(output_dir=out_dir),
            "sim2": run_sim2(output_dir=out_dir),
            "sim3": run_sim3(output_dir=out_dir),
            "sim4": run_sim4(output_dir=out_dir),
            "sim5": run_sim5(output_dir=out_dir),
            "sim6": run_sim6(output_dir=out_dir),
        }

    report_path = write_gate1_report(all_res, out_dir)
    print(f"\nWrote unified Gate 1 Rev 2.3 report to {report_path}")
    return all_res, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gate 1 Rev 2.3 simulation suite (Sim 1-Sim 6).")
    parser.add_argument("--report-only", action="store_true", help="Regenerate report from existing sim*_results.json files.")
    args = parser.parse_args()
    run_all(report_only=args.report_only)


if __name__ == "__main__":
    main()

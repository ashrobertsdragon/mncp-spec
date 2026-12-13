"""Sim 3 (Rev 2.3): Constrained Placement Search, Multi-Rail Pin Budgets, Routing Layers & Full SI."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

try:
    from .common import load_toml, load_unified_architectures, oat_sensitivity, parse_param, summarize_samples
except ImportError:  # pragma: no cover
    from common import load_toml, load_unified_architectures, oat_sensitivity, parse_param, summarize_samples


@dataclass(frozen=True)
class Rect:
    name: str
    x: float
    y: float
    w: float
    h: float
    cat: str

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    def min_gap_to(self, other: Rect) -> float:
        dx = max(0.0, other.x - (self.x + self.w), self.x - (other.x + other.w))
        dy = max(0.0, other.y - (self.y + self.h), self.y - (other.y + other.h))
        if dx == 0.0 and dy == 0.0:
            ox = min(self.x + self.w, other.x + other.w) - max(self.x, other.x)
            oy = min(self.y + self.h, other.y + other.h) - max(self.y, other.y)
            return -min(ox, oy)
        return float(np.hypot(dx, dy))


def _eval_layout(board_w: float, board_h: float, margin: float, clearance: float, rects: list[Rect]) -> tuple[int, float, float, float]:
    violations = 0
    min_edge_gap = 1e9
    min_comp_gap = 1e9
    for r in rects:
        eg = min(r.x - margin, r.y - margin, (board_w - margin) - (r.x + r.w), (board_h - margin) - (r.y + r.h))
        min_edge_gap = min(min_edge_gap, eg)
        if eg < 0.0:
            violations += 1
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            g = rects[i].min_gap_to(rects[j])
            min_comp_gap = min(min_comp_gap, g)
            if g < clearance:
                violations += 1

    npu = next(r for r in rects if r.cat == "npu")
    io = next(r for r in rects if r.cat == "io")
    bridges = [r for r in rects if r.cat == "bridge"]
    ram_dist = sum(abs(r.cx - npu.cx) + abs(r.cy - npu.cy) for r in rects if r.cat == "ram")
    if bridges:
        br = bridges[0]
        # Weight Bridge->I/O and Bridge->NPU equally so Bridge sits between Rear I/O and NPU
        br_cost = 2.0 * (abs(br.cx - io.cx) + abs(br.cy - io.cy)) + 2.0 * (abs(br.cx - npu.cx) + abs(br.cy - npu.cy))
    else:
        br_cost = 2.0 * (abs(npu.cx - io.cx) + abs(npu.cy - io.cy))
    return violations, ram_dist + br_cost, float(min_edge_gap), float(min_comp_gap)


def search_constrained_placement(
    board_w: float,
    board_h: float,
    margin: float,
    mem_topology: str,
    n_channels: int,
    restarts: int = 30,
    iters: int = 250,
    seed: int = 42,
    has_discrete_bridge: bool = True,
    footprints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Constrained placement search across orientations, split memory banks, VRM & cooler footprints."""
    fp = footprints or {
        "clearance_mm": 1.5,
        "rear_io_w_mm": 159.0, "rear_io_h_mm": 24.0,
        "atx24_w_mm": 12.0, "atx24_h_mm": 54.0,
        "eps12v_w_mm": 48.0, "eps12v_h_mm": 13.0,
        "npu_air_ko_mm": 88.0, "npu_aio_ko_mm": 72.0,
        "bridge_w_mm": 46.0, "bridge_h_mm": 46.0,
        "vrm_w_mm": 116.0, "vrm_h_mm": 28.0,
        "ddr5_dimm_len_mm": 140.0, "ddr5_dimm_w_mm": 9.0, "ddr5_dimm_pitch_mm": 10.5,
        "socamm2_len_mm": 90.0, "socamm2_w_mm": 15.0, "socamm2_pitch_mm": 17.5,
    }
    clearance = float(fp["clearance_mm"])
    is_dimm = mem_topology in ("DDR5_DIMM", "dimm")
    slot_len_mm = float(fp["ddr5_dimm_len_mm"] if is_dimm else fp["socamm2_len_mm"])

    rng = np.random.default_rng(seed)
    best_viol = 10**9
    best_cost = 1e12
    best_edge_gap = -1e9
    best_comp_gap = -1e9
    best_rects: list[Rect] = []
    best_desc = ""
    best_cooler = "standard_air"

    io_rect = Rect("Rear_IO", 8.0, board_h - float(fp["rear_io_h_mm"]) - 6.0, float(fp["rear_io_w_mm"]), float(fp["rear_io_h_mm"]), "io")
    atx24_rect = Rect("ATX_24Pin", board_w - float(fp["atx24_w_mm"]) - 5.0, 120.0, float(fp["atx24_w_mm"]), float(fp["atx24_h_mm"]), "power")
    # Standard ATX EPS 12V near top-center/right clearing Rear I/O (x=8..167)
    eps_rect = Rect("EPS_12V_x2", 174.0, board_h - float(fp["eps12v_h_mm"]) - 5.0, float(fp["eps12v_w_mm"]), float(fp["eps12v_h_mm"]), "power")

    bank_modes = ["split_lr_vert", "split_tb_horiz", "quad_split"]
    cooler_opts = [("standard_air", float(fp["npu_air_ko_mm"])), ("compact_aio", float(fp["npu_aio_ko_mm"]))]
    eval_count = 0

    for _ in range(restarts):
        mode = bank_modes[int(rng.integers(0, len(bank_modes)))]
        cooler_name, ko = cooler_opts[int(rng.integers(0, len(cooler_opts)))]
        if mode == "split_lr_vert":
            vrm_side = int(rng.choice([0, 3]))
        elif mode == "split_tb_horiz":
            vrm_side = int(rng.choice([1, 2]))
        else:
            vrm_side = int(rng.integers(0, 4))

        npu_x = float(rng.uniform(40.0, max(45.0, board_w - ko - 45.0)))
        npu_y = float(rng.uniform(55.0, max(60.0, board_h - ko - 55.0)))
        br_x = float(rng.uniform(10.0, 120.0))
        br_y = float(rng.uniform(board_h - 115.0, board_h - 80.0))

        for step in range(iters):
            step_scale = max(0.15, 1.0 - step / iters)
            cand_npu_x = float(np.clip(npu_x + rng.normal(0, 18.0 * step_scale), 20.0, board_w - ko - 20.0))
            cand_npu_y = float(np.clip(npu_y + rng.normal(0, 18.0 * step_scale), 35.0, board_h - ko - 35.0))
            cand_br_x = float(np.clip(br_x + rng.normal(0, 15.0 * step_scale), 6.0, board_w - float(fp["bridge_w_mm"]) - 6.0))
            cand_br_y = float(np.clip(br_y + rng.normal(0, 15.0 * step_scale), 10.0, board_h - float(fp["bridge_h_mm"]) - 32.0))

            npu_r = Rect("NPU_Socket_KO", cand_npu_x, cand_npu_y, ko, ko, "npu")
            vw, vh = float(fp["vrm_w_mm"]), float(fp["vrm_h_mm"])
            # Clear both DDR5 DIMM (140mm) and SOCAMM2 (90mm > 72mm AIO) overhang when placing VRM
            overhang = max(0.0, (slot_len_mm - ko) / 2.0)
            vrm_offset_y = overhang + 6.0 if mode == "split_lr_vert" else 6.0
            vrm_offset_x = overhang + 6.0 if mode == "split_tb_horiz" else 6.0
            if vrm_side == 0:
                vrm_r = Rect("VRM", cand_npu_x + (ko - vw) / 2.0, cand_npu_y + ko + vrm_offset_y, vw, vh, "vrm")
            elif vrm_side == 1:
                vrm_r = Rect("VRM", cand_npu_x + ko + vrm_offset_x, cand_npu_y + (ko - vw) / 2.0, vh, vw, "vrm")
            elif vrm_side == 2:
                vrm_r = Rect("VRM", cand_npu_x - vh - vrm_offset_x, cand_npu_y + (ko - vw) / 2.0, vh, vw, "vrm")
            else:
                vrm_r = Rect("VRM", cand_npu_x + (ko - vw) / 2.0, cand_npu_y - vh - vrm_offset_y, vw, vh, "vrm")

            ram_rects: list[Rect] = []
            if is_dimm:
                dl, dw, pitch = float(fp["ddr5_dimm_len_mm"]), float(fp["ddr5_dimm_w_mm"]), float(fp["ddr5_dimm_pitch_mm"])
                half = n_channels // 2
                if mode == "split_lr_vert":
                    for i in range(half):
                        ram_rects.append(Rect(f"DIMM_L{i}", cand_npu_x - 6.0 - (i + 1) * pitch, cand_npu_y + (ko - dl) / 2.0, dw, dl, "ram"))
                        ram_rects.append(Rect(f"DIMM_R{i}", cand_npu_x + ko + 6.0 + i * pitch, cand_npu_y + (ko - dl) / 2.0, dw, dl, "ram"))
                elif mode == "split_tb_horiz":
                    for i in range(half):
                        ram_rects.append(Rect(f"DIMM_T{i}", cand_npu_x + (ko - dl) / 2.0, cand_npu_y + ko + 6.0 + i * pitch, dl, dw, "ram"))
                        ram_rects.append(Rect(f"DIMM_B{i}", cand_npu_x + (ko - dl) / 2.0, cand_npu_y - 6.0 - (i + 1) * pitch, dl, dw, "ram"))
                else:
                    q = max(1, n_channels // 4)
                    for i in range(q):
                        ram_rects.append(Rect(f"DIMM_QL{i}", cand_npu_x - 6.0 - (i + 1) * pitch, cand_npu_y, dw, dl, "ram"))
                        ram_rects.append(Rect(f"DIMM_QR{i}", cand_npu_x + ko + 6.0 + i * pitch, cand_npu_y, dw, dl, "ram"))
                        ram_rects.append(Rect(f"DIMM_QB{i}", cand_npu_x + (ko - dl) / 2.0, cand_npu_y - 6.0 - (i + 1) * pitch, dl, dw, "ram"))
                        if len(ram_rects) < n_channels:
                            ram_rects.append(Rect(f"DIMM_QT{i}", cand_npu_x + (ko - dl) / 2.0, cand_npu_y + ko + 6.0 + i * pitch, dl, dw, "ram"))
            else:
                sl, sw, pitch = float(fp["socamm2_len_mm"]), float(fp["socamm2_w_mm"]), float(fp["socamm2_pitch_mm"])
                half = n_channels // 2
                if mode == "split_lr_vert" and n_channels <= 4:
                    for i in range(half):
                        ram_rects.append(Rect(f"SOC_L{i}", cand_npu_x - 6.0 - (i + 1) * pitch, cand_npu_y + (ko - sl) / 2.0, sw, sl, "ram"))
                        ram_rects.append(Rect(f"SOC_R{i}", cand_npu_x + ko + 6.0 + i * pitch, cand_npu_y + (ko - sl) / 2.0, sw, sl, "ram"))
                else:
                    # Relative to NPU: 2 left, 2 right, remaining modules arranged below/above NPU
                    for i in range(min(2, half)):
                        ram_rects.append(Rect(f"SOC_L{i}", cand_npu_x - 6.0 - (i + 1) * pitch, cand_npu_y + (ko - sl) / 2.0, sw, sl, "ram"))
                        ram_rects.append(Rect(f"SOC_R{i}", cand_npu_x + ko + 6.0 + i * pitch, cand_npu_y + (ko - sl) / 2.0, sw, sl, "ram"))
                    rem = n_channels - len(ram_rects)
                    for i in range(rem):
                        row, col = divmod(i, 2)
                        bx = cand_npu_x + (ko - 2 * sl - 8.0) / 2.0 + col * (sl + 8.0)
                        by = cand_npu_y - overhang - 6.0 - (row + 1) * pitch
                        ram_rects.append(Rect(f"SOC_B{i}", bx, by, sl, sw, "ram"))

            all_rects = [io_rect, atx24_rect, eps_rect, npu_r, vrm_r, *ram_rects]
            if has_discrete_bridge:
                all_rects.append(Rect("Bridge_FPGA", cand_br_x, cand_br_y, float(fp["bridge_w_mm"]), float(fp["bridge_h_mm"]), "bridge"))

            viol, cost, eg, cg = _eval_layout(board_w, board_h, margin, clearance, all_rects)
            eval_count += 1
            if (viol < best_viol) or (viol == best_viol and cost < best_cost):
                best_viol, best_cost, best_edge_gap, best_comp_gap, best_rects, best_desc, best_cooler = (
                    viol, cost, eg, cg, all_rects, mode, cooler_name
                )
                npu_x, npu_y, br_x, br_y = cand_npu_x, cand_npu_y, cand_br_x, cand_br_y

    npu = next(r for r in best_rects if r.cat == "npu")
    io = next(r for r in best_rects if r.cat == "io")
    bridges = [r for r in best_rects if r.cat == "bridge"]
    ram_boxes = [r for r in best_rects if r.cat == "ram"]

    # Include slot fanout half-length (0.35 * slot_len) + 8% length-matching meander factor
    fanout_in = (0.35 * slot_len_mm) / 25.4
    max_ram_in = max(1.08 * ((abs(r.cx - npu.cx) + abs(r.cy - npu.cy)) / 25.4 + fanout_in) for r in ram_boxes)
    if bridges:
        br = bridges[0]
        br_io_in = (abs(br.cx - io.cx) + abs(br.cy - io.cy)) / 25.4
        br_npu_in = (abs(br.cx - npu.cx) + abs(br.cy - npu.cy)) / 25.4
    else:
        br_io_in = (abs(npu.cx - io.cx) + abs(npu.cy - io.cy)) / 25.4
        br_npu_in = 0.0

    fit_found = best_viol == 0
    return {
        "fit_found": fit_found,
        "status": "FIT" if fit_found else "NO_FIT_FOUND_WITHIN_SEARCH_BUDGET",
        "min_violations": best_viol,
        "min_edge_margin_mm": round(best_edge_gap, 2),
        "min_component_clearance_mm": round(best_comp_gap, 2),
        "best_mode": best_desc,
        "cooler_option": best_cooler,
        "max_ram_trace_in": round(max_ram_in, 2),
        "bridge_to_io_in": round(br_io_in, 2),
        "bridge_to_npu_in": round(br_npu_in, 2),
        "total_evaluations": eval_count,
        "rects": best_rects,
    }


def derive_socket_pin_budget(
    mem_family_or_type: str,
    n_channels: int,
    npu_tdp_w: float,
    pin_cfg: dict[str, Any],
    pcie_lanes: int = 16,
    misc_pins_override: int | None = None,
) -> dict[str, Any]:
    """Derive explicit multi-rail power, memory, PCIe, misc, and reserved/ground socket pin budgets."""
    is_ddr5 = mem_family_or_type in ("ddr5", "DDR5_DIMM")
    if is_ddr5:
        lo_m, hi_m = pin_cfg["ddr5_pins_per_ch_range"]
        mem_nom = n_channels * int(pin_cfg["ddr5_pins_per_ch_nominal"])
        mem_range = [n_channels * int(lo_m), n_channels * int(hi_m)]
    else:
        lo_m, hi_m = pin_cfg["socamm2_pins_per_128b_range"]
        mem_nom = n_channels * int(pin_cfg["socamm2_pins_per_128b_nominal"])
        mem_range = [n_channels * int(lo_m), n_channels * int(hi_m)]

    a_lo = float(pin_cfg["pin_current_rating_a_low"])
    a_hi = float(pin_cfg["pin_current_rating_a_high"])

    rail_breakdown: dict[str, dict[str, Any]] = {}
    pwr_lo_sum, pwr_hi_sum = 0, 0
    if "power_rails" in pin_cfg:
        for rail_name, r in pin_cfg["power_rails"].items():
            v_rail = float(r.get("voltage_v", r.get("voltage_v_ddr5" if is_ddr5 else "voltage_v_lpddr5x")))
            watts = float(r["fixed_watts"]) if float(r["fixed_watts"]) > 0.0 else npu_tdp_w * float(r["tdp_share_frac"])
            amps = watts / v_rail
            min_p = int(r["min_pins"])
            pins_lo = max(min_p, 2 * int(np.ceil(amps / a_hi)))
            pins_hi = max(min_p, 2 * int(np.ceil(amps / a_lo)))
            pwr_lo_sum += pins_lo
            pwr_hi_sum += pins_hi
            rail_breakdown[rail_name] = {
                "voltage_v": v_rail,
                "watts": round(watts, 2),
                "current_a": round(amps, 1),
                "vdd_vss_pins_range": [pins_lo, pins_hi],
            }
    else:
        i_core = npu_tdp_w / float(pin_cfg["core_voltage_v"])
        pwr_lo_sum = 2 * int(np.ceil(i_core / a_hi))
        pwr_hi_sum = 2 * int(np.ceil(i_core / a_lo))

    pwr_nom = (pwr_lo_sum + pwr_hi_sum) // 2
    pins_per_lane = float(pin_cfg.get("pins_per_pcie5_lane", 8.75))
    pcie_pins = int(np.ceil(pcie_lanes * pins_per_lane))
    misc_pins = int(misc_pins_override if misc_pins_override is not None else pin_cfg["misc_clock_i2c_pins"])
    io_misc = pcie_pins + misc_pins
    res_mult = 1.0 + float(pin_cfg.get("reserved_mech_gnd_frac", 0.0))

    return {
        "mem_pins": mem_nom,
        "mem_pins_range": mem_range,
        "pwr_gnd_pins_range": [pwr_lo_sum, pwr_hi_sum],
        "rail_breakdown": rail_breakdown,
        "pcie_pins": pcie_pins,
        "misc_pins": misc_pins,
        "io_misc_pins": io_misc,
        "total_pins_nom": int(round((mem_nom + pwr_nom + io_misc) * res_mult)),
        "total_pins_range": [
            int(round((mem_range[0] + pwr_lo_sum + io_misc) * res_mult)),
            int(round((mem_range[1] + pwr_hi_sum + io_misc) * res_mult)),
        ],
    }


def estimate_pcb_layers(
    mem_topology: str,
    needs_mrdimm_isolation: bool,
    n_channels: int,
    pcie_lanes: int,
    total_pins_nom: int,
    routing_cfg: dict[str, Any],
) -> list[int]:
    """Derive uncertain [min_layers, max_layers] (even) from escape routing density & plane pairing."""
    is_dimm = mem_topology in ("DDR5_DIMM", "dimm")
    wires = n_channels * int(routing_cfg["wires_per_ddr5_ch"] if is_dimm else routing_cfg["wires_per_socamm2_mod"])
    escape_perimeter_in = float(routing_cfg["escape_perimeter_base_in"]) * np.sqrt(max(total_pins_nom, 2000) / 4000.0)
    sig_layers_lo = int(np.ceil(wires / (escape_perimeter_in * float(routing_cfg["tracks_per_inch_per_layer_high"]))))
    sig_layers_hi = int(np.ceil(wires / (escape_perimeter_in * float(routing_cfg["tracks_per_inch_per_layer_low"]))))

    pcie_extra = int(routing_cfg["pcie_io_extra_signal_layers"]) + (
        int(routing_cfg["pcie_high_lane_extra_layers"]) if pcie_lanes >= int(routing_cfg["pcie_high_lane_threshold"]) else 0
    )
    iso_extra = int(routing_cfg["mrdimm_extra_isolation_layers"]) if needs_mrdimm_isolation else 0

    raw_lo = int(np.ceil((sig_layers_lo + pcie_extra) * (1.0 + float(routing_cfg["plane_to_signal_ratio_low"])))) + iso_extra
    raw_hi = int(np.ceil((sig_layers_hi + pcie_extra) * (1.0 + float(routing_cfg["plane_to_signal_ratio_high"])))) + iso_extra
    even_lo = max(8, raw_lo + (raw_lo % 2))
    even_hi = max(even_lo + 2, raw_hi + (raw_hi % 2))
    return [even_lo, even_hi]


def insertion_loss_db_per_inch(
    freq_ghz: float,
    er: float,
    tan_d: float,
    k_rough: float,
    temp_humidity_derate: float = 1.0,
    crosstalk_db_per_in: float = 0.0,
) -> float:
    return float(0.045 * np.sqrt(freq_ghz) * k_rough + 2.312 * freq_ghz * np.sqrt(er) * tan_d * temp_humidity_derate + crosstalk_db_per_in)


def run_sim(config_path: Path | None = None, output_dir: Path | None = None) -> dict[str, Any]:
    base_dir = Path(__file__).resolve().parent
    if config_path is None:
        config_path = base_dir / "configs" / "pcb_si_params.toml"
    if output_dir is None:
        output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_toml(config_path)
    arch_raw = load_unified_architectures(config_path.parent)
    mem_arch = arch_raw["memory_architectures"]
    sim_cfg = raw["simulation"]
    rng = np.random.default_rng(int(sim_cfg["seed"]))
    n_mc = int(sim_cfg["mc_si_samples"])
    si_params = {k: parse_param(k, v) for k, v in raw["si_params"].items()}
    si_samples = {k: p.sample(rng, n_mc) for k, p in si_params.items()}

    # 1. Conditional Monte Carlo SI across ALL 4 interfaces x 3 laminates (attenuation + crosstalk + skew ceiling)
    laminates = [("FR-4", "er_fr4", "tan_d_fr4", True), ("FR408HR", "er_fr408hr", "tan_d_fr408hr", False), ("Megtron-6", "er_megtron6", "tan_d_megtron6", False)]
    si_mc: dict[str, dict[str, dict[str, Any]]] = {}
    si_raw_traces: dict[str, dict[str, np.ndarray]] = {}

    for iface_name, iface in raw["si_interfaces"].items():
        freq = float(iface["nyquist_freq_ghz"])
        tot_b = rng.triangular(float(iface["total_budget_db_low"]), float(iface["total_budget_db_nom"]), float(iface["total_budget_db_high"]), size=n_mc)
        nt_b = rng.triangular(float(iface["non_trace_loss_db_low"]), float(iface["non_trace_loss_db_nom"]), float(iface["non_trace_loss_db_high"]), size=n_mc)
        trace_budget = np.maximum(0.5, tot_b - nt_b)

        si_mc[iface_name] = {}
        si_raw_traces[iface_name] = {}
        for mat_label, er_k, td_k, is_fr4 in laminates:
            xtalk = float(iface["crosstalk_penalty_db_per_in_fr4"] if is_fr4 else iface["crosstalk_penalty_db_per_in_lowloss"])
            skew_cap = float(iface["skew_limit_in_fr4"] if is_fr4 else iface["skew_limit_in_lowloss"])
            db_in = np.array([
                insertion_loss_db_per_inch(
                    freq, float(si_samples[er_k][i]), float(si_samples[td_k][i]),
                    float(si_samples["k_cond_roughness"][i]), float(si_samples["temp_humidity_derate_mult"][i]),
                    xtalk,
                )
                for i in range(n_mc)
            ])
            max_len = np.minimum(trace_budget / db_in, skew_cap)
            si_raw_traces[iface_name][mat_label] = max_len
            si_mc[iface_name][mat_label] = {
                "nyquist_ghz": freq,
                "db_per_in_p50": round(float(np.median(db_in)), 3),
                "skew_limit_in": skew_cap,
                "max_trace_in": summarize_samples(max_len),
            }

    # 2. Constrained Placement Search + Pin Budget + Layer Estimator + Per-Board SI Pass Prob (including Bridge->NPU!)
    fp_results: list[dict[str, Any]] = []
    best_layouts: dict[str, tuple[float, float, list[Rect], dict[str, Any]]] = {}
    for idx, (label, cand_raw) in enumerate(raw["board_candidates"].items()):
        cand = dict(cand_raw)
        ak = str(cand.get("arch_key", ""))
        if not ak:
            for candidate_ak in mem_arch:
                if (
                    label.endswith(candidate_ak)
                    or (candidate_ak == "4x-SOCAMM2-LP5X" and label.endswith("4x-SOCAMM2"))
                    or (candidate_ak == "6x-SOCAMM2-LP5X" and label.endswith("6x-SOCAMM2"))
                    or (candidate_ak == "8x-SOCAMM2-LP5X" and label.endswith("8x-SOCAMM2"))
                ):
                    ak = candidate_ak
                    break
        if ak in mem_arch:
            ma = mem_arch[ak]
            cand["mem_interface"] = ma["mem_interface"]
            cand["mem_family"] = ma["mem_family"]
            cand["mem_topology"] = ma["mem_topology"]
            cand["needs_mrdimm_isolation"] = ma["needs_mrdimm_isolation"]
            cand["n_channels"] = ma["n_modules"]
            cand["bus_width_bits"] = ma["bus_width_bits"]
            cand["npu_tdp_w"] = cand.get("npu_tdp_w", ma["default_npu_tdp_w"])
        ff = raw["board_form_factors"][str(cand["form_factor"])]
        res = search_constrained_placement(
            float(ff["w_mm"]), float(ff["h_mm"]), float(ff["edge_margin_mm"]),
            str(cand["mem_topology"]), int(cand["n_channels"]),
            restarts=int(sim_cfg["search_restarts"]), iters=int(sim_cfg["search_iters"]),
            seed=int(sim_cfg["seed"]) + idx, has_discrete_bridge=bool(cand["has_discrete_bridge"]),
            footprints=raw["component_footprints"],
        )
        pins = derive_socket_pin_budget(
            str(cand["mem_family"]), int(cand["n_channels"]), float(cand["npu_tdp_w"]),
            raw["pin_budget"], pcie_lanes=int(cand["pcie_lanes_to_bridge"]),
        )
        layers_rng = estimate_pcb_layers(
            str(cand["mem_topology"]), bool(cand["needs_mrdimm_isolation"]), int(cand["n_channels"]),
            int(cand["pcie_lanes_to_bridge"]), int(pins["total_pins_nom"]), raw["routing_density"],
        )
        ram_iface = str(cand["mem_interface"])
        ram_pass_probs = {
            mat: round(float(np.mean(si_raw_traces[ram_iface][mat] >= res["max_ram_trace_in"])), 3)
            for mat, _, _, _ in laminates
        }
        pcie_io_probs = {
            mat: round(float(np.mean(si_raw_traces["PCIe-5.0-CopprLink"][mat] >= res["bridge_to_io_in"])), 3)
            for mat, _, _, _ in laminates
        }
        pcie_npu_probs = {
            mat: round(float(np.mean(si_raw_traces["PCIe-5.0-CopprLink"][mat] >= res["bridge_to_npu_in"])), 3)
            for mat, _, _, _ in laminates
        }
        pcie_joint_probs = {
            mat: round(
                float(np.mean(
                    (si_raw_traces["PCIe-5.0-CopprLink"][mat] >= res["bridge_to_io_in"])
                    & (si_raw_traces["PCIe-5.0-CopprLink"][mat] >= res["bridge_to_npu_in"])
                )),
                3,
            )
            for mat, _, _, _ in laminates
        }

        row = {
            "config": label,
            "form_factor": str(cand["form_factor"]),
            "board_mm": f"{int(ff['w_mm'])}x{int(ff['h_mm'])}",
            "mem_interface": ram_iface,
            "bus_width_bits": int(cand["bus_width_bits"]),
            "has_discrete_bridge": bool(cand["has_discrete_bridge"]),
            "fit_found": res["fit_found"],
            "status": res["status"],
            "min_violations": res["min_violations"],
            "min_edge_margin_mm": res["min_edge_margin_mm"],
            "min_component_clearance_mm": res["min_component_clearance_mm"],
            "best_mode": res["best_mode"],
            "cooler_option": res["cooler_option"],
            "max_ram_trace_in": res["max_ram_trace_in"],
            "bridge_to_io_in": res["bridge_to_io_in"],
            "bridge_to_npu_in": res["bridge_to_npu_in"],
            "pcb_layers_uncertain_range": layers_rng,
            "ram_si_pass_prob": ram_pass_probs,
            "pcie5_bridge_to_io_no_retimer_prob": pcie_io_probs,
            "pcie5_bridge_to_npu_no_retimer_prob": pcie_npu_probs,
            "pcie5_joint_no_retimer_prob": pcie_joint_probs,
            **pins,
        }
        fp_results.append(row)
        best_layouts[label] = (float(ff["w_mm"]), float(ff["h_mm"]), res["rects"], row)

    # 3. Reference Server Motherboard Calibration
    ref_cal: list[dict[str, Any]] = []
    for ref_name, rb in raw["reference_boards"].items():
        ff = raw["board_form_factors"][str(rb["form_factor"])]
        sock_ch = int(rb["socket_channels"])
        pins = derive_socket_pin_budget(
            str(rb["mem_family"]), sock_ch, float(rb["npu_tdp_w"]),
            raw["pin_budget"], pcie_lanes=int(rb["pcie_lanes"]), misc_pins_override=int(rb["misc_pins"]),
        )
        layers_rng = estimate_pcb_layers(
            str(rb["mem_topology"]), bool(rb["needs_mrdimm_isolation"]), int(rb["channels"]),
            int(rb["pcie_lanes"]), int(pins["total_pins_nom"]), raw["routing_density"],
        )
        geom = search_constrained_placement(
            float(ff["w_mm"]), float(ff["h_mm"]), float(ff["edge_margin_mm"]),
            str(rb["mem_topology"]), int(rb["channels"]), restarts=20, iters=200, seed=99,
            has_discrete_bridge=bool(rb["has_discrete_bridge"]), footprints=raw["component_footprints"],
        )
        actual_pins = int(rb["actual_socket_pins"])
        pin_rel_err = (pins["total_pins_nom"] - actual_pins) / actual_pins
        actual_layers = int(rb["actual_pcb_layers"])
        ref_cal.append(
            {
                "board": ref_name,
                "actual_pins": actual_pins,
                "derived_pins_nom": pins["total_pins_nom"],
                "derived_pins_range": pins["total_pins_range"],
                "pin_rel_err_pct": round(pin_rel_err * 100.0, 2),
                "actual_layers": actual_layers,
                "derived_layers_range": layers_rng,
                "layers_in_range": layers_rng[0] <= actual_layers <= layers_rng[1],
                "geom_fit_found": geom["fit_found"],
            }
        )

    # 4. Focused OAT Sensitivity (FR408HR on PCIe 5.0 and LPDDR5X-9600, no dummy zero-swing rows)
    fr408_keys = {"k_cond_roughness", "temp_humidity_derate_mult", "er_fr408hr", "tan_d_fr408hr"}
    fr408_defs = {k: v for k, v in si_params.items() if k in fr408_keys}
    base_fr408 = {k: p.value for k, p in fr408_defs.items()}

    pcie_if = raw["si_interfaces"]["PCIe-5.0-CopprLink"]
    pcie_b = float(pcie_if["total_budget_db_nom"]) - float(pcie_if["non_trace_loss_db_nom"])
    oat_pcie5 = oat_sensitivity(
        base_fr408, fr408_defs,
        lambda p: min(float(pcie_if["skew_limit_in_lowloss"]), pcie_b / insertion_loss_db_per_inch(16.0, p["er_fr408hr"], p["tan_d_fr408hr"], p["k_cond_roughness"], p["temp_humidity_derate_mult"], float(pcie_if["crosstalk_penalty_db_per_in_lowloss"]))),
    )
    lp_if = raw["si_interfaces"]["LPDDR5X-9600-SOCAMM2"]
    lp_b = float(lp_if["total_budget_db_nom"]) - float(lp_if["non_trace_loss_db_nom"])
    oat_lp5x = oat_sensitivity(
        base_fr408, fr408_defs,
        lambda p: lp_b / insertion_loss_db_per_inch(4.8, p["er_fr408hr"], p["tan_d_fr408hr"], p["k_cond_roughness"], p["temp_humidity_derate_mult"], float(lp_if["crosstalk_penalty_db_per_in_lowloss"])),
    )

    results = {
        "metadata": {
            "config": str(config_path),
            "search_restarts": int(sim_cfg["search_restarts"]),
            "mc_si_samples": n_mc,
            "form_factors_tested": sorted({r["form_factor"] for r in fp_results}),
        },
        "board_evaluations": fp_results,
        "reference_calibration": ref_cal,
        "si_conditional_all_interfaces": si_mc,
        "oat_sensitivity": {
            "pcie5_fr408hr_max_in": oat_pcie5,
            "lpddr5x_fr408hr_atten_budget_in": oat_lp5x,
        },
    }
    (output_dir / "sim3_results.json").write_text(json.dumps(results, indent=2))
    _plot_sim3(best_layouts, si_mc, output_dir)
    _print_summary(results)
    return results


def _plot_sim3(best_layouts: dict, si_mc: dict, output_dir: Path) -> None:
    colors = {"io": "#4c72b0", "power": "#dd8452", "npu": "#c44e52", "vrm": "#8172b3", "bridge": "#937860", "ram": "#55a868"}
    items = list(best_layouts.items())
    fig, axes = plt.subplots(2, 5, figsize=(18, 8), dpi=150)
    fig.suptitle("Sim 3 (Rev 2.3): Constrained Placement Search Across All Candidates", fontsize=12, fontweight="bold")
    for ax, (label, (bw, bh, rects, res)) in zip(axes.flat, items):
        ax.set_xlim(0, 340)
        ax.set_ylim(0, 340)
        ax.set_aspect("equal")
        ax.add_patch(patches.Rectangle((0, 0), bw, bh, fill=False, edgecolor="black", linewidth=1.8))
        for r in rects:
            ax.add_patch(patches.Rectangle((r.x, r.y), r.w, r.h, facecolor=colors[r.cat], alpha=0.65, edgecolor="black", linewidth=0.5))
        col = "green" if res["fit_found"] else "red"
        ax.set_title(f"{label}\n{res['best_mode']} | {res['pcb_layers_uncertain_range'][0]}-{res['pcb_layers_uncertain_range'][1]}L", fontsize=7.5, color=col)
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(items):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_dir / "sim3_floorplans.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)
    fig.suptitle("Sim 3 (Rev 2.3): Conditional Channel Loss + Crosstalk + Skew Budgets", fontsize=12, fontweight="bold")
    ifaces = list(si_mc.keys())
    x = np.arange(len(ifaces))
    w = 0.25
    for idx, (mat, col) in enumerate([("FR-4", "#c44e52"), ("FR408HR", "#dd8452"), ("Megtron-6", "#55a868")]):
        p50s = [si_mc[i][mat]["max_trace_in"]["p50"] for i in ifaces]
        yerr = [
            [max(0.0, si_mc[i][mat]["max_trace_in"]["p50"] - si_mc[i][mat]["max_trace_in"]["p10"]) for i in ifaces],
            [max(0.0, si_mc[i][mat]["max_trace_in"]["p90"] - si_mc[i][mat]["max_trace_in"]["p50"]) for i in ifaces],
        ]
        axes[0].bar(x + (idx - 1) * w, p50s, yerr=yerr, width=w, capsize=3, color=col, alpha=0.85, label=mat)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ifaces, rotation=15, ha="right", fontsize=8)
    axes[0].set_ylabel("Max Baseboard Trace Length (in, P10–P90)")
    axes[0].set_title("Max Trace Length (Loss + Crosstalk + Skew Ceiling)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    for idx, (mat, col) in enumerate([("FR-4", "#c44e52"), ("FR408HR", "#dd8452"), ("Megtron-6", "#55a868")]):
        dbs = [si_mc[i][mat]["db_per_in_p50"] for i in ifaces]
        axes[1].bar(x + (idx - 1) * w, dbs, width=w, color=col, alpha=0.85, label=mat)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ifaces, rotation=15, ha="right", fontsize=8)
    axes[1].set_ylabel("Effective Loss + Crosstalk (dB/inch)")
    axes[1].set_title("Effective Loss Rate at Nyquist Frequency")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "sim3_si_loss.png")
    plt.close(fig)


def _print_summary(results: dict[str, Any]) -> None:
    print("\n=== SIM 3 (REV 2.3): BOARD CANDIDATES, PINS, LAYERS & SI ===")
    for r in results["board_evaluations"]:
        print(
            f"  {r['config']:40s} | {r['status']:6s} ({r['best_mode']:14s}) | "
            f"Pins={r['total_pins_range'][0]}-{r['total_pins_range'][1]} | L={r['pcb_layers_uncertain_range'][0]}-{r['pcb_layers_uncertain_range'][1]} | "
            f"Br->IO={r['bridge_to_io_in']:.1f}in Br->NPU={r['bridge_to_npu_in']:.1f}in | "
            f"PCIe5_FR408={r['pcie5_joint_no_retimer_prob']['FR408HR']*100:5.1f}% | "
            f"RAM_FR4={r['ram_si_pass_prob']['FR-4']*100:4.0f}% FR408={r['ram_si_pass_prob']['FR408HR']*100:5.1f}%"
        )
    print("\nReference Server Motherboard Calibration:")
    for c in results["reference_calibration"]:
        print(
            f"  {c['board']:32s} | Pins: act={c['actual_pins']} vs drv={c['derived_pins_nom']} ({c['pin_rel_err_pct']:+.1f}%) | "
            f"Layers: act={c['actual_layers']}L vs drv={c['derived_layers_range'][0]}-{c['derived_layers_range'][1]}L (in_range={c['layers_in_range']}) | GeomFit={c['geom_fit_found']}"
        )


if __name__ == "__main__":
    run_sim()

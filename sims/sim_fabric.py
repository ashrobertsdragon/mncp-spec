"""Sim 2 (Rev 2.2): Pipelined vs. Synchronous-Barrier Fabric Queue & Out-of-Sample Validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from .common import load_toml, oat_sensitivity, parse_param, summarize_samples
except ImportError:  # pragma: no cover
    from common import load_toml, oat_sensitivity, parse_param, summarize_samples


def effective_dma_bw_gbs(
    raw_bw_gbs: float,
    encoding_eff: float,
    mps_bytes: int,
    tlp_header_bytes: int,
    protocol_eff: float,
) -> float:
    """Compute effective payload DMA bandwidth after physical encoding, TLP framing, and protocol efficiency."""
    tlp_payload_eff = mps_bytes / (mps_bytes + tlp_header_bytes)
    return float(raw_bw_gbs * encoding_eff * tlp_payload_eff * protocol_eff)


def simulate_decode_stream(
    n_tokens: int,
    n_layers: int,
    local_npu_tok_s: float,
    host_bw_gbs: float,
    host_rtt_us: float,
    internal_bw_gbs: float,
    bridge_hop_us: float,
    has_discrete_bridge: bool,
    sqes_per_token: int,
    sqe_bytes: int,
    cqe_bytes: int,
    token_io_bytes: int,
    wake_us: float,
    host_token_overhead_us: float,
    driver_doorbell_us: float = 2.2,
    tunneled_doorbell_rtt_frac: float = 0.0,
    sync_barriers: int = 1,
    is_pipelined: bool = True,
    bg_contention_prob: float = 0.05,
    bg_burst_mb: float = 2.0,
    seed: int = 42,
) -> dict[str, float]:
    """Discrete-event queueing simulation of N consecutive tokens with pipelined vs. barrier dispatch."""
    del n_layers
    rng = np.random.default_rng(seed)
    npu_exec_nom_us = 1e6 / local_npu_tok_s
    n_sqe = max(sqes_per_token, 1)
    cmd_bytes = n_sqe * sqe_bytes + token_io_bytes
    cpl_bytes = n_sqe * cqe_bytes + 16

    host_tx_us = (cmd_bytes / (host_bw_gbs * 1e9)) * 1e6
    host_rx_us = (cpl_bytes / (host_bw_gbs * 1e9)) * 1e6
    int_tx_us = ((cmd_bytes + cpl_bytes) / (internal_bw_gbs * 1e9)) * 1e6 if has_discrete_bridge else 0.0
    token_tx_us = (token_io_bytes / (host_bw_gbs * 1e9)) * 1e6 + (
        (token_io_bytes / (internal_bw_gbs * 1e9)) * 1e6 if has_discrete_bridge else 0.0
    )
    sqe_tx_single_us = (sqe_bytes / (host_bw_gbs * 1e9)) * 1e6 + (
        (sqe_bytes / (internal_bw_gbs * 1e9)) * 1e6 if has_discrete_bridge else 0.0
    )

    # Background link contention (occasional KV-paging / prompt burst sharing the link)
    bg_burst_us = ((bg_burst_mb * 1e6) / (host_bw_gbs * 1e9)) * 1e6

    one_way_us = 0.5 * host_rtt_us + (bridge_hop_us if has_discrete_bridge else 0.0)
    per_sqe_dispatch_us = driver_doorbell_us + tunneled_doorbell_rtt_frac * host_rtt_us
    total_enqueue_us = n_sqe * per_sqe_dispatch_us + host_tx_us + int_tx_us
    barrier_rt_us = host_rtt_us + (2.0 * bridge_hop_us if has_discrete_bridge else 0.0) + driver_doorbell_us + wake_us

    t_link_free_us = 0.0
    t_npu_free_us = 0.0
    latencies = np.empty(n_tokens)
    queue_waits = np.empty(n_tokens)

    for idx in range(n_tokens):
        t_prev = t_npu_free_us
        t_submit = t_prev + host_token_overhead_us * float(rng.uniform(0.85, 1.15))
        if rng.random() < bg_contention_prob:
            t_link_free_us = max(t_link_free_us, t_submit) + bg_burst_us * float(rng.uniform(0.3, 1.0))

        q_wait = max(0.0, t_link_free_us - t_submit)
        t_start_tx = max(t_submit, t_link_free_us)
        npu_exec_us = npu_exec_nom_us * max(0.85, float(rng.normal(1.0, 0.03)))

        if is_pipelined:
            t_first_arr = t_start_tx + one_way_us + per_sqe_dispatch_us + token_tx_us + sqe_tx_single_us
            t_last_arr = t_start_tx + one_way_us + total_enqueue_us
            t_npu_done = max(t_first_arr + npu_exec_us, t_last_arr + npu_exec_us / n_sqe)
            t_cpl_done = t_npu_done + host_rx_us + one_way_us + wake_us
        else:
            n_barriers = max(sync_barriers, 1)
            t_cpl_done = t_start_tx + host_tx_us + int_tx_us + host_rx_us + n_barriers * barrier_rt_us + npu_exec_us

        t_link_free_us = t_cpl_done
        t_npu_free_us = t_cpl_done
        latencies[idx] = t_cpl_done - t_prev
        queue_waits[idx] = q_wait

    total_time_s = t_npu_free_us * 1e-6
    eff_tok_s = n_tokens / total_time_s
    retention_pct = 100.0 * (eff_tok_s / local_npu_tok_s)
    return {
        "effective_tok_s": float(eff_tok_s),
        "retention_pct": float(retention_pct),
        "overhead_pct": float(100.0 - retention_pct),
        "p99_token_ms": float(np.percentile(latencies, 99) / 1e3),
        "mean_queue_wait_us": float(np.mean(queue_waits)),
    }


def required_bridge_sram_mb(
    host_bw_gbs: float,
    internal_bw_gbs: float,
    rtt_us: float,
    has_discrete_bridge: bool,
    dma_double_buffer_mb: float = 4.0,
) -> float:
    """Return 0.0 if no discrete bridge; otherwise BDP + double-buffered DMA burst staging."""
    if not has_discrete_bridge:
        return 0.0
    bdp_mb = (max(host_bw_gbs, internal_bw_gbs) * 1e9 * (rtt_us * 1e-6)) / 1e6
    return float(2.0 * bdp_mb + dma_double_buffer_mb)


def classify_execution_tier(
    retention_pct: float,
    fallback_cuts: int,
    effective_tok_s: float,
    host_cpu_baseline_tok_s: float,
    is_supported: bool = True,
) -> str:
    """Classify graph execution into the four normative UNCP v0.2 acceleration tiers."""
    if not is_supported:
        return "UNSUPPORTED"
    if fallback_cuts == 0 and retention_pct >= 90.0:
        return "FULLY_ACCELERATED"
    speedup_vs_cpu = effective_tok_s / max(host_cpu_baseline_tok_s, 1e-9)
    if retention_pct >= 50.0 and speedup_vs_cpu >= 1.5:
        return "PARTIALLY_ACCELERATED"
    return "FUNCTIONAL_COMPATIBILITY"


def simulate_fallback_partitioning(
    local_npu_tok_s: float,
    host_cpu_baseline_tok_s: float,
    host_bw_gbs: float,
    host_rtt_us: float,
    internal_bw_gbs: float,
    bridge_hop_us: float,
    has_discrete_bridge: bool,
    wake_us: float,
    driver_doorbell_us: float,
    host_token_overhead_us: float,
    fallback_cuts_per_token: int,
    xfer_bytes_per_cut: int,
    cpu_op_us: float,
    frag_relaunch_us: float = 12.0,
) -> dict[str, Any]:
    """Model D2H/H2D transfer, sync barriers, CPU op time, and fragmentation for partitioned graphs."""
    dev_step_us = 1e6 / local_npu_tok_s
    e2e_bw_gbs = min(host_bw_gbs, internal_bw_gbs) if has_discrete_bridge else host_bw_gbs
    base_sync_us = (
        host_rtt_us
        + (2.0 * bridge_hop_us if has_discrete_bridge else 0.0)
        + driver_doorbell_us
        + wake_us
    )
    if fallback_cuts_per_token <= 0:
        total_xfer_bytes = 0
        xfer_us = 0.0
        sync_us = base_sync_us
        cpu_total_us = 0.0
        frag_us = 0.0
    else:
        total_xfer_bytes = 2 * fallback_cuts_per_token * xfer_bytes_per_cut
        xfer_us = (total_xfer_bytes / (e2e_bw_gbs * 1e9)) * 1e6
        sync_us = (fallback_cuts_per_token + 1) * base_sync_us
        cpu_total_us = fallback_cuts_per_token * cpu_op_us
        frag_us = fallback_cuts_per_token * frag_relaunch_us

    total_step_us = dev_step_us + host_token_overhead_us + xfer_us + sync_us + cpu_total_us + frag_us
    eff_tok_s = 1e6 / total_step_us
    retention_pct = 100.0 * (eff_tok_s / local_npu_tok_s)
    speedup_vs_cpu = eff_tok_s / host_cpu_baseline_tok_s
    tier = classify_execution_tier(
        retention_pct,
        fallback_cuts_per_token,
        eff_tok_s,
        host_cpu_baseline_tok_s,
    )
    return {
        "effective_tok_s": float(eff_tok_s),
        "retention_pct": float(retention_pct),
        "speedup_vs_cpu": float(speedup_vs_cpu),
        "total_xfer_mb_per_tok": float(total_xfer_bytes / 1e6),
        "xfer_us": float(xfer_us),
        "sync_us": float(sync_us),
        "cpu_total_us": float(cpu_total_us),
        "frag_us": float(frag_us),
        "execution_tier": tier,
    }


def _eval_benchmark_set(
    benchmarks: dict[str, Any],
    raw: dict[str, Any],
    u_params: dict[str, Any],
    n_tok: int,
    seed: int,
    default_token_io_bytes: int,
    bg_burst_mb: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cname, cb in benchmarks.items():
        hl = raw["host_links"][str(cb["host_link"])]
        bw = effective_dma_bw_gbs(
            float(hl["raw_bw_gbs"]), float(hl["encoding_eff"]),
            int(hl["mps_bytes"]), int(hl["tlp_header_bytes"]), float(hl["protocol_eff_nom"]),
        )
        if cb["kind"] == "dma_bw":
            pred_v = bw
        else:
            fab = raw["internal_fabrics"][str(cb["internal_fabric"])]
            sm = raw["submission_modes"][str(cb["submission_mode"])]
            n_lay = int(cb["n_layers"])
            sqes = int(sm["fixed_sqes_per_token"]) + int(round(float(sm["sqes_per_layer"]) * n_lay))
            barriers = int(sm["sync_barriers_fixed"]) + int(round(float(sm["sync_barriers_per_layer"]) * n_lay))
            wake_key = "msix_wake_us" if str(cb.get("wake_mode", "msix")) == "msix" else "poll_wake_us"
            out = simulate_decode_stream(
                n_tok, n_lay, float(cb["local_tok_s"]), bw,
                float(hl["base_rtt_us_nom"]) + float(hl["cable_retimer_rtt_us"]),
                float(fab["raw_bw_gbs"]) * float(fab["encoding_eff"]) * float(fab["protocol_eff_nom"]),
                float(fab["bridge_hop_us_nom"]), bool(fab["has_discrete_bridge"]),
                sqes, int(sm["sqe_bytes"]), int(sm["cqe_bytes"]), default_token_io_bytes,
                u_params[wake_key].value, u_params["host_token_overhead_us"].value,
                u_params["driver_doorbell_us"].value, float(hl["tunneled_doorbell_rtt_frac"]),
                barriers, bool(sm["is_pipelined"]), u_params["bg_contention_prob"].value, bg_burst_mb, seed=seed,
            )
            pred_v = out["overhead_pct"]

        meas = float(cb["measured_val"])
        rel_err = (pred_v - meas) / meas
        rows.append(
            {
                "benchmark": cname,
                "kind": str(cb["kind"]),
                "measured": meas,
                "predicted": round(pred_v, 3),
                "rel_err_pct": round(rel_err * 100.0, 2),
                "within_tolerance": abs(rel_err) <= float(cb["max_rel_err"]),
            }
        )
    return rows


def run_sim(config_path: Path | None = None, output_dir: Path | None = None) -> dict[str, Any]:
    base_dir = Path(__file__).resolve().parent
    if config_path is None:
        config_path = base_dir / "configs" / "fabric_params.toml"
    if output_dir is None:
        output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_toml(config_path)
    sim_cfg = raw["simulation"]
    seed = int(sim_cfg["seed"])
    rng = np.random.default_rng(seed)
    n_mc = int(sim_cfg["mc_samples"])
    n_tok = int(sim_cfg["decode_stream_tokens"])
    dbuf_mb = float(sim_cfg["dma_double_buffer_mb"])
    bg_burst_mb = float(sim_cfg["bg_burst_mb"])
    default_token_io = int(sim_cfg["default_token_io_bytes"])

    u_params = {k: parse_param(k, v) for k, v in raw["uncertainty_params"].items()}
    u_samples = {k: p.sample(rng, n_mc) for k, p in u_params.items()}

    # 1. Disjoint Calibration vs. Held-Out Validation
    cal_rows = _eval_benchmark_set(raw["calibration_benchmarks"], raw, u_params, n_tok, seed, default_token_io, bg_burst_mb)
    val_rows = _eval_benchmark_set(raw["validation_benchmarks"], raw, u_params, n_tok, seed, default_token_io, bg_burst_mb)
    cal_mape = round(float(np.mean([abs(r["rel_err_pct"]) for r in cal_rows])), 2)
    val_mape = round(float(np.mean([abs(r["rel_err_pct"]) for r in val_rows])), 2)

    # 2. Sample Host-Link, Storage-Link & Internal-Fabric Bandwidths
    link_bw_samples: dict[str, np.ndarray] = {}
    link_rtt_samples: dict[str, np.ndarray] = {}
    for lname, hl in raw["host_links"].items():
        peff = rng.triangular(float(hl["protocol_eff_low"]), float(hl["protocol_eff_nom"]), float(hl["protocol_eff_high"]), size=n_mc)
        rtt = rng.triangular(float(hl["base_rtt_us_low"]), float(hl["base_rtt_us_nom"]), float(hl["base_rtt_us_high"]), size=n_mc) + float(hl["cable_retimer_rtt_us"])
        link_bw_samples[lname] = np.array([
            effective_dma_bw_gbs(float(hl["raw_bw_gbs"]), float(hl["encoding_eff"]), int(hl["mps_bytes"]), int(hl["tlp_header_bytes"]), float(peff[i]))
            for i in range(n_mc)
        ])
        link_rtt_samples[lname] = rtt

    storage_bw_samples: dict[str, np.ndarray] = {}
    for sname, sl in raw["storage_links"].items():
        peff = rng.triangular(float(sl["protocol_eff_low"]), float(sl["protocol_eff_nom"]), float(sl["protocol_eff_high"]), size=n_mc)
        storage_bw_samples[sname] = np.array([
            effective_dma_bw_gbs(float(sl["raw_bw_gbs"]), float(sl["encoding_eff"]), int(sl["mps_bytes"]), int(sl["tlp_header_bytes"]), float(peff[i]))
            for i in range(n_mc)
        ])

    fab_bw_samples: dict[str, np.ndarray] = {}
    fab_hop_samples: dict[str, np.ndarray] = {}
    for fname, fab in raw["internal_fabrics"].items():
        peff = rng.triangular(float(fab["protocol_eff_low"]), float(fab["protocol_eff_nom"]), float(fab["protocol_eff_high"]), size=n_mc) if float(fab["protocol_eff_low"]) < float(fab["protocol_eff_high"]) else np.full(n_mc, float(fab["protocol_eff_nom"]))
        fab_bw_samples[fname] = float(fab["raw_bw_gbs"]) * float(fab["encoding_eff"]) * peff
        fab_hop_samples[fname] = (
            rng.triangular(float(fab["bridge_hop_us_low"]), float(fab["bridge_hop_us_nom"]), float(fab["bridge_hop_us_high"]), size=n_mc)
            if bool(fab["has_discrete_bridge"]) else np.zeros(n_mc)
        )

    # 3. End-to-End Cold-Load & Payload Transfers
    transfer_results: dict[str, Any] = {"host_x_internal": {}, "local_p2p_storage": {}}
    for lname, hl in raw["host_links"].items():
        for fname, fab in raw["internal_fabrics"].items():
            e2e_bw = np.minimum(link_bw_samples[lname], fab_bw_samples[fname]) if bool(fab["has_discrete_bridge"]) else link_bw_samples[lname]
            entry: dict[str, Any] = {"e2e_bw_gbs": summarize_samples(e2e_bw), "is_tunneled": bool(hl["is_tunneled"])}
            for wname, wl in raw["workloads"].items():
                if wl["kind"] == "cold_load":
                    entry[f"{wname}_s"] = summarize_samples(float(wl["payload_gb"]) / e2e_bw)
                elif wl["kind"] == "payload_transfer":
                    tx_s = float(wl["payload_gb"]) / e2e_bw
                    ovh_s = (link_rtt_samples[lname] + fab_hop_samples[fname] + u_samples["driver_doorbell_us"] + u_samples["poll_wake_us"]) * 1e-6
                    entry[f"{wname}_s"] = summarize_samples(tx_s + ovh_s)
            transfer_results["host_x_internal"][f"{lname}___{fname}"] = entry

    for sname, sbw in storage_bw_samples.items():
        s_entry: dict[str, Any] = {"eff_bw_gbs": summarize_samples(sbw)}
        for wname, wl in raw["workloads"].items():
            if wl["kind"] in ("cold_load", "payload_transfer"):
                s_entry[f"{wname}_s"] = summarize_samples(float(wl["payload_gb"]) / sbw)
        transfer_results["local_p2p_storage"][sname] = s_entry

    # 4. Full Decode Stream Matrix
    decode_matrix: list[dict[str, Any]] = []
    decode_workloads = [(wn, wv) for wn, wv in raw["workloads"].items() if wv["kind"] == "decode_stream"]

    for wname, w_dec in decode_workloads:
        n_lay = int(w_dec["n_layers"])
        for lname, hl in raw["host_links"].items():
            for fname, fab in raw["internal_fabrics"].items():
                for sname, sm in raw["submission_modes"].items():
                    sqes = int(sm["fixed_sqes_per_token"]) + int(round(float(sm["sqes_per_layer"]) * n_lay))
                    barriers = int(sm["sync_barriers_fixed"]) + int(round(float(sm["sync_barriers_per_layer"]) * n_lay))
                    is_pipe = bool(sm["is_pipelined"])
                    for wake_mode in ("msix", "poll"):
                        wake_arr = u_samples["msix_wake_us"] if wake_mode == "msix" else u_samples["poll_wake_us"]
                        ret_arr = np.empty(n_mc)
                        p99_arr = np.empty(n_mc)
                        for i in range(n_mc):
                            out = simulate_decode_stream(
                                n_tok, n_lay, float(w_dec["local_npu_tok_s"]),
                                float(link_bw_samples[lname][i]), float(link_rtt_samples[lname][i]),
                                float(fab_bw_samples[fname][i]), float(fab_hop_samples[fname][i]),
                                bool(fab["has_discrete_bridge"]), sqes, int(sm["sqe_bytes"]), int(sm["cqe_bytes"]),
                                int(w_dec["token_io_bytes"]), float(wake_arr[i]), float(u_samples["host_token_overhead_us"][i]),
                                float(u_samples["driver_doorbell_us"][i]), float(hl["tunneled_doorbell_rtt_frac"]),
                                barriers, is_pipe, float(u_samples["bg_contention_prob"][i]), bg_burst_mb, seed=seed + i,
                            )
                            ret_arr[i] = out["retention_pct"]
                            p99_arr[i] = out["p99_token_ms"]
                        decode_matrix.append(
                            {
                                "workload": wname,
                                "host_link": lname,
                                "internal_fabric": fname,
                                "has_discrete_bridge": bool(fab["has_discrete_bridge"]),
                                "submission_mode": sname,
                                "is_pipelined": is_pipe,
                                "wake_mode": wake_mode,
                                "retention_pct": summarize_samples(ret_arr),
                                "p99_token_ms": summarize_samples(p99_arr),
                                "bridge_sram_req_mb": round(
                                    required_bridge_sram_mb(
                                        float(np.median(link_bw_samples[lname])),
                                        float(np.median(fab_bw_samples[fname])),
                                        float(np.median(link_rtt_samples[lname])),
                                        bool(fab["has_discrete_bridge"]),
                                        dbuf_mb,
                                    ),
                                    2,
                                ),
                            }
                        )

    # 5. Focused OAT Sensitivity (Separate MSI-X vs Poll on USB4-40G-TB4)
    hl_tb4 = raw["host_links"]["USB4-40G-TB4"]
    fab_x16 = raw["internal_fabrics"]["Internal-PCIe5-x16"]
    sm_graph = raw["submission_modes"]["OP_GRAPH_EXEC"]
    w_moe = raw["workloads"]["Decode-MoE235B-30toks"]

    msix_keys = {"msix_wake_us", "host_token_overhead_us", "driver_doorbell_us", "bg_contention_prob"}
    msix_defs = {k: v for k, v in u_params.items() if k in msix_keys}
    oat_usb4_msix = oat_sensitivity(
        {k: p.value for k, p in msix_defs.items()}, msix_defs,
        lambda p: simulate_decode_stream(
            n_tok, int(w_moe["n_layers"]), float(w_moe["local_npu_tok_s"]),
            float(np.median(link_bw_samples["USB4-40G-TB4"])), float(np.median(link_rtt_samples["USB4-40G-TB4"])),
            float(np.median(fab_bw_samples["Internal-PCIe5-x16"])), float(fab_x16["bridge_hop_us_nom"]),
            bool(fab_x16["has_discrete_bridge"]), int(sm_graph["fixed_sqes_per_token"]),
            int(sm_graph["sqe_bytes"]), int(sm_graph["cqe_bytes"]), int(w_moe["token_io_bytes"]),
            p["msix_wake_us"], p["host_token_overhead_us"], p["driver_doorbell_us"],
            float(hl_tb4["tunneled_doorbell_rtt_frac"]), int(sm_graph["sync_barriers_fixed"]),
            bool(sm_graph["is_pipelined"]), p["bg_contention_prob"], seed=seed,
        )["retention_pct"],
    )

    poll_keys = {"poll_wake_us", "host_token_overhead_us", "driver_doorbell_us", "bg_contention_prob"}
    poll_defs = {k: v for k, v in u_params.items() if k in poll_keys}
    oat_usb4_poll = oat_sensitivity(
        {k: p.value for k, p in poll_defs.items()}, poll_defs,
        lambda p: simulate_decode_stream(
            n_tok, int(w_moe["n_layers"]), float(w_moe["local_npu_tok_s"]),
            float(np.median(link_bw_samples["USB4-40G-TB4"])), float(np.median(link_rtt_samples["USB4-40G-TB4"])),
            float(np.median(fab_bw_samples["Internal-PCIe5-x16"])), float(fab_x16["bridge_hop_us_nom"]),
            bool(fab_x16["has_discrete_bridge"]), int(sm_graph["fixed_sqes_per_token"]),
            int(sm_graph["sqe_bytes"]), int(sm_graph["cqe_bytes"]), int(w_moe["token_io_bytes"]),
            p["poll_wake_us"], p["host_token_overhead_us"], p["driver_doorbell_us"],
            float(hl_tb4["tunneled_doorbell_rtt_frac"]), int(sm_graph["sync_barriers_fixed"]),
            bool(sm_graph["is_pipelined"]), p["bg_contention_prob"], seed=seed,
        )["retention_pct"],
    )

    fallback_matrix: list[dict[str, Any]] = []
    fallback_links = ("CopprLink-PCIe5-x16", "USB4-80G-TB5", "USB4-40G-TB4")
    fab_x16_bw = float(np.median(fab_bw_samples["Internal-PCIe5-x16"]))
    fab_x16_hop = float(fab_x16["bridge_hop_us_nom"])
    for fb_name, fb_cfg in raw.get("fallback_workloads", {}).items():
        for lname in fallback_links:
            fb_out = simulate_fallback_partitioning(
                float(fb_cfg["local_npu_tok_s"]),
                float(fb_cfg["host_cpu_baseline_tok_s"]),
                float(np.median(link_bw_samples[lname])),
                float(np.median(link_rtt_samples[lname])),
                fab_x16_bw,
                fab_x16_hop,
                bool(fab_x16["has_discrete_bridge"]),
                u_params["poll_wake_us"].value,
                u_params["driver_doorbell_us"].value,
                u_params["host_token_overhead_us"].value,
                int(fb_cfg["fallback_cuts_per_token"]),
                int(fb_cfg["xfer_bytes_per_cut"]),
                float(fb_cfg["cpu_op_us"]),
                float(fb_cfg["frag_relaunch_us"]),
            )
            fallback_matrix.append(
                {
                    "workload": fb_name,
                    "host_link": lname,
                    "fallback_cuts_per_token": int(fb_cfg["fallback_cuts_per_token"]),
                    "xfer_bytes_per_cut": int(fb_cfg["xfer_bytes_per_cut"]),
                    "effective_tok_s": round(fb_out["effective_tok_s"], 2),
                    "retention_pct": round(fb_out["retention_pct"], 2),
                    "speedup_vs_cpu": round(fb_out["speedup_vs_cpu"], 2),
                    "total_xfer_mb_per_tok": round(fb_out["total_xfer_mb_per_tok"], 3),
                    "execution_tier": fb_out["execution_tier"],
                }
            )

    results = {
        "metadata": {
            "config": str(config_path),
            "mc_samples": n_mc,
            "decode_stream_tokens": n_tok,
            "graph_compile_ms_nom": float(sim_cfg["graph_compile_ms_nom"]),
            "calibration_mape_pct": cal_mape,
            "validation_mape_pct": val_mape,
        },
        "calibration_results": cal_rows,
        "validation_results": val_rows,
        "link_transfers": transfer_results,
        "decode_matrix": decode_matrix,
        "fallback_matrix": fallback_matrix,
        "oat_sensitivity": {"usb4_msix_retention": oat_usb4_msix, "usb4_poll_retention": oat_usb4_poll},
    }
    (output_dir / "sim2_results.json").write_text(json.dumps(results, indent=2))
    _plot_sim2(results, output_dir / "sim2_fabric.png")
    _print_summary(results)
    return results


def _plot_sim2(results: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), dpi=150)
    fig.suptitle("Sim 2 (Rev 2.2): End-to-End Bottleneck Cold-Load & Pipelined vs. Barrier Retention", fontsize=12, fontweight="bold")

    ax = axes[0]
    pairs = [
        "CopprLink-PCIe5-x16___Internal-PCIe5-x16",
        "CopprLink-PCIe5-x16___Internal-PCIe5-x8",
        "CopprLink-PCIe5-x8___Internal-PCIe5-x8",
        "USB4-80G-TB5___Internal-PCIe5-x16",
        "USB4-40G-TB4___Internal-PCIe5-x16",
    ]
    labels = [p.replace("___", "\n-> ") for p in pairs]
    p50s = [results["link_transfers"]["host_x_internal"][p]["ColdLoad-150GB-MoE235B_s"]["p50"] for p in pairs]
    ax.barh(labels, p50s, color="steelblue", alpha=0.85)
    ax.set_xlabel("Cold Load Time for 150 GB Model (seconds, P50)")
    ax.set_title("End-to-End Model Load (Host Link x Internal Fabric)")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(axis="x", alpha=0.3)

    ax = axes[1]
    rows = [
        r for r in results["decode_matrix"]
        if r["workload"] == "Decode-MoE235B-30toks" and r["internal_fabric"] == "Internal-PCIe5-x16" and r["wake_mode"] == "poll"
        and r["host_link"] in ("CopprLink-PCIe5-x16", "USB4-40G-TB4")
    ]
    rlabels = [f"{r['host_link'].split('-')[0]}+{r['submission_mode']}" for r in rows]
    rets = [r["retention_pct"]["p50"] for r in rows]
    ax.barh(rlabels, rets, color="teal", alpha=0.85)
    ax.axvline(95.0, color="green", linestyle="--", label="95% Retention Target")
    ax.set_xlabel("Effective Decode Retention (% of Local NPU tok/s)")
    ax.set_title("Pipelined Ring vs. Sync Barrier (MoE-235B)")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def _print_summary(results: dict[str, Any]) -> None:
    print("\n=== SIM 2 (REV 2.2): FABRIC CALIBRATION & HELD-OUT VALIDATION ===")
    for label, rows in (("CALIBRATION", results["calibration_results"]), ("VALIDATION (HELD-OUT)", results["validation_results"])):
        print(f"  [{label}]")
        for c in rows:
            st = "PASS" if c["within_tolerance"] else "FAIL"
            print(f"    {c['benchmark']:36s} | Meas={c['measured']:6.2f} | Pred={c['predicted']:6.2f} ({c['rel_err_pct']:+5.1f}%) [{st}]")
    print("\nMoE-235B Decode Retention (Internal-PCIe5-x16, Poll):")
    for r in results["decode_matrix"]:
        if r["workload"] == "Decode-MoE235B-30toks" and r["internal_fabric"] == "Internal-PCIe5-x16" and r["wake_mode"] == "poll":
            print(f"  {r['host_link']:20s} + {r['submission_mode']:23s} | Retention={r['retention_pct']['p50']:5.2f}% | P99={r['p99_token_ms']['p50']:5.1f}ms")
    print("\nCPU-Fallback Partitioning Cost Model (Internal-PCIe5-x16, Poll):")
    for r in results.get("fallback_matrix", []):
        print(f"  {r['workload']:28s} | {r['host_link']:20s} | {r['effective_tok_s']:5.2f} tok/s ({r['retention_pct']:5.1f}%) | {r['execution_tier']}")


if __name__ == "__main__":
    run_sim()

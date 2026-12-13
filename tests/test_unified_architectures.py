"""Cross-simulation unified architecture configuration tests (`architectures.toml`)."""

from __future__ import annotations

from pathlib import Path

from sims.common import load_toml, load_unified_architectures

CONFIG_DIR = Path(__file__).resolve().parent.parent / "sims" / "configs"


def test_unified_architectures_cross_sim_consistency() -> None:
    arch = load_unified_architectures(CONFIG_DIR)
    mem_arch = arch["memory_architectures"]
    assert len(mem_arch) == 7
    assert arch["shared_system"]["bridge_power_w"] == 18.0
    assert arch["shared_system"]["fans_pump_w"] == 25.0
    assert set(arch["npu_tdp_tiers"].keys()) == {"250W", "350W"}

    # Verify Sim 1, Sim 3, Sim 4, Sim 5, Sim 6 TOML files align with unified architectures.toml
    inf_raw = load_toml(CONFIG_DIR / "inference_params.toml")
    pcb_raw = load_toml(CONFIG_DIR / "pcb_si_params.toml")
    th_raw = load_toml(CONFIG_DIR / "thermal_params.toml")
    pdn_raw = load_toml(CONFIG_DIR / "pdn_params.toml")
    econ_raw = load_toml(CONFIG_DIR / "economics_params.toml")

    for k, ak in (
        ("8ch-DDR5-6400", "8ch-DDR5-RDIMM"),
        ("12ch-DDR5-6400", "12ch-DDR5-RDIMM"),
        ("12ch-MRDIMM-8800", "12ch-MRDIMM-8800"),
        ("4x-SOCAMM2-LP5X-9600", "4x-SOCAMM2-LP5X"),
        ("6x-SOCAMM2-LP5X-9600", "6x-SOCAMM2-LP5X"),
        ("8x-SOCAMM2-LP5X-9600", "8x-SOCAMM2-LP5X"),
    ):
        assert inf_raw["memory_tiers"][k]["peak_bw_gbs"] == mem_arch[ak]["peak_bw_gbs"]
        assert inf_raw["memory_tiers"][k]["bus_width_bits"] == mem_arch[ak]["bus_width_bits"]
        assert inf_raw["memory_tiers"][k]["mem_family"] == mem_arch[ak]["mem_family"]

    for ak, mc in pdn_raw["memory_configs"].items():
        assert mc["bus_width_bits"] == mem_arch[ak]["bus_width_bits"]
        assert mc["n_modules"] == mem_arch[ak]["n_modules"]
        assert mc["w_per_module_nom"] == mem_arch[ak]["w_per_module_nom"]
        assert mc["mem_family"] == mem_arch[ak]["mem_family"]

    assert th_raw["memory_thermal"]["DDR5_RDIMM"]["w_per_module_nom"] == mem_arch["8ch-DDR5-RDIMM"]["w_per_module_nom"]
    assert th_raw["memory_thermal"]["DDR5_MRDIMM_8800"]["w_per_module_nom"] == mem_arch["12ch-MRDIMM-8800"]["w_per_module_nom"]
    assert th_raw["memory_thermal"]["SOCAMM2_LP5X"]["w_per_module_nom"] == mem_arch["4x-SOCAMM2-LP5X"]["w_per_module_nom"]
    assert pcb_raw["board_candidates"]["ATX-12ch-MRDIMM-8800"]["bus_width_bits"] == mem_arch["12ch-MRDIMM-8800"]["bus_width_bits"]
    assert econ_raw["mncp_architectures"]["6x-SOCAMM2-PartnerNPU"]["bus_width_bits"] == mem_arch["6x-SOCAMM2-LP5X"]["bus_width_bits"]

"""Shared parameter provenance, Monte Carlo uncertainty propagation, and OAT sensitivity helpers."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class UncertainParam:
    """Externalized parameter with explicit provenance and uncertainty bounds."""

    name: str
    value: float
    low: float
    high: float
    units: str
    category: str  # physical_law | manufacturer_spec | empirical_measurement | engineering_assumption | product_requirement
    provenance: str
    dist: str = "triangular"  # triangular | uniform | normal

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if self.low >= self.high:
            return np.full(n, self.value, dtype=float)
        if self.dist == "uniform":
            return rng.uniform(self.low, self.high, size=n)
        if self.dist == "normal":
            # Treat [low, high] as approx +/- 2 sigma (95% CI)
            sigma = (self.high - self.low) / 4.0
            arr = rng.normal(self.value, sigma, size=n)
            return np.clip(arr, self.low, self.high)
        mode = float(np.clip(self.value, self.low, self.high))
        return rng.triangular(self.low, mode, self.high, size=n)


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def load_unified_architectures(config_dir: Path | None = None) -> dict[str, Any]:
    """Load unified cross-simulation architecture, TDP tier, and system constants."""
    cdir = config_dir if config_dir is not None else Path(__file__).resolve().parent / "configs"
    return load_toml(cdir / "architectures.toml")


def parse_param(name: str, spec: dict[str, Any]) -> UncertainParam:
    val = float(spec["value"])
    return UncertainParam(
        name=name,
        value=val,
        low=float(spec.get("low", val)),
        high=float(spec.get("high", val)),
        units=str(spec.get("units", "")),
        category=str(spec.get("category", "engineering_assumption")),
        provenance=str(spec.get("provenance", "")),
        dist=str(spec.get("dist", "triangular")),
    )


def summarize_samples(arr: np.ndarray) -> dict[str, float]:
    return {
        "mean": round(float(np.mean(arr)), 3),
        "p10": round(float(np.percentile(arr, 10)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def oat_sensitivity(
    base_params: dict[str, float],
    param_defs: dict[str, UncertainParam],
    eval_fn: Any,
) -> list[dict[str, Any]]:
    """One-at-a-time sensitivity: perturb each parameter to low/high and rank swing."""
    base_val = float(eval_fn(base_params))
    rows: list[dict[str, Any]] = []
    for k, p in param_defs.items():
        if p.low >= p.high or k not in base_params:
            continue
        p_lo = dict(base_params)
        p_lo[k] = p.low
        v_lo = float(eval_fn(p_lo))

        p_hi = dict(base_params)
        p_hi[k] = p.high
        v_hi = float(eval_fn(p_hi))

        swing = abs(v_hi - v_lo)
        rows.append(
            {
                "param": k,
                "category": p.category,
                "units": p.units,
                "low_param": p.low,
                "high_param": p.high,
                "out_at_low": round(v_lo, 3),
                "out_at_base": round(base_val, 3),
                "out_at_high": round(v_hi, 3),
                "abs_swing": round(swing, 3),
            }
        )
    rows.sort(key=lambda r: r["abs_swing"], reverse=True)
    return rows

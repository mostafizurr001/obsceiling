"""Small, deterministic interval estimators shared by the profile and pipeline."""

from __future__ import annotations

import numpy as np


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (float((c - h) / d), float((c + h) / d))


def boot_ci(x, stat, n_boot: int = 2000, seed: int = 0,
            alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of `stat` (axis=1 reducer) over the rows of x."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    draws = stat(x[idx])
    return (float(np.percentile(draws, 100 * alpha / 2)),
            float(np.percentile(draws, 100 * (1 - alpha / 2))))


def summarize(x, n_boot: int = 2000, seed: int = 0) -> dict:
    """Location/spread summary with bootstrap CIs for the mean and median."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return {"n": 0}
    mean_ci = boot_ci(x, lambda a: a.mean(axis=1), n_boot, seed)
    med_ci = boot_ci(x, lambda a: np.median(a, axis=1), n_boot, seed + 1)
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "mean_ci95": mean_ci,
        "median": float(np.median(x)),
        "median_ci95": med_ci,
        "p25": float(np.percentile(x, 25)),
        "p75": float(np.percentile(x, 75)),
        "min": float(x.min()),
        "max": float(x.max()),
    }

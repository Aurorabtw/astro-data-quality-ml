"""Deterministic, controlled corruptions of a Kepler light curve.

Four quality-control fault families, each applied at severity s in {0.1, 0.2, 0.3}.
With N cadences and robust flux scale sigma (1.4826 x median absolute deviation):

* random_data_loss       - remove round(s * N) randomly chosen cadences
* structured_coverage_loss - remove one contiguous block covering a fraction s of the time span
* calibration_error      - add a slow drift 10 * s * sigma * [0.6 t + 0.4 sin(pi k t + phi)],
                           t in [-1, 1], k in {1, 2, 3}, random phase phi
* contamination          - add Gaussian offsets with std (3 + 20 s) * sigma to round(s * N) cadences
"""

from __future__ import annotations

import hashlib

import numpy as np

FAMILIES = (
    "random_data_loss",
    "structured_coverage_loss",
    "calibration_error",
    "contamination",
)
SEVERITIES = (0.1, 0.2, 0.3)
CONDITIONS = tuple((family, severity) for family in FAMILIES for severity in SEVERITIES)


def stable_seed(*parts: object, base: int = 42) -> int:
    """Seed that depends only on its inputs (not on Python's hash randomisation)."""

    text = "|".join([str(base), *map(str, parts)])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "little")


def robust_scale(flux: np.ndarray) -> float:
    residual = flux - np.median(flux)
    mad = np.median(np.abs(residual - np.median(residual)))
    return max(1.4826 * float(mad), 1e-8)


def corrupt(
    time: np.ndarray,
    flux: np.ndarray,
    flux_error: np.ndarray,
    family: str,
    severity: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a corrupted copy of (time, flux, flux_error). Inputs are not modified."""

    rng = np.random.default_rng(seed)
    t = time.astype(np.float64, copy=True)
    f = flux.astype(np.float64, copy=True)
    e = flux_error.astype(np.float64, copy=True)
    sigma = robust_scale(f)
    n = len(t)

    if family == "random_data_loss":
        count = min(max(1, int(round(severity * n))), n - 2)
        keep = np.ones(n, dtype=bool)
        keep[rng.choice(n, size=count, replace=False)] = False
        return t[keep], f[keep], e[keep]

    if family == "structured_coverage_loss":
        span = float(t[-1] - t[0])
        width = severity * span
        lower = float(t[0] + 0.02 * span)
        upper = float(t[-1] - width - 0.02 * span)
        start = lower if upper <= lower else float(rng.uniform(lower, upper))
        keep = (t < start) | (t > start + width)
        return t[keep], f[keep], e[keep]

    if family == "calibration_error":
        tn = 2.0 * (t - t[0]) / (t[-1] - t[0]) - 1.0
        k = int(rng.integers(1, 4))
        phi = float(rng.uniform(-np.pi, np.pi))
        f += 10.0 * severity * sigma * (0.6 * tn + 0.4 * np.sin(np.pi * k * tn + phi))
        return t, f, e

    if family == "contamination":
        count = max(1, int(round(severity * n)))
        idx = rng.choice(n, size=count, replace=False)
        f[idx] += rng.normal(0.0, (3.0 + 20.0 * severity) * sigma, size=count)
        return t, f, e

    raise ValueError(f"Unknown fault family: {family}")

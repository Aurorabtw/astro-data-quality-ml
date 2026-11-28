"""Inputs for the two model families.

* engineered_features(): a fixed vector of cadence, coverage, scatter, outlier and
  trend statistics, used by the SVM (and the random-forest baseline).
* time_view(): a 2-channel, fixed-length "image" of the light curve
  (binned robust flux residual + per-bin cadence occupancy), used by the 1D CNN.
"""

from __future__ import annotations

import numpy as np

VIEW_BINS = 256
FEATURE_NAMES = [
    "observation_count",
    "baseline_days",
    "observations_per_day",
    "cadence_q99_days",
    "cadence_max_days",
    "large_gap_fraction",
    "occupied_bin_fraction",
    "occupancy_cv",
    "flux_std_over_mad",
    "flux_q01_q99_over_mad",
    "flux_outlier_fraction",
    "difference_std_over_mad",
    "difference_outlier_fraction",
    "linear_trend",
    "segment_mean_std",
    "lag1_autocorrelation",
    "robust_scatter_to_error",
]


def _mad_scale(values: np.ndarray) -> float:
    centred = values - np.median(values)
    return max(1.4826 * float(np.median(np.abs(centred))), 1e-12)


def engineered_features(time: np.ndarray, flux: np.ndarray, flux_error: np.ndarray) -> np.ndarray:
    dt = np.diff(time)
    df = np.diff(flux)
    cadence = max(float(np.median(dt)), 1e-12)
    baseline = max(float(time[-1] - time[0]), 1e-12)
    residual = flux - np.median(flux)
    scale = _mad_scale(flux)
    d_scale = _mad_scale(df)

    position = (time - time[0]) / baseline
    occupancy = np.bincount(np.minimum((position * VIEW_BINS).astype(int), VIEW_BINS - 1),
                            minlength=VIEW_BINS).astype(float)
    seg = np.minimum((position * 16).astype(int), 15)
    seg_counts = np.bincount(seg, minlength=16).astype(float)
    seg_sums = np.bincount(seg, weights=residual, minlength=16)
    seg_means = seg_sums[seg_counts > 0] / seg_counts[seg_counts > 0]

    trend = float(np.polyfit(2.0 * position - 1.0, residual, 1)[0] / scale)
    lag1 = float(np.corrcoef(residual[:-1], residual[1:])[0, 1]) if np.std(residual) > 0 else 0.0
    err = float(np.median(flux_error[flux_error > 0])) if np.any(flux_error > 0) else 1e-12

    values = [
        len(time),
        baseline,
        len(time) / baseline,
        float(np.quantile(dt, 0.99)) / cadence,
        float(dt.max()) / cadence,
        float((dt > 5.0 * cadence).mean()),
        float((occupancy > 0).mean()),
        float(occupancy.std() / max(occupancy.mean(), 1e-12)),
        float(np.std(flux)) / scale,
        float(np.quantile(flux, 0.99) - np.quantile(flux, 0.01)) / scale,
        float((np.abs(residual) > 6.0 * scale).mean()),
        float(np.std(df)) / d_scale,
        float((np.abs(df - np.median(df)) > 6.0 * d_scale).mean()),
        trend,
        float(np.std(seg_means) / scale),
        lag1,
        scale / max(err, 1e-12),
    ]
    return np.asarray(values, dtype=np.float64)


def time_view(time: np.ndarray, flux: np.ndarray, cadence_days: float) -> np.ndarray:
    span = max(float(time[-1] - time[0]), 1e-12)
    idx = np.minimum((((time - time[0]) / span) * VIEW_BINS).astype(int), VIEW_BINS - 1)
    residual = np.clip((flux - np.median(flux)) / _mad_scale(flux), -10.0, 10.0)
    counts = np.bincount(idx, minlength=VIEW_BINS).astype(np.float64)
    sums = np.bincount(idx, weights=residual, minlength=VIEW_BINS)
    flux_view = np.divide(sums, counts, out=np.zeros(VIEW_BINS), where=counts > 0) / 10.0
    expected = max((span / VIEW_BINS) / cadence_days, 1.0)
    occupancy_view = np.clip(counts / expected, 0.0, 1.0)
    return np.stack([flux_view, occupancy_view]).astype(np.float32)

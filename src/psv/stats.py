"""Paired, group-stratified bootstrap (SPEC.md §5, §13).

The bootstrap resamples examples *within* each group (stratum), applying the
same resample indices to every prediction array (paired design).  The metric
is a callable ``metric(y_true, y_pred, groups) -> float`` and is re-evaluated
from scratch on every resample, so worst-group metrics are recomputed rather
than averaged (SPEC §13).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

MetricFn = Callable[[np.ndarray, np.ndarray, np.ndarray], float]


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and percentile interval for one quantity."""

    estimate: float
    lo: float
    hi: float
    samples: np.ndarray  # shape (n_resamples,)


def stratified_resample_indices(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw a stratified bootstrap resample; return example indices.

    Each unique group contributes exactly as many draws as it has examples,
    sampled with replacement.  Group order is sorted for determinism.
    """
    groups = np.asarray(groups)
    if groups.ndim != 1 or groups.size == 0:
        raise ValueError("groups must be a non-empty 1-D array")
    parts: list[np.ndarray] = []
    for g in np.unique(groups):
        members = np.flatnonzero(groups == g)
        parts.append(rng.choice(members, size=members.size, replace=True))
    return np.concatenate(parts)


def _percentile_ci(samples: np.ndarray, alpha: float) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def paired_stratified_bootstrap(
    y_true: np.ndarray,
    groups: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    metric: MetricFn,
    *,
    n_resamples: int = 2_000,
    seed: int = 0,
    alpha: float = 0.05,
    base: str | None = None,
) -> dict[str, BootstrapCI]:
    """Paired stratified bootstrap for one or more prediction arrays.

    Parameters
    ----------
    y_true : ``(n,)`` integer labels.
    groups : ``(n,)`` group/region ids (stratification variable).
    predictions : mapping ``name -> (n,) predicted labels``.  The same
        resample indices are applied to every arm (paired design).
    metric : ``metric(y_true, y_pred, groups)`` evaluated on each resample.
    base : name of the reference arm for paired deltas.  Defaults to the first
        key; deltas are reported under ``"delta:<name>"``.

    Returns
    -------
    ``name -> BootstrapCI`` for every arm, plus ``"delta:<name>"`` entries for
    every arm other than the base.  A delta's samples are the per-resample
    paired differences ``arm - base``.
    """
    y_true = np.asarray(y_true)
    groups = np.asarray(groups)
    if y_true.shape != groups.shape or y_true.ndim != 1:
        raise ValueError("y_true and groups must be 1-D arrays of equal length")
    if not predictions:
        raise ValueError("need at least one prediction array")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")

    preds: dict[str, np.ndarray] = {}
    for name, pred in predictions.items():
        pred = np.asarray(pred)
        if pred.shape != y_true.shape:
            raise ValueError(f"prediction {name!r} has shape {pred.shape}, expected {y_true.shape}")
        preds[name] = pred

    if base is None:
        base = next(iter(preds))
    if base not in preds:
        raise KeyError(f"base arm {base!r} not in predictions")

    names = list(preds)
    point = {name: float(metric(y_true, preds[name], groups)) for name in names}

    rng = np.random.default_rng(seed)
    samples = {name: np.empty(n_resamples, dtype=np.float64) for name in names}
    for r in range(n_resamples):
        idx = stratified_resample_indices(groups, rng)
        y_r, g_r = y_true[idx], groups[idx]
        for name in names:
            samples[name][r] = metric(y_r, preds[name][idx], g_r)

    out: dict[str, BootstrapCI] = {}
    for name in names:
        lo, hi = _percentile_ci(samples[name], alpha)
        out[name] = BootstrapCI(point[name], lo, hi, samples[name])

    for name in names:
        if name == base:
            continue
        delta = samples[name] - samples[base]
        lo, hi = _percentile_ci(delta, alpha)
        out[f"delta:{name}"] = BootstrapCI(point[name] - point[base], lo, hi, delta)
    return out

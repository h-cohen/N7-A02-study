"""Radius calibration by median flip rate (SPEC.md §6.4).

The radius unit is the flip rate on ``sel``: the fraction of examples whose
argmax changes relative to the base model.  For one (model, geometry) pair we
bisect ``sigma`` until the **median** flip rate over 16 probe candidates hits a
target in :data:`TARGET_FLIP_RATES` within ``rel_tol`` (default ±20%).

Probe candidates use ``master_seed = 10**6`` and indices ``0..n_probe-1``;
this seed is reserved for calibration and is disjoint from the population
seeds used for selection runs.  The reported ``tau = sigma * ||W||_F`` makes
radii comparable across models (SPEC §6.4, §15).  The fixed Stage-1 head is
never refit here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from psv.backbone import Backbone
from psv.evaluate import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_SLEEP_S,
    apply_candidate,
    compute_logits,
    load_split_data,
)
from psv.metrics import flip_rate
from psv.perturb import CALIBRATION_MASTER_SEED, Perturber

#: Pre-registered flip-rate targets (SPEC §6.4).
TARGET_FLIP_RATES: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.10)


class CalibrationError(RuntimeError):
    """The bisection could not reach the target flip rate within ``rel_tol``."""


@dataclass(frozen=True)
class CalibrationResult:
    """Sigma found for one (model, dataset, geometry, target)."""

    model: str
    dataset: str
    geometry: str
    target: float
    sel_split: str
    master_seed: int
    n_probe: int
    sigma: float
    tau: float
    achieved_median_flip: float
    n_iter: int
    history: tuple[tuple[float, float], ...]
    within_tolerance: bool

    @property
    def relative_error(self) -> float:
        return abs(self.achieved_median_flip - self.target) / self.target


def _as_float32(value: np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        array = value.detach().float().cpu().numpy()
    else:
        array = np.asarray(value)
    array = np.ascontiguousarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def _restore_verify(perturber: Perturber) -> None:
    perturber.restore()
    bad = [
        name
        for name, param in perturber.params.items()
        if not torch.equal(param.detach(), perturber.master[name])
    ]
    if bad:
        raise RuntimeError(f"restore not bitwise for {len(bad)} tensors: {bad[:3]}")


def _median_flip(
    perturber: Perturber,
    backbone: Backbone,
    W: np.ndarray,
    c: np.ndarray,
    images,
    rows: np.ndarray,
    base_logits: np.ndarray,
    sigma: float,
    *,
    n_probe: int,
    batch_size: int,
    bf16: bool,
    sleep_s: float,
) -> tuple[float, tuple[float, ...]]:
    flips: list[float] = []
    try:
        for index in range(n_probe):
            apply_candidate(perturber, index, 1, sigma)
            logits = compute_logits(
                backbone,
                W,
                c,
                images,
                rows,
                batch_size=batch_size,
                bf16=bf16,
                sleep_s=sleep_s,
            )
            flips.append(flip_rate(base_logits, logits))
    finally:
        _restore_verify(perturber)
    return float(np.median(flips)), tuple(flips)


def _within_tolerance(
    rel_error: float, rel_tol: float, *, allow_miss: bool, message: str
) -> bool:
    """Return tolerance status; raise unless the caller opted into a miss."""
    within = bool(rel_error <= rel_tol)
    if not within and not allow_miss:
        raise CalibrationError(message)
    return within


def calibrate_sigma(
    backbone: Backbone,
    W: np.ndarray | torch.Tensor,
    c: np.ndarray | torch.Tensor,
    dataset: str,
    geometry: str,
    target: float,
    *,
    sel_split: str = "sel",
    master_seed: int = CALIBRATION_MASTER_SEED,
    n_probe: int = 16,
    batch_size: int = DEFAULT_BATCH_SIZE,
    bf16: bool = False,
    sleep_s: float = DEFAULT_SLEEP_S,
    rel_tol: float = 0.20,
    stop_rel: float = 0.05,
    max_sigma: float = 1.0,
    max_iter: int = 40,
    allow_miss: bool = False,
    verbose: bool = False,
) -> CalibrationResult:
    """Bisect ``sigma`` to the target median ``sel`` flip rate.

    Returns ``sigma``, ``tau = sigma * ||W||_F`` and the achieved median flip
    rate.  The search stops early once the relative error is below
    ``stop_rel`` to avoid spending forwards on sub-resolution differences.

    If the final ``|achieved - target| / target`` exceeds ``rel_tol`` the call
    raises :class:`CalibrationError` so a non-conforming radius cannot flow on
    unnoticed.  Pass ``allow_miss=True`` to instead return the best sigma found
    with ``within_tolerance=False`` (the caller must check it).
    """
    if target not in TARGET_FLIP_RATES:
        raise ValueError(
            f"target must be one of {TARGET_FLIP_RATES}, got {target!r}"
        )
    if n_probe < 1:
        raise ValueError("n_probe must be >= 1")
    if not (0 < rel_tol < 1) or not (0 < stop_rel <= rel_tol):
        raise ValueError("need 0 < stop_rel <= rel_tol < 1")
    if max_sigma <= 0 or max_iter < 1:
        raise ValueError("max_sigma and max_iter must be positive")
    if int(master_seed) < 0:
        raise ValueError("master_seed must be >= 0")

    W32 = _as_float32(W, "W")
    c32 = _as_float32(c, "c")
    if W32.ndim != 2 or c32.shape != (W32.shape[0],):
        raise ValueError(f"incompatible head shapes W={W32.shape} c={c32.shape}")
    if W32.shape[1] != backbone.hidden_size:
        raise ValueError(
            f"head dim {W32.shape[1]} != backbone hidden size {backbone.hidden_size}"
        )
    data = load_split_data(dataset, sel_split)
    perturber = Perturber(
        backbone.model,
        backbone.master,
        geometry=geometry,
        master_seed=int(master_seed),
    )

    _restore_verify(perturber)
    base_logits = compute_logits(
        backbone,
        W32,
        c32,
        data.images,
        data.rows,
        batch_size=batch_size,
        bf16=bf16,
        sleep_s=sleep_s,
    )
    _restore_verify(perturber)

    history: list[tuple[float, float]] = []

    def flip_at(sigma: float) -> float:
        median, _ = _median_flip(
            perturber,
            backbone,
            W32,
            c32,
            data.images,
            data.rows,
            base_logits,
            sigma,
            n_probe=n_probe,
            batch_size=batch_size,
            bf16=bf16,
            sleep_s=sleep_s,
        )
        history.append((float(sigma), median))
        if verbose:
            print(f"  [calibrate] sigma={sigma:.6g} median_flip={median:.5f}", flush=True)
        return median

    # Bracket: double sigma until the median flip rate reaches the target.
    lo = 0.0
    hi = 1e-4
    while True:
        achieved = flip_at(hi)
        if achieved >= target:
            break
        if hi >= max_sigma:
            raise CalibrationError(
                f"target median flip {target} not reached by sigma={max_sigma:g} "
                f"(best={achieved:.5f}, geometry={geometry})"
            )
        hi = min(2.0 * hi, max_sigma)

    best_sigma = hi
    best_flip = achieved
    for _ in range(max_iter):
        if abs(best_flip - target) / target <= stop_rel:
            break
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        achieved = flip_at(mid)
        if abs(achieved - target) < abs(best_flip - target):
            best_sigma, best_flip = mid, achieved
        if achieved < target:
            lo = mid
        else:
            hi = mid

    _restore_verify(perturber)
    tau = float(best_sigma) * float(np.linalg.norm(W32.astype(np.float64)))
    rel_error = abs(best_flip - target) / target
    within = _within_tolerance(
        rel_error,
        rel_tol,
        allow_miss=allow_miss,
        message=(
            f"calibration missed target flip {target} for "
            f"{backbone.name}/{dataset}/{geometry}: achieved median flip "
            f"{best_flip:.5f} (relative error {rel_error:.3f} > {rel_tol}); "
            "pass allow_miss=True to keep the best sigma"
        ),
    )
    return CalibrationResult(
        model=backbone.name,
        dataset=dataset,
        geometry=geometry,
        target=float(target),
        sel_split=sel_split,
        master_seed=int(master_seed),
        n_probe=int(n_probe),
        sigma=float(best_sigma),
        tau=tau,
        achieved_median_flip=float(best_flip),
        n_iter=len(history),
        history=tuple(history),
        within_tolerance=within,
    )


__all__ = [
    "CALIBRATION_MASTER_SEED",
    "CalibrationError",
    "CalibrationResult",
    "TARGET_FLIP_RATES",
    "calibrate_sigma",
]

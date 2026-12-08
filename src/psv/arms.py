"""PSV arms evaluated offline from stored logits (SPEC §6.2).

Every function here is pure and forward-free: it consumes logits (and, for R1,
cached features) and returns test predictions/logits per K together with the
metrics the paired bootstrap in :mod:`psv.stats` needs (average accuracy,
worst-group/region accuracy, mean CE).

Arms
----
B0
    The Stage-1 linear probe (base model, no perturbation, no recalibration).
B1
    B0 plus a single ``b*`` computed on ``sel`` (SPEC §4, §6.2).
B2
    Logit PSV: a Gaussian bias vector is added to the logits of every example,
    ``z_i(x) = z(x) + delta_i`` with ``delta_i ~ N(0, sigma_logit^2 I)`` drawn
    from a deterministic ``(seed, i)`` generator.  ``sigma_logit`` is calibrated
    by the median ``sel`` flip rate over 16 probe candidates to the five
    pre-registered targets (SPEC §6.4) by bisection.  Candidates are scored on
    ``sel`` and the top-K are aggregated by plurality vote or logit averaging.
R1
    Pass-matched ensemble: K linear probes fitted by :mod:`psv.probe` on
    bootstrap resamples of the ``train`` features, each recalibrated with its
    own ``sel`` ``b*``; members are combined by plurality vote.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from psv import select
from psv.metrics import accuracy, cross_entropy, flip_rate, worst_group_accuracy
from psv.probe import L2_GRID, fit_probe

#: Pre-registered flip-rate targets (SPEC §6.4).
TARGET_FLIP_RATES: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.10)

#: Calibration seed for B2 probes (disjoint from population seeds by default).
B2_CALIBRATION_SEED = 1_000_000

DEFAULT_B2_CANDIDATES = 64
DEFAULT_N_PROBE = 16


class LogitCalibrationError(RuntimeError):
    """B2 logit-radius bisection could not reach the target flip rate."""


@dataclass(frozen=True)
class LogitCalibration:
    """Result of calibrating ``sigma_logit`` on ``sel`` (SPEC §6.4)."""

    target: float
    sigma: float
    achieved_median_flip: float
    n_probe: int
    seed: int
    history: tuple[tuple[float, float], ...]
    within_tolerance: bool

    @property
    def relative_error(self) -> float:
        return abs(self.achieved_median_flip - self.target) / self.target


@dataclass(frozen=True)
class ArmEvaluation:
    """Per-K test outputs and metrics for one arm.

    ``predictions[k]`` and ``logits[k]`` are ``(n_test,)`` and
    ``(n_test, C)``; ``metrics[k]`` has ``avg_acc``, ``worst_group`` and ``ce``.
    ``members[k]`` records the ``(index, sign)`` identities (B2) or head ids
    (R1) used at that K.
    """

    arm: str
    aggregation: str
    reward: str | None
    k_values: tuple[int, ...]
    predictions: dict[int, np.ndarray]
    logits: dict[int, np.ndarray]
    metrics: dict[int, dict[str, float]]
    members: dict[int, tuple[tuple[int, int], ...]] = field(default_factory=dict)
    sigma_logit: float | None = None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _as_logits(value: np.ndarray | object, name: str = "logits") -> np.ndarray:
    return select.to_numpy(value, name)


def _as_labels(labels: np.ndarray | object, n: int) -> np.ndarray:
    y = np.asarray(labels)
    if y.shape != (n,):
        raise ValueError(f"labels must have shape ({n},), got {y.shape}")
    if not np.issubdtype(y.dtype, np.integer):
        raise TypeError(f"labels must be integers, got dtype {y.dtype}")
    return y.astype(np.int64, copy=False)


def _as_groups(groups: np.ndarray | object, n: int) -> np.ndarray:
    g = np.asarray(groups)
    if g.shape != (n,):
        raise ValueError(f"groups must have shape ({n},), got {g.shape}")
    return g


def _ignore(ignore_groups: Iterable[int]) -> tuple[int, ...]:
    return tuple(int(v) for v in ignore_groups)


def classification_metrics(
    logits: np.ndarray | object,
    labels: np.ndarray | object,
    groups: np.ndarray | object,
    *,
    ignore_groups: Iterable[int] = (),
    predictions: np.ndarray | object | None = None,
) -> dict[str, float]:
    """Average accuracy, worst-group/region accuracy and mean CE.

    ``predictions`` overrides the argmax of ``logits`` for the accuracy
    metrics (plurality vote does not correspond to the mean-logit argmax); CE
    is always computed from ``logits``.
    """
    z = _as_logits(logits)
    if z.ndim != 2:
        raise ValueError(f"expected (n, C) logits, got {z.shape}")
    n, c = z.shape
    y = _as_labels(labels, n)
    g = _as_groups(groups, n)
    if y.size and (y.min() < 0 or y.max() >= c):
        raise ValueError("label outside [0, num_classes)")
    if predictions is None:
        pred = z.argmax(axis=-1)
    else:
        pred = np.asarray(predictions)
        if pred.shape != (n,):
            raise ValueError(f"predictions must have shape ({n},), got {pred.shape}")

    return {
        "avg_acc": accuracy(y, pred),
        "worst_group": worst_group_accuracy(
            y, pred, g, ignore_groups=_ignore(ignore_groups)
        ),
        "ce": cross_entropy(z, y),
    }


def _validate_aggregation(aggregation: str) -> str:
    if aggregation not in select.AGGREGATIONS:
        raise ValueError(
            f"aggregation must be one of {select.AGGREGATIONS}, got {aggregation!r}"
        )
    return aggregation


def _validate_k_values(k_values: Sequence[int]) -> tuple[int, ...]:
    if k_values is None or len(k_values) == 0:
        raise ValueError("k_values must be non-empty")
    return tuple(select.validate_k(k) for k in k_values)


def _aggregate(
    member_logits: np.ndarray, aggregation: str
) -> tuple[np.ndarray, np.ndarray]:
    pred = select.aggregate_predictions(member_logits, aggregation)
    logits = select.aggregate_logits(member_logits, aggregation)
    return pred, logits


def _single_arm(
    arm: str,
    logits: np.ndarray,
    labels: np.ndarray | object,
    groups: np.ndarray | object,
    *,
    ignore_groups: Iterable[int] = (),
) -> ArmEvaluation:
    metrics = classification_metrics(logits, labels, groups, ignore_groups=ignore_groups)
    return ArmEvaluation(
        arm=arm,
        aggregation="single",
        reward=None,
        k_values=(1,),
        predictions={1: logits.argmax(axis=-1)},
        logits={1: logits},
        metrics={1: metrics},
        members={1: ()},
        sigma_logit=None,
    )


# ---------------------------------------------------------------------------
# B0 / B1
# ---------------------------------------------------------------------------


def run_b0(
    test_logits: np.ndarray | object,
    test_labels: np.ndarray | object,
    test_groups: np.ndarray | object,
    *,
    ignore_groups: Iterable[int] = (),
) -> ArmEvaluation:
    """B0: the unperturbed linear probe on the test split."""
    z = _as_logits(test_logits, "test_logits")
    if z.ndim != 2:
        raise ValueError(f"expected (n, C) logits, got {z.shape}")
    return _single_arm("B0", z, test_labels, test_groups, ignore_groups=ignore_groups)


def run_b1(
    sel_logits: np.ndarray | object,
    sel_labels: np.ndarray | object,
    test_logits: np.ndarray | object,
    test_labels: np.ndarray | object,
    test_groups: np.ndarray | object,
    *,
    ignore_groups: Iterable[int] = (),
) -> ArmEvaluation:
    """B1: LP plus the single ``b*`` estimated on ``sel``."""
    z_sel = _as_logits(sel_logits, "sel_logits")
    z_test = _as_logits(test_logits, "test_logits")
    if z_sel.ndim != 2 or z_test.ndim != 2:
        raise ValueError("B1 needs (n, C) sel and test logits")
    bias = select.recalibration_bias(z_sel, sel_labels, num_classes=z_test.shape[1])
    adjusted = select.apply_bias(z_test, bias)
    return _single_arm(
        "B1", adjusted, test_labels, test_groups, ignore_groups=ignore_groups
    )


# ---------------------------------------------------------------------------
# B2 — logit PSV
# ---------------------------------------------------------------------------


def make_logit_bias(
    seed: int, index: int, num_classes: int, sigma: float
) -> np.ndarray:
    """Deterministic Gaussian logit bias ``delta_i ~ N(0, sigma^2 I_C)``."""
    if int(seed) < 0:
        raise ValueError("seed must be >= 0")
    if int(index) < 0:
        raise ValueError("index must be >= 0")
    num_classes = int(num_classes)
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(f"sigma must be finite and >= 0, got {sigma!r}")
    rng = np.random.default_rng((int(seed), int(index)))
    return rng.standard_normal(num_classes).astype(np.float64) * sigma


def _median_probe_flip(
    base_logits: np.ndarray,
    sigma: float,
    *,
    seed: int,
    n_probe: int,
) -> float:
    num_classes = base_logits.shape[1]
    flips = [
        flip_rate(base_logits, base_logits + make_logit_bias(seed, i, num_classes, sigma))
        for i in range(n_probe)
    ]
    return float(np.median(flips))


def calibrate_sigma_logit(
    sel_logits: np.ndarray | object,
    target: float,
    *,
    seed: int = B2_CALIBRATION_SEED,
    n_probe: int = DEFAULT_N_PROBE,
    rel_tol: float = 0.20,
    stop_rel: float = 0.05,
    max_sigma: float = 1e3,
    max_iter: int = 60,
    allow_miss: bool = False,
) -> LogitCalibration:
    """Bisect ``sigma_logit`` to the target median ``sel`` flip rate.

    Mirrors SPEC §6.4: the probe candidates use ``(seed, 0..n_probe-1)``; the
    search doubles until the target is bracketed, then bisects.  A miss outside
    ``rel_tol`` raises :class:`LogitCalibrationError` unless ``allow_miss``.
    """
    base = _as_logits(sel_logits, "sel_logits")
    if base.ndim != 2:
        raise ValueError(f"expected (n, C) sel logits, got {base.shape}")
    target = float(target)
    if target not in TARGET_FLIP_RATES:
        raise ValueError(f"target must be one of {TARGET_FLIP_RATES}, got {target!r}")
    if int(seed) < 0:
        raise ValueError("seed must be >= 0")
    if n_probe < 1:
        raise ValueError("n_probe must be >= 1")
    if not (0 < rel_tol < 1) or not (0 < stop_rel <= rel_tol):
        raise ValueError("need 0 < stop_rel <= rel_tol < 1")
    if max_sigma <= 0 or max_iter < 1:
        raise ValueError("max_sigma and max_iter must be positive")

    history: list[tuple[float, float]] = []

    def flip_at(sigma: float) -> float:
        median = _median_probe_flip(
            base, sigma, seed=int(seed), n_probe=int(n_probe)
        )
        history.append((float(sigma), median))
        return median

    lo = 0.0
    hi = 1e-6
    while True:
        achieved = flip_at(hi)
        if achieved >= target:
            break
        if hi >= max_sigma:
            raise LogitCalibrationError(
                f"target median flip {target} not reached by sigma_logit="
                f"{max_sigma:g} (best={achieved:.5f}, n_probe={n_probe})"
            )
        hi = min(2.0 * hi, max_sigma)

    best_sigma, best_flip = hi, achieved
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

    rel_error = abs(best_flip - target) / target
    within = bool(rel_error <= rel_tol)
    if not within and not allow_miss:
        raise LogitCalibrationError(
            f"calibration missed target flip {target}: achieved median flip "
            f"{best_flip:.5f} (relative error {rel_error:.3f} > {rel_tol}); "
            "pass allow_miss=True to keep the best sigma"
        )
    return LogitCalibration(
        target=target,
        sigma=float(best_sigma),
        achieved_median_flip=float(best_flip),
        n_probe=int(n_probe),
        seed=int(seed),
        history=tuple(history),
        within_tolerance=within,
    )


def run_b2(
    sel_logits: np.ndarray | object,
    sel_labels: np.ndarray | object,
    sel_groups: np.ndarray | object,
    test_logits: np.ndarray | object,
    test_labels: np.ndarray | object,
    test_groups: np.ndarray | object,
    *,
    target: float = 0.05,
    reward: str = "task",
    aggregation: str = "vote",
    n_candidates: int = DEFAULT_B2_CANDIDATES,
    seed: int = 0,
    k_values: Sequence[int] = select.K_SWEEP,
    ignore_groups: Iterable[int] = (),
    calibration_seed: int = B2_CALIBRATION_SEED,
    n_probe: int = DEFAULT_N_PROBE,
    allow_miss: bool = False,
) -> ArmEvaluation:
    """B2: calibrated Gaussian logit-bias PSV, top-K by the ``sel`` reward."""
    z_sel = _as_logits(sel_logits, "sel_logits")
    z_test = _as_logits(test_logits, "test_logits")
    if z_sel.ndim != 2 or z_test.ndim != 2:
        raise ValueError("B2 needs (n, C) sel and test logits")
    if z_sel.shape[1] != z_test.shape[1]:
        raise ValueError(
            f"sel/test class mismatch {z_sel.shape[1]} vs {z_test.shape[1]}"
        )
    if int(seed) == int(calibration_seed):
        raise ValueError("population seed must differ from the B2 calibration seed")
    n_candidates = int(n_candidates)
    if n_candidates < 1:
        raise ValueError("n_candidates must be >= 1")
    if reward not in select.REWARDS:
        raise ValueError(f"reward must be one of {select.REWARDS}, got {reward!r}")
    aggregation = _validate_aggregation(aggregation)
    k_values = _validate_k_values(k_values)

    calibration = calibrate_sigma_logit(
        z_sel,
        target,
        seed=calibration_seed,
        n_probe=n_probe,
        allow_miss=allow_miss,
    )
    sigma = calibration.sigma
    num_classes = z_sel.shape[1]
    biases = np.stack(
        [make_logit_bias(seed, i, num_classes, sigma) for i in range(n_candidates)]
    )
    sel_member = z_sel[None, :, :] + biases[:, None, :]
    scores = select.score_candidates(
        sel_member, sel_labels, sel_groups, ignore_groups=ignore_groups
    )
    ranking = select.rank_candidates(scores, reward=reward)

    predictions: dict[int, np.ndarray] = {}
    logits: dict[int, np.ndarray] = {}
    metrics: dict[int, dict[str, float]] = {}
    members: dict[int, tuple[tuple[int, int], ...]] = {}
    for k in k_values:
        rows = ranking[: min(k, n_candidates)]
        member_test = z_test[None, :, :] + biases[rows, None, :]
        pred, aggregated = _aggregate(member_test, aggregation)
        predictions[k] = pred
        logits[k] = aggregated
        metrics[k] = classification_metrics(
            aggregated,
            test_labels,
            test_groups,
            ignore_groups=ignore_groups,
            predictions=pred,
        )
        members[k] = tuple((int(i), 1) for i in rows)
    return ArmEvaluation(
        arm="B2",
        aggregation=aggregation,
        reward=reward,
        k_values=k_values,
        predictions=predictions,
        logits=logits,
        metrics=metrics,
        members=members,
        sigma_logit=float(sigma),
    )


# ---------------------------------------------------------------------------
# R1 — pass-matched ensemble of LP heads
# ---------------------------------------------------------------------------


def _as_features(X: np.ndarray | object, name: str) -> np.ndarray:
    x = np.asarray(X, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got {x.shape}")
    return x


def run_r1(
    X_train: np.ndarray | object,
    y_train: np.ndarray | object,
    X_sel: np.ndarray | object,
    y_sel: np.ndarray | object,
    X_test: np.ndarray | object,
    y_test: np.ndarray | object,
    test_groups: np.ndarray | object,
    *,
    k_values: Sequence[int] = select.K_SWEEP,
    n_heads: int | None = None,
    seed: int = 0,
    aggregation: str = "vote",
    ignore_groups: Iterable[int] = (),
    X_val: np.ndarray | object | None = None,
    y_val: np.ndarray | object | None = None,
    l2_grid: Sequence[float] = L2_GRID,
    num_classes: int | None = None,
    device: str | None = None,
    max_iter: int = 200,
    tol: float = 1e-9,
) -> ArmEvaluation:
    """R1: K LP heads on bootstrap resamples of ``train`` (+ per-head ``b*``).

    Each head is fitted by :func:`psv.probe.fit_probe` (L2 chosen on ``val``,
    or on ``sel`` when no validation features are given), recalibrated with its
    own ``sel`` ``b*``, and the first K heads are combined by plurality vote.
    """
    Xtr = _as_features(X_train, "X_train")
    Xsel = _as_features(X_sel, "X_sel")
    Xte = _as_features(X_test, "X_test")
    if not (Xtr.shape[1] == Xsel.shape[1] == Xte.shape[1]):
        raise ValueError("train/sel/test feature dimensions differ")
    n_train = Xtr.shape[0]
    if n_train < 1:
        raise ValueError("empty training set")
    ytr = _as_labels(y_train, n_train)
    ysel = _as_labels(y_sel, Xsel.shape[0])
    yte = _as_labels(y_test, Xte.shape[0])
    groups = _as_groups(test_groups, Xte.shape[0])
    k_values = _validate_k_values(k_values)
    aggregation = _validate_aggregation(aggregation)
    if aggregation not in ("vote", "logit_avg"):
        raise ValueError("R1 supports vote or logit_avg aggregation")
    if n_heads is None:
        n_heads = max(k_values)
    n_heads = int(n_heads)
    if n_heads < 1 or n_heads < max(k_values):
        raise ValueError("n_heads must be >= max(k_values) >= 1")
    if num_classes is None:
        num_classes = int(max(ytr.max(), ysel.max(), yte.max())) + 1
    num_classes = int(num_classes)
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")
    if X_val is None or y_val is None:
        Xva, yva = Xsel, ysel
    else:
        Xva = _as_features(X_val, "X_val")
        yva = _as_labels(y_val, Xva.shape[0])
        if Xva.shape[1] != Xtr.shape[1]:
            raise ValueError("validation feature dimension differs")

    rng = np.random.default_rng(int(seed))
    member_test: list[np.ndarray] = []
    for _ in range(n_heads):
        boot = rng.integers(0, n_train, size=n_train)
        res = fit_probe(
            Xtr[boot],
            ytr[boot],
            Xva,
            yva,
            l2_grid=l2_grid,
            num_classes=num_classes,
            device=device,
            max_iter=max_iter,
            tol=tol,
        )
        W = res.W.detach().cpu().numpy().astype(np.float64)
        c = res.c.detach().cpu().numpy().astype(np.float64)
        sel_head = Xsel.astype(np.float64) @ W.T + c
        bias = select.recalibration_bias(sel_head, ysel, num_classes=num_classes)
        test_head = Xte.astype(np.float64) @ W.T + c
        member_test.append(test_head + bias[None, :])
    all_test = np.stack(member_test, axis=0)  # (n_heads, n_test, C)

    predictions: dict[int, np.ndarray] = {}
    logits: dict[int, np.ndarray] = {}
    metrics: dict[int, dict[str, float]] = {}
    members: dict[int, tuple[tuple[int, int], ...]] = {}
    for k in k_values:
        used = min(k, n_heads)
        pred, aggregated = _aggregate(all_test[:used], aggregation)
        predictions[k] = pred
        logits[k] = aggregated
        metrics[k] = classification_metrics(
            aggregated, yte, groups, ignore_groups=ignore_groups, predictions=pred
        )
        members[k] = tuple((head, 1) for head in range(used))
    return ArmEvaluation(
        arm="R1",
        aggregation=aggregation,
        reward=None,
        k_values=k_values,
        predictions=predictions,
        logits=logits,
        metrics=metrics,
        members=members,
        sigma_logit=None,
    )


__all__ = [
    "ArmEvaluation",
    "B2_CALIBRATION_SEED",
    "DEFAULT_B2_CANDIDATES",
    "DEFAULT_N_PROBE",
    "LogitCalibration",
    "LogitCalibrationError",
    "TARGET_FLIP_RATES",
    "calibrate_sigma_logit",
    "classification_metrics",
    "make_logit_bias",
    "run_b0",
    "run_b1",
    "run_b2",
    "run_r1",
]

"""Classification metrics and aggregations used by PSV (SPEC.md §4, §6.6).

All functions are pure and deterministic; inputs are numpy arrays.  Logits
have shape ``(n, C)`` for a single model and ``(K, n, C)`` for an ensemble of
``K`` members.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

#: Log-floor added inside both logarithms of b* (SPEC §4).
LOG_EPS = 1e-6

#: Regions ignored by the official WILDS FMoW worst-region metric.
FMOW_IGNORED_REGIONS: tuple[str, ...] = ("Other",)


def fmow_ignore_group_ids(region_names: Iterable[object]) -> tuple[int, ...]:
    """Group ids to skip for the official WILDS FMoW worst-region metric.

    ``region_names`` must be the dataset's region names *in group-id order*
    (``psv.data.load_dataset_info("fmow").group_names``).  The official
    convention excludes the ``"Other"`` region from worst-region accuracy.
    """
    names = tuple(str(name) for name in region_names)
    missing = [region for region in FMOW_IGNORED_REGIONS if region not in names]
    if missing:
        raise ValueError(
            f"region names {names} do not contain {missing}; expected the official "
            f"FMoW region order (see datasets.json)"
        )
    return tuple(
        index for index, name in enumerate(names) if name in FMOW_IGNORED_REGIONS
    )


def _as_logits(z: np.ndarray, *, ndim: int = 2) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != ndim:
        raise ValueError(f"expected {ndim}-D logits, got shape {z.shape}")
    if z.shape[-1] < 2:
        raise ValueError(f"need at least 2 classes, got shape {z.shape}")
    return z


def _as_labels(y: np.ndarray, n: int, num_classes: int) -> np.ndarray:
    y = np.asarray(y)
    if y.shape != (n,):
        raise ValueError(f"labels must have shape ({n},), got {y.shape}")
    if not np.issubdtype(y.dtype, np.integer):
        raise TypeError(f"labels must be integers, got dtype {y.dtype}")
    if y.size and (y.min() < 0 or y.max() >= num_classes):
        raise ValueError("label outside [0, num_classes)")
    return y


def b_star(z: np.ndarray, y: np.ndarray, num_classes: int | None = None) -> np.ndarray:
    """Bias vector ``b*(z) = log pi_true - log pi_pred`` (SPEC §4).

    ``pi_true`` is the class frequency from labels and ``pi_pred`` the class
    frequency from ``argmax(z)`` on the same examples.  ``1e-6`` is added
    inside both logs, so a class that is never predicted yields a finite
    negative entry rather than ``-inf``.
    """
    z = _as_logits(z)
    n, c = z.shape
    if num_classes is None:
        num_classes = c
    if num_classes != c:
        raise ValueError(f"num_classes={num_classes} but logits have {c} columns")
    y = _as_labels(y, n, c)
    pi_true = np.bincount(y, minlength=c).astype(np.float64) / n
    pi_pred = np.bincount(z.argmax(axis=-1), minlength=c).astype(np.float64) / n
    return np.log(pi_true + LOG_EPS) - np.log(pi_pred + LOG_EPS)


def plurality_vote(logits: np.ndarray) -> np.ndarray:
    """Per-example plurality vote over members ``logits`` ``(K, n, C)``.

    Ties are broken by the highest mean logit (averaged over members) among
    the tied classes; a remaining exact tie resolves to the lowest class
    index.  ``K == 1`` therefore equals the plain argmax.
    """
    z = _as_logits(logits, ndim=3)
    k, n, c = z.shape
    if k < 1:
        raise ValueError("need at least one member")
    member_pred = z.argmax(axis=-1)  # (K, n)
    counts = np.zeros((n, c), dtype=np.int64)
    rows = np.arange(n)
    for member in range(k):
        counts[rows, member_pred[member]] += 1
    winners = counts == counts.max(axis=1, keepdims=True)
    mean_logit = z.mean(axis=0)  # (n, C)
    score = np.where(winners, mean_logit, -np.inf)
    return score.argmax(axis=-1)


def logit_average(logits: np.ndarray) -> np.ndarray:
    """Per-example argmax of the mean logit over members ``(K, n, C)``."""
    z = _as_logits(logits, ndim=3)
    return z.mean(axis=0).argmax(axis=-1)


def accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    """Fraction of correct predictions."""
    y = np.asarray(y)
    pred = np.asarray(pred)
    if y.shape != pred.shape:
        raise ValueError(f"shape mismatch: y {y.shape} vs pred {pred.shape}")
    if y.size == 0:
        raise ValueError("empty input")
    return float(np.mean(y == pred))


def per_group_accuracy(
    y: np.ndarray, pred: np.ndarray, groups: np.ndarray
) -> dict[object, float]:
    """Accuracy for every group id present in ``groups``."""
    y = np.asarray(y)
    pred = np.asarray(pred)
    groups = np.asarray(groups)
    if not (y.shape == pred.shape == groups.shape):
        raise ValueError("y, pred and groups must have the same shape")
    out: dict[object, float] = {}
    for g in np.unique(groups):
        mask = groups == g
        out[g.item() if hasattr(g, "item") else g] = float(np.mean(y[mask] == pred[mask]))
    return out


def worst_group_accuracy(
    y: np.ndarray,
    pred: np.ndarray,
    groups: np.ndarray,
    *,
    ignore_groups: Iterable[int] = (),
) -> float:
    """Minimum per-group accuracy over the groups present (SPEC §4, §13).

    ``ignore_groups`` lists group ids excluded from the minimum.  The official
    WILDS FMoW worst-region metric skips ``"Other"``; callers pass
    ``fmow_ignore_group_ids(region_names)`` there (e.g. ``(5,)`` for the six
    official regions).  The default (nothing ignored) keeps the plain metric.
    """
    per_group = per_group_accuracy(y, pred, groups)
    ignored = {int(g) for g in ignore_groups}
    kept = {g: value for g, value in per_group.items() if g not in ignored}
    if not kept:
        raise ValueError("all present groups are ignored; nothing to minimise over")
    return float(min(kept.values()))


def cross_entropy(logits: np.ndarray, y: np.ndarray) -> float:
    """Mean cross-entropy from unnormalised logits (numerically stable)."""
    z = _as_logits(logits)
    n, c = z.shape
    y = _as_labels(y, n, c)
    shifted = z - z.max(axis=1, keepdims=True)
    log_z = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    log_probs = shifted - log_z
    return float(-np.mean(log_probs[np.arange(n), y]))


def flip_rate(base_logits: np.ndarray, candidate_logits: np.ndarray) -> float:
    """Fraction of examples whose argmax changes relative to the base model."""
    base = _as_logits(base_logits)
    cand = _as_logits(candidate_logits)
    if base.shape != cand.shape:
        raise ValueError(f"shape mismatch: {base.shape} vs {cand.shape}")
    return float(np.mean(base.argmax(axis=-1) != cand.argmax(axis=-1)))

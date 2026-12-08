"""Offline candidate selection, recalibration and aggregation (SPEC §6.5, §6.6, §9.4).

Everything here operates on **stored** logits (numpy arrays or CPU/GPU torch
tensors that can be moved to CPU); no backbone forward is ever run.  The pass-1
record is a set of candidate rows with identity ``(index, sign)``::

    sel_logits : (M, n_sel, C)   candidate logits on the selection split
    indices    : (M,)            perturbation index (one pair per index)
    signs      : (M,)            +1 or -1 (antithetic mirror)

Rewards follow §6.5: the primary reward is the task metric on ``sel``
(:func:`psv.metrics.worst_group_accuracy`, which for FMoW excludes the
``"Other"`` region), ties are broken by mean CE (lower is better).  The
secondary rule ranks by CE.  Aggregation follows §6.6: plurality vote with ties
broken by the highest mean logit, or logit averaging.

M2 (§6.2) applies each candidate's own ``b*_i = log pi_true - log pi_pred``
(``1e-6`` inside both logs) to its logits **before** scoring on ``sel`` and uses
that same member-specific bias at test time.  M3 additionally scores antithetic
pairs ``(+eps_i, -eps_i)``, ranks pairs by ``|R(+) - R(-)|`` on the recalibrated
score, keeps the better sign, and then takes the top-K pairs.

:func:`union_members` is the bridge to pass 2: it returns the deduplicated set
of ``(index, sign)`` members needed to evaluate every registered rule
``{plain, M2, M3} x {task, CE}`` for any ``K <= 50`` offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from psv.metrics import (
    LOG_EPS,
    b_star,
    cross_entropy,
    logit_average,
    plurality_vote,
    worst_group_accuracy,
)

#: K values evaluated offline (SPEC §9.4; H3 uses K in {1, 5, 10, 25, 50}).
K_SWEEP: tuple[int, ...] = (1, 5, 10, 25, 50)

#: Largest K the pass-1 union is built for (SPEC §9.4).
MAX_K = 50

#: Registered selection rewards (§6.5).
REWARDS: tuple[str, ...] = ("task", "ce")

#: Registered selection rules (§6.2).
RULES: tuple[str, ...] = ("plain", "M2", "M3")

#: Supported aggregation methods (§6.6).
AGGREGATIONS: tuple[str, ...] = ("vote", "logit_avg")


# ---------------------------------------------------------------------------
# input helpers
# ---------------------------------------------------------------------------


def to_numpy(value: np.ndarray | object, name: str = "array") -> np.ndarray:
    """Return a finite floating-point numpy array (torch tensors allowed)."""
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.floating):
        array = array.astype(np.float64)
    elif array.dtype == np.float16:
        # fp16 pass-1 storage: score in fp32, never in half precision.
        array = array.astype(np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def _as_logits(value: np.ndarray | object, ndim: int, name: str = "logits") -> np.ndarray:
    z = to_numpy(value, name)
    if z.ndim != ndim:
        raise ValueError(f"expected {ndim}-D {name}, got shape {z.shape}")
    if z.shape[-1] < 2:
        raise ValueError(f"need at least 2 classes, got shape {z.shape}")
    return z


def _as_labels(labels: np.ndarray | object, n: int, num_classes: int) -> np.ndarray:
    y = np.asarray(labels)
    if y.shape != (n,):
        raise ValueError(f"labels must have shape ({n},), got {y.shape}")
    if not np.issubdtype(y.dtype, np.integer):
        raise TypeError(f"labels must be integers, got dtype {y.dtype}")
    if y.size and (y.min() < 0 or y.max() >= num_classes):
        raise ValueError("label outside [0, num_classes)")
    return y.astype(np.int64, copy=False)


def _as_groups(groups: np.ndarray | object, n: int) -> np.ndarray:
    g = np.asarray(groups)
    if g.shape != (n,):
        raise ValueError(f"groups must have shape ({n},), got {g.shape}")
    return g


def validate_k(k: int) -> int:
    """Return ``k`` after checking ``1 <= k <= 50`` (SPEC §9.4)."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"K must be an integer, got {k!r}")
    k = int(k)
    if not 1 <= k <= MAX_K:
        raise ValueError(f"K must be in [1, {MAX_K}], got {k}")
    return k


def _check_reward(reward: str) -> str:
    if reward not in REWARDS:
        raise ValueError(f"reward must be one of {REWARDS}, got {reward!r}")
    return reward


def default_ignore_groups(dataset: str, group_names: Sequence[object]) -> tuple[int, ...]:
    """Group ids the task reward ignores for ``dataset`` (FMoW skips "Other")."""
    # Imported lazily: psv.evaluate pulls torch/backbones, which selection does
    # not need, and evaluate may import this module later without a cycle.
    from psv.evaluate import reward_ignore_group_ids

    return reward_ignore_group_ids(dataset, group_names)


# ---------------------------------------------------------------------------
# rewards and ranking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardScores:
    """Primary task reward (higher better) and mean CE (lower better) per row."""

    task: np.ndarray
    ce: np.ndarray

    def __len__(self) -> int:
        return int(self.task.shape[0])


def score_candidates(
    logits: np.ndarray | object,
    labels: np.ndarray | object,
    groups: np.ndarray | object,
    *,
    ignore_groups: Iterable[int] = (),
) -> RewardScores:
    """Reward every candidate row on ``sel`` (task metric and mean CE)."""
    z = _as_logits(logits, 3)
    m, n, c = z.shape
    y = _as_labels(labels, n, c)
    g = _as_groups(groups, n)
    if m < 1:
        raise ValueError("need at least one candidate")
    ignored = tuple(int(v) for v in ignore_groups)
    task = np.empty(m, dtype=np.float64)
    ce = np.empty(m, dtype=np.float64)
    for row in range(m):
        pred = z[row].argmax(axis=-1)
        task[row] = worst_group_accuracy(
            y, pred, g, ignore_groups=ignored
        )
        ce[row] = cross_entropy(z[row], y)
    return RewardScores(task=task, ce=ce)


def rank_candidates(scores: RewardScores, *, reward: str = "task") -> np.ndarray:
    """Row order from best to worst under ``reward``.

    ``task``: descending task reward, ties broken by ascending CE, then row
    index (SPEC §6.5).  ``ce``: ascending CE, ties broken by descending task
    reward, then row index.
    """
    reward = _check_reward(reward)
    task = np.asarray(scores.task, dtype=np.float64)
    ce = np.asarray(scores.ce, dtype=np.float64)
    if task.shape != ce.shape or task.ndim != 1:
        raise ValueError("task and CE scores must be 1-D and equal length")
    index = np.arange(task.shape[0])
    if reward == "task":
        return np.lexsort((index, ce, -task))
    return np.lexsort((index, -task, ce))


def top_k_rows(scores: RewardScores, k: int, *, reward: str = "task") -> np.ndarray:
    """Row indices of the top ``k`` candidates (at most the population size)."""
    k = validate_k(k)
    return rank_candidates(scores, reward=reward)[:k]


def select_plain(
    logits: np.ndarray | object,
    labels: np.ndarray | object,
    groups: np.ndarray | object,
    k: int,
    *,
    reward: str = "task",
    ignore_groups: Iterable[int] = (),
) -> np.ndarray:
    """Top-``k`` candidate rows by the plain (unrecalibrated) reward."""
    scores = score_candidates(logits, labels, groups, ignore_groups=ignore_groups)
    return top_k_rows(scores, k, reward=reward)


# ---------------------------------------------------------------------------
# M2 — per-candidate recalibration
# ---------------------------------------------------------------------------


def recalibration_bias(
    logits: np.ndarray | object,
    labels: np.ndarray | object,
    num_classes: int | None = None,
) -> np.ndarray:
    """``b*`` for one model ``(n, C) -> (C,)`` or per candidate ``(M, n, C) -> (M, C)``.

    ``pi_true`` comes from the ``sel`` labels and ``pi_pred`` from each model's
    own ``argmax`` on the same examples; ``1e-6`` is added inside both logs.
    """
    z = to_numpy(logits, "logits")
    if z.ndim not in (2, 3):
        raise ValueError(f"expected 2-D or 3-D logits, got shape {z.shape}")
    c = z.shape[-1]
    if num_classes is None:
        num_classes = c
    if num_classes != c:
        raise ValueError(f"num_classes={num_classes} but logits have {c} columns")
    n = z.shape[-2]
    y = _as_labels(labels, n, c)
    if z.ndim == 2:
        return b_star(z, y, num_classes=c)

    pi_true = np.bincount(y, minlength=c).astype(np.float64) / n
    pred = z.argmax(axis=-1)  # (M, n)
    pi_pred = np.stack(
        [np.bincount(row, minlength=c).astype(np.float64) / n for row in pred]
    )
    return np.log(pi_true + LOG_EPS)[None, :] - np.log(pi_pred + LOG_EPS)


def apply_bias(logits: np.ndarray | object, bias: np.ndarray | object) -> np.ndarray:
    """Add ``b*`` to logits; ``(C,)`` for one model or ``(M, C)`` per candidate."""
    z = to_numpy(logits, "logits")
    b = np.asarray(bias, dtype=np.float64)
    if z.ndim == 2:
        if b.shape != (z.shape[1],):
            raise ValueError(f"bias shape {b.shape} does not match logits {z.shape}")
        return z + b.astype(z.dtype, copy=False)
    if z.ndim == 3:
        if b.shape != (z.shape[0], z.shape[2]):
            raise ValueError(f"bias shape {b.shape} does not match logits {z.shape}")
        return z + b[:, None, :].astype(z.dtype, copy=False)
    raise ValueError(f"expected 2-D or 3-D logits, got shape {z.shape}")


def recalibrate_logits(
    logits: np.ndarray | object,
    labels: np.ndarray | object,
    num_classes: int | None = None,
) -> np.ndarray:
    """Return ``z + b*(z)`` (M2); each row uses its own predicted frequencies."""
    return apply_bias(logits, recalibration_bias(logits, labels, num_classes))


def select_m2(
    logits: np.ndarray | object,
    labels: np.ndarray | object,
    groups: np.ndarray | object,
    k: int,
    *,
    reward: str = "task",
    ignore_groups: Iterable[int] = (),
) -> np.ndarray:
    """Top-``k`` candidate rows scored *after* per-candidate recalibration."""
    adjusted = recalibrate_logits(logits, labels)
    scores = score_candidates(adjusted, labels, groups, ignore_groups=ignore_groups)
    return top_k_rows(scores, k, reward=reward)


def apply_member_biases(
    member_test_logits: np.ndarray | object,
    member_sel_logits: np.ndarray | object,
    sel_labels: np.ndarray | object,
) -> np.ndarray:
    """Test-time M2: add each member's ``sel``-derived ``b*_i`` to its logits.

    ``member_test_logits`` and ``member_sel_logits`` are ``(K, n, C)`` aligned
    by member; the returned test logits are ``(K, n_test, C)``.
    """
    test = _as_logits(member_test_logits, 3, "member_test_logits")
    sel = _as_logits(member_sel_logits, 3, "member_sel_logits")
    if test.shape[0] != sel.shape[0] or test.shape[2] != sel.shape[2]:
        raise ValueError(
            f"member logit shapes disagree: test {test.shape}, sel {sel.shape}"
        )
    bias = recalibration_bias(sel, sel_labels, num_classes=test.shape[2])
    return apply_bias(test, bias)


# ---------------------------------------------------------------------------
# M3 — antithetic pairs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AntitheticSelection:
    """Pairs kept by M3, in rank order."""

    pair_ids: tuple[int, ...]
    signs: tuple[int, ...]
    rows: tuple[int, ...]
    gaps: tuple[float, ...]

    @property
    def members(self) -> tuple[tuple[int, int], ...]:
        """``(index, sign)`` identities of the kept members."""
        return tuple(zip(self.pair_ids, self.signs))


def _pair_rows(
    indices: np.ndarray | object, signs: np.ndarray | object
) -> tuple[tuple[int, int, int], ...]:
    """Return ``(pair_id, row_plus, row_minus)`` for every complete pair."""
    idx = np.asarray(indices)
    sg = np.asarray(signs)
    if idx.ndim != 1 or sg.ndim != 1 or idx.shape != sg.shape:
        raise ValueError("indices and signs must be 1-D arrays of equal length")
    lookup: dict[tuple[int, int], int] = {}
    for row, (index, sign) in enumerate(zip(idx, sg)):
        i, s = int(index), int(sign)
        if s not in (1, -1):
            raise ValueError(f"sign must be +1 or -1, got {s}")
        if (i, s) in lookup:
            raise ValueError(f"duplicate candidate (index={i}, sign={s:+d})")
        lookup[(i, s)] = row
    pairs: list[tuple[int, int, int]] = []
    for i in sorted({index for index, _ in lookup}):
        if (i, 1) not in lookup or (i, -1) not in lookup:
            raise ValueError(f"antithetic pair {i} is missing a sign")
        pairs.append((i, lookup[(i, 1)], lookup[(i, -1)]))
    return tuple(pairs)


def _antithetic_from_scores(
    scores: RewardScores,
    indices: np.ndarray | object,
    signs: np.ndarray | object,
    k: int,
    reward: str,
) -> AntitheticSelection:
    k = validate_k(k)
    reward = _check_reward(reward)
    quality = scores.task if reward == "task" else -scores.ce
    # Secondary tie-break is the other §6.5 signal (higher is better).
    secondary = -scores.ce if reward == "task" else scores.task
    pairs = _pair_rows(indices, signs)
    if not pairs:
        raise ValueError("no antithetic pairs")
    pair_ids = np.array([p[0] for p in pairs], dtype=np.int64)
    gaps = np.empty(len(pairs), dtype=np.float64)
    chosen_rows = np.empty(len(pairs), dtype=np.int64)
    chosen_signs = np.empty(len(pairs), dtype=np.int64)
    for j, (_, row_plus, row_minus) in enumerate(pairs):
        q_plus = quality[row_plus]
        q_minus = quality[row_minus]
        gaps[j] = abs(q_plus - q_minus)
        if q_plus > q_minus:
            chosen_rows[j], chosen_signs[j] = row_plus, 1
        elif q_minus > q_plus:
            chosen_rows[j], chosen_signs[j] = row_minus, -1
        elif secondary[row_plus] >= secondary[row_minus]:  # CE tie-break, then +
            chosen_rows[j], chosen_signs[j] = row_plus, 1
        else:
            chosen_rows[j], chosen_signs[j] = row_minus, -1
    order = np.lexsort(
        (pair_ids, -secondary[chosen_rows], -quality[chosen_rows], -gaps)
    )
    selected = order[:k]
    return AntitheticSelection(
        pair_ids=tuple(int(pair_ids[j]) for j in selected),
        signs=tuple(int(chosen_signs[j]) for j in selected),
        rows=tuple(int(chosen_rows[j]) for j in selected),
        gaps=tuple(float(gaps[j]) for j in selected),
    )


def antithetic_selection(
    logits: np.ndarray | object,
    labels: np.ndarray | object,
    groups: np.ndarray | object,
    indices: np.ndarray | object,
    signs: np.ndarray | object,
    k: int,
    *,
    reward: str = "task",
    ignore_groups: Iterable[int] = (),
) -> AntitheticSelection:
    """M3: score both signs on the recalibrated reward, keep top-``k`` pairs.

    Pairs are ranked by ``|R(+) - R(-)|``; within a pair the higher-quality sign
    is kept (exact ties keep ``+``).  ``indices``/``signs`` must describe
    complete antithetic pairs.
    """
    adjusted = recalibrate_logits(logits, labels)
    scores = score_candidates(adjusted, labels, groups, ignore_groups=ignore_groups)
    return _antithetic_from_scores(scores, indices, signs, k, reward)


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------


def _check_aggregation(method: str) -> str:
    if method not in AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {AGGREGATIONS}, got {method!r}")
    return method


def aggregate_predictions(
    member_logits: np.ndarray | object, method: str = "vote"
) -> np.ndarray:
    """Per-example prediction from ``(K, n, C)`` member logits (§6.6)."""
    method = _check_aggregation(method)
    z = _as_logits(member_logits, 3, "member_logits")
    if method == "vote":
        return plurality_vote(z)
    return logit_average(z)


def aggregate_logits(
    member_logits: np.ndarray | object, method: str = "vote"
) -> np.ndarray:
    """Aggregated ``(n, C)`` logits (mean over members; used for CE reporting)."""
    _check_aggregation(method)
    z = _as_logits(member_logits, 3, "member_logits")
    return z.mean(axis=0)


# ---------------------------------------------------------------------------
# pass-2 union
# ---------------------------------------------------------------------------


def rows_to_members(
    indices: np.ndarray | object,
    signs: np.ndarray | object,
    rows: Iterable[int],
) -> tuple[tuple[int, int], ...]:
    """Convert pass-1 row indices to ``(index, sign)`` member identities."""
    idx = np.asarray(indices)
    sg = np.asarray(signs)
    if idx.ndim != 1 or sg.shape != idx.shape:
        raise ValueError("indices and signs must be 1-D arrays of equal length")
    return tuple((int(idx[row]), int(sg[row])) for row in rows)


def union_members(
    logits: np.ndarray | object,
    labels: np.ndarray | object,
    groups: np.ndarray | object,
    indices: np.ndarray | object,
    signs: np.ndarray | object,
    *,
    k: int = MAX_K,
    ignore_groups: Iterable[int] = (),
) -> tuple[tuple[int, int], ...]:
    """Union of top-``k`` members under every registered rule (SPEC §9.4).

    Covers ``{plain, M2, M3} x {task, CE}``.  The result is deduplicated and
    sorted in pass-1 candidate order ``(index, +1)`` then ``(index, -1)``; pass
    it to :meth:`psv.evaluate.TwoPassEvaluator.run_pass2`.
    """
    k = validate_k(k)
    z = _as_logits(logits, 3)
    ignored = tuple(int(v) for v in ignore_groups)
    plain_scores = score_candidates(z, labels, groups, ignore_groups=ignored)
    adjusted = recalibrate_logits(z, labels)
    m2_scores = score_candidates(adjusted, labels, groups, ignore_groups=ignored)

    found: set[tuple[int, int]] = set()
    for reward in REWARDS:
        found.update(
            rows_to_members(indices, signs, top_k_rows(plain_scores, k, reward=reward))
        )
        found.update(
            rows_to_members(indices, signs, top_k_rows(m2_scores, k, reward=reward))
        )
        selected = _antithetic_from_scores(m2_scores, indices, signs, k, reward)
        found.update(selected.members)

    ordered = sorted(found, key=lambda member: (member[0], 0 if member[1] == 1 else 1))
    return tuple(ordered)


__all__ = [
    "AGGREGATIONS",
    "AntitheticSelection",
    "K_SWEEP",
    "MAX_K",
    "REWARDS",
    "RULES",
    "RewardScores",
    "aggregate_logits",
    "aggregate_predictions",
    "antithetic_selection",
    "apply_bias",
    "apply_member_biases",
    "default_ignore_groups",
    "rank_candidates",
    "recalibrate_logits",
    "recalibration_bias",
    "rows_to_members",
    "score_candidates",
    "select_m2",
    "select_plain",
    "to_numpy",
    "top_k_rows",
    "union_members",
    "validate_k",
]

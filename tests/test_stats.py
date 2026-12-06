"""Tests for :mod:`psv.stats` (SPEC §5, §13).

The central requirement is that worst-group metrics are *recomputed* inside
each bootstrap resample (not averaged from per-example values).
"""

from __future__ import annotations

import numpy as np
import pytest

from psv.metrics import worst_group_accuracy
from psv.stats import (
    paired_stratified_bootstrap,
    stratified_resample_indices,
)


def _data(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 60
    y = rng.integers(0, 2, size=n)
    groups = np.repeat(np.arange(3), n // 3)
    pred_a = np.where(rng.random(n) < 0.7, y, 1 - y)
    pred_b = np.where(rng.random(n) < 0.5, y, 1 - y)
    return y, groups, pred_a, pred_b


def test_stratified_resample_preserves_group_sizes() -> None:
    _, groups, _, _ = _data()
    rng = np.random.default_rng(11)
    idx = stratified_resample_indices(groups, rng)
    assert idx.shape == groups.shape
    before = np.bincount(groups - groups.min())
    after = np.bincount(groups[idx] - groups.min())
    np.testing.assert_array_equal(before, after)

    # Real check: the exact draws are within-stratum, with replacement.  An
    # independent reference stream reproduces them group by group.
    ref_rng = np.random.default_rng(11)
    expected = np.concatenate(
        [
            ref_rng.choice(
                np.flatnonzero(groups == g),
                size=int(np.sum(groups == g)),
                replace=True,
            )
            for g in np.unique(groups)
        ]
    )
    np.testing.assert_array_equal(idx, expected)
    # replacement actually happens within at least one stratum
    assert any(
        len(np.unique(idx[groups[idx] == g])) < int(np.sum(groups[idx] == g))
        for g in np.unique(groups)
    )


def test_worst_group_recomputed_inside_each_resample() -> None:
    y, groups, pred_a, pred_b = _data()
    n_resamples, seed = 7, 3
    out = paired_stratified_bootstrap(
        y,
        groups,
        {"a": pred_a, "b": pred_b},
        worst_group_accuracy,
        n_resamples=n_resamples,
        seed=seed,
    )

    # point estimates are computed on the full data
    assert out["a"].estimate == worst_group_accuracy(y, pred_a, groups)
    assert out["b"].estimate == worst_group_accuracy(y, pred_b, groups)

    # reproduce the resamples independently and recompute the metric by hand
    rng = np.random.default_rng(seed)
    for r in range(n_resamples):
        idx = stratified_resample_indices(groups, rng)
        assert out["a"].samples[r] == pytest.approx(
            worst_group_accuracy(y[idx], pred_a[idx], groups[idx])
        )
        assert out["b"].samples[r] == pytest.approx(
            worst_group_accuracy(y[idx], pred_b[idx], groups[idx])
        )


def test_paired_deltas_and_percentile_interval() -> None:
    y, groups, pred_a, pred_b = _data()
    out = paired_stratified_bootstrap(
        y, groups, {"a": pred_a, "b": pred_b}, worst_group_accuracy, n_resamples=50, seed=1
    )
    delta = out["delta:b"]
    np.testing.assert_allclose(
        delta.samples, out["b"].samples - out["a"].samples, rtol=0.0, atol=0.0
    )
    assert delta.estimate == pytest.approx(out["b"].estimate - out["a"].estimate)

    for name in ("a", "b"):
        lo, hi = np.percentile(out[name].samples, [2.5, 97.5])
        assert out[name].lo == pytest.approx(float(lo))
        assert out[name].hi == pytest.approx(float(hi))
        assert out[name].lo <= out[name].estimate <= out[name].hi


def test_bootstrap_is_deterministic_and_seed_dependent() -> None:
    y, groups, pred_a, _ = _data()
    kwargs = dict(n_resamples=20, seed=5)
    first = paired_stratified_bootstrap(y, groups, {"a": pred_a}, worst_group_accuracy, **kwargs)
    second = paired_stratified_bootstrap(y, groups, {"a": pred_a}, worst_group_accuracy, **kwargs)
    np.testing.assert_array_equal(first["a"].samples, second["a"].samples)

    other = paired_stratified_bootstrap(
        y, groups, {"a": pred_a}, worst_group_accuracy, n_resamples=20, seed=6
    )
    assert not np.array_equal(first["a"].samples, other["a"].samples)


def test_base_arm_selection() -> None:
    y, groups, pred_a, pred_b = _data()
    out = paired_stratified_bootstrap(
        y,
        groups,
        {"a": pred_a, "b": pred_b},
        worst_group_accuracy,
        n_resamples=5,
        seed=0,
        base="b",
    )
    assert "delta:a" in out
    assert "delta:b" not in out


def test_bootstrap_validation() -> None:
    y, groups, pred_a, _ = _data()
    with pytest.raises(ValueError):
        paired_stratified_bootstrap(y, groups, {}, worst_group_accuracy)
    with pytest.raises(ValueError):
        paired_stratified_bootstrap(y, groups, {"a": pred_a[:-1]}, worst_group_accuracy)
    with pytest.raises(ValueError):
        paired_stratified_bootstrap(y, groups, {"a": pred_a}, worst_group_accuracy, n_resamples=0)
    with pytest.raises(ValueError):
        paired_stratified_bootstrap(
            y, groups, {"a": pred_a}, worst_group_accuracy, n_resamples=2, alpha=0.0
        )
    with pytest.raises(KeyError):
        paired_stratified_bootstrap(
            y, groups, {"a": pred_a}, worst_group_accuracy, n_resamples=2, base="missing"
        )
    with pytest.raises(ValueError):
        stratified_resample_indices(np.zeros((2, 2), dtype=int), np.random.default_rng(0))

"""Tests for :mod:`psv.arms` (SPEC §6.2).

B0 metrics, B1 recalibration on an imbalanced toy, B2 logit-bias determinism and
flip-rate calibration monotonicity, and the R1 bootstrap LP ensemble.
"""

from __future__ import annotations

import numpy as np
import pytest

from psv import arms, select
from psv.metrics import cross_entropy, worst_group_accuracy


def _toy_sel(n: int = 300, c: int = 3, seed: int = 0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, c))
    y = rng.integers(0, c, size=n)
    groups = np.arange(n) % 4
    return z, y, groups


def test_b0_matches_hand_metrics() -> None:
    y = np.array([0, 1, 0, 1])
    groups = np.array([0, 0, 1, 1])
    z = np.array([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [0.0, 2.0]])
    result = arms.run_b0(z, y, groups)
    assert result.arm == "B0"
    assert result.k_values == (1,)
    np.testing.assert_array_equal(result.predictions[1], z.argmax(-1))
    np.testing.assert_allclose(result.logits[1], z)
    assert result.metrics[1]["avg_acc"] == pytest.approx(1.0)
    assert result.metrics[1]["worst_group"] == pytest.approx(1.0)
    assert result.metrics[1]["ce"] == pytest.approx(cross_entropy(z, y))
    assert result.metrics[1] == arms.classification_metrics(z, y, groups)


def test_b1_changes_predictions_on_imbalanced_toy() -> None:
    n_sel = 8
    y_sel = np.array([0] * 6 + [1] * 2)
    sel = np.tile(np.array([[2.0, 0.0]]), (n_sel, 1))
    sel[-1] = [0.0, 2.0]  # pi_pred = (7/8, 1/8) while pi_true = (6/8, 2/8)
    y_test = np.zeros(4, dtype=int)
    groups = np.array([0, 0, 1, 1])
    test = np.tile(np.array([[0.1, 0.0]]), (4, 1))

    b0 = arms.run_b0(test, y_test, groups)
    b1 = arms.run_b1(sel, y_sel, test, y_test, groups)
    np.testing.assert_array_equal(b0.predictions[1], np.zeros(4, dtype=int))
    np.testing.assert_array_equal(b1.predictions[1], np.ones(4, dtype=int))
    assert not np.array_equal(b0.predictions[1], b1.predictions[1])
    assert b1.metrics[1]["avg_acc"] == pytest.approx(0.0)
    assert b1.metrics[1]["avg_acc"] < b0.metrics[1]["avg_acc"]

    bias = select.recalibration_bias(sel, y_sel)
    np.testing.assert_allclose(
        b1.logits[1], select.apply_bias(test, bias)
    )


def test_b2_logit_bias_is_deterministic() -> None:
    a = arms.make_logit_bias(7, 3, 5, 0.4)
    b = arms.make_logit_bias(7, 3, 5, 0.4)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, arms.make_logit_bias(7, 4, 5, 0.4))
    assert not np.allclose(a, arms.make_logit_bias(8, 3, 5, 0.4))
    np.testing.assert_array_equal(
        arms.make_logit_bias(7, 3, 5, 0.0), np.zeros(5)
    )
    with pytest.raises(ValueError):
        arms.make_logit_bias(7, 3, 1, 0.4)
    with pytest.raises(ValueError):
        arms.make_logit_bias(7, 3, 5, -1.0)


def test_b2_flip_rate_calibration_is_monotone() -> None:
    z, _, _ = _toy_sel(n=1000, c=3, seed=2)
    targets = (0.01, 0.02, 0.05, 0.10)
    results = [
        arms.calibrate_sigma_logit(z, target, n_probe=16)
        for target in targets
    ]
    sigmas = [r.sigma for r in results]
    achieved = [r.achieved_median_flip for r in results]
    assert all(r.within_tolerance for r in results)
    assert all(b >= a for a, b in zip(sigmas, sigmas[1:]))
    assert sigmas[-1] > sigmas[0]
    assert all(b >= a for a, b in zip(achieved, achieved[1:]))
    for target, result in zip(targets, results):
        assert abs(result.achieved_median_flip - target) / target <= 0.20


def test_b2_sweep_and_reproducibility() -> None:
    z_sel, y_sel, g_sel = _toy_sel(n=300, c=3, seed=3)
    z_test, y_test, g_test = _toy_sel(n=120, c=3, seed=4)
    kwargs = dict(
        target=0.10,
        reward="task",
        aggregation="vote",
        n_candidates=60,
        seed=11,
        k_values=(1, 5, 25, 50),
    )
    first = arms.run_b2(z_sel, y_sel, g_sel, z_test, y_test, g_test, **kwargs)
    second = arms.run_b2(z_sel, y_sel, g_sel, z_test, y_test, g_test, **kwargs)
    assert first.arm == "B2" and first.reward == "task"
    assert first.k_values == (1, 5, 25, 50)
    assert first.sigma_logit == pytest.approx(second.sigma_logit)
    for k in first.k_values:
        np.testing.assert_array_equal(first.predictions[k], second.predictions[k])
        assert first.predictions[k].shape == y_test.shape
        assert first.logits[k].shape == (len(y_test), 3)
        assert len(first.members[k]) == min(k, 60)
        assert set(first.metrics[k]) == {"avg_acc", "worst_group", "ce"}
        assert first.metrics[k]["ce"] == pytest.approx(
            cross_entropy(first.logits[k], y_test)
        )
        assert first.metrics[k]["worst_group"] == pytest.approx(
            worst_group_accuracy(y_test, first.predictions[k], g_test)
        )
    # Top-K members are nested (the ranking is a prefix).
    assert first.members[1] == first.members[5][:1]
    assert first.members[5] == first.members[25][:5]

    alt = arms.run_b2(
        z_sel,
        y_sel,
        g_sel,
        z_test,
        y_test,
        g_test,
        target=0.10,
        reward="ce",
        aggregation="logit_avg",
        n_candidates=60,
        seed=11,
        k_values=(1, 5),
    )
    assert alt.reward == "ce" and alt.aggregation == "logit_avg"
    assert set(alt.predictions) == {1, 5}
    with pytest.raises(ValueError):
        arms.run_b2(
            z_sel, y_sel, g_sel, z_test, y_test, g_test, target=0.03
        )
    with pytest.raises(ValueError):
        arms.run_b2(
            z_sel,
            y_sel,
            g_sel,
            z_test,
            y_test,
            g_test,
            seed=arms.B2_CALIBRATION_SEED,
        )


def _toy_features(seed: int = 0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    n_train, n_sel, n_test, dim = 60, 30, 30, 5
    y_train = rng.integers(0, 2, size=n_train)
    y_sel = rng.integers(0, 2, size=n_sel)
    y_test = rng.integers(0, 2, size=n_test)

    def make(y: np.ndarray) -> np.ndarray:
        x = rng.normal(size=(len(y), dim)).astype(np.float32)
        x[:, 0] += 1.6 * y
        x[:, 1] -= 0.8 * y
        return x

    return make(y_train), y_train, make(y_sel), y_sel, make(y_test), y_test


def test_r1_bootstrap_lp_ensemble_runs_and_is_deterministic() -> None:
    import torch

    Xtr, ytr, Xsel, ysel, Xte, yte = _toy_features(seed=5)
    groups = np.arange(len(yte)) % 4
    kwargs = dict(
        k_values=(1, 2),
        n_heads=2,
        seed=0,
        device="cpu",
        max_iter=10,
        tol=1e-4,
    )
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # toy CPU fits: thread overhead otherwise dominates
    try:
        result = arms.run_r1(
            Xtr, ytr, Xsel, ysel, Xte, yte, groups, **kwargs
        )
        again = arms.run_r1(
            Xtr, ytr, Xsel, ysel, Xte, yte, groups, **kwargs
        )
    finally:
        torch.set_num_threads(threads)
    assert result.arm == "R1"
    assert result.k_values == (1, 2)
    assert result.aggregation == "vote"
    for k in (1, 2):
        assert result.predictions[k].shape == yte.shape
        assert result.logits[k].shape == (len(yte), 2)
        assert len(result.members[k]) == k
        assert set(result.metrics[k]) == {"avg_acc", "worst_group", "ce"}
        assert 0.0 <= result.metrics[k]["avg_acc"] <= 1.0
    # K = 1 is the first head; K = 2 adds the second.
    assert result.members[1] == ((0, 1),)
    assert result.members[2] == ((0, 1), (1, 1))

    np.testing.assert_array_equal(result.predictions[2], again.predictions[2])
    np.testing.assert_allclose(result.logits[2], again.logits[2])

    with pytest.raises(ValueError):
        arms.run_r1(
            Xtr, ytr, Xsel, ysel, Xte, yte, groups, n_heads=1, k_values=(1, 2)
        )

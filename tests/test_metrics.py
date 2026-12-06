"""Tests for :mod:`psv.metrics` (SPEC §4, §6.6).

Covers b*, the plurality vote with the tie rule, logit averaging, the
worst-group metric, CE, accuracy and flip rate.
"""

from __future__ import annotations

import numpy as np
import pytest

from psv.metrics import (
    FMOW_IGNORED_REGIONS,
    LOG_EPS,
    accuracy,
    b_star,
    cross_entropy,
    flip_rate,
    fmow_ignore_group_ids,
    logit_average,
    per_group_accuracy,
    plurality_vote,
    worst_group_accuracy,
)


def test_b_star_hand_computed_three_class() -> None:
    """b* = log pi_true - log pi_pred on a hand-counted 3-class example."""
    y = np.array([0, 0, 0, 1, 1, 2])
    # argmax of each row: 0, 0, 1, 1, 1, 2 -> pi_pred = (2, 3, 1) / 6
    z = np.array(
        [
            [3.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 3.0],
        ]
    )
    pi_true = np.array([3.0, 2.0, 1.0]) / 6.0
    pi_pred = np.array([2.0, 3.0, 1.0]) / 6.0
    expected = np.log(pi_true + LOG_EPS) - np.log(pi_pred + LOG_EPS)

    got = b_star(z, y)
    assert got.shape == (3,)
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-12)
    # class present in both with equal frequency contributes exactly zero
    assert got[2] == 0.0
    assert got[0] > 0.0 > got[1]


def test_b_star_zero_predicted_class_stays_finite() -> None:
    """A class that is never predicted gives a large but finite correction."""
    y = np.array([0, 1, 1])
    z = np.tile(np.array([[5.0, 0.0, 0.0]]), (3, 1))  # every argmax is class 0
    got = b_star(z, y)
    assert np.all(np.isfinite(got))
    pi_true = np.array([1.0, 2.0, 0.0]) / 3.0
    np.testing.assert_allclose(
        got, np.log(pi_true + LOG_EPS) - np.log(np.array([1.0, 0.0, 0.0]) + LOG_EPS), atol=1e-12
    )
    # class 2 is neither true nor predicted: log(eps) - log(eps) == 0 exactly
    assert got[2] == 0.0


def test_b_star_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        b_star(np.zeros((2, 3)), np.array([0, 1]), num_classes=4)
    with pytest.raises(TypeError):
        b_star(np.zeros((2, 3)), np.array([0.0, 1.0]))
    with pytest.raises(ValueError):
        b_star(np.zeros((2, 3)), np.array([0, 3]))


def _vote_example() -> np.ndarray:
    """(K=5, n=3, C=3) logits with a plurality win, a mean-logit tie-break,
    and a tie broken towards the higher mean logit."""
    z = np.zeros((5, 3, 3))
    # example 0: counts (2,2,1) -> tie {0,1}; mean logits (1.0, 0.8, 0.6) -> 0
    z[0, 0] = [2.0, 0.0, 0.0]
    z[1, 0] = [3.0, 0.0, 0.0]
    z[2, 0] = [0.0, 2.0, 0.0]
    z[3, 0] = [0.0, 2.0, 0.0]
    z[4, 0] = [0.0, 0.0, 3.0]
    # example 1: counts (2,2,1) -> tie {0,1}; mean logits (0.3, 0.8, 0.6) -> 1
    z[0, 1] = [1.0, 0.0, 0.0]
    z[1, 1] = [0.5, 0.0, 0.0]
    z[2, 1] = [0.0, 2.0, 0.0]
    z[3, 1] = [0.0, 2.0, 0.0]
    z[4, 1] = [0.0, 0.0, 3.0]
    # example 2: clean plurality for class 2
    z[0, 2] = [2.0, 0.0, 0.0]
    z[1, 2] = [2.0, 0.0, 0.0]
    z[2, 2] = [0.0, 0.0, 2.0]
    z[3, 2] = [0.0, 0.0, 2.0]
    z[4, 2] = [0.0, 0.0, 2.0]
    return z


def test_plurality_vote_ties_use_highest_mean_logit() -> None:
    z = _vote_example()
    np.testing.assert_array_equal(plurality_vote(z), np.array([0, 1, 2]))


def test_plurality_vote_k1_equals_argmax() -> None:
    rng = np.random.default_rng(0)
    z = rng.standard_normal((1, 25, 4))
    np.testing.assert_array_equal(plurality_vote(z), z[0].argmax(axis=-1))


def test_logit_average_can_differ_from_vote() -> None:
    """Two members vote class 0 but the mean logit favours class 1."""
    z = np.array(
        [
            [[1.0, 0.0]],
            [[1.0, 0.0]],
            [[0.0, 5.0]],
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(plurality_vote(z), np.array([0]))
    np.testing.assert_array_equal(logit_average(z), np.array([1]))


def test_worst_group_accuracy_known_groups() -> None:
    y = np.array([0, 0, 1, 1, 2, 2, 2])
    pred = np.array([0, 0, 1, 0, 0, 0, 0])
    groups = np.array([0, 0, 1, 1, 2, 2, 2])
    per_group = per_group_accuracy(y, pred, groups)
    assert per_group == {0: 1.0, 1: 0.5, 2: 0.0}
    assert worst_group_accuracy(y, pred, groups) == 0.0


def test_worst_group_uses_groups_present() -> None:
    y = np.array([0, 1, 1, 0])
    pred = np.array([0, 1, 0, 0])
    groups = np.array([7, 7, 9, 9])
    per_group = per_group_accuracy(y, pred, groups)
    assert per_group == {7: 1.0, 9: 0.5}
    assert worst_group_accuracy(y, pred, groups) == 0.5


_FMOW_REGION_NAMES = (
    "Asia",
    "Europe",
    "Africa",
    "Americas",
    "Oceania",
    "Other",
)


def _fmow_toy() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """6-region toy where region 5 ('Other') has accuracy 0 and is skipped."""
    groups = np.repeat(np.arange(6), 4)
    y = np.zeros(groups.size, dtype=np.int64)
    correct = np.array([4, 3, 2, 1, 2, 0])  # per-region correct counts / 4
    pred = np.ones(groups.size, dtype=np.int64)
    start = 0
    for region, n_correct in enumerate(correct):
        pred[start : start + n_correct] = 0
        start += 4
    return y, pred, groups


def test_fmow_ignore_group_ids_follow_region_order() -> None:
    assert FMOW_IGNORED_REGIONS == ("Other",)
    assert fmow_ignore_group_ids(_FMOW_REGION_NAMES) == (5,)
    assert fmow_ignore_group_ids(("Other", "Asia", "Europe")) == (0,)
    with pytest.raises(ValueError):
        fmow_ignore_group_ids(("Asia", "Europe"))


def test_worst_region_skips_other_only_when_asked() -> None:
    y, pred, groups = _fmow_toy()
    per_group = per_group_accuracy(y, pred, groups)
    assert per_group[5] == 0.0
    assert per_group[3] == 0.25

    ignore = fmow_ignore_group_ids(_FMOW_REGION_NAMES)
    # default: 'Other' participates, so the worst region is 0.0
    assert worst_group_accuracy(y, pred, groups) == 0.0
    # official FMoW convention: 'Other' is skipped -> next worst region
    assert worst_group_accuracy(y, pred, groups, ignore_groups=ignore) == 0.25
    # ignoring an absent id changes nothing; ignoring every present id is an error
    assert worst_group_accuracy(y, pred, groups, ignore_groups=(99,)) == 0.0
    with pytest.raises(ValueError):
        worst_group_accuracy(y, pred, groups, ignore_groups=range(6))


def test_accuracy_cross_entropy_flip_rate() -> None:
    z = np.array([[0.3, 0.0], [0.0, 0.2]])
    y = np.array([0, 0])
    assert accuracy(y, z.argmax(axis=1)) == 0.5
    expected_ce = -np.mean(
        [
            np.log(np.exp(0.3) / (np.exp(0.3) + 1.0)),
            np.log(1.0 / (1.0 + np.exp(0.2))),
        ]
    )
    assert cross_entropy(z, y) == pytest.approx(expected_ce, rel=1e-12)
    base = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    cand = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    assert flip_rate(base, cand) == 0.5


def test_metric_shape_validation() -> None:
    with pytest.raises(ValueError):
        plurality_vote(np.zeros((3, 4)))  # needs a member axis
    with pytest.raises(ValueError):
        logit_average(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        accuracy(np.array([0, 1]), np.array([0]))
    with pytest.raises(ValueError):
        worst_group_accuracy(np.array([0, 1]), np.array([0, 1]), np.array([0]))

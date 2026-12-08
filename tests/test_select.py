"""Tests for :mod:`psv.select` (SPEC §6.5, §6.6, §9.4).

Hand-computed rankings and ties, the antithetic pair rule, M2 recalibration,
aggregation, the K sweep, the FMoW "Other" ignore rule and the pass-2 union.
"""

from __future__ import annotations

import numpy as np
import pytest

from psv import select
from psv.metrics import b_star, cross_entropy, plurality_vote, worst_group_accuracy


def test_rank_task_reward_ties_broken_by_ce() -> None:
    """Equal worst-group reward -> lower CE wins; exact ties -> row order."""
    y = np.array([0, 1, 0, 1])
    groups = np.array([0, 0, 1, 1])
    # Both candidates have worst-group accuracy 0.5 (one error in a group).
    a = np.array(
        [[2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    )  # preds 0,0,0,1
    b = np.array(
        [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
    )  # preds 0,1,1,1
    scores = select.score_candidates(np.stack([a, b]), y, groups)
    assert scores.task[0] == pytest.approx(0.5)
    assert scores.task[1] == pytest.approx(0.5)
    assert scores.ce[1] < scores.ce[0]
    assert list(select.rank_candidates(scores, reward="task")) == [1, 0]
    assert list(select.rank_candidates(scores, reward="ce")) == [1, 0]

    # Exact CE tie on two rows: the lower row index comes first.
    tied = select.RewardScores(task=np.array([0.5, 0.5, 0.5]), ce=np.array([1.0, 2.0, 1.0]))
    assert list(select.rank_candidates(tied, reward="task")) == [0, 2, 1]
    assert list(select.rank_candidates(tied, reward="ce")) == [0, 2, 1]


def test_rank_candidates_torch_input_matches_numpy() -> None:
    import torch

    rng = np.random.default_rng(0)
    z = rng.normal(size=(6, 9, 3))
    y = np.arange(9) % 3
    g = np.arange(9) % 4
    a = select.score_candidates(z, y, g)
    b = select.score_candidates(torch.as_tensor(z), y, g)
    np.testing.assert_array_equal(a.task, b.task)
    np.testing.assert_array_equal(a.ce, b.ce)


def test_k_sweep_prefix_is_nested_and_validated() -> None:
    rng = np.random.default_rng(1)
    m, n, c = 80, 24, 4
    z = rng.normal(size=(m, n, c))
    y = rng.integers(0, c, size=n)
    g = np.arange(n) % 4
    scores = select.score_candidates(z, y, g)

    assert select.K_SWEEP == (1, 5, 10, 25, 50)
    previous: list[int] = []
    for k in select.K_SWEEP:
        rows = list(select.top_k_rows(scores, k))
        assert rows[: len(previous)] == previous  # top-k is a prefix of top-k'
        previous = rows
    assert select.top_k_rows(scores, 1)[0] == select.rank_candidates(scores)[0]

    # A population smaller than K returns the whole population.
    small = select.RewardScores(task=np.array([0.1, 0.3]), ce=np.array([1.0, 0.5]))
    assert len(select.top_k_rows(small, 50)) == 2

    for bad in (0, -1, 51, 100):
        with pytest.raises(ValueError):
            select.top_k_rows(scores, bad)
    with pytest.raises(TypeError):
        select.top_k_rows(scores, 1.0)  # type: ignore[arg-type]


def test_aggregation_vote_logit_average_and_tie_rule() -> None:
    members = np.array(
        [
            [[2.0, 0.0], [0.0, 2.0]],
            [[0.0, 2.0], [0.0, 2.0]],
            [[1.0, 0.0], [0.0, 2.0]],
        ]
    )
    # Example 0 member preds: 0, 1, 0 -> vote 0; example 1: 1, 1, 1 -> vote 1.
    np.testing.assert_array_equal(select.aggregate_predictions(members, "vote"), [0, 1])
    np.testing.assert_array_equal(
        select.aggregate_predictions(members, "logit_avg"), [0, 1]
    )
    np.testing.assert_allclose(select.aggregate_logits(members), members.mean(axis=0))
    # K = 1 is the plain argmax.
    np.testing.assert_array_equal(
        select.aggregate_predictions(members[:1], "vote"), members[0].argmax(-1)
    )
    # Vote tie -> highest mean logit (not lowest index).
    tie = np.array([[[0.0, 3.0]], [[2.0, 0.0]]])  # preds 1 and 0
    np.testing.assert_array_equal(select.aggregate_predictions(tie, "vote"), [1])
    with pytest.raises(ValueError):
        select.aggregate_predictions(members, "median")


def test_m2_bias_is_per_candidate_and_applied_before_scoring() -> None:
    y = np.array([0, 1, 1])
    z = np.array(
        [
            [[0.0, 2.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],  # preds 1,1,2
            [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 2.0, 0.0]],  # preds 0,1,1
        ]
    )
    bias = select.recalibration_bias(z, y)
    assert bias.shape == (2, 3)
    np.testing.assert_allclose(bias[0], b_star(z[0], y))
    np.testing.assert_allclose(bias[1], b_star(z[1], y))
    assert not np.allclose(bias[0], bias[1])

    adjusted = select.recalibrate_logits(z, y)
    np.testing.assert_allclose(adjusted, z + bias[:, None, :])

    groups = np.array([0, 1, 2])
    scores_a = select.score_candidates(z, y, groups)
    scores_b = select.score_candidates(adjusted, y, groups)
    assert not np.array_equal(scores_a.ce, scores_b.ce)
    expected = select.top_k_rows(select.score_candidates(adjusted, y, groups), 1)
    np.testing.assert_array_equal(select.select_m2(z, y, groups, 1), expected)


def test_m2_recalibration_can_repair_the_task_reward() -> None:
    """A candidate at worst-group 0.5 reaches 1.0 only after its own b*."""
    y = np.array([0, 0, 1, 1])
    groups = np.array([0, 0, 1, 1])
    bad = np.array(
        [[3.0, 0.0], [3.0, 0.0], [0.8, 0.0], [0.0, 3.0]]
    )  # preds 0,0,0,1 -> one group-1 error
    good = np.array(
        [[3.0, 0.0], [3.0, 0.0], [0.0, 3.0], [0.0, 3.0]]
    )
    z = np.stack([good, bad])
    plain = select.score_candidates(z, y, groups)
    m2 = select.score_candidates(select.recalibrate_logits(z, y), y, groups)
    assert plain.task.tolist() == [1.0, 0.5]
    assert m2.task.tolist() == [1.0, 1.0]  # b* flips the lone group-1 error
    np.testing.assert_array_equal(
        select.select_m2(z, y, groups, 1),
        select.top_k_rows(m2, 1),
    )


def test_m2_zero_predicted_class_stays_finite() -> None:
    y = np.array([2, 0, 1, 2])
    z = np.tile(np.array([[5.0, 0.0, 0.0]]), (2, 4, 1))  # class 2 never predicted
    bias = select.recalibration_bias(z, y)
    assert np.all(np.isfinite(bias))
    assert bias[0, 2] > 0.0
    np.testing.assert_array_equal(bias[0], bias[1])


def test_member_specific_bias_at_test_time() -> None:
    y_sel = np.array([0, 1, 1])
    sel = np.array(
        [
            [[0.0, 2.0], [0.0, 2.0], [0.0, 2.0]],  # all class 1
            [[2.0, 0.0], [0.0, 2.0], [0.0, 2.0]],
        ]
    )
    test = np.zeros((2, 4, 2))
    out = select.apply_member_biases(test, sel, y_sel)
    bias = select.recalibration_bias(sel, y_sel)
    np.testing.assert_allclose(out, np.broadcast_to(bias[:, None, :], out.shape))
    assert not np.allclose(out[0], out[1])


def test_antithetic_pair_ranking_and_sign_choice() -> None:
    y = np.array([0, 1, 0, 1])
    groups = np.arange(4)  # single-example groups -> task reward is 0/1
    indices = np.array([0, 0, 1, 1])
    signs = np.array([1, -1, 1, -1])
    # Candidate (0,+): two errors but class counts match -> b* = 0.
    # Candidate (0,-): perfect -> reward 1, so pair 0 keeps sign -1.
    # Pair 1: both perfect -> zero gap, tie keeps +.
    plus0 = np.array([[3.0, 0.0], [0.0, 3.0], [0.0, 3.0], [3.0, 0.0]])
    minus0 = np.array([[3.0, 0.0], [0.0, 3.0], [3.0, 0.0], [0.0, 3.0]])
    perfect = minus0
    z = np.stack([plus0, minus0, perfect, perfect])
    bias = select.recalibration_bias(z, y)
    np.testing.assert_allclose(bias, 0.0, atol=1e-12)

    selected = select.antithetic_selection(z, y, groups, indices, signs, 1)
    assert selected.pair_ids == (0,)
    assert selected.signs == (-1,)
    assert selected.members == ((0, -1),)
    assert selected.gaps[0] == pytest.approx(1.0)
    assert select.score_candidates(z, y, groups).task.tolist() == [0.0, 1.0, 1.0, 1.0]

    both = select.antithetic_selection(z, y, groups, indices, signs, 5)
    assert both.pair_ids == (0, 1)
    assert both.signs == (-1, 1)
    assert len(both.members) == 2
    with pytest.raises(ValueError):
        select.antithetic_selection(z, y, groups, indices, signs, 0)
    with pytest.raises(ValueError):
        select.antithetic_selection(z[:3], y, groups, indices[:3], signs[:3], 1)


def test_fmow_other_region_is_ignored_by_the_reward() -> None:
    names = ("Africa", "Americas", "Asia", "Europe", "Oceania", "Other")
    assert select.default_ignore_groups("fmow", names) == (5,)
    assert select.default_ignore_groups("waterbirds", ("a", "b")) == ()

    n = 6
    y = np.zeros(n, dtype=int)
    groups = np.arange(n)  # one example per region; "Other" is id 5
    good = np.tile(np.array([[2.0, 0.0]]), (n, 1))
    good[5] = [0.0, 2.0]  # fails only "Other"
    bad = np.tile(np.array([[2.0, 0.0]]), (n, 1))
    bad[0] = [0.0, 2.0]  # fails only "Africa"
    scores = select.score_candidates(
        np.stack([good, bad]), y, groups, ignore_groups=(5,)
    )
    assert scores.task[0] == pytest.approx(1.0)
    assert scores.task[1] == pytest.approx(0.0)
    without = select.score_candidates(np.stack([good, bad]), y, groups)
    assert without.task[0] == pytest.approx(0.0)


def _toy_population(seed: int = 0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    n_pairs, n, c = 60, 16, 4
    indices = np.repeat(np.arange(n_pairs), 2)
    signs = np.tile(np.array([1, -1]), n_pairs)
    z = rng.normal(scale=1.5, size=(2 * n_pairs, n, c))
    y = (np.arange(n) * 3 + 1) % c
    groups = np.arange(n) % 4
    return z, y, groups, indices, signs


def test_union_covers_every_registered_rule() -> None:
    z, y, g, indices, signs = _toy_population()
    k = 5
    plain = select.score_candidates(z, y, g)
    adjusted = select.recalibrate_logits(z, y)
    m2 = select.score_candidates(adjusted, y, g)
    expected: set[tuple[int, int]] = set()
    for reward in ("task", "ce"):
        expected.update(
            select.rows_to_members(indices, signs, select.top_k_rows(plain, k, reward=reward))
        )
        expected.update(
            select.rows_to_members(indices, signs, select.top_k_rows(m2, k, reward=reward))
        )
        expected.update(
            select.antithetic_selection(z, y, g, indices, signs, k, reward=reward).members
        )
    got = select.union_members(z, y, g, indices, signs, k=k)
    assert isinstance(got, tuple)
    assert set(got) == expected
    assert len(got) == len(expected)  # deduplicated
    assert list(got) == sorted(got, key=lambda m: (m[0], 0 if m[1] == 1 else 1))
    assert all(sign in (1, -1) for _, sign in got)

    # Every plain top-K member is present in the union.
    for row in select.top_k_rows(plain, k, reward="task"):
        assert (int(indices[row]), int(signs[row])) in set(got)

    with pytest.raises(ValueError):
        select.union_members(z, y, g, indices, signs, k=51)

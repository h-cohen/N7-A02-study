"""Tests for :mod:`psv.linmodel` (SPEC §2.2, §9.7)."""

from __future__ import annotations

import numpy as np
import pytest

from psv.linmodel import (
    TwoLayerLinear,
    a_n_squared,
    analytic_meff,
    exact_logit_changes,
    prop1_best_of_n,
)


def test_analytic_meff_isotropic_equals_dimension() -> None:
    d = 7
    sigma2 = 3.5
    rng = np.random.default_rng(0)
    delta = rng.standard_normal(d)
    assert analytic_meff(sigma2 * np.eye(d), delta) == pytest.approx(d, rel=1e-12)


def test_analytic_meff_hand_computed() -> None:
    Sigma = np.diag([4.0, 1.0, 1.0])
    e0 = np.array([1.0, 0.0, 0.0])
    e1 = np.array([0.0, 1.0, 0.0])
    # delta=e0: tr=6, delta' Sigma delta=4, ||Sigma delta||^2=16 -> 1.5
    assert analytic_meff(Sigma, e0) == pytest.approx(1.5, rel=1e-12)
    # delta=e1: tr=6, 1, 1 -> 6
    assert analytic_meff(Sigma, e1) == pytest.approx(6.0, rel=1e-12)


def test_analytic_meff_validation() -> None:
    with pytest.raises(ValueError):
        analytic_meff(np.zeros((3, 3)), np.ones(2))
    with pytest.raises(ValueError):
        analytic_meff(np.array([[1.0, 2.0], [0.0, 1.0]]), np.ones(2))
    with pytest.raises(ValueError):
        analytic_meff(np.zeros((2, 2)), np.ones(2))  # ||Sigma delta|| == 0


def test_two_layer_linear_logits() -> None:
    rng = np.random.default_rng(0)
    B = rng.standard_normal((3, 5))
    v = rng.standard_normal(3)
    X = rng.standard_normal((7, 5))
    model = TwoLayerLinear(B=B, v=v)
    expected = (X @ B.T) @ v
    np.testing.assert_allclose(model.logits(X), expected, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(model.direction, B.T @ v, rtol=0.0, atol=1e-12)


def test_exact_logit_changes() -> None:
    rng = np.random.default_rng(1)
    p, d, n, N = 3, 4, 6, 5
    B0 = rng.standard_normal((p, d))
    v0 = rng.standard_normal(p)
    X = rng.standard_normal((n, d))
    E = rng.standard_normal((N, p, d))
    sigma = 0.25
    got = exact_logit_changes(B0, v0, X, E, sigma=sigma)
    expected = np.stack(
        [sigma * ((E[i].T @ v0) @ X.T) for i in range(N)]
    )
    assert got.shape == (N, n)
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-12)


def test_a_n_squared_monotone_and_asymptotic_scale() -> None:
    a1 = a_n_squared(1)
    a10 = a_n_squared(10)
    a100 = a_n_squared(100)
    assert a1 < 1e-3  # E[max of one standard normal] == 0
    assert 0.0 < a10 < a100
    assert 5.0 < a_n_squared(1000) < 14.0  # 2 ln 1000 ~ 13.8


def test_prop1_best_of_n_matches_prediction() -> None:
    """SPEC §9.7 / §2.6: sim/pred in [0.87, 1.37] wherever pred < 0.3."""
    for m_eff in (100, 1000):
        result = prop1_best_of_n(
            m_eff, N=1000, replications=150, pilot_replications=50, seed=0
        )
        assert result["pred"] == pytest.approx(a_n_squared(1000) / m_eff, rel=1e-12)
        assert result["pred"] < 0.3
        assert result["ratio"] == pytest.approx(
            result["sim_gain"] / result["pred"], rel=1e-12
        )
        assert 0.87 <= result["ratio"] <= 1.37, (m_eff, result["ratio"])
        assert result["tau_star"] > 0.0
        assert result["gain_samples"].shape == (150,)

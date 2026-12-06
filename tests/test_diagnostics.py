"""Tests for :mod:`psv.diagnostics` (SPEC §4, §7, §9.7, Amendment A1).

The m_eff^c test follows SPEC Amendment A1 (2026-12-05): the §4 estimator on
exact linear logit changes from the fixed-head two-layer model with an
isotropic input second moment is checked against the finite-N closed form
``E[m̂] ≈ m/(1+m/N)`` and its inverse correction ``m̃ = 1/(1/m̂ − 1/N)``,
rather than against a strict 10% recovery of the analytic ``m_eff = d``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from psv.diagnostics import (
    center_gradient,
    decompose,
    linear_cka,
    linearization_agreement,
    mean_cosine_distance,
    meff_c,
    meff_c_bootstrap,
    meff_c_corrected,
    meff_unc,
    prior_energy_fraction,
    selection_noise_null,
)


# --------------------------------------------------------------------------- #
# helpers for the linear-model check
# --------------------------------------------------------------------------- #
def _isotropic_inputs(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """``(n, d)`` frame with ``X^T X = n I`` and zero column means (Σ = I)."""
    z = rng.standard_normal((n, d))
    z -= z.mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(z)
    # QR of centred columns keeps them centred: 1^T q = (1^T z) R^{-1} = 0
    assert np.allclose(q.sum(axis=0), 0.0, atol=1e-8)
    assert np.allclose(q.T @ q, np.eye(d), atol=1e-10)
    return np.sqrt(n) * q


def _binary_head_changes(
    d: int, n: int, N: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Exact ``Δz`` for the fixed-head two-layer model, shape ``(N, n, 2)``.

    ``f(x) = vᵀBx`` with ``‖v‖ = 1``; ``B -> B + σE``, ``E`` iid ``N(0, 1)``,
    so ``Δf_i(x) = σ(E_iᵀv)ᵀx``.  The binary head has logits ``[0, f]``; at θ₀
    ``f = 0`` so the CE gradient is ``g = (p - 1, p - y)`` with ``p = 1/2``.
    The first logit block is identically zero, the second is the centred
    logit change (``x`` has zero mean).
    """
    rng = np.random.default_rng(seed)
    x = _isotropic_inputs(n, d, rng)
    u = rng.standard_normal((N, d))  # u_i = E_iᵀv ~ N(0, I_d)
    delta_f = u @ x.T  # (N, n)
    r = np.zeros((N, n, 2))
    r[:, :, 1] = delta_f
    y = (rng.standard_normal(n) > 0).astype(np.float64)
    g = np.stack([-0.5 * np.ones(n), 0.5 - y], axis=1)
    return r, g


# --------------------------------------------------------------------------- #
# decomposition
# --------------------------------------------------------------------------- #
def test_center_gradient() -> None:
    g = np.array([[1.0, 2.0], [3.0, 2.0], [5.0, 2.0]])
    centered = center_gradient(g)
    np.testing.assert_allclose(centered.mean(axis=0), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(centered, g - g.mean(axis=0, keepdims=True))


def test_prior_energy_fraction_hand_computed() -> None:
    delta_z = np.array([[[1.0], [3.0]]])  # N=1, n=2, C=1
    # p = 2; n*|p|^2 = 2*4 = 8; ||dz||_F^2 = 1 + 9 = 10
    assert prior_energy_fraction(delta_z) == pytest.approx(0.8, rel=1e-12)


def test_prior_energy_fraction_extremes() -> None:
    # same logit change for every example -> all energy is prior
    prior_only = np.broadcast_to(np.array([[[0.5, -0.5]]]), (3, 4, 2))
    assert prior_energy_fraction(prior_only) == pytest.approx(1.0, rel=1e-12)

    r_only = np.zeros((2, 2, 1))
    r_only[0, :, 0] = [1.0, -1.0]
    r_only[1, :, 0] = [2.0, -2.0]
    assert prior_energy_fraction(r_only) == pytest.approx(0.0, abs=1e-12)


def test_decompose_reconstructs_and_returns_fraction() -> None:
    rng = np.random.default_rng(0)
    delta_z = rng.standard_normal((4, 6, 3))
    p, r, fraction = decompose(delta_z)
    assert p.shape == (4, 3) and r.shape == delta_z.shape
    np.testing.assert_allclose(p, delta_z.mean(axis=1), atol=1e-12)
    np.testing.assert_allclose(p[:, None, :] + r, delta_z, atol=1e-12)
    assert fraction == pytest.approx(prior_energy_fraction(delta_z), rel=1e-12)
    assert 0.0 <= fraction <= 1.0


# --------------------------------------------------------------------------- #
# m_eff^c
# --------------------------------------------------------------------------- #
def test_meff_c_identity_matrix_is_exact() -> None:
    """A = I_N: the §4 formula reduces to N exactly."""
    N = 4
    r = np.eye(N)[:, :, None]
    g = np.arange(1.0, N + 1.0)[:, None]
    assert meff_c(r, g) == pytest.approx(N, rel=1e-12)


def test_meff_c_scale_invariant_in_g() -> None:
    rng = np.random.default_rng(2)
    r = rng.standard_normal((30, 12, 3))
    g = rng.standard_normal((12, 3))
    base = meff_c(r, g)
    assert meff_c(r, 7.0 * g) == pytest.approx(base, rel=1e-10)


_A1_SEEDS = (0, 1, 2, 3, 4)


def _closed_form_meff(m_eff: int, n_candidates: int) -> float:
    """Finite-N expectation of the §4 statistic (Amendment A1)."""
    return m_eff / (1.0 + m_eff / n_candidates)


def test_meff_c_a1_criteria() -> None:
    """SPEC Amendment A1(iii) criteria (a), (b), (c), reported for 5 seeds.

    (a) raw m̂ within 10% of ``m/(1+m/N)`` for m ∈ {100, 1000}, N ∈ {512, 1000};
    (b) corrected m̃ within 10% of analytic m, same settings;
    (c) raw m̂ within 10% of analytic m for m = 100, N = 1000.

    ``m̂`` is an expectation over candidate frames, so each setting is compared
    through its mean over ``_A1_SEEDS`` independent frames; A1 states the
    criterion on that mean, and only the mean is asserted here.  The per-seed
    ratios and the worst per-seed deviation are printed for transparency (not
    asserted), so an unstable seed would be visible in the output.  The exact
    analytic value is ``m_eff = d = m`` for isotropic Σ.
    """
    settings = [
        (m, 512 if m == 100 else 1024, N) for m in (100, 1000) for N in (512, 1000)
    ]
    measured: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, float]] = {}
    for m, n, N in settings:
        raws, corrected = [], []
        for seed in _A1_SEEDS:
            changes, g = _binary_head_changes(m, n, N=N, seed=seed)
            raw = meff_c(changes, g)
            out = meff_c_corrected(raw, N)
            raws.append(raw)
            corrected.append(out["m_corrected"])
        raws_arr = np.asarray(raws, dtype=np.float64)
        corr_arr = np.asarray(corrected, dtype=np.float64)
        closed = _closed_form_meff(m, N)
        measured[(m, N)] = (raws_arr, corr_arr, closed)
        sat = int(np.sum(~np.isfinite(corr_arr)))
        print(
            f"A1 m={m} N={N} seeds={_A1_SEEDS} closed={closed:.1f} "
            f"raw={np.round(raws_arr, 1)} raw/closed={np.round(raws_arr / closed, 3)} "
            f"corrected={np.round(corr_arr, 1)} corrected/m={np.round(corr_arr / m, 3)} "
            f"saturated={sat}",
            flush=True,
        )

    # (a) raw m̂ within 10% of the closed form (mean over seeds).
    for m, _, N in settings:
        raws, _, closed = measured[(m, N)]
        ratio = float(np.mean(raws) / closed)
        dev = float(np.max(np.abs(raws / closed - 1.0)))
        print(f"A1(a) m={m} N={N}: mean raw/closed={ratio:.4f} max per-seed dev={dev:.4f}")
        assert abs(ratio - 1.0) <= 0.10, (m, N, ratio, raws)

    # (b) corrected m̃ within 10% of analytic m (mean over seeds).
    for m, _, N in settings:
        _, corrected, _ = measured[(m, N)]
        assert np.all(np.isfinite(corrected)), (m, N, corrected)
        ratio = float(np.mean(corrected) / m)
        dev = float(np.max(np.abs(corrected / m - 1.0)))
        print(f"A1(b) m={m} N={N}: mean corrected/m={ratio:.4f} max per-seed dev={dev:.4f}")
        assert abs(ratio - 1.0) <= 0.10, (m, N, ratio, corrected)

    # (c) raw m̂ within 10% of analytic m for m = 100 at N = 1000.
    raws, _, _ = measured[(100, 1000)]
    ratio = float(np.mean(raws) / 100.0)
    print(f"A1(c) m=100 N=1000: mean raw/m={ratio:.4f} raw={np.round(raws, 1)}")
    assert abs(ratio - 1.0) <= 0.10, (ratio, raws)


def test_meff_c_corrected_inverts_finite_n_bias() -> None:
    m, N = 100, 1000
    m_hat = m / (1.0 + m / N)  # exactly on the closed form
    out = meff_c_corrected(m_hat, N)
    assert out["saturated"] is False
    assert out["m_corrected"] == pytest.approx(m, rel=1e-10)
    # uncorrected value is below the truth by the predicted amount
    assert m_hat == pytest.approx(out["m_corrected"] / (1.0 + out["m_corrected"] / N), rel=1e-10)


def test_meff_c_corrected_saturated_flag() -> None:
    """m̂ >= N or 1/m̂ − 1/N <= 0 -> saturated, nan, lower bound ≈ N (A1)."""
    for m_hat, N in ((1000.0, 512), (512.0, 512), (600.0, 512)):
        out = meff_c_corrected(m_hat, N)
        assert out["saturated"] is True, (m_hat, N)
        assert np.isnan(out["m_corrected"])
        assert out["lower_bound"] == float(N)
    # just below saturation the correction is finite and large
    out = meff_c_corrected(480.0, 512)
    assert out["saturated"] is False
    assert out["m_corrected"] == pytest.approx(480.0 * 512 / (512 - 480), rel=1e-12)


def test_meff_c_corrected_validation() -> None:
    with pytest.raises(ValueError):
        meff_c_corrected(10.0, 0)
    with pytest.raises(ValueError):
        meff_c_corrected(0.0, 100)
    with pytest.raises(ValueError):
        meff_c_corrected(float("nan"), 100)


def test_meff_c_exact_for_isotropic_candidate_frame() -> None:
    """The §4 formula is exact when the candidate directions are a frame with
    ``U^T U = N I`` (i.e. the candidate second moment is exactly isotropic)."""
    d, n, N = 100, 512, 1000
    rng = np.random.default_rng(0)
    x = _isotropic_inputs(n, d, rng)
    q, _ = np.linalg.qr(rng.standard_normal((N, d)))
    u = np.sqrt(N) * q  # U^T U = N I
    changes = np.zeros((N, n, 2))
    changes[:, :, 1] = u @ x.T
    y = (rng.standard_normal(n) > 0).astype(np.float64)
    g = np.stack([-0.5 * np.ones(n), 0.5 - y], axis=1)
    assert meff_c(changes, g) == pytest.approx(d, rel=0.01)


def test_meff_c_large_candidate_count_recovers_analytic() -> None:
    """Diagnostic for the N=1000 failure above: the §4 statistic is a
    participation ratio of the candidate Gram matrix, so it approaches
    m_eff = d only once the candidate count is much larger than d."""
    d, n, N = 1000, 1024, 20_000
    rng = np.random.default_rng(0)
    x = _isotropic_inputs(n, d, rng)
    u = rng.standard_normal((N, d))
    changes = (u @ x.T)[:, :, None]
    y = (rng.standard_normal(n) > 0).astype(np.float64)
    g = (0.5 - y)[:, None]
    ratio = meff_c(changes, g) / d
    assert 0.9 <= ratio <= 1.1, (d, ratio)


def test_meff_unc_uses_uncentered_inputs() -> None:
    delta_z = np.tile(np.array([[[0.3]]]), (5, 7, 1))  # pure prior, rank-1 A
    g = np.ones((7, 1))
    # A = 0.3 * 1_5 1_7^T is rank one, so the participation-ratio statistic is 1
    assert meff_unc(delta_z, g) == pytest.approx(1.0, rel=1e-12)


def test_meff_c_bootstrap() -> None:
    rng = np.random.default_rng(3)
    r = rng.standard_normal((40, 16, 2))
    g = rng.standard_normal((16, 2))
    out = meff_c_bootstrap(r, g, n_resamples=5, seed=0)
    # A1(iv): point estimate uses all N candidates, not a resample median
    assert out["point"] == pytest.approx(meff_c(r, g), rel=1e-12)
    expected_corr = meff_c_corrected(out["point"], r.shape[0])
    assert out["saturated"] is expected_corr["saturated"]
    assert out["point_corrected"] == pytest.approx(
        expected_corr["m_corrected"], rel=1e-12, nan_ok=True
    )
    assert out["values"].shape == (5,)
    assert np.all(np.isfinite(out["values"]))
    assert out["median"] == pytest.approx(float(np.median(out["values"])), rel=1e-12)
    assert min(out["values"]) <= out["median"] <= max(out["values"])
    # corrected bootstrap reported alongside the raw one
    assert out["values_corrected"].shape == (5,)
    assert out["n_unique_mean"] <= r.shape[0]
    finite = out["values_corrected"][np.isfinite(out["values_corrected"])]
    if finite.size:
        assert np.all(finite > 0.0)
        assert out["median_corrected"] == pytest.approx(float(np.median(finite)), rel=1e-12)
        # correction raises each resample estimate above its raw counterpart
        assert np.all(finite > out["values"][np.isfinite(out["values_corrected"])])

    out_again = meff_c_bootstrap(r, g, n_resamples=5, seed=0)
    np.testing.assert_array_equal(out["values"], out_again["values"])
    np.testing.assert_array_equal(
        out["values_corrected"], out_again["values_corrected"]
    )
    out_other = meff_c_bootstrap(r, g, n_resamples=5, seed=1)
    assert not np.array_equal(out["values"], out_other["values"])

    with pytest.raises(ValueError):
        meff_c_bootstrap(r, g, n_resamples=0)


def test_meff_c_validation() -> None:
    with pytest.raises(ValueError):
        meff_c(np.zeros((3, 4)), np.zeros((4, 1)))  # r must be 3-D
    with pytest.raises(ValueError):
        meff_c(np.zeros((3, 4, 2)), np.zeros((4, 1)))  # g shape
    with pytest.raises(ValueError):
        meff_c(np.zeros((3, 4, 1)), np.zeros((4, 1)))  # zero matrix


# --------------------------------------------------------------------------- #
# selection-noise null (§2.5, §7.3)
# --------------------------------------------------------------------------- #
def _rewards(seed: int, N: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal(N) * 0.5
    sel = signal[:, None] + rng.standard_normal((N, m))
    val = signal[:, None] + rng.standard_normal((N, m))
    return sel, val


def test_selection_noise_null_strong_signal() -> None:
    sel, val = _rewards(0, N=500, m=200)
    out = selection_noise_null(sel, val_rewards=val, k=5, seed=0)
    assert out["sigma_n2"] == pytest.approx(
        float(np.mean(np.var(sel, axis=0)) / sel.shape[1]), rel=1e-12
    )
    assert out["lambda2"] > 0.9
    assert out["heldout_lift"] > 0.0
    # Prop. 4: the held-out / observed ratio tracks lambda^2
    assert abs(out["heldout_over_observed"] - out["lambda2"]) < 0.1


def test_selection_noise_null_pure_noise() -> None:
    rng = np.random.default_rng(5)
    sel = rng.standard_normal((500, 200))
    val = rng.standard_normal((500, 200))
    out = selection_noise_null(sel, val_rewards=val, k=5, seed=0)
    assert out["lambda2"] < 0.1
    # the observed lift is selection noise and does not transfer to val
    assert out["observed_lift"] > 0.0
    assert out["heldout_over_observed"] < 0.1


def test_selection_noise_null_validation() -> None:
    with pytest.raises(ValueError):
        selection_noise_null(np.zeros((1, 5)))
    with pytest.raises(ValueError):
        selection_noise_null(np.zeros((5, 1)))
    with pytest.raises(ValueError):
        selection_noise_null(np.zeros((5, 5)), k=0)
    with pytest.raises(ValueError):
        selection_noise_null(np.zeros((5, 5)), val_rewards=np.zeros((4, 3)))


# --------------------------------------------------------------------------- #
# jvp linearization agreement (§7.2)
# --------------------------------------------------------------------------- #
def _tiny_mlp_params() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {
        "W1": torch.randn(8, 3, dtype=torch.float64),
        "b1": torch.randn(8, dtype=torch.float64),
        "W2": torch.randn(2, 8, dtype=torch.float64),
        "b2": torch.randn(2, dtype=torch.float64),
    }


def _tiny_mlp(params: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    hidden = torch.tanh(x @ params["W1"].T + params["b1"])
    return hidden @ params["W2"].T + params["b2"]


def test_linearization_agreement_on_tiny_mlp() -> None:
    params = _tiny_mlp_params()
    x = torch.randn(16, 3, dtype=torch.float64)
    direction = {name: torch.randn_like(value) * 1e-5 for name, value in params.items()}
    out = linearization_agreement(_tiny_mlp, params, direction, x)
    assert out["agreement"] == 1.0
    assert out["mean_cosine"] > 0.9999


def test_linearization_agreement_requires_class_logits() -> None:
    params = _tiny_mlp_params()
    x = torch.randn(16, 3, dtype=torch.float64)
    direction = {name: torch.zeros_like(value) for name, value in params.items()}

    def scalar_fn(p: dict[str, torch.Tensor], xx: torch.Tensor) -> torch.Tensor:
        return _tiny_mlp(p, xx).sum(dim=-1, keepdim=True)

    with pytest.raises(ValueError):
        linearization_agreement(scalar_fn, params, direction, x)


# --------------------------------------------------------------------------- #
# feature drift helpers
# --------------------------------------------------------------------------- #
def test_linear_cka() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((40, 6))
    y = x @ rng.standard_normal((6, 3)) + 0.1 * rng.standard_normal((40, 3))
    assert linear_cka(x, x) == pytest.approx(1.0, rel=1e-12)
    assert linear_cka(x, 3.0 * x) == pytest.approx(1.0, rel=1e-12)
    independent = rng.standard_normal((40, 3))
    assert linear_cka(x, independent) < 0.3
    with pytest.raises(ValueError):
        linear_cka(x, independent[:30])


def test_mean_cosine_distance() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((10, 4))
    assert mean_cosine_distance(x, x) == pytest.approx(0.0, abs=1e-12)
    # orthogonal rows: cosine distance is 1
    assert mean_cosine_distance(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        mean_cosine_distance(x, x[:, :3])

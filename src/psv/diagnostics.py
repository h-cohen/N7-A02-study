"""Diagnostics for every PSV run (SPEC.md §4, §7).

Contents
--------
* prior/input-dependent decomposition and prior-energy fraction;
* the ``m_eff^c`` estimator, exactly as SPEC §4 defines it;
* the finite-N correction ``m̃ = 1/(1/m̂ − 1/N)`` (SPEC Amendment A1);
* a bootstrap summary (raw and corrected) over candidate resamples;
* the selection-noise null (``σ_n²``, split-half ``σ_s²``, ``λ²``);
* ``torch.func.jvp`` linearization agreement (thin, callable-based);
* linear CKA and mean cosine distance for feature drift.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from psv.linmodel import analytic_meff  # re-exported for §4 reporting

__all__ = [
    "analytic_meff",
    "center_gradient",
    "decompose",
    "prior_energy_fraction",
    "meff_c",
    "meff_c_corrected",
    "meff_c_bootstrap",
    "meff_unc",
    "selection_noise_null",
    "linearization_agreement",
    "linear_cka",
    "mean_cosine_distance",
]


def center_gradient(g: np.ndarray) -> np.ndarray:
    """Centre the CE gradient over examples, per logit coordinate (SPEC §4)."""
    g = np.asarray(g, dtype=np.float64)
    if g.ndim != 2:
        raise ValueError(f"g must be (n, C), got {g.shape}")
    return g - g.mean(axis=0, keepdims=True)


def prior_energy_fraction(delta_z: np.ndarray) -> float:
    """``n·Σ_i‖p_i‖² / Σ_i‖Δz_i‖_F²`` (SPEC §4)."""
    delta_z = np.asarray(delta_z, dtype=np.float64)
    _check_delta_z(delta_z)
    n = delta_z.shape[1]
    p = delta_z.mean(axis=1)  # (N, C)
    denom = float(np.sum(delta_z * delta_z))
    if denom <= 0.0:
        raise ValueError("Δz is identically zero")
    return float(n * np.sum(p * p) / denom)


def _check_delta_z(delta_z: np.ndarray) -> None:
    if delta_z.ndim != 3:
        raise ValueError(f"Δz must be (N, n, C), got {delta_z.shape}")
    if delta_z.shape[0] < 1 or delta_z.shape[1] < 1:
        raise ValueError(f"need at least one candidate and example, got {delta_z.shape}")


def decompose(delta_z: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Split ``Δz_i(x) = p_i + r_i(x)`` and return the prior-energy fraction."""
    delta_z = np.asarray(delta_z, dtype=np.float64)
    _check_delta_z(delta_z)
    p = delta_z.mean(axis=1)  # (N, C)
    r = delta_z - p[:, None, :]  # (N, n, C)
    return p, r, prior_energy_fraction(delta_z)


def meff_c(r: np.ndarray, g: np.ndarray, sigma: float = 1.0) -> float:
    """``m_eff^c = ‖A‖_F²·‖Ag‖² / ‖Aᵀ(Ag)‖²`` with ``A_i = vec(r_i)/σ``.

    ``r`` is ``(N, n, C)`` (centred logit changes) and ``g`` is the CE gradient
    ``(n, C)`` at θ₀, centred over examples per logit coordinate.  ``A`` is
    ``N × (n·C)``.  No scale normalisation beyond ``1/σ`` is applied.
    """
    r = np.asarray(r, dtype=np.float64)
    if r.ndim != 3:
        raise ValueError(f"r must be (N, n, C), got {r.shape}")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    n_candidates, n_examples, n_classes = r.shape
    g = np.asarray(g, dtype=np.float64)
    if g.shape != (n_examples, n_classes):
        raise ValueError(f"g must be {(n_examples, n_classes)}, got {g.shape}")

    A = r.reshape(n_candidates, n_examples * n_classes) / sigma
    gv = center_gradient(g).reshape(-1)

    a_fro2 = float(np.sum(A * A))
    Ag = A @ gv
    AAg = A.T @ Ag
    denom = float(np.sum(AAg * AAg))
    if denom <= 0.0:
        raise ValueError("‖Aᵀ(Ag)‖² is zero; estimator undefined")
    return float(a_fro2 * np.sum(Ag * Ag) / denom)


def meff_c_corrected(m_hat: float, n_candidates: int) -> dict[str, Any]:
    """Finite-N bias correction of the §4 estimator (SPEC Amendment A1).

    The §4 statistic is a g-weighted participation ratio of the N-candidate
    Gram spectrum, so ``E[m̂] ≈ m/(1 + m/N)``.  Inverting that bias gives

        ``m̃ = 1 / (1/m̂ − 1/N)``.

    The correction is valid only while ``m̂ < N``.  When ``m̂ >= N`` or the
    denominator ``1/m̂ − 1/N`` is non-positive the estimate is *saturated*: the
    candidates can only certify a lower bound near ``N``, and
    ``m_corrected`` is ``nan`` with ``saturated=True`` (A1(iii): report as
    "saturated: lower bound ≈N").  Point estimates use all N candidates; the
    bootstrap is for uncertainty only (A1(iv)).
    """
    m_hat = float(m_hat)
    N = int(n_candidates)
    if N < 1:
        raise ValueError("n_candidates must be >= 1")
    if not np.isfinite(m_hat) or m_hat <= 0.0:
        raise ValueError("m_hat must be finite and positive")

    denom = 1.0 / m_hat - 1.0 / N
    saturated = bool(m_hat >= N or denom <= 0.0)
    out: dict[str, Any] = {
        "m_hat": m_hat,
        "n_candidates": N,
        "saturated": saturated,
    }
    if saturated:
        out["m_corrected"] = float("nan")
        out["lower_bound"] = float(N)
    else:
        out["m_corrected"] = float(1.0 / denom)
        out["lower_bound"] = float("nan")
    return out


def meff_c_bootstrap(
    r: np.ndarray,
    g: np.ndarray,
    sigma: float = 1.0,
    *,
    n_resamples: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Raw and A1-corrected ``m_eff^c`` with a candidate bootstrap.

    The point estimate is computed from all ``N`` candidates (A1(iv)).  The
    bootstrap resamples are used only for uncertainty; the corrected bootstrap
    values use the number of *distinct* candidates in each resample, because a
    non-parametric resample duplicates candidates (A1 diagnosis) and would
    otherwise re-introduce the finite-N bias into the spread.  Returns::

        point, point_corrected, saturated, lower_bound,
        median, values,                      # raw bootstrap
        median_corrected, values_corrected,  # corrected bootstrap (nan where
        n_unique_mean                        # a resample saturates)
    """
    r = np.asarray(r, dtype=np.float64)
    if r.ndim != 3:
        raise ValueError(f"r must be (N, n, C), got {r.shape}")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    N = r.shape[0]

    point = meff_c(r, g, sigma)
    point_corr = meff_c_corrected(point, N)

    rng = np.random.default_rng(seed)
    values = np.empty(n_resamples, dtype=np.float64)
    values_corrected = np.empty(n_resamples, dtype=np.float64)
    n_unique = np.empty(n_resamples, dtype=np.int64)
    for i in range(n_resamples):
        idx = rng.integers(0, N, size=N)
        raw = meff_c(r[idx], g, sigma)
        values[i] = raw
        n_unique[i] = int(np.unique(idx).size)
        values_corrected[i] = meff_c_corrected(raw, int(n_unique[i]))["m_corrected"]

    corrected_finite = values_corrected[np.isfinite(values_corrected)]
    return {
        "point": point,
        "point_corrected": point_corr["m_corrected"],
        "saturated": point_corr["saturated"],
        "lower_bound": point_corr["lower_bound"],
        "median": float(np.median(values)),
        "values": values,
        "median_corrected": (
            float(np.median(corrected_finite)) if corrected_finite.size else float("nan")
        ),
        "values_corrected": values_corrected,
        "n_unique_mean": float(np.mean(n_unique)),
    }


def meff_unc(delta_z: np.ndarray, g: np.ndarray, sigma: float = 1.0) -> float:
    """Uncentred ``m_eff``: same formula on ``Δz`` and the raw gradient."""
    delta_z = np.asarray(delta_z, dtype=np.float64)
    _check_delta_z(delta_z)
    g = np.asarray(g, dtype=np.float64)
    if g.shape != delta_z.shape[1:]:
        raise ValueError(f"g must be {delta_z.shape[1:]}, got {g.shape}")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    N, n, C = delta_z.shape
    A = delta_z.reshape(N, n * C) / sigma
    gv = g.reshape(-1)
    a_fro2 = float(np.sum(A * A))
    Ag = A @ gv
    denom = float(np.sum((A.T @ Ag) ** 2))
    if denom <= 0.0:
        raise ValueError("‖Aᵀ(Ag)‖² is zero; estimator undefined")
    return float(a_fro2 * np.sum(Ag * Ag) / denom)


def selection_noise_null(
    sel_rewards: np.ndarray,
    *,
    val_rewards: np.ndarray | None = None,
    base_sel: float = 0.0,
    base_val: float = 0.0,
    k: int = 1,
    seed: int = 0,
) -> dict[str, float]:
    """Selection-noise null of SPEC §2.5/§7.3.

    ``sel_rewards`` is ``(N, m_sel)``: candidate × example rewards on ``sel``.
    ``σ_n²`` is the mean per-example reward variance across candidates divided
    by ``m_sel``.  ``σ_s²`` is the split-half reliability of the candidate
    scores, Spearman-Brown corrected, times the total score variance.  ``λ² =
    σ_s²/(σ_s²+σ_n²)``.  When ``val_rewards`` is given, the held-out lift of
    the top-``k`` candidates and its ratio to the observed lift are reported.
    """
    sel = np.asarray(sel_rewards, dtype=np.float64)
    if sel.ndim != 2:
        raise ValueError(f"sel_rewards must be (N, m_sel), got {sel.shape}")
    N, m_sel = sel.shape
    if N < 2 or m_sel < 2:
        raise ValueError("need at least 2 candidates and 2 selection examples")
    if not 1 <= k <= N:
        raise ValueError(f"k must be in [1, {N}]")

    sigma_n2 = float(np.mean(np.var(sel, axis=0)) / m_sel)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(m_sel)
    half = m_sel // 2
    idx_a, idx_b = perm[:half], perm[half : 2 * half]
    score_full = sel.mean(axis=1)
    score_a = sel[:, idx_a].mean(axis=1)
    score_b = sel[:, idx_b].mean(axis=1)
    sa, sb = score_a.std(), score_b.std()
    r = float(np.corrcoef(score_a, score_b)[0, 1]) if sa > 0 and sb > 0 else 0.0
    rho_sb = 2.0 * r / (1.0 + r) if 1.0 + r > 0 else 0.0
    rho_sb = min(max(rho_sb, 0.0), 1.0)
    sigma_s2 = float(rho_sb * np.var(score_full))
    denom = sigma_s2 + sigma_n2
    lambda2 = float(sigma_s2 / denom) if denom > 0 else 0.0

    top = np.argsort(-score_full, kind="stable")[:k]
    observed_lift = float(score_full[top].mean() - base_sel)
    out: dict[str, float] = {
        "sigma_n2": sigma_n2,
        "sigma_s2": sigma_s2,
        "lambda2": lambda2,
        "split_half_r": r,
        "observed_lift": observed_lift,
    }

    if val_rewards is not None:
        val = np.asarray(val_rewards, dtype=np.float64)
        if val.ndim != 2 or val.shape[0] != N:
            raise ValueError(f"val_rewards must be ({N}, m_val), got {val.shape}")
        score_val = val.mean(axis=1)
        heldout_lift = float(score_val[top].mean() - base_val)
        out["heldout_lift"] = heldout_lift
        out["heldout_over_observed"] = (
            heldout_lift / observed_lift if observed_lift != 0.0 else float("nan")
        )
    return out


def _tree_add(a: Any, b: Any) -> Any:
    """Add two matching pytrees of tensors."""
    import torch

    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.shape != b.shape:
            raise ValueError("direction tensor shape mismatch")
        return a + b
    if isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise ValueError("direction dict keys mismatch")
        return {key: _tree_add(a[key], b[key]) for key in a}
    if isinstance(a, (list, tuple)):
        if not isinstance(b, (list, tuple)) or len(a) != len(b):
            raise ValueError("direction sequence mismatch")
        return type(a)(_tree_add(x, y) for x, y in zip(a, b))
    raise TypeError(f"unsupported pytree leaf type {type(a).__name__}")


def linearization_agreement(
    fn: Callable[[Any, Any], Any],
    params: Any,
    direction: Any,
    x: Any,
) -> dict[str, float]:
    """Argmax agreement between exact and ``torch.func.jvp`` logit changes.

    ``fn(params, x) -> (n, C)`` logits.  Returns the fraction of examples whose
    argmax agrees and the mean per-example cosine between exact and linearized
    ``Δz`` (SPEC §7.2).
    """
    import torch

    def model(p: Any) -> Any:
        return fn(p, x)

    with torch.no_grad():
        z0 = fn(params, x)
        z1 = fn(_tree_add(params, direction), x)
    exact = z1 - z0
    if exact.ndim != 2 or exact.shape[1] < 2:
        raise ValueError(f"fn must return (n, C>=2) logits, got {tuple(exact.shape)}")
    _, linear = torch.func.jvp(model, (params,), (direction,))
    if linear.shape != exact.shape:
        raise ValueError(f"jvp shape {tuple(linear.shape)} != exact {tuple(exact.shape)}")

    agreement = float((linear.argmax(dim=-1) == exact.argmax(dim=-1)).double().mean())
    num = (linear * exact).sum(dim=-1)
    den = linear.norm(dim=-1) * exact.norm(dim=-1)
    cos = torch.where(den > 0, num / den, torch.zeros_like(num))
    return {"agreement": agreement, "mean_cosine": float(cos.mean())}


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA between feature matrices ``X`` ``(n, dx)`` and ``Y`` ``(n, dy)``."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError(f"expected 2-D features, got {X.shape} and {Y.shape}")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"sample count mismatch: {X.shape[0]} vs {Y.shape[0]}")
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = float(np.sum((Xc.T @ Yc) ** 2))
    hsic_xx = float(np.sum((Xc.T @ Xc) ** 2))
    hsic_yy = float(np.sum((Yc.T @ Yc) ** 2))
    denom = np.sqrt(hsic_xx * hsic_yy)
    if denom <= 0.0:
        raise ValueError("CKA undefined for a constant feature matrix")
    return float(hsic_xy / denom)


def mean_cosine_distance(base: np.ndarray, other: np.ndarray) -> float:
    """Mean cosine distance between corresponding rows of two feature matrices."""
    base = np.asarray(base, dtype=np.float64)
    other = np.asarray(other, dtype=np.float64)
    if base.shape != other.shape or base.ndim != 2:
        raise ValueError(f"expected matching 2-D arrays, got {base.shape} and {other.shape}")
    num = np.sum(base * other, axis=1)
    den = np.linalg.norm(base, axis=1) * np.linalg.norm(other, axis=1)
    if np.any(den == 0):
        raise ValueError("zero-norm feature row")
    return float(np.mean(1.0 - num / den))

"""Two-layer linear model of SPEC.md §2 and the Prop. 1 best-of-N Monte Carlo.

The model is ``f(x) = vᵀ B x`` with ``B`` a ``(p, d)`` matrix and ``v`` a
``p``-vector.  A fixed head ``v₀`` and an iid Gaussian backbone perturbation
``B₀ + σE`` induce a random linear correction ``τ gᵀx`` with ``g ~ N(0, I_d)``
(Lemma 0), which is the object used in the Prop. 1 simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class TwoLayerLinear:
    """``f(x) = vᵀ B x`` with ``B`` of shape ``(p, d)`` and ``v`` of shape ``(p,)``."""

    B: np.ndarray
    v: np.ndarray

    def __post_init__(self) -> None:
        B = np.asarray(self.B, dtype=np.float64)
        v = np.asarray(self.v, dtype=np.float64)
        if B.ndim != 2:
            raise ValueError(f"B must be 2-D, got {B.shape}")
        if v.shape != (B.shape[0],):
            raise ValueError(f"v must have shape ({B.shape[0]},), got {v.shape}")
        object.__setattr__(self, "B", B)
        object.__setattr__(self, "v", v)

    def logits(self, X: np.ndarray) -> np.ndarray:
        """Per-example scalar logits ``f(x)`` for inputs ``X`` of shape ``(n, d)``."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.B.shape[1]:
            raise ValueError(f"X must be (n, {self.B.shape[1]}), got {X.shape}")
        return (X @ self.B.T) @ self.v

    @property
    def direction(self) -> np.ndarray:
        """Effective input-space direction ``B₀ᵀv₀`` (``d``-vector)."""
        return self.B.T @ self.v


def analytic_meff(Sigma: np.ndarray, delta: np.ndarray) -> float:
    """Task effective dimension ``tr(Σ)·δᵀΣδ / ‖Σδ‖²`` (Prop. 1, SPEC §2.2)."""
    Sigma = np.asarray(Sigma, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    if Sigma.ndim != 2 or Sigma.shape[0] != Sigma.shape[1]:
        raise ValueError(f"Sigma must be square, got {Sigma.shape}")
    if delta.shape != (Sigma.shape[0],):
        raise ValueError(f"delta must have shape ({Sigma.shape[0]},), got {delta.shape}")
    if not np.allclose(Sigma, Sigma.T, rtol=0.0, atol=1e-12):
        raise ValueError("Sigma must be symmetric")
    s_delta = Sigma @ delta
    denom = float(s_delta @ s_delta)
    if denom <= 0.0:
        raise ValueError("‖Σδ‖² must be positive")
    return float(np.trace(Sigma) * (delta @ s_delta) / denom)


def exact_logit_changes(
    B0: np.ndarray,
    v0: np.ndarray,
    X: np.ndarray,
    E: np.ndarray,
    *,
    sigma: float = 1.0,
) -> np.ndarray:
    """Exact ``Δz_i(x_j)`` for perturbed backbones ``B₀ + σE_i``.

    ``E`` has shape ``(N, p, d)``.  Returns ``(N, n)``; with a fixed head
    ``v₀`` the change is exactly ``σ (E_iᵀv₀)ᵀx_j``.
    """
    B0 = np.asarray(B0, dtype=np.float64)
    v0 = np.asarray(v0, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    p, d = B0.shape
    if X.ndim != 2 or X.shape[1] != d:
        raise ValueError(f"X must be (n, {d}), got {X.shape}")
    if E.ndim != 3 or E.shape[1:] != (p, d):
        raise ValueError(f"E must be (N, {p}, {d}), got {E.shape}")
    if v0.shape != (p,):
        raise ValueError(f"v0 must have shape ({p},), got {v0.shape}")
    eps = v0 @ E  # (N, d): eps_i = E_iᵀ v0
    return sigma * (eps @ X.T)


@lru_cache(maxsize=None)
def a_n_squared(
    N: int, *, draws: int = 50_000, seed: int = 0
) -> float:
    """Finite-N constant ``a_N²``: squared mean of ``max`` of ``N`` normals.

    Estimated by a deterministic Monte Carlo (fixed seed).  Asymptotically
    ``a_N² → 2 ln N``; the finite-N value is slightly smaller.
    """
    if N < 1:
        raise ValueError("N must be >= 1")
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(draws):
        total += float(rng.standard_normal(N).max())
    a_n = total / draws
    return a_n * a_n


def prop1_best_of_n(
    m_eff: int,
    *,
    N: int = 1_000,
    replications: int = 300,
    pilot_replications: int = 100,
    seed: int = 0,
) -> dict[str, float]:
    """Monte Carlo for Prop. 1 with isotropic ``Σ = I_d`` (so ``m_eff = d``).

    Candidates are ``g_i ~ N(0, I_d)``; the relative ID gain at radius ``τ`` is
    ``2τ gᵢᵀΣδ − τ² gᵢᵀΣgᵢ`` divided by ``R₀ = δᵀΣδ``.  The radius is chosen
    on a pilot population to maximise the mean top-1 gain, then evaluated on
    fresh populations.  ``pred`` is ``a_N²/m_eff`` with the finite-N ``a_N``;
    ``pred_asymptotic`` is the ``2 ln N / m_eff`` approximation.
    """
    d = int(m_eff)
    if d < 1:
        raise ValueError("m_eff must be >= 1")
    if N < 2 or replications < 1 or pilot_replications < 1:
        raise ValueError("need N >= 2 and positive replication counts")

    rng = np.random.default_rng(seed)
    delta = rng.standard_normal(d)
    delta /= np.linalg.norm(delta)  # R0 = deltaᵀI delta = 1
    a2 = a_n_squared(N)

    # Grid around the theory optimum tau* = a_N / tr(Σ) = a_N / d.
    taus = np.linspace(0.25, 4.0, 80) * (np.sqrt(a2) / d)

    pilot = np.zeros_like(taus)
    for _ in range(pilot_replications):
        g = rng.standard_normal((N, d))
        s = g @ delta
        q = np.einsum("ij,ij->i", g, g)
        gains = 2.0 * taus[:, None] * s[None, :] - (taus[:, None] ** 2) * q[None, :]
        pilot += gains.max(axis=1)
    tau_star = float(taus[int(np.argmax(pilot))])

    samples = np.empty(replications, dtype=np.float64)
    for r in range(replications):
        g = rng.standard_normal((N, d))
        s = g @ delta
        q = np.einsum("ij,ij->i", g, g)
        samples[r] = np.max(2.0 * tau_star * s - tau_star * tau_star * q)

    sim = float(samples.mean())
    pred = a2 / d
    pred_asymptotic = 2.0 * np.log(N) / d
    return {
        "m_eff": float(d),
        "N": float(N),
        "tau_star": tau_star,
        "sim_gain": sim,
        "pred": pred,
        "pred_asymptotic": pred_asymptotic,
        "ratio": sim / pred,
        "ratio_asymptotic": sim / pred_asymptotic,
        "a_n_squared": a2,
        "gain_samples": samples,
    }

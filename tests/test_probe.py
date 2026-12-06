"""Stage-1 linear probe tests (SPEC §6.1, §10 G0 LP sanity)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from psv.probe import L2_GRID, ProbeResult, fit_probe, sklearn_logreg

# Tiny CPU problems; BLAS oversubscription dominates runtime otherwise.
torch.set_num_threads(1)


def _blobs(seed: int = 0, n: int = 900, d: int = 12, classes: int = 3):
    rng = np.random.default_rng(seed)
    centres = rng.normal(scale=4.0, size=(classes, d))
    y = rng.integers(0, classes, size=n)
    X = centres[y] + rng.normal(scale=1.0, size=(n, d))
    split = 600
    return (
        X[:split].astype(np.float32),
        y[:split],
        X[split:].astype(np.float32),
        y[split:],
    )


def test_l2_grid_is_ten_log_spaced_in_range() -> None:
    assert len(L2_GRID) == 10
    assert L2_GRID[0] == pytest.approx(1e-6, rel=1e-5)
    assert L2_GRID[-1] == pytest.approx(1.0, rel=1e-5)
    ratios = np.diff(np.log(L2_GRID))
    assert np.allclose(ratios, ratios[0])


def test_probe_fits_and_selects_on_val() -> None:
    Xtr, ytr, Xva, yva = _blobs()
    result = fit_probe(Xtr, ytr, Xva, yva, device="cpu", max_iter=60)
    assert isinstance(result, ProbeResult)
    assert result.W.shape == (3, 12) and result.c.shape == (3,)
    assert result.W.dtype == torch.float32
    assert result.train_acc > 0.9
    assert result.val_acc > 0.9
    assert set(result.val_accs) == set(L2_GRID)
    assert result.val_acc == max(result.val_accs.values())
    assert result.l2 in result.val_accs
    assert result.val_accs[result.l2] == result.val_acc
    assert result.weight_norm == pytest.approx(float(result.W.norm()), rel=1e-6)
    pred = result.predict(Xva)
    assert pred.shape == yva.shape
    assert float((pred == yva).mean()) == pytest.approx(result.val_acc)


def test_probe_is_deterministic() -> None:
    Xtr, ytr, Xva, yva = _blobs(seed=1)
    first = fit_probe(Xtr, ytr, Xva, yva, device="cpu", max_iter=60)
    second = fit_probe(Xtr, ytr, Xva, yva, device="cpu", max_iter=60)
    assert torch.equal(first.W, second.W)
    assert torch.equal(first.c, second.c)
    assert first.l2 == second.l2


def test_sklearn_agrees_within_two_points() -> None:
    Xtr, ytr, Xva, yva = _blobs(seed=2)
    ours = fit_probe(Xtr, ytr, Xva, yva, device="cpu", max_iter=60)
    ref = sklearn_logreg(Xtr, ytr, ours.l2)
    assert ref.C == pytest.approx(1.0 / (ours.l2 * len(ytr)))
    ref_val = float((ref.predict(Xva) == yva).mean())
    ref_train = float((ref.predict(Xtr) == ytr).mean())
    assert abs(ref_val - ours.val_acc) <= 0.02
    assert abs(ref_train - ours.train_acc) <= 0.02
    assert ref.W.shape == ours.W.shape


def test_rejects_bad_num_classes() -> None:
    Xtr, ytr, Xva, yva = _blobs(seed=3)
    with pytest.raises(ValueError):
        fit_probe(Xtr, ytr, Xva, yva, num_classes=2, device="cpu", max_iter=60)

"""Radius calibration tests (SPEC §6.4).

The bisection is exercised on a tiny ``sel_50`` subset with 4 probe candidates
so the test stays cheap; the default is the spec's 16 probe candidates on the
full ``sel`` split.  The target 10% is the largest pre-registered flip rate,
which is resolvable on 50 examples (flip-rate granularity 0.02).
"""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from psv import calibrate as calibrate_mod
from psv.backbone import load_backbone
from psv.calibrate import (
    CALIBRATION_MASTER_SEED,
    TARGET_FLIP_RATES,
    CalibrationError,
    calibrate_sigma,
)

GPU_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA GPU"
)


@pytest.fixture(scope="module")
def backbone():
    return load_backbone("dinov2-base", device="cuda")


def _head(backbone, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dim = backbone.hidden_size
    W = rng.normal(scale=2.0 / np.sqrt(dim), size=(2, dim)).astype(np.float32)
    c = rng.normal(scale=0.1, size=(2,)).astype(np.float32)
    return W, c


def test_targets_are_the_registered_set() -> None:
    assert TARGET_FLIP_RATES == (0.005, 0.01, 0.02, 0.05, 0.10)
    assert CALIBRATION_MASTER_SEED == 10**6


class _ToyBackbone:
    """CPU-only stand-in with a real (tiny) fp32 module + master copy."""

    name = "toy"

    def __init__(self, hidden_size: int = 4) -> None:
        self.hidden_size = hidden_size
        self.model = torch.nn.Linear(hidden_size, 2)
        self.master = {
            name: param.detach().clone()
            for name, param in self.model.named_parameters()
        }


def test_miss_raises_unless_allow_miss(monkeypatch) -> None:
    """A bisection miss must not silently return a non-conforming radius."""
    backbone = _ToyBackbone()
    W, c = _head(backbone)
    data = types.SimpleNamespace(images=None, rows=np.arange(4), n=4)
    monkeypatch.setattr(calibrate_mod, "load_split_data", lambda *a, **k: data)
    monkeypatch.setattr(
        calibrate_mod,
        "compute_logits",
        lambda *a, **k: np.zeros((4, 2), dtype=np.float32),
    )
    # An unattainable median flip rate well outside +-20% of the target.
    monkeypatch.setattr(calibrate_mod, "_median_flip", lambda *a, **k: (0.5, (0.5,)))
    kwargs = dict(
        sel_split="sel_50",
        n_probe=2,
        batch_size=4,
        max_iter=3,
        sleep_s=0.0,
    )
    with pytest.raises(CalibrationError, match="missed target"):
        calibrate_sigma(backbone, W, c, "waterbirds", "Giso", 0.10, **kwargs)

    result = calibrate_sigma(
        backbone, W, c, "waterbirds", "Giso", 0.10, allow_miss=True, **kwargs
    )
    assert result.within_tolerance is False
    assert result.achieved_median_flip == 0.5
    assert result.sigma > 0.0


@GPU_ONLY
def test_calibration_hits_target_and_reports_tau(backbone) -> None:
    W, c = _head(backbone)
    result = calibrate_sigma(
        backbone,
        W,
        c,
        "waterbirds",
        "Giso",
        0.10,
        sel_split="sel_50",
        n_probe=4,
        batch_size=50,
        sleep_s=0.0,
        max_iter=20,
    )
    assert result.model == "dinov2-base"
    assert result.dataset == "waterbirds"
    assert result.geometry == "Giso"
    assert result.target == 0.10
    assert result.sel_split == "sel_50"
    assert result.master_seed == CALIBRATION_MASTER_SEED
    assert result.n_probe == 4
    assert result.sigma > 0.0
    assert result.achieved_median_flip > 0.0
    assert result.relative_error <= 0.20, result
    assert result.within_tolerance
    assert len(result.history) == result.n_iter >= 2
    expected_tau = result.sigma * float(
        np.linalg.norm(W.astype(np.float64))
    )
    assert result.tau == pytest.approx(expected_tau, rel=1e-12)
    # The bracketing starts at 1e-4 and doubles; the final sigma must be in it.
    assert result.sigma <= 1.0


@GPU_ONLY
def test_calibration_is_deterministic(backbone) -> None:
    W, c = _head(backbone)
    kwargs = dict(
        sel_split="sel_50",
        n_probe=4,
        batch_size=50,
        sleep_s=0.0,
        max_iter=20,
    )
    first = calibrate_sigma(backbone, W, c, "waterbirds", "Giso", 0.10, **kwargs)
    second = calibrate_sigma(backbone, W, c, "waterbirds", "Giso", 0.10, **kwargs)
    assert first.sigma == second.sigma
    assert first.achieved_median_flip == second.achieved_median_flip
    assert first.history == second.history


@GPU_ONLY
def test_rejects_unknown_target(backbone) -> None:
    W, c = _head(backbone)
    with pytest.raises(ValueError):
        calibrate_sigma(backbone, W, c, "waterbirds", "Giso", 0.15)


@GPU_ONLY
def test_rejects_bad_head(backbone) -> None:
    W, c = _head(backbone)
    with pytest.raises(ValueError):
        calibrate_sigma(backbone, W[:, :10], c, "waterbirds", "Giso", 0.10)

"""Backbone loading and tiny-GPU forward/perturbation smoke tests (SPEC §6.3, §9.2)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from psv.backbone import load_backbone
from psv.data import cache_rows, load_split_set, open_cache_memmap

GPU_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA GPU"
)


def _waterbirds_batch(n: int = 8) -> np.ndarray:
    cache = open_cache_memmap("waterbirds", "train")
    indices = load_split_set("waterbirds").indices("train")[:n]
    rows = cache_rows("waterbirds", "train", indices)
    batch = np.asarray(cache[rows])
    assert batch.shape == (n, 224, 224, 3) and batch.dtype == np.uint8
    return batch


@GPU_ONLY
def test_dinov2_perturbed_vs_base_features() -> None:
    backbone = load_backbone("dinov2-base", device="cuda")
    assert backbone.hidden_size == 768
    assert backbone.num_blocks == 12
    assert not backbone.model.training
    assert backbone.master, "fp32 master is empty"
    for name, tensor in backbone.master.items():
        assert tensor.dtype == torch.float32, name
        assert tensor.device.type == "cuda", name

    images = _waterbirds_batch(8)
    base = backbone.forward_features(images)
    assert base.shape == (8, 768) and base.dtype == torch.float32
    assert torch.isfinite(base).all()

    perturber = backbone.make_perturber("Giso", master_seed=0)
    perturber.apply(0, 0.0)
    at_zero = backbone.forward_features(images)
    assert torch.equal(at_zero, base), "sigma=0 must reproduce base features bitwise"

    perturber.apply(0, 1e-3)
    perturbed = backbone.forward_features(images)
    assert perturbed.shape == base.shape
    assert torch.isfinite(perturbed).all()
    assert not torch.equal(perturbed, base), "sigma>0 must change features"
    perturber.restore()
    restored = backbone.forward_features(images)
    assert torch.equal(restored, base), "restore must reproduce base features bitwise"


@GPU_ONLY
def test_mae_no_masking_and_identity_noise() -> None:
    backbone = load_backbone("vit-mae-base", device="cuda")
    assert backbone.hidden_size == 768
    assert backbone.model.config.mask_ratio == 0.0
    assert backbone._mae_noise is not None
    assert backbone._mae_noise.tolist() == [list(range(196))]
    assert "decoder" not in " ".join(backbone.tensor_names)
    assert backbone.num_blocks == 12
    # Every geometry must build against MAE's ``layers.<i>`` naming.
    from psv.perturb import GEOMETRIES, Perturber

    for geometry in GEOMETRIES:
        perturber = Perturber(
            backbone.model, backbone.master, geometry=geometry, master_seed=0
        )
        assert any(scale > 0 for scale in perturber.scales.values()), geometry

    images = _waterbirds_batch(2)
    first = backbone.forward_features(images)
    second = backbone.forward_features(images)
    assert first.shape == (2, 768)
    assert torch.equal(first, second), "MAE forward must not inject stochastic masking"

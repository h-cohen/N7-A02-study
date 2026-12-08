"""Tests for linearization validity (SPEC §7.2).

Tiny torch models on CPU check the ``torch.func.jvp`` machinery exactly (purely
linear model: exact == linearized) and at small sigma (nonlinear model:
agreement/cosine stay high); Giso, Grel and Glast run through the full forward.
A small DINOv2-B GPU smoke runs N=2 candidates on 64 ``sel_50`` images, with the
cached last-block path when the Glast cache is present.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from psv.backbone import Backbone, load_backbone
from psv.glast import entry_key, manifest_path
from psv.linearize import linearization_report, linearization_stats, linearize_arrays

GPU_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA GPU"
)
IMAGE = 8
HIDDEN = 8


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(HIDDEN, HIDDEN)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.fc(hidden)


class TinyBlockModel(nn.Module):
    """A two-block toy transformer with DINO-style parameter names."""

    def __init__(self, *, linear: bool = False, blocks: int = 2, classes: int = 3):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=HIDDEN, patch_size=IMAGE)
        self.linear = linear
        self.emb = nn.Linear(3 * IMAGE * IMAGE, HIDDEN)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([TinyBlock() for _ in range(blocks)])
        self.layernorm = nn.LayerNorm(HIDDEN)
        self.classes = classes

    def forward(self, pixel_values: torch.Tensor, **_: object):
        h = self.emb(pixel_values.flatten(1))
        for block in self.encoder.layer:
            h = block(h)
            if not self.linear:
                h = torch.tanh(h)
        if not self.linear:
            h = self.layernorm(h)
        return SimpleNamespace(last_hidden_state=h.unsqueeze(1))


class TinyLinearModel(nn.Module):
    """One linear layer on the flattened input: logits are linear in params."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=HIDDEN, patch_size=IMAGE)
        self.emb = nn.Linear(3 * IMAGE * IMAGE, HIDDEN)

    def forward(self, pixel_values: torch.Tensor, **_: object):
        h = self.emb(pixel_values.flatten(1))
        return SimpleNamespace(last_hidden_state=h.unsqueeze(1))


def _backbone(model: nn.Module) -> Backbone:
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    master = {name: param.detach().clone() for name, param in model.named_parameters()}
    return Backbone(
        name="tiny",
        checkpoint_id="tiny",
        model=model,
        master=master,
        device=torch.device("cpu"),
        cls_choice="tiny CLS",
    )


def _images(n: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(n, IMAGE, IMAGE, 3), dtype=np.uint8)


def _head(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    W = rng.normal(scale=0.5, size=(3, HIDDEN)).astype(np.float32)
    c = rng.normal(scale=0.05, size=(3,)).astype(np.float32)
    return W, c


def test_linear_model_is_exactly_linearized() -> None:
    backbone = _backbone(TinyLinearModel())
    W, c = _head()
    out = linearize_arrays(
        backbone,
        W,
        c,
        images=_images(),
        geometry="Giso",
        sigma=1e-2,
        master_seed=0,
        indices=[0, 1],
        batch_size=5,
    )
    assert out["n_examples"] == 12 and out["n_candidates"] == 2
    for candidate in out["candidates"]:
        assert candidate["perturbed_argmax_agreement"] == 1.0
        assert candidate["delta_argmax_agreement"] == 1.0
        assert candidate["delta_cosine"] == pytest.approx(1.0, abs=1e-5)
        assert candidate["norm_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert out["summary"]["delta_cosine"] == pytest.approx(1.0, abs=1e-5)


def test_nonlinear_small_sigma_and_geometries() -> None:
    backbone = _backbone(TinyBlockModel(linear=False))
    W, c = _head()
    images = _images()
    for geometry in ("Giso", "Grel", "Glast"):
        out = linearize_arrays(
            backbone,
            W,
            c,
            images=images,
            geometry=geometry,
            sigma=1e-4,
            master_seed=0,
            indices=[0, 1, 2],
            batch_size=7,
        )
        summary = out["summary"]
        assert summary["perturbed_argmax_agreement"] > 0.9, geometry
        assert summary["delta_cosine"] > 0.95, geometry
        assert 0.0 <= summary["flip_rate_exact"] <= 1.0
        assert 0.0 <= summary["norm_ratio"] <= 1.5
        for candidate in out["candidates"]:
            assert candidate["n_examples"] == 12


def test_zero_sigma_is_identity() -> None:
    backbone = _backbone(TinyBlockModel(linear=False))
    W, c = _head()
    out = linearize_arrays(
        backbone,
        W,
        c,
        images=_images(),
        geometry="Giso",
        sigma=0.0,
        master_seed=0,
        indices=[0],
    )
    candidate = out["candidates"][0]
    assert candidate["flip_rate_exact"] == 0.0
    assert candidate["flip_rate_linear"] == 0.0
    assert candidate["delta_argmax_agreement"] == 1.0


def test_lastblock_hidden_path() -> None:
    """The cached-backend function runs only the last block + final norm."""
    backbone = _backbone(TinyBlockModel(linear=False))
    W, c = _head()
    rng = np.random.default_rng(0)
    hidden = rng.normal(size=(9, 5, HIDDEN)).astype(np.float32)
    out = linearize_arrays(
        backbone,
        W,
        c,
        hidden=hidden,
        geometry="Glast",
        sigma=1e-4,
        master_seed=0,
        indices=[0, 1],
        batch_size=4,
    )
    assert out["backend"] == "cached" and out["n_examples"] == 9
    assert out["summary"]["delta_cosine"] > 0.95
    with pytest.raises(ValueError):
        linearize_arrays(
            backbone, W, c, images=_images(), hidden=hidden,
            geometry="Giso", sigma=1e-4, master_seed=0, indices=[0],
        )


def test_linearization_stats_bounds() -> None:
    z0 = torch.zeros(4, 3)
    z_exact = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.2, 0.3, 0.1]]
    )
    stats = linearization_stats(z0, z_exact, z_exact)
    assert stats["perturbed_argmax_agreement"] == 1.0
    assert stats["delta_cosine"] == pytest.approx(1.0, abs=1e-6)
    zero = linearization_stats(z0, z0, torch.zeros(4, 3))
    assert zero["delta_cosine"] == 0.0 and zero["flip_rate_exact"] == 0.0
    with pytest.raises(ValueError):
        linearization_stats(z0, z_exact[:3], z_exact[:3])


# ---------------------------------------------------------------------------
# GPU smoke: DINOv2-B, N=2, 64 sel_50 images
# ---------------------------------------------------------------------------


def _dinov2_head(backbone: Backbone, seed: int = 0):
    rng = np.random.default_rng(seed)
    dim = backbone.hidden_size
    W = rng.normal(scale=2.0 / np.sqrt(dim), size=(2, dim)).astype(np.float32)
    c = rng.normal(scale=0.1, size=(2,)).astype(np.float32)
    return W, c


@GPU_ONLY
def test_dinov2_linearization_smoke() -> None:
    backbone = load_backbone("dinov2-base", device="cuda")
    W, c = _dinov2_head(backbone)
    out = linearization_report(
        backbone,
        W,
        c,
        "waterbirds",
        "sel",
        geometry="Giso",
        sigma=1e-4,
        master_seed=20260101,
        indices=[0, 1],
        limit=64,
        batch_size=16,
    )
    assert out["backend"] == "full" and out["n_examples"] == 64
    assert out["n_candidates"] == 2
    assert 0.0 <= out["summary"]["perturbed_argmax_agreement"] <= 1.0
    assert out["summary"]["perturbed_argmax_agreement"] > 0.9
    assert out["summary"]["delta_cosine"] > 0.9
    for candidate in out["candidates"]:
        assert np.isfinite(candidate["delta_cosine"])
        assert candidate["n_examples"] == 64
    for name, param in backbone.model.named_parameters():
        assert torch.equal(param.detach(), backbone.master[name]), name

    # Cached Glast path when the last-block cache for this split exists.
    manifest = manifest_path("dinov2-base")
    if manifest.exists():
        import json

        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if entry_key("waterbirds", "sel") in payload.get("entries", {}):
            cached = linearization_report(
                backbone,
                W,
                c,
                "waterbirds",
                "sel",
                geometry="Glast",
                sigma=1e-4,
                master_seed=20260101,
                indices=[0, 1],
                limit=64,
                batch_size=16,
            )
            assert cached["backend"] == "cached"
            assert cached["summary"]["delta_cosine"] > 0.9

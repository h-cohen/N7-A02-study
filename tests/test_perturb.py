"""Deterministic noise, geometry scalings, apply/restore (SPEC §9.1-§9.2)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import psv
from psv.backbone import block_id, final_norm
from psv.perturb import (
    CALIBRATION_MASTER_SEED,
    GEOMETRIES,
    GMN_REFERENCE_SEED,
    Perturber,
    geometry_scales,
    make_noise,
    noise_seed,
    patch_projection,
)


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.Linear(8, 8)
        self.norm = nn.LayerNorm(8)


class _Embeddings(nn.Module):
    """Real checkpoint naming: projection under patch_embeddings, extras too."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_embeddings = nn.Module()
        self.patch_embeddings.projection = nn.Linear(4, 8)
        self.cls_token = nn.Parameter(torch.randn(1, 1, 8))
        self.mask_token = nn.Parameter(torch.randn(1, 1, 8))
        self.position_embeddings = nn.Parameter(torch.randn(1, 5, 8))


class _Tiny(nn.Module):
    """DINOv2-like names: embeddings / encoder.layer.i / layernorm."""

    def __init__(self) -> None:
        super().__init__()
        self.embeddings = _Embeddings()
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([_Block(), _Block()])
        self.layernorm = nn.LayerNorm(8)


def _tiny() -> tuple[_Tiny, dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    model = _Tiny()
    master = {n: p.detach().clone() for n, p in model.named_parameters()}
    return model, master


def _digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()


def test_noise_seed_stable_and_distinct() -> None:
    assert noise_seed(0, 3, "a") == noise_seed(0, 3, "a")
    assert noise_seed(0, 3, "a") != noise_seed(0, 4, "a")
    assert noise_seed(0, 3, "a") != noise_seed(0, 3, "b")
    assert noise_seed(1, 3, "a") != noise_seed(0, 3, "a")
    assert 0 <= noise_seed(2**40, 99, "x") < 2**63


def test_noise_reproducible_and_order_independent() -> None:
    shape = (5, 7)
    first = make_noise(7, 11, "encoder.layer.0.attn.weight", shape)
    # Generate unrelated tensors first; must not affect the target draw.
    make_noise(7, 0, "other", (3,))
    make_noise(7, 12, "encoder.layer.0.attn.weight", shape)
    again = make_noise(7, 11, "encoder.layer.0.attn.weight", shape)
    assert torch.equal(first, again)
    assert first.shape == shape and first.dtype == torch.float32
    assert not torch.equal(
        first, make_noise(7, 11, "encoder.layer.0.attn.bias", shape)
    )


def test_noise_bitwise_across_processes() -> None:
    src = str(Path(psv.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import hashlib\n"
        "from psv.perturb import make_noise\n"
        "h = hashlib.sha256()\n"
        "for i, name, shape in [(0, 'emb.weight', (4, 6)), (3, 'encoder.layer.1.b', (9,))]:\n"
        "    h.update(make_noise(123, i, name, shape).numpy().tobytes())\n"
        "print(h.hexdigest())\n"
    )
    digests = []
    for _ in range(2):
        out = subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        digests.append(out.stdout.strip())
    assert len(set(digests)) == 1
    assert len(digests[0]) == 64


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_geometry_scales_shape_and_support(geometry: str) -> None:
    _, master = _tiny()
    scales = geometry_scales(master, geometry, master_seed=0)
    assert set(scales) == set(master)
    for name, value in scales.items():
        assert isinstance(value, float), (name, type(value))
        assert np.isfinite(value) and value >= 0.0, (name, value)
        # scalar scaling broadcasts over the parameter shape
        delta = value * torch.ones_like(master[name])
        assert delta.shape == master[name].shape

    last = max(b for b in (block_id(n) for n in master) if b is not None)
    if geometry == "Giso":
        assert all(v == 1.0 for v in scales.values())
    if geometry == "Grel":
        for name, value in scales.items():
            assert value == pytest.approx(
                float(master[name].pow(2).mean().sqrt()), rel=1e-6
            )
    if geometry == "Gmn":
        assert all(v > 0 for v in scales.values())
    if geometry == "Glast":
        for name, value in scales.items():
            in_scope = block_id(name) == last or final_norm(name)
            expected = float(master[name].pow(2).mean().sqrt()) if in_scope else 0.0
            assert value == pytest.approx(expected, rel=1e-6, abs=1e-12), name
        assert any(v > 0 for v in scales.values())
    if geometry == "Gfirst":
        for name, value in scales.items():
            in_scope = block_id(name) == 0 or patch_projection(name)
            expected = float(master[name].pow(2).mean().sqrt()) if in_scope else 0.0
            assert value == pytest.approx(expected, rel=1e-6, abs=1e-12), name
        assert any(v > 0 for v in scales.values())


def test_gfirst_is_projection_plus_first_block_only() -> None:
    """SPEC §6.3: no cls_token / mask_token / position_embeddings in Gfirst."""
    _, master = _tiny()
    scales = geometry_scales(master, "Gfirst", master_seed=0)
    in_scope = {name for name in master if block_id(name) == 0 or patch_projection(name)}
    assert "embeddings.patch_embeddings.projection.weight" in in_scope
    assert "embeddings.patch_embeddings.projection.bias" in in_scope
    for name in (
        "embeddings.cls_token",
        "embeddings.mask_token",
        "embeddings.position_embeddings",
    ):
        assert name in master
        assert scales[name] == 0.0, name
        assert name not in in_scope
    for name in ("encoder.layer.1.attn.weight", "encoder.layer.1.norm.weight", "layernorm.weight"):
        assert scales[name] == 0.0, name
    # in-scope tensors get the Grel scale; LayerNorm biases start at exactly 0.
    for name in (
        "embeddings.patch_embeddings.projection.weight",
        "embeddings.patch_embeddings.projection.bias",
        "encoder.layer.0.attn.weight",
    ):
        assert scales[name] > 0.0, name


class _ConvPatchModel(nn.Module):
    """Tiny fake model with a real-shaped Conv2d patch-embedding projection."""

    def __init__(self, kernel: int) -> None:
        super().__init__()
        self.embeddings = nn.Module()
        self.embeddings.patch_embeddings = nn.Module()
        self.embeddings.patch_embeddings.projection = nn.Conv2d(
            3, 768, kernel, stride=kernel, bias=False
        )


@pytest.mark.parametrize("kernel", [14, 16])
def test_gmn_conv_patch_embedding_uses_max_row_rule(kernel: int) -> None:
    """Real checkpoint shapes (768,3,14,14) / (768,3,16,16) use the embedding rule."""
    torch.manual_seed(0)
    model = _ConvPatchModel(kernel)
    # Dense, positive, row-heterogeneous values so that the embedding rule and
    # the 1-D L-infinity rule give clearly different scales for this tensor.
    weight = 0.1 + torch.linspace(
        0.0, 1.0, steps=768 * 3 * kernel * kernel
    ).reshape(768, 3, kernel, kernel)
    with torch.no_grad():
        model.embeddings.patch_embeddings.projection.weight.copy_(weight)
    master = {n: p.detach().clone() for n, p in model.named_parameters()}
    (name,) = master
    assert master[name].shape == (768, 3, kernel, kernel)
    assert patch_projection(name) and name.startswith("embeddings.")

    scales = geometry_scales(master, "Gmn", master_seed=0)
    # Single tensor -> it is the only group, so equal-mass rescaling is identity.
    rows = master[name].reshape(768, -1)
    ref = make_noise(GMN_REFERENCE_SEED, -1, name, master[name].shape).reshape(768, -1)
    embedding_rule = float(rows.norm(dim=1).max() / ref.norm(dim=1).max())
    assert scales[name] == pytest.approx(embedding_rule, rel=1e-6)

    # The old 1-D branch (L-infinity / sqrt(2 ln n)) would give a very different
    # scale; check the two rules are distinguishable for this tensor.
    wrong_rule = float(
        master[name].abs().max() / np.sqrt(2.0 * np.log(master[name].numel()))
    )
    assert abs(np.log(scales[name] / wrong_rule)) > 0.5, (scales[name], wrong_rule)


def test_gmn_scales_depend_only_on_theta0() -> None:
    """SPEC §6.3: Gmn's S must not depend on the run's master_seed."""
    model, master = _tiny()
    seeds = (0, CALIBRATION_MASTER_SEED, 987_654_321)
    reference = geometry_scales(master, "Gmn", master_seed=seeds[0])
    for seed in seeds[1:]:
        scales = geometry_scales(master, "Gmn", master_seed=seed)
        assert scales == reference, seed
        perturber = Perturber(model, master, geometry="Gmn", master_seed=seed)
        assert perturber.scales == reference, seed


def test_working_param_dtype_checked() -> None:
    """Non-fp32 working params would break the bitwise restore guarantee."""
    model, master = _tiny()
    with pytest.raises(TypeError, match="working param dtype"):
        Perturber(model.double(), master)


def test_unknown_geometry_rejected() -> None:
    _, master = _tiny()
    with pytest.raises(ValueError):
        geometry_scales(master, "Gnope")


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_apply_restore_bitwise_after_100_random_applies(geometry: str) -> None:
    model, master = _tiny()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    perturber = Perturber(model, master, geometry=geometry, master_seed=0)
    rng = np.random.default_rng(GEOMETRIES.index(geometry))
    changed = False
    for _ in range(100):
        index = int(rng.integers(0, 2**31 - 1))
        sigma = float(rng.uniform(0.0, 1e-2))
        perturber.apply(index, sigma)
        current = dict(model.named_parameters())
        for name in perturber.params:
            expected = master[name] + sigma * perturber.scales[name] * make_noise(
                0, index, name, master[name].shape
            )
            assert torch.equal(current[name].detach(), expected), (geometry, name)
            if sigma > 0 and perturber.scales[name] > 0:
                changed |= not torch.equal(current[name].detach(), master[name])
        perturber.restore()
        after = model.state_dict()
        assert set(after) == set(before)
        for key in before:
            assert torch.equal(after[key], before[key]), key
    assert changed


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_sigma_zero_restores_master_exactly(geometry: str) -> None:
    model, master = _tiny()
    perturber = Perturber(model, master, geometry=geometry, master_seed=5)
    perturber.apply(3, 0.0)
    for name, param in model.named_parameters():
        assert torch.equal(param.detach(), master[name]), (geometry, name)


def test_master_dtype_and_shape_checked() -> None:
    model, master = _tiny()
    bad = dict(master)
    name = next(iter(bad))
    bad[name] = bad[name].double()
    with pytest.raises(TypeError):
        Perturber(model, bad)

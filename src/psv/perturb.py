"""Deterministic PSV perturbations and geometry scalings (SPEC.md §4, §6.3, §9).

Noise for candidate ``i`` and tensor ``t`` is drawn from a dedicated
``torch.Generator`` seeded by a stable sha256 hash of
``(master_seed, i, tensor_name)``; it is never stored.  ``apply`` first
restores theta0 from the fp32 master and then *writes* theta0 + sigma*S*eps
directly into the working parameters (no add-then-subtract), so ``restore`` is
bitwise exact.

Geometries (all scalar per tensor, broadcast over the tensor):

* ``Giso``   S = 1.
* ``Grel``   S_t = RMS(theta0_t).
* ``Gmn``    simplified Modular-Norm: within a block, linear weights scale so
             E||S*eps||_op ~ ||theta0_t||_op (top singular value, 20-step power
             iteration; the Gaussian reference operator norm is itself
             estimated with 20 steps from a **fixed** reference seed, so ``S``
             is a function of theta0 alone — SPEC §6.3 — and identical for every
             population ``master_seed``); embedding tensors use the max-row L2
             norm over the flattened ``(out, in*kh*kw)`` matrix (so 4-D conv
             patch embeddings take the embedding rule, not the 1-D rule); 1-D
             parameters use the L-infinity norm.  Each block (and the
             embedding / final-norm group) is then rescaled to equal expected
             squared Frobenius mass; sigma carries the absolute radius.
* ``Glast``  ``Grel`` on the last transformer block + final layernorm only.
* ``Gfirst`` ``Grel`` on the patch-embedding projection (weight and bias) plus
             the first transformer block only; ``cls_token``, ``mask_token``
             and ``position_embeddings`` are excluded.

"Block" is ``encoder.layer.<i>`` (DINOv2) or ``layers.<i>`` (MAE).
"""

from __future__ import annotations

import hashlib
import math
from typing import Mapping

import torch
from torch import nn

from psv.backbone import block_id, final_norm, patch_embedding

GEOMETRIES = ("Giso", "Grel", "Gmn", "Glast", "Gfirst")
POWER_ITER_STEPS = 20
_NOISE_DOMAIN = "psv-noise-v1"

#: Fixed seed for the Gmn Gaussian reference noise.  ``S`` must depend on
#: theta0 alone (SPEC §6.3), so the reference operator norm is estimated from
#: this constant and never from the run's ``master_seed``.
GMN_REFERENCE_SEED = 20_260_101

#: Reserved master seed for calibration probe candidates (SPEC §6.4).  It
#: lives next to :func:`noise_seed` because it constrains the candidate seed
#: space; ``psv.evaluate`` rejects it for population runs.
CALIBRATION_MASTER_SEED = 10**6


def noise_seed(master_seed: int, index: int, tensor_name: str) -> int:
    """Stable 63-bit seed for (master_seed, index, tensor_name)."""
    payload = f"{_NOISE_DOMAIN}|{int(master_seed)}|{int(index)}|{tensor_name}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def make_noise(
    master_seed: int,
    index: int,
    tensor_name: str,
    shape: tuple[int, ...] | torch.Size,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Standard normal epsilon for one tensor/candidate (deterministic)."""
    generator = torch.Generator(device=torch.device(device))
    generator.manual_seed(noise_seed(master_seed, index, tensor_name))
    return torch.randn(
        tuple(int(s) for s in shape), generator=generator, device=device, dtype=dtype
    )


def _top_singular(tensor: torch.Tensor, steps: int = POWER_ITER_STEPS) -> float:
    """Top singular value by ``steps`` power iterations (deterministic start)."""
    assert tensor.ndim == 2, tensor.shape
    mat = tensor.detach().float()
    gen = torch.Generator(device=mat.device)
    gen.manual_seed(0)
    vec = torch.randn(mat.shape[1], generator=gen, device=mat.device, dtype=torch.float32)
    vec = vec / vec.norm().clamp_min(1e-12)
    for _ in range(steps):
        left = mat @ vec
        left = left / left.norm().clamp_min(1e-12)
        vec = mat.T @ left
        vec = vec / vec.norm().clamp_min(1e-12)
    return float((mat @ vec).norm())


def _rms(tensor: torch.Tensor) -> float:
    return float(tensor.detach().float().pow(2).mean().sqrt())


def _max_row_norm(tensor: torch.Tensor) -> float:
    """Max L2 norm over rows of the flattened ``(out, -1)`` matrix."""
    mat = tensor.detach().float().reshape(tensor.shape[0], -1)
    return float(mat.norm(dim=1).max())


def _linf(tensor: torch.Tensor) -> float:
    return float(tensor.detach().float().abs().max())


def patch_projection(name: str) -> bool:
    """True for the patch-embedding projection weight/bias (SPEC §6.3)."""
    return name.startswith("embeddings.patch_embeddings.projection.")


def _group(name: str) -> str:
    block = block_id(name)
    if block is not None:
        return f"block:{block}"
    if patch_embedding(name):
        return "embeddings"
    if final_norm(name):
        return "final_norm"
    return f"other:{name.split('.')[0]}"


def _gnm_scales(master: Mapping[str, torch.Tensor]) -> dict[str, float]:
    """Gmn scales; the reference noise uses the fixed GMN_REFERENCE_SEED."""
    scales: dict[str, float] = {}
    for name, tensor in master.items():
        if tensor.ndim < 2:  # 1-D: L-infinity, E||N(0,I_n)||_inf ~ sqrt(2 ln n)
            expected_inf = math.sqrt(2.0 * math.log(max(tensor.numel(), 2)))
            scale = _linf(tensor) / expected_inf
        else:
            ref = make_noise(GMN_REFERENCE_SEED, -1, name, tensor.shape, device="cpu")
            if patch_embedding(name):
                # Embedding rule: max-row L2 over the flattened (out, -1)
                # matrix, so 4-D Conv2d patch embeddings are handled too.
                scale = _max_row_norm(tensor) / max(_max_row_norm(ref), 1e-12)
            else:  # Linear/conv weight: operator norm, 20-step power iteration
                mat = tensor.reshape(tensor.shape[0], -1)
                ref_mat = ref.reshape(ref.shape[0], -1)
                scale = _top_singular(mat) / max(_top_singular(ref_mat), 1e-12)
        scales[name] = max(scale, 1e-12)

    # Equal expected squared Frobenius mass per block / embedding / final norm.
    mass: dict[str, float] = {}
    for name, scale in scales.items():
        group = _group(name)
        mass[group] = mass.get(group, 0.0) + scale**2 * master[name].numel()
    target = sum(mass.values()) / len(mass)
    for name, scale in scales.items():
        group_factor = math.sqrt(target / max(mass[_group(name)], 1e-30))
        scales[name] = scale * group_factor
    return scales


def _grel_scales(master: Mapping[str, torch.Tensor]) -> dict[str, float]:
    return {name: _rms(tensor) for name, tensor in master.items()}


def _restrict(
    base: Mapping[str, float], keep: Mapping[str, bool]
) -> dict[str, float]:
    return {name: (base[name] if keep[name] else 0.0) for name in base}


def geometry_scales(
    master: Mapping[str, torch.Tensor],
    geometry: str,
    *,
    master_seed: int = 0,
) -> dict[str, float]:
    """Per-tensor scalar scaling ``S`` for one geometry (zeros outside scope).

    ``master_seed`` is accepted for API symmetry with :class:`Perturber` but is
    ignored by ``Gmn``: its scale must depend on theta0 alone (SPEC §6.3) and
    is therefore identical across population seeds.
    """
    if geometry not in GEOMETRIES:
        raise ValueError(f"unknown geometry {geometry!r}; expected {GEOMETRIES}")
    if geometry == "Giso":
        return {name: 1.0 for name in master}
    if geometry == "Grel":
        return _grel_scales(master)
    if geometry == "Gmn":
        return _gnm_scales(master)

    base = _grel_scales(master)
    blocks = {b for b in (block_id(n) for n in master) if b is not None}
    assert blocks, "no transformer blocks found in parameter names"
    last = max(blocks)
    if geometry == "Glast":

        def keep(name: str) -> bool:
            return block_id(name) == last or final_norm(name)

    else:  # Gfirst: projection weight+bias only, no cls/mask/position embeddings

        def keep(name: str) -> bool:
            return block_id(name) == 0 or patch_projection(name)

    return _restrict(base, {name: keep(name) for name in master})


class Perturber:
    """Apply theta_i = theta0 + sigma*S*eps to a model's working weights."""

    def __init__(
        self,
        model: nn.Module,
        master: Mapping[str, torch.Tensor],
        *,
        geometry: str = "Giso",
        master_seed: int = 0,
    ):
        if geometry not in GEOMETRIES:
            raise ValueError(f"unknown geometry {geometry!r}; expected {GEOMETRIES}")
        self.model = model
        self.master = dict(master)
        self.geometry = geometry
        self.master_seed = int(master_seed)
        params = {
            name: param
            for name, param in model.named_parameters()
            if name in self.master
        }
        missing = set(self.master) - set(params)
        if missing:
            raise KeyError(f"master tensors not found in model: {sorted(missing)[:3]}")
        self.params = params
        for name, param in self.params.items():
            theta0 = self.master[name]
            if theta0.shape != param.shape:
                raise ValueError(f"{name}: master {theta0.shape} != param {param.shape}")
            if theta0.dtype != torch.float32:
                raise TypeError(f"{name}: master dtype {theta0.dtype}, expected fp32")
            if param.dtype != torch.float32:
                raise TypeError(
                    f"{name}: working param dtype {param.dtype}, expected fp32"
                )
        self.scales = geometry_scales(
            self.master, geometry, master_seed=self.master_seed
        )

    def restore(self) -> None:
        """Copy theta0 from the fp32 master into every working parameter."""
        with torch.no_grad():
            for name, param in self.params.items():
                param.data.copy_(self.master[name])

    def apply(self, index: int, sigma: float) -> None:
        """Write theta0 + sigma*S*eps_i (in-scope tensors only)."""
        if sigma < 0:
            raise ValueError(f"sigma must be >= 0, got {sigma}")
        self.restore()
        with torch.no_grad():
            for name, param in self.params.items():
                scale = self.scales[name]
                if scale == 0.0:
                    continue
                eps = make_noise(
                    self.master_seed,
                    index,
                    name,
                    param.shape,
                    device=param.device,
                    dtype=torch.float32,
                )
                param.data.copy_(self.master[name] + (float(sigma) * scale) * eps)


__all__ = [
    "CALIBRATION_MASTER_SEED",
    "GEOMETRIES",
    "GMN_REFERENCE_SEED",
    "Perturber",
    "geometry_scales",
    "make_noise",
    "noise_seed",
    "patch_projection",
]

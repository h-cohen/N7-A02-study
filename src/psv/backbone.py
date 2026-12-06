"""Pilot backbones: HF weights, fp32 master copy theta0, uint8-memmap CLS features.

CLS choice (SPEC §6.1): the CLS token of ``last_hidden_state`` (i.e. after the
model's final layernorm).  For ``facebook/vit-mae-base`` we use
``ViTMAEModel`` with ``config.mask_ratio = 0`` *and* deterministic identity
``noise``: this transformers version still shuffles patches through
``random_masking`` when ``mask_ratio == 0``, so an identity permutation is
passed explicitly to guarantee no masking and no shuffling.  The unused MAE
decoder is not part of ``ViTMAEModel`` and is therefore never perturbed.

``master`` holds detached fp32 copies of the perturbable parameters
(floating-point, ``requires_grad=True``) on the model device.  The working
weights are the model parameters themselves and always fp32; bf16 is only used
through autocast at forward time.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import numpy as np
import torch
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SHAPE = (224, 224, 3)

MODEL_IDS: dict[str, str] = {
    "dinov2-base": "facebook/dinov2-base",
    "vit-mae-base": "facebook/vit-mae-base",
}

_CLS_CHOICES: dict[str, str] = {
    "dinov2-base": "last_hidden_state[:,0] after final layernorm (Dinov2Model)",
    "vit-mae-base": (
        "last_hidden_state[:,0] after final layernorm (ViTMAEModel, mask_ratio=0, "
        "identity noise => no masking/shuffling)"
    ),
}


@dataclass
class Backbone:
    """A frozen backbone plus its fp32 master weights."""

    name: str
    checkpoint_id: str
    model: nn.Module
    master: dict[str, torch.Tensor]
    device: torch.device
    cls_choice: str
    _mae_noise: torch.Tensor | None = None

    @property
    def tensor_names(self) -> tuple[str, ...]:
        return tuple(sorted(self.master))

    @property
    def hidden_size(self) -> int:
        hidden = int(self.model.config.hidden_size)
        assert hidden > 0
        return hidden

    @property
    def num_blocks(self) -> int:
        return len(block_ids(self.tensor_names))

    @property
    def uses_autocast(self) -> bool:
        return self.device.type == "cuda"

    def _pixels(self, batch: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(batch, np.ndarray):
            if batch.dtype != np.uint8:
                raise TypeError(f"expected uint8 images, got {batch.dtype}")
            if batch.ndim != 4 or batch.shape[1:] != IMAGE_SHAPE:
                raise ValueError(f"expected (B,{IMAGE_SHAPE}) uint8, got {batch.shape}")
            x = torch.from_numpy(np.ascontiguousarray(batch))
        else:
            x = batch
            if x.dtype != torch.uint8:
                raise TypeError(f"expected uint8 images, got {x.dtype}")
        x = x.to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
        mean = torch.tensor(IMAGENET_MEAN, device=self.device, dtype=torch.float32)
        std = torch.tensor(IMAGENET_STD, device=self.device, dtype=torch.float32)
        return (x - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)

    def forward_features(
        self, batch: np.ndarray | torch.Tensor, *, bf16: bool = False
    ) -> torch.Tensor:
        """Return ``(B, hidden)`` CLS features for a uint8 NHWC batch."""
        n = int(batch.shape[0])
        assert n > 0, "empty batch"
        x = self._pixels(batch)
        kwargs: dict[str, Any] = {}
        if self._mae_noise is not None:
            kwargs["noise"] = self._mae_noise.expand(n, -1)
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=bf16 and self.uses_autocast,
        ):
            out = self.model(pixel_values=x, **kwargs)
        hidden = out.last_hidden_state
        assert hidden.shape == (n, hidden.shape[1], self.hidden_size), hidden.shape
        return hidden[:, 0]

    def extract(
        self,
        images: np.ndarray,
        rows: np.ndarray,
        *,
        batch_size: int = 256,
        bf16: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> np.ndarray:
        """CLS features for ``images[rows]`` as a NumPy array on CPU."""
        rows = np.asarray(rows, dtype=np.int64)
        if rows.ndim != 1:
            raise ValueError(f"rows must be 1-D, got {rows.shape}")
        total = len(images)
        if rows.size and (rows.min() < 0 or rows.max() >= total):
            raise IndexError(f"row outside [0,{total})")
        assert batch_size > 0
        out = np.empty((len(rows), self.hidden_size), dtype=np.float32)
        for start in range(0, len(rows), batch_size):
            stop = min(start + batch_size, len(rows))
            batch = np.asarray(images[rows[start:stop]])
            feats = self.forward_features(batch, bf16=bf16).to(dtype)
            out[start:stop] = feats.float().cpu().numpy()
        if rows.size:
            assert np.isfinite(out).all(), "non-finite features"
        return out

    def restore(self) -> None:
        """Copy theta0 (fp32 master) into every working parameter."""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in self.master:
                    param.data.copy_(self.master[name])

    def make_perturber(self, geometry: str = "Giso", master_seed: int = 0):
        from psv.perturb import Perturber

        return Perturber(self.model, self.master, geometry=geometry, master_seed=master_seed)


def _load(name: str, device: torch.device) -> tuple[nn.Module, torch.Tensor | None]:
    if name == "dinov2-base":
        from transformers import Dinov2Model

        model = Dinov2Model.from_pretrained(MODEL_IDS[name], dtype=torch.float32)
        return model, None
    if name == "vit-mae-base":
        from transformers import ViTMAEModel

        model = ViTMAEModel.from_pretrained(MODEL_IDS[name], dtype=torch.float32)
        model.config.mask_ratio = 0.0
        # Identity patch order: 196 patches for 224x224 / 16.
        patches = (224 // int(model.config.patch_size)) ** 2
        noise = torch.arange(patches, dtype=torch.long, device=device).view(1, -1)
        return model, noise
    raise ValueError(f"unknown backbone {name!r}; expected {tuple(MODEL_IDS)}")


def load_backbone(name: str, device: str | torch.device | None = None) -> Backbone:
    """Load a frozen pilot backbone in eval mode with an fp32 master copy."""
    if name not in MODEL_IDS:
        raise ValueError(f"unknown backbone {name!r}; expected {tuple(MODEL_IDS)}")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model, mae_noise = _load(name, device)
    model = model.to(device=device, dtype=torch.float32).eval()
    assert all(p.dtype == torch.float32 for p in model.parameters())
    # Perturbable = floating-point trainable parameters (MAE's fixed sin-cos
    # position embeddings are excluded); their fp32 master is taken first.
    master = {
        n: p.detach().clone()
        for n, p in model.named_parameters()
        if p.is_floating_point() and p.requires_grad
    }
    for param in model.parameters():
        param.requires_grad_(False)
    assert master, "no perturbable parameters found"
    return Backbone(
        name=name,
        checkpoint_id=MODEL_IDS[name],
        model=model,
        master=master,
        device=device,
        cls_choice=_CLS_CHOICES[name],
        _mae_noise=mae_noise,
    )


# ---------------------------------------------------------------------------
# tensor-name helpers shared with perturb.py / tests
# ---------------------------------------------------------------------------

_BLOCK_RE = re.compile(r"(?:^|\.)(?:encoder\.layer|layers)\.(\d+)\.")


def block_id(tensor_name: str) -> int | None:
    match = _BLOCK_RE.search(tensor_name)
    return int(match.group(1)) if match else None


def block_ids(names: tuple[str, ...] | list[str]) -> set[int]:
    return {b for b in (block_id(n) for n in names) if b is not None}


def final_norm(name: str) -> bool:
    return name.startswith("layernorm.")


def patch_embedding(name: str) -> bool:
    return name.startswith("embeddings.")


__all__ = [
    "Backbone",
    "IMAGE_SHAPE",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "MODEL_IDS",
    "block_id",
    "block_ids",
    "final_norm",
    "load_backbone",
    "patch_embedding",
]

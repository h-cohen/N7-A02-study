"""Linearization validity of weight perturbations (SPEC.md §7.2).

For a candidate ``theta_i = theta0 + sigma*S*eps_i`` the induced logit change is
compared with the first-order prediction ``sigma*J*eps_i``:

* exact ``Δz = z(theta_i) - z(theta0)`` (fixed Stage-1 head);
* linearized ``Δz_lin = jvp(fn, params, sigma*S*eps_i)`` with
  ``torch.func.jvp`` (forward-mode AD, fixed head).

Reported per candidate: argmax agreement of the *perturbed* logits
``z0 + Δz_lin`` with the exact perturbed logits, argmax agreement of the
``Δz`` vectors themselves, and the mean per-example cosine of ``Δz_lin`` vs
``Δz``.  Giso/Grel use the full backbone forward; Glast runs only the last
transformer block + final norm on the cached last-block inputs (or the full
forward with ``backend='full'``).

Forward AD is not implemented for the fused SDPA kernels, so the linearization
calls run under the SDPA math backend.  This changes the exact ``Δz`` by
~1e-4 versus the default kernel (verified against
``psv.evaluate.compute_logits``) but makes the exact and jvp forwards use the
same arithmetic.

The functional forward deliberately avoids ``torch.inference_mode`` (which
conflicts with forward-mode AD) but otherwise mirrors
``psv.backbone.Backbone.forward_features``: uint8 NHWC -> ImageNet-normalised
float tensors -> CLS after the final norm -> fixed head.
"""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import torch

from psv.backbone import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    Backbone,
)
from psv.data import CACHE_ROOT
from psv.evaluate import DEFAULT_BATCH_SIZE, SplitData, load_split_data
from psv.glast import GLAST_CACHE_ROOT, final_norm, last_block, open_cache
from psv.perturb import make_noise

#: Geometries supported by :func:`linearization_report`.
LINEARIZABLE_GEOMETRIES: tuple[str, ...] = ("Giso", "Grel", "Glast", "Gfirst", "Gmn")


@contextmanager
def _forward_ad_safe_attention():
    """Force the SDPA math backend; fused kernels lack forward AD support."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        ctx = sdpa_kernel(SDPBackend.MATH)
    except (ImportError, AttributeError):  # pragma: no cover - old torch
        ctx = nullcontext()
    with ctx:
        yield


def _normalize_uint8(backbone: Backbone, batch: np.ndarray) -> torch.Tensor:
    """uint8 NHWC -> normalised float tensor on the backbone device."""
    if batch.dtype != np.uint8:
        raise TypeError(f"expected uint8 images, got {batch.dtype}")
    if batch.ndim != 4 or batch.shape[-1] != 3:
        raise ValueError(f"expected (B, H, W, 3) uint8, got {batch.shape}")
    x = torch.from_numpy(np.ascontiguousarray(batch))
    x = x.to(backbone.device).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, device=backbone.device, dtype=torch.float32)
    std = torch.tensor(IMAGENET_STD, device=backbone.device, dtype=torch.float32)
    return (x - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)


def _pixels(backbone: Backbone, images, rows: np.ndarray) -> torch.Tensor:
    """uint8 NHWC -> normalised float tensor on the backbone device."""
    batch = np.asarray(images[np.asarray(rows, dtype=np.int64)])
    return _normalize_uint8(backbone, batch)


def _feature_output(out):
    hidden = getattr(out, "last_hidden_state", None)
    if hidden is None:
        if isinstance(out, (tuple, list)):
            hidden = out[0]
        else:
            raise TypeError("model forward returned no last_hidden_state")
    return hidden


def _parameter_dict(backbone: Backbone) -> dict[str, torch.Tensor]:
    return {name: param for name, param in backbone.model.named_parameters()}


def _direction(
    backbone: Backbone,
    index: int,
    sigma: float,
    *,
    geometry: str,
    master_seed: int,
    sign: int = 1,
) -> dict[str, torch.Tensor]:
    """``sign * sigma * S * eps_i`` for every model parameter (zeros outside)."""
    from psv.perturb import geometry_scales

    if sign not in (1, -1):
        raise ValueError(f"sign must be +1 or -1, got {sign!r}")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(f"sigma must be finite and >= 0, got {sigma!r}")
    scales = geometry_scales(backbone.master, geometry, master_seed=int(master_seed))
    out: dict[str, torch.Tensor] = {}
    for name, param in backbone.model.named_parameters():
        if name not in backbone.master:
            out[name] = torch.zeros_like(param, dtype=torch.float32)
            continue
        scale = float(scales[name])
        if scale == 0.0 or sigma == 0.0:
            out[name] = torch.zeros_like(param, dtype=torch.float32)
            continue
        eps = make_noise(
            int(master_seed),
            int(index),
            name,
            param.shape,
            device=param.device,
            dtype=torch.float32,
        )
        out[name] = (float(sign) * float(sigma) * scale) * eps
    return out


def _full_logit_fn(
    backbone: Backbone, W: np.ndarray, c: np.ndarray, pixels: torch.Tensor
) -> Callable[[Mapping[str, torch.Tensor]], torch.Tensor]:
    W_t = torch.as_tensor(W, dtype=torch.float32, device=backbone.device)
    c_t = torch.as_tensor(c, dtype=torch.float32, device=backbone.device)
    n = int(pixels.shape[0])
    kwargs: dict[str, object] = {"pixel_values": pixels}
    if backbone._mae_noise is not None:
        kwargs["noise"] = backbone._mae_noise.expand(n, -1)

    def fn(params: Mapping[str, torch.Tensor]) -> torch.Tensor:
        out = torch.func.functional_call(backbone.model, params, kwargs=kwargs)
        hidden = _feature_output(out)
        return hidden[:, 0].float() @ W_t.T + c_t

    return fn


def _lastblock_logit_fn(
    backbone: Backbone, W: np.ndarray, c: np.ndarray, hidden: torch.Tensor
) -> Callable[[Mapping[str, torch.Tensor]], torch.Tensor]:
    W_t = torch.as_tensor(W, dtype=torch.float32, device=backbone.device)
    c_t = torch.as_tensor(c, dtype=torch.float32, device=backbone.device)
    block_name, block = last_block(backbone.model)
    norm_name, norm = final_norm(backbone.model)

    def _slice(params: Mapping[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for name, value in params.items():
            if name.startswith(prefix + "."):
                out[name[len(prefix) + 1 :]] = value
            elif name == prefix:  # a direct parameter of the module itself
                out[name] = value
        return out

    def fn(params: Mapping[str, torch.Tensor]) -> torch.Tensor:
        out = torch.func.functional_call(
            block, _slice(params, block_name), (hidden,)
        )
        if isinstance(out, (tuple, list)):
            out = out[0]
        feats = torch.func.functional_call(
            norm, _slice(params, norm_name), (out,)
        )[:, 0].float()
        return feats @ W_t.T + c_t

    return fn


def _lastblock_hidden(
    backbone: Backbone,
    dataset: str,
    split: str,
    data: SplitData,
    limit: int,
    *,
    cache_root: Path | str = GLAST_CACHE_ROOT,
) -> torch.Tensor:
    cache = open_cache(backbone, dataset, split, data.rows, cache_root=cache_root)
    n = min(limit, len(cache))
    hidden = np.array(cache[:n], dtype=np.float32, copy=True)
    return torch.as_tensor(hidden, dtype=torch.float32, device=backbone.device)


def linearization_stats(
    z0: torch.Tensor,
    z_exact: torch.Tensor,
    z_linear: torch.Tensor,
) -> dict[str, float]:
    """Per-batch linearization statistics (SPEC §7.2 reporting quantities)."""
    for name, value in (("z0", z0), ("z_exact", z_exact), ("z_linear", z_linear)):
        if value.ndim != 2 or value.shape[1] < 2:
            raise ValueError(f"{name} must be (n, C>=2), got {tuple(value.shape)}")
    if not (z0.shape == z_exact.shape == z_linear.shape):
        raise ValueError("z0/z_exact/z_linear shape mismatch")
    exact = z_exact - z0
    linear = z_linear
    pred_exact = z_exact.argmax(dim=-1)
    pred_base = z0.argmax(dim=-1)
    pred_linear = (z0 + linear).argmax(dim=-1)

    num = (linear * exact).sum(dim=-1)
    den = linear.norm(dim=-1) * exact.norm(dim=-1)
    cos = torch.where(den > 0, num / den, torch.zeros_like(num))
    norm_ratio = torch.where(
        exact.norm(dim=-1) > 0,
        linear.norm(dim=-1) / exact.norm(dim=-1),
        torch.zeros_like(num),
    )
    return {
        "perturbed_argmax_agreement": float(
            (pred_linear == pred_exact).double().mean()
        ),
        "delta_argmax_agreement": float(
            (linear.argmax(dim=-1) == exact.argmax(dim=-1)).double().mean()
        ),
        "delta_cosine": float(cos.mean()),
        "delta_cosine_min": float(cos.min()),
        "norm_ratio": float(norm_ratio.mean()),
        "flip_rate_exact": float((pred_base != pred_exact).double().mean()),
        "flip_rate_linear": float((pred_base != pred_linear).double().mean()),
    }


@dataclass(frozen=True)
class LinearizationCandidate:
    """Per-candidate summary over all ``sel`` examples."""

    index: int
    sign: int
    sigma: float
    perturbed_argmax_agreement: float
    delta_argmax_agreement: float
    delta_cosine: float
    delta_cosine_min: float
    norm_ratio: float
    flip_rate_exact: float
    flip_rate_linear: float
    n_examples: int


def _aggregate(stats: list[dict[str, float]], weights: list[int]) -> dict[str, float]:
    total = float(sum(weights))
    keys = stats[0].keys()
    return {
        key: float(
            sum(s[key] * w for s, w in zip(stats, weights)) / max(total, 1e-12)
        )
        for key in keys
    }


def linearize_arrays(
    backbone: Backbone,
    W: np.ndarray,
    c: np.ndarray,
    *,
    images: np.ndarray | None = None,
    hidden: np.ndarray | torch.Tensor | None = None,
    geometry: str,
    sigma: float,
    master_seed: int,
    indices: Sequence[int],
    sign: int = 1,
    batch_size: int = 8,
) -> dict:
    """Linearization statistics on in-memory pixels or last-block hidden states.

    Exactly one of ``images`` (uint8 NHWC) or ``hidden`` (float, as cached by
    :mod:`psv.glast`) must be given.  ``hidden`` implies the last-block-only
    function used by the ``Glast`` cached backend.  This is the data-free entry
    point used by the tiny-model tests; :func:`linearization_report` wraps it
    with split loading.
    """
    if (images is None) == (hidden is None):
        raise ValueError("pass exactly one of images or hidden")
    indices_t = [int(i) for i in indices]
    if not indices_t:
        raise ValueError("indices must be non-empty")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    W32 = np.ascontiguousarray(np.asarray(W, dtype=np.float32))
    c32 = np.ascontiguousarray(np.asarray(c, dtype=np.float32))
    if W32.ndim != 2 or c32.shape != (W32.shape[0],):
        raise ValueError(f"bad head shapes W={W32.shape} c={c32.shape}")
    n = len(images) if images is not None else len(hidden)
    params = _parameter_dict(backbone)
    directions = {
        int(index): _direction(
            backbone,
            int(index),
            float(sigma),
            geometry=geometry,
            master_seed=int(master_seed),
            sign=sign,
        )
        for index in indices_t
    }
    per_candidate: dict[int, list[dict[str, float]]] = {i: [] for i in indices_t}
    weights: list[int] = []
    try:
        with _forward_ad_safe_attention():
            start = 0
            while start < n:
                stop = min(start + batch_size, n)
                if images is not None:
                    pixels = _normalize_uint8(backbone, np.asarray(images[start:stop]))
                    fn = _full_logit_fn(backbone, W32, c32, pixels)
                else:
                    block = torch.as_tensor(
                        np.asarray(hidden[start:stop], dtype=np.float32),
                        dtype=torch.float32,
                        device=backbone.device,
                    )
                    fn = _lastblock_logit_fn(backbone, W32, c32, block)
                with torch.no_grad():
                    z0 = fn(params)
                for index in indices_t:
                    direction = directions[index]
                    with torch.no_grad():
                        z_exact = fn(
                            {name: params[name] + direction[name] for name in params}
                        )
                    _, z_linear = torch.func.jvp(fn, (params,), (direction,))
                    per_candidate[index].append(
                        linearization_stats(z0, z_exact, z_linear)
                    )
                weights.append(stop - start)
                start = stop
    finally:
        backbone.restore()

    results: list[LinearizationCandidate] = []
    for index in indices_t:
        agg = _aggregate(per_candidate[index], weights)
        results.append(
            LinearizationCandidate(
                index=index,
                sign=sign,
                sigma=float(sigma),
                n_examples=int(n),
                **agg,
            )
        )
    keys = [
        "perturbed_argmax_agreement",
        "delta_argmax_agreement",
        "delta_cosine",
        "delta_cosine_min",
        "norm_ratio",
        "flip_rate_exact",
        "flip_rate_linear",
    ]
    return {
        "geometry": geometry,
        "sigma": float(sigma),
        "master_seed": int(master_seed),
        "sign": int(sign),
        "backend": "cached" if hidden is not None else "full",
        "n_examples": int(n),
        "n_candidates": len(results),
        "candidates": [r.__dict__ for r in results],
        "summary": _aggregate(
            [{key: getattr(r, key) for key in keys} for r in results],
            [1] * len(results),
        ),
    }


def linearization_report(
    backbone: Backbone,
    W: np.ndarray,
    c: np.ndarray,
    dataset: str,
    split: str,
    *,
    geometry: str,
    sigma: float,
    master_seed: int,
    indices: Sequence[int],
    sign: int = 1,
    backend: str = "auto",
    limit: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    cache_root: Path | str = CACHE_ROOT,
    glast_cache_root: Path | str = GLAST_CACHE_ROOT,
) -> dict:
    """Linearized vs exact ``Δz`` for each candidate on one split (SPEC §7.2).

    ``backend='auto'`` uses the cached last-block inputs for ``Glast`` and the
    full forward otherwise; ``backend='full'`` forces full forwards (used by
    the tiny-model tests) and ``backend='cached'`` requires ``Glast``.
    """
    from psv.perturb import GEOMETRIES

    if geometry not in GEOMETRIES:
        raise ValueError(f"unknown geometry {geometry!r}; expected {GEOMETRIES}")
    if backend not in ("auto", "full", "cached"):
        raise ValueError(f"backend must be auto/full/cached, got {backend!r}")
    if backend == "cached" and geometry != "Glast":
        raise ValueError("the cached backend is only valid for geometry 'Glast'")
    if sign not in (1, -1):
        raise ValueError(f"sign must be +1 or -1, got {sign!r}")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    indices_t = [int(i) for i in indices]
    if not indices_t:
        raise ValueError("indices must be non-empty")
    W32 = np.ascontiguousarray(np.asarray(W, dtype=np.float32))
    c32 = np.ascontiguousarray(np.asarray(c, dtype=np.float32))
    if W32.ndim != 2 or c32.shape != (W32.shape[0],):
        raise ValueError(f"bad head shapes W={W32.shape} c={c32.shape}")
    if W32.shape[1] != backbone.hidden_size:
        raise ValueError(
            f"head dim {W32.shape[1]} != backbone hidden size {backbone.hidden_size}"
        )

    data = load_split_data(dataset, split, cache_root=Path(cache_root))
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be >= 1 or None")
        n = min(int(limit), data.n)
    else:
        n = data.n
    use_cached = backend == "cached" or (backend == "auto" and geometry == "Glast")

    params = _parameter_dict(backbone)
    directions = {
        int(index): _direction(
            backbone,
            int(index),
            float(sigma),
            geometry=geometry,
            master_seed=int(master_seed),
            sign=sign,
        )
        for index in indices_t
    }
    hidden_all = (
        _lastblock_hidden(
            backbone, dataset, split, data, n, cache_root=glast_cache_root
        )
        if use_cached
        else None
    )

    per_candidate: dict[int, list[dict[str, float]]] = {i: [] for i in indices_t}
    weights: list[int] = []
    start = 0
    try:
        with _forward_ad_safe_attention():
            while start < n:
                stop = min(start + batch_size, n)
                if hidden_all is not None:
                    fn = _lastblock_logit_fn(
                        backbone, W32, c32, hidden_all[start:stop]
                    )
                else:
                    pixels = _pixels(backbone, data.images, data.rows[start:stop])
                    fn = _full_logit_fn(backbone, W32, c32, pixels)
                with torch.no_grad():
                    z0 = fn(params)
                for index in indices_t:
                    direction = directions[index]
                    with torch.no_grad():
                        z_exact = fn(
                            {name: params[name] + direction[name] for name in params}
                        )
                    _, z_linear = torch.func.jvp(fn, (params,), (direction,))
                    per_candidate[index].append(
                        linearization_stats(z0, z_exact, z_linear)
                    )
                weights.append(stop - start)
                start = stop
    finally:
        backbone.restore()

    results: list[LinearizationCandidate] = []
    for index in indices_t:
        agg = _aggregate(per_candidate[index], weights)
        results.append(
            LinearizationCandidate(
                index=index,
                sign=sign,
                sigma=float(sigma),
                n_examples=int(n),
                **agg,
            )
        )
    summary = _aggregate(
        [
            {
                "perturbed_argmax_agreement": r.perturbed_argmax_agreement,
                "delta_argmax_agreement": r.delta_argmax_agreement,
                "delta_cosine": r.delta_cosine,
                "delta_cosine_min": r.delta_cosine_min,
                "norm_ratio": r.norm_ratio,
                "flip_rate_exact": r.flip_rate_exact,
                "flip_rate_linear": r.flip_rate_linear,
            }
            for r in results
        ],
        [1] * len(results),
    )
    return {
        "geometry": geometry,
        "sigma": float(sigma),
        "master_seed": int(master_seed),
        "sign": int(sign),
        "dataset": dataset,
        "split": split,
        "backend": "cached" if use_cached else "full",
        "n_examples": int(n),
        "n_candidates": len(results),
        "candidates": [r.__dict__ for r in results],
        "summary": summary,
    }


__all__ = [
    "LINEARIZABLE_GEOMETRIES",
    "LinearizationCandidate",
    "linearization_report",
    "linearization_stats",
    "linearize_arrays",
]

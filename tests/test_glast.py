"""Last-block activation cache and cached Glast backend (SPEC §6.3, §12).

Tiny-GPU checks: the cache reproduces the full-forward CLS at sigma=0 (fp32
cache: <=1e-3; fp16 cache: report max-abs-diff and argmax agreement), perturbed
cached logits track the full-forward Glast delta-logits (cosine >= 0.99),
determinism, and pass-1 resumability through the cached backend.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import torch

from psv.backbone import load_backbone
from psv.data import cache_rows, load_split_set, open_cache_memmap
from psv.evaluate import TwoPassEvaluator, compute_logits, load_split_data
from psv.glast import (
    CachedGlastBackend,
    build_cache,
    cache_file,
    disk_usage,
    final_norm,
    last_block,
    open_cache,
    sequence_length,
)
from psv.perturb import Perturber

GPU_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA GPU"
)
SEL_SPLIT = "sel_50"
VAL_SPLIT = "sel_200"
SIGMA = 5e-3


def _head(dim: int = 768, classes: int = 2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    W = rng.normal(scale=2.0 / np.sqrt(dim), size=(classes, dim)).astype(np.float32)
    c = rng.normal(scale=0.1, size=(classes,)).astype(np.float32)
    return W, c


@lru_cache(maxsize=None)
def _rows(split: str) -> np.ndarray:
    split_set = load_split_set("waterbirds")
    return cache_rows("waterbirds", "train", split_set.indices(split))


@lru_cache(maxsize=None)
def _images() -> np.memmap:
    return open_cache_memmap("waterbirds", "train")


@pytest.fixture(scope="module")
def dino() -> object:
    return load_backbone("dinov2-base", device="cuda")


@pytest.fixture(scope="module")
def mae() -> object:
    return load_backbone("vit-mae-base", device="cuda")


@pytest.fixture(scope="module")
def caches(tmp_path_factory, dino, mae) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("glastcache")
    roots = {
        "dinov2_f16": base / "dinov2_f16",
        "dinov2_f32": base / "dinov2_f32",
        "mae_f16": base / "mae_f16",
    }
    images, sel50, sel200 = _images(), _rows(SEL_SPLIT), _rows(VAL_SPLIT)
    build_cache(
        dino, "waterbirds", SEL_SPLIT, images, sel50,
        cache_root=roots["dinov2_f16"], dtype=np.float16, batch_size=50, chunk_size=16,
    )
    build_cache(
        dino, "waterbirds", VAL_SPLIT, images, sel200,
        cache_root=roots["dinov2_f16"], dtype=np.float16, batch_size=50, chunk_size=64,
    )
    build_cache(
        dino, "waterbirds", SEL_SPLIT, images, sel50,
        cache_root=roots["dinov2_f32"], dtype=np.float32, batch_size=50,
    )
    build_cache(
        mae, "waterbirds", SEL_SPLIT, images, sel50,
        cache_root=roots["mae_f16"], dtype=np.float16, batch_size=50,
    )
    build_cache(
        mae, "waterbirds", VAL_SPLIT, images, sel200,
        cache_root=roots["mae_f16"], dtype=np.float16, batch_size=50,
    )
    return roots


def _backend(backbone, root: Path, split: str = SEL_SPLIT) -> CachedGlastBackend:
    backend = CachedGlastBackend(backbone, "waterbirds", cache_root=root)
    backend.bind_split(split, _rows(split))
    return backend


def _full_logits(backbone, split: str = SEL_SPLIT) -> np.ndarray:
    W, c = _head(backbone.hidden_size)
    data = load_split_data("waterbirds", split)
    return compute_logits(
        backbone, W, c, data.images, data.rows, batch_size=50, sleep_s=0.0
    )


def _cached_logits(backbone, root: Path, split: str = SEL_SPLIT) -> np.ndarray:
    W, c = _head(backbone.hidden_size)
    data = load_split_data("waterbirds", split)
    backend = _backend(backbone, root, split)
    return compute_logits(
        backbone, W, c, data.images, data.rows,
        batch_size=50, sleep_s=0.0, backend=backend, split=split,
    )


def _evaluator(
    backbone,
    tmp_path: Path,
    cache_root: Path,
    *,
    geometry: str = "Glast",
    backend: str = "auto",
    sigma: float = 0.0,
    shard_size: int = 64,
) -> TwoPassEvaluator:
    W, c = _head(backbone.hidden_size)
    return TwoPassEvaluator(
        backbone,
        W,
        c,
        "waterbirds",
        geometry,
        sigma,
        0,
        sel_split=SEL_SPLIT,
        val_split=VAL_SPLIT,
        batch_size=50,
        shard_size=shard_size,
        sleep_s=0.0,
        backend=backend,
        glast_cache_root=cache_root,
        run_root=tmp_path,
    )


def test_last_block_resolution(dino, mae) -> None:
    for backbone, block_name in ((dino, "encoder.layer.11"), (mae, "layers.11")):
        name, module = last_block(backbone.model)
        assert name == block_name
        assert isinstance(module, torch.nn.Module)
        assert final_norm(backbone.model)[0] == "layernorm"
        expected = (224 // int(backbone.model.config.patch_size)) ** 2 + 1
        assert sequence_length(backbone.model) == expected
    assert sequence_length(dino.model) == 257
    assert sequence_length(mae.model) == 197


@GPU_ONLY
def test_cache_manifest_validation_and_resume(dino, caches, tmp_path) -> None:
    root = caches["dinov2_f16"]
    manifest = json.loads((root / "dinov2-base" / "manifest.json").read_text())
    entry = manifest["entries"][f"waterbirds_{SEL_SPLIT}"]
    assert entry["complete"] is True
    assert entry["dtype"] == "float16"
    assert entry["count"] == len(_rows(SEL_SPLIT))
    assert entry["shape"] == [len(_rows(SEL_SPLIT)), 257, 768]
    assert entry["rows_sha256"]
    assert entry["chunks_done"] == entry["chunks_total"]
    assert cache_file("dinov2-base", "waterbirds", SEL_SPLIT, root).exists()
    assert disk_usage("dinov2-base", root) > entry["count"] * 257 * 768

    mm = open_cache(dino, "waterbirds", SEL_SPLIT, _rows(SEL_SPLIT), cache_root=root)
    assert isinstance(mm, np.memmap) and mm.dtype == np.float16
    assert mm.shape == (len(_rows(SEL_SPLIT)), 257, 768)
    assert np.isfinite(np.asarray(mm[:2], dtype=np.float32)).all()

    # A rebuilt cache is a no-op (returns the completed entry).
    again = build_cache(
        dino, "waterbirds", SEL_SPLIT, _images(), _rows(SEL_SPLIT), cache_root=root
    )
    assert again["complete"] is True and again["chunks_done"] == entry["chunks_done"]

    # Split rows that differ from the cached ones are refused.
    with pytest.raises(ValueError):
        open_cache(
            dino, "waterbirds", SEL_SPLIT, _rows(SEL_SPLIT)[:-1], cache_root=root
        )
    with pytest.raises(FileNotFoundError):
        open_cache(dino, "waterbirds", "test", _rows(SEL_SPLIT), cache_root=root)

    # Interrupted build resumes and matches a from-scratch build bitwise.
    resume_root = tmp_path / "resume"
    chunk_size = 16
    first = build_cache(
        dino, "waterbirds", SEL_SPLIT, _images(), _rows(SEL_SPLIT),
        cache_root=resume_root, chunk_size=chunk_size, max_chunks=1,
    )
    assert first["complete"] is False and first["chunks_done"] == 1
    resumed = build_cache(
        dino, "waterbirds", SEL_SPLIT, _images(), _rows(SEL_SPLIT),
        cache_root=resume_root, chunk_size=chunk_size,
    )
    assert resumed["complete"] is True
    assert resumed["chunks_done"] == resumed["chunks_total"] == entry["chunks_total"]
    a = open_cache(
        dino, "waterbirds", SEL_SPLIT, _rows(SEL_SPLIT), cache_root=resume_root
    )
    b = open_cache(dino, "waterbirds", SEL_SPLIT, _rows(SEL_SPLIT), cache_root=root)
    assert np.array_equal(np.asarray(a), np.asarray(b))


@GPU_ONLY
def test_sigma_zero_matches_full_forward(dino, caches, capsys) -> None:
    full = _full_logits(dino)

    exact = _cached_logits(dino, caches["dinov2_f32"])
    exact_diff = float(np.max(np.abs(exact - full)))
    assert exact_diff <= 1e-3, exact_diff
    assert np.array_equal(exact.argmax(axis=1), full.argmax(axis=1))

    fp16 = _cached_logits(dino, caches["dinov2_f16"])
    fp16_diff = float(np.max(np.abs(fp16 - full)))
    fp16_argmax = float((fp16.argmax(axis=1) == full.argmax(axis=1)).mean())
    with capsys.disabled():
        print(
            f"\n[glast] sigma=0 fp32 cache max|dz|={exact_diff:.3e} "
            f"argmax=100.0%; fp16 cache max|dz|={fp16_diff:.3e} "
            f"argmax={100.0 * fp16_argmax:.3f}%"
        )
    assert fp16_argmax >= 0.999, fp16_argmax
    assert fp16_diff < 0.05


@GPU_ONLY
def test_perturbed_cached_matches_full_glast(dino, caches, capsys) -> None:
    W, c = _head(dino.hidden_size)
    data = load_split_data("waterbirds", SEL_SPLIT)
    backend = _backend(dino, caches["dinov2_f16"])
    perturber = Perturber(dino.model, dino.master, geometry="Glast", master_seed=0)
    cosines: list[float] = []
    try:
        base_full = _full_logits(dino)
        base_cached = _cached_logits(dino, caches["dinov2_f16"])
        for index, sign in ((0, 1), (0, -1), (3, 1), (2, -1)):
            perturber.apply(index, SIGMA)
            z_full = compute_logits(
                dino, W, c, data.images, data.rows, batch_size=50, sleep_s=0.0
            )
            z_cached = compute_logits(
                dino, W, c, data.images, data.rows, batch_size=50, sleep_s=0.0,
                backend=backend, split=SEL_SPLIT,
            )
            delta_full = (z_full - base_full).ravel()
            delta_cached = (z_cached - base_cached).ravel()
            cosine = float(
                delta_full @ delta_cached
                / max(np.linalg.norm(delta_full) * np.linalg.norm(delta_cached), 1e-30)
            )
            cosines.append(cosine)
            assert not np.array_equal(z_cached, base_cached)
    finally:
        perturber.restore()
    with capsys.disabled():
        print(f"\n[glast] perturbed delta-logit cosines: {[round(x, 6) for x in cosines]}")
    assert min(cosines) >= 0.99, cosines


@GPU_ONLY
def test_cached_backend_deterministic_and_auto_selected(dino, caches, tmp_path) -> None:
    first = _evaluator(dino, tmp_path / "a", caches["dinov2_f16"], sigma=1e-3)
    second = _evaluator(dino, tmp_path / "b", caches["dinov2_f16"], sigma=1e-3)
    assert first.backend_name == "cached" and first.backend is not None
    assert np.array_equal(first.base_logits(SEL_SPLIT), second.base_logits(SEL_SPLIT))
    z1 = first.candidate_logits(2, -1, SEL_SPLIT)
    z2 = second.candidate_logits(2, -1, SEL_SPLIT)
    assert np.array_equal(z1, z2)
    for name, param in first.perturber.params.items():
        assert torch.equal(param.detach(), first.perturber.master[name]), name

    full = _evaluator(
        dino, tmp_path / "full", caches["dinov2_f16"], backend="full", sigma=1e-3
    )
    assert full.backend_name == "full" and full.backend is None
    with pytest.raises(ValueError):
        _evaluator(
            dino, tmp_path / "bad", caches["dinov2_f16"], geometry="Giso", backend="cached"
        )


@GPU_ONLY
def test_pass1_cached_resumable(dino, caches, tmp_path) -> None:
    root = caches["dinov2_f16"]
    n_pairs = 2
    first = _evaluator(dino, tmp_path / "resume", root, sigma=1e-3, shard_size=2)
    partial = first.run_pass1(n_pairs, stop_after_shards=1)
    assert not partial.complete and partial.n_computed == 1
    before = np.load(first.shard_path(0))["sel_logits"].copy()

    second = _evaluator(dino, tmp_path / "resume", root, sigma=1e-3, shard_size=2)
    resumed = second.run_pass1(n_pairs)
    assert resumed.complete and resumed.n_skipped == 1 and resumed.n_computed == 1
    assert np.array_equal(before, np.load(second.shard_path(0))["sel_logits"])

    fresh = _evaluator(dino, tmp_path / "fresh", root, sigma=1e-3, shard_size=2)
    reference = fresh.run_pass1(n_pairs)
    assert reference.complete
    for shard in range(resumed.n_shards):
        a = np.load(second.shard_path(shard))
        b = np.load(fresh.shard_path(shard))
        assert np.array_equal(a["indices"], b["indices"])
        assert np.array_equal(a["signs"], b["signs"])
        assert np.array_equal(a["sel_logits"], b["sel_logits"])
        assert np.array_equal(a["rewards"], b["rewards"])


@GPU_ONLY
def test_mae_cached_matches_full(mae, caches, capsys) -> None:
    full = _full_logits(mae)
    cached = _cached_logits(mae, caches["mae_f16"])
    diff = float(np.max(np.abs(cached - full)))
    agreement = float((cached.argmax(axis=1) == full.argmax(axis=1)).mean())
    with capsys.disabled():
        print(
            f"\n[glast] MAE-B sigma=0 fp16 cache max|dz|={diff:.3e} "
            f"argmax={100.0 * agreement:.3f}%"
        )
    assert agreement >= 0.999 and diff < 0.05

    W, c = _head(mae.hidden_size)
    data = load_split_data("waterbirds", SEL_SPLIT)
    backend = _backend(mae, caches["mae_f16"])
    perturber = Perturber(mae.model, mae.master, geometry="Glast", master_seed=0)
    try:
        base_full = _full_logits(mae)
        base_cached = _cached_logits(mae, caches["mae_f16"])
        perturber.apply(0, SIGMA)
        z_full = compute_logits(
            mae, W, c, data.images, data.rows, batch_size=50, sleep_s=0.0
        )
        z_cached = compute_logits(
            mae, W, c, data.images, data.rows, batch_size=50, sleep_s=0.0,
            backend=backend, split=SEL_SPLIT,
        )
        delta_full = (z_full - base_full).ravel()
        delta_cached = (z_cached - base_cached).ravel()
        cosine = float(
            delta_full @ delta_cached
            / max(np.linalg.norm(delta_full) * np.linalg.norm(delta_cached), 1e-30)
        )
    finally:
        perturber.restore()
    with capsys.disabled():
        print(f"[glast] MAE-B perturbed delta-logit cosine={cosine:.6f}")
    assert cosine >= 0.99, cosine

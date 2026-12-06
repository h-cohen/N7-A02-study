"""Extract theta0 CLS features to ``/data/hadar/radnopt-ssl/features/<model>/``.

Covers the split-file splits (Waterbirds train/val/test/sel family; FMoW
train/id_val/id_test/test/sel) and writes fp32 ``<dataset>_<split>.npy``.
Test splits are read only through ``SplitSet.test_indices`` with the fixed
frozen hash below (feature extraction is not an LP/selection path).

Usage (long: launch with nohup, one idle GPU):
  CUDA_VISIBLE_DEVICES=0 nohup scripts/run.sh scripts/extract_features.py \
      --batch-size 256 > /data/hadar/radnopt-ssl/extract.log 2>&1 &
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from psv.backbone import load_backbone
from psv.data import cache_rows, load_split_set, open_cache_memmap

FEATURE_ROOT = Path("/data/hadar/radnopt-ssl/features")
FROZEN_HASH = hashlib.sha256(b"psv-p0-feature-extraction-v1").hexdigest()

# (output split name, split-file key, uint8 cache key)
DATASET_SPLITS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "waterbirds": (
        ("train", "train", "train"),
        ("val", "val", "val"),
        ("test", "test", "test"),
        ("sel", "sel", "train"),
        ("sel_50", "sel_50", "train"),
        ("sel_200", "sel_200", "train"),
    ),
    "fmow": (
        ("train", "train", "train"),
        ("id_val", "val", "id_val"),
        ("id_test", "id_test", "id_test"),
        ("test", "test", "test"),
        ("sel", "sel", "train"),
    ),
}
TEST_SPLITS = frozenset({"test", "id_test"})


def _indices(split_set, split_key: str) -> np.ndarray:
    if split_key in TEST_SPLITS:
        return split_set.test_indices(FROZEN_HASH, split_key)
    return split_set.indices(split_key)


def extract_model(
    model_name: str,
    datasets: list[str],
    *,
    batch_size: int,
    bf16: bool,
    overwrite: bool,
) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("feature extraction requires a CUDA GPU")
    backbone = load_backbone(model_name, device=device)
    out_dir = FEATURE_ROOT / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{model_name}] {backbone.cls_choice}", flush=True)

    total_images = 0
    total_seconds = 0.0
    for dataset in datasets:
        split_set = load_split_set(dataset)
        for out_name, split_key, cache_key in DATASET_SPLITS[dataset]:
            target = out_dir / f"{dataset}_{out_name}.npy"
            if target.exists() and not overwrite:
                print(f"[{model_name}] skip existing {target}", flush=True)
                continue
            indices = _indices(split_set, split_key)
            rows = cache_rows(dataset, cache_key, indices)
            cache = open_cache_memmap(dataset, cache_key)
            start = time.perf_counter()
            features = backbone.extract(
                cache, rows, batch_size=batch_size, bf16=bf16
            )
            elapsed = time.perf_counter() - start
            assert features.shape == (len(indices), backbone.hidden_size)
            assert features.dtype == np.float32 and np.isfinite(features).all()
            np.save(target, features)
            meta = {
                "model": model_name,
                "checkpoint_id": backbone.checkpoint_id,
                "cls_choice": backbone.cls_choice,
                "dataset": dataset,
                "split": out_name,
                "split_key": split_key,
                "cache_key": cache_key,
                "split_sha256": split_set.sha256(split_key),
                "frozen_config_hash": FROZEN_HASH,
                "n": int(len(indices)),
                "dim": int(features.shape[1]),
                "dtype": "float32",
                "batch_size": batch_size,
                "bf16_autocast": bf16,
                "elapsed_s": round(elapsed, 3),
                "images_per_s": round(len(indices) / max(elapsed, 1e-9), 2),
            }
            target.with_suffix(".json").write_text(
                json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8"
            )
            total_images += len(indices)
            total_seconds += elapsed
            print(
                f"[{model_name}] {dataset}/{out_name}: n={len(indices)} "
                f"dim={features.shape[1]} {meta['images_per_s']} img/s "
                f"({elapsed:.1f}s) -> {target}",
                flush=True,
            )

    if total_seconds > 0:
        print(
            f"[{model_name}] TOTAL {total_images} images in {total_seconds:.1f}s "
            f"= {total_images / total_seconds:.2f} images/s",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", nargs="+", default=["dinov2-base", "vit-mae-base"]
    )
    parser.add_argument(
        "--datasets", nargs="+", default=["waterbirds", "fmow"], choices=list(DATASET_SPLITS)
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for model_name in args.models:
        extract_model(
            model_name,
            args.datasets,
            batch_size=args.batch_size,
            bf16=args.bf16,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()

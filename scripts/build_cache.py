"""Decode every WILDS image once to uint8 224x224x3 memmaps.

Outputs (under ``/data/hadar/radnopt-ssl/cache`` by default):
  <dataset>/<wilds split>.u8   uint8 memmap, shape (N, 224, 224, 3)
  <dataset>/manifest.json      count, shape, index order and its sha256

Preprocessing is the project-wide eval recipe: resize 256 bicubic ->
center crop 224.  Rows are stored in ascending official WILDS dataset index
order for the split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from psv.data import (
    CACHE_ROOT,
    SUPPORTED_DATASETS,
    cache_dir,
    cache_file,
    eval_transform,
    load_official_dataset,
)

_IMAGE_SHAPE = (224, 224, 3)
_WORKER_DATASET: Any = None
_WORKER_TRANSFORM: Any = None


def _sha256_indices(indices: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(indices, dtype="<i8").tobytes()
    ).hexdigest()


def _init_worker() -> None:
    # Fork inherits _WORKER_DATASET/_WORKER_TRANSFORM from the parent; passing
    # the WILDS dataset as an initarg would pickle its large metadata tables.
    pass


def _decode(task: tuple[int, int]) -> tuple[int, np.ndarray]:
    row, dataset_index = task
    image = _WORKER_DATASET.get_input(int(dataset_index))
    array = np.asarray(_WORKER_TRANSFORM(image), dtype=np.uint8)
    if array.shape != _IMAGE_SHAPE:
        raise RuntimeError(
            f"decoded image {dataset_index} has shape {array.shape}, expected {_IMAGE_SHAPE}"
        )
    return row, np.ascontiguousarray(array)


def _image_path(dataset: str, ds: Any, dataset_index: int) -> Path:
    if dataset == "waterbirds":
        return Path(ds.data_dir) / str(ds._input_array[int(dataset_index)])
    if dataset == "fmow":
        original = int(ds.full_idxs[int(dataset_index)])
        return Path(ds.data_dir) / "images" / f"rgb_img_{original}.png"
    raise ValueError(dataset)


def _split_indices(ds: Any, split: str) -> np.ndarray:
    indices = np.flatnonzero(np.asarray(ds.split_array) == ds.split_dict[split])
    indices = np.asarray(indices, dtype=np.int64)
    assert indices.size > 0, split
    assert np.all(np.diff(indices) > 0), split
    return indices


def _check_images(dataset: str, ds: Any, indices: np.ndarray) -> int:
    missing = [
        int(i) for i in indices if not _image_path(dataset, ds, int(i)).is_file()
    ]
    if missing:
        print(
            f"  missing {len(missing)}/{len(indices)} image files, first: {missing[:5]}",
            flush=True,
        )
    else:
        print(f"  all {len(indices)} image files present", flush=True)
    return len(missing)


def _build_split(
    dataset: str,
    ds: Any,
    split: str,
    indices: np.ndarray,
    cache_root: Path,
    workers: int,
    overwrite: bool,
) -> dict[str, Any]:
    path = cache_file(dataset, split, cache_root)
    count = int(len(indices))
    shape = (count, *_IMAGE_SHAPE)
    entry: dict[str, Any] = {
        "file": path.name,
        "count": count,
        "shape": list(shape),
        "dtype": "uint8",
        "index_sha256": _sha256_indices(indices),
        "index_order": indices.tolist(),
    }
    expected_bytes = int(np.prod(shape, dtype=np.int64))
    if path.is_file() and path.stat().st_size == expected_bytes and not overwrite:
        print(f"  {split}: cache exists ({count} images), skipping", flush=True)
        return entry

    print(f"  {split}: decoding {count} images -> {path}", flush=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    mm = np.memmap(tmp, dtype=np.uint8, mode="w+", shape=shape)
    start = time.time()
    ctx = mp.get_context("fork")
    global _WORKER_DATASET, _WORKER_TRANSFORM
    _WORKER_DATASET = ds
    _WORKER_TRANSFORM = eval_transform()
    tasks: Iterable[tuple[int, int]] = enumerate(int(i) for i in indices)
    with ctx.Pool(processes=workers, initializer=_init_worker) as pool:
        for done, (row, array) in enumerate(
            pool.imap_unordered(_decode, tasks, chunksize=64), start=1
        ):
            mm[row] = array
            if done % 5_000 == 0 or done == count:
                elapsed = time.time() - start
                print(
                    f"    {done}/{count} ({done / elapsed:.1f} img/s)",
                    flush=True,
                )
    mm.flush()
    del mm
    os.replace(tmp, path)
    print(f"  {split}: wrote {path} in {time.time() - start:.1f}s", flush=True)
    return entry


def build_dataset(
    dataset: str,
    cache_root: Path,
    workers: int,
    overwrite: bool,
) -> dict[str, Any]:
    print(f"[{dataset}] loading official WILDS loader", flush=True)
    ds = load_official_dataset(dataset)
    target = cache_dir(dataset, cache_root)
    target.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "dataset": dataset,
        "version": str(ds.version),
        "dtype": "uint8",
        "image_shape": list(_IMAGE_SHAPE),
        "preprocessing": "resize256-bicubic + centercrop224",
        "row_order": "ascending official WILDS dataset index",
        "splits": {},
    }
    missing_total = 0
    for split in ds.split_dict:
        indices = _split_indices(ds, split)
        print(f"[{dataset}] split {split!r}: {len(indices)} images", flush=True)
        missing_total += _check_images(dataset, ds, indices)
        manifest["splits"][split] = _build_split(
            dataset, ds, split, indices, cache_root, workers, overwrite
        )
    if missing_total:
        raise SystemExit(
            f"[{dataset}] {missing_total} image files are missing; cache not finalized"
        )
    manifest_path = target / "manifest.json"
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)
    print(f"[{dataset}] wrote {manifest_path}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datasets",
        nargs="*",
        default=None,
        choices=list(SUPPORTED_DATASETS),
    )
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.workers <= 32:
        parser.error("--workers must be in [1, 32]")
    for dataset in args.datasets or list(SUPPORTED_DATASETS):
        build_dataset(
            dataset,
            cache_root=args.cache_root,
            workers=args.workers,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()

"""Official WILDS loaders, Phase-0 split construction, and uint8 cache access.

Data root and cache root are fixed by the project decisions
(``/data/hadar/radnopt-ssl``).  Split files under ``splits/`` store dataset
indices in the official WILDS dataset index space (0 .. len(dataset)-1) and a
sha256 per split plus a content hash.

Test splits are only reachable through :meth:`SplitSet.test_indices`, which
requires a frozen config hash.  Training/selection paths use
:meth:`SplitSet.indices` and therefore cannot read test indices by accident.
"""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import pandas as pd

DATA_ROOT = Path("/data/hadar/radnopt-ssl/data")
CACHE_ROOT = Path("/data/hadar/radnopt-ssl/cache")
SPLITS_DIR = Path(__file__).resolve().parents[2] / "splits"
SEED = 0

SUPPORTED_DATASETS = ("waterbirds", "fmow")
WATERBIRDS_SEL_SIZE = 1_000
FMOW_SEL_SIZE = 5_000
WATERBIRDS_NESTED_SEL = (50, 200, 1_000)
_TEST_SPLITS = frozenset({"test", "id_test"})
_CACHE_IMAGE_SHAPE = (224, 224, 3)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class DatasetInfo:
    """Labels, group/region ids, and official split sizes for one dataset."""

    name: str
    version: str
    labels: np.ndarray
    group_ids: np.ndarray
    group_names: tuple[str, ...]
    num_classes: int
    official_sizes: Mapping[str, int]


@dataclass(frozen=True)
class SplitSet:
    """Deterministic Phase-0 split indices for one dataset.

    ``indices`` refuses test splits; ``test_indices`` requires a frozen config
    hash of the form produced by ``psv.config`` (sha256 hex).
    """

    dataset: str
    seed: int
    version: str
    selection: Mapping[str, Any]
    _splits: Mapping[str, np.ndarray]
    _sha256: Mapping[str, str]

    @property
    def split_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._splits))

    def indices(self, name: str) -> np.ndarray:
        """Return indices for a non-test split (train/val/sel/...)."""
        if name in _TEST_SPLITS:
            raise PermissionError(
                f"test split {name!r} is guarded; use test_indices(frozen_config_hash)"
            )
        if name not in self._splits:
            raise KeyError(f"unknown split {name!r}; have {self.split_names}")
        return self._splits[name]

    def test_indices(self, frozen_config_hash: str, split: str = "test") -> np.ndarray:
        """Return test indices; requires a frozen config sha256."""
        _require_frozen_hash(frozen_config_hash)
        if split not in _TEST_SPLITS:
            raise KeyError(f"{split!r} is not a guarded test split; use indices()")
        if split not in self._splits:
            raise KeyError(f"{self.dataset} has no split {split!r}")
        return self._splits[split]

    def sha256(self, name: str) -> str:
        if name not in self._sha256:
            raise KeyError(f"unknown split {name!r}")
        return self._sha256[name]


def _require_frozen_hash(value: object) -> None:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise PermissionError(
            "test access requires a frozen_config_hash (64 lowercase hex chars)"
        )


def _sha256_indices(indices: np.ndarray) -> str:
    arr = np.ascontiguousarray(indices, dtype="<i8")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@contextmanager
def _iso8601_fallback() -> Iterator[None]:
    """Parse the mixed-precision FMoW timestamps as ISO8601.

    WILDS 2.0.1 calls ``pd.to_datetime`` without a format on FMoW timestamps
    such as ``...:56.643Z`` and ``...:56Z``; pandas >= 2 infers one format and
    then rejects the other.  The fallback parses each value as ISO8601, which
    yields the same timestamps (verified against the official split sizes).
    """

    original = pd.to_datetime

    def patched(*args: Any, **kwargs: Any) -> Any:
        try:
            return original(*args, **kwargs)
        except (ValueError, TypeError):
            kwargs = dict(kwargs)
            kwargs.pop("format", None)
            return original(*args, format="ISO8601", **kwargs)

    pd.to_datetime = patched
    try:
        yield
    finally:
        pd.to_datetime = original


@lru_cache(maxsize=len(SUPPORTED_DATASETS))
def load_official_dataset(name: str):
    """Load a WILDS dataset once per process (no download)."""
    if name not in SUPPORTED_DATASETS:
        raise ValueError(f"unsupported dataset {name!r}; expected {SUPPORTED_DATASETS}")
    from wilds import get_dataset

    if name == "fmow":
        with _iso8601_fallback():
            return get_dataset(dataset=name, root_dir=str(DATA_ROOT), download=False)
    return get_dataset(dataset=name, root_dir=str(DATA_ROOT), download=False)


def load_dataset_info(name: str) -> DatasetInfo:
    """Return labels, group/region ids, and official split sizes."""
    ds = load_official_dataset(name)
    labels = np.asarray(ds.y_array.numpy(), dtype=np.int64)
    n = len(ds)
    assert labels.shape == (n,), (name, labels.shape, n)

    if name == "waterbirds":
        fields = list(ds.metadata_fields)
        metadata = np.asarray(ds.metadata_array.numpy(), dtype=np.int64)
        background = metadata[:, fields.index("background")]
        y = metadata[:, fields.index("y")]
        group_ids = background * 2 + y
        group_names = (
            "landbird_on_land",
            "waterbird_on_land",
            "landbird_on_water",
            "waterbird_on_water",
        )
        assert np.array_equal(y, labels)
    else:
        fields = list(ds.metadata_fields)
        metadata = np.asarray(ds.metadata_array.numpy(), dtype=np.int64)
        group_ids = metadata[:, fields.index("region")]
        group_names = tuple(str(x) for x in ds._metadata_map["region"])
        assert len(group_names) == 6, group_names
        assert group_ids.min() == 0 and group_ids.max() == len(group_names) - 1

    assert group_ids.shape == (n,), (name, group_ids.shape, n)
    official_sizes = {
        split: int((np.asarray(ds.split_array) == value).sum())
        for split, value in ds.split_dict.items()
    }
    return DatasetInfo(
        name=name,
        version=str(ds.version),
        labels=labels,
        group_ids=np.asarray(group_ids, dtype=np.int64),
        group_names=group_names,
        num_classes=int(ds.n_classes),
        official_sizes=official_sizes,
    )


def _official_indices(name: str, split: str) -> np.ndarray:
    ds = load_official_dataset(name)
    if split not in ds.split_dict:
        raise KeyError(f"{name} has no official split {split!r}; have {ds.split_dict}")
    indices = np.flatnonzero(np.asarray(ds.split_array) == ds.split_dict[split])
    indices = np.asarray(indices, dtype=np.int64)
    assert indices.size == int((np.asarray(ds.split_array) == ds.split_dict[split]).sum())
    assert np.all(np.diff(indices) > 0)
    return indices


def _shuffled(array: np.ndarray, seed_parts: list[int]) -> np.ndarray:
    rng = np.random.default_rng(seed_parts)
    return np.asarray(array, dtype=np.int64)[rng.permutation(len(array))]


def _priority_take(arrays: list[np.ndarray], k: int) -> np.ndarray:
    """Take ``k`` items, proportionally to stratum size, with nested prefixes.

    Item ``j`` of a stratum with ``m`` items gets priority ``(j + 0.5) / m``;
    taking the ``k`` smallest priorities gives every stratum a count within one
    example of ``k * m / sum(m)`` and makes all prefixes nested.
    """
    if k < 0:
        raise ValueError(k)
    nonempty = [np.asarray(a, dtype=np.int64) for a in arrays if len(a)]
    if k == 0 or not nonempty:
        return np.empty(0, dtype=np.int64)
    total = sum(len(a) for a in nonempty)
    if k > total:
        raise ValueError(f"cannot take {k} from {total} items")
    priorities = np.concatenate(
        [(np.arange(len(a), dtype=np.float64) + 0.5) / len(a) for a in nonempty]
    )
    groups = np.concatenate(
        [np.full(len(a), i, dtype=np.int64) for i, a in enumerate(nonempty)]
    )
    order = np.lexsort((groups, priorities))
    flat = np.concatenate(nonempty)
    return flat[order[:k]]


def _largest_remainder(counts: np.ndarray, total: int) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.int64)
    if total < 0 or total > int(counts.sum()):
        raise ValueError((total, int(counts.sum())))
    raw = counts * (total / counts.sum())
    allocation = np.floor(raw).astype(np.int64)
    short = total - int(allocation.sum())
    order = np.argsort(-(raw - allocation), kind="stable")
    allocation[order[:short]] += 1
    assert int(allocation.sum()) == total
    assert np.all(allocation <= counts)
    return allocation


def _waterbirds_splits(info: DatasetInfo, seed: int) -> SplitSet:
    train = _official_indices("waterbirds", "train")
    val = _official_indices("waterbirds", "val")
    test = _official_indices("waterbirds", "test")
    assert len(train) == 4795, len(train)

    group_arrays = []
    for group in range(len(info.group_names)):
        members = train[info.group_ids[train] == group]
        group_arrays.append(_shuffled(members, [seed, 10 + group]))

    # One global proportional order; every prefix is group-stratified.
    ordered = _priority_take(group_arrays, WATERBIRDS_SEL_SIZE)
    assert len(ordered) == WATERBIRDS_SEL_SIZE
    sel = np.sort(ordered)
    splits: dict[str, np.ndarray] = {
        "sel": sel,
        "train": np.setdiff1d(train, sel, assume_unique=True),
        "val": val,
        "test": test,
    }
    for size in WATERBIRDS_NESTED_SEL:
        nested = np.sort(ordered[:size])
        assert len(nested) == size
        splits[f"sel_{size}"] = nested
    assert np.array_equal(splits["sel_1000"], splits["sel"])

    selection = {
        "method": "group_stratified_nested_systematic",
        "n_sel": WATERBIRDS_SEL_SIZE,
        "nested_sel_sizes": list(WATERBIRDS_NESTED_SEL),
        "group_field": "background_then_y",
        "group_names": list(info.group_names),
        "scale": "proportional to official train group counts; prefixes nested",
    }
    return _make_split_set("waterbirds", seed, info.version, selection, splits)


def _select_region(
    region_indices: np.ndarray,
    region_labels: np.ndarray,
    quota: int,
    seed: int,
    region_id: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select ``quota`` indices from one region, class-stratified where possible."""
    classes, counts = np.unique(region_labels, return_counts=True)
    class_arrays = [
        _shuffled(region_indices[region_labels == cls], [seed, 100 + region_id, int(cls)])
        for cls in classes
    ]
    n_classes = len(class_arrays)

    if quota < n_classes:
        # Fallback: too few slots to cover every non-empty class -> region only.
        rng = np.random.default_rng([seed, 200 + region_id])
        chosen = rng.choice(region_indices, size=quota, replace=False)
        meta = {
            "mode": "region",
            "quota": quota,
            "n_nonempty_classes": n_classes,
            "fallback_reason": "quota < number of non-empty classes",
        }
        return np.sort(np.asarray(chosen, dtype=np.int64)), meta

    # Reserve one example per non-empty class, then allocate the rest
    # proportionally to the remaining class counts with nested priorities.
    reserved = np.array([a[0] for a in class_arrays], dtype=np.int64)
    remainder_arrays = [a[1:] for a in class_arrays]
    extra = _priority_take(remainder_arrays, quota - n_classes)
    chosen = np.concatenate([reserved, extra])
    assert len(chosen) == quota and len(np.unique(chosen)) == quota
    meta = {
        "mode": "region_x_class",
        "quota": quota,
        "n_nonempty_classes": n_classes,
        "min_per_class": 1,
    }
    return np.sort(chosen), meta


def _fmow_splits(info: DatasetInfo, seed: int) -> SplitSet:
    train = _official_indices("fmow", "train")
    id_val = _official_indices("fmow", "id_val")
    id_test = _official_indices("fmow", "id_test")
    test = _official_indices("fmow", "test")
    assert len(train) == 76863, len(train)

    train_regions = info.group_ids[train]
    region_ids = np.arange(len(info.group_names), dtype=np.int64)
    region_counts = np.bincount(train_regions, minlength=len(info.group_names))
    quotas = _largest_remainder(region_counts, FMOW_SEL_SIZE)

    selected: list[np.ndarray] = []
    region_meta: dict[str, Any] = {}
    for region_id in region_ids:
        members = train[train_regions == region_id]
        quota = int(quotas[region_id])
        assert quota <= len(members), (region_id, quota, len(members))
        chosen, meta = _select_region(
            members,
            info.labels[members],
            quota,
            seed,
            int(region_id),
        )
        selected.append(chosen)
        region_meta[info.group_names[int(region_id)]] = meta

    sel = np.sort(np.concatenate(selected))
    assert len(sel) == FMOW_SEL_SIZE
    assert len(np.unique(sel)) == FMOW_SEL_SIZE

    splits: dict[str, np.ndarray] = {
        "sel": sel,
        "train": np.setdiff1d(train, sel, assume_unique=True),
        "val": id_val,
        "id_test": id_test,
        "test": test,
    }
    selection = {
        "method": "region_stratified_then_region_x_class",
        "n_sel": FMOW_SEL_SIZE,
        "region_quotas": {
            name: int(quotas[i]) for i, name in enumerate(info.group_names)
        },
        "region_modes": region_meta,
        "fallback": (
            "region x class where a region's quota >= its non-empty class count; "
            "otherwise region-only (recorded per region)"
        ),
    }
    return _make_split_set("fmow", seed, info.version, selection, splits)


def _make_split_set(
    dataset: str,
    seed: int,
    version: str,
    selection: Mapping[str, Any],
    splits: Mapping[str, np.ndarray],
) -> SplitSet:
    cleaned: dict[str, np.ndarray] = {}
    hashes: dict[str, str] = {}
    for name, values in splits.items():
        arr = np.asarray(values, dtype=np.int64)
        if arr.ndim != 1 or (arr.size and np.any(np.diff(arr) <= 0)):
            raise ValueError(f"{dataset}/{name}: indices must be sorted and unique")
        cleaned[name] = arr
        hashes[name] = _sha256_indices(arr)
    return SplitSet(
        dataset=dataset,
        seed=int(seed),
        version=str(version),
        selection=dict(selection),
        _splits=cleaned,
        _sha256=hashes,
    )


def build_splits(name: str, seed: int = SEED) -> SplitSet:
    """Rebuild the deterministic split set from the official WILDS metadata."""
    info = load_dataset_info(name)
    if name == "waterbirds":
        return _waterbirds_splits(info, seed)
    if name == "fmow":
        return _fmow_splits(info, seed)
    raise ValueError(name)


def split_file(name: str, splits_dir: Path = SPLITS_DIR) -> Path:
    return Path(splits_dir) / f"{name}.json"


def save_split_set(split_set: SplitSet, path: Path | None = None) -> Path:
    """Write a split JSON with per-split and content sha256 hashes."""
    target = Path(path) if path is not None else split_file(split_set.dataset)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "dataset": split_set.dataset,
        "seed": split_set.seed,
        "version": split_set.version,
        "selection": split_set.selection,
        "splits": {
            name: {
                "indices": split_set._splits[name].tolist(),
                "sha256": split_set._sha256[name],
            }
            for name in sorted(split_set._splits)
        },
    }
    payload["content_sha256"] = hashlib.sha256(
        _canonical_json(payload).encode("utf-8")
    ).hexdigest()
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def load_split_set(name: str, splits_dir: Path = SPLITS_DIR) -> SplitSet:
    """Load a committed split JSON and verify all hashes."""
    path = split_file(name, splits_dir)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["dataset"] != name:
        raise ValueError(f"{path}: dataset {payload['dataset']!r} != {name!r}")
    content_sha = payload.pop("content_sha256")
    expected = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    if content_sha != expected:
        raise ValueError(f"{path}: content sha256 mismatch")
    splits: dict[str, np.ndarray] = {}
    hashes: dict[str, str] = {}
    for split_name, entry in payload["splits"].items():
        arr = np.asarray(entry["indices"], dtype=np.int64)
        if _sha256_indices(arr) != entry["sha256"]:
            raise ValueError(f"{path}: {split_name} sha256 mismatch")
        splits[split_name] = arr
        hashes[split_name] = entry["sha256"]
    return SplitSet(
        dataset=name,
        seed=int(payload["seed"]),
        version=str(payload["version"]),
        selection=dict(payload["selection"]),
        _splits=splits,
        _sha256=hashes,
    )


# ---------------------------------------------------------------------------
# uint8 cache access (written by scripts/build_cache.py)
# ---------------------------------------------------------------------------


def eval_transform():
    """Project-wide deterministic eval preprocessing: resize 256 bicubic, crop 224."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
        ]
    )


def cache_dir(dataset: str, cache_root: Path = CACHE_ROOT) -> Path:
    return Path(cache_root) / dataset


def cache_file(
    dataset: str, wilds_split: str, cache_root: Path = CACHE_ROOT
) -> Path:
    return cache_dir(dataset, cache_root) / f"{wilds_split}.u8"


def load_cache_manifest(dataset: str, cache_root: Path = CACHE_ROOT) -> dict[str, Any]:
    path = cache_dir(dataset, cache_root) / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("dataset") != dataset:
        raise ValueError(f"{path}: dataset mismatch")
    return manifest


def open_cache_memmap(
    dataset: str,
    wilds_split: str,
    cache_root: Path = CACHE_ROOT,
    mode: str = "r",
) -> np.memmap:
    """Open ``<dataset>/<wilds_split>.u8`` as a (N, 224, 224, 3) uint8 memmap."""
    manifest = load_cache_manifest(dataset, cache_root)
    entry = manifest["splits"][wilds_split]
    path = cache_file(dataset, wilds_split, cache_root)
    shape = tuple(int(x) for x in entry["shape"])
    assert shape[1:] == _CACHE_IMAGE_SHAPE, shape
    assert shape[0] == int(entry["count"]), (shape, entry["count"])
    return np.memmap(path, dtype=np.uint8, mode=mode, shape=shape)


def cache_rows(
    dataset: str,
    wilds_split: str,
    dataset_indices: np.ndarray,
    cache_root: Path = CACHE_ROOT,
) -> np.ndarray:
    """Map official dataset indices to rows of the split's cache memmap."""
    manifest = load_cache_manifest(dataset, cache_root)
    entry = manifest["splits"][wilds_split]
    order = np.asarray(entry["index_order"], dtype=np.int64)
    assert _sha256_indices(order) == entry["index_sha256"]
    indices = np.asarray(dataset_indices, dtype=np.int64)
    rows = np.searchsorted(order, indices)
    if np.any(rows >= len(order)) or not np.array_equal(order[rows], indices):
        raise KeyError("dataset indices are not present in the cache index order")
    return rows

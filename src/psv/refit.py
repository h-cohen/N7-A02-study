"""Arm B3: refit-head full-weight PSV (SPEC.md §6.2, §9.4).

For every candidate ``(index, sign)`` the working weights are written as
``theta0 + sign*sigma*S*eps`` (``Giso`` full-weight in the pre-registered arm),
CLS features are extracted with :meth:`psv.backbone.Backbone.extract` for a
fixed stratified ``train`` subset (<= 5,000 examples), ``sel`` and ``val``, and
a fresh linear head is fit on the subset features with the Stage-1 probe's
L-BFGS routine at the base probe's chosen L2.  The refit head scores the
candidate on ``sel`` with the task reward; top-K members are aggregated by
plurality vote (SPEC §6.5/§6.6).

Pass 1 stores, per candidate, the ``sel`` logits (fp16), the four reward
columns used by :mod:`psv.evaluate`, and the candidate's own head so pass 2 can
compute guarded test logits without refitting again.  The B0 reference (a head
refit on the *same* train subset at theta0) is fit once and stored alongside.

Shards are resumable and validated like :mod:`psv.evaluate`; the run directory
is ``/data/hadar/radnopt-ssl/runs/<config_hash>/``.  FMoW always runs fp32;
bf16 is opt-in only behind an explicit ``precision_gate_passed=True`` flag
(SPEC §9.3).

The stratified train-subset index file is built deterministically from seed 0
and stored under ``splits/b3_train_subset_<dataset>.json``; it is a subset of
the committed ``train`` split and therefore disjoint from ``sel`` and the
guarded test splits.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from psv.backbone import Backbone
from psv.config import config_hash
from psv.data import (
    CACHE_ROOT,
    SPLITS_DIR,
    SplitSet,
    cache_rows,
    load_dataset_info,
    load_split_set,
    open_cache_memmap,
)
from psv.evaluate import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_SHARD_SIZE,
    REWARD_COLUMNS,
    RUN_ROOT,
    SplitData,
    _logits_to_fp16,
    _rewards,
    apply_candidate,
    load_split_data,
    reward_config,
    reward_ignore_group_ids,
    split_hashes,
    validate_population_master_seed,
)
from psv.metrics import (
    accuracy,
    cross_entropy,
    logit_average,
    plurality_vote,
    worst_group_accuracy,
)
from psv.perturb import GEOMETRIES, Perturber
from psv.probe import L2_GRID, _fit_one, fit_probe

SUBSET_ROOT_STRATA = "group"  # Waterbirds
B3_GEOMETRY = "Giso"
B3_SUBSET_SIZE = 5_000
B3_SUBSET_SEED = 0
K_VALUES: tuple[int, ...] = (1, 5, 10, 25, 50)
MAX_K = 50

_TRAIN_CACHE_KEY = "train"
FEATURE_ROOT = Path("/data/hadar/radnopt-ssl/features")
BASE_HEAD_ROOT = Path("/data/hadar/radnopt-ssl/runs/base_heads")
BASE_HEAD_FEATURE_SPLITS: dict[str, tuple[str, str]] = {
    "waterbirds": ("train", "val"),
    "fmow": ("train", "id_val"),
}


# ---------------------------------------------------------------------------
# deterministic stratified train subset
# ---------------------------------------------------------------------------


def _sha256_indices(indices: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(indices, dtype="<i8").tobytes()
    ).hexdigest()


#: Public name for the subset indices hash (used by the B3 driver).
indices_sha256 = _sha256_indices


def _canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _priority_take(arrays: Sequence[np.ndarray], k: int) -> np.ndarray:
    """Proportional allocation with nested prefixes (same rule as ``psv.data``).

    Item ``j`` of a stratum with ``m`` members gets priority ``(j + 0.5) / m``;
    taking the ``k`` smallest priorities gives every stratum a count within one
    example of ``k*m/sum(m)``.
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


def _stratify(
    dataset: str,
    indices: np.ndarray,
    info,
    seed: int,
    size: int,
) -> tuple[np.ndarray, str]:
    """Stratified deterministic subset of ``indices`` (sorted output)."""
    indices = np.asarray(indices, dtype=np.int64)
    if size > len(indices):
        size = len(indices)
    groups = np.asarray(info.group_ids[indices], dtype=np.int64)
    labels = np.asarray(info.labels[indices], dtype=np.int64)

    if dataset == "waterbirds":
        keys = groups
        mode = SUBSET_ROOT_STRATA
    else:
        region_class = groups * int(info.num_classes) + labels
        n_regions = len(info.group_names)
        n_region_class = int(np.unique(region_class).size)
        if size >= n_region_class:
            keys = region_class
            mode = "region_x_class"
        else:  # pragma: no cover - 5,000 slots always cover 6 x 62 classes
            keys = groups
            mode = "region"
            assert n_regions > 0
    stratum_ids = np.unique(keys)
    arrays: list[np.ndarray] = []
    for stratum in stratum_ids:
        members = indices[keys == stratum]
        rng = np.random.default_rng([int(seed), 700 + int(stratum)])
        arrays.append(np.asarray(members[rng.permutation(len(members))], dtype=np.int64))
    chosen = _priority_take(arrays, size)
    assert len(np.unique(chosen)) == len(chosen)
    return np.sort(chosen), mode


def subset_file(dataset: str, splits_dir: Path | str = SPLITS_DIR) -> Path:
    return Path(splits_dir) / f"b3_train_subset_{dataset}.json"


def build_train_subset(
    dataset: str,
    *,
    size: int = B3_SUBSET_SIZE,
    seed: int = B3_SUBSET_SEED,
    splits_dir: Path | str = SPLITS_DIR,
) -> dict:
    """Build the deterministic stratified B3 train subset payload."""
    split_set = load_split_set(dataset, splits_dir=Path(splits_dir))
    info = load_dataset_info(dataset)
    train = split_set.indices("train")
    chosen, mode = _stratify(dataset, train, info, int(seed), int(size))
    payload: dict[str, object] = {
        "dataset": dataset,
        "kind": "b3_train_subset",
        "version": 1,
        "seed": int(seed),
        "size": int(len(chosen)),
        "requested_size": int(size),
        "strata_mode": mode,
        "train_split_sha256": split_set.sha256("train"),
        "indices": [int(i) for i in chosen],
        "sha256": _sha256_indices(chosen),
    }
    payload["content_sha256"] = hashlib.sha256(
        _canonical_json(payload).encode("utf-8")
    ).hexdigest()
    return payload


def save_train_subset(
    payload: Mapping[str, object], splits_dir: Path | str = SPLITS_DIR
) -> Path:
    target = subset_file(str(payload["dataset"]), splits_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def load_train_subset(
    dataset: str,
    *,
    size: int = B3_SUBSET_SIZE,
    seed: int = B3_SUBSET_SEED,
    splits_dir: Path | str = SPLITS_DIR,
) -> tuple[np.ndarray, dict]:
    """Load and validate the committed train-subset index file."""
    path = subset_file(dataset, splits_dir)
    payload = json.loads(path.read_text(encoding="utf-8"))
    content_sha = payload.pop("content_sha256")
    expected = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    if content_sha != expected:
        raise ValueError(f"{path}: content sha256 mismatch")
    if payload.get("kind") != "b3_train_subset":
        raise ValueError(f"{path}: not a b3_train_subset file")
    if payload.get("dataset") != dataset:
        raise ValueError(f"{path}: dataset {payload.get('dataset')!r} != {dataset!r}")
    if int(payload.get("seed", -1)) != int(seed):
        raise ValueError(f"{path}: seed {payload.get('seed')} != {seed}")
    split_set = load_split_set(dataset, splits_dir=Path(splits_dir))
    expected_size = min(int(size), len(split_set.indices("train")))
    if int(payload.get("size", -1)) != expected_size:
        raise ValueError(
            f"{path}: size {payload.get('size')} != expected {expected_size} "
            f"(requested cap {size})"
        )
    if payload.get("train_split_sha256") != split_set.sha256("train"):
        raise ValueError(f"{path}: built for a different train split")
    indices = np.asarray(payload["indices"], dtype=np.int64)
    if _sha256_indices(indices) != payload.get("sha256"):
        raise ValueError(f"{path}: indices sha256 mismatch")
    if len(np.unique(indices)) != len(indices):
        raise ValueError(f"{path}: duplicate indices")
    if not np.all(np.isin(indices, split_set.indices("train"))):
        raise ValueError(f"{path}: indices are not a subset of the train split")
    payload["content_sha256"] = content_sha
    return indices, payload


def ensure_train_subset(
    dataset: str,
    *,
    size: int = B3_SUBSET_SIZE,
    seed: int = B3_SUBSET_SEED,
    splits_dir: Path | str = SPLITS_DIR,
    rebuild: bool = False,
) -> tuple[np.ndarray, dict]:
    """Load the subset file, or build+save it deterministically if missing."""
    path = subset_file(dataset, splits_dir)
    if rebuild or not path.exists():
        payload = build_train_subset(dataset, size=size, seed=seed, splits_dir=splits_dir)
        save_train_subset(payload, splits_dir)
    indices, payload = load_train_subset(
        dataset, size=size, seed=seed, splits_dir=splits_dir
    )
    return indices, payload


# ---------------------------------------------------------------------------
# refit heads and ranking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RefitHead:
    """A linear head fit at one fixed L2 on one candidate's features."""

    W: np.ndarray  # (C, dim) float32
    c: np.ndarray  # (C,) float32
    l2: float
    train_acc: float
    weight_norm: float


def fit_head_fixed_l2(
    X: np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor,
    l2: float,
    num_classes: int,
    *,
    device: str | torch.device | None = None,
    max_iter: int = 200,
    tol: float = 1e-9,
) -> RefitHead:
    """Fit multinomial LR at a fixed L2 with the Stage-1 L-BFGS routine."""
    features = torch.as_tensor(np.asarray(X, dtype=np.float32))
    labels = torch.as_tensor(np.asarray(y), dtype=torch.int64)
    if features.ndim != 2:
        raise ValueError(f"features must be 2-D, got {tuple(features.shape)}")
    if labels.ndim != 1 or len(labels) != len(features):
        raise ValueError("feature/label length mismatch")
    if labels.numel() and int(labels.max()) >= int(num_classes):
        raise ValueError(f"label {int(labels.max())} >= num_classes {num_classes}")
    if float(l2) < 0.0:
        raise ValueError(f"l2 must be >= 0, got {l2}")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    features, labels = features.to(device), labels.to(device)
    W, c = _fit_one(
        features, labels, float(l2), int(num_classes),
        max_iter=int(max_iter), tol=float(tol),
    )
    with torch.no_grad():
        acc = float(
            (features @ W.T + c).argmax(dim=-1).eq(labels).float().mean()
        ) if len(labels) else float("nan")
        W_cpu = W.detach().float().cpu().clone().numpy()
        c_cpu = c.detach().float().cpu().clone().numpy()
    assert W_cpu.shape == (num_classes, features.shape[1])
    return RefitHead(
        W=np.ascontiguousarray(W_cpu, dtype=np.float32),
        c=np.ascontiguousarray(c_cpu, dtype=np.float32),
        l2=float(l2),
        train_acc=acc,
        weight_norm=float(np.linalg.norm(W_cpu.astype(np.float64))),
    )


def head_logits(head: RefitHead, X: np.ndarray) -> np.ndarray:
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    return X32 @ head.W.T + head.c


def base_head_config(
    backbone: Backbone,
    dataset: str,
    *,
    max_iter: int,
    feature_splits: tuple[str, str] | None = None,
) -> dict:
    split_set = load_split_set(dataset)
    feature_splits = feature_splits or BASE_HEAD_FEATURE_SPLITS[dataset]
    return {
        "experiment": "psv-stage1-head",
        "version": 1,
        "model": backbone.name,
        "checkpoint_id": backbone.checkpoint_id,
        "cls_choice": backbone.cls_choice,
        "dataset": dataset,
        "feature_splits": list(feature_splits),
        "split_sha256": {
            name: split_set.sha256(name) for name in feature_splits
        },
        "l2_grid": [float(v) for v in L2_GRID],
        "max_iter": int(max_iter),
        "tf32": False,
    }


def ensure_base_head(
    backbone: Backbone,
    dataset: str,
    *,
    feature_root: Path | str = FEATURE_ROOT,
    base_head_root: Path | str = BASE_HEAD_ROOT,
    max_iter: int = 200,
    overwrite: bool = False,
) -> dict:
    """Load or fit the Stage-1 LP head from cached theta0 features.

    The head and its L2 selection are cached under
    ``/data/hadar/radnopt-ssl/runs/base_heads/<config_hash>``; B3 refits and
    radius calibration reuse the identical head.
    """
    if dataset not in BASE_HEAD_FEATURE_SPLITS:
        raise ValueError(f"unsupported dataset {dataset!r}")
    feature_splits = BASE_HEAD_FEATURE_SPLITS[dataset]
    config = base_head_config(backbone, dataset, max_iter=max_iter)
    head_hash = config_hash(config)
    root = Path(base_head_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{head_hash}.npz"
    meta_path = root / f"{head_hash}.json"
    if path.exists() and meta_path.exists() and not overwrite:
        with np.load(path, allow_pickle=False) as data:
            W = np.ascontiguousarray(data["W"], dtype=np.float32)
            c = np.ascontiguousarray(data["c"], dtype=np.float32)
            l2 = float(data["l2"])
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("config_hash") != head_hash:
            raise RuntimeError(f"{meta_path} does not match the head config hash")
        return {
            "W": W,
            "c": c,
            "l2": l2,
            "val_acc": float(meta["val_acc"]),
            "weight_norm": float(meta["weight_norm"]),
            "config_hash": head_hash,
            "path": path,
            "from_cache": True,
        }

    split_set = load_split_set(dataset)
    info = load_dataset_info(dataset)
    root_features = Path(feature_root) / backbone.name
    feature_arrays = []
    for split in feature_splits:
        feature_path = root_features / f"{dataset}_{split}.npy"
        features = np.load(feature_path)
        if features.dtype != np.float32 or features.ndim != 2:
            raise ValueError(f"{feature_path}: expected fp32 2-D features")
        meta_path_feature = feature_path.with_suffix(".json")
        if meta_path_feature.exists():
            feature_meta = json.loads(meta_path_feature.read_text(encoding="utf-8"))
            expected_sha = split_set.sha256(split)
            if feature_meta.get("split_sha256") != expected_sha:
                raise ValueError(
                    f"{feature_path}: features were extracted for a different "
                    "split (sha256 mismatch)"
                )
            if feature_meta.get("checkpoint_id") != backbone.checkpoint_id:
                raise ValueError(
                    f"{feature_path}: checkpoint mismatch "
                    f"{feature_meta.get('checkpoint_id')!r}"
                )
        indices = split_set.indices(split)
        labels = np.asarray(info.labels[indices], dtype=np.int64)
        if len(features) != len(labels):
            raise ValueError(
                f"{feature_path}: {len(features)} rows != {len(labels)} labels"
            )
        feature_arrays.append((features, labels))
    (Xtr, ytr), (Xva, yva) = feature_arrays
    probe = fit_probe(
        Xtr,
        ytr,
        Xva,
        yva,
        num_classes=info.num_classes,
        device=backbone.device,
        max_iter=int(max_iter),
    )
    W = np.ascontiguousarray(probe.W.cpu().numpy(), dtype=np.float32)
    c = np.ascontiguousarray(probe.c.cpu().numpy(), dtype=np.float32)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, W=W, c=c, l2=np.array(float(probe.l2)))
    os.replace(tmp, path)
    meta = {
        "config": config,
        "config_hash": head_hash,
        "val_acc": float(probe.val_acc),
        "train_acc": float(probe.train_acc),
        "weight_norm": float(probe.weight_norm),
        "val_accs": {f"{float(k):.6e}": float(v) for k, v in probe.val_accs.items()},
        "head": _head_meta(W, c),
    }
    meta_path.write_text(
        json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "W": W,
        "c": c,
        "l2": float(probe.l2),
        "val_acc": float(probe.val_acc),
        "weight_norm": float(probe.weight_norm),
        "config_hash": head_hash,
        "path": path,
        "from_cache": False,
    }


def rank_candidates(rewards: np.ndarray) -> np.ndarray:
    """Candidate order: ``sel_task`` descending, ties broken by ``sel_ce`` asc.

    ``rewards`` uses the :data:`psv.evaluate.REWARD_COLUMNS` order.  The sort is
    stable, so exact ties fall back to candidate order.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.ndim != 2 or rewards.shape[1] < 2:
        raise ValueError(f"rewards must be (N, >=2), got {rewards.shape}")
    if not np.isfinite(rewards).all():
        raise ValueError("rewards contain non-finite values")
    return np.lexsort(
        (np.arange(len(rewards)), rewards[:, 1], -rewards[:, 0])
    )


def vote_metrics(
    member_logits: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    ignore_groups: Sequence[int] = (),
) -> dict[str, float]:
    """Plurality-vote and logit-average metrics for ``(K, n, C)`` logits."""
    z = np.asarray(member_logits, dtype=np.float64)
    if z.ndim != 3:
        raise ValueError(f"member_logits must be (K, n, C), got {z.shape}")
    vote = plurality_vote(z)
    average = logit_average(z)
    task_vote = worst_group_accuracy(
        labels, vote, groups, ignore_groups=ignore_groups
    )
    task_avg = worst_group_accuracy(
        labels, average, groups, ignore_groups=ignore_groups
    )
    return {
        "vote_task": float(task_vote),
        "vote_accuracy": accuracy(labels, vote),
        "vote_ce": cross_entropy(np.mean(z, axis=0), labels),
        "logit_avg_task": float(task_avg),
        "logit_avg_accuracy": accuracy(labels, average),
    }


# ---------------------------------------------------------------------------
# pass records
# ---------------------------------------------------------------------------


def _head_meta(W: np.ndarray, c: np.ndarray) -> dict[str, object]:
    W32 = np.ascontiguousarray(W, dtype=np.float32)
    c32 = np.ascontiguousarray(c, dtype=np.float32)
    return {
        "num_classes": int(W32.shape[0]),
        "dim": int(W32.shape[1]),
        "W_sha256": hashlib.sha256(W32.tobytes()).hexdigest(),
        "c_sha256": hashlib.sha256(c32.tobytes()).hexdigest(),
        "weight_norm_fro": float(np.linalg.norm(W32.astype(np.float64))),
    }


@dataclass(frozen=True)
class RefitPass1Shard:
    shard: int
    indices: np.ndarray
    signs: np.ndarray
    sel_logits: np.ndarray  # fp16 (N, n_sel, C)
    rewards: np.ndarray  # float32 (N, 4)
    heads_W: np.ndarray  # float32 (N, C, dim)
    heads_c: np.ndarray  # float32 (N, C)
    head_stats: np.ndarray  # float32 (N, 4): train_acc, weight_norm, flip, 0
    path: Path


@dataclass(frozen=True)
class RefitPass1Report:
    run_dir: Path
    config_hash: str
    n_candidates: int
    n_shards: int
    n_computed: int
    n_skipped: int
    complete: bool
    elapsed_s: float
    images_processed: int


@dataclass(frozen=True)
class RefitPass2Result:
    run_dir: Path
    pass2_hash: str
    members: tuple[tuple[int, int], ...]
    splits: tuple[str, ...]
    base_logits: dict[str, np.ndarray]
    b0_logits: dict[str, np.ndarray]
    member_logits: dict[str, np.ndarray]
    elapsed_s: float
    images_processed: int


def _shard_valid(
    payload: Mapping[str, np.ndarray],
    *,
    candidates: Sequence[tuple[int, int]],
    config_hash: str,
    n_sel: int,
    n_classes: int,
    dim: int,
) -> bool:
    required = {
        "indices",
        "signs",
        "sel_logits",
        "rewards",
        "heads_W",
        "heads_c",
        "head_stats",
        "config_hash",
    }
    if not required <= set(payload):
        return False
    if str(payload["config_hash"].item()) != config_hash:
        return False
    if not np.array_equal(
        payload["indices"], np.array([i for i, _ in candidates], dtype=np.int64)
    ):
        return False
    if not np.array_equal(
        payload["signs"], np.array([s for _, s in candidates], dtype=np.int64)
    ):
        return False
    logits = payload["sel_logits"]
    if logits.dtype != np.float16:
        return False
    if logits.shape != (len(candidates), n_sel, n_classes):
        return False
    if payload["rewards"].shape != (len(candidates), len(REWARD_COLUMNS)):
        return False
    if payload["heads_W"].shape != (len(candidates), n_classes, dim):
        return False
    if payload["heads_c"].shape != (len(candidates), n_classes):
        return False
    if payload["head_stats"].shape != (len(candidates), 4):
        return False
    for name in ("sel_logits", "rewards", "heads_W", "heads_c", "head_stats"):
        if not np.isfinite(payload[name]).all():
            return False
    return True


# ---------------------------------------------------------------------------
# evaluator
# ---------------------------------------------------------------------------


class RefitEvaluator:
    """B3 refit-head two-pass evaluator for one (model, dataset, sigma)."""

    def __init__(
        self,
        backbone: Backbone,
        dataset: str,
        sigma: float,
        master_seed: int,
        base_l2: float,
        base_W: np.ndarray | torch.Tensor,
        base_c: np.ndarray | torch.Tensor,
        *,
        subset_indices: np.ndarray,
        subset_sha256: str,
        subset_file_sha256: str,
        subset_limit: int | None = None,
        geometry: str = B3_GEOMETRY,
        sel_split: str = "sel",
        val_split: str = "val",
        bf16: bool = False,
        precision_gate_passed: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
        shard_size: int = DEFAULT_SHARD_SIZE,
        head_max_iter: int = 200,
        head_tol: float = 1e-9,
        cache_root: Path | str = CACHE_ROOT,
        run_root: Path | str = RUN_ROOT,
    ):
        if dataset not in ("waterbirds", "fmow"):
            raise ValueError(f"unsupported dataset {dataset!r}")
        if geometry not in GEOMETRIES:
            raise ValueError(f"unknown geometry {geometry!r}")
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError(f"sigma must be finite and >= 0, got {sigma!r}")
        if not np.isfinite(base_l2) or base_l2 < 0:
            raise ValueError(f"base_l2 must be finite and >= 0, got {base_l2!r}")
        population_seed = validate_population_master_seed(master_seed)
        if bf16 and not precision_gate_passed:
            raise ValueError(
                "bf16 requested but precision_gate_passed is False (SPEC §9.3)"
            )
        if bf16 and dataset == "fmow":
            raise ValueError("FMoW B3 refits run fp32 (SPEC §9.3 / WP5b brief)")
        if batch_size < 1 or shard_size < 1:
            raise ValueError("batch_size and shard_size must be >= 1")
        if head_max_iter < 1:
            raise ValueError("head_max_iter must be >= 1")
        if sel_split in ("test", "id_test") or val_split in ("test", "id_test"):
            raise ValueError("pass 1 may not read guarded test splits")

        subset_indices = np.asarray(subset_indices, dtype=np.int64)
        if subset_indices.ndim != 1 or not len(subset_indices):
            raise ValueError("subset_indices must be a non-empty 1-D array")
        if len(np.unique(subset_indices)) != len(subset_indices):
            raise ValueError("subset_indices contain duplicates")
        if subset_limit is not None:
            if subset_limit < 1:
                raise ValueError("subset_limit must be >= 1 or None")
            subset_indices = subset_indices[: int(subset_limit)]
        if _sha256_indices(subset_indices) != subset_sha256:
            raise ValueError("subset indices do not match subset_sha256")
        if len(subset_indices) > B3_SUBSET_SIZE:
            raise ValueError(
                f"subset has {len(subset_indices)} > {B3_SUBSET_SIZE} examples"
            )

        self.backbone = backbone
        self.dataset = dataset
        self.geometry = geometry
        self.sigma = float(sigma)
        self.master_seed = population_seed
        self.base_l2 = float(base_l2)
        self.base_W = np.ascontiguousarray(
            np.asarray(base_W, dtype=np.float32)
        )
        self.base_c = np.ascontiguousarray(
            np.asarray(base_c, dtype=np.float32)
        )
        self.sel_split = sel_split
        self.val_split = val_split
        self.bf16 = bool(bf16)
        self.precision_gate_passed = bool(precision_gate_passed)
        self.batch_size = int(batch_size)
        self.shard_size = int(shard_size)
        self.head_max_iter = int(head_max_iter)
        self.head_tol = float(head_tol)
        self.run_root = Path(run_root)
        self.subset_indices = subset_indices
        self.subset_sha256 = str(subset_sha256)
        self.subset_file_sha256 = str(subset_file_sha256)

        self.perturber = Perturber(
            backbone.model,
            backbone.master,
            geometry=geometry,
            master_seed=self.master_seed,
        )
        self.split_set = load_split_set(dataset)
        self.info = load_dataset_info(dataset)
        self.num_classes = int(self.info.num_classes)
        self.dim = int(backbone.hidden_size)
        if self.base_W.shape != (self.num_classes, self.dim):
            raise ValueError(
                f"base head W {self.base_W.shape} != {(self.num_classes, self.dim)}"
            )
        if self.base_c.shape != (self.num_classes,):
            raise ValueError(f"base head c {self.base_c.shape} is invalid")
        self.reward_ignore_groups = reward_ignore_group_ids(
            dataset, self.info.group_names
        )

        self.sel = load_split_data(
            dataset, sel_split, split_set=self.split_set, info=self.info
        )
        self.val = load_split_data(
            dataset, val_split, split_set=self.split_set, info=self.info
        )
        self.images_train = open_cache_memmap(
            dataset, _TRAIN_CACHE_KEY, cache_root=Path(cache_root)
        )
        self.subset_rows = cache_rows(
            dataset,
            _TRAIN_CACHE_KEY,
            self.subset_indices,
            cache_root=Path(cache_root),
        )
        assert len(self.subset_rows) == len(self.subset_indices)

        self.config: dict[str, object] = {
            "experiment": "psv-b3-refit-pass1",
            "version": 1,
            "model": backbone.name,
            "checkpoint_id": backbone.checkpoint_id,
            "dataset": dataset,
            "geometry": geometry,
            "sigma": self.sigma,
            "master_seed": self.master_seed,
            "base_head": {
                "l2": self.base_l2,
                **_head_meta(self.base_W, self.base_c),
            },
            "train_subset": {
                "file": subset_file(dataset).name,
                "file_sha256": self.subset_file_sha256,
                "indices_sha256": self.subset_sha256,
                "n": int(len(self.subset_indices)),
                "limit": int(len(self.subset_indices)),
                "max_size": B3_SUBSET_SIZE,
                "seed": B3_SUBSET_SEED,
            },
            "sel_split": sel_split,
            "val_split": val_split,
            "split_sha256": {
                **split_hashes(self.split_set, sel_split, val_split),
                "train": self.split_set.sha256("train"),
            },
            "bf16_autocast": self.bf16,
            "precision_gate_passed": self.precision_gate_passed,
            "batch_size": self.batch_size,
            "shard_size": self.shard_size,
            "head_fit": {"max_iter": self.head_max_iter, "tol": self.head_tol},
            "tf32": False,
            "candidate_order": "for i in range(n_pairs): (i,sign) per signs",
            **reward_config(dataset, self.info.group_names),
        }
        self.config_hash = config_hash(self.config)
        self.run_dir = self.run_root / self.config_hash
        self.pass1_dir = self.run_dir / "pass1"
        self.pass1_dir.mkdir(parents=True, exist_ok=True)
        self._write_json_once(self.run_dir / "run.json", self.config)

        # Base and B0-refit references (computed once per run).
        self.base_sel = self._base_logits(self.sel)
        self.base_val = self._base_logits(self.val)
        self.base_metrics = self._split_metrics(self.base_sel, self.base_val)
        self.b0 = self._fit_b0()
        self.b0_metrics = self._split_metrics(
            head_logits(self.b0, self._features(self.sel.images, self.sel.rows)),
            head_logits(self.b0, self._features(self.val.images, self.val.rows)),
        )
        self._write_json_once(
            self.run_dir / "reference.json",
            {
                "base_head": {
                    "l2": self.base_l2,
                    **_head_meta(self.base_W, self.base_c),
                },
                "base_metrics": self.base_metrics,
                "b0_refit": {
                    "l2": self.b0.l2,
                    "train_acc": self.b0.train_acc,
                    "weight_norm": self.b0.weight_norm,
                    **_head_meta(self.b0.W, self.b0.c),
                },
                "b0_metrics": self.b0_metrics,
                "train_subset_sha256": self.subset_sha256,
                "n_train_subset": int(len(self.subset_indices)),
            },
        )

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _write_json_once(path: Path, payload: Mapping[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, indent=1, sort_keys=True) + "\n"
        if path.exists():
            if path.read_text(encoding="utf-8") != text:
                raise RuntimeError(f"{path} exists with different content")
            return
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    def _restore_verify(self) -> None:
        self.perturber.restore()
        bad = [
            name
            for name, param in self.perturber.params.items()
            if not torch.equal(param.detach(), self.perturber.master[name])
        ]
        if bad:
            raise RuntimeError(f"restore not bitwise for {len(bad)} tensors: {bad[:3]}")

    def _features(self, images, rows: np.ndarray) -> np.ndarray:
        feats = self.backbone.extract(
            images,
            np.asarray(rows, dtype=np.int64),
            batch_size=self.batch_size,
            bf16=self.bf16,
        )
        assert feats.shape == (len(rows), self.dim), feats.shape
        return np.ascontiguousarray(feats, dtype=np.float32)

    def _base_logits(self, data: SplitData) -> np.ndarray:
        feats = self._features(data.images, data.rows)
        return head_logits(
            RefitHead(self.base_W, self.base_c, self.base_l2, float("nan"), float("nan")),
            feats,
        )

    def _split_metrics(self, sel_logits: np.ndarray, val_logits: np.ndarray) -> dict:
        sel_task, sel_ce = _rewards(
            sel_logits, self.sel, ignore_groups=self.reward_ignore_groups
        )
        val_task, val_ce = _rewards(
            val_logits, self.val, ignore_groups=self.reward_ignore_groups
        )
        return {
            "sel_task": float(sel_task),
            "sel_ce": float(sel_ce),
            "val_task": float(val_task),
            "val_ce": float(val_ce),
        }

    def _fit_b0(self) -> RefitHead:
        self._restore_verify()
        feats = self._features(self.images_train, self.subset_rows)
        return fit_head_fixed_l2(
            feats,
            self.info.labels[self.subset_indices],
            self.base_l2,
            self.num_classes,
            device=self.backbone.device,
            max_iter=self.head_max_iter,
            tol=self.head_tol,
        )

    # -- pass 1 ------------------------------------------------------------

    def shard_path(self, shard: int) -> Path:
        return self.pass1_dir / f"shard_{shard:05d}.npz"

    def _shard_valid_path(
        self, path: Path, candidates: Sequence[tuple[int, int]]
    ) -> bool:
        if not path.exists():
            return False
        try:
            with np.load(path, allow_pickle=False) as data:
                payload = {name: data[name] for name in data.files}
            return _shard_valid(
                payload,
                candidates=candidates,
                config_hash=self.config_hash,
                n_sel=self.sel.n,
                n_classes=self.num_classes,
                dim=self.dim,
            )
        except (OSError, ValueError, KeyError):
            return False

    def _compute_shard(
        self, shard: int, candidates: Sequence[tuple[int, int]]
    ) -> tuple[float, int]:
        n = len(candidates)
        logits16 = np.empty((n, self.sel.n, self.num_classes), dtype=np.float16)
        rewards = np.empty((n, len(REWARD_COLUMNS)), dtype=np.float32)
        heads_W = np.empty((n, self.num_classes, self.dim), dtype=np.float32)
        heads_c = np.empty((n, self.num_classes), dtype=np.float32)
        head_stats = np.empty((n, 4), dtype=np.float32)
        train_labels = np.asarray(
            self.info.labels[self.subset_indices], dtype=np.int64
        )
        images = 0
        start = time.perf_counter()
        try:
            for j, (index, sign) in enumerate(candidates):
                apply_candidate(self.perturber, index, sign, self.sigma)
                X_sub = self._features(self.images_train, self.subset_rows)
                head = fit_head_fixed_l2(
                    X_sub,
                    train_labels,
                    self.base_l2,
                    self.num_classes,
                    device=self.backbone.device,
                    max_iter=self.head_max_iter,
                    tol=self.head_tol,
                )
                z_sel = head_logits(
                    head, self._features(self.sel.images, self.sel.rows)
                )
                z_val = head_logits(
                    head, self._features(self.val.images, self.val.rows)
                )
                images += len(self.subset_rows) + self.sel.n + self.val.n
                logits16[j] = _logits_to_fp16(
                    z_sel, label=f"sel logits (candidate {index},{sign:+d})"
                )
                rewards[j, 0], rewards[j, 1] = _rewards(
                    z_sel, self.sel, ignore_groups=self.reward_ignore_groups
                )
                rewards[j, 2], rewards[j, 3] = _rewards(
                    z_val, self.val, ignore_groups=self.reward_ignore_groups
                )
                heads_W[j] = head.W
                heads_c[j] = head.c
                head_stats[j] = (
                    head.train_acc,
                    head.weight_norm,
                    float(
                        np.mean(
                            z_sel.argmax(axis=-1)
                            != self.base_sel.argmax(axis=-1)
                        )
                    ),
                    0.0,
                )
        finally:
            self._restore_verify()
        elapsed = time.perf_counter() - start

        path = self.shard_path(shard)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as handle:
            np.savez(
                handle,
                indices=np.array([i for i, _ in candidates], dtype=np.int64),
                signs=np.array([s for _, s in candidates], dtype=np.int64),
                sel_logits=logits16,
                rewards=rewards,
                heads_W=heads_W,
                heads_c=heads_c,
                head_stats=head_stats,
                config_hash=np.array(self.config_hash),
            )
        os.replace(tmp, path)
        return elapsed, images

    def run_pass1(
        self,
        candidates: Sequence[tuple[int, int]],
        *,
        overwrite: bool = False,
        stop_after_shards: int | None = None,
        verbose: bool = False,
    ) -> RefitPass1Report:
        candidates = tuple((int(i), int(s)) for i, s in candidates)
        if not candidates:
            raise ValueError("candidates must be non-empty")
        if len(set(candidates)) != len(candidates):
            raise ValueError("duplicate candidates")
        n_shards = (len(candidates) + self.shard_size - 1) // self.shard_size
        computed = skipped = 0
        elapsed = 0.0
        images = 0
        self._write_json_once(
            self.pass1_dir / "meta.json",
            {
                "config_hash": self.config_hash,
                "sel_split": self.sel_split,
                "val_split": self.val_split,
                "n_sel": self.sel.n,
                "n_val": self.val.n,
                "num_classes": self.num_classes,
                "shard_size": self.shard_size,
                "reward_metric": "worst_group_accuracy",
                "reward_ignore_groups": list(self.reward_ignore_groups),
            },
        )
        start = time.perf_counter()
        for shard in range(n_shards):
            chunk = candidates[shard * self.shard_size : (shard + 1) * self.shard_size]
            path = self.shard_path(shard)
            if path.exists() and not overwrite:
                if self._shard_valid_path(path, chunk):
                    skipped += 1
                    continue
                raise RuntimeError(
                    f"{path} exists but is not a valid shard for this config; "
                    "pass overwrite=True to recompute"
                )
            shard_elapsed, shard_images = self._compute_shard(shard, chunk)
            computed += 1
            elapsed += shard_elapsed
            images += shard_images
            if verbose:
                print(
                    f"  b3 pass1 shard {shard}: {len(chunk)} candidates "
                    f"{shard_images} images in {shard_elapsed:.1f}s",
                    flush=True,
                )
            if stop_after_shards is not None and computed >= stop_after_shards:
                break
        if elapsed == 0.0:
            elapsed = time.perf_counter() - start
        complete = all(self.shard_path(s).exists() for s in range(n_shards))
        return RefitPass1Report(
            run_dir=self.run_dir,
            config_hash=self.config_hash,
            n_candidates=len(candidates),
            n_shards=n_shards,
            n_computed=computed,
            n_skipped=skipped,
            complete=complete,
            elapsed_s=float(elapsed),
            images_processed=int(images),
        )

    def load_pass1(self, candidates: Sequence[tuple[int, int]]) -> RefitPass1Shard:
        candidates = tuple((int(i), int(s)) for i, s in candidates)
        n_shards = (len(candidates) + self.shard_size - 1) // self.shard_size
        chunks: list[Mapping[str, np.ndarray]] = []
        paths: list[Path] = []
        for shard in range(n_shards):
            chunk = candidates[shard * self.shard_size : (shard + 1) * self.shard_size]
            path = self.shard_path(shard)
            if not self._shard_valid_path(path, chunk):
                raise RuntimeError(f"missing or invalid b3 pass1 shard {path}")
            with np.load(path, allow_pickle=False) as data:
                chunks.append({name: np.array(data[name], copy=True) for name in data.files})
            paths.append(path)
        if not chunks:
            raise RuntimeError("no shards")
        return RefitPass1Shard(
            shard=-1,
            indices=np.concatenate([c["indices"] for c in chunks]),
            signs=np.concatenate([c["signs"] for c in chunks]),
            sel_logits=np.concatenate([c["sel_logits"] for c in chunks], axis=0),
            rewards=np.concatenate([c["rewards"] for c in chunks], axis=0),
            heads_W=np.concatenate([c["heads_W"] for c in chunks], axis=0),
            heads_c=np.concatenate([c["heads_c"] for c in chunks], axis=0),
            head_stats=np.concatenate([c["head_stats"] for c in chunks], axis=0),
            path=self.pass1_dir,
        )

    # -- pass 2 ------------------------------------------------------------

    def run_pass2(
        self,
        members: Sequence[tuple[int, int]],
        heads_W: np.ndarray,
        heads_c: np.ndarray,
        splits: Sequence[str],
        *,
        frozen_config_hash: str,
        bf16: bool | None = None,
        limit: int | None = None,
        overwrite: bool = False,
        verbose: bool = False,
    ) -> RefitPass2Result:
        """Guarded test logits for refit members, the base and the B0 refit."""
        use_bf16 = self.bf16 if bf16 is None else bool(bf16)
        if use_bf16 != self.bf16:
            raise ValueError("bf16 must match the pass-1 setting")
        members_t = tuple((int(i), int(s)) for i, s in members)
        if not members_t:
            raise ValueError("members must be non-empty")
        if len(set(members_t)) != len(members_t):
            raise ValueError("duplicate members")
        for index, sign in members_t:
            if index < 0 or sign not in (1, -1):
                raise ValueError(f"invalid member ({index}, {sign})")
        W_arr = np.ascontiguousarray(np.asarray(heads_W, dtype=np.float32))
        c_arr = np.ascontiguousarray(np.asarray(heads_c, dtype=np.float32))
        if W_arr.shape != (len(members_t), self.num_classes, self.dim):
            raise ValueError(f"heads_W shape {W_arr.shape} is invalid")
        if c_arr.shape != (len(members_t), self.num_classes):
            raise ValueError(f"heads_c shape {c_arr.shape} is invalid")
        if not (np.isfinite(W_arr).all() and np.isfinite(c_arr).all()):
            raise ValueError("member heads contain non-finite values")
        splits_t = tuple(splits)
        if isinstance(splits, str) or not splits_t or len(set(splits_t)) != len(splits_t):
            raise ValueError("splits must be a unique non-empty sequence")
        allowed = ("test",) if self.dataset == "waterbirds" else ("id_test", "test")
        for split in splits_t:
            if split not in allowed:
                raise KeyError(f"{self.dataset} pass2 splits must be in {allowed}")
        if limit is not None and limit < 1:
            raise ValueError("limit must be >= 1 or None")
        if not isinstance(frozen_config_hash, str) or len(frozen_config_hash) != 64:
            raise PermissionError("frozen_config_hash must be a sha256 string")

        pass2_config: dict[str, object] = {
            "experiment": "psv-b3-refit-pass2",
            "version": 1,
            "pass1_config_hash": self.config_hash,
            "members": [list(m) for m in members_t],
            "member_heads_sha256": [
                hashlib.sha256(W_arr[i].tobytes() + c_arr[i].tobytes()).hexdigest()
                for i in range(len(members_t))
            ],
            "b0_head": _head_meta(self.b0.W, self.b0.c),
            "splits": list(splits_t),
            "frozen_config_hash": frozen_config_hash,
            "bf16_autocast": use_bf16,
            "batch_size": self.batch_size,
            "limit": limit,
        }
        pass2_hash = config_hash(pass2_config)
        out_dir = self.run_dir / "pass2" / pass2_hash
        logits_path = out_dir / "logits.npz"
        meta_path = out_dir / "meta.json"
        if logits_path.exists() and meta_path.exists() and not overwrite:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("pass2_hash") != pass2_hash:
                raise RuntimeError(f"{meta_path} does not match pass2 hash")
            with np.load(logits_path, allow_pickle=False) as data:
                return RefitPass2Result(
                    run_dir=out_dir,
                    pass2_hash=pass2_hash,
                    members=members_t,
                    splits=splits_t,
                    base_logits={
                        s: np.array(data[f"{s}__base_logits"], copy=True)
                        for s in splits_t
                    },
                    b0_logits={
                        s: np.array(data[f"{s}__b0_logits"], copy=True)
                        for s in splits_t
                    },
                    member_logits={
                        s: np.array(data[f"{s}__member_logits"], copy=True)
                        for s in splits_t
                    },
                    elapsed_s=0.0,
                    images_processed=0,
                )

        data_by_split: dict[str, SplitData] = {}
        for split in splits_t:
            data = load_split_data(
                self.dataset,
                split,
                split_set=self.split_set,
                info=self.info,
                frozen_config_hash=frozen_config_hash,
            )
            if limit is not None and limit < data.n:
                data = SplitData(
                    name=data.name,
                    cache_key=data.cache_key,
                    indices=data.indices[:limit],
                    rows=data.rows[:limit],
                    labels=data.labels[:limit],
                    groups=data.groups[:limit],
                    images=data.images,
                )
            data_by_split[split] = data

        n_members = len(members_t)
        member_logits = {
            split: np.empty(
                (n_members, data.n, self.num_classes), dtype=np.float32
            )
            for split, data in data_by_split.items()
        }
        base_logits: dict[str, np.ndarray] = {}
        b0_logits: dict[str, np.ndarray] = {}
        images = 0
        start = time.perf_counter()
        try:
            self._restore_verify()
            for split, data in data_by_split.items():
                feats = self._features(data.images, data.rows)
                base_logits[split] = head_logits(
                    RefitHead(
                        self.base_W, self.base_c, self.base_l2, float("nan"), float("nan")
                    ),
                    feats,
                )
                b0_logits[split] = head_logits(self.b0, feats)
                images += 2 * data.n
            self._restore_verify()
            for j, (index, sign) in enumerate(members_t):
                apply_candidate(self.perturber, index, sign, self.sigma)
                head = RefitHead(
                    W_arr[j], c_arr[j], self.base_l2, float("nan"), float("nan")
                )
                for split, data in data_by_split.items():
                    feats = self._features(data.images, data.rows)
                    member_logits[split][j] = head_logits(head, feats)
                    images += data.n
                if verbose:
                    print(
                        f"  b3 pass2 member {j + 1}/{n_members}: "
                        f"(index={index}, sign={sign:+d})",
                        flush=True,
                    )
        finally:
            self._restore_verify()
        elapsed = time.perf_counter() - start

        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = logits_path.with_name(logits_path.name + ".tmp")
        arrays: dict[str, np.ndarray] = {
            "indices": np.array([i for i, _ in members_t], dtype=np.int64),
            "signs": np.array([s for _, s in members_t], dtype=np.int64),
        }
        for split in splits_t:
            arrays[f"{split}__base_logits"] = base_logits[split]
            arrays[f"{split}__b0_logits"] = b0_logits[split]
            arrays[f"{split}__member_logits"] = member_logits[split]
        with open(tmp, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(tmp, logits_path)
        meta_path.write_text(
            json.dumps(
                {
                    "pass2_hash": pass2_hash,
                    "config": pass2_config,
                    "run_dir": str(out_dir),
                    "sizes": {s: d.n for s, d in data_by_split.items()},
                    "n_members": n_members,
                    "elapsed_s": elapsed,
                    "images_processed": images,
                },
                indent=1,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return RefitPass2Result(
            run_dir=out_dir,
            pass2_hash=pass2_hash,
            members=members_t,
            splits=splits_t,
            base_logits=base_logits,
            b0_logits=b0_logits,
            member_logits=member_logits,
            elapsed_s=float(elapsed),
            images_processed=int(images),
        )


__all__ = [
    "BASE_HEAD_FEATURE_SPLITS",
    "BASE_HEAD_ROOT",
    "B3_GEOMETRY",
    "B3_SUBSET_SEED",
    "B3_SUBSET_SIZE",
    "FEATURE_ROOT",
    "K_VALUES",
    "MAX_K",
    "RefitEvaluator",
    "RefitHead",
    "RefitPass1Report",
    "RefitPass1Shard",
    "RefitPass2Result",
    "base_head_config",
    "build_train_subset",
    "ensure_base_head",
    "ensure_train_subset",
    "fit_head_fixed_l2",
    "head_logits",
    "indices_sha256",
    "load_train_subset",
    "rank_candidates",
    "save_train_subset",
    "subset_file",
    "vote_metrics",
]

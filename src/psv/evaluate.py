"""Two-pass PSV evaluator (SPEC.md §9.4).

Candidate identity is ``(master_seed, index, sign)`` with ``sign in {+1,-1}``.
``sign = -1`` is the antithetic mirror of ``sign = +1``: the same deterministic
``epsilon_index`` is used, negated (bitwise: ``eps(+1) == -eps(-1)``), so the
applied weights are ``theta0 + sign * sigma * S * eps_i``.  The head ``(W, c)``
is fixed from the Stage-1 probe and never refit here.

Pass 1
    For each candidate: write the perturbed weights from the fp32 master copy,
    forward the ``sel`` and ``val`` uint8-cache images (fp32 by default; bf16
    autocast is opt-in until the precision gate decides), and store the ``sel``
    logits (fp16) plus four rewards per candidate (``sel`` task metric, ``sel``
    mean CE, ``val`` task metric, ``val`` mean CE).  Shards hold 64 candidates
    by default and are written atomically under
    ``/data/hadar/radnopt-ssl/runs/<config_hash>/pass1/``.  Finished shards are
    validated and skipped on restart.  Weights are restored from the master at
    the end of every shard and compared bitwise.

Pass 2
    For an explicit list of ``(index, sign)`` members, compute fp32 logits on
    the requested guarded test splits (Waterbirds ``test``; FMoW ``id_test``
    and ``test``) plus the unperturbed base model.  Test indices are only
    reachable through ``SplitSet.test_indices(frozen_config_hash, split)``.

Backend: ``geometry='Glast'`` defaults to the cached last-block backend of
``psv.glast`` (only the last block + final norm run per candidate); pass
``backend='full'`` to force full forwards and ``backend='cached'`` explicitly
for tests.  Other geometries keep the full-forward path.

Determinism: candidate order is fixed (``i=0...+1,-1; i=1...+1,-1; ...``),
noise comes from ``psv.perturb.make_noise`` (sha256-seeded), and TF32 is
disabled for the fp32 path.  ``compute_logits`` is exposed for the precision
gate and for calibration.  After every batch the GPU is duty-cycled (adaptive
sleep proportional to the measured batch time) so our utilisation share stays
at or below 90% (``DEFAULT_UTIL_TARGET``).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np
import torch

from psv.backbone import Backbone
from psv.config import config_hash
from psv.data import (
    CACHE_ROOT,
    SUPPORTED_DATASETS,
    SplitSet,
    cache_rows,
    load_dataset_info,
    load_split_set,
    open_cache_memmap,
)
from psv.glast import CachedGlastBackend, GLAST_CACHE_ROOT
from psv.metrics import (
    cross_entropy,
    fmow_ignore_group_ids,
    worst_group_accuracy,
)
from psv.perturb import CALIBRATION_MASTER_SEED, Perturber, make_noise

RUN_ROOT = Path("/data/hadar/radnopt-ssl/runs")
DEFAULT_SHARD_SIZE = 64
DEFAULT_BATCH_SIZE = 128
DEFAULT_SLEEP_S = 0.0
DEFAULT_UTIL_TARGET = 0.90

#: Reward columns stored per candidate in pass 1.
REWARD_COLUMNS = ("sel_task", "sel_ce", "val_task", "val_ce")

#: Split-file name -> uint8 cache file name.
CACHE_KEYS: dict[str, dict[str, str]] = {
    "waterbirds": {
        "train": "train",
        "sel": "train",
        "sel_50": "train",
        "sel_200": "train",
        "sel_1000": "train",
        "val": "val",
        "test": "test",
    },
    "fmow": {
        "train": "train",
        "sel": "train",
        "val": "id_val",
        "id_test": "id_test",
        "test": "test",
    },
}

#: Guarded test splits available per dataset (pass 2 only).
TEST_SPLITS: dict[str, tuple[str, ...]] = {
    "waterbirds": ("test",),
    "fmow": ("id_test", "test"),
}

_ALL_TEST_NAMES = frozenset({"test", "id_test"})

#: Largest magnitude representable as a finite fp16 value.
_FP16_MAX = 65504.0


#: Name of the task metric stored in the pass-1 reward columns.
REWARD_METRIC = "worst_group_accuracy"


def _shard_payload_valid(
    payload: Mapping[str, np.ndarray],
    *,
    candidates: Sequence[tuple[int, int]],
    config_hash: str,
    n_sel: int,
    n_classes: int,
) -> bool:
    """Validate one pass-1 shard: config key, candidates, shapes, finiteness."""
    required = {"indices", "signs", "sel_logits", "rewards", "config_hash"}
    if not required <= set(payload):
        return False
    if str(payload["config_hash"].item()) != config_hash:
        return False
    expected_index = np.array([i for i, _ in candidates], dtype=np.int64)
    expected_sign = np.array([s for _, s in candidates], dtype=np.int64)
    if not np.array_equal(payload["indices"], expected_index):
        return False
    if not np.array_equal(payload["signs"], expected_sign):
        return False
    logits = payload["sel_logits"]
    rewards = payload["rewards"]
    if logits.dtype != np.float16:
        return False
    if logits.shape != (len(candidates), n_sel, n_classes):
        return False
    if rewards.shape != (len(candidates), len(REWARD_COLUMNS)):
        return False
    # Stored fp16 logits must be finite (an overflowed fp32 logit is inf here);
    # rewards are the scoring signal and must be finite too.
    if not np.isfinite(logits).all():
        return False
    if not np.isfinite(rewards).all():
        return False
    return True


def reward_ignore_group_ids(
    dataset: str, group_names: Sequence[object]
) -> tuple[int, ...]:
    """Group ids excluded from the task reward for ``dataset``.

    FMoW follows the official WILDS worst-region definition, which skips the
    ``"Other"`` region (see :func:`psv.metrics.fmow_ignore_group_ids`);
    Waterbirds keeps every group.  ``group_names`` must be the dataset's group
    names in group-id order (``psv.data.load_dataset_info(...).group_names``).
    """
    if dataset == "waterbirds":
        return ()
    if dataset == "fmow":
        return fmow_ignore_group_ids(group_names)
    raise ValueError(f"unsupported dataset {dataset!r}")


def reward_config(dataset: str, group_names: Sequence[object]) -> dict[str, object]:
    """Reward identity recorded in the hashed run config.

    Including the ignored group ids keys run results by the exact worst-group
    definition used to score each candidate.
    """
    return {
        "reward_metric": REWARD_METRIC,
        "reward_ignore_groups": list(reward_ignore_group_ids(dataset, group_names)),
    }


def split_hashes(
    split_set: SplitSet, sel_split: str, val_split: str
) -> dict[str, str]:
    """Content hashes of the pass-1 splits, keyed by their role in the run.

    Storing ``SplitSet.sha256`` (not just split names) in the config hash makes
    same-size split edits produce a different run directory instead of silently
    reusing existing pass-1 shards.
    """
    return {
        "sel": split_set.sha256(sel_split),
        "val": split_set.sha256(val_split),
    }


def validate_population_master_seed(master_seed: int) -> int:
    """Return a valid population ``master_seed``; reject the calibration seed.

    The reserved calibration seed would make population candidate indices
    ``0..n_probe-1`` bitwise-identical to the calibration probes (SPEC §6.4).
    """
    seed = int(master_seed)
    if seed < 0:
        raise ValueError("master_seed must be >= 0")
    if seed == CALIBRATION_MASTER_SEED:
        raise ValueError(
            f"master_seed {seed} is reserved for calibration probes; "
            "population runs need a different seed"
        )
    return seed


def _logits_to_fp16(logits: np.ndarray, *, label: str = "logits") -> np.ndarray:
    """Cast finite fp32 logits to fp16, refusing silent overflow to inf."""
    array = np.asarray(logits)
    if not np.isfinite(array).all():
        raise ValueError(f"{label} contain non-finite values")
    if (np.abs(array) > _FP16_MAX).any():
        raise ValueError(
            f"{label} exceed the fp16 range "
            f"(max|z|={float(np.abs(array).max()):.6g} > {_FP16_MAX:g}); "
            "refusing to store inf in a pass-1 shard"
        )
    return array.astype(np.float16)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _float32_array(value: np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        array = value.detach().float().cpu().numpy()
    else:
        array = np.asarray(value)
    if array.dtype != np.float32:
        array = array.astype(np.float32)
    array = np.ascontiguousarray(array)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def _sha256(array: np.ndarray) -> str:
    return hashlib.sha256(array.tobytes()).hexdigest()


def _head_arrays(
    W: np.ndarray | torch.Tensor, c: np.ndarray | torch.Tensor
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    W32 = _float32_array(W, "W")
    c32 = _float32_array(c, "c")
    if W32.ndim != 2 or W32.shape[0] < 2:
        raise ValueError(f"W must be (num_classes>=2, dim), got {W32.shape}")
    if c32.shape != (W32.shape[0],):
        raise ValueError(f"c must be ({W32.shape[0]},), got {c32.shape}")
    meta = {
        "num_classes": int(W32.shape[0]),
        "dim": int(W32.shape[1]),
        "W_sha256": _sha256(W32),
        "c_sha256": _sha256(c32),
        "weight_norm_fro": float(np.linalg.norm(W32.astype(np.float64))),
    }
    return W32, c32, meta


@contextmanager
def tf32_disabled() -> Iterator[None]:
    """Disable TF32 for the fp32 path (SPEC §9.3, precision gate baseline)."""
    if not torch.cuda.is_available():
        yield
        return
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn


def compute_logits(
    backbone: Backbone,
    W: np.ndarray,
    c: np.ndarray,
    images: np.ndarray | np.memmap,
    rows: np.ndarray,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    bf16: bool = False,
    sleep_s: float = DEFAULT_SLEEP_S,
    util_target: float | None = DEFAULT_UTIL_TARGET,
    backend: CachedGlastBackend | None = None,
    split: str | None = None,
) -> np.ndarray:
    """Return fp32 logits ``feats @ W.T + c`` for ``images[rows]``.

    ``W``/``c`` must be the fixed Stage-1 head.  The current working weights are
    used as-is, so callers apply the candidate first.  The GPU is duty-cycled
    after every batch: ``sleep_s`` is a minimum pause and ``util_target`` (when
    set) enforces a mean utilisation share of at most that value by sleeping
    proportionally to the measured batch time.

    ``backend`` (optional) replaces the full backbone forward by an activation
    cache; ``split`` then names the cache entry to read.  With ``backend=None``
    behaviour is unchanged.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if sleep_s < 0:
        raise ValueError("sleep_s must be >= 0")
    if util_target is not None and not (0.0 < util_target <= 1.0):
        raise ValueError("util_target must be in (0, 1] or None")
    W32 = _float32_array(W, "W")
    c32 = _float32_array(c, "c")
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 1:
        raise ValueError(f"rows must be 1-D, got {rows.shape}")
    if rows.size and (rows.min() < 0 or rows.max() >= len(images)):
        raise IndexError("row outside the cache memmap")
    if backend is not None:
        if split is None:
            raise ValueError("a logits backend requires an explicit split name")
        return backend.logits(
            images,
            rows,
            W=W32,
            c=c32,
            split=split,
            batch_size=batch_size,
            bf16=bf16,
            sleep_s=sleep_s,
            util_target=util_target,
        )
    W_t = torch.as_tensor(W32, dtype=torch.float32, device=backbone.device)
    c_t = torch.as_tensor(c32, dtype=torch.float32, device=backbone.device)
    out = np.empty((len(rows), W32.shape[0]), dtype=np.float32)
    with tf32_disabled():
        for start in range(0, len(rows), batch_size):
            stop = min(start + batch_size, len(rows))
            batch_start = time.perf_counter()
            batch = np.asarray(images[rows[start:stop]])
            feats = backbone.forward_features(batch, bf16=bf16).float()
            logits = feats @ W_t.T + c_t
            out[start:stop] = logits.detach().cpu().numpy()
            pause = float(sleep_s)
            if util_target is not None:
                busy = time.perf_counter() - batch_start
                pause = max(pause, busy * (1.0 / util_target - 1.0))
            if pause > 0:
                time.sleep(pause)
    if not np.isfinite(out).all():
        raise FloatingPointError("non-finite logits")
    return out


def signed_noise(
    perturber: Perturber, index: int, sign: int, tensor_name: str
) -> torch.Tensor:
    """``sign * eps_index`` for one tensor (``eps(+1) == -eps(-1)`` bitwise)."""
    if sign not in (1, -1):
        raise ValueError(f"sign must be +1 or -1, got {sign!r}")
    shape = perturber.master[tensor_name].shape
    eps = make_noise(
        perturber.master_seed,
        int(index),
        tensor_name,
        shape,
        device=perturber.master[tensor_name].device,
        dtype=torch.float32,
    )
    return eps if sign == 1 else -eps


def apply_candidate(
    perturber: Perturber, index: int, sign: int, sigma: float
) -> None:
    """Write ``theta0 + sign*sigma*S*eps_index`` into the working weights."""
    if sign not in (1, -1):
        raise ValueError(f"sign must be +1 or -1, got {sign!r}")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(f"sigma must be finite and >= 0, got {sigma!r}")
    perturber.restore()
    if sigma == 0.0:
        # The base model: leave the bitwise-exact master in place.
        return
    with torch.no_grad():
        for name, param in perturber.params.items():
            scale = perturber.scales[name]
            if scale == 0.0:
                continue
            noise = signed_noise(perturber, index, sign, name)
            param.data.copy_(
                perturber.master[name] + (float(sigma) * scale) * noise
            )


def candidate_pairs(n_pairs: int) -> list[tuple[int, int]]:
    """Canonical candidate order: ``(0,+1),(0,-1),(1,+1),(1,-1),...``."""
    if n_pairs < 1:
        raise ValueError(f"n_pairs must be >= 1, got {n_pairs!r}")
    out: list[tuple[int, int]] = []
    for index in range(int(n_pairs)):
        out.append((index, 1))
        out.append((index, -1))
    return out


@dataclass(frozen=True)
class SplitData:
    """Indices, cache rows, labels/groups, and the uint8 memmap for one split."""

    name: str
    cache_key: str
    indices: np.ndarray
    rows: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    images: np.memmap

    @property
    def n(self) -> int:
        return int(len(self.indices))


def load_split_data(
    dataset: str,
    split: str,
    *,
    split_set: SplitSet | None = None,
    info=None,
    frozen_config_hash: str | None = None,
    cache_root: Path = CACHE_ROOT,
) -> SplitData:
    """Resolve a split to cache rows, labels and groups.

    Guarded test splits require ``frozen_config_hash`` and go through
    :meth:`SplitSet.test_indices`; selection/train paths cannot reach them.
    """
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"unsupported dataset {dataset!r}")
    if split not in CACHE_KEYS[dataset]:
        raise KeyError(
            f"{dataset} has no cached split {split!r}; have {sorted(CACHE_KEYS[dataset])}"
        )
    split_set = split_set if split_set is not None else load_split_set(dataset)
    info = info if info is not None else load_dataset_info(dataset)
    if split in _ALL_TEST_NAMES:
        if frozen_config_hash is None:
            raise PermissionError(
                f"test split {split!r} requires frozen_config_hash"
            )
        indices = split_set.test_indices(frozen_config_hash, split)
    else:
        indices = split_set.indices(split)
    cache_key = CACHE_KEYS[dataset][split]
    images = open_cache_memmap(dataset, cache_key, cache_root=cache_root)
    rows = cache_rows(dataset, cache_key, indices, cache_root=cache_root)
    labels = np.asarray(info.labels[indices], dtype=np.int64)
    groups = np.asarray(info.group_ids[indices], dtype=np.int64)
    assert len(rows) == len(indices) == len(labels) == len(groups)
    return SplitData(
        name=split,
        cache_key=cache_key,
        indices=np.asarray(indices, dtype=np.int64),
        rows=rows,
        labels=labels,
        groups=groups,
        images=images,
    )


def _rewards(
    logits: np.ndarray,
    data: SplitData,
    *,
    ignore_groups: Sequence[int] = (),
) -> tuple[float, float]:
    """Task reward and mean CE for one split.

    ``ignore_groups`` is forwarded to :func:`worst_group_accuracy`; callers pass
    :func:`reward_ignore_group_ids` for the dataset so FMoW skips ``"Other"``.
    """
    pred = logits.argmax(axis=-1)
    task = worst_group_accuracy(
        data.labels, pred, data.groups, ignore_groups=ignore_groups
    )
    ce = cross_entropy(logits, data.labels)
    return float(task), float(ce)


# ---------------------------------------------------------------------------
# pass 1 / pass 2 records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pass1Report:
    run_dir: Path
    config_hash: str
    n_pairs: int
    n_candidates: int
    n_shards: int
    n_computed: int
    n_skipped: int
    complete: bool
    elapsed_s: float
    images_processed: int
    shard_paths: tuple[Path, ...]

    @property
    def images_per_s(self) -> float:
        return float(self.images_processed) / max(self.elapsed_s, 1e-9)


@dataclass(frozen=True)
class Pass1Shard:
    shard: int
    indices: np.ndarray
    signs: np.ndarray
    sel_logits: np.ndarray
    rewards: np.ndarray
    path: Path


@dataclass(frozen=True)
class Pass2Result:
    run_dir: Path
    pass2_hash: str
    members: tuple[tuple[int, int], ...]
    splits: tuple[str, ...]
    base_logits: dict[str, np.ndarray]
    member_logits: dict[str, np.ndarray]
    elapsed_s: float
    images_processed: int

    @property
    def images_per_s(self) -> float:
        return float(self.images_processed) / max(self.elapsed_s, 1e-9)


class TwoPassEvaluator:
    """Fixed-head two-pass evaluator for one (model, dataset, geometry, sigma)."""

    def __init__(
        self,
        backbone: Backbone,
        W: np.ndarray | torch.Tensor,
        c: np.ndarray | torch.Tensor,
        dataset: str,
        geometry: str,
        sigma: float,
        master_seed: int,
        *,
        sel_split: str = "sel",
        val_split: str = "val",
        bf16: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
        shard_size: int = DEFAULT_SHARD_SIZE,
        sleep_s: float = DEFAULT_SLEEP_S,
        backend: str = "auto",
        glast_cache_root: Path | str = GLAST_CACHE_ROOT,
        run_root: Path | str = RUN_ROOT,
    ):
        if dataset not in SUPPORTED_DATASETS:
            raise ValueError(f"unsupported dataset {dataset!r}")
        if backend not in ("auto", "full", "cached"):
            raise ValueError(
                f"backend must be 'auto', 'full' or 'cached', got {backend!r}"
            )
        if sel_split in _ALL_TEST_NAMES or val_split in _ALL_TEST_NAMES:
            raise ValueError("pass 1 may not read guarded test splits")
        if batch_size < 1 or shard_size < 1:
            raise ValueError("batch_size and shard_size must be >= 1")
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError(f"sigma must be finite and >= 0, got {sigma!r}")
        population_seed = validate_population_master_seed(master_seed)
        if sleep_s < 0:
            raise ValueError("sleep_s must be >= 0")

        self.backbone = backbone
        self.W, self.c, self.head_meta = _head_arrays(W, c)
        self.dataset = dataset
        self.geometry = geometry
        self.sigma = float(sigma)
        self.master_seed = population_seed
        self.sel_split = sel_split
        self.val_split = val_split
        self.bf16 = bool(bf16)
        self.batch_size = int(batch_size)
        self.shard_size = int(shard_size)
        self.sleep_s = float(sleep_s)
        self.run_root = Path(run_root)
        self.backend_name = (
            ("cached" if geometry == "Glast" else "full")
            if backend == "auto"
            else backend
        )
        if self.backend_name == "cached" and geometry != "Glast":
            raise ValueError(
                "the cached activation backend is only valid for geometry 'Glast'"
            )
        self.glast_cache_root = Path(glast_cache_root)

        self.perturber = Perturber(
            backbone.model,
            backbone.master,
            geometry=geometry,
            master_seed=self.master_seed,
        )
        self.split_set = load_split_set(dataset)
        self.info = load_dataset_info(dataset)
        self.reward_ignore_groups = reward_ignore_group_ids(
            dataset, self.info.group_names
        )
        self.sel = load_split_data(
            dataset, sel_split, split_set=self.split_set, info=self.info
        )
        self.val = load_split_data(
            dataset, val_split, split_set=self.split_set, info=self.info
        )
        self._split_cache: dict[tuple[str, str | None], SplitData] = {
            (sel_split, None): self.sel,
            (val_split, None): self.val,
        }
        self._base_cache: dict[tuple[str, str | None, bool], np.ndarray] = {}
        self.backend: CachedGlastBackend | None = None
        self.glast_cache_dtype: str | None = None
        if self.backend_name == "cached":
            self.backend = CachedGlastBackend(
                backbone, dataset, cache_root=self.glast_cache_root
            )
            sel_entry = self.backend.bind_split(sel_split, self.sel.rows)
            self.backend.bind_split(val_split, self.val.rows)
            self.glast_cache_dtype = str(sel_entry["dtype"])

        self.config: dict[str, object] = {
            "experiment": "psv-two-pass-pass1",
            "version": 1,
            "model": backbone.name,
            "checkpoint_id": backbone.checkpoint_id,
            "dataset": dataset,
            "geometry": geometry,
            "sigma": self.sigma,
            "master_seed": self.master_seed,
            "head": dict(self.head_meta),
            "sel_split": sel_split,
            "val_split": val_split,
            "split_sha256": split_hashes(self.split_set, sel_split, val_split),
            "bf16_autocast": self.bf16,
            "batch_size": self.batch_size,
            "shard_size": self.shard_size,
            "logits_backend": self.backend_name,
            "tf32": False,
            "candidate_order": "for i in range(n_pairs): (i,+1),(i,-1)",
            **reward_config(dataset, self.info.group_names),
        }
        if self.backend_name == "cached":
            self.config["glast_cache"] = {
                "root": str(self.glast_cache_root),
                "dtype": self.glast_cache_dtype,
                "entry_point": "last_block+final_norm",
            }
        self.config_hash = config_hash(self.config)
        self.run_dir = self.run_root / self.config_hash
        self.pass1_dir = self.run_dir / "pass1"
        self.pass1_dir.mkdir(parents=True, exist_ok=True)
        self._write_json_once(self.run_dir / "run.json", self.config)

    # -- bookkeeping -------------------------------------------------------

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
        """Restore theta0 and assert bitwise equality for every master tensor."""
        self.perturber.restore()
        bad = [
            name
            for name, param in self.perturber.params.items()
            if not torch.equal(param.detach(), self.perturber.master[name])
        ]
        if bad:
            raise RuntimeError(f"restore not bitwise for {len(bad)} tensors: {bad[:3]}")

    def split_data(
        self, split: str, *, frozen_config_hash: str | None = None
    ) -> SplitData:
        key = (split, frozen_config_hash)
        if key not in self._split_cache:
            data = load_split_data(
                self.dataset,
                split,
                split_set=self.split_set,
                info=self.info,
                frozen_config_hash=frozen_config_hash,
            )
            if self.backend is not None:
                self.backend.bind_split(split, data.rows)
            self._split_cache[key] = data
        return self._split_cache[key]

    def _logits(self, data: SplitData, bf16: bool) -> np.ndarray:
        """Logits for one split through the configured backend (full or cached)."""
        return compute_logits(
            self.backbone,
            self.W,
            self.c,
            data.images,
            data.rows,
            batch_size=self.batch_size,
            bf16=bf16,
            sleep_s=self.sleep_s,
            backend=self.backend,
            split=data.name,
        )

    def shard_path(self, shard: int) -> Path:
        return self.pass1_dir / f"shard_{shard:05d}.npz"

    # -- pass 1 ------------------------------------------------------------

    def _shard_valid(self, path: Path, candidates: Sequence[tuple[int, int]]) -> bool:
        if not path.exists():
            return False
        try:
            with np.load(path, allow_pickle=False) as data:
                payload = {name: data[name] for name in data.files}
            return _shard_payload_valid(
                payload,
                candidates=candidates,
                config_hash=self.config_hash,
                n_sel=self.sel.n,
                n_classes=self.W.shape[0],
            )
        except (OSError, ValueError, KeyError):
            return False

    def _compute_shard(
        self, shard: int, candidates: Sequence[tuple[int, int]]
    ) -> tuple[float, int]:
        logits16 = np.empty(
            (len(candidates), self.sel.n, self.W.shape[0]), dtype=np.float16
        )
        rewards = np.empty(
            (len(candidates), len(REWARD_COLUMNS)), dtype=np.float32
        )
        images = 0
        start = time.perf_counter()
        try:
            for j, (index, sign) in enumerate(candidates):
                apply_candidate(self.perturber, index, sign, self.sigma)
                z_sel = self._logits(self.sel, self.bf16)
                z_val = self._logits(self.val, self.bf16)
                images += self.sel.n + self.val.n
                logits16[j] = _logits_to_fp16(
                    z_sel, label=f"sel logits (candidate {index},{sign:+d})"
                )
                rewards[j, 0], rewards[j, 1] = _rewards(
                    z_sel, self.sel, ignore_groups=self.reward_ignore_groups
                )
                rewards[j, 2], rewards[j, 3] = _rewards(
                    z_val, self.val, ignore_groups=self.reward_ignore_groups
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
                config_hash=np.array(self.config_hash),
            )
        os.replace(tmp, path)
        return elapsed, images

    def run_pass1(
        self,
        n_pairs: int,
        *,
        overwrite: bool = False,
        stop_after_shards: int | None = None,
        verbose: bool = False,
    ) -> Pass1Report:
        """Score ``2 * n_pairs`` candidates on ``sel`` and ``val`` in shards."""
        candidates = candidate_pairs(n_pairs)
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
                "num_classes": int(self.W.shape[0]),
                "shard_size": self.shard_size,
                "reward_metric": REWARD_METRIC,
                "reward_ignore_groups": list(self.reward_ignore_groups),
            },
        )
        start = time.perf_counter()
        for shard in range(n_shards):
            chunk = candidates[shard * self.shard_size : (shard + 1) * self.shard_size]
            path = self.shard_path(shard)
            if path.exists() and not overwrite:
                if self._shard_valid(path, chunk):
                    skipped += 1
                    if verbose:
                        print(f"  pass1 shard {shard}: finished, skipped", flush=True)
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
                    f"  pass1 shard {shard}: {len(chunk)} candidates "
                    f"{shard_images} images in {shard_elapsed:.1f}s "
                    f"({shard_images / max(shard_elapsed, 1e-9):.1f} img/s)",
                    flush=True,
                )
            if stop_after_shards is not None and computed >= stop_after_shards:
                break
        if elapsed == 0.0:
            elapsed = time.perf_counter() - start
        complete = all(self.shard_path(s).exists() for s in range(n_shards))
        return Pass1Report(
            run_dir=self.run_dir,
            config_hash=self.config_hash,
            n_pairs=int(n_pairs),
            n_candidates=len(candidates),
            n_shards=n_shards,
            n_computed=computed,
            n_skipped=skipped,
            complete=complete,
            elapsed_s=float(elapsed),
            images_processed=int(images),
            shard_paths=tuple(self.shard_path(s) for s in range(n_shards)),
        )

    def iter_pass1(self, n_pairs: int) -> Iterator[Pass1Shard]:
        """Yield validated shards in candidate order; raises if any is missing."""
        candidates = candidate_pairs(n_pairs)
        n_shards = (len(candidates) + self.shard_size - 1) // self.shard_size
        for shard in range(n_shards):
            chunk = candidates[shard * self.shard_size : (shard + 1) * self.shard_size]
            path = self.shard_path(shard)
            if not self._shard_valid(path, chunk):
                raise RuntimeError(f"missing or invalid pass1 shard {path}")
            with np.load(path, allow_pickle=False) as data:
                yield Pass1Shard(
                    shard=shard,
                    indices=np.array(data["indices"], copy=True),
                    signs=np.array(data["signs"], copy=True),
                    sel_logits=np.array(data["sel_logits"], copy=True),
                    rewards=np.array(data["rewards"], copy=True),
                    path=path,
                )

    def load_pass1(self, n_pairs: int) -> Pass1Shard:
        """Concatenate all pass-1 shards into one in-memory record."""
        chunks = list(self.iter_pass1(n_pairs))
        if not chunks:
            raise RuntimeError("no shards")
        return Pass1Shard(
            shard=-1,
            indices=np.concatenate([s.indices for s in chunks]),
            signs=np.concatenate([s.signs for s in chunks]),
            sel_logits=np.concatenate([s.sel_logits for s in chunks], axis=0),
            rewards=np.concatenate([s.rewards for s in chunks], axis=0),
            path=self.pass1_dir,
        )

    # -- base / single candidate ----------------------------------------

    def base_logits(
        self,
        split: str,
        *,
        frozen_config_hash: str | None = None,
        bf16: bool | None = None,
    ) -> np.ndarray:
        """fp32 base-model logits on ``split`` (weights restored from theta0)."""
        use_bf16 = self.bf16 if bf16 is None else bool(bf16)
        key = (split, frozen_config_hash, use_bf16)
        if key in self._base_cache:
            return self._base_cache[key]
        data = self.split_data(split, frozen_config_hash=frozen_config_hash)
        self._restore_verify()
        logits = self._logits(data, use_bf16)
        self._restore_verify()
        self._base_cache[key] = logits
        return logits

    def candidate_logits(
        self,
        index: int,
        sign: int,
        split: str,
        *,
        frozen_config_hash: str | None = None,
        bf16: bool | None = None,
    ) -> np.ndarray:
        """fp32 logits for one candidate on ``split``; restores afterwards."""
        use_bf16 = self.bf16 if bf16 is None else bool(bf16)
        data = self.split_data(split, frozen_config_hash=frozen_config_hash)
        apply_candidate(self.perturber, index, sign, self.sigma)
        try:
            logits = self._logits(data, use_bf16)
        finally:
            self._restore_verify()
        return logits

    # -- pass 2 ------------------------------------------------------------

    def run_pass2(
        self,
        members: Sequence[tuple[int, int]],
        splits: Sequence[str],
        *,
        frozen_config_hash: str,
        bf16: bool | None = None,
        limit: int | None = None,
        overwrite: bool = False,
        verbose: bool = False,
    ) -> Pass2Result:
        """Test logits for the given members plus the base model (guarded)."""
        use_bf16 = self.bf16 if bf16 is None else bool(bf16)
        members_t = tuple((int(i), int(s)) for i, s in members)
        if not members_t:
            raise ValueError("members must be non-empty")
        if len(set(members_t)) != len(members_t):
            raise ValueError("duplicate (index, sign) members")
        for index, sign in members_t:
            if index < 0:
                raise ValueError(f"negative candidate index {index}")
            if sign not in (1, -1):
                raise ValueError(f"sign must be +1 or -1, got {sign}")
        splits_t = tuple(splits)
        if isinstance(splits, str) or not splits_t:
            raise ValueError("splits must be a non-empty sequence of split names")
        if len(set(splits_t)) != len(splits_t):
            raise ValueError("splits must be unique")
        allowed = TEST_SPLITS[self.dataset]
        for split in splits_t:
            if split not in allowed:
                raise KeyError(
                    f"{self.dataset} pass2 splits must be in {allowed}, got {split!r}"
                )
        if limit is not None and limit < 1:
            raise ValueError("limit must be >= 1 or None")
        if not isinstance(frozen_config_hash, str):
            raise PermissionError("frozen_config_hash must be a sha256 string")

        pass2_config: dict[str, object] = {
            "experiment": "psv-two-pass-pass2",
            "version": 1,
            "pass1_config_hash": self.config_hash,
            "members": [list(m) for m in members_t],
            "splits": list(splits_t),
            "frozen_config_hash": frozen_config_hash,
            "bf16_autocast": use_bf16,
            "batch_size": self.batch_size,
            "logits_backend": self.backend_name,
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
                base = {
                    split: np.array(data[f"{split}__base_logits"], copy=True)
                    for split in splits_t
                }
                member = {
                    split: np.array(data[f"{split}__member_logits"], copy=True)
                    for split in splits_t
                }
            return Pass2Result(
                run_dir=out_dir,
                pass2_hash=pass2_hash,
                members=members_t,
                splits=splits_t,
                base_logits=base,
                member_logits=member,
                elapsed_s=0.0,
                images_processed=0,
            )

        data_by_split: dict[str, SplitData] = {}
        for split in splits_t:
            data = self.split_data(split, frozen_config_hash=frozen_config_hash)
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

        base_logits: dict[str, np.ndarray] = {}
        member_logits = {
            split: np.empty(
                (len(members_t), data.n, self.W.shape[0]), dtype=np.float32
            )
            for split, data in data_by_split.items()
        }
        images = 0
        start = time.perf_counter()
        try:
            self._restore_verify()
            for split, data in data_by_split.items():
                base_logits[split] = self._logits(data, use_bf16)
                images += data.n
            self._restore_verify()
            for j, (index, sign) in enumerate(members_t):
                apply_candidate(self.perturber, index, sign, self.sigma)
                for split, data in data_by_split.items():
                    member_logits[split][j] = self._logits(data, use_bf16)
                    images += data.n
                if verbose:
                    print(
                        f"  pass2 member {j + 1}/{len(members_t)}: "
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
            arrays[f"{split}__member_logits"] = member_logits[split]
        with open(tmp, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(tmp, logits_path)
        meta = {
            "pass2_hash": pass2_hash,
            "config": pass2_config,
            "run_dir": str(out_dir),
            "sizes": {split: data.n for split, data in data_by_split.items()},
            "n_members": len(members_t),
            "elapsed_s": elapsed,
            "images_processed": images,
            "images_per_s": images / max(elapsed, 1e-9),
        }
        meta_path.write_text(
            json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        return Pass2Result(
            run_dir=out_dir,
            pass2_hash=pass2_hash,
            members=members_t,
            splits=splits_t,
            base_logits=base_logits,
            member_logits=member_logits,
            elapsed_s=float(elapsed),
            images_processed=int(images),
        )


__all__ = [
    "CACHE_KEYS",
    "CachedGlastBackend",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_SHARD_SIZE",
    "DEFAULT_SLEEP_S",
    "DEFAULT_UTIL_TARGET",
    "Pass1Report",
    "Pass1Shard",
    "Pass2Result",
    "REWARD_COLUMNS",
    "REWARD_METRIC",
    "RUN_ROOT",
    "SplitData",
    "TEST_SPLITS",
    "TwoPassEvaluator",
    "apply_candidate",
    "candidate_pairs",
    "compute_logits",
    "load_split_data",
    "reward_config",
    "reward_ignore_group_ids",
    "signed_noise",
    "tf32_disabled",
]

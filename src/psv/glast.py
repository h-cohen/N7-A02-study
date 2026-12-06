"""Last-block activation caching for the Glast geometry (SPEC.md §6.3, §12).

``Glast`` perturbs only the last transformer block plus the final layernorm
(``psv.perturb``).  Everything before that block is therefore identical for
every candidate, so the hidden states *entering* the last block are cached once
per ``(model, dataset, split)`` and a candidate forward then runs only

    cached hidden -> last transformer block -> final layernorm -> CLS

and finally ``logits = CLS @ W.T + c`` with the fixed Stage-1 probe head.

Cache layout (one memmap per split, fp16 by default)::

    /data/hadar/radnopt-ssl/glastcache/<model>/<dataset>_<split>.npy
    /data/hadar/radnopt-ssl/glastcache/<model>/manifest.json

The memmap is written chunk by chunk and the manifest records ``chunks_done``
so an interrupted build resumes without recomputation.  Row ``k`` of the cache
corresponds to ``rows[k]`` of the split's uint8 image cache (the same order used
by ``psv.evaluate.load_split_data``); the manifest stores a sha256 of that rows
array so the cache is refused if the split rows ever change.

The backend reproduces the full-forward Glast result up to fp16 storage of the
cached activations; :func:`psv.evaluate.compute_logits` dispatches to it when
``backend=`` is given (see :class:`CachedGlastBackend`).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np
import torch
from torch import nn

from psv.backbone import Backbone, IMAGE_SHAPE, block_id

GLAST_CACHE_ROOT = Path("/data/hadar/radnopt-ssl/glastcache")
CACHE_FORMAT = "psv-glast-cache-v1"
CACHE_DTYPE = np.float16
DEFAULT_CACHE_BATCH_SIZE = 128
DEFAULT_CACHE_CHUNK = 256


# ---------------------------------------------------------------------------
# manifest helpers
# ---------------------------------------------------------------------------


def manifest_path(model: str, cache_root: Path | str = GLAST_CACHE_ROOT) -> Path:
    return Path(cache_root) / model / "manifest.json"


def cache_file(
    model: str,
    dataset: str,
    split: str,
    cache_root: Path | str = GLAST_CACHE_ROOT,
) -> Path:
    return Path(cache_root) / model / f"{dataset}_{split}.npy"


def entry_key(dataset: str, split: str) -> str:
    return f"{dataset}_{split}"


def _load_manifest(model: str, cache_root: Path | str) -> dict:
    path = manifest_path(model, cache_root)
    if not path.exists():
        return {
            "format": CACHE_FORMAT,
            "model": model,
            "entries": {},
        }
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("format") != CACHE_FORMAT:
        raise ValueError(f"{path}: unsupported cache format {manifest.get('format')!r}")
    if manifest.get("model") != model:
        raise ValueError(f"{path}: model mismatch {manifest.get('model')!r}")
    return manifest


def _save_manifest(model: str, manifest: dict, cache_root: Path | str) -> None:
    path = manifest_path(model, cache_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sha256_rows(rows: np.ndarray) -> str:
    arr = np.ascontiguousarray(rows, dtype="<i8")
    return hashlib.sha256(arr.tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# module resolution
# ---------------------------------------------------------------------------


def _block_prefix(name: str) -> str | None:
    """``encoder.layer.11.attention`` -> ``encoder.layer.11`` (module path)."""
    parts = name.split(".")
    for i, token in enumerate(parts):
        if token.isdigit() and i > 0 and parts[i - 1] in ("layer", "layers"):
            return ".".join(parts[: i + 1])
    return None


def last_block(model: nn.Module) -> tuple[str, nn.Module]:
    """Return ``(qualified_name, module)`` of the last transformer block."""
    modules = dict(model.named_modules())
    by_block: dict[int, set[str]] = {}
    for name in modules:
        bid = block_id(name)
        if bid is None:
            continue
        prefix = _block_prefix(name)
        if prefix is not None:
            by_block.setdefault(bid, set()).add(prefix)
    if not by_block:
        raise ValueError("no transformer blocks found in named modules")
    last = max(by_block)
    prefixes = sorted(by_block[last], key=lambda name: (name.count("."), len(name)))
    for name in prefixes:
        module = modules.get(name)
        if isinstance(module, nn.Module):
            return name, module
    raise ValueError(f"no module found for last block {last}")


def final_norm(model: nn.Module) -> tuple[str, nn.Module]:
    """Return ``(qualified_name, module)`` of the final layernorm."""
    for name, module in model.named_modules():
        if name in ("layernorm", "encoder.layernorm", "norm") and isinstance(
            module, nn.LayerNorm
        ):
            return name, module
    raise ValueError("no final LayerNorm found (looked for layernorm/norm)")


def sequence_length(model: nn.Module) -> int:
    """Number of tokens entering the last block for a 224x224 input (+CLS)."""
    config = model.config
    patch = getattr(config, "patch_size", None)
    if patch is None:
        raise ValueError("model config has no patch_size")
    grid = IMAGE_SHAPE[0] // int(patch)
    if grid * int(patch) != IMAGE_SHAPE[0]:
        raise ValueError(f"patch size {patch} does not divide {IMAGE_SHAPE[0]}")
    return grid * grid + 1


@contextmanager
def _capture_input(block: nn.Module) -> Iterator[dict[str, torch.Tensor]]:
    """Capture the tensor passed *into* ``block`` on each forward."""
    box: dict[str, torch.Tensor] = {}

    def hook(module: nn.Module, args, kwargs) -> None:  # noqa: ARG001
        hidden = kwargs.get("hidden_states")
        if hidden is None and args:
            hidden = args[0]
        if not isinstance(hidden, torch.Tensor):
            raise TypeError("last block received no tensor hidden_states")
        box["hidden"] = hidden.detach()

    handle = block.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        yield box
    finally:
        handle.remove()


# ---------------------------------------------------------------------------
# cache construction
# ---------------------------------------------------------------------------


def _entry_matches(
    entry: Mapping, backbone: Backbone, dataset: str, split: str, rows_sha: str
) -> bool:
    return (
        entry.get("dataset") == dataset
        and entry.get("split") == split
        and entry.get("model") == backbone.name
        and entry.get("checkpoint_id") == backbone.checkpoint_id
        and entry.get("rows_sha256") == rows_sha
        and int(entry.get("hidden_size", -1)) == backbone.hidden_size
        and int(entry.get("seq_len", -1)) == sequence_length(backbone.model)
    )


def build_cache(
    backbone: Backbone,
    dataset: str,
    split: str,
    images: np.ndarray | np.memmap,
    rows: np.ndarray,
    *,
    cache_root: Path | str = GLAST_CACHE_ROOT,
    dtype: np.dtype | type = CACHE_DTYPE,
    batch_size: int = DEFAULT_CACHE_BATCH_SIZE,
    chunk_size: int = DEFAULT_CACHE_CHUNK,
    overwrite: bool = False,
    max_chunks: int | None = None,
    verbose: bool = False,
) -> dict:
    """Cache last-block inputs for ``images[rows]`` for one split.

    The build is resumable: completed chunks are recorded in the manifest and
    skipped on restart.  Returns the manifest entry (with ``chunks_done``).
    """
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 1:
        raise ValueError(f"rows must be 1-D, got {rows.shape}")
    if batch_size < 1 or chunk_size < 1:
        raise ValueError("batch_size and chunk_size must be >= 1")
    if max_chunks is not None and max_chunks < 1:
        raise ValueError("max_chunks must be >= 1 or None")
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError(f"cache dtype must be float16 or float32, got {dtype}")
    if rows.size and (rows.min() < 0 or rows.max() >= len(images)):
        raise IndexError("row outside the image cache memmap")

    dataset = str(dataset)
    split = str(split)
    key = entry_key(dataset, split)
    rows_sha = _sha256_rows(rows)
    n = int(len(rows))
    seq_len = sequence_length(backbone.model)
    hidden = backbone.hidden_size
    path = cache_file(backbone.name, dataset, split, cache_root)

    manifest = _load_manifest(backbone.name, cache_root)
    entries = manifest.setdefault("entries", {})
    entry = entries.get(key)

    if entry is not None and not overwrite:
        if not _entry_matches(entry, backbone, dataset, split, rows_sha):
            raise RuntimeError(
                f"existing cache entry {key!r} does not match this model/split/rows; "
                "pass overwrite=True to rebuild"
            )
        expected_dtype = np.dtype(entry["dtype"])
        if expected_dtype != dtype:
            raise RuntimeError(
                f"existing cache {key!r} has dtype {expected_dtype}, requested {dtype}; "
                "pass overwrite=True to rebuild"
            )
        if entry.get("complete"):
            if not path.exists():
                raise RuntimeError(f"manifest says {key!r} is complete but {path} is missing")
            return entry
        if not path.exists():
            entry["chunks_done"] = 0
    elif overwrite and entry is not None:
        entry = None

    if overwrite and path.exists():
        path.unlink()

    if entry is None:
        entries.pop(key, None)
        entry = {
            "dataset": dataset,
            "split": split,
            "model": backbone.name,
            "checkpoint_id": backbone.checkpoint_id,
            "cache_path": str(path),
            "hidden_size": hidden,
            "seq_len": seq_len,
            "last_block": last_block(backbone.model)[0],
            "final_norm": final_norm(backbone.model)[0],
            "source_image_cache": (
                str(getattr(images, "filename")) if getattr(images, "filename", None) else None
            ),
            "source_indices_sha256": _sha256_rows(rows),
            "rows_sha256": rows_sha,
            "count": n,
            "shape": [n, seq_len, hidden],
            "dtype": str(dtype),
            "batch_size": int(batch_size),
            "chunk_size": int(chunk_size),
            "chunks_total": (n + chunk_size - 1) // chunk_size if n else 0,
            "chunks_done": 0,
            "complete": False,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        entries[key] = entry
        path.parent.mkdir(parents=True, exist_ok=True)
        mm = np.lib.format.open_memmap(
            path, mode="w+", dtype=dtype, shape=(n, seq_len, hidden)
        )
        del mm
        _save_manifest(backbone.name, manifest, cache_root)

    # Chunk boundaries must match the ones recorded in an interrupted build.
    chunk_size = int(entry["chunk_size"])
    mm = np.load(path, mmap_mode="r+")
    if tuple(mm.shape) != (n, seq_len, hidden) or mm.dtype != dtype:
        raise RuntimeError(
            f"{path}: shape/dtype {mm.shape}/{mm.dtype} != {(n, seq_len, hidden)}/{dtype}"
        )

    chunks_total = int(entry["chunks_total"])
    chunks_done = int(entry["chunks_done"])
    _, block = last_block(backbone.model)
    backbone.restore()
    start = time.perf_counter()
    image_count = 0
    chunks_built = 0
    try:
        with _capture_input(block) as box:
            for chunk in range(chunks_done, chunks_total):
                lo = chunk * chunk_size
                hi = min(lo + chunk_size, n)
                for b0 in range(lo, hi, batch_size):
                    b1 = min(b0 + batch_size, hi)
                    batch = np.asarray(images[rows[b0:b1]])
                    backbone.forward_features(batch)
                    hidden_states = box.get("hidden")
                    if hidden_states is None:
                        raise RuntimeError("last-block input was not captured")
                    if hidden_states.shape != (b1 - b0, seq_len, hidden):
                        raise RuntimeError(
                            f"captured shape {tuple(hidden_states.shape)} != "
                            f"{(b1 - b0, seq_len, hidden)}"
                        )
                    mm[b0:b1] = hidden_states.float().cpu().numpy().astype(dtype)
                    image_count += b1 - b0
                mm.flush()
                entry["chunks_done"] = chunk + 1
                _save_manifest(backbone.name, manifest, cache_root)
                if verbose and (chunk + 1 == chunks_total or (chunk + 1) % 10 == 0):
                    elapsed = time.perf_counter() - start
                    print(
                        f"  glast cache {backbone.name}/{key}: "
                        f"chunk {chunk + 1}/{chunks_total} "
                        f"({image_count} imgs, {image_count / max(elapsed, 1e-9):.1f} img/s)",
                        flush=True,
                    )
                chunks_built += 1
                if max_chunks is not None and chunks_built >= max_chunks:
                    break
    finally:
        backbone.restore()

    entry["complete"] = int(entry["chunks_done"]) >= chunks_total
    entry["elapsed_s"] = time.perf_counter() - start
    entry["images_written"] = image_count
    if entry["complete"]:
        entry["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    _save_manifest(backbone.name, manifest, cache_root)
    return entry


def open_cache(
    backbone: Backbone,
    dataset: str,
    split: str,
    rows: np.ndarray,
    *,
    cache_root: Path | str = GLAST_CACHE_ROOT,
) -> np.memmap:
    """Open a completed cache after validating model, shape and split rows."""
    rows = np.asarray(rows, dtype=np.int64)
    key = entry_key(dataset, split)
    manifest = _load_manifest(backbone.name, cache_root)
    entry = manifest.get("entries", {}).get(key)
    if entry is None or not entry.get("complete"):
        raise FileNotFoundError(
            f"no completed Glast cache for {backbone.name}/{key} under {cache_root}; "
            "build it with glast.build_cache / scripts/psv_smoke_glast.py --build-cache"
        )
    if not _entry_matches(entry, backbone, dataset, split, _sha256_rows(rows)):
        raise ValueError(
            f"Glast cache {backbone.name}/{key} was built for different split rows"
        )
    path = Path(entry["cache_path"])
    mm = np.load(path, mmap_mode="r")
    expected = (len(rows), int(entry["seq_len"]), int(entry["hidden_size"]))
    if tuple(mm.shape) != expected:
        raise ValueError(f"{path}: shape {mm.shape} != {expected}")
    if mm.dtype != np.dtype(entry["dtype"]):
        raise ValueError(f"{path}: dtype {mm.dtype} != {entry['dtype']}")
    return mm


def disk_usage(model: str, cache_root: Path | str = GLAST_CACHE_ROOT) -> int:
    """Total bytes of the cache files for one model."""
    folder = Path(cache_root) / model
    return sum(p.stat().st_size for p in folder.glob("*.npy"))


# ---------------------------------------------------------------------------
# cached forward backend
# ---------------------------------------------------------------------------


@contextmanager
def _tf32_disabled() -> Iterator[None]:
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


class CachedGlastBackend:
    """Compute logits by running only the last block + final norm from cache.

    The caller is responsible for writing the perturbed weights
    (``psv.evaluate.apply_candidate`` with geometry ``Glast``) before calling
    :meth:`logits`; this backend reads the live block/norm modules.
    """

    def __init__(
        self,
        backbone: Backbone,
        dataset: str,
        *,
        cache_root: Path | str = GLAST_CACHE_ROOT,
    ):
        self.backbone = backbone
        self.dataset = str(dataset)
        self.cache_root = Path(cache_root)
        self.block_name, self.block = last_block(backbone.model)
        self.norm_name, self.norm = final_norm(backbone.model)
        self._rows: dict[str, np.ndarray] = {}
        self._maps: dict[str, np.memmap] = {}

    def bind_split(self, split: str, rows: np.ndarray) -> dict:
        """Validate and remember the full row list for one split."""
        rows = np.asarray(rows, dtype=np.int64)
        manifest = _load_manifest(self.backbone.name, self.cache_root)
        key = entry_key(self.dataset, split)
        entry = manifest.get("entries", {}).get(key)
        if entry is None or not entry.get("complete"):
            raise FileNotFoundError(
                f"no completed Glast cache for {self.backbone.name}/{key} "
                f"under {self.cache_root}; build it first"
            )
        if not _entry_matches(
            entry, self.backbone, self.dataset, split, _sha256_rows(rows)
        ):
            raise ValueError(
                f"Glast cache {self.backbone.name}/{key} does not match this split's rows"
            )
        self._rows[split] = rows
        self._maps.pop(split, None)
        return entry

    def _memmap(self, split: str) -> np.memmap:
        if split not in self._maps:
            entry = _load_manifest(self.backbone.name, self.cache_root)["entries"][
                entry_key(self.dataset, split)
            ]
            mm = np.load(Path(entry["cache_path"]), mmap_mode="r")
            expected = (
                int(entry["count"]),
                int(entry["seq_len"]),
                int(entry["hidden_size"]),
            )
            if tuple(mm.shape) != expected:
                raise ValueError(f"{entry['cache_path']}: shape {mm.shape} != {expected}")
            self._maps[split] = mm
        return self._maps[split]

    def logits(
        self,
        images: np.ndarray | np.memmap,
        rows: np.ndarray,
        *,
        W: np.ndarray,
        c: np.ndarray,
        split: str,
        batch_size: int,
        bf16: bool = False,
        sleep_s: float = 0.0,
        util_target: float | None = 0.90,
    ) -> np.ndarray:
        """fp32 logits for ``rows`` (a prefix of the bound split rows)."""
        if split is None:
            raise ValueError("cached backend requires a split name")
        rows = np.asarray(rows, dtype=np.int64)
        bound = self._rows.get(split)
        if bound is None:
            raise RuntimeError(f"split {split!r} was not bound; call bind_split first")
        if len(rows) > len(bound) or not np.array_equal(rows, bound[: len(rows)]):
            raise ValueError(
                f"rows for split {split!r} are not a prefix of the cache row order"
            )
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        W32 = np.ascontiguousarray(W, dtype=np.float32)
        c32 = np.ascontiguousarray(c, dtype=np.float32)
        if W32.ndim != 2 or c32.shape != (W32.shape[0],):
            raise ValueError(f"bad head shapes W={W32.shape} c={c32.shape}")
        W_t = torch.as_tensor(W32, dtype=torch.float32, device=self.backbone.device)
        c_t = torch.as_tensor(c32, dtype=torch.float32, device=self.backbone.device)
        cache = self._memmap(split)
        out = np.empty((len(rows), W32.shape[0]), dtype=np.float32)
        autocast = bf16 and self.backbone.device.type == "cuda"
        with _tf32_disabled():
            for start in range(0, len(rows), batch_size):
                stop = min(start + batch_size, len(rows))
                t0 = time.perf_counter()
                hidden = torch.as_tensor(
                    np.array(cache[start:stop], dtype=np.float32, copy=True),
                    dtype=torch.float32,
                    device=self.backbone.device,
                )
                with torch.inference_mode(), torch.autocast(
                    device_type=self.backbone.device.type,
                    dtype=torch.bfloat16,
                    enabled=autocast,
                ):
                    out_h = self.block(hidden)
                    if isinstance(out_h, (tuple, list)):
                        out_h = out_h[0]
                    feats = self.norm(out_h)[:, 0].float()
                    logits = feats @ W_t.T + c_t
                out[start:stop] = logits.detach().cpu().numpy()
                pause = float(sleep_s)
                if util_target is not None:
                    busy = time.perf_counter() - t0
                    pause = max(pause, busy * (1.0 / util_target - 1.0))
                if pause > 0:
                    time.sleep(pause)
        if not np.isfinite(out).all():
            raise FloatingPointError("non-finite logits from cached Glast backend")
        return out


__all__ = [
    "CACHE_DTYPE",
    "CACHE_FORMAT",
    "CachedGlastBackend",
    "DEFAULT_CACHE_BATCH_SIZE",
    "DEFAULT_CACHE_CHUNK",
    "GLAST_CACHE_ROOT",
    "build_cache",
    "cache_file",
    "disk_usage",
    "entry_key",
    "final_norm",
    "last_block",
    "manifest_path",
    "open_cache",
    "sequence_length",
]

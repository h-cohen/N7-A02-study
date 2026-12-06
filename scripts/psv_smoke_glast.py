"""Glast cached-backend build + throughput smoke (SPEC §6.3, §12).

Two modes:

1. ``--build-cache``: build the last-block activation caches for the requested
   models/datasets/splits.  Defaults to both pilot backbones and all splits:
   Waterbirds ``sel/val/test`` and FMoW ``sel/val(=WILDS id_val)/id_test/test``.
   Builds are resumable (manifest records ``chunks_done``).

2. Benchmark (default): N=64 candidates (32 antithetic pairs) on Waterbirds /
   DINOv2-B with the cached Glast backend, then the same candidates with full
   forwards, and report candidates/s, images/s-equivalent, the cached-vs-full
   speed-up, the sigma=0 fp16-cache error, and perturbed delta-logit agreement.

Usage (long: launch with nohup on one idle GPU):
  CUDA_VISIBLE_DEVICES=0 nohup scripts/run.sh scripts/psv_smoke_glast.py \
      --build-cache --build-only --model all --dataset all \
      > /data/hadar/radnopt-ssl/logs/psv_glast_build.log 2>&1 &

  CUDA_VISIBLE_DEVICES=0 nohup scripts/run.sh scripts/psv_smoke_glast.py \
      --pairs 32 > /data/hadar/radnopt-ssl/logs/psv_smoke_glast.log 2>&1 &
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from psv.backbone import MODEL_IDS, load_backbone
from psv.data import load_dataset_info, load_split_set
from psv.evaluate import RUN_ROOT, TwoPassEvaluator, load_split_data
from psv.glast import GLAST_CACHE_ROOT, build_cache, disk_usage
from psv.probe import fit_probe

FEATURE_ROOT = Path("/data/hadar/radnopt-ssl/features")
FEATURE_SPLITS = {
    "waterbirds": {"train": "train", "val": "val", "sel": "sel"},
    "fmow": {"train": "train", "val": "id_val", "sel": "sel"},
}
#: Splits to cache per dataset (psv split names; FMoW ``val`` is WILDS id_val).
BUILD_SPLITS = {
    "waterbirds": ("sel", "val", "test"),
    "fmow": ("sel", "val", "id_test", "test"),
}
FROZEN_HASH = "0" * 64
GPU_BUDGET_GB = 15.0


def _features(model: str, dataset: str, split: str) -> np.ndarray:
    path = FEATURE_ROOT / model / f"{dataset}_{FEATURE_SPLITS[dataset][split]}.npy"
    features = np.load(path)
    assert features.dtype == np.float32 and features.ndim == 2
    return features


def _fit_head(backbone, dataset: str, max_iter: int):
    split_set = load_split_set(dataset)
    info = load_dataset_info(dataset)
    Xtr = _features(backbone.name, dataset, "train")
    Xva = _features(backbone.name, dataset, "val")
    ytr = np.asarray(info.labels[split_set.indices("train")], dtype=np.int64)
    yva = np.asarray(info.labels[split_set.indices("val")], dtype=np.int64)
    assert len(Xtr) == len(ytr) and len(Xva) == len(yva)
    probe = fit_probe(
        Xtr, ytr, Xva, yva, num_classes=info.num_classes,
        device=backbone.device, max_iter=max_iter,
    )
    print(
        f"head: l2={probe.l2:.3e} val_acc={probe.val_acc:.4f} "
        f"||W||_F={probe.weight_norm:.4f}",
        flush=True,
    )
    return probe.W, probe.c


def _load_head(args, backbone):
    if args.head is not None:
        with np.load(args.head) as data:
            W, c = np.array(data["W"]), np.array(data["c"])
        print(f"head: loaded from {args.head}", flush=True)
        return W, c
    return _fit_head(backbone, args.dataset, args.probe_max_iter)


def _resolve(value: str, options) -> list[str]:
    return list(options) if value == "all" else [value]


# ---------------------------------------------------------------------------
# cache build mode
# ---------------------------------------------------------------------------


def build_caches(args) -> None:
    models = _resolve(args.model, sorted(MODEL_IDS))
    datasets = _resolve(args.dataset, sorted(BUILD_SPLITS))
    start = time.perf_counter()
    for model_name in models:
        backbone = load_backbone(model_name, device=args.device)
        free, total = torch.cuda.mem_get_info()
        print(
            f"[build] {model_name} on {torch.cuda.get_device_name(0)} "
            f"({free / 1e9:.1f}/{total / 1e9:.1f} GB free)",
            flush=True,
        )
        for dataset in datasets:
            for split in BUILD_SPLITS[dataset]:
                guarded = split in ("test", "id_test")
                data = load_split_data(
                    dataset,
                    split,
                    frozen_config_hash=FROZEN_HASH if guarded else None,
                )
                entry = build_cache(
                    backbone,
                    dataset,
                    split,
                    data.images,
                    data.rows,
                    cache_root=args.cache_root,
                    batch_size=args.cache_batch_size,
                    overwrite=args.overwrite,
                    verbose=True,
                )
                if torch.cuda.is_available():
                    used = torch.cuda.max_memory_allocated() / 1e9
                    assert used <= GPU_BUDGET_GB, f"{used:.1f} GB > budget"
                print(
                    f"[build] {model_name}/{dataset}_{split}: n={entry['count']} "
                    f"shape={entry['shape']} dtype={entry['dtype']} "
                    f"complete={entry['complete']} "
                    f"elapsed={entry.get('elapsed_s', 0.0):.1f}s "
                    f"file={Path(entry['cache_path']).stat().st_size / 1e9:.2f} GB",
                    flush=True,
                )
        size = disk_usage(model_name, args.cache_root)
        print(f"[build] {model_name}: cache disk usage {size / 1e9:.2f} GB", flush=True)
        del backbone
        torch.cuda.empty_cache()
    print(f"[build] total wall time {time.perf_counter() - start:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# throughput benchmark
# ---------------------------------------------------------------------------


def _pass1_logits(report, evaluator, n_pairs: int):
    shard = evaluator.load_pass1(n_pairs)
    base = evaluator.base_logits(evaluator.sel_split)
    return shard, base


def benchmark(args) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("throughput smoke requires a CUDA GPU")
    backbone = load_backbone(args.model, device=args.device)
    print(f"model={backbone.name} device={torch.cuda.get_device_name(0)}", flush=True)
    W, c = _load_head(args, backbone)

    runs = {}
    for backend in ("cached", "full"):
        if backend == "full" and args.skip_full:
            continue
        evaluator = TwoPassEvaluator(
            backbone,
            W,
            c,
            args.dataset,
            "Glast",
            args.sigma,
            args.master_seed,
            sel_split=args.sel_split,
            val_split=args.val_split,
            bf16=args.bf16,
            batch_size=args.batch_size,
            sleep_s=args.sleep_s,
            backend=backend,
            glast_cache_root=args.cache_root,
            run_root=args.run_root,
        )
        print(
            f"[{backend}] config_hash={evaluator.config_hash} "
            f"n_sel={evaluator.sel.n} n_val={evaluator.val.n} "
            f"candidates={2 * args.pairs}",
            flush=True,
        )
        report = evaluator.run_pass1(
            args.pairs, overwrite=args.overwrite, verbose=True
        )
        if report.n_skipped:
            print(
                f"[{backend}] note: {report.n_skipped} finished shards were reused; "
                "pass --overwrite (or a fresh --run-root) for fresh timings",
                flush=True,
            )
        cand_per_s = report.n_candidates / max(report.elapsed_s, 1e-9)
        print(
            f"[{backend}] candidates/s={cand_per_s:.3f} "
            f"images/s={report.images_per_s:.1f} "
            f"(images={report.images_processed} elapsed={report.elapsed_s:.1f}s)",
            flush=True,
        )
        shard, base = _pass1_logits(report, evaluator, args.pairs)
        runs[backend] = {
            "evaluator": evaluator,
            "report": report,
            "cand_per_s": cand_per_s,
            "shard": shard,
            "base": base,
        }

    if "cached" in runs:
        cached = runs["cached"]
        print(
            f"[cached] disk usage {disk_usage(backbone.name, args.cache_root) / 1e9:.2f} GB",
            flush=True,
        )
    if "cached" in runs and "full" in runs:
        cached, full = runs["cached"], runs["full"]
        speed = full["report"].elapsed_s / max(cached["report"].elapsed_s, 1e-9)
        print(
            f"speedup (cached vs full, same candidates): {speed:.2f}x "
            f"({full['report'].images_per_s:.1f} -> "
            f"{cached['report'].images_per_s:.1f} img/s-equivalent)",
            flush=True,
        )
        zc = cached["base"].astype(np.float64)
        zf = full["base"].astype(np.float64)
        print(
            f"sigma=0 base logits: max|dz|={np.abs(zc - zf).max():.3e} "
            f"argmax_agreement={(zc.argmax(1) == zf.argmax(1)).mean() * 100:.3f}%",
            flush=True,
        )
        logits_c = cached["shard"].sel_logits.astype(np.float64)
        logits_f = full["shard"].sel_logits.astype(np.float64)
        base_c = cached["base"].astype(np.float64)[None, :, :]
        base_f = full["base"].astype(np.float64)[None, :, :]
        delta_c = (logits_c - base_c).reshape(len(logits_c), -1)
        delta_f = (logits_f - base_f).reshape(len(logits_f), -1)
        cosines = (delta_c * delta_f).sum(1) / np.maximum(
            np.linalg.norm(delta_c, axis=1) * np.linalg.norm(delta_f, axis=1), 1e-30
        )
        argmax_agree = (
            logits_c.argmax(axis=-1) == logits_f.argmax(axis=-1)
        ).mean()
        print(
            f"perturbed ({2 * args.pairs} candidates, fp16-stored sel logits): "
            f"delta-logit cosine min={cosines.min():.5f} mean={cosines.mean():.5f}; "
            f"stored-logit argmax agreement={argmax_agree * 100:.3f}%",
            flush=True,
        )

        # Direct fp32 comparison for a small member subset (pass-1 logits are
        # stored as fp16, which by itself bounds the cosine above ~0.99).
        n_compare = min(args.compare_members, 2 * args.pairs)
        members = [(j // 2, 1 if j % 2 == 0 else -1) for j in range(n_compare)]
        base_cached = cached["evaluator"].base_logits(cached["evaluator"].sel_split)
        base_full = full["evaluator"].base_logits(full["evaluator"].sel_split)
        direct_cosines: list[float] = []
        direct_argmax: list[float] = []
        for index, sign in members if n_compare > 0 else ():
            zc = cached["evaluator"].candidate_logits(index, sign, cached["evaluator"].sel_split)
            zf = full["evaluator"].candidate_logits(index, sign, full["evaluator"].sel_split)
            dc = (zc - base_cached).ravel()
            df = (zf - base_full).ravel()
            direct_cosines.append(
                float(dc @ df / max(np.linalg.norm(dc) * np.linalg.norm(df), 1e-30))
            )
            direct_argmax.append(float((zc.argmax(1) == zf.argmax(1)).mean()))
        if direct_cosines:
            print(
                f"perturbed direct fp32 ({n_compare} members): delta-logit cosine "
                f"min={min(direct_cosines):.6f} "
                f"mean={float(np.mean(direct_cosines)):.6f}; "
                f"argmax agreement={100.0 * float(np.mean(direct_argmax)):.3f}%",
                flush=True,
            )
        print(
            "reference full-weight throughput measured earlier: 279.3 img/s",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="dinov2-base")
    parser.add_argument("--dataset", default="waterbirds")
    parser.add_argument("--pairs", type=int, default=32, help="N/2: 32 pairs = 64 candidates")
    parser.add_argument("--master-seed", type=int, default=0)
    parser.add_argument("--sigma", type=float, default=1e-3)
    parser.add_argument("--sel-split", default="sel")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--sleep-s", type=float, default=0.02)
    parser.add_argument("--probe-max-iter", type=int, default=200)
    parser.add_argument("--head", type=Path, default=None)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--cache-root", type=Path, default=GLAST_CACHE_ROOT)
    parser.add_argument("--cache-batch-size", type=int, default=128)
    parser.add_argument(
        "--overwrite", action="store_true",
        help="rebuild caches / recompute finished pass-1 shards",
    )
    parser.add_argument("--build-cache", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--skip-full", action="store_true")
    parser.add_argument(
        "--compare-members", type=int, default=8,
        help="direct fp32 cached-vs-full members to compare (0 disables)",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    if args.model == "all" or args.dataset == "all":
        if not args.build_cache:
            raise SystemExit("'all' is only supported together with --build-cache")
    if args.build_cache:
        build_caches(args)
        if args.build_only:
            return
    if args.model == "all" or args.dataset == "all":
        return
    benchmark(args)


if __name__ == "__main__":
    main()

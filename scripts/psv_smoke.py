"""Throughput smoke test: N=16 pairs on Waterbirds / DINOv2-B, pass 1.

Loads the backbone, fits (or loads) the fixed Stage-1 head, scores 16
antithetic candidate pairs on ``sel`` and ``val`` through
:class:`psv.evaluate.TwoPassEvaluator`, and prints images/s (pass-1 forwards
only, excluding model load and probe fitting).

The head is fitted on the ``train`` features when ``--head`` is not given.
Outputs go under ``/data/hadar/radnopt-ssl/runs/<config_hash>/``.

Usage (long: launch with nohup on one GPU):
  CUDA_VISIBLE_DEVICES=0 nohup scripts/run.sh scripts/psv_smoke.py \
      > /data/hadar/radnopt-ssl/logs/psv_smoke.log 2>&1 &
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from psv.backbone import MODEL_IDS, load_backbone
from psv.data import load_dataset_info, load_split_set
from psv.evaluate import RUN_ROOT, TwoPassEvaluator
from psv.probe import fit_probe

FEATURE_ROOT = Path("/data/hadar/radnopt-ssl/features")
FEATURE_SPLITS = {
    "waterbirds": {"train": "train", "val": "val", "sel": "sel"},
    "fmow": {"train": "train", "val": "id_val", "sel": "sel"},
}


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
    start = time.perf_counter()
    probe = fit_probe(
        Xtr,
        ytr,
        Xva,
        yva,
        num_classes=info.num_classes,
        device=backbone.device,
        max_iter=max_iter,
    )
    elapsed = time.perf_counter() - start
    print(
        f"head: l2={probe.l2:.3e} val_acc={probe.val_acc:.4f} "
        f"||W||_F={probe.weight_norm:.4f} (fit {elapsed:.1f}s)",
        flush=True,
    )
    return probe.W, probe.c


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="dinov2-base", choices=sorted(MODEL_IDS))
    parser.add_argument("--dataset", default="waterbirds", choices=sorted(FEATURE_SPLITS))
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--master-seed", type=int, default=0)
    parser.add_argument("--sigma", type=float, default=1e-3, help="smoke radius (not calibrated)")
    parser.add_argument("--geometry", default="Giso")
    parser.add_argument("--sel-split", default="sel")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--sleep-s", type=float, default=0.02)
    parser.add_argument("--probe-max-iter", type=int, default=200)
    parser.add_argument("--head", type=Path, default=None, help="optional NPZ with W and c")
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("psv smoke requires a CUDA GPU")
    device = "cuda"
    backbone = load_backbone(args.model, device=device)
    print(f"model={backbone.name} device={torch.cuda.get_device_name(0)}", flush=True)

    if args.head is not None:
        with np.load(args.head) as data:
            W, c = np.array(data["W"]), np.array(data["c"])
        print(f"head: loaded from {args.head}", flush=True)
    else:
        W, c = _fit_head(backbone, args.dataset, args.probe_max_iter)

    evaluator = TwoPassEvaluator(
        backbone,
        W,
        c,
        args.dataset,
        args.geometry,
        args.sigma,
        args.master_seed,
        sel_split=args.sel_split,
        val_split=args.val_split,
        bf16=args.bf16,
        batch_size=args.batch_size,
        sleep_s=args.sleep_s,
        run_root=args.run_root,
    )
    print(
        f"config_hash={evaluator.config_hash} run_dir={evaluator.run_dir}",
        flush=True,
    )
    print(
        f"n_sel={evaluator.sel.n} n_val={evaluator.val.n} "
        f"pairs={args.pairs} candidates={2 * args.pairs} "
        f"batch={args.batch_size} bf16={args.bf16}",
        flush=True,
    )

    report = evaluator.run_pass1(args.pairs, verbose=True)
    print(
        f"pass1: computed={report.n_computed} skipped={report.n_skipped} "
        f"complete={report.complete}",
        flush=True,
    )
    print(
        f"images/s={report.images_per_s:.2f} "
        f"(images={report.images_processed} elapsed={report.elapsed_s:.1f}s "
        f"candidates/s={report.n_candidates / max(report.elapsed_s, 1e-9):.3f})",
        flush=True,
    )


if __name__ == "__main__":
    main()

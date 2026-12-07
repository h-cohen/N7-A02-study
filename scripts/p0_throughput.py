"""P0 throughput table (SPEC.md §9.5, P0_infrastructure.md "Gates inside G0").

Measures images/s for {DINOv2-B, MAE-B} × {Giso full-weight pass-1 path,
Glast cached-activation path} × {fp32 (TF32 off), bf16 autocast} at batch sizes
{64, 128, 256}, three repeats each, and reports median + spread.  Each timed
iteration performs exactly what pass 1 does: apply the perturbed weights
(``psv.evaluate.apply_candidate``, including the restore of θ0) and run the
forward + fixed-head logits.  The GPU is duty-cycled to ``--util-target`` 0.90
because the machine is shared; all numbers therefore describe the *effective*
rate under contention and are labelled that way in the report.

The chosen image source is Waterbirds ``sel`` (throughput is image-bound and
independent of the labels); a fixed prefix of the split is used for every
repeat.  A JSON artifact is always written; ``experiments/results.jsonl`` and
``experiments/reports/p0_throughput.md`` are written only for a real
(non-dry) run.

Usage (real run, one GPU; long -> nohup):
  CUDA_VISIBLE_DEVICES=3 nohup scripts/run.sh scripts/p0_throughput.py \
      > /data/hadar/radnopt-ssl/logs/p0_throughput.log 2>&1 &

Dry run (tiny scale; dirty tree allowed; no results record/report):
  scripts/run.sh scripts/p0_throughput.py --dry-run
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# GPU selection before importing torch
# ---------------------------------------------------------------------------


def _argv_value(argv: list[str], name: str) -> str | None:
    for i, arg in enumerate(argv):
        if arg == name and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return None


def _bootstrap_gpu(argv: list[str]) -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return
    requested = _argv_value(argv, "--gpu")
    physical: int | None = None
    if requested is not None and requested not in ("auto", ""):
        physical = int(requested)
    else:
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.total,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        candidates: list[tuple[int, int, int]] = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 4:
                continue
            index, util, total, used = (int(p) for p in parts)
            free = total - used
            if free >= 20 * 1024:
                candidates.append((util, -free, index))
        if candidates:
            physical = sorted(candidates)[0][2]
    if physical is None:
        print("[gpu] no GPU with >=20 GB free found; refusing to continue", flush=True)
        raise SystemExit(2)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(physical)
    os.environ["P0_PHYSICAL_GPU"] = str(physical)
    print(f"[gpu] CUDA_VISIBLE_DEVICES={physical}", flush=True)


_bootstrap_gpu(sys.argv)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from psv.backbone import MODEL_IDS, load_backbone  # noqa: E402
from psv.config import (  # noqa: E402
    PROJECT_ROOT,
    build_run_record,
    git_state,
)
from psv.data import load_dataset_info, load_split_set  # noqa: E402
from psv.evaluate import apply_candidate, compute_logits, load_split_data  # noqa: E402
from psv.glast import CachedGlastBackend  # noqa: E402
from psv.probe import fit_probe  # noqa: E402

FEATURE_ROOT = Path("/data/hadar/radnopt-ssl/features")
FEATURE_SPLITS = {
    "waterbirds": {"train": "train", "val": "val", "sel": "sel"},
    "fmow": {"train": "train", "val": "id_val", "sel": "sel"},
}
P0_ROOT = Path("/data/hadar/radnopt-ssl/p0")
RESULTS_PATH = PROJECT_ROOT / "experiments" / "results.jsonl"
REPORT_PATH = PROJECT_ROOT / "experiments" / "reports" / "p0_throughput.md"
GPU_BUDGET_GB = 15.0

PATHS = {
    "full": {"geometry": "Giso", "backend": None},
    "cached": {"geometry": "Glast", "backend": "cached"},
}


# ---------------------------------------------------------------------------
# provenance helpers
# ---------------------------------------------------------------------------


def gpu_snapshot() -> dict:
    physical = int(os.environ.get("P0_PHYSICAL_GPU", "0"))
    snapshot: dict = {"physical_index": physical, "timestamp": time.strftime("%FT%T%z")}
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
        uuid = None
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6 or int(parts[0]) != physical:
                continue
            uuid = parts[1]
            snapshot.update(
                {
                    "name": parts[2],
                    "util_percent": int(parts[3]),
                    "memory_used_mb": int(parts[4]),
                    "memory_total_mb": int(parts[5]),
                }
            )
        apps = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
        others = []
        for line in apps.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4 or parts[0] != uuid:
                continue
            pid = int(parts[1])
            if pid == os.getpid():
                continue
            others.append({"pid": pid, "name": parts[2], "memory_mb": int(parts[3])})
        snapshot["other_processes"] = others
        snapshot["our_pid"] = os.getpid()
    except (OSError, subprocess.SubprocessError, ValueError):
        snapshot["error"] = "nvidia-smi unavailable"
    return snapshot


def append_result(record: dict, path: Path | None = None) -> None:
    """Append one JSON line under an exclusive flock."""
    path = RESULTS_PATH if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, default=str)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            handle.seek(0, os.SEEK_END)
            if handle.tell():
                handle.seek(handle.tell() - 1)
                if handle.read(1) != "\n":
                    handle.write("\n")
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------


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
        Xtr,
        ytr,
        Xva,
        yva,
        num_classes=info.num_classes,
        device=backbone.device,
        max_iter=max_iter,
    )
    print(
        f"[head] {backbone.name}/{dataset}: l2={probe.l2:.3e} "
        f"val_acc={probe.val_acc:.4f}",
        flush=True,
    )
    return (
        np.ascontiguousarray(probe.W.cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(probe.c.cpu().numpy(), dtype=np.float32),
    )


def measure_config(
    backbone,
    W: np.ndarray,
    c: np.ndarray,
    data,
    path: str,
    dtype: str,
    batch_size: int,
    args: argparse.Namespace,
) -> dict:
    geometry = PATHS[path]["geometry"]
    perturber = backbone.make_perturber(geometry, master_seed=args.master_seed)
    backend = None
    if PATHS[path]["backend"] == "cached":
        backend = CachedGlastBackend(backbone, args.dataset)
        backend.bind_split("sel", data.rows)
    rows = np.asarray(data.rows[: args.n_images], dtype=np.int64)
    bf16 = dtype == "bf16"

    def apply_fn() -> None:
        apply_candidate(perturber, 0, 1, args.sigma)

    def forward_fn() -> None:
        compute_logits(
            backbone,
            W,
            c,
            data.images,
            rows,
            batch_size=batch_size,
            bf16=bf16,
            sleep_s=args.sleep_s,
            util_target=args.util_target,
            backend=backend,
            split="sel" if backend is not None else None,
        )

    apply_fn()
    forward_fn()
    torch.cuda.synchronize()
    times: list[float] = []
    try:
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            apply_fn()
            forward_fn()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    finally:
        perturber.restore()

    rates = [len(rows) / max(t, 1e-9) for t in times]
    return {
        "model": backbone.name,
        "path": path,
        "geometry": geometry,
        "dtype": dtype,
        "batch_size": int(batch_size),
        "n_images": int(len(rows)),
        "rows_sha256": _sha256_rows(rows),
        "repeats_s": [float(t) for t in times],
        "images_per_s": [float(r) for r in rates],
        "median_images_per_s": float(np.median(rates)),
        "min_images_per_s": float(np.min(rates)),
        "max_images_per_s": float(np.max(rates)),
        "spread_pct": float(
            100.0 * (np.max(rates) - np.min(rates)) / max(np.median(rates), 1e-9)
        ),
        "util_target": float(args.util_target),
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
    }


def _sha256_rows(rows: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(rows, dtype=np.int64).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--gpu", default="auto")
    parser.add_argument("--model", action="append", choices=sorted(MODEL_IDS), default=None)
    parser.add_argument("--dataset", default="waterbirds", choices=sorted(FEATURE_SPLITS))
    parser.add_argument("--path", action="append", choices=sorted(PATHS), default=None)
    parser.add_argument("--dtype", action="append", choices=("fp32", "bf16"), default=None)
    parser.add_argument("--batch-size", action="append", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--n-images", type=int, default=512)
    parser.add_argument("--sigma", type=float, default=1e-3, help="nominal; timing-neutral")
    parser.add_argument("--master-seed", type=int, default=0)
    parser.add_argument("--sleep-s", type=float, default=0.0)
    parser.add_argument("--util-target", type=float, default=0.90)
    parser.add_argument("--probe-max-iter", type=int, default=200)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dry = bool(args.dry_run)
    models = args.model or (["dinov2-base"] if dry else ["dinov2-base", "vit-mae-base"])
    paths = args.path or ["full", "cached"]
    dtypes = args.dtype or ["fp32", "bf16"]
    batches = args.batch_size or ([64] if dry else [64, 128, 256])
    if dry:
        args.repeats = 1
        args.n_images = min(args.n_images, 64)
    args.n_images = min(args.n_images, 1000)

    allow_dirty = bool(args.allow_dirty or dry)
    config: dict = {
        "experiment": "p0-throughput",
        "version": 1,
        "dry_run": dry,
        "models": models,
        "dataset": args.dataset,
        "paths": paths,
        "path_geometries": {p: PATHS[p]["geometry"] for p in paths},
        "dtypes": dtypes,
        "batch_sizes": batches,
        "repeats": args.repeats,
        "n_images": args.n_images,
        "sigma": args.sigma,
        "master_seed": args.master_seed,
        "sleep_s": args.sleep_s,
        "util_target": args.util_target,
        "tf32": False,
        "probe_max_iter": args.probe_max_iter,
        "timing_includes_apply_restore": True,
        "contention_label": "measured under contention",
    }
    record = build_run_record(config, allow_dirty=allow_dirty)
    cfg_hash = record["config_hash"]
    print(
        f"[run] config_hash={cfg_hash} git={record['git_commit']} "
        f"dirty={record['git_dirty']} dry={dry}",
        flush=True,
    )

    gpu_start = gpu_snapshot()
    print(f"[gpu] start {gpu_start}", flush=True)
    data = load_split_data(args.dataset, "sel")
    measurements: list[dict] = []
    started = time.time()
    peak = 0.0
    for model in models:
        backbone = load_backbone(model, device="cuda")
        try:
            torch.cuda.reset_peak_memory_stats()
            W, c = _fit_head(backbone, args.dataset, args.probe_max_iter)
            for path in paths:
                for dtype in dtypes:
                    for batch in batches:
                        item = measure_config(
                            backbone, W, c, data, path, dtype, batch, args
                        )
                        peak = max(peak, item["peak_memory_gb"])
                        measurements.append(item)
                        print(
                            f"[measure] {model} {path}/{PATHS[path]['geometry']} "
                            f"{dtype} b={batch}: median={item['median_images_per_s']:.1f} "
                            f"img/s spread={item['spread_pct']:.1f}%",
                            flush=True,
                        )
        finally:
            del backbone
            torch.cuda.empty_cache()

    gpu_end = gpu_snapshot()
    if peak > GPU_BUDGET_GB:
        raise RuntimeError(f"peak GPU memory {peak:.1f} GB > {GPU_BUDGET_GB} GB budget")

    best: dict = {}
    for item in measurements:
        key = f"{item['path']}/{item['geometry']}"
        entry = best.setdefault(item["model"], {}).setdefault(key, {})
        current = entry.get(item["dtype"])
        if current is None or item["median_images_per_s"] > current["images_per_s"]:
            entry[item["dtype"]] = {
                "images_per_s": item["median_images_per_s"],
                "spread_pct": item["spread_pct"],
                "batch_size": item["batch_size"],
                "n_images": item["n_images"],
                "repeats": args.repeats,
            }

    payload = {
        "run": record,
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "peak_memory_gb": peak,
        "elapsed_s": time.time() - started,
        "contention_label": "measured under contention",
        "measurements": measurements,
        "best": best,
    }
    out_dir = (P0_ROOT / "dryrun" if dry else P0_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = "_dryrun" if dry else ""
    out_path = out_dir / f"throughput_{cfg_hash[:12]}{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    # Stable pointer used by p0_cost.py.
    (out_dir / f"throughput_latest{stamp}.json").write_text(
        json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[out] {out_path}", flush=True)

    if not dry:
        append_result(
            {
                "kind": "p0_throughput",
                "timestamp": time.strftime("%FT%T%z"),
                "config_hash": cfg_hash,
                "git_commit": record["git_commit"],
                "git_dirty": record["git_dirty"],
                "versions": record["versions"],
                "gpu_start": gpu_start,
                "gpu_end": gpu_end,
                "peak_memory_gb": peak,
                "elapsed_s": payload["elapsed_s"],
                "best": best,
                "contention_label": "measured under contention",
                "artifact": str(out_path),
            }
        )
        lines = [
            "# P0 throughput (SPEC §9.5) — measured under contention",
            "",
            f"config `{cfg_hash}` · commit `{record['git_commit']}` · "
            f"dirty={record['git_dirty']} · peak {peak:.2f} GB · "
            f"duty target {args.util_target:.2f}.",
            "",
            f"Other users' GPU {gpu_start.get('physical_index')} nvidia-smi util: "
            f"start {gpu_start.get('util_percent')}% → end {gpu_end.get('util_percent')}% "
            f"(memory used {gpu_start.get('memory_used_mb')} → "
            f"{gpu_end.get('memory_used_mb')} MB of "
            f"{gpu_start.get('memory_total_mb')} MB).",
            "",
            "Images/s: apply θ_i + restore + forward, best batch of "
            f"{', '.join(str(b) for b in batches)}; median of {args.repeats} repeats.",
            "",
            "| model | path | geometry | dtype | batch | img/s | spread |",
            "|---|---|---|---|---|---|---|",
        ]
        for model in models:
            for path in paths:
                key = f"{path}/{PATHS[path]['geometry']}"
                for dtype in dtypes:
                    entry = best.get(model, {}).get(key, {}).get(dtype)
                    if entry is None:
                        continue
                    lines.append(
                        f"| {model} | {path} | {PATHS[path]['geometry']} | {dtype} | "
                        f"{entry['batch_size']} | {entry['images_per_s']:.1f} | "
                        f"{entry['spread_pct']:.1f}% |"
                    )
        lines += [
            "",
            "All numbers are effective rates under the 0.90 duty-cycle and shared-GPU "
            "contention; use them for planning, not as peak hardware rates.",
            "",
            f"Artifact: {out_path}",
            "",
        ]
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
        print(f"[report] {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

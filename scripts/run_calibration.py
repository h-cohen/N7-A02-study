"""Radius calibration sweep: sigma per (model, dataset, geometry, flip target).

For every requested cell this calls :func:`psv.calibrate.calibrate_sigma`
(SPEC §6.4: median ``sel`` flip rate over 16 probe candidates, bisect within
±20%) and writes one JSON per entry under
``/data/hadar/radnopt-ssl/calibration/<entry_hash>.json`` containing sigma,
tau, achieved flip rate, bisection history and the config hash.  Entries are
resumable: an existing JSON with the same entry hash is skipped.

The fixed Stage-1 head is fit once per (model, dataset) from cached theta0
features (``psv.refit.ensure_base_head``) and reused; the head and its L2 are
recorded in every entry.  Real runs refuse a dirty tree; ``--dry-run`` allows
it and uses a tiny probe budget on ``sel_50``.

Real run (long -> nohup, one GPU):
  CUDA_VISIBLE_DEVICES=4 nohup scripts/run.sh scripts/run_calibration.py \
      > /data/hadar/radnopt-ssl/logs/calibration.log 2>&1 &

Dry run:
  scripts/run.sh scripts/run_calibration.py --dry-run --gpu 4
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# GPU selection must happen before torch is imported (CUDA_VISIBLE_DEVICES).
# ---------------------------------------------------------------------------


def _argv_value(argv: list[str], name: str) -> str | None:
    for i, arg in enumerate(argv):
        if arg == name and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return None


def _bootstrap_gpu(argv: list[str]) -> None:
    """Pick one GPU: lowest utilisation with >= 20 GB free, unless pinned."""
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
    print(f"[gpu] CUDA_VISIBLE_DEVICES={physical}", flush=True)


_bootstrap_gpu(sys.argv)

import torch  # noqa: E402

from psv.backbone import MODEL_IDS, load_backbone  # noqa: E402
from psv.calibrate import (  # noqa: E402
    CALIBRATION_MASTER_SEED,
    TARGET_FLIP_RATES,
    calibrate_sigma,
)
from psv.config import build_run_record, config_hash  # noqa: E402
from psv.data import load_split_set  # noqa: E402
from psv.perturb import GEOMETRIES  # noqa: E402
from psv.refit import ensure_base_head  # noqa: E402

CAL_ROOT = Path("/data/hadar/radnopt-ssl/calibration")
GPU_BUDGET_GB = 10.0
DRY_GEOMETRIES = ("Giso",)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--gpu", default="auto", help="physical GPU index or 'auto'")
    parser.add_argument("--models", nargs="+", default=None, choices=sorted(MODEL_IDS))
    parser.add_argument(
        "--datasets", nargs="+", default=None, choices=("waterbirds", "fmow")
    )
    parser.add_argument("--geometries", nargs="+", default=None, choices=GEOMETRIES)
    parser.add_argument("--targets", nargs="+", type=float, default=None)
    parser.add_argument("--sel-split", default=None)
    parser.add_argument("--n-probe", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--calib-max-iter", type=int, default=40)
    parser.add_argument("--rel-tol", type=float, default=0.20)
    parser.add_argument("--stop-rel", type=float, default=0.05)
    parser.add_argument("--max-sigma", type=float, default=1.0)
    parser.add_argument("--probe-max-iter", type=int, default=200)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def entry_config(
    *,
    model: str,
    dataset: str,
    geometry: str,
    target: float,
    sel_split: str,
    n_probe: int,
    batch_size: int,
    calib_max_iter: int,
    rel_tol: float,
    stop_rel: float,
    max_sigma: float,
    head_hash: str,
    base_l2: float,
) -> dict:
    split_set = load_split_set(dataset)
    return {
        "experiment": "psv-radius-calibration",
        "version": 1,
        "model": model,
        "dataset": dataset,
        "geometry": geometry,
        "target": float(target),
        "sel_split": sel_split,
        "sel_split_sha256": split_set.sha256(sel_split),
        "master_seed": CALIBRATION_MASTER_SEED,
        "n_probe": int(n_probe),
        "batch_size": int(batch_size),
        "calib_max_iter": int(calib_max_iter),
        "rel_tol": float(rel_tol),
        "stop_rel": float(stop_rel),
        "max_sigma": float(max_sigma),
        "bf16_autocast": False,
        "tf32": False,
        "base_head_config_hash": head_hash,
        "base_l2": float(base_l2),
    }


def main() -> None:
    args = build_parser().parse_args()
    dry = bool(args.dry_run)
    models = args.models or (["dinov2-base"] if dry else list(MODEL_IDS))
    datasets = args.datasets or (["waterbirds"] if dry else ["waterbirds", "fmow"])
    geometries = args.geometries or (list(DRY_GEOMETRIES) if dry else list(GEOMETRIES))
    targets = args.targets or (
        [TARGET_FLIP_RATES[-1]] if dry else list(TARGET_FLIP_RATES)
    )
    for target in targets:
        if not any(abs(target - allowed) < 1e-12 for allowed in TARGET_FLIP_RATES):
            raise SystemExit(
                f"target {target} is not one of the pre-registered {TARGET_FLIP_RATES}"
            )
    sel_split = args.sel_split or ("sel_50" if dry else "sel")
    n_probe = args.n_probe or (2 if dry else 16)
    calib_max_iter = args.calib_max_iter
    rel_tol = args.rel_tol
    stop_rel = args.stop_rel
    if dry:
        calib_max_iter = min(calib_max_iter, 2)
        rel_tol = max(rel_tol, 0.5)
        stop_rel = max(stop_rel, 0.3)
        args.batch_size = min(args.batch_size, 64)
        args.probe_max_iter = min(args.probe_max_iter, 60)

    global_config = {
        "experiment": "psv-radius-calibration-driver",
        "version": 1,
        "dry_run": dry,
        "models": models,
        "datasets": datasets,
        "geometries": geometries,
        "targets": [float(t) for t in targets],
        "sel_split": sel_split,
        "n_probe": int(n_probe),
        "batch_size": int(args.batch_size),
        "calib_max_iter": int(calib_max_iter),
        "rel_tol": float(rel_tol),
        "stop_rel": float(stop_rel),
        "max_sigma": float(args.max_sigma),
        "probe_max_iter": int(args.probe_max_iter),
    }
    record = build_run_record(
        global_config, allow_dirty=bool(dry or args.allow_dirty)
    )
    if record["git_dirty"] and not (dry or args.allow_dirty):
        raise SystemExit("refusing to run from a dirty tree")
    print(
        f"[run] config_hash={record['config_hash']} git={record['git_commit']} "
        f"dirty={record['git_dirty']} dry={dry}",
        flush=True,
    )
    print(
        f"[matrix] models={models} datasets={datasets} geometries={geometries} "
        f"targets={[float(t) for t in targets]} sel={sel_split} n_probe={n_probe}",
        flush=True,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_root = CAL_ROOT / ("dryrun" if dry else "")
    out_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    entries: list[dict] = []
    n_computed = n_skipped = n_pass = 0
    misses: list[str] = []

    for model in models:
        backbone = load_backbone(model, device=device)
        try:
            heads: dict[str, dict] = {}
            for dataset in datasets:
                if dataset not in heads:
                    heads[dataset] = ensure_base_head(
                        backbone, dataset, max_iter=int(args.probe_max_iter)
                    )
                    print(
                        f"[head] {model}/{dataset}: l2={heads[dataset]['l2']:.3e} "
                        f"val_acc={heads[dataset]['val_acc']:.4f} "
                        f"cache={heads[dataset]['from_cache']}",
                        flush=True,
                    )
                head = heads[dataset]
                for geometry in geometries:
                    for target in targets:
                        entry_cfg = entry_config(
                            model=model,
                            dataset=dataset,
                            geometry=geometry,
                            target=float(target),
                            sel_split=sel_split,
                            n_probe=n_probe,
                            batch_size=int(args.batch_size),
                            calib_max_iter=int(calib_max_iter),
                            rel_tol=float(rel_tol),
                            stop_rel=float(stop_rel),
                            max_sigma=float(args.max_sigma),
                            head_hash=head["config_hash"],
                            base_l2=float(head["l2"]),
                        )
                        entry_hash = config_hash(entry_cfg)
                        path = out_root / f"{entry_hash}.json"
                        tag = f"{model}/{dataset}/{geometry}/flip{target:g}"
                        if path.exists() and not args.overwrite:
                            payload = json.loads(path.read_text(encoding="utf-8"))
                            if payload.get("entry_hash") != entry_hash:
                                raise RuntimeError(f"{path} has a different entry hash")
                            entries.append(payload)
                            n_skipped += 1
                            if payload.get("within_tolerance"):
                                n_pass += 1
                            else:
                                misses.append(tag)
                            print(f"[skip] {tag}: sigma={payload['sigma']:.6g}", flush=True)
                            continue

                        t0 = time.perf_counter()
                        result = calibrate_sigma(
                            backbone,
                            head["W"],
                            head["c"],
                            dataset,
                            geometry,
                            float(target),
                            sel_split=sel_split,
                            master_seed=CALIBRATION_MASTER_SEED,
                            n_probe=int(n_probe),
                            batch_size=int(args.batch_size),
                            bf16=False,
                            rel_tol=float(rel_tol),
                            stop_rel=float(stop_rel),
                            max_sigma=float(args.max_sigma),
                            max_iter=int(calib_max_iter),
                            allow_miss=True,
                            verbose=args.verbose,
                        )
                        payload = {
                            "entry_hash": entry_hash,
                            "entry_config": entry_cfg,
                            "model": model,
                            "dataset": dataset,
                            "geometry": geometry,
                            "target": float(target),
                            "sel_split": sel_split,
                            "sigma": float(result.sigma),
                            "tau": float(result.tau),
                            "achieved_median_flip": float(result.achieved_median_flip),
                            "relative_error": float(result.relative_error),
                            "within_tolerance": bool(result.within_tolerance),
                            "n_iter": int(result.n_iter),
                            "history": [[float(s), float(f)] for s, f in result.history],
                            "base_l2": float(head["l2"]),
                            "base_head_config_hash": head["config_hash"],
                            "git_commit": record["git_commit"],
                            "git_dirty": record["git_dirty"],
                            "versions": record["versions"],
                            "elapsed_s": time.perf_counter() - t0,
                            "dry_run": dry,
                        }
                        tmp = path.with_name(path.name + ".tmp")
                        tmp.write_text(
                            json.dumps(payload, indent=1, sort_keys=True) + "\n",
                            encoding="utf-8",
                        )
                        os.replace(tmp, path)
                        entries.append(payload)
                        n_computed += 1
                        if result.within_tolerance:
                            n_pass += 1
                        else:
                            misses.append(tag)
                        print(
                            f"[entry] {tag}: sigma={result.sigma:.6g} "
                            f"tau={result.tau:.6g} flip={result.achieved_median_flip:.5f} "
                            f"ok={result.within_tolerance} -> {path.name}",
                            flush=True,
                        )
        finally:
            del backbone
            if device == "cuda":
                torch.cuda.empty_cache()

    summary = {
        "run": record,
        "dry_run": dry,
        "n_entries": len(entries),
        "n_computed": n_computed,
        "n_skipped": n_skipped,
        "n_within_tolerance": n_pass,
        "misses": misses,
        "out_root": str(out_root),
        "elapsed_s": time.time() - started,
    }
    summary_path = out_root / f"_summary_{record['config_hash'][:12]}.json"
    summary_path.write_text(
        json.dumps(summary, indent=1, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    print(
        f"[done] entries={len(entries)} computed={n_computed} skipped={n_skipped} "
        f"within_tolerance={n_pass}/{len(entries)} misses={misses}",
        flush=True,
    )
    print(f"[out] {summary_path}", flush=True)

    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    if peak > GPU_BUDGET_GB:
        raise RuntimeError(f"peak GPU memory {peak:.1f} GB > {GPU_BUDGET_GB} GB")


if __name__ == "__main__":
    main()

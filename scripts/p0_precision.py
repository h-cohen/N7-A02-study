"""P0 precision gate (SPEC.md §9.3, P0_infrastructure.md "Gates inside G0").

For each (pilot backbone, geometry, dataset):
 1. calibrate ``Giso`` (or the requested geometry) sigma to the 0.5% median
    ``sel`` flip rate with :func:`psv.calibrate.calibrate_sigma` (probe seed
    ``10**6``, 16 probes);
 2. take 64 candidates (``master_seed=20260101``, indices 0..63, sign +1);
 3. compute ``delta-z = z(theta_i) - z(theta_0)`` on a fixed 1000-row ``sel``
    subset in fp32 (TF32 off; ``compute_logits`` enforces this) and in bf16
    autocast;
 4. report per-candidate cosine of the flattened delta-z (mean/min/median) and
    the argmax agreement of the perturbed predictions.

Pass criterion (blocking): mean cosine >= 0.95 for every (model, geometry,
dataset); otherwise all PSV forwards must run in fp32.

If the 0.5% flip radius is unreachable (``CalibrationError``, e.g. a near
single-class probe whose flip rate stays 0 at any sigma), the group falls back
to a pre-registered fixed sigma (``--fallback-sigma-giso`` /
``--fallback-sigma-grel``) instead of aborting the run.  Such groups are marked
``calibration_failed=true`` / ``sigma_source="fixed_fallback"`` in the JSON
artifact, the ``results.jsonl`` record and the report, and must not be read as
calibrated radii.  Remaining groups always run; per-group results are flushed
to the artifact as they finish.

The script writes a JSON artifact and (only for a real, non-dry run) appends one
record to ``experiments/results.jsonl`` under an exclusive flock.  It never
edits ``src/psv``.

Usage (real run, one GPU; long -> nohup):
  CUDA_VISIBLE_DEVICES=2 nohup scripts/run.sh scripts/p0_precision.py \
      > /data/hadar/radnopt-ssl/logs/p0_precision.log 2>&1 &

Dry run (tiny scale, dirty tree allowed, no results record, no report):
  scripts/run.sh scripts/p0_precision.py --dry-run
"""

from __future__ import annotations

import argparse
import fcntl
import fnmatch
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
        return  # respect an explicit launcher choice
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
from psv.calibrate import (  # noqa: E402
    CALIBRATION_MASTER_SEED,
    CalibrationError,
    calibrate_sigma,
)
from psv.config import (  # noqa: E402
    PROJECT_ROOT,
    build_run_record,
    config_hash,
    git_state,
)
from psv.data import load_dataset_info, load_split_set  # noqa: E402
from psv.evaluate import apply_candidate, compute_logits, load_split_data  # noqa: E402
from psv.probe import fit_probe  # noqa: E402

FEATURE_ROOT = Path("/data/hadar/radnopt-ssl/features")
FEATURE_SPLITS = {
    "waterbirds": {"train": "train", "val": "val", "sel": "sel"},
    "fmow": {"train": "train", "val": "id_val", "sel": "sel"},
}
P0_ROOT = Path("/data/hadar/radnopt-ssl/p0")
RESULTS_PATH = PROJECT_ROOT / "experiments" / "results.jsonl"
REPORT_PATH = PROJECT_ROOT / "experiments" / "reports" / "p0_precision.md"
GPU_BUDGET_GB = 15.0
TARGET_FLIP = 0.005
MASTER_SEED = 20260101

#: Fixed-sigma fallbacks used when the 0.5% radius is unreachable.
#: Giso 4e-4 = DINOv2-B/Waterbirds calibrated value; Grel 0.0224 likewise.
FALLBACK_SIGMA_DEFAULTS = {"Giso": 4e-4, "Grel": 0.0224}
FALLBACK_SIGMA_FLAGS = {
    "Giso": "--fallback-sigma-giso",
    "Grel": "--fallback-sigma-grel",
}


def _fallback_sigma(geometry: str, args: argparse.Namespace) -> tuple[float, str]:
    """Return (sigma, CLI flag name) for ``geometry``'s fixed fallback."""
    try:
        attribute = FALLBACK_SIGMA_FLAGS[geometry].removeprefix("--").replace("-", "_")
    except KeyError:
        raise ValueError(f"no fixed-sigma fallback registered for geometry {geometry!r}")
    return float(getattr(args, attribute)), FALLBACK_SIGMA_FLAGS[geometry]


# ---------------------------------------------------------------------------
# provenance helpers
# ---------------------------------------------------------------------------


def gpu_snapshot() -> dict:
    """Aggregate GPU utilisation/memory plus other processes on our GPU."""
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
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            if int(parts[0]) != physical:
                continue
            snapshot.update(
                {
                    "name": parts[2],
                    "util_percent": int(parts[3]),
                    "memory_used_mb": int(parts[4]),
                    "memory_total_mb": int(parts[5]),
                }
            )
            uuid = parts[1]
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
    except (OSError, subprocess.SubprocessError, ValueError, UnboundLocalError):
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
# head / group evaluation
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
        f"val_acc={probe.val_acc:.4f} ||W||_F={probe.weight_norm:.3f}",
        flush=True,
    )
    return (
        np.ascontiguousarray(probe.W.cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(probe.c.cpu().numpy(), dtype=np.float32),
    )


def evaluate_group(
    backbone,
    W: np.ndarray,
    c: np.ndarray,
    dataset: str,
    geometry: str,
    args: argparse.Namespace,
) -> dict:
    data = load_split_data(dataset, "sel")
    n_subset = min(args.subset, data.n)
    rows = np.asarray(data.rows[:n_subset], dtype=np.int64)
    print(
        f"[group] {backbone.name}/{dataset}/{geometry}: n_subset={n_subset} "
        f"n_candidates={len(args.indices)}",
        flush=True,
    )

    calibration: dict | None = None
    sigma_source = "calibrated"
    calibration_failed = False
    if args.calib_sigma is not None:
        sigma = float(args.calib_sigma)
        sigma_source = "fixed_override"
        print(f"[group] using fixed sigma={sigma:.6g} (calibration skipped)", flush=True)
    else:
        start = time.perf_counter()
        try:
            result = calibrate_sigma(
                backbone,
                W,
                c,
                dataset,
                geometry,
                TARGET_FLIP,
                master_seed=CALIBRATION_MASTER_SEED,
                n_probe=args.calib_probe,
                bf16=False,
                rel_tol=args.calib_rel_tol,
                stop_rel=args.calib_stop_rel,
                max_iter=args.calib_max_iter,
                verbose=args.verbose,
            )
        except CalibrationError as exc:
            # Unreachable 0.5% radius (e.g. probe predicts ~one class): use the
            # pre-registered fixed sigma, flag it, and keep the run going.
            sigma, flag = _fallback_sigma(geometry, args)
            calibration_failed = True
            sigma_source = "fixed_fallback"
            calibration = {
                "master_seed": CALIBRATION_MASTER_SEED,
                "n_probe": args.calib_probe,
                "sigma": sigma,
                "target": TARGET_FLIP,
                "failed": True,
                "fallback": True,
                "fallback_sigma": sigma,
                "fallback_flag": flag,
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_s": time.perf_counter() - start,
            }
            print(
                f"[calib] !!! WARNING: CalibrationError for "
                f"{backbone.name}/{dataset}/{geometry}: {exc}. Using FIXED fallback "
                f"sigma={sigma:.6g} ({flag}); this group is NOT calibrated.",
                flush=True,
            )
        else:
            sigma = float(result.sigma)
            calibration = {
                "master_seed": CALIBRATION_MASTER_SEED,
                "n_probe": args.calib_probe,
                "sigma": sigma,
                "tau": float(result.tau),
                "achieved_median_flip": float(result.achieved_median_flip),
                "target": TARGET_FLIP,
                "rel_error": float(result.relative_error),
                "within_tolerance": bool(result.within_tolerance),
                "n_iter": int(result.n_iter),
                "elapsed_s": time.perf_counter() - start,
            }
            print(
                f"[calib] sigma={sigma:.6g} tau={result.tau:.6g} "
                f"flip={result.achieved_median_flip:.5f} "
                f"({calibration['elapsed_s']:.1f}s)",
                flush=True,
            )

    perturber = backbone.make_perturber(geometry, master_seed=args.master_seed)
    apply_candidate(perturber, 0, 1, 0.0)  # bitwise master -> sigma=0 base
    base32 = compute_logits(
        backbone,
        W,
        c,
        data.images,
        rows,
        batch_size=args.batch_size,
        bf16=False,
        sleep_s=args.sleep_s,
        util_target=args.util_target,
    )
    base16 = compute_logits(
        backbone,
        W,
        c,
        data.images,
        rows,
        batch_size=args.batch_size,
        bf16=True,
        sleep_s=args.sleep_s,
        util_target=args.util_target,
    )

    cosines: list[float] = []
    argmax_agreement: list[float] = []
    delta_norm_ratio: list[float] = []
    try:
        for index in args.indices:
            apply_candidate(perturber, int(index), 1, sigma)
            z32 = compute_logits(
                backbone,
                W,
                c,
                data.images,
                rows,
                batch_size=args.batch_size,
                bf16=False,
                sleep_s=args.sleep_s,
                util_target=args.util_target,
            )
            z16 = compute_logits(
                backbone,
                W,
                c,
                data.images,
                rows,
                batch_size=args.batch_size,
                bf16=True,
                sleep_s=args.sleep_s,
                util_target=args.util_target,
            )
            d32 = (z32.astype(np.float64) - base32.astype(np.float64)).ravel()
            d16 = (z16.astype(np.float64) - base16.astype(np.float64)).ravel()
            denom = max(float(np.linalg.norm(d32) * np.linalg.norm(d16)), 1e-300)
            cosines.append(float(d32 @ d16 / denom))
            argmax_agreement.append(
                float((z32.argmax(axis=1) == z16.argmax(axis=1)).mean())
            )
            delta_norm_ratio.append(
                float(np.linalg.norm(d16) / max(np.linalg.norm(d32), 1e-300))
            )
    finally:
        perturber.restore()

    cos = np.asarray(cosines, dtype=np.float64)
    summary = {
        "model": backbone.name,
        "dataset": dataset,
        "geometry": geometry,
        "status": "ok",
        "sel_split": "sel",
        "n_subset": int(n_subset),
        "subset_rows_sha256": _sha256_rows(rows),
        "n_candidates": len(args.indices),
        "master_seed": int(args.master_seed),
        "indices": [int(i) for i in args.indices],
        "sigma": sigma,
        "sigma_source": sigma_source,
        "calibration_failed": bool(calibration_failed),
        "calibration": calibration,
        "cosine": {
            "mean": float(cos.mean()),
            "min": float(cos.min()),
            "median": float(np.median(cos)),
            "p10": float(np.percentile(cos, 10)),
            "values": [float(v) for v in cos],
        },
        "argmax_agreement": {
            "mean": float(np.mean(argmax_agreement)),
            "min": float(np.min(argmax_agreement)),
            "values": [float(v) for v in argmax_agreement],
        },
        "delta_norm_ratio_bf16_over_fp32": {
            "mean": float(np.mean(delta_norm_ratio)),
            "min": float(np.min(delta_norm_ratio)),
            "max": float(np.max(delta_norm_ratio)),
        },
        "pass": bool(cos.mean() >= 0.95),
        "tf32": False,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
    }
    print(
        f"[group] {backbone.name}/{dataset}/{geometry}: "
        f"cos mean={summary['cosine']['mean']:.5f} "
        f"min={summary['cosine']['min']:.5f} "
        f"median={summary['cosine']['median']:.5f} "
        f"argmax_agree={summary['argmax_agreement']['mean'] * 100:.3f}% "
        f"pass={summary['pass']} sigma_source={sigma_source}"
        + (" (CALIBRATION FAILED -> fixed fallback)" if calibration_failed else ""),
        flush=True,
    )
    return summary


def _sha256_rows(rows: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(rows, dtype=np.int64).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# group selection / incremental artifacts
# ---------------------------------------------------------------------------


def _has_magic(pattern: str) -> bool:
    return any(char in pattern for char in "*?[")


def _expand_only(
    patterns: list[str],
    *,
    models: list[str],
    datasets: list[str],
    geometries: list[str],
) -> list[tuple[str, str, str]]:
    """Expand ``--only MODEL[/DATASET[/GEOMETRY]]`` patterns into groups.

    Each component may be a glob (``*``).  Literal components are validated
    against the registered options and are honoured even when they fall outside
    the default group set, so e.g. ``--only vit-mae-base/waterbirds/Giso`` runs
    exactly one group without needing the other filter flags.
    """
    groups: list[tuple[str, str, str]] = []
    for pattern in patterns:
        parts = [part.strip() for part in pattern.split("/")]
        if not 1 <= len(parts) <= 3 or any(not part for part in parts):
            raise SystemExit(
                f"--only expects MODEL[/DATASET[/GEOMETRY]], got {pattern!r}"
            )
        parts += ["*"] * (3 - len(parts))
        model_pat, dataset_pat, geometry_pat = parts
        selected_models = [m for m in models if fnmatch.fnmatchcase(m, model_pat)]
        selected_datasets = (
            [d for d in datasets if fnmatch.fnmatchcase(d, dataset_pat)]
            if _has_magic(dataset_pat)
            else [dataset_pat]
        )
        selected_geometries = (
            [g for g in geometries if fnmatch.fnmatchcase(g, geometry_pat)]
            if _has_magic(geometry_pat)
            else [geometry_pat]
        )
        for model in selected_models:
            if model not in MODEL_IDS:
                raise SystemExit(f"--only: unknown backbone {model!r}")
        for dataset in selected_datasets:
            if dataset not in FEATURE_SPLITS:
                raise SystemExit(f"--only: unknown dataset {dataset!r}")
        for geometry in selected_geometries:
            if geometry not in FALLBACK_SIGMA_DEFAULTS:
                raise SystemExit(f"--only: unknown geometry {geometry!r}")
        if not (selected_models and selected_datasets and selected_geometries):
            raise SystemExit(f"--only {pattern!r} selects no group")
        for model in selected_models:
            for dataset in selected_datasets:
                for geometry in selected_geometries:
                    group = (model, dataset, geometry)
                    if group not in groups:
                        groups.append(group)
    if not groups:
        raise SystemExit("--only selected no groups")
    return groups


def _write_json(path: Path, payload: dict) -> None:
    """Atomically (re)write ``path`` so partial results survive a later crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _payload(
    record: dict,
    gpu_start: dict,
    gpu_end: dict | None,
    peak: float | None,
    elapsed_s: float,
    results: list[dict],
    n_total: int,
) -> dict:
    fallbacks = [
        {
            "model": item.get("model"),
            "dataset": item.get("dataset"),
            "geometry": item.get("geometry"),
            "sigma": item.get("sigma"),
            "error": (item.get("calibration") or {}).get("error"),
        }
        for item in results
        if item.get("calibration_failed")
    ]
    errors = [
        {
            "model": item.get("model"),
            "dataset": item.get("dataset"),
            "geometry": item.get("geometry"),
            "error": item.get("error"),
        }
        for item in results
        if item.get("status") == "error"
    ]
    complete = len(results) >= n_total
    all_pass = bool(results) and complete and all(
        bool(item.get("pass", False)) for item in results
    )
    return {
        "run": record,
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "peak_memory_gb": peak,
        "elapsed_s": elapsed_s,
        "status": "complete" if complete else "partial",
        "groups_total": n_total,
        "groups_completed": len(results),
        "groups": results,
        "calibration_failures": fallbacks,
        "group_errors": errors,
        "all_pass": all_pass,
        "adopt": "bf16" if all_pass else "fp32",
    }


def _run_groups(
    groups: list[tuple[str, str, str]],
    args: argparse.Namespace,
    out_path: Path,
    *,
    record: dict,
    gpu_start: dict,
    started: float,
) -> list[dict]:
    """Evaluate every group, flushing the artifact after each one.

    A failing group is recorded and skipped so the remaining groups still run;
    calibration misses already fall back to a fixed sigma inside
    :func:`evaluate_group`.
    """
    results: list[dict] = []
    total = len(groups)
    heads: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for position, (model, dataset, geometry) in enumerate(groups, 1):
        print(f"[run] group {position}/{total}: {model}/{dataset}/{geometry}", flush=True)
        try:
            backbone = load_backbone(model, device="cuda")
            try:
                if (model, dataset) not in heads:
                    heads[(model, dataset)] = _fit_head(
                        backbone, dataset, args.probe_max_iter
                    )
                W, c = heads[(model, dataset)]
                summary = evaluate_group(backbone, W, c, dataset, geometry, args)
            finally:
                del backbone
                torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001 - record and continue
            print(
                f"[group] {model}/{dataset}/{geometry}: ERROR "
                f"{type(exc).__name__}: {exc} (continuing with remaining groups)",
                flush=True,
            )
            summary = {
                "model": model,
                "dataset": dataset,
                "geometry": geometry,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "sigma": None,
                "sigma_source": None,
                "calibration_failed": False,
                "calibration": None,
                "cosine": None,
                "argmax_agreement": None,
                "pass": False,
            }
        results.append(summary)
        _write_json(
            out_path,
            _payload(
                record,
                gpu_start,
                None,
                None,
                time.time() - started,
                results,
                total,
            ),
        )
        print(f"[out] partial {len(results)}/{total} -> {out_path}", flush=True)
    return results


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="tiny scale; no results record")
    parser.add_argument("--allow-dirty", action="store_true", help="permit a dirty tree")
    parser.add_argument("--gpu", default="auto", help="physical GPU index or 'auto'")
    parser.add_argument(
        "--model",
        action="append",
        choices=sorted(MODEL_IDS),
        default=None,
        help="repeatable; default both pilot backbones",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        choices=sorted(FEATURE_SPLITS),
        default=None,
        help="repeatable; default waterbirds (plus fmow for dinov2-base)",
    )
    parser.add_argument(
        "--geometry", action="append", choices=("Giso", "Grel"), default=None
    )
    parser.add_argument(
        "--only",
        action="append",
        metavar="MODEL[/DATASET[/GEOMETRY]]",
        default=None,
        help="repeatable group filter, globs allowed, e.g. 'vit-mae-base/*/Giso'",
    )
    parser.add_argument("--subset", type=int, default=1000)
    parser.add_argument("--n-candidates", type=int, default=64)
    parser.add_argument("--master-seed", type=int, default=MASTER_SEED)
    parser.add_argument("--calib-probe", type=int, default=16)
    parser.add_argument("--calib-max-iter", type=int, default=40)
    parser.add_argument("--calib-rel-tol", type=float, default=0.20)
    parser.add_argument("--calib-stop-rel", type=float, default=0.05)
    parser.add_argument(
        "--calib-sigma",
        type=float,
        default=None,
        help="skip calibration and use this sigma (dry-run/debug only)",
    )
    parser.add_argument(
        "--fallback-sigma-giso",
        type=float,
        default=FALLBACK_SIGMA_DEFAULTS["Giso"],
        help="fixed sigma when Giso calibration is unreachable (default: %(default)s)",
    )
    parser.add_argument(
        "--fallback-sigma-grel",
        type=float,
        default=FALLBACK_SIGMA_DEFAULTS["Grel"],
        help="fixed sigma when Grel calibration is unreachable (default: %(default)s)",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--sleep-s", type=float, default=0.0)
    parser.add_argument("--util-target", type=float, default=0.90)
    parser.add_argument("--probe-max-iter", type=int, default=200)
    parser.add_argument("--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dry = bool(args.dry_run)

    models = args.model or (
        ["dinov2-base"] if dry else ["dinov2-base", "vit-mae-base"]
    )
    geometries = args.geometry or ["Giso", "Grel"]
    if dry:
        models = ["dinov2-base"]
        args.subset = min(args.subset, 64)
        args.n_candidates = min(args.n_candidates, 4)
        args.batch_size = min(args.batch_size, 64)
        if args.calib_sigma is None:
            args.calib_probe = min(args.calib_probe, 2)
            args.calib_max_iter = min(args.calib_max_iter, 2)
            args.calib_rel_tol = max(args.calib_rel_tol, 0.5)
            args.calib_stop_rel = max(args.calib_stop_rel, 0.3)
    args.indices = list(range(args.n_candidates))

    # (model, dataset, geometry) groups: all requested geometries on Waterbirds,
    # Giso on FMoW for DINOv2-B (SPEC §9.3 / P0 gate wording).  ``--only``
    # overrides this default set with explicit patterns.
    groups: list[tuple[str, str, str]] = []
    datasets = ["waterbirds"] if dry else args.dataset
    if args.only:
        groups = _expand_only(
            args.only,
            models=models,
            datasets=(datasets or ["waterbirds"]),
            geometries=geometries,
        )
    elif datasets:
        for model in models:
            for dataset in datasets:
                for geometry in geometries:
                    groups.append((model, dataset, geometry))
    else:
        for model in models:
            for geometry in geometries:
                groups.append((model, "waterbirds", geometry))
            if model == "dinov2-base":
                groups.append((model, "fmow", "Giso"))
    print(
        "[run] groups=" + ", ".join("/".join(group) for group in groups),
        flush=True,
    )

    allow_dirty = bool(args.allow_dirty or dry)
    config: dict = {
        "experiment": "p0-precision-gate",
        "version": 1,
        "dry_run": dry,
        "groups": [list(g) for g in groups],
        "target_flip": TARGET_FLIP,
        "calibration_master_seed": CALIBRATION_MASTER_SEED,
        "calibration_probe": args.calib_probe,
        "calibration_max_iter": args.calib_max_iter,
        "calibration_rel_tol": args.calib_rel_tol,
        "calibration_stop_rel": args.calib_stop_rel,
        "calib_sigma_override": args.calib_sigma,
        "fallback_sigma_giso": args.fallback_sigma_giso,
        "fallback_sigma_grel": args.fallback_sigma_grel,
        "only": args.only,
        "master_seed": args.master_seed,
        "indices": args.indices,
        "subset": args.subset,
        "batch_size": args.batch_size,
        "dtypes": ["fp32_tf32_off", "bf16_autocast"],
        "tf32": False,
        "sleep_s": args.sleep_s,
        "util_target": args.util_target,
        "probe_max_iter": args.probe_max_iter,
        "pass_cosine_mean": 0.95,
    }
    record = build_run_record(config, allow_dirty=allow_dirty)
    cfg_hash = record["config_hash"]
    print(
        f"[run] config_hash={cfg_hash} git={record['git_commit']} "
        f"dirty={record['git_dirty']} dry={dry}",
        flush=True,
    )
    if record["git_dirty"] and not allow_dirty:
        raise SystemExit("refusing to run from a dirty tree")

    gpu_start = gpu_snapshot()
    print(f"[gpu] {gpu_start}", flush=True)

    out_dir = (P0_ROOT / "dryrun" if dry else P0_ROOT)
    out_path = out_dir / f"precision_{cfg_hash[:12]}{'_dryrun' if dry else ''}.json"
    started = time.time()
    results = _run_groups(
        groups,
        args,
        out_path,
        record=record,
        gpu_start=gpu_start,
        started=started,
    )

    gpu_end = gpu_snapshot()
    peak = torch.cuda.max_memory_allocated() / 1e9
    if peak > GPU_BUDGET_GB:
        raise RuntimeError(f"peak GPU memory {peak:.1f} GB > {GPU_BUDGET_GB} GB budget")
    payload = _payload(
        record,
        gpu_start,
        gpu_end,
        peak,
        time.time() - started,
        results,
        len(groups),
    )
    all_pass = payload["all_pass"]
    fallbacks = payload["calibration_failures"]
    group_errors = payload["group_errors"]
    _write_json(out_path, payload)
    print(f"[out] {out_path}", flush=True)
    if fallbacks:
        print(
            f"[warn] {len(fallbacks)} group(s) used the fixed-sigma fallback "
            f"(calibration unreachable): "
            + ", ".join(
                f"{f['model']}/{f['dataset']}/{f['geometry']}@{f['sigma']:.3e}"
                for f in fallbacks
            ),
            flush=True,
        )
    if group_errors:
        print(
            f"[warn] {len(group_errors)} group(s) failed and were skipped: "
            + ", ".join(
                f"{e['model']}/{e['dataset']}/{e['geometry']}" for e in group_errors
            ),
            flush=True,
        )

    if not dry:
        append_result(
            {
                "kind": "p0_precision",
                "timestamp": time.strftime("%FT%T%z"),
                "config_hash": cfg_hash,
                "git_commit": record["git_commit"],
                "git_dirty": record["git_dirty"],
                "versions": record["versions"],
                "gpu_start": gpu_start,
                "gpu_end": gpu_end,
                "peak_memory_gb": peak,
                "elapsed_s": payload["elapsed_s"],
                "status": payload["status"],
                "all_pass": all_pass,
                "adopt": payload["adopt"],
                "calibration_failures": fallbacks,
                "group_errors": group_errors,
                "groups": [
                    {
                        "model": item.get("model"),
                        "dataset": item.get("dataset"),
                        "geometry": item.get("geometry"),
                        "status": item.get("status", "ok"),
                        "sigma": item.get("sigma"),
                        "sigma_source": item.get("sigma_source"),
                        "calibration_failed": bool(item.get("calibration_failed")),
                        "calibration": item.get("calibration"),
                        "cosine": item.get("cosine"),
                        "argmax_agreement": item.get("argmax_agreement"),
                        "pass": bool(item.get("pass", False)),
                        "error": item.get("error"),
                    }
                    for item in results
                ],
                "artifact": str(out_path),
            }
        )
        lines = [
            "# P0 precision gate (SPEC §9.3)",
            "",
            f"config `{cfg_hash}` · commit `{record['git_commit']}` · "
            f"dirty={record['git_dirty']} · peak {peak:.2f} GB · "
            f"gpu util other users start/end: {gpu_start.get('util_percent')}% / "
            f"{gpu_end.get('util_percent')}%",
            "",
            "Δz fp32 (TF32 off) vs bf16 autocast, 64 candidates at the 0.5% "
            "median flip radius; pass = mean cosine ≥ 0.95.",
            "",
        ]
        if fallbacks:
            lines += [
                f"> ⚠ **{len(fallbacks)} group(s) used the fixed-sigma fallback.** "
                "The 0.5% flip radius was unreachable (CalibrationError), so a "
                "pre-registered fixed sigma was used instead.  These rows are "
                "**not calibrated** and are marked `fixed_fallback`.",
                "",
            ]
        if group_errors:
            lines += [
                f"> ✖ **{len(group_errors)} group(s) errored and were skipped**; "
                "see the table and `group_errors` in the artifact.",
                "",
            ]
        lines += [
            "| model | dataset | geom | σ | σ source | flip | cos mean | cos min | cos med | argmax agree | pass |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for item in results:
            if item.get("status") == "error":
                lines.append(
                    f"| {item.get('model')} | {item.get('dataset')} | "
                    f"{item.get('geometry')} | – | ERROR | – | – | – | – | – | "
                    f"ERROR: {item.get('error')} |"
                )
                continue
            flip = (item.get("calibration") or {}).get("achieved_median_flip")
            flip_text = "n/a (fallback)" if flip is None else f"{flip:.4f}"
            source = item.get("sigma_source", "calibrated")
            if item.get("calibration_failed"):
                source = f"**{source}**"
            lines.append(
                f"| {item['model']} | {item['dataset']} | {item['geometry']} | "
                f"{item['sigma']:.3e} | {source} | {flip_text} | "
                f"{item['cosine']['mean']:.5f} | {item['cosine']['min']:.5f} | "
                f"{item['cosine']['median']:.5f} | "
                f"{item['argmax_agreement']['mean'] * 100:.3f}% | {item['pass']} |"
            )
        lines += [
            "",
            f"Verdict: {'PASS — bf16 admissible' if all_pass else 'FAIL — adopt fp32 for all PSV forwards'}.",
            "",
        ]
        if fallbacks:
            lines += [
                "Fixed-sigma fallbacks (not calibrated):",
                "",
                *[
                    f"- {f['model']}/{f['dataset']}/{f['geometry']}: "
                    f"σ={f['sigma']:.6g} ({f['error']})"
                    for f in fallbacks
                ],
                "",
            ]
        lines += ["Artifacts: " + str(out_path), ""]
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
        print(f"[report] {REPORT_PATH} verdict={'PASS' if all_pass else 'ADOPT_FP32'}", flush=True)


if __name__ == "__main__":
    main()

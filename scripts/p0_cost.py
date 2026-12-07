"""P0 cost table (SPEC.md §9.5) — arithmetic only, no decisions.

Reads the JSON produced by ``scripts/p0_throughput.py`` and emits GPU-hours for

  population run = N*(n_sel+n_val)/throughput
                   + 50-member test pass over the dataset's test split(s),

for Waterbirds (sel 1000 / val 1199 / test 5794) and FMoW (sel 5000 / val
11483 / id_test 11327 / test 22108), N in {256, 512, 1024}, every
model x geometry x dtype.  Also emits the B3 refit-head cost per candidate
(5000 train + n_sel + n_val images) for N=512, and projected Phase 1 / Phase 2
totals for the plan inventory, compared with the 150 GPU-h total and 12 GPU-h
per-run caps.  Throughput values are the effective, duty-cycled rates labelled
"measured under contention"; they are not peak hardware rates.

Full table -> ``/data/hadar/radnopt-ssl/p0/cost_table.csv`` (or ``dryrun/``).
Markdown report -> ``experiments/reports/p0_cost.md`` (real runs only).
``experiments/results.jsonl`` receives one record only for a real run.

Usage:
  scripts/run.sh scripts/p0_cost.py                       # latest real throughput
  scripts/run.sh scripts/p0_cost.py --dry-run             # latest dry throughput
  scripts/run.sh scripts/p0_cost.py --throughput path.json
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import time
from pathlib import Path

from psv.config import PROJECT_ROOT, build_run_record

P0_ROOT = Path("/data/hadar/radnopt-ssl/p0")
RESULTS_PATH = PROJECT_ROOT / "experiments" / "results.jsonl"
REPORT_PATH = PROJECT_ROOT / "experiments" / "reports" / "p0_cost.md"

MODELS = ("dinov2-base", "vit-mae-base")
DATASETS = {
    "waterbirds": {
        "n_sel": 1000,
        "n_val": 1199,
        "test_id": 5794,
        "test_ood": None,  # same split; worst-group metric reuses it
        "train": 4795,
    },
    "fmow": {
        "n_sel": 5000,
        "n_val": 11483,
        "test_id": 11327,
        "test_ood": 22108,
        "train": 76956,
    },
}
# Brief fixes the B3 refit-head budget at 5,000 training images.
B3_TRAIN = 5000
GEOMETRIES = ("Giso", "Grel", "Glast", "Gfirst")
N_VALUES = (256, 512, 1024)
TEST_MEMBERS = 50
CAP_TOTAL_H = 150.0
CAP_RUN_H = 12.0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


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


def _lookup(best: dict, model: str, geometry: str, dtype: str) -> dict | None:
    """Throughput entry for (model, geometry, dtype); geometry picks the path."""
    per_model = best.get(model, {})
    if geometry == "Glast":
        keys = [k for k in per_model if k.startswith("cached/")]
    else:
        keys = [k for k in per_model if k.startswith("full/")]
    if not keys:
        return None
    entry = per_model[keys[0]].get(dtype)
    if entry is None:
        return None
    return entry


def _hours(images: float, throughput: float) -> float:
    return float(images) / max(float(throughput), 1e-9) / 3600.0


def population_cost(
    spec: dict, throughput: float, n_candidates: int
) -> dict[str, float]:
    pass1 = _hours(n_candidates * (spec["n_sel"] + spec["n_val"]), throughput)
    test_id = _hours(TEST_MEMBERS * spec["test_id"], throughput)
    test_ood = (
        _hours(TEST_MEMBERS * spec["test_ood"], throughput)
        if spec["test_ood"] is not None
        else 0.0
    )
    return {
        "pass1_h": pass1,
        "test_id_h": test_id,
        "test_ood_h": test_ood,
        "total_h": pass1 + test_id + test_ood,
    }


def b3_cost(spec: dict, throughput: float, n_candidates: int = 512) -> dict[str, float]:
    pass1 = _hours(n_candidates * (B3_TRAIN + spec["n_sel"] + spec["n_val"]), throughput)
    test_id = _hours(TEST_MEMBERS * spec["test_id"], throughput)
    test_ood = (
        _hours(TEST_MEMBERS * spec["test_ood"], throughput)
        if spec["test_ood"] is not None
        else 0.0
    )
    return {
        "pass1_h": pass1,
        "test_id_h": test_id,
        "test_ood_h": test_ood,
        "total_h": pass1 + test_id + test_ood,
    }


def calibration_hours(spec: dict, throughput: float, probes: int, evals: int) -> float:
    return _hours(probes * evals * spec["n_sel"], throughput)


def phase_totals(
    args: argparse.Namespace,
    table: list[dict],
    dtype: str,
    radii: tuple[int, ...],
) -> dict[int, dict[str, float]]:
    """Phase 1 / Phase 2 totals in GPU-h for one dtype, per R."""
    cells = [(m, d) for d in DATASETS for m in MODELS]
    by_key = {(row["model"], row["dataset"], row["geometry"], row["dtype"], row["N"]): row
              for row in table}
    phase1 = 0.0
    phase1_runs: list[float] = []
    phase2_by_r: dict[int, float] = {r: 0.0 for r in radii}
    per_run_max = 0.0
    for model, dataset in cells:
        spec = DATASETS[dataset]
        giso = by_key.get((model, dataset, "Giso", dtype, 512))
        if giso is None:
            continue
        tp = float(giso["throughput_img_s"])
        b3 = b3_cost(spec, tp, 512)
        phase1 += 3 * b3["total_h"]
        phase1_runs.extend([b3["total_h"]] * 3)
        per_run_max = max(per_run_max, b3["total_h"])
        phase1 += calibration_hours(spec, tp, args.calib_probes, args.calib_evals)
        for geometry in GEOMETRIES:
            row = by_key.get((model, dataset, geometry, dtype, 1024))
            if row is None:
                continue
            # Both populations (plain 1024 and antithetic 1024 forwards) cost
            # the same forward budget.
            run = row["pass1_h"] + row["test_id_h"] + row["test_ood_h"]
            per_run_max = max(per_run_max, run)
            for r in radii:
                phase2_by_r[r] += 3 * 2 * r * run
    phase2_runs = [
        by_key[(m, d, g, dtype, 1024)]["total_h"]
        for (m, d) in cells
        for g in GEOMETRIES
        if (m, d, g, dtype, 1024) in by_key
    ]
    runs_over_cap = sum(1 for h in phase1_runs + phase2_runs if h > CAP_RUN_H)
    return {
        "phase1_h": phase1,
        "phase2_h": phase2_by_r,
        "per_run_max_h": per_run_max,
        "runs_over_12h": runs_over_cap,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--throughput", type=Path, default=None)
    parser.add_argument("--radii", default="1,3,5,6")
    parser.add_argument("--calib-probes", type=int, default=16)
    parser.add_argument(
        "--calib-evals",
        type=int,
        default=10,
        help="assumed sigma evaluations per calibration (recorded, not measured)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dry = bool(args.dry_run)
    radii = tuple(int(x) for x in args.radii.split(",") if x.strip())
    if dry:
        radii = (1,)
    if args.throughput is None:
        stamp = "_dryrun" if dry else ""
        args.throughput = P0_ROOT / ("dryrun" if dry else "") / f"throughput_latest{stamp}.json"
    path = Path(args.throughput)
    if not path.exists():
        raise SystemExit(f"throughput JSON not found: {path}")
    source = json.loads(path.read_text(encoding="utf-8"))
    best = source["best"]
    allow_dirty = bool(args.allow_dirty or dry)

    config = {
        "experiment": "p0-cost",
        "version": 1,
        "dry_run": dry,
        "throughput_artifact": str(path),
        "throughput_config_hash": source["run"]["config_hash"],
        "n_values": list(N_VALUES),
        "geometries": list(GEOMETRIES),
        "test_members": TEST_MEMBERS,
        "b3_train_images": B3_TRAIN,
        "b3_candidates": 512,
        "radii": list(radii),
        "calib_probes": args.calib_probes,
        "calib_evals": args.calib_evals,
        "datasets": DATASETS,
        "cap_total_gpu_h": CAP_TOTAL_H,
        "cap_run_gpu_h": CAP_RUN_H,
    }
    record = build_run_record(config, allow_dirty=allow_dirty, include_gpu=False)
    cfg_hash = record["config_hash"]
    print(f"[run] cost config_hash={cfg_hash} throughput={path} dry={dry}", flush=True)

    table: list[dict] = []
    for dataset, spec in DATASETS.items():
        for model in MODELS:
            for geometry in GEOMETRIES:
                for dtype in ("fp32", "bf16"):
                    entry = _lookup(best, model, geometry, dtype)
                    if entry is None:
                        continue
                    tp = float(entry["images_per_s"])
                    for n in N_VALUES:
                        cost = population_cost(spec, tp, n)
                        table.append(
                            {
                                "dataset": dataset,
                                "model": model,
                                "geometry": geometry,
                                "dtype": dtype,
                                "N": n,
                                "throughput_img_s": tp,
                                "batch_size": entry["batch_size"],
                                **cost,
                            }
                        )
    if not table:
        raise SystemExit("no matching throughput entries (check model/geometry/dtype)")

    out_dir = (P0_ROOT / "dryrun" if dry else P0_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / ("cost_table_dryrun.csv" if dry else "cost_table.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"[out] {csv_path}", flush=True)

    plan = {}
    for dtype in ("fp32", "bf16"):
        plan[dtype] = phase_totals(args, table, dtype, radii)
        totals = plan[dtype]
        print(
            f"[plan{'/dry' if dry else ''}] {dtype}: Phase1={totals['phase1_h']:.1f} GPU-h "
            + " ".join(f"Phase2(R={r})={totals['phase2_h'][r]:.1f}" for r in radii)
            + f" max_run={totals['per_run_max_h']:.1f}h "
            f"runs>12h={totals['runs_over_12h']}",
            flush=True,
        )

    # Console summary for dry runs.
    if dry:
        for row in table[:6]:
            print(row, flush=True)

    if not dry:
        append_result(
            {
                "kind": "p0_cost",
                "timestamp": time.strftime("%FT%T%z"),
                "config_hash": cfg_hash,
                "git_commit": record["git_commit"],
                "git_dirty": record["git_dirty"],
                "versions": record["versions"],
                "gpu": "none (CPU-only arithmetic over throughput JSON)",
                "throughput_artifact": str(path),
                "throughput_config_hash": source["run"]["config_hash"],
                "plan_gpu_h": plan,
                "cap_total_gpu_h": CAP_TOTAL_H,
                "cap_run_gpu_h": CAP_RUN_H,
                "artifact": str(csv_path),
            }
        )

        lines = [
            "# P0 cost table (SPEC §9.5) — GPU-hours",
            "",
            f"cost config `{cfg_hash}` · throughput config "
            f"`{source['run']['config_hash']}` · commit `{record['git_commit']}` · "
            f"throughput labelled **measured under contention**.",
            "",
            "Per-run cost includes pass 1 + 50-member test pass (ID and OOD "
            "where they are distinct splits). N=1024, GPU-h:",
            "",
            "| cell | geom | fp32 | bf16 |",
            "|---|---|---|---|",
        ]
        by_key = {
            (r["model"], r["dataset"], r["geometry"], r["dtype"]): r for r in table
        }
        for dataset in DATASETS:
            for model in MODELS:
                for geometry in GEOMETRIES:
                    fp32 = by_key.get((model, dataset, geometry, "fp32"))
                    bf16 = by_key.get((model, dataset, geometry, "bf16"))
                    if fp32 is None and bf16 is None:
                        continue
                    lines.append(
                        f"| {dataset}/{model} | {geometry} | "
                        f"{fp32['total_h']:.2f} | {bf16['total_h']:.2f} |"
                    )
        lines += [
            "",
            f"B3 refit-head (N=512, 5,000 train images, Giso full-weight) per "
            f"seed and per-run cap {CAP_RUN_H:.0f} h, total cap {CAP_TOTAL_H:.0f} h:",
            "",
            "| cell | fp32 B3 h | bf16 B3 h |",
            "|---|---|---|",
        ]
        for dataset in DATASETS:
            for model in MODELS:
                spec = DATASETS[dataset]
                values = []
                for dtype in ("fp32", "bf16"):
                    entry = _lookup(best, model, "Giso", dtype)
                    values.append(
                        f"{b3_cost(spec, entry['images_per_s'])['total_h']:.2f}"
                        if entry
                        else "n/a"
                    )
                lines.append(f"| {dataset}/{model} | {values[0]} | {values[1]} |")
        lines += [
            "",
            "| R | Phase1 fp32 | Phase1 bf16 | Phase2 fp32 | Phase2 bf16 | max run fp32 | max run bf16 |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in radii:
            lines.append(
                f"| {r} | {plan['fp32']['phase1_h']:.1f} | "
                f"{plan['bf16']['phase1_h']:.1f} | "
                f"{plan['fp32']['phase2_h'][r]:.1f} | "
                f"{plan['bf16']['phase2_h'][r]:.1f} | "
                f"{plan['fp32']['per_run_max_h']:.1f} | "
                f"{plan['bf16']['per_run_max_h']:.1f} |"
            )
        lines += [
            "",
            f"Phase 1 = 4 cells x 3 seeds x B3 N=512 + 4 calibrations "
            f"({args.calib_probes} probes x {args.calib_evals} sigma evals, assumed). "
            f"Phase 2 = 4 cells x 4 geometries x 3 seeds x 2 populations x R. "
            f"Runs over the {CAP_RUN_H:.0f} h cap: fp32 "
            f"{plan['fp32']['runs_over_12h']} / bf16 {plan['bf16']['runs_over_12h']}. "
            f"All totals exclude Phase 0 spend; numbers only, no decision.",
            "",
            f"Full CSV: {csv_path}",
            "",
        ]
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
        print(f"[report] {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

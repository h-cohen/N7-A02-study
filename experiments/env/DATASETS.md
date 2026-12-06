# Datasets — Phase 0 step 1 (2026-12-03)
Machine-readable: `experiments/env/datasets.json` (from `ds_waterbirds.json`, `ds_fmow.json`, `ds_camelyon17.json`,
`imagenet_hf.json`, `imagenet_local.json`). Loader: wilds 2.0.1 official `get_dataset`, root `/data/hadar/radnopt-ssl/data`.

## Waterbirds — WILDS `waterbirds` v1.0 (`waterbirds_v1.0`, 489,289,072 B compressed)
- Splits (official): **train 4,795 · val 1,199 · test 5,794** (total 11,788). The loader has **no `id_val`/`id_test`**: `val` is the only validation split and `test` the only test split (used for both average and worst-group accuracy).
- Classes: 2 (y=0 landbird, y=1 waterbird). Groups = (y, background), background 0=land / 1=water → 4 groups.

| Group | train | val | test |
|---|---|---|---|
| landbird on land | 3,498 | 467 | 2,255 |
| landbird on water | 184 | 466 | 2,255 |
| waterbird on land | 56 | 133 | 642 |
| waterbird on water | 1,057 | 133 | 642 |

- Resolution: loader declares (224, 224), but stored images are variable-size with the long side ≈ 500 px (samples 500×455, 500×359, 421×500, 278×408, …) → resizing/cropping is required.
- License (loader docstring): "restricted to non-commercial research and educational purposes".

## FMoW — WILDS `fmow` v1.1 (`fmow_v1.1`, 53,893,501,163 B compressed; 52 GB on disk)
- Splits (official, scheme `time_after_2016`): **train 76,863 · id_val 11,483 · id_test 11,327 · val (OOD val) 19,915 · test (OOD test) 22,108**.
- **`id_test` exists in the loader** (`split_dict = {train:0, id_val:1, id_test:2, val:3, test:4}`).
- Row accounting: 523,846 metadata rows → 470,086 after dropping sequestered rows → 141,696 assigned to the five splits; 328,390 unassigned (unused OOD-period images).
- Years (loader index i → 2002+i): train/id_val/id_test 2002–2012; OOD val 2013–2015; OOD test 2016–2017.
- Classes: 62. Regions (6): Asia, Europe, Africa, Americas, Oceania, Other. The official worst-region metric **skips "Other"**.

| Region | train | id_val | id_test | val (OOD) | test (OOD) |
|---|---|---|---|---|---|
| Asia | 17,809 | 2,693 | 2,615 | 4,121 | 4,963 |
| Europe | 34,816 | 5,268 | 5,150 | 7,732 | 5,858 |
| Africa | 1,582 | 190 | 209 | 803 | 2,593 |
| Americas | 20,973 | 3,076 | 3,130 | 6,562 | 8,024 |
| Oceania | 1,641 | 251 | 218 | 693 | 666 |
| Other | 42 | 5 | 5 | 4 | 4 |

- Resolution: 224×224 (declared; all sampled images 224×224). License: FMoW Challenge Public License (`LICENSE` in the dataset dir).
- Loader note: needs the pandas-3 timestamp fallback (ENV.md) — the unpatched loader crashes in this environment.

## Comparison with SPEC §8.2 / §8.3
- FMoW names `id_test` and `test` match the loader. SPEC's `val` ("official ID val") corresponds to loader key **`id_val`** (11,483); the loader's `val` is the OOD val (19,915) and is not used by SPEC.
- Waterbirds: SPEC lists no separate ID test — correct, the loader has only `test` (5,794).
- `sel` defaults (SPEC: 1,000 Waterbirds / 5,000 FMoW, stratified from official train): Waterbirds' smallest train group is waterbird-on-land = **56**, so a 1,000-row group-stratified `sel` holds only ≈12 of it. FMoW train has 62 classes × 6 regions and the smallest regions are small (Other 42, Africa 1,582, Oceania 1,641), so many region×class cells are tiny or empty. Information for the PI, not a spec error.

## Camelyon17 — metadata check only (not downloaded; no local copy)
- WILDS `camelyon17` v1.0: official URL reachable (HTTP 200, content-length 10,658,894,493 B). Splits: `train`, `id_val`, `test`, `val` (OOD val). 2 classes, 96×96 patches, eval grouper `slide`. License CC0.

## ImageNet-1k / V2 / R / Sketch / A — Phase 3 (not downloaded)
- Local read-only scan of `/data` and `/storage` (depth ≤ 7; names containing `imagenet`/`ilsvrc`): **no full ImageNet-1k or shift dataset on this machine**. Only other users' subsets: `/storage/rajaee/datasets/imagenet100` (15 GB), `/storage/rajaee/datasets/imagenette` (1.5 GB).
- HF Hub: `ILSVRC/imagenet-1k` exists but is **gated (auto)** → needs `HF_TOKEN` + accepted terms. Ungated candidates: `vaishaal/ImageNetV2` (mit), `axiong/imagenet-r` (mit), `songweig/imagenet_sketch` (license unknown), `barkermrl/imagenet-a` (mit), `clip-benchmark/wds_imagenet{v2,-r,_sketch,-a}`.
- Sizes and class coverage of the shift sets were not verified (no download in this step).

## Reproduce
```
scripts/phase0/run.sh scripts/phase0/dl_wilds.py waterbirds     # or fmow (54 GB); already on disk
scripts/phase0/run.sh scripts/phase0/ds_info.py waterbirds       # or fmow
scripts/phase0/run.sh scripts/phase0/camelyon_check.py           # HEAD request + class metadata, no download
scripts/phase0/run.sh scripts/phase0/imagenet_avail.py           # HF metadata
scripts/phase0/run.sh scripts/phase0/imagenet_local.py           # read-only local scan (~1 min)
scripts/phase0/run.sh scripts/phase0/build_datasets.py
```

# P0 cost table (SPEC §9.5) — GPU-hours

cost config `c37b846d0a55dc27c7ee56420c6ba336c37a47a0e8119e311b029940174f850e` · throughput config `d13bfdc027d0506df75d417ad9ab0933e6b48329265915211022097565fc5484` · commit `a99ddcc55ebab511db33fc0a6542b65b3b44da9a` · throughput labelled **measured under contention**.

Per-run cost includes pass 1 + 50-member test pass (ID and OOD where they are distinct splits). N=1024, GPU-h:

| cell | geom | fp32 | bf16 |
|---|---|---|---|
| waterbirds/dinov2-base | Giso | 2.54 | 1.65 |
| waterbirds/dinov2-base | Grel | 2.54 | 1.65 |
| waterbirds/dinov2-base | Glast | 0.94 | 0.64 |
| waterbirds/dinov2-base | Gfirst | 2.54 | 1.65 |
| waterbirds/vit-mae-base | Giso | 1.90 | 0.56 |
| waterbirds/vit-mae-base | Grel | 1.90 | 0.56 |
| waterbirds/vit-mae-base | Glast | 0.57 | 0.50 |
| waterbirds/vit-mae-base | Gfirst | 1.90 | 0.56 |
| fmow/dinov2-base | Giso | 18.56 | 12.01 |
| fmow/dinov2-base | Grel | 18.56 | 12.01 |
| fmow/dinov2-base | Glast | 6.89 | 4.65 |
| fmow/dinov2-base | Gfirst | 18.56 | 12.01 |
| fmow/vit-mae-base | Giso | 13.87 | 4.12 |
| fmow/vit-mae-base | Grel | 13.87 | 4.12 |
| fmow/vit-mae-base | Glast | 4.16 | 3.68 |
| fmow/vit-mae-base | Gfirst | 13.87 | 4.12 |

B3 refit-head (N=512, 5,000 train images, Giso full-weight) per seed and per-run cap 12 h, total cap 150 h:

| cell | fp32 B3 h | bf16 B3 h |
|---|---|---|
| waterbirds/dinov2-base | 3.98 | 2.57 |
| waterbirds/vit-mae-base | 2.97 | 0.88 |
| fmow/dinov2-base | 12.68 | 8.20 |
| fmow/vit-mae-base | 9.47 | 2.82 |

| R | Phase1 fp32 | Phase1 bf16 | Phase2 fp32 | Phase2 bf16 | max run fp32 | max run bf16 |
|---|---|---|---|---|---|---|
| 1 | 89.0 | 44.3 | 739.2 | 387.0 | 18.6 | 12.0 |
| 3 | 89.0 | 44.3 | 2217.5 | 1161.0 | 18.6 | 12.0 |
| 5 | 89.0 | 44.3 | 3695.8 | 1935.0 | 18.6 | 12.0 |
| 6 | 89.0 | 44.3 | 4434.9 | 2322.0 | 18.6 | 12.0 |

Phase 1 = 4 cells x 3 seeds x B3 N=512 + 4 calibrations (16 probes x 10 sigma evals, assumed). Phase 2 = 4 cells x 4 geometries x 3 seeds x 2 populations x R. Runs over the 12 h cap: fp32 9 / bf16 3. All totals exclude Phase 0 spend; numbers only, no decision.

Full CSV: /data/hadar/radnopt-ssl/p0/cost_table.csv

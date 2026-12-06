# P0 / G0 — Linear-probe sanity: our L-BFGS probe vs sklearn LogisticRegression

Date 2026-12-05. LP config hash `e8ef170a125a…`; feature hash `d61609ae75db…`; commit 09ac417 (tree dirty — workers do not commit). One RTX A6000 (GPU 7), torch 2.14.1+cu126.

**Protocol.** fp32 CLS after final norm (DINOv2-B; MAE-B `ViTMAEModel`, mask_ratio=0, identity noise). Splits from `splits/*.json`: `train` = official train − sel, `val`, and `test` (FMoW: `id_test`), read once via a frozen config hash. Both solvers get identical raw features — no standardisation on either side. Objective `mean CE + (λ/2)‖W‖²_F`; sklearn `C = 1/(λ·n_train)` (equivalence verified algebraically). λ chosen on `val` from 10 log-spaced values in [1e-6, 1] (tie → smaller λ). Ours: full-batch fp32 L-BFGS, strong-Wolfe, max_iter 3000, tol_grad 1e-9 (3000- and 6000-iteration fits agree exactly on the MAE/FMoW λ). sklearn: `lbfgs`, tol 1e-6, max_iter 3000.

| cell | n (train/val/test) | λ* | our val | sk val | Δval | our test | sk test | Δtest | ‖W‖_F our/sk |
|---|---|---|---|---|---|---|---|---|---|
| DINOv2-B / Waterbirds | 3795/1199/5794 | 1.0e-4 | 95.58 | 95.58 | +0.00 | 94.94 | 94.98 | −0.03 | 2.17/2.80 |
| MAE-B / Waterbirds | 3795/1199/5794 | 1.0 | 77.81 | 77.81 | +0.00 | 77.84 | 77.84 | +0.00 | 0.29/0.22 |
| DINOv2-B / FMoW | 71863/11483/11327 | 2.15e-3 | 46.76 | 46.74 | +0.03 | 45.65 | 45.61 | +0.04 | 12.61/12.62 |
| MAE-B / FMoW | 71863/11483/11327 | 4.64e-6 | 42.55 | 42.58 | −0.03 | 43.29 | 43.35 | −0.05 | 267.70/269.12 |

Accuracy in %. Worst-group (Waterbirds test) and worst-region (FMoW id_test): DINOv2 84.11/84.27 and 40.00/40.00; MAE 0.00/0.00 and 41.11/41.17 (ours/sklearn).

**Verdict: PASS — max |Δ| = 0.05 pt on both val and test (criterion ≤ 2 pt), all four cells.**

**Diagnosed gap (not hidden).** A first run with our max_iter = 200 failed MAE/FMoW: λ = 1e-6, val 36.47 vs 41.86 (−5.39 pt), test 37.34 vs 42.88 (−5.54 pt); our train acc 40.3% vs sklearn 56.9%, ‖W‖ 88.2 vs 438.3. Cause = solver budget, not the L2 mapping or standardisation: at 1000 iters val/test rise to 41.39/42.18; at 3000 the converged val sweep selects λ = 4.64e-6 (val 42.55) and the gap vanishes. sklearn at max_iter 2000 was itself unconverged (`n_iter_` = 2000); final reference fits used 87/18/554/2419 iterations.

**Notes.** (i) Selected λ sits at a grid edge for MAE: Waterbirds λ = 1.0 (max), FMoW λ = 4.6e-6 (near min) — the [1e-6, 1] grid may bound the MAE optimum; DINOv2 cells are interior. (ii) MAE Waterbirds worst-group = 0 (one group fully misclassified) — feature quality, not implementation. (iii) DINOv2 Waterbirds train/val features were reused from 2026-12-04 and verified against fresh extraction (max relative diff 3.3e-6). All required split features exist for both models (`features/<model>/<dataset>_<split>.npy`; 11 files/model). (iv) Shared machine, load 75–110 on 64 cores: extraction 47–333 img/s, sklearn reference fit 2–486 s per cell.

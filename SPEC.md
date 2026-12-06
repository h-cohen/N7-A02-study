# Perturb-Select-Vote on Self-Supervised Vision Backbones — Specification and Experiment Plan

*Spec version 1.1, 2026-12-03. This document is self-contained. Treat it as the project's source of truth. If a gate, metric or hypothesis must change, record a dated amendment in `RESULTS.md` with the reason; never edit a pre-registered item silently.*

---

## 1. Background (what is known)

**Perturb-select-vote (PSV).** RandOpt (Gan & Isola, "Neural Thickets", ICML 2026, arXiv:2603.12228) adapts a pretrained model without gradients:

- sample N Gaussian weight perturbations θ_i = θ₀ + σε_i;
- score each on a small labelled set;
- keep the top K;
- majority-vote their predictions at test time.

Gains appear only for large models (from roughly 1.5B parameters in their LLM study).

Prior findings this project builds on:

- **Dufour et al., "Rethinking Neural Thickets Without Weight Perturbations"** (arXiv:2610.40649).
  - A random bias added to the *output logits* of a frozen model matches weight perturbation on LLMs.
  - A first-order Taylor argument shows that small weight perturbations act mainly through induced logit shifts.
  - On DINOv3 (~7B, self-supervised), full-weight PSV with the linear probe **refit per candidate** gains ≤ +1.0 point. Logit PSV with a single fixed probe gains +6.2 (FMoW worst-region) and +5.0 (Waterbirds worst-group). A closed-form per-class bias, b_c = log π_true(c) − log π_pred(c), recovers most of that.
  - Conclusion: vision gains so far are class-prior recalibration. The noise was isotropic; no other SSL objective was tested.
- **Asilis, Hong & Sharan, "Does Random Search Discover Task Experts?"** (arXiv:2611.01262). A selection-noise null explains > 75% of the top candidate's lift in 10 of 12 LLM pairs. The expected lift from pure noise is ≈ a_N√(v/m), where a_N = E[max of N standard normals] and v is the per-question reward variance.
- **Yoshihara & Hamade, "Modular Norm RandOpt"** (arXiv:2609.25745). Per-module, norm-aware noise scaling beats isotropic RandOpt on LLMs. Untested in vision.
- **Kim et al., "Not the Dimension, the Norm"** (arXiv:2608.01624). The perturbation norm, not the subspace, controls gradient-free perturbation search.
- **Zhang, Yang & Kasneci, "CoRP"** (arXiv:2605.31494). Split-half reliability statistics for rewarded perturbations. *Subspace excess* is stable in 25/25 LLM pairs; *mean consensus* in only 10/25.
- **Kumar et al., "Fine-Tuning can Distort Pretrained Features"** (ICLR 2022, arXiv:2202.10054). In a two-layer linear model, gradient fine-tuning distorts features off the ID subspace and hurts OOD accuracy; LP-FT mitigates this.
- **Zeroth-order theory.** MeZO (arXiv:2305.17333) bounds progress by the Hessian's local effective rank. Park et al. (arXiv:2501.19099) and arXiv:2510.00419 link structured or block-wise perturbation scales to effective rank. Antithetic (mirrored) sampling is standard in evolution strategies (Salimans et al., arXiv:1703.03864).

## 2. Theory this project tests

These results were derived in a two-layer linear model, f(x) = vᵀBx. ID inputs span a subspace S with second moment Σ; OOD inputs may have mass on S⊥. The linear probe (LP) head v₀ is fit on pretrained B₀, and δ = w* − B₀ᵀv₀ is the LP residual. They were checked by Monte Carlo in that model (§2.6); they are **untested in deep networks**, which is the purpose of this project.

**2.1 Lemma 0 (exact).** With the head fixed at v₀, a backbone perturbation B₀ + σE (iid Gaussian E) gives

  f(x) = β₀ᵀx + τgᵀx,  with g ~ N(0, I_d) and τ = σ‖v₀‖.

Backbone search with a fixed head is a random linear correction on the input.

**2.2 Prop. 1 (best-of-N gain).** Define the task effective dimension

  m_eff = tr(Σ)·δᵀΣδ / ‖Σδ‖²  (≥ the stable rank of Σ).

At the optimal radius, the best-of-N relative ID gain is

  G/R₀ ≈ a_N²/m_eff ≈ 2 ln N / m_eff,

valid when this is ≪ 1. **Prop. 1b:** averaging the top K gives ≈ ā²/(m_eff/K + ā²γ), *only if selection ranks on the linear signal*.

**2.3 Prop. 2 (OOD).**

- *Fixed head:* the OOD error on S⊥ changes only by variance ≈ τ²·tr(Σ_O,⊥⊥)/K. There is no systematic change.
- *Refit head:* refitting per perturbation creates a selection-coupled bias on S⊥ that does not shrink with K. Simulation shows the bias grows faster than σ².

**2.4 Prop. 3 (decomposition).** Write Δz_i(x) = p_i + r_i(x), where p_i is the class-prior part (mean over inputs, at most C−1 dimensions, equivalent to recalibration) and r_i(x) is the input-dependent part. Weight perturbation can beat recalibration only through r. The gain from r is governed by m_eff^c, the effective dimension of the centered induced logit perturbations, which is expected to be large for SSL features. This would explain why vision PSV ≈ recalibration.

**2.5 Prop. 4 (selection reliability).** Let σ_s be the signal sd and σ_n = √(v/m_sel) the noise sd of candidate scores, and set λ² = σ_s²/(σ_s² + σ_n²). Then:

- observed lift ≈ a_N√(σ_s² + σ_n²);
- held-out gain ≈ a_N σ_s λ − (quadratic cost);
- the held-out/observed ratio ≈ λ².

**2.6 Linear-model Monte Carlo (already done).**

- Prop. 1: sim/pred 0.87–1.37 where pred < 0.3, across m_eff from 10 to 7,100.
- Prop. 2: fixed-head variance matches within ~5%; refit at K=50 has 7–11× the fixed-head OOD excess.
- Prop. 4 holds, including the sign change of the held-out gain.
- **Plain top-K selection is dominated by perturbation-norm noise at large K.** Antithetic (±) scoring removes it, giving 1.8–3.7× larger gains at a matched budget for K ≥ 50.

## 3. Research question and paper claims

**Question.** In PSV adaptation of a pretrained SSL vision backbone with a linear head, which part of a weight perturbation's effect cannot be reproduced by an input-independent logit shift? When does selection find it, and what does it do OOD compared with refitting the head?

**Claims if the gates pass:**

1. Mechanism: the prior/input-dependent decomposition and m_eff^c.
2. Fixed head versus refit head OOD.
3. Selection reliability λ².
4. Methods: recalibration-composed selection and antithetic scoring.

**Fallback if the decisive gate fails:** a mechanism-plus-audit paper showing that SSL vision backbones have a large m_eff^c and no exploitable input-dependent gain at practical N.

## 4. Fixed definitions

| Symbol | Definition |
|---|---|
| θ₀ | Pretrained backbone weights (fp32 master copy, frozen). |
| W, c | Linear head and bias, fit by LP on `train` (Stage 1). Never changed in fixed-head arms. |
| ε_i | Perturbation for candidate i, generated from (master_seed, i, tensor_name) by a dedicated `torch.Generator`. Never stored. |
| θ_i | θ₀ + σ·S⊙ε_i, where S is the geometry scaling (§6.3). |
| Δz_i(x) | z(x; θ_i) − z(x; θ₀). |
| p_i | mean_x Δz_i(x) over `sel` (prior part). |
| r_i(x) | Δz_i(x) − p_i (input-dependent part). |
| b*(z) | log π_true − log π_pred: class frequencies on `sel` from labels and from argmax of z; add 1e-6 inside the logs. |
| Flip rate | Fraction of `sel` examples whose argmax under θ_i differs from θ₀. The radius unit (§6.4). |
| N, K | Population size; number of selected members. |
| m_sel | Selection-set size (smallest group size for worst-group rewards). |

**m_eff^c estimator (implement exactly).** Let A ∈ ℝ^{N×(n·C)}, with row A_i = vec(r_i(x₁), …, r_i(x_n))/σ. Let g = vec(∂L/∂z) at θ₀ on `sel` (cross-entropy gradient with respect to the logits), centered over examples per logit coordinate. Then

  **m_eff^c = ‖A‖_F² · ‖Ag‖² / ‖Aᵀ(Ag)‖².**

- The uncentered m_eff uses Δz and the uncentered g.
- Also report the prior-energy fraction n·Σ_i‖p_i‖² / Σ_i‖Δz_i‖_F².
- Use N ≥ 256, and report the median over 5 bootstrap resamples of the candidates.

## 5. Pre-registered hypotheses (frozen at the end of Phase 1)

CI = 95% paired bootstrap over test examples (2,000 resamples, stratified by group or region), plus per-seed values over ≥ 3 population seeds.

- **H1 — Recalibration dominates plain PSV (replication).** B1 and B2 ≥ B3 on the worst-group/region test metric.
  - *Pass:* B1 − B3 ≥ 0 (CI overlapping or above 0) in ≥ 3/4 pilot cells.
- **H2 — Beyond-recalibration signal (decisive).** M2 (best geometry by `val`) − B1 > 0 on the primary test metric.
  - *Pass:* CI excludes 0 in ≥ 2 pilot cells **and** the held-out gain exceeds the Prop. 4 null prediction (§7.3).
- **H3 — Fixed versus refit OOD.** At matched σ, the fixed-head OOD-minus-LP gap shrinks with K ∈ {1, 5, 10, 25, 50}, while the refit head plateaus.
  - *Pass:* fixed gap at K=50 ≤ refit gap at K=50 in ≥ 3/4 cells.
  - Secondary: refit ID ≥ fixed ID.
- **H4 — Antithetic selection.** At matched forward evaluations, antithetic scoring ≥ plain iid selection for K ≥ 10.
  - *Pass:* improvement > 0 with CI excluding 0 in ≥ 2 cells, and no cell significantly worse.
- **H5 — m_eff^c predicts the gain.**
  - (a) Spearman ρ ≥ 0.5 between the beyond-recalibration `sel`-loss reduction and a_N²/m_eff^c across all cells.
  - (b) Where H2 passes, the gain increases linearly in ln N over N ∈ {64, 256, 1024} (slope CI > 0).
- **H6 — Scale.** m_eff^c decreases monotonically along DINOv2 S → B → L → g on ≥ 2 tasks (Phase 3).
- **H7 — Selection reliability.** The held-out/observed lift ratio tracks the predicted λ² across m_sel ∈ {50, 200, 1000, all}.
  - *Pass:* rank correlation ≥ 0.6, and the CE reward generalizes better than the 0-1 reward at small m_sel.

## 6. Methods

### 6.1 Stage 1 — linear probe

- Features: CLS token after the final norm. If the model card prescribes a probe input (e.g., DINOv2 CLS + mean patch), use it and record it.
- Multinomial logistic regression on fp32 features (L-BFGS or full-batch GPU), with L2 strength swept over 10 log-spaced values in [1e-6, 1], chosen on `val`.
- Record ‖W‖_F.

### 6.2 Arms

| ID | Arm | Head | Perturbation | Selection score | Aggregation |
|---|---|---|---|---|---|
| B0 | LP | fixed | none | — | single |
| B1 | LP + recalibration | fixed + b* | none | — | single |
| B2 | Logit PSV | fixed | Gaussian bias on logits only (σ_logit calibrated by flip rate) | reward on `sel` | vote / logit-avg |
| B3 | Refit-head full-weight PSV | refit per candidate on `train` features of θ_i | full-weight, Giso | reward on `sel` | vote |
| M1 | Fixed-head PSV | fixed | geometry (§6.3) | reward on `sel` | vote / logit-avg |
| M2 | Recalibration-composed PSV | fixed + per-candidate b*_i | geometry | reward on `sel` after applying b*_i; test uses each member's b*_i | vote / logit-avg |
| M3 | M2 + antithetic | fixed + b*_i | pairs ±ε_i | rank pairs by \|R(+) − R(−)\| on the recalibrated score, keep the better sign | vote / logit-avg |
| R1 | Pass-matched ensemble | K LP heads on bootstrap resamples of `train` (+ b*) | none | — | vote |
| R2 | Base-model sampling | fixed | K stochastic forwards (test-time augmentation) | none | vote |

- **B3:** refit on a stratified `train` subset of ≤ 5,000 examples, and report B0 refit on the same subset.
- **Phase 4 references only:** FT, LP-FT, LoRA (r = 8, attention q/v), WiSE-FT. Compute-matched, standard recipes.

### 6.3 Perturbation geometries

| ID | Definition |
|---|---|
| Giso | S = 1 for all floating-point weight tensors (RandOpt default). |
| Grel | S_t = RMS(θ₀,t) per tensor. |
| Gmn | Linear weights scaled so that E‖S⊙ε‖_op ∝ ‖θ₀,t‖_op (power iteration, 20 steps); embeddings use the max-row ℓ₂; 1-D params use ℓ∞; equal mass per block. A simplified Modular-Norm RandOpt. |
| Glast | Grel restricted to the last transformer block plus the final norm. Cache the block's inputs once per split. |
| Gfirst | Grel restricted to the patch embedding plus the first block. |

### 6.4 Radius protocol

- Calibrate σ per (model, geometry) to target median flip rates on `sel` of {0.5%, 1%, 2%, 5%, 10%}: bisect on 16 probe candidates (seeds disjoint from populations) to within ±20%.
- Record σ and τ = σ‖W‖.
- Also run a mixed population with σ drawn uniformly from the five values.
- Choose the reported radius on `val` only.

### 6.5 Selection rewards

- **Primary:** the task metric on `sel` (worst-group / worst-region / top-1).
- **Secondary:** mean CE on `sel`.
- Ties are broken by CE.

### 6.6 Aggregation

Report both plurality vote (ties → highest mean logit) and logit averaging. M2 and M3 members use their own b*_i.

## 7. Diagnostics (every PSV run)

1. **Decomposition.** Prior-energy fraction; m_eff and m_eff^c (§4).
2. **Linearization validity.** For 64 candidates per radius, compute the linearized Δz with `torch.func.jvp` and report argmax agreement with the exact Δz on `sel`.
3. **Selection-noise null.**
   - σ_n² = (per-example reward variance across candidates) / m_sel.
   - σ_s² from split-half reliability over two disjoint halves of `sel` (Spearman–Brown corrected).
   - λ² = σ_s²/(σ_s² + σ_n²).
   - Report the observed lift, the held-out (`val`) lift, their ratio, and λ².
4. **Split-half statistics** on the top-M (M = 100) perturbations, sketched by random projection to 4,096 dimensions regenerated from seeds. Primary: *subspace excess*, the overlap of the top-r principal subspaces of the two halves minus the random baseline r/dim, over 20 random splits, with a 95% lower bound. Secondary: *mean consensus*, the cosine between the two halves' reward-weighted means.
5. **Feature drift.** For the selected ensemble: the mean cosine distance of CLS features (member vs θ₀) on ID and OOD test inputs, plus linear CKA.

## 8. Models and data

### 8.1 Backbones

Verify each identifier and license, and record checkpoint hashes.

| Role | Pilot | Phase 3 |
|---|---|---|
| Self-distillation | DINOv2 ViT-B/14 (`facebook/dinov2-base`) | DINOv2 S/B/L/g (`facebook/dinov2-{small,base,large,giant}`) |
| Masked reconstruction | MAE ViT-B/16 (`facebook/vit-mae-base` or timm `vit_base_patch16_224.mae`) | MAE ViT-L/16, ViT-H/14 |
| Contrastive | — | CLIP ViT-B/16 image tower (open_clip) |
| Optional | — | I-JEPA ViT-H/14 (`facebook/ijepa_vith14_1k`); DINOv3 ViT-7B (verify ID and gated access) |

### 8.2 Tasks

Verify split sizes with the official loaders and record them.

| Task | Loader | ID test | OOD test | Primary metric |
|---|---|---|---|---|
| Waterbirds | WILDS `waterbirds` | average accuracy | worst-group (4 groups) | worst-group accuracy |
| FMoW | WILDS `fmow` | `id_test` | `test`, worst-region | worst-region accuracy |
| ImageNet → shifts (Phase 3) | ImageNet-1k val | ImageNet-V2, -R, -Sketch, -A (class subsets where needed) | — | top-1 / mean OOD top-1 |
| Camelyon17 (Phase 3, optional) | WILDS `camelyon17` | `id_val` | `test` | accuracy |

### 8.3 Splits

Seed 0; saved as index files; identical for all arms.

- `train`: official train minus `sel`. Used only for LP fitting and B3 refits.
- `val`: official ID val. Used for the LP L2 strength, the radius choice and reporting choices.
- `sel`: a stratified held-out subset of official train (by group for Waterbirds; by region × class where possible for FMoW). Default 1,000 (Waterbirds) / 5,000 (FMoW). The H7 sweep uses nested subsets {50, 200, 1000, all}.
- `test`: touched only to report frozen configurations.
- Also replicate the prior-work setting with B2/B3 selecting on official val, and report it separately.

**Pilot cells:** {DINOv2-B, MAE-B} × {Waterbirds, FMoW}.

## 9. Engineering requirements

1. **Deterministic noise.** A fresh `torch.Generator` per (master_seed, i, tensor), seeded by a stable hash. Test: regeneration is bitwise identical.
2. **Apply/restore.** Write θ₀ + σS⊙ε from the fp32 master into the working weights (no add-then-subtract). Test: after restore, weights are bitwise equal to θ₀.
3. **Precision gate (blocking).** On 64 candidates at the 0.5% flip radius, compare Δz from fp32 (TF32 off) with the intended fast path (e.g., bf16 autocast).
   - *Pass:* mean cosine ≥ 0.95.
   - Otherwise run all PSV forwards in fp32.
4. **Two-pass evaluation.**
   - Pass 1 scores all N candidates on `sel` and `val`, storing their `sel` logits (fp16) and rewards.
   - Pass 2 computes test logits for the union of the top-50 members under every pre-registered selection rule, plus the base model. Store them so every K ≤ 50 and every rule can be evaluated offline.
5. **Throughput first.** Measure images/s per (model, geometry, dtype), then build a cost table: GPU-hours ≈ N × (n_sel + n_val) / throughput, plus the test pass.
6. **Reproducibility.**
   - One YAML config per run, hashed; git commit recorded; outputs in Parquet/NPZ keyed by config hash.
   - Never run from uncommitted code.
   - Record the GPU model, driver, CUDA, PyTorch and library versions.
7. **Linear-model unit test.** Implement the two-layer linear model of §2 (isotropic Σ, m ∈ {100, 1000}, N = 1000) in numpy or torch. The §4 m_eff^c estimator, applied to exact linear logit changes, must recover the analytic m_eff (Prop. 1) within 10% for N ≥ 512. Also reproduce Prop. 1's best-of-N gain within the stated ratio range (0.87–1.37 for pred < 0.3).
8. **Tests and figures.** Unit tests for b*, the vote and tie rule, the worst-group metric, split stratification, and the m_eff^c estimator. Generate all figures from scripts.

## 10. Phases and gates

### Phase 0 — Infrastructure

Repo scaffold, loaders, split files, LP pipeline, perturbation engine, two-pass evaluator, diagnostics, unit tests, throughput table, precision gate.

**G0 — Infrastructure.**

- *Pass:* all tests pass and the precision gate passes (or fp32 is adopted).
- *Pass:* LP results are sane. Within 2 points of an independent sklearn `LogisticRegression` on the same features; if a published LP number exists for the same backbone/task, cite it and compare.
- *Pass:* the projected Phase 0–2 cost is within the cap (§12).
- *Fail:* fix before any experiment.

### Phase 1 — Replication and calibration (pilot cells)

- B0–B3 (Giso) with N = 512, K ∈ {1, 5, 10, 25, 50}, 3 seeds.
- Radius calibration for all geometries; linearization validity.
- Then write "PRE-REGISTRATION FROZEN <date> <commit>" in `RESULTS.md`. §5 and §6.5 are locked from that point.

**G1 — Replication and linearity.**

- *Pass:* the H1 criterion is met, and linearization argmax agreement is ≥ 85% at the 0.5% and 1% flip radii.
- *H1 reversed* (B3 clearly beats B1): **stop and report to the researcher.**
- *Linearity fails:* restrict the H5 analyses to radii that pass, and record this.

### Phase 2 — Decisive pilot (pilot cells)

- M1–M3 for {Giso, Grel, Glast, Gfirst} (Gmn if time allows).
- N = 1,024 (M3: 512 pairs), 3 seeds; R1, R2.
- H7 m_sel sweep (Waterbirds, DINOv2-B, M2/Grel); H5(b) ln-N sweep on the best cell; all diagnostics.

**G2 — Signal existence. Evaluate H2, then H3, H4, H7.**

- **Branch A (H2 passes):** proceed to Phase 3 with the best geometry and rule (chosen by `val`).
- **Branch B (H2 fails everywhere; H3/H5/H7 informative):** pivot to the mechanism-plus-audit paper. **Stop and confirm with the researcher before Phase 3.**
- **Branch C (H2 fails; H3, H5, H7 fail or are uninformative):** stop. Write up the negative result.

### Phase 3 — Breadth and scale

- DINOv2 S/B/L/g, MAE-B/L, CLIP-B (optional I-JEPA, DINOv3) × {Waterbirds, FMoW, ImageNet→shifts}.
- Arms: B1, B2, B3 (≤ 2 models), M2/M3 with the winning geometry, R1. N = 1,024, 3 seeds.

**G3 — Generality.**

- *Pass:* H5(a) holds, and H6 or H3 holds in ≥ 70% of cells.
- Otherwise report which predictions failed and **stop for a researcher decision**.

### Phase 4 — Gradient references and paper figures (requires the researcher's approval)

FT, LP-FT, LoRA, WiSE-FT on the Phase 3 cells; feature drift for all arms; final tables and figures.

## 11. Outcome-to-paper map

| Outcome | Framing | Evidence |
|---|---|---|
| G2-A + G3 | Beyond recalibration: when random weight search adapts vision features (method + mechanism + OOD theory) | H2, H4, H5, H3 |
| G2-B + G3 | Why neural thickets in vision are recalibration: an effective-dimension account (theory + diagnostic + cross-objective audit) | H1, H5, H6, H3, H7 |
| G2-C | Negative note | — |

## 12. Compute caps

- Single run (arm × cell × seed): ≤ 12 GPU-hours without asking.
- Phases 0–2 total: ≤ 150 GPU-hours.
- Phase 3: project the cost at G2 and get approval.
- Phase 4: requires approval.
- Prefer Glast with activation caching for sweeps; use full-weight geometries only where a hypothesis needs them.

## 13. Statistics and reporting

- ≥ 3 population seeds per PSV arm, with per-seed values shown.
- Paired, stratified bootstrap; worst-group metrics are recomputed inside each resample.
- Report every pre-registered arm in every cell. No cherry-picked seeds.
- H2 uses only the pre-registered best-by-`val` geometry; other geometries are labelled exploratory.
- Every reported number carries its config hash.

## 14. Records kept in this repo

- **`RESULTS.md`**: a running, dated log. For each gate: what ran, the commit and config hashes, results tables with CIs, the gate decision and branch, anomalies, and any amendment.
- **`SPEC.md`**: this file, unchanged except for dated amendments appended at the end.
- **`LITERATURE.md`**: any new relevant paper found during the project, with its arXiv ID and a one-line relevance note. Before Phase 3 and before writing, search arXiv for "neural thickets", "RandOpt", "perturb select vote" and "antithetic RandOpt", and log what you find.

## 15. Risks and mitigations

| Risk | Mitigation |
|---|---|
| bf16 swallows perturbations, creating fake nulls | Precision gate (§9.3) |
| Selection overfits small worst-group sets | `val` held-out lift, λ², CE reward, H7 |
| Gains are ensemble variance, not adaptation | R1/R2; logit-average vs vote; K sweep |
| B3 refit is too expensive | `train` subset ≤ 5k; B3 on ≤ 2 models in Phase 3 |
| Radius not comparable across models | Flip-rate calibration; report τ |
| m_eff^c estimator is noisy | N ≥ 256, bootstrap median, linear-model test |
| DINOv2 differs from Dufour's DINOv3 numbers | H1 is a direction test, not a number match |
| New 2026 preprints erode novelty | arXiv checks before Phase 3 and before writing (§14) |

---

## Amendments (dated; appended only)

### A1 — 2026-12-05 — §9.7 unit-test acceptance for the m_eff^c estimator (finite-N bias). Phase 0, before pre-registration freeze.
- **Finding (WP2, tests/test_linmodel.py, measured before this amendment was written):** the §4 estimator, implemented exactly, applied to exact linear-model logit changes with N=1000 candidates gives m̂/m_analytic = 0.915 (m=100) and 0.496 (m=1000). Controls: with an exactly isotropic candidate frame the ratio is 1.000; with N=20,000, m=1000 it is 0.948. The 5-resample candidate-bootstrap median is lower still (0.882 / 0.330) because resampling with replacement duplicates candidates (≈0.632·N unique).
- **Diagnosis:** m̂ is a g-weighted participation ratio of the N-candidate Gram spectrum, so E[m̂] ≈ m/(1+m/N) (predicted 0.909 / 0.500; measured 0.915 / 0.496). A 10% recovery of the analytic m_eff therefore requires N ≳ 9·m; the §9.7 requirement as written (m=1000 at N=1000) cannot be met by any correct implementation of §4. It is a property of the estimator, not an implementation bug.
- **Amendment:** (i) §4 estimator remains the primary, pre-registered m_eff^c (used for H5/H6; those are rank tests at fixed N per cell, unaffected by a monotone correction). (ii) Additionally report the finite-N-corrected value m̃ = 1/(1/m̂ − 1/N) (valid only where m̂ < N; flag otherwise as "saturated: lower bound ≈N"), and report all m_eff^c values as lower bounds when m̂ ≳ N/2. (iii) The §9.7 test is replaced by: (a) raw m̂ within 10% of the closed form m/(1+m/N) for m∈{100,1000}, N∈{512,1000}; (b) m̃ within 10% of the analytic m for the same settings; (c) raw m̂ within 10% of analytic for m=100 at N=1000. The Prop. 1 best-of-N check (ratio 0.87–1.37 where pred<0.3) is unchanged and passed (1.00 / 0.98). (iv) The bootstrap is for uncertainty only; point estimates use all N candidates.
- **Not changed:** every hypothesis, gate, metric and selection reward. Consequence for interpretation: for SSL backbones where m_eff^c is expected ≳ N, the estimator can only certify a lower bound near N; claims about "large m_eff^c" must be stated as such.

### A2 — 2026-12-06 — §12 compute caps raised by the researcher (user instruction in session: "you can run, raise the caps").
- No number was given; PI sets: single run (arm × cell × seed) ≤ 24 GPU-h without asking (was 12); Phases 0–2 total ≤ 400 GPU-h (was 150). GPUs are shared (other users' jobs on all 8), so wall-clock, not GPU-h, is the practical limit.
- Unchanged: G0 must pass before any Phase 1 run; "stop and wait" points (G1 H1-reversed, G2 branches B/C, G3, Phase 3 cost approval, Phase 4) still apply; a run projected above the new caps still stops for approval.
- Reason: researcher wants enough compute to judge whether the research is worthwhile. No hypothesis, gate, metric or reward changed.

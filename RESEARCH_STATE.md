# Research state (compact)

## Goal / phase
- Goal: does PSV/RandOpt on SSL vision backbones (DINOv2-B, MAE-B; Waterbirds, FMoW) do anything class-prior recalibration cannot? (SPEC.md v1.1 + A1/A2)
- Phase: 0 (infrastructure) — G0 decision pending; no Phase 1 run yet.

## Current question / hypothesis
- Question: is the machinery correct and within compute caps?
- Pre-registered hypotheses H1–H7 are frozen only at end of Phase 1 (not yet).

## Key evidence
- RESULTS.md 2026-12-11 status snapshot; experiments/reports/p0_{lp,throughput,cost,precision_mae}.md; 161 tests pass at 324785f.
- Open: MAE-B × Waterbirds degenerate probe; FMoW + MAE-B Giso need fp32; Phase 2 needs staging within A2 caps.

## Next
- Write G0 decision; Phase 1 on Waterbirds × DINOv2-B (B-arms, then calibration + linearization check), then freeze.

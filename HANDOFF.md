# Handoff
## Resume task
- Finish G0: decide gate in RESULTS.md (precision outcome per cell, staged compute plan), then launch Phase 1 B-arms on Waterbirds × DINOv2-B via scripts/run_b3.py / run_calibration.py (commit before each run, one hashed config per run).
## Read first
- SPEC.md (+A1,A2), RESULTS.md (last entry), DECISIONS.md, experiments/specs/P0_infrastructure.md, AGENT_ROUTING.md.
## Blockers / notes
- OpenCode workers only (opencode-go/*); GPUs shared with another user (policy in DECISIONS.md). HF token only at /data/hadar/radnopt-ssl/hf/token (rotate at project end).
## Escalation
- Stop and ask user if any run is projected over A2 caps, before Phase 4, or on any spec "stop".

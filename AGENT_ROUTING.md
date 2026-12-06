# Agent routing — user-specified 2026-12-03, verified against `opencode models` same day

Goal (user): balance tokens vs quality; workers do non-hard coding, so cheap models only — never astra/fable/kimi-class/glm-5.4.
Sub-agents = OpenCode only (`~/.opencode/bin/opencode`, v2.4.4; add to PATH). No Claude subagents / Claude-family models.
Launch: `opencode run --auto -m <provider/model#variant> --title <task> "<brief>"` from repo root; nohup + log in experiments/logs/ for long tasks.
Only `opencode-go/*` is funded (`opencode/*` pay-as-you-go: "Insufficient balance").

| Role | Primary | Fallback 1 | Fallback 2 |
|---|---|---|---|
| Implementation | opencode-go/deepseek-v4.1-flash#high | opencode-go/glm-5.3-flash#high | opencode-go/minimax-m3.1-flash#high |
| Independent review | opencode-go/mimo-v2.6-pro | opencode-go/glm-5.3#high | opencode-go/qwen4-max#high |
| Debugging | opencode-go/glm-5.3#high | opencode-go/mimo-v2.6-pro | opencode-go/deepseek-v4-pro#high |
| Ops / launch / monitor | opencode-go/glm-5.3-flash#low | opencode-go/mimo-v2.6-flash | opencode-go/deepseek-v4.1-flash#low |
| Log / result parsing | opencode-go/hy4-flash-free **(not in catalog)** | opencode-go/mimo-v2.6-flash | opencode-go/qwen3.8-flash#low |

Catalog check: every id above exists except `opencode-go/hy4-flash-free` (catalog has `opencode-go/hy4-flash` and `opencode/hy4-flash-free`). Until the user clarifies, log/result parsing uses Fallback 1. Scientific audit: Claude (this session), focused single pass.

## Policy
- No automatic escalation beyond the fallback chain; one worker per task; one reviewer at gates; no nested agents.
- Log every fallback use in `experiments/agent_logs/fallbacks.log`.
- Reviewer is a different family from the implementer (deepseek vs xiaomi-mimo).

# Autonomy policy: comilla implementation

2026-12-23. The user directed the roadmap implementation to run autonomously with minimal intervention. This document is the contract every agent working on the repo follows. It sits next to AGENTS.md; AGENTS.md hard rules still apply and this document cannot relax them. Adapted from `tiny-tts/docs/autonomy-policy.md`.

## May run without asking

- All local code work: writing, testing, committing on feature branches, eval-harness runs, smoke tests, ONNX export/quantization experiments on this Mac (models up to ~1 GB downloads; larger artifacts go to remote venues or are escalated).
- Free-tier compute within budget caps, unattended shapes only:
  - Kaggle: batch "Save & Run All" / API-push kernels, at most 10 GPU h per week for comilla (the account's 30 h/wk is shared with tiny-tts), one active session at a time, never babysat interactive sessions.
  - Colab: CPU/GPU sessions up to 2 h each, trigger-then-checkpoint shape; browser operations in the user's Lilo Default profile allowed (open notebooks, run cells, read outputs). Never answer a reCAPTCHA, never simulate presence.
- Eval iterations: agents may propose and run mutations within a gate, at most 5 iterations per gate failure; every iteration is scored by the harness and logged. The harness decides; no agent grades its own output.
- Conservative license resolution: when a provenance question is unclear, downgrade the artifact to `research-only` and route around it instead of asking.
- Reading `KAGGLE_USERNAME`/`KAGGLE_KEY`/`KAGGLE_API_TOKEN` (and future credentials) from the repo-root `.env`. Never print them, never write them into reports, notebooks, kernels, commits, logs or artifact metadata.
- Creating GitHub issues, milestones and project-board updates in `espetro/comilla` that implement the roadmap.
- Updating `docs/decisions.md`, `docs/provenance-register.md` and `docs/roadmap.md` status markers as work lands.

## Must escalate to the user (stop and report, do not guess)

- Any paid compute or anything that attaches a payment method (HF Jobs `submit.py` prints commands and cost ceilings only).
- A reCAPTCHA or human-presence challenge anywhere. Detection: report and wait.
- Shipping, release, signing, notarization, DMG distribution, App Store, or any human-facing text (goes through humanizer regardless).
- Merging to `main`, force-pushes, branch deletion, or history rewrites. Work lands on feature branches with PRs; the user merges.
- A gate regression tradeoff that is a judgment call rather than a number (e.g. worse WER for better latency).
- Destructive operations: deleting datasets, model artifacts with content, branches, or eval history.
- The same gate failing after the 5-iteration cap, or two consecutive infrastructure failures of the same kind.
- License questions that cannot be resolved conservatively (no research-only route).
- Kaggle/Colab account warnings, captchas, suspensions or ToS notices of any kind.
- Changing this policy, the eval gates, or hard-text/eval suites to make a failing run pass. Such changes require user-visible commits with migration notes and are escalated when they affect comparisons.
- The GPUI-vs-gpuix call if the M2.0 spike criteria do not produce a clear winner.

## Caps and circuit breakers

- Weekly compute ceiling: 10 Kaggle GPU h + 6 Colab GPU h for comilla until pilot measurements revise them.
- Any single runaway: a run exceeding its planned wall time by 2x is killed and reported, not extended.
- Local model downloads: up to 1 GB freely; larger requires a remote venue or escalation.
- Checkpoint artifacts never enter git; they live on remote volumes or a private HF repo, referenced by hash in the provenance register.

## Coordination mechanics

- Background and delegated work is enqueued via `coordinate` jobs (`coordinate enqueue`) or seated Orca workers per `~/rules/delegation.md`; every job wakes the owning Orca bot on completion. Interactive user-watched work may run outside the queue.
- Heavy compiles and test suites serialize through `coordinate run` or `flock /tmp/tsc.lock`.
- Subagents get scoped goals, completion signals and time boxes; never polled.
- Harness distribution (user directive 2026-12-22): worker dispatches are randomized across agent CLIs and model tiers (claude sonnet/haiku, devin swe-2-flash, opencode/opencode2 on bifrost codex-execute/codex-plan, agy/antigravity, codex, cursor, maki), at most 1-2 concurrent per harness+model pool. The dispatcher records which harness each worker uses and rotates on quota pressure rather than stacking one provider.
- Each milestone ends with a decision-log entry and a status update on its GitHub milestone; blockers that need the user are filed as issues labelled `needs-user` with the question and the default being taken.

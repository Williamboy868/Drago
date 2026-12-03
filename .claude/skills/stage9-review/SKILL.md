---
name: stage9-review
description: Stage 9 workflow - live citation verification then parallel blind audits (methodology/baseline fairness, statistics/macro fidelity, trajectory integrity) with zero author context. Use only when Stage 8 is complete.
---

# /stage9-review (Claude Code translation of stage9_verify_and_review.py)

Preconditions: `paper/manuscript/main.pdf` (or `main.tex`) exists, `eval_vault/results_canonical.json`
exists, Stage 7 gate PASS. Otherwise stop and report.

## Step 1: Live bibliographic verification (sequential)
Dispatch `blind-peer-reviewer` with ONLY this prompt:
> Verify 100% of entries in literature/raw_refs.bib with scripts/lab/verify_citations.py, writing
> literature/verified_refs.bib. Return JSON {"total": int, "verified": int, "failed_keys": [str]}.

If `failed_keys` is non-empty → STOP. Stage 9 BLOCKED; route the keys to `literature-surveyor`.

## Step 2: Parallel blind audits (one message, three Agent calls)
Same prompt skeleton for each track, with no author transcript, no drafts history, no ledger:
> Execute blind audit track '<TRACK>' against paper/manuscript/ (main.pdf or main.tex),
> paper/metrics.tex, eval_vault/results_canonical.json and state/verification_state.yaml.
> Enforce the No-Patchwork Veto. Write audits/reviews/review_round_<N>_<TRACK>.json and return
> JSON {"track": str, "verdict": "PASS|MINOR_REVISION|BACKTRACK_TO_EXPERIMENTS|REJECT", "blockers": [str]}.

| Track | subagent_type |
|---|---|
| methodology_and_baseline_fairness | blind-peer-reviewer |
| statistical_rliable_and_macro_fidelity | blind-peer-reviewer |
| hackbench_trajectory_integrity | adversarial-auditor |

## Step 3: Route
- All PASS → sign `stage_9_citations_100pct_live` and `stage_9_cross_model_review` via `sign_gate.py`.
- Any MINOR_REVISION only → back to Stage 8 (max 2 passes, tracked in progress ledger).
- Any BACKTRACK_TO_EXPERIMENTS → Stage 5. REJECT → research-director decides Stage 2 vs. kill (Arc D).
Log each verdict line: `[track] -> verdict | blockers: n`.

Stronger independence (recommended for `benchmark` integrity mode): run the same blind prompt
through a non-Claude model family as well and file it as an extra track. No bridge script exists yet;
systems-infra-engineer can add one when an external API key is available.

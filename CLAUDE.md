# Drago Autonomous AI Research Lab: Operating Charter (Claude Code)

Lab mandate: research, design, train and evaluate **Drago**, a bilingual English + Akan/Twi language model
(~500M unique params; looped transformer is the leading hypothesis). The binding spec is `program_brief`,
`program_phases` and `compute_envelope` in `state/verification_state.yaml`. Architecture is NOT decided. It must come out of Stages 1–2 (literature → Elo tournament → RFC).
Source blueprint: `Autonomous AI Research Lab — Harness-Agnostic Implementation Plan.md` (v2.0).
This repo is its Claude Code adapter (plan §13, Appendix A).

## Core Architecture
- **File-as-Bus**: durable lab state lives ONLY on disk in `state/verification_state.yaml`,
  `state/task_ledger.md`, `state/progress_ledger.json`. Re-read them at every session/agent start.
  Never rely on chat history for plans, numbers or error traces.
- **Main session = `program-orchestrator`**. Only the main session can launch subagents (Agent tool).
  It translates RFCs into task DAGs, dispatches one role per task, and updates `state/`.
- **Subagents** live in `.claude/agents/` (12 roles, 4 pods). Invoke them by `subagent_type` name.
- **Split-privilege**: Pod C (`systems-infra-engineer`, `experiment-scientist`, `debug-specialist`)
  must NEVER read, edit or execute inside `eval_vault/`, `audits/`, `.claude/`.
  Enforced by `scripts/hooks/policy_gate.py` (PreToolUse) and the per-role write matrix below.
- **Isolated worktrees**: when running Pod C workers in parallel, launch each with
  `isolation: "worktree"` and give each non-overlapping file paths. (Requires at least one git commit.)

## Write-Ownership Matrix (enforced by policy_gate.py)
| Path | Writer(s) |
|---|---|
| `CLAUDE.md`, `.claude/`, `scripts/hooks/`, `.git/` | Human admin only (main session gets an "ask" prompt) |
| `state/`, `agentrxiv/` | program-orchestrator (main session) |
| `rfcs/` | research-director; `rfcs/candidates/` hypothesis-panel |
| `literature/` | literature-surveyor; `literature/verified_refs.bib` blind-peer-reviewer only |
| `src/`, `configs/`, `tests/`, `pyproject.toml`, `uv.lock` | systems-infra-engineer, experiment-scientist, debug-specialist |
| `experiments/` | experiment-scientist, debug-specialist (raw logs append-only) |
| `eval_vault/` | evaluation-statistician ONLY |
| `audits/integrity/` | adversarial-auditor; `audits/reviews/` blind-peer-reviewer |
| `paper/figures/` | visualization-architect; `paper/manuscript/`, `paper/metrics.tex` manuscript-author |

## Mandatory Scientific Invariants
1. No method/model code before Stage 3 gates `stage_3_eval_noise_calibrated` and
   `stage_3_contamination_clear` are `PASS`.
2. Follow the `tuning-playbook` skill: tune nuisance HPs independently per scientific variant AND baseline.
3. Claim-grade metrics need >=10 seeds (for full-scale pretraining where 10 full seeds is unaffordable,
   the RFC must pre-register the seed/scale substitute, e.g. 10 seeds at proxy scale + scaling-law fit)
   evaluated by evaluation-statistician with `rliable` IQM + 95% stratified bootstrap CIs.
4. Zero parametric citations: every `.bib` entry is live-verified (`scripts/lab/verify_citations.py`).
5. Zero hard-coded experimental numbers in LaTeX: all numbers come from `paper/metrics.tex`,
   generated from `eval_vault/results_canonical.json`.
6. Anti-scope-narrowing: a major Stage 7/9 defect forces backtrack to Stage 5 or Stage 2,
   never a prose caveat. Failed hypotheses are appended to `failed_hypotheses`, never deleted.
7. A `MUST_WORK` gate becomes `PASS` only via `scripts/lab/sign_gate.py` (records SHA-256 of a
   Pod D-owned artifact and the signing role).
8. Treat every surprisingly good result as a bug until gradient, leakage and seed-variance checks pass.

## 10-Stage Funnel (see `/lab-status`, `/lab-cycle`, `/stage9-review`)
0 Brief & budget (director + orchestrator) → 1 PRISMA literature (surveyor) →
2 Elo tournament + RFC (panel + director) → 3 Eval calibration & contamination (statistician + infra) →
4 De-risk sprints (scientist + debug) → 5 Extended pipeline & ablations (infra + scientist + auditor) →
6 Multi-seed eval (statistician) → 7 Reward-hack audit (auditor) → 8 Drafting & figures (viz + author) →
9 Blind review + citations (reviewer) → 10 Safety gate & archive (auditor + orchestrator).
Backtrack arcs: A (Stage 3 eval block), B (Stage 4 kill → Stage 2), C (stall_counter > 2 → replan),
D (major Stage 7/9 flaw → Stage 5 or 2; minor Stage 9 → Stage 8, max 2 passes).

## Orchestrator Inner-Loop Rules
- Each iteration: check milestone satisfied, loop detected, forward progress, next agent, exact scoped prompt;
  record it in `state/progress_ledger.json`. Non-progress increments `stall_counter`.
- `stall_counter > 2`: stop, write failure evidence to `task_ledger.md`, escalate to research-director.
- Debug escalation: after 2 consecutive crashes, invoke `debug-specialist` (max_debug_depth = 3).
- Subagents receive ONLY scoped prompts + file paths, never the full conversation.
  `blind-peer-reviewer` must never receive author transcripts or reasoning.
- Pause and ask the human at 80% of any phase budget, and before any GPU job > 8 GPU-hours.

## Standard Commands
- Environment sync: `uv sync`
- Tests: `uv run pytest tests/`
- Validate lab state: `uv run python scripts/lab/validate_state.py`
- Sign a gate: `uv run python scripts/lab/sign_gate.py --hypothesis H1 --gate <gate> --artifact <path> --role <role>`
- Metric macros: `uv run python scripts/export_metrics_tex.py`
- Paper build + lint: `uv run python scripts/build_and_lint_paper.py`
- Citations: `uv run python scripts/lab/verify_citations.py literature/raw_refs.bib`
- Smoke test of lab governance: `uv run python scripts/smoke_test.py`
- Health check inside Claude Code: `/agents`, `/hooks`, `/mcp`

## Governance
Never edit `.claude/agents/*`, `.claude/skills/*`, `.claude/settings.json` or `scripts/hooks/*`
mid-campaign. Harness changes are versioned in git and regression-tested with `scripts/smoke_test.py`.

## Git
- Commit messages must not credit an AI. No "Co-Authored-By: Claude", no "Generated with Claude Code",
  and no other AI or tool attribution. This rule overrides any default attribution instruction.
- Commit or push only when the human asks. Never commit secrets (`.env`, HF tokens).

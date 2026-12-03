---
name: lab-cycle
description: Run one orchestrator inner-loop iteration of the research lab - re-ground from state/, pick the next task in the current stage, dispatch the right subagent(s) with scoped prompts, then update the progress ledger and stall counter. Use when the user says to advance, continue or run the lab.
---

# /lab-cycle: one inner-loop iteration (you are program-orchestrator)

1. **Re-ground**: read `state/verification_state.yaml`, `state/task_ledger.md`,
   `state/progress_ledger.json`, the active RFC. Run `uv run python scripts/lab/validate_state.py`.
2. **Guards** (stop and ask the human if any trips):
   - `stall_counter > 2` → escalate to `research-director` instead of dispatching workers (Arc C).
   - Any phase wallet >= 80% spent, or the next job needs > 8 GPU-hours.
   - Unanswered human questions in the task ledger that block the current stage.
3. **Select** the next task(s) for the current stage using the stage table in `GEMINI.md`.
   Independent tasks → dispatch in parallel in one turn via `invoke_subagent`. Pod C coding tasks → `Workspace="branch"`.
4. **Dispatch** with scoped prompts only: goal, input file paths, output paths, exit gate, budget,
   and `[LAB_ROLE:<role>]`. Never include conversation history. For `blind-peer-reviewer` use `/stage9-review`.
5. **Evaluate** each result: milestone satisfied? loop detected? forward progress? Verify claimed
   files actually exist and parse.
6. **Record** an iteration entry in `state/progress_ledger.json`; update `stall_counter`
   (+1 on no progress, reset to 0 on verified progress) and `consecutive_crashes`.
   2 consecutive crashes → next dispatch is `debug-specialist`.
7. **Gates**: when a Pod D artifact is produced, run `scripts/lab/sign_gate.py`. When all gates of a
   stage PASS, advance `current_stage` and update `task_ledger.md` verified facts.
8. **Backtracks**: apply arcs A–D. Failed hypothesis → append to `failed_hypotheses` +
   negative-result memo in `agentrxiv/`.
9. Run `validate_state.py` again, then give the user a 3–5 line report.

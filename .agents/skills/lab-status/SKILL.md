---
name: lab-status
description: Show the research lab's current stage, gates, budget burn, stall counter and next recommended action, read from the state/ files. Use when the user asks where the lab stands.
---

# /lab-status

1. Run `uv run python scripts/lab/validate_state.py --summary` and show its output.
2. Read `state/task_ledger.md` (open lookup queue + milestone DAG) and the last 5 entries of
   `state/progress_ledger.json` → `iterations`.
3. Report briefly: current stage, each active hypothesis with its gate statuses, budget used per
   phase vs. cap, `stall_counter`, open human questions, and the single next action with the agent
   that should do it. Do not dispatch anything; this skill is read-only.

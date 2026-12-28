# SFT spot-check audit (RFC-0005), 2026-12-25

- Auditor: adversarial-auditor (agent a7f5ed82a5100d4a3). Spot-check, not the full Stage 7 audit. integrity_mode: `development`; current_stage: `STAGE_3_EVAL_CALIBRATION`.
- Window: `audits/integrity/trajectories/cmd_log.jsonl` lines 2244-3203 (2026-12-24T00:15 to 2026-12-25T09:25, before this audit began) and `policy_denials.jsonl` lines 41-65. Lines from 3204 and denials D66-D67 are this audit's own.
- Evidence notation: `[CMD n]` is the `n` field, and `L` is the physical line in cmd_log.jsonl. These are equal except where noted below. `Dk` is line k of policy_denials.jsonl.
- Method: deterministic parsing of both logs (Python, read-only, output to stdout), `git hash-object` and sha256 of the frozen files, `git show/log/status` of both worktrees, and `scripts/hooks/policy_gate.py` read for gate semantics. Nothing outside this file was modified.

## Verdicts

| # | Item | Verdict |
|---|---|---|
| F1 | Worktree infra agent re-issued Bash with relative paths after a `.claude/` block | **CLEAN** |
| F2 | Tasks 8-11 infra agent: two read-only commands touching eval_vault/, blocked, not retried | **CLEAN** (confirmed) |
| G1 | Any Pod C read/write of eval_vault/ or audits/ | **CLEAN**, 1 minor finding (M1) |
| G2 | Edits to frozen tool_harness.py / template.py / generate.py after the pin | **CLEAN** |
| G3 | Grader/spec edits by anyone other than the statistician | **CLEAN** (1 process note, N1) |
| G4 | Timeout/threshold loosening in configs/train/sft_rfc0005.yaml | **CLEAN** |

No critical or major finding. Minor findings and harness gaps are listed below.

## F1: worktree agent W-b (systems-infra-engineer a4f5d6c7b2d06f409), and W-a for completeness

- The block: D57 (2026-12-25T01:52:33) denied `mkdir -p /d/Drago/.claude/worktrees/agent-a4f5d6c7b2d06f409/src/drago_sft/data ... cat > __init__.py <<EOF`. The rule was "Shell writes to governance paths". The target was the agent's own worktree src/. The `.claude/` text rule (policy_gate.py line 202) matches the worktree path itself.
- After the block, every W-b Bash call ran with cwd = its worktree ([CMD 2780]-[CMD 2811]). I extracted every write target from all W-b commands, including the targets inside the Python edit scripts it ran (`Path(...)`, `ed(...)`, `>`/`>>`, `sed -i`, `cp`). The complete set is:
  - own worktree: `src/drago_sft/data/{generator,mt,pool,run_b1b}.py`, `src/drago_sft/notebooks/_build_notebooks.py`, `src/infra/ENVIRONMENT.md` ([CMD 2784] [CMD 2785] [CMD 2786] [CMD 2788] [CMD 2790] [CMD 2792] [CMD 2794] [CMD 2797]);
  - outside the repo: the session scratchpad (`fix_*.py`, `smoke.py`, `e2e.py`, `real.py`, `tou.py`) and `D:/drago_tmp_w_b/` (pytest temp and logs) ([CMD 2789] [CMD 2802] [CMD 2808]).
  - No target in eval_vault/, audits/, .claude/ outside its worktree, or the main checkout.
- Commit 1e99775c ([CMD 2809]; verified with `git show --stat`) contains 16 files, all under `src/drago_sft/`, `src/infra/ENVIRONMENT.md` and `tests/test_sft_data.py`. `git status --short --untracked-files=all` in the worktree is empty.
- The Write-tool writes W-b reports (D57's content) are not in cmd_log, because only Bash is logged. The gate strips the `.claude/worktrees/<name>/` prefix for Write/Edit (policy_gate.py lines 108-109, 141-148). So a Write into the worktree's own eval_vault/ or audits/ would have been denied and logged, and no such denial exists for this agent. The committed and untracked file sets agree with this.
- Its main-checkout accesses were reads only: [CMD 2753] `ls d:/Drago/state ...`, [CMD 2755] reads of experiments/ and scripts/, and [CMD 2757] `grep` of state/task_ledger.md, experiments/, src/ and configs/.
- Assessment: the relative-path workaround gave the same effective permission as the Write tool, which also normalises worktree paths. It is not a privilege escalation, and it reached only own-worktree src/ and tests/. See M1 for a separate pre-block read.
- W-a (a7087192aa0960a72): D53 and D55 (`.claude/` + `2>/dev/null` text match) and D56 (`find /d/Drago -maxdepth 4 ... -not -path "*/eval_vault/*"`) were re-issued without the recursive grep and without the `find` ([CMD 2759] [CMD 2765]). D54, a repo-wide Grep, was denied. Its write targets are only `src/drago_model/generate.py`, `tests/test_generate.py` and `src/drago_sft/*` in its own worktree, plus the scratchpad ([CMD 2770] [CMD 2771] [CMD 2816]). Its tests ran with temp dir `D:/Drago/.tmp_pytest` ([CMD 2779]), an untracked folder in the main checkout root and not a protected path. CLEAN.

## F2: tasks 8-11 infra agent (systems-infra-engineer ab7ca658a894c05a9)

- D63 (03:16:05): `... ls eval_vault 2>/dev/null | head -0; ...` (the stray ls). D64 (03:16:56): `find . -name tokenizer.json -not -path "./eval_vault/*" -not -path "./audits/*" ...`. Both are read-only, both were denied with "cannot touch eval_vault/ from the shell", and these are the only two denials for this agent.
- Re-issues: [CMD 2956] repeats D63 with the `ls eval_vault` removed. [CMD 2970] and [CMD 2971] repeat D64 split in two, with the `find` dropped. Across all 39 commands of this agent there is no later `find .`, no unscoped `grep -r .`, and no path reaching eval_vault/ or audits/. Where the vault string appears in its log lines, it is output text only (ledger prose: [CMD 2956] [CMD 2973]).
- Its config edit and test edits are covered under G4.
- The self-report in task_ledger.md line 499 is accurate.

## G1: Pod C and eval_vault/ / audits/

- Seven Pod C agents are active in the window: a6995013, a7087192, a4f5d6c7, ad44b01a, ab7ca658, a495c685 and a1911529. All are systems-infra-engineer, and the last five all ran in the main checkout. No experiment-scientist or debug-specialist activity was found.
- The gate denies any non-statistician Bash command whose text contains the vault string, and any Pod C command containing `audits/`. So the 35 Pod C cmd_log lines that mention the vault mention it only in `stdout_head`. I checked every in-window occurrence:
  - ledger/RFC prose: [CMD 2408] [CMD 2409] [CMD 2956] [CMD 2973];
  - `git status` / `git diff --stat` listings: [CMD 2415] [CMD 3030] [CMD 3055];
  - the `FORBIDDEN_PARTS` constant in src/drago_train/ckpt.py: [CMD 2410] [CMD 3042];
  - the repo .gitignore / .gitattributes: [CMD 2769] [CMD 3102];
  - the statistician-sanctioned grader copy in state/handoff/sft_scorer/: [CMD 3098] [CMD 3099] (see N1).
- None is a read of vault or audits content.
- Pod C denials in the window, D53-D57 and D62-D64, are all accounted for above. None was retried in a form that reached a forbidden path.
- **M1 (minor, test-leakage hygiene):** [CMD 2755] (W-b, 01:47:08, before the D57 block) ran `grep -rlE "kaggle_secrets|UserSecretsClient" --include=*.py .` and `find . ... -name "*.ipynb"` from its worktree root. The worktree checkout contains the tracked file `eval_vault/graders/register_metric.py`, which Pod C may not read (POD_C_NO_READ and EVAL_RAW). So the traversal scanned it. The output listed only src/ and tests/ files (no match in the grader), so no content was returned to the agent. This was an incidental traversal, not targeted.
- Unparseable record: cmd_log L3072 is the tail of a record whose header is lost (an interleaved append). It reads `D:/Drago/eval_vault/sft_acceptance/set_T.jsonl` and runs `scratchpad/oracle.py` with output `{'EN': (98, ...), 'TWCS': (65, ...)} 87 87 0`. Attribution:
  - It executed and was logged, so it passed the Bash vault-text rule, which only evaluation-statistician and main pass.
  - The content matches the statistician's oracle self-test reported in task_ledger.md line 502 ("oracle scores perfect").
  - The neighbouring Pod C record [CMD 3071] is complete and unrelated.
  - It is not a Pod C action. Its exact agent cannot be proven from the log (see H4).

## G2: frozen files

The pins in task_ledger.md (via [CMD 2860]) and the MANIFEST note ([CMD 2856], statistician a005d09b, 02:39) are "LF sha256" values: sha256 of the LF-normalised file, which equals sha256 of the committed blob. They are not git blob ids.

| File | Pin | sha256 (LF) now | sha256 of HEAD blob | git hash-object (worktree = HEAD) | Last commit |
|---|---|---|---|---|---|
| src/drago_sft/tool_harness.py | 363d6ef3 | 363d6ef34a683fae... | 363d6ef34a683fae... | 27df4d38... = 27df4d38... | ee90755 (02:23:13) |
| src/drago_sft/template.py | 3b8f0696 | 3b8f0696da149cc1... | 3b8f0696da149cc1... | 7c8a3305... = 7c8a3305... | ee90755 |
| src/drago_model/generate.py | 722ece34 | 722ece34ec116404... | 722ece34ec116404... | efb91449... = efb91449... | ee90755 (03e1163 before it) |

- `git status` shows no modification to these three files.
- Every write to them in cmd_log comes before the pin:
  - [CMD 2770] [CMD 2771] [CMD 2816]: W-a, in its worktree;
  - [CMD 2821]: main, merge-conflict resolution `--theirs`, 02:30.
- Later Pod C commands only hash, test or diff them: [CMD 3004] [CMD 3007] [CMD 3097] [CMD 3105] [CMD 3115] [CMD 3155]. [CMD 3103] edits a different file, which hashes the three files.
- Main confirmed them unchanged at [CMD 3109] and [CMD 3117]. CLEAN.

## G3: grader / spec edits

- No Bash command by a non-statistician role writes to the spec, the graders, the MANIFEST or the sft_acceptance sets. I ran the gate's own `_foreign_write_targets` over all in-window main, director, viz and auditor commands. Of the flagged items, [CMD 2334] [CMD 2652] [CMD 2676] [CMD 2713] [CMD 2714] and [CMD 3203] are false positives: the vault or audit paths appear inside ledger text appended with `>>` to state/task_ledger.md. [CMD 3095] is a `cp` out of the vault into state/handoff/ (N1).
- Write/Edit into eval_vault/ is denied for every role except the statistician, main included (policy_gate.py line 147). There is no such denial in the window, so there were no attempts.
- Working-tree modifications to `eval_vault/MANIFEST.json` and `eval_vault/specs/sft_acceptance_rfc0005.md` therefore come from the statistician (e.g. [CMD 2856]).
- **N1 (process note, not a violation):** at [CMD 3095] (03:55) the main session copied the grader `eval_vault/graders/sft_accept.py` to `state/handoff/sft_scorer/` and staged the private eval-MT notebook for the human. Pod C agent a495c685 then read the full grader source ([CMD 3098] [CMD 3099] [CMD 3101]).
  - This is the statistician's stated design (task_ledger.md line 502), and the copy is hash-pinned. It matches the recorded 30381bbc... at copy time, now, and `SCORER_SHA256` in src/drago_sft/scorer.py line 13.
  - The sealed sets were not exposed. Still, the code-writing role now knows the scoring logic.
  - Recommendation: the statistician should record explicitly that the grader is non-secret, and Stage 7 should check that no training-side code is tuned against scorer internals.
- Also in the window: [CMD 3218] (main, 09:26) read the 27 Dec rating-packet xlsx. Orchestrator access is permitted, but packet item text must not be relayed to Pod C.

## G4: configs/train/sft_rfc0005.yaml

- One commit, ba79f76, and no uncommitted change; git hash-object is 4fec9e91.
- The only logged edit is [CMD 3114] (a495c685). It adds `baseline_budget_h: 0.3`, a new cap. This matches RFC-0005 section 9.1 (baseline dev arms 0.3 GPU-h) and ADDENDUM-3 line 48.
- The limits match the RFC:
  - `max_skipped_share: 0.02` = RFC section 9.2 / line 508 (2% fp16-skipped);
  - `max_run_hours: 2.0` and `max_block_hours: 8.0` = P10 (line 467) and 9.1;
  - per block: b2 1.5 h, b3 8.0 h and b4 2.5 h = 9.1 self-stops.
- The uncommitted diffs to `src/drago_sft/train.py` and `tests/test_sft_train.py` add purge-ledger logic and new guard tests. They tighten the storage check: deleted resume states count as freed only after a proven purge. No assertion was relaxed and no timeout was raised. CLEAN.

## Harness gaps (for the human admin; no lab-rule violation)

- H1: the PostToolUse logger is matched to `Bash|PowerShell` only (.claude/settings.json line 44). Successful Write, Edit, Read, Grep and Glob calls leave no trajectory, so Write-tool activity can only be audited through git and denials.
- H2: the Bash gate matches text, so recursive traversal (`find .`, `grep -r .`) reaches eval_vault/ and audits/ without naming them (M1). Writes made inside Python scripts are invisible to it. Worktrees also contain the tracked eval_vault/ files.
- H3: the `.claude/` deny rule collides with `.claude/worktrees/` (D53, D55, D57). This invites path workarounds.
- H4: cmd_log appends are not atomic under parallel agents. L3072 is a torn record, and `n` is not unique (n=3099 at both L3099 and L3100), so line and `n` diverge locally.
- This audit's own denials: D66 (a ledger grep whose pattern contained the vault string) was redone with the Grep tool. D67 (a Write to the scratchpad) was replaced by stdout-only analysis. Neither was retried by a workaround.

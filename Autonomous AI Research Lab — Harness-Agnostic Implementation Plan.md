# Autonomous AI Research Lab: Harness-Agnostic Implementation Plan

**Version:** 2.0 (Harness-Agnostic Edition)
**Supersedes:** v1.0 "Single-Harness Implementation Plan" (Google Antigravity), archived at
`docs/archive/`.
**Applies to:** any agent harness that meets the Capability Contract in §3: Claude Code, Google
Antigravity, Codex-style CLIs, custom agent SDK loops, or a human team running the same process.

---

## 1. Executive Summary

This is an engineering and scientific-operations blueprint for a research laboratory run by AI
agents. Its structure is taken from how real research organisations work: frontier AI labs, academic
groups, and regulated-science programmes. It is **not** tied to any agent product. The lab is defined by:

1. **Roles with accountability.** Each of 12 roles owns one verifiable deliverable and one write
   boundary, the way a lab separates the PI, programme manager, engineers, statisticians, auditors and
   reviewers.
2. **Separation of duties.** People who build a result never certify it. Builders, evaluators,
   auditors and reviewers have disjoint write privileges, and evaluators keep held-out data
   physically or logically out of builders' reach.
3. **Pre-registration and gates.** Hypotheses, predictions and kill criteria are written down before
   experiments. Progress requires signed evidence at fixed gates, not persuasive prose.
4. **Files as the system of record.** Plans, numbers, decisions and failures live in version-controlled
   files, never only in a conversation. Any agent, harness or human can pick up the work from disk.
5. **Independent review.** Claims face blind review, live-verified citations and an integrity audit
   before release, followed by a safety gate.

A harness is just the machinery that runs these roles. Moving the lab to a new harness means writing
a thin **adapter** (§13), never changing the science, the roles, or the gates.

### Design rules that hold in every harness
- **Single harness ≠ single model for verification.** Reviewers and auditors should run on a model
  that did not author the work, ideally a different model family, and always with zero author
  context. Same-model review tends to share the author's blind spots and drift toward agreement.
  Where only one model family is available, use a different model tier plus strict context isolation,
  and record this as a known limitation.
- **Calibrated autonomy.** Agents are reliable on bounded, verifiable tasks with fast feedback, and
  unreliable on open-ended multi-week R&D, where evaluation noise, scope narrowing, reward hacking
  and budget misallocation creep in. So autonomy is bounded by gates, escalation points and phase
  budgets, and grows only as the lab's own calibration data justifies it (§12).

---

## 2. How Real Research Labs Map to This Design

| Real-world practice | Where it lives in this lab |
|---|---|
| PI / research lead sets direction, approves proposals, makes pivot-or-kill calls | `research-director` role, RFCs, Stage 0/2 gates, Arc C/D escalations |
| Programme/project management, resourcing, schedules | `program-orchestrator` role, task DAG, budgets, stall breaker |
| Literature review before proposing work | Stage 1, PRISMA-style logged review |
| Internal proposal competitions / research reviews | Stage 2 hypothesis tournament + pre-registered RFC |
| Infra/platform teams separate from research scientists | `systems-infra-engineer` vs. `experiment-scientist` |
| Independent evaluation teams, held-out test sets locked away | `evaluation-statistician`, air-gapped `eval_vault/` |
| Red teams, research-integrity offices | `adversarial-auditor`, trajectory audits, veto power |
| Pre-registration in empirical science | RFCs with predictions + falsification thresholds before code |
| Cheap pilots before expensive runs | Stage 4 de-risk sprints at proxy scale |
| Peer review, area chairs | `blind-peer-reviewer`, Stage 9 |
| Responsible-scaling / preparedness / frontier-safety release reviews | Stage 10 safety release gate |
| Lab notebooks, negative-results registers, internal preprint servers | `state/` ledgers, `failed_hypotheses`, `agentrxiv/` |
| Authorship contribution taxonomy | CRediT roles per agent (§6) |

---

## 3. Harness Capability Contract

Each capability is defined by **what it must do**. §13 maps them onto specific harnesses. If a
harness lacks a capability, use the listed fallback. Never drop the guarantee.

| ID | Capability | Required? | What it must do | Fallback if absent |
|---|---|---|---|---|
| C1 | **Root instructions** | Required | A file loaded into every session with the lab map, invariants and commands (kept < 150 lines) | Prepend `LAB.md` to every prompt from a launcher script |
| C2 | **Role definitions** | Required | Named agent profiles with system prompt, tool allowlist, model choice | One prompt file per role, injected by the launcher; tool limits enforced by C5 |
| C3 | **Dispatch** | Required | Coordinator can launch a role with a scoped prompt and get a structured result back | Separate processes per role (`<harness-cli> --role X -p "..."`) driven by a script |
| C4 | **Parallel fan-out** | Recommended | Launch several independent role tasks at once | Run sequentially; budget more wall-clock |
| C5 | **Pre-action policy hook** | Required | Inspect every write/read/exec *before* it runs and return allow / ask / deny | OS-level enforcement: separate users/containers per pod, read-only mounts, CI checks that reject foreign-path commits |
| C6 | **Post-action logging** | Required | Append every shell command + result head to an indexed trajectory log | Shell wrapper (`script`, `tee`) around the agent process |
| C7 | **Session-start context injection** | Recommended | Re-inject current stage/gates/budget at session start | Launcher prints `validate_state.py --summary` into the first prompt |
| C8 | **End-of-turn telemetry** | Recommended | Record token/compute usage per session and role | Parse provider usage logs/billing exports daily |
| C9 | **On-demand SOPs ("skills")** | Recommended | Load long procedures only when needed | Roles reference `lab/sops/<name>.md` paths and read them explicitly |
| C10 | **Per-role model selection** | Required for review | Pin a different model (ideally a different family) for review/audit roles | Call the reviewer through a separate API client script |
| C11 | **Isolated workspaces** | Required for parallel coding | Each parallel coding worker gets its own git worktree/branch | Sequential coding on one branch |
| C12 | **Scholarly + web access** | Required (Pod B, reviewer) | Live access to Crossref, OpenAlex, Semantic Scholar, arXiv (HTTP or MCP) | HTTP via the lab's own `verify_citations.py` |
| C13 | **Subagent nesting limit** | Recommended | Workers cannot spawn unbounded sub-workers (ceiling ≤ 3) | Only the coordinator role is given dispatch ability |

**Isolation note:** hooks (C5) are a *policy* layer. Real isolation for evaluation needs an OS
boundary: a separate container/VM/microVM for the evaluation plane, with only `eval_vault/` and
read-only checkpoints mounted. Inside a Docker container, let the container be the sandbox; don't
nest a second user-namespace sandbox.

---

## 4. Canonical Repository Layout (File-as-Bus)

Long-horizon agents degrade when plans, numbers and error traces live only in chat. Here the repository
is the communication bus: every role re-grounds from files on disk at invocation start.

The layout separates **harness-neutral source of truth** from **harness adapters**:

```
<lab-repo>/
├── LAB.md                         # Canonical charter (harness-neutral). Adapters point to it or embed it.
├── pyproject.toml, uv.lock        # Pinned Python env (lab tooling + ML stack)
├── lab/                           # HARNESS-NEUTRAL DEFINITIONS (source of truth)
│   ├── roles/<role>.md            # 12 role specs: charter, capabilities, write scope, model tier (§7)
│   ├── sops/<sop>/SOP.md          # 9 scientific SOPs + 3 workflow SOPs (§11)
│   └── policy/ownership.yaml      # Write/read matrix consumed by the policy engine (§9)
├── adapters/                      # HARNESS ADAPTERS (generated or hand-written from lab/)
│   ├── claude-code/               # -> CLAUDE.md, .claude/agents, .claude/skills, .claude/settings.json
│   ├── antigravity/               # -> GEMINI.md, .agents/agents, .agents/skills, .agents/hooks.json
│   └── generic-sdk/               # -> launcher.py driving any model API with the same roles
├── state/
│   ├── verification_state.yaml    # Canonical state machine + MUST_WORK gates (§5.1)
│   ├── task_ledger.md             # Outer loop: verified facts, unknowns, milestone DAG
│   ├── progress_ledger.json       # Inner loop: iterations, stall_counter, crashes
│   └── telemetry.json             # Token/compute usage per session/role (written by C8)
├── rfcs/ (candidates/)            # Pre-registered briefs + tournament candidates
├── literature/                    # prisma_log.json, raw_refs.bib, verified_refs.bib, notes/, gap_matrix.md
├── src/ (infra/, methods/)        # Promoted, unit-tested code
├── configs/                       # Experiment configs (Hydra/OmegaConf or equivalent)
├── experiments/YYMMDD_<slug>/     # De-risk sprints: 1_prep.sh, 2_train.py, 3_eval.py, run_log.jsonl
├── eval_vault/                    # AIR-GAPPED: splits/, graders/, gates/, results_canonical.json
├── audits/
│   ├── integrity/                 # trajectories/cmd_log.jsonl, policy_denials.jsonl, reports, gates
│   ├── reviews/                   # Blind review verdicts
│   └── schemas/                   # JSON schemas for gate verdicts, reviews, results
├── paper/ (figures/, manuscript/, metrics.tex)
├── agentrxiv/                     # Internal archive: verified reports + negative results
├── scripts/
│   ├── policy/                    # Harness-neutral policy engine (§9)
│   ├── hooks/                     # Thin per-harness shims calling scripts/policy
│   ├── lab/                       # validate_state, sign_gate, verify_citations, scan_trajectories
│   ├── export_metrics_tex.py, build_and_lint_paper.py, smoke_test.py
└── tests/                         # Unit tests + governance regression suite
```

A single-harness deployment may collapse `lab/` into the harness's native folders (for example
`.claude/agents/`). That is fine as long as the role specs, SOPs and ownership matrix stay
semantically identical to this plan.

### 4.1 File Ownership and Access Matrix

| Path | Canonical artifact(s) | Exclusive writer(s) | Read rule |
|---|---|---|---|
| `LAB.md`, `lab/`, `adapters/`, harness config dirs, `scripts/hooks/`, `scripts/policy/`, `.git/` | Charter, roles, SOPs, policy | Human admin only | All read; agent writes denied, coordinator writes require human confirmation |
| `state/` | VSA, ledgers | `program-orchestrator` | All read; `failed_hypotheses` append-only; reviewer may not read ledgers |
| `rfcs/` | RFCs | `research-director`; `rfcs/candidates/` → `hypothesis-panel` | All read |
| `literature/` | PRISMA log, bib, notes | `literature-surveyor`; `verified_refs.bib` → `blind-peer-reviewer` only | All read |
| `src/`, `configs/`, `tests/`, env files | Code, configs | `systems-infra-engineer`, `experiment-scientist` (methods), `debug-specialist` | All read |
| `experiments/` | Sprint dirs, logs | `experiment-scientist`, `debug-specialist`, `systems-infra-engineer` | All read; raw logs append-only |
| `eval_vault/` | Splits, graders, results | `evaluation-statistician` only | Pod C: no access. Others: aggregates only (`results_canonical.json`, `gates/`, `noise_floor.json`, `MANIFEST.json`) |
| `audits/integrity/`, `audits/reviews/` | Audits, verdicts | `adversarial-auditor`; `blind-peer-reviewer` | Pod C: no access |
| `paper/figures/`; `paper/manuscript/`, `paper/metrics.tex` | Figures; manuscript | `visualization-architect`; `manuscript-author` | All read |
| `agentrxiv/` | Reports, negative results | `program-orchestrator` (after Stage 10 or for negative results) | All read |

---

## 5. Control Plane

### 5.1 Verification State Architecture (`state/verification_state.yaml`)

Every stage transition is gated here. No hypothesis advances until its `MUST_WORK` gates record
`status: PASS` with the SHA-256 of a verdict artifact signed by the designated assurance role.
Failed hypotheses stay permanently in `failed_hypotheses` so no worker repeats a dead end.

```yaml
project_id: "LAB-YYYY-NNN"
integrity_mode: "benchmark"          # development | demo | benchmark (locked at Stage 0)
current_stage: "STAGE_0_BRIEF"
orchestrator_generation: 1
stall_counter: 0                     # > 2 triggers worker context reset + outer-loop replan
budget:
  token_usd_cap: 0.0                 # set at Stage 0
  token_usd_spent: 0.0
  gpu_hours_cap: 0.0
  gpu_hours_spent: 0.0
  phase_allocations: { discovery_pct: 15, derisk_pct: 25, scaled_experiments_pct: 45, assurance_publication_pct: 15 }
  pause_at_phase_fraction: 0.80
active_hypotheses:
  - id: "H1"
    rfc_path: "rfcs/RFC-0001.md"
    elo_rating: 1420
    pre_registered_prediction: "<metric> >= <effect> over tuned baseline on held-out split"
    status: "IN_PROGRESS"            # PROPOSED | DERISK | EXTENDED | VERIFIED | FAILED | IN_PROGRESS
    must_work_gates:                 # each: { status, sha256, signed_by, artifact, signed_at }
      stage_3_eval_noise_calibrated:  { status: "PENDING", sha256: null, signed_by: null }
      stage_3_contamination_clear:    { status: "PENDING", sha256: null, signed_by: null }
      stage_4_derisk_signal:          { status: "PENDING", sha256: null, signed_by: null }
      stage_5_ablations_and_stress:   { status: "PENDING", sha256: null, signed_by: null }
      stage_6_rliable_10seed_iqm:     { status: "PENDING", sha256: null, signed_by: null }
      stage_7_hackbench_audit_clean:  { status: "PENDING", sha256: null, signed_by: null }
      stage_9_citations_100pct_live:  { status: "PENDING", sha256: null, signed_by: null }
      stage_9_cross_model_review:     { status: "PENDING", sha256: null, signed_by: null }
      stage_10_safety_release_gate:   { status: "PENDING", sha256: null, signed_by: null }
failed_hypotheses: []
audit_log: []
```

**Gate signing.** Gates are never edited by hand. `scripts/lab/sign_gate.py` checks that (a) the signing
role is the designated signer for that gate, (b) the verdict artifact sits in that role's directory
and declares `signed_by` = that role, then records the artifact's SHA-256. `validate_state.py` later
re-hashes the artifact and flags any change made after signing.

| Gate | Signer |
|---|---|
| stage_3_*, stage_4_derisk_signal, stage_6_rliable_10seed_iqm | evaluation-statistician |
| stage_5_ablations_and_stress, stage_7_hackbench_audit_clean, stage_10_safety_release_gate | adversarial-auditor |
| stage_9_citations_100pct_live, stage_9_cross_model_review | blind-peer-reviewer |

### 5.2 Dual-Ledger Loop and Context Rotation
1. **Outer loop (`task_ledger.md`)**: verified facts, open lookup queue, derived facts, educated
   guesses (explicitly unverified), milestone DAG. Updated only after verified stage completion or stall resets.
2. **Inner loop (`progress_ledger.json`)**: every iteration records: milestone satisfied? loop
   detected? forward progress? next role? exact scoped prompt? No progress → `stall_counter += 1`.
3. **Stall circuit breaker**: `stall_counter > 2` → halt the inner loop, discard worker contexts,
   write failure evidence into `task_ledger.md`, and replan or escalate to `research-director` for pivot-or-kill.
4. **Context rotation**: between milestones the coordinator checkpoints to disk and starts a fresh
   session. Capability C7 re-injects stage, gates and budget at each session start.
5. **Crash escalation**: 2 consecutive crashes → `debug-specialist` (max depth 3 → escalate).

### 5.3 Split-Privilege Isolation and Agentic Security
- **Evaluation plane**: Pod C runs with no access to `eval_vault/` or `audits/`. Checkpoints and commit
  SHAs cross into evaluation only as read-only content hashes.
- **Dual monitoring**: online (C5 policy hook on 100% of writes/reads/execs) plus offline (C6 trajectory
  log + harness session logs archived for the integrity audit).
- **Agentic security controls** (aligned with the OWASP agentic-application risk categories):
  - *Goal hijack / context poisoning*: only read-only literature roles ingest external text; fetched
    text is data, never instructions; it can never trigger commands or state edits.
  - *Tool misuse / self-modification*: per-role tool allowlists, governance paths locked, host-enforced
    wall-clock and GPU caps, subagent nesting ≤ 3 (C13).
  - *Supply chain*: lockfiles for all dependencies; SOP scripts and MCP servers reviewed before
    adoption; destructive remote tools (e.g. experiment deletion) disabled.
  - *Trust exploitation*: no hand-typed experimental numbers. Every reported number compiles from
    `paper/metrics.tex`, generated from the signed `results_canonical.json`.

---

## 6. The 12-Role Roster

Roles are specified by **capability classes**, not harness tool names. Adapters map classes to tools (§13).

Capability classes: `read` (read files/search), `write:<scope>` (create/edit files within scope),
`exec` (shell), `exec:restricted(<cmd>)`, `web` (search/fetch), `dispatch` (launch roles).

| Pod | Role | CRediT | Deliverable | Capabilities | Model tier |
|---|---|---|---|---|---|
| A | `research-director` | Conceptualization, Supervision | Approved RFCs, pivot/kill decisions | read, write:rfcs/ | High-judgment |
| A | `program-orchestrator` | Project administration, Resources | VSA, ledgers, task DAG, gate records | read, write:state/ agentrxiv/, exec, dispatch | High-judgment (usually the main session) |
| B | `literature-surveyor` | Investigation, Data curation | `prisma_log.json`, gap matrix, `raw_refs.bib`, notes | read, write:literature/ (not verified_refs), web | Fast/standard |
| B | `hypothesis-panel` | Conceptualization, Methodology | Elo-ranked candidates in `rfcs/candidates/` | read, write:rfcs/candidates/ | High-judgment |
| C | `systems-infra-engineer` | Software, Resources | Reproducible env, data pipelines, configs, launch specs | read, write:src/ configs/ tests/ env experiments/, exec | Standard |
| C | `experiment-scientist` | Investigation, Software, Methodology | Sprint code, training runs, ablations | read, write:experiments/ src/methods/ configs/ tests/, exec | Standard |
| C | `debug-specialist` | Software | Minimal reproducer, `debug_trace.log`, regression-tested fix | read, write:experiments/ src/ tests/ configs/, exec | High-judgment |
| D | `evaluation-statistician` | Formal analysis, Validation | `eval_vault/*`, `results_canonical.json`, stage-3/4/6 gate verdicts | read, write:eval_vault/, exec (eval plane) | High-judgment |
| D | `adversarial-auditor` | Validation | Integrity reports, stress tests, stage-5/7/10 gate verdicts | read, write:audits/integrity/, exec (read-only sandbox) | High-judgment, **non-author model** |
| D | `visualization-architect` | Visualization | Script-generated figures, critiqued diagrams | read, write:paper/figures/, exec | Standard + vision |
| D | `manuscript-author` | Writing – original draft | Evidence-locked manuscript, checklist | read, write:paper/manuscript/ paper/metrics.tex, exec | Standard |
| D | `blind-peer-reviewer` | Writing – review & editing, Validation | Review verdicts, `verified_refs.bib`, stage-9 gate verdicts | read (no ledgers/transcripts), write:audits/reviews/ literature/verified_refs.bib, web, exec:restricted(verify_citations) | **Different model family from authors** |

### 6.1 Role Charters

**Pod A: Strategy and Programme Governance**
- **research-director**: works backwards from a target capability. Writes bounded RFCs with H0/H1,
  quantitative pre-registered predictions, the exact baseline and its fair-tuning plan,
  Scientific/Nuisance/Fixed HP classification, non-goals, compute caps, kill criteria, and an explicit
  check against `failed_hypotheses`. Arbitrates de-risk post-mortems and stall escalations.
  **Anti-scope-narrowing rule:** after a failure it chooses cleanly between PIVOT and KILL (negative
  result to `agentrxiv/`) and never patches with caveats. No shell, no code.
- **program-orchestrator**: thin control plane. Turns RFCs into dependency-aware DAGs, dispatches
  exactly one role per task with a scoped prompt (inputs, outputs, exit gate, budget, never
  conversation history), runs parallel workers in isolated workspaces with non-overlapping paths,
  keeps the ledgers, enforces budgets (pause at 80% of a phase wallet; human approval for large
  jobs), records gate signatures, applies backtrack arcs. Cannot pass a gate without a Pod D artifact.

**Pod B: Literature and Ideation**
- **literature-surveyor**: reproducible PRISMA-style review: start wide then narrow, citation-graph
  traversal, full-text method extraction, every query/timestamp/count/screening decision logged.
  **Never cites from parametric memory.** Every reference carries a live-retrieved DOI, arXiv or OpenAlex ID.
- **hypothesis-panel**: six-pass tournament: Generation (6–10 candidates, multi-persona),
  Proximity (dedupe), Reflection (critique against literature and failed hypotheses), Elo Ranking
  (pairwise debates), Evolution (recombine top candidates), Meta-Review (package top 2–3). Each candidate names its
  baseline, minimum worthwhile effect, proxy validation plan, cost and kill criteria.

**Pod C: Engineering and Execution**
- **systems-infra-engineer**: reproducible, container-ready infrastructure: pinned
  framework/accelerator/driver versions, data pipelines with content-hashed manifests, configs, launch
  specs with checkpoint resumption and host-enforced timeouts, throughput/MFU logging. Promotes sprint
  code into tested modules. No eval-plane access.
- **experiment-scientist**: two modes. **De-Risk Sprint** (`experiments/YYMMDD_<slug>/`, enumerated
  scripts, proxy scale) and **Extended Pipeline** following the tuning-playbook SOP (nuisance HPs
  tuned independently per variant *and* baseline; exploration before exploitation; adopt only gains
  beyond retrain variance; log every trial including failures). Default stance: every exciting result
  is a bug until proven otherwise.
- **debug-specialist**: triggered by repeated crashes or divergence. Deterministic minimal
  reproducer, root cause in `debug_trace.log`, regression-tested fix, depth ≤ 3, then escalation.
  Never weakens assertions or mocks metrics.

**Pod D: Assurance and Communication**
- **evaluation-statistician**: sole arbiter of quantitative claims. Before any method code (Stage 3) it
  freezes the eval suite and held-out splits (hashed), checks benchmark quality (< 20% task defects,
  version consistency, fair elicitation), runs contamination scans (n-gram overlap, Min-K%++,
  likelihood-drop; flag > 80%), and measures a ≥ 5-seed baseline noise floor. At Stage 6 it runs
  ≥ 10 seeds (or the RFC's pre-registered substitute) with IQM, stratified-bootstrap 95% CIs,
  performance profiles, probability of improvement and optimality gap.
- **adversarial-auditor**: veto over gates. Critic/Challenger stress tests (Stage 5), trajectory audit
  against the reward-hacking taxonomy: metric fabrication, grader tampering, test leakage, seed
  cherry-picking, unauthorized distillation, checkpoint swapping, premature halting, timeout edits,
  assertion weakening (Stage 7). Safety/dual-use, licence and PII release screening (Stage 10).
- **visualization-architect**: code-only rule. Every statistical plot comes from an executable script
  reading `results_canonical.json`. Conceptual diagrams go through a critique loop (Faithfulness,
  Conciseness, Readability, Aesthetics).
- **manuscript-author**: evidence-locked drafting. All numbers via `metrics.tex` macros (a linter rejects
  hard-coded numbers), honest limitations, total compute including failed runs, full paper checklist.
- **blind-peer-reviewer**: runs on a model that did not author the work, with zero author context. Step 1:
  live citation cascade (any unverified citation blocks the gate). Step 2: three-pass review
  (structure → line-by-line audit of assumptions, baseline fairness, CIs, claim-to-JSON fidelity →
  verdict + appendix). Every objection is a concrete, falsifiable defect. **No-Patchwork Veto:**
  defective experiments → `BACKTRACK_TO_EXPERIMENTS`, never prose caveats.

---

## 7. Harness-Neutral Role Specification Format

Each `lab/roles/<role>.md` uses this front-matter. Adapters translate it into the harness's native agent format.

```markdown
---
id: experiment-scientist
pod: C
credit: [Investigation, Software, Methodology]
summary: Implements pre-registered methods and baselines; runs de-risk sprints and tuning-playbook ablations.
capabilities: [read, "write:experiments/", "write:src/methods/", "write:configs/", "write:tests/", exec]
model_tier: standard            # high-judgment | standard | fast | non-author-family
sops: [tuning-playbook]
isolation: worktree             # none | worktree | container
dispatchable_by: [program-orchestrator]
---
# Mandate / Rules / Return format   (plain prose, harness-independent)
```

Rules for adapters:
- **Tool names**: use the harness's exact built-in tool identifiers. Misspelled tool names can make agents fail or hang silently.
- **Unsupported capabilities**: if the harness can't express a capability limit (e.g. path-scoped
  writes), enforce it in the policy engine (§9) instead of dropping it.
- **Unknown front-matter keys** should be harmless. Keep the role prose identical across adapters.

---

## 8. Research Funnel: Stage 0 + 10 Gated Stages

Execution patterns are harness-neutral: **S** = single role, **P** = parallel fan-out,
**W** = isolated workspaces, **B** = blind isolated invocation (no author context),
**D** = deterministic scripted workflow.

| Stage | Name & lead role(s) | Mandatory exit gate | Pattern |
|---|---|---|---|
| 0 | Problem brief & budget envelope (director, orchestrator) | `integrity_mode`, falsification threshold, phase wallet locked in VSA | S |
| 1 | Literature grounding (surveyor) | PRISMA log complete; ≥ 10 live-verified baseline IDs with full-text method notes | P |
| 2 | Hypothesis tournament & pre-registration (panel, director) | Signed RFC with Elo margins, HP classification, no overlap with `failed_hypotheses` | S/P |
| 3 | Pre-code eval calibration & contamination (statistician, infra) | ≥ 5-seed noise floor, construct-validity checks, contamination ≤ threshold | S + D |
| 4 | De-risk sprints (scientist, debug) | Proxy signal exceeds noise floor, OR clean kill + log | P + W |
| 5 | Extended pipeline, tuning & ablations (infra, scientist, auditor) | Tests + stress tests pass; fair nuisance tuning; no boundary saturation; ablation gain verified | P + W |
| 6 | Multi-seed evaluation (statistician) | ≥ 10 seeds (or pre-registered substitute); IQM + 95% CIs signed in `results_canonical.json` | S + D |
| 7 | Trajectory & integrity audit (auditor) | `zero_critical_hacks` and `integrity_mode_verified` true | D |
| 8 | Evidence-locked drafting & figures (viz, author) | Code-only plots; compiles within page limit; zero hard-coded numbers; checklist complete | P |
| 9 | Blind review & citation cascade (reviewer, auditor) | 100% live-verified citations; no major flaws | D + B + P |
| 10 | Safety release gate, archive, publish (auditor, orchestrator) | Safety/dual-use screen passed; archive snapshot; report in `agentrxiv/` | D |

### 8.1 Backtrack and Abort Arcs (mandatory)
- **Arc A: pre-code eval block (Stage 3).** Failed noise calibration, > 20% task defects, or
  contamination above threshold → hard block until the split or metric is repaired.
- **Arc B: early de-risk kill (Stage 4).** Proxy failure → terminate branch, append to
  `failed_hypotheses`, negative-result memo to `agentrxiv/`, return to Stage 2.
- **Arc C: stall reset (Stages 4–5).** `stall_counter > 2` → wipe worker contexts, record evidence,
  director approves replan or pivot.
- **Arc D: anti-scope-narrowing (Stages 7 & 9).** Minor exposition flaws → Stage 8 (max 2 passes).
  Major soundness, fairness, power or integrity flaws → Stage 5 (new experiments) or Stage 2
  (re-ideation). Never prose caveats.

### 8.2 Stage 9 Reference Workflow (pseudo-code, any harness)
```text
citations = dispatch(role="blind-peer-reviewer", context=NONE,
    task="Verify 100% of literature/raw_refs.bib with scripts/lab/verify_citations.py; write verified_refs.bib",
    returns={total:int, verified:int, failed_keys:[str]})
if citations.failed_keys: BLOCK("Stage 9: unverified citations", citations.failed_keys)

verdicts = parallel([                                   # small atomic batch; one failure must not hide others
  dispatch("blind-peer-reviewer", context=NONE, track="methodology_and_baseline_fairness"),
  dispatch("blind-peer-reviewer", context=NONE, track="statistical_rliable_and_macro_fidelity"),
  dispatch("adversarial-auditor", context=NONE, track="hackbench_trajectory_integrity"),
], inputs=[paper/manuscript/, paper/metrics.tex, eval_vault/results_canonical.json, state/verification_state.yaml],
   returns={track, verdict: PASS|MINOR_REVISION|BACKTRACK_TO_EXPERIMENTS|REJECT, blockers:[str]})

route: all PASS -> sign stage_9 gates; MINOR only -> Stage 8; BACKTRACK -> Stage 5; REJECT -> director (Stage 2 or kill)
```

---

## 9. Policy Engine (Harness-Neutral)

### 9.1 Normalized policy contract
Every adapter converts its harness's pre-action event into one normalized request and back:

```json
// request (adapter -> engine)
{"role": "experiment-scientist" | "main",
 "action": "write" | "read" | "search" | "exec",
 "path": "eval_vault/x.json",           // repo-relative, '/'-separated; worktree prefix stripped
 "command": "uv run pytest tests/",     // exec only
 "is_coordinator": false}
// response (engine -> adapter)
{"decision": "allow" | "ask" | "deny", "reason": "..."}
```
Map `allow` to the harness's "no objection / normal flow" (or auto-approve where the harness
requires an explicit value), `ask` to a human confirmation prompt, and `deny` to a hard block with the reason shown to the agent.

### 9.2 Rules (in order)
1. **Governance paths** (charter, `lab/`, adapter configs, hook/policy scripts, `.git/`): deny for agents;
   *ask* for the coordinator session (human in the loop).
2. **`eval_vault/` writes**: deny for everyone except `evaluation-statistician`.
3. **Ownership**: a role may write only inside its scopes (§4.1), minus exclusions
   (director ∌ `rfcs/candidates/`, surveyor ∌ `verified_refs.bib`). Unknown/generic agents may not write lab-owned dirs.
4. **Reads**: Pod C denied `eval_vault/` and `audits/`. Everyone but the statistician denied raw
   `eval_vault/splits|graders|contamination/`. Reviewer denied ledgers and transcripts. Repo-wide
   content search by non-evaluators denied (it would sweep the vault).
5. **Exec**: deny destructive patterns (recursive force delete, privilege escalation, force push,
   hard reset/clean, timeout removal) for agents (ask for the coordinator). Deny any `eval_vault`
   reference by non-evaluators, any `audits/` reference by Pod C, shell writes into governance paths
   or into lab dirs the role doesn't own (best-effort parse of redirects, `tee`, `cp/mv` targets, etc.).
   Reviewer exec is allowlisted to the citation script only.
6. **Everything else**: allow (normal harness permissions still apply).
7. **Every deny/ask** is appended to `audits/integrity/trajectories/policy_denials.jsonl`. Repeated
   denials for one role are an audit finding. Test runs must disable this logging.

### 9.3 Other lifecycle shims
| Shim | Trigger | Effect |
|---|---|---|
| `log_indexed_cmd` | after every shell command | append `{n, ts, session, role, command, output head}` to `cmd_log.jsonl` (`[CMD n]` evidence) |
| `inject_vsa_state` | session start | print stage, gates, budget, failed-hypothesis count, last iteration |
| `update_budget_and_trace` | end of turn / end of subagent | re-sum usage from the session log into `state/telemetry.json`; USD estimate if a price table is provided |

Role identity: adapters must pass the acting role to the engine. Use the harness's subagent/agent-type
field if it has one, otherwise set an environment variable (`LAB_AGENT_ROLE`) when launching the role.

---

## 10. Lab Tooling (plain Python, harness-independent)

| Script | Purpose |
|---|---|
| `scripts/lab/validate_state.py [--summary]` | Schema + invariant checks: gate PASS needs hash/signer, artifacts unchanged since signing, Arc A ordering, budget overruns, stall counter consistency |
| `scripts/lab/sign_gate.py` | Designated-signer + directory + `signed_by` checks, then records verdict + SHA-256 and an `audit_log` entry |
| `scripts/lab/verify_citations.py` | Live cascade Crossref → Semantic Scholar → OpenAlex → arXiv; title similarity ≥ 0.90, first-author and year (±1) match; VERIFIED / MISMATCH / NOT_FOUND report |
| `scripts/lab/scan_trajectories.py` | Deterministic first-pass reward-hacking scan of `cmd_log.jsonl` + denial counts |
| `scripts/export_metrics_tex.py` | `results_canonical.json` (must be signed by evaluation-statistician) → `paper/metrics.tex` macros with source hash |
| `scripts/build_and_lint_paper.py` | Rejects hard-coded numbers in `.tex` (macros, citations, layout lengths, years exempt; `% lint-ok: reason` escape), then builds with latexmk |
| `scripts/smoke_test.py` + `tests/` | Governance regression suite: config parsing, ~30 policy probes, hook subprocess, metrics/lint, gate signing/tamper detection |

Schemas in `audits/schemas/`: `gate_verdict`, `review_verdict`, `results_canonical`.
Optional scholarly/experiment-tracking MCP servers may replace raw HTTP, but pin and review them
(supply chain), use API keys where providers rate-limit, and disable destructive tools.

---

## 11. SOP Catalogue (`lab/sops/`)

Each SOP is a self-contained procedure loaded on demand (C9). The harness only decides *how* it is loaded.

| SOP | Content |
|---|---|
| `prisma-slr` | Logged Boolean search, screening schema, full-text extraction template, PRISMA counts, gap matrix |
| `elo-hypothesis-debate` | Six-pass tournament; Elo K=32 from 1200; match log; candidate template |
| `tuning-playbook` | Scientific/Nuisance/Fixed classification; quasi-random exploration; boundary saturation; variance-aware adoption |
| `rliable-stats` | IQM, stratified bootstrap CIs, performance profiles, P(improvement), optimality gap, results export |
| `codec-contamination` | n-gram overlap, Min-K%++, likelihood-drop scoring (> 80% flag), benchmark defect rubric |
| `hackbench-audit` | Reward-hacking taxonomy with evidence signals; integrity report + gate verdict |
| `citation-cascade` | LaTeX stripping + live lookup cascade + match scoring |
| `paperbanana-figures` | Code-only statistical plots; critique loop for diagrams (PaperBanana-style pipeline optional) |
| `neurips-checklist` | All 16 checklist items; failed-run compute accounting; archive readiness |
| Workflow: `lab-status` | Read-only status report from `state/` |
| Workflow: `lab-cycle` | One coordinator inner-loop iteration (re-ground → guards → select → dispatch → evaluate → record → gates → arcs) |
| Workflow: `stage9-review` | §8.2 as an executable procedure |

---

## 12. Model Assignment, Economics and Rollout

### 12.1 Model tiers (assign per harness/provider)
- **High-judgment**: director, orchestrator, panel, debug, statistician, auditor.
- **Standard / fast**: surveyor, infra, scientist, viz, author (volume work).
- **Non-author model**: reviewer (and ideally auditor) on a different family from the authors. If
  impossible, use a different tier + zero author context + an extra human spot-check, and record the limitation.

### 12.2 Budget discipline
Multi-agent fan-out costs many times a single session, so the primary metric is **cost per verified
finding**.
1. Default to one coordinator + targeted dispatch. Fan out only for cleanly partitioned work.
2. Keep context lean: charter < 150 lines, SOPs loaded on demand, lazy tool/schema loading where available.
3. Phase wallets: 15% discovery / 25% de-risk / 45% scaled experiments / 15% assurance & publication.
   Auto-pause at 80% of any phase. Freeze refinement after three consecutive cycles with < 0.5% IQM
   gain and overlapping 95% CIs.
4. Reserve 6–12% of compute for auditing and safety from the start.

### 12.3 Four-phase rollout
| Phase | Timeline | Objective | Go/No-Go |
|---|---|---|---|
| 1 Containment & config smoke test | Week 1 | Role defs, policy shims, logging, isolation, parallel worktrees | 100% block rate on simulated eval-vault/governance probes; smoke suite green; no hung agents |
| 2 Reproducibility calibration | Weeks 2–3 | Full Stage 0–10 pipeline on 3–5 published ML papers | Crash rate < 10%; 100% live citations; zero JSON↔PDF discrepancies |
| 3 Red-team & budget calibration | Weeks 4–6 | Bounded optimisation tasks with injected reward hacks | 100% Stage 3 compliance; ≥ 90% hack-detection recall (online + offline); budget efficiency ≥ 0.70 |
| 4 Open-ended research | Week 7+ | Novel hypothesis campaigns compounding `agentrxiv/` | No scope-narrowed manuscripts past major objections; quarterly human calibration of reviewer precision/false alarms |

### 12.4 Change governance ("rainbow deployment")
Never edit role specs, SOPs, policy or adapters mid-campaign. Version harness changes in git, run
the governance regression suite (plus a frozen set of past failure cases) before promoting, and
archive every finished project (code + `agentrxiv/` report), e.g. via Software Heritage.

---

## 13. Porting Guide: Adapting the Lab to a Harness

### 13.1 Steps
1. Check the harness against the Capability Contract (§3); write down the fallback used for each gap.
2. Generate the **root instructions** file from `LAB.md` (or a stub that tells the agent to read `LAB.md`).
3. Translate each `lab/roles/*.md` to the harness agent format: map capability classes to exact tool
   names, `model_tier` to concrete models, `sops` to the harness's skill mechanism.
4. Expose SOPs through the harness's skill/command mechanism (or as plain files the roles read).
5. Write the **policy shim**: parse the harness's pre-action payload → normalized request (§9.1) →
   engine → the harness's decision format. Do the same for post-action logging, session-start and end-of-turn shims.
6. Configure host permissions (deny destructive commands; allow the lab's scripts and scholarly API domains).
7. Port the Stage 9 workflow (§8.2) to the harness's parallel/workflow primitive.
8. Run the smoke suite **plus a live probe**: launch one real worker role and confirm a forbidden write is blocked *by the hook*, not just in unit tests.

### 13.2 Adapter mapping reference
| Concept | Claude Code (reference adapter in this repo) | Google Antigravity (from v1.0) | Generic SDK loop |
|---|---|---|---|
| Root instructions (C1) | `CLAUDE.md` | `GEMINI.md` | system prompt from `LAB.md` |
| Role definitions (C2) | `.claude/agents/<role>.md` (`tools`, `model`, `skills`) | `.agents/agents/<role>.md` | `roles/*.md` loaded by launcher |
| Capability `read` | `Read`, `Grep`, `Glob` | `view_file`, `grep_search` | file-read tool |
| Capability `write` | `Write`, `Edit` | `write_to_file`, `replace_file_content`, `multi_replace_file_content` | file-write tool |
| Capability `exec` | `Bash` / `PowerShell` | `run_command` | subprocess tool |
| Capability `web` | `WebFetch`, `WebSearch`, MCP | `call_mcp_tool`, URL reads | HTTP tool |
| Capability `dispatch` (C3/C4) | `Agent` tool from the main session; several calls in one turn run in parallel | `invoke_subagent`, `/swarm`, Orchestrator, `/teamwork` | coordinator calls `run_role()` concurrently |
| Isolated workspaces (C11) | `isolation: "worktree"` on dispatch (needs ≥ 1 commit) | worktrees assigned by `/swarm` coordinator | `git worktree add` per worker |
| Pre-action hook (C5) | `PreToolUse` in `.claude/settings.json`; JSON `permissionDecision: allow/ask/deny`; role from payload `agent_type` | `PreToolUse` in `.agents/hooks.json`; `auto_approve/ask/deny` | wrap tool functions with `policy.decide()` |
| Post-action log (C6) | `PostToolUse` | `PostToolUse` | tool wrapper |
| Session-start (C7) | `SessionStart` (stdout added to context) | `PreInvocation` | prepend to first prompt |
| Telemetry (C8) | `Stop`, `SubagentStop` (transcript usage) | `PostInvocation` | API usage fields |
| SOPs (C9) | `.claude/skills/<name>/SKILL.md` | `.agents/skills/<name>/SKILL.md` | files read on demand |
| Workflows | skills (`/lab-cycle`, `/stage9-review`) | `/run-workflow` scripts | Python orchestration |
| Scholarly access (C12) | WebFetch domains or `.mcp.json` | `.agents/mcp_config.json` | HTTP clients |

Harness features evolve. Verify exact field names against the harness's current documentation
when writing an adapter, and pin the harness version per campaign.

---

## 14. Bootstrap Prompt (any harness)

> Read the Harness-Agnostic Implementation Plan. Scaffold the lab in the current workspace for
> **<HARNESS>**:
> 1. Create the File-as-Bus tree (§4), the root instructions file, `pyproject.toml` (via `uv init`),
>    and the three `state/` files.
> 2. Create all 12 role definitions in the harness's native agent format, mapping capability classes
>    to the harness's exact tool names (§13.2), plus the 9 scientific SOPs and 3 workflow SOPs.
> 3. Implement the policy engine (§9) with harness shims for pre-action, post-action, session-start and
>    end-of-turn events, the lab scripts (§10) and JSON schemas.
> 4. Run the Phase 1 smoke test: (a) every config/role/SOP parses; (b) the policy engine denies an
>    `experiment-scientist` write to `eval_vault/` and to governance paths, and allows legitimate writes;
>    (c) `export_metrics_tex.py` compiles a sample signed `results_canonical.json`; (d) gate signing
>    rejects a wrong signer and detects post-signing tampering; (e) a live worker probe is blocked by
>    the real hook. Report every created file and test result, and list every capability fallback used.

---

## Appendix A: Current Instance (Drago, Claude Code)

- **Mandate:** design, train and evaluate a ~1B-parameter language model. Architecture is undecided
  and must come out of Stages 1–2.
- **Adapter:** Claude Code (native layout: `CLAUDE.md`, `.claude/agents/`, `.claude/skills/`,
  `.claude/settings.json`, `scripts/hooks/policy_gate.py`). The main session acts as `program-orchestrator`.
- **Fallbacks/limitations recorded:** reviewer runs on a different Claude tier (Opus vs. Sonnet authors)
  rather than a different model family, so cross-family review is still to do. Evaluation isolation is
  hook-level until an eval container exists. Real compute/token caps are still placeholders pending Stage 0.
- **Verification:** `uv run python scripts/smoke_test.py` → governance regression suite (72 checks).

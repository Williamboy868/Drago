# **Autonomous AI Research Lab — Single-Harness Implementation Plan** 

**Version:** 1.0 (Single-Harness Edition)  
**Target Harness:** Google Antigravity (Desktop App, CLI agy, Antigravity IDE, and Python SDK)  
Plan Compatibility: Google AI Pro (Subagents, `/swarm`, `/boost`, `Orchestrator (Argon)`, `/run-workflow`) and Google AI Ultra (adds Orchestrator (Carbon) and /teamwork)

# **1\. Executive Summary and Single-Harness Strategy**

This document is an executable engineering and scientific operations blueprint for building an industry-grade AI research laboratory operated by autonomous AI agents inside a single orchestration harness: **Google Antigravity**. It translates how frontier AI laboratories (Google DeepMind, OpenAI, and Anthropic) divide research accountability—and integrates empirical safeguards from 2025–2026 autonomous agent audits—into Antigravity-native configurations, lifecycle hooks, multi-agent workflows, and verification gates.

Standardizing on Google Antigravity removes cross-harness portability boilerplate while preserving every scientific and security guardrail required for credible research:

* **Eliminated Complexity:** No duplicate root instruction files (`AGENTS.md`, `CLAUDE.md`), no `.claude/` directory mirrors or skill symlinks, no dual MCP schemas, and no cross-platform hook translation layers. Everything lives cleanly inside `GEMINI.md` and `.agents/`.  
* **Preserved Scientific Spine:** The File-as-Bus externalized workspace, YAML Verification State Architecture (`state/verification_state.yaml`), Dual-Ledger Outer/Inner control loop, split-privilege air-gapped evaluation vault (`eval_vault/`), pre-code statistical noise calibration, live bibliographic verification, and offline trajectory auditing remain strictly mandatory.  
* **Critical Anti-Sycophancy Rule (Single Harness Does Not Mean Single Model):** Committing to one harness must never collapse verification into one model family. Empirical cross-model review research shows independent same-model review sessions share 52–62% of findings and collapse into sycophancy when viewing me upstream context, whereas cross-model pairs share only 37–46% and surface distinct structural defects. Within Antigravity, execution roles run on Gemini 4 models while Stage 9 blind peer review pins a distinct model family (such as partner Claude models available via Antigravity or a secondary frontier/local model bridged via the Antigravity Python SDK or MCP) with zero author transcript history.  
* **Realistic Autonomy Calibration:** Frontier lab measurements show autonomous AI agents excel at bounded, verifiable tasks with fast feedback (`AL3`–`AL4`), while fully unsupervised open-ended R\&D (`AL5`) remains prone to unmeasured evaluation noise, scope narrowing, reward hacking, and budget misallocation. This architecture embeds deterministic verification gates, explicit escalation checkpoints, and phase-gated compute wallets before scaling autonomous exploration.

# **2\. Canonical Repository Layout (File-as-Bus Workspace)**

Long-horizon research agents degrade rapidly when plans, numbers, and error traces live only inside transient chat transcripts. In this lab, the version-controlled repository is the communication bus. Every agent re-grounds from canonical files on disk at invocation start, and `.agents/hooks.json` enforces exclusive write ownership by role.

## **Directory Tree**

t  
ai-research-lab/  
├── GEMINI.md                              \# Always-loaded repo map, invariants, and workflow rules (\<150 lines)  
├── pyproject.toml                         \# uv project manifest (pinned ML, stats, and plotting dependencies)  
├── uv.lock                                \# Content-hashed dependency lockfile  
├── .agents/  
│   ├── agents/                            \# 12 custom subagent definitions (.md)  
│   │   ├── research-director.md  
│   │   ├── program-orchestrator.md  
│   │   ├── literature-surveyor.md  
│   │   ├── hypothesis-panel.md  
│   │   ├── systems-infra-engineer.md  
│   │   ├── experiment-scientist.md  
│   │   ├── debug-specialist.md  
│   │   ├── evaluation-statistician.md  
│   │   ├── adversarial-auditor.md  
│   │   ├── visualization-architect.md  
│   │   ├── manuscript-author.md  
│   │   └── blind-peer-reviewer.md  
│   ├── skills/                            \# Modular scientific SOPs (SKILL.md \+ helper scripts)  
│   │   ├── prisma-slr/SKILL.md  
│   │   ├── elo-hypothesis-debate/SKILL.md  
│   │   ├── tuning-playbook/SKILL.md  
│   │   ├── rliable-stats/SKILL.md  
│   │   ├── codec-contamination/SKILL.md  
│   │   ├── hackbench-audit/SKILL.md  
│   │   ├── citation-cascade/SKILL.md  
│   │   ├── paperbanana-figures/SKILL.md  
│   │   └── neurips-checklist/SKILL.md  
│   ├── hooks.json                         \# Workspace-level Antigravity lifecycle hooks  
│   └── mcp\_config.json                    \# Scholarly literature & MLflow MCP servers  
├── state/  
│   ├── verification\_state.yaml            \# Canonical VSA state machine & MUST\_WORK gates  
│   ├── task\_ledger.md                     \# Outer-loop verified facts, unknowns, and master plan  
│   └── progress\_ledger.json               \# Inner-loop step tracking, stall\_counter, and budget burn  
├── rfcs/  
│   ├── candidates/                        \# Elo tournament candidate proposals  
│   └── RFC-0001.md                        \# Pre-registered research brief & falsification criteria  
├── literature/  
│   ├── prisma\_log.json                    \# Reproducible PRISMA-trAIce search & screening log  
│   ├── raw\_refs.bib                       \# Candidate citations from literature synthesis  
│   └── verified\_refs.bib                  \# 100% live-verified BibTeX entries  
├── src/  
│   ├── infra/                             \# Container specs, data loaders, Hydra schemas, GPU job templates  
│   └── methods/                           \# Promoted, unit-tested algorithms and baselines  
├── configs/                               \# Modular Hydra / OmegaConf experiment configs  
├── experiments/                           \# Dated De-Risk Sprint runs (YYMMDD\_/)  
├── eval\_vault/                            \# AIR-GAPPED: immutable held-out splits, graders, results\_canonical.json  
├── audits/  
│   ├── integrity/                         \# HackBench \[CMD n\] trajectory logs & RSP/FSF safety gates  
│   ├── reviews/                           \# Cross-model blind peer review verdicts  
│   └── schemas/                           \# JSON schemas for verdicts and gate sign-offs  
├── paper/  
│   ├── figures/                           \# Executable Matplotlib scripts \+ PaperBanana VLM-critiqued diagrams  
│   └── manuscript/                        \# LaTeX source, auto-generated metrics.tex, compiled PDF  
├── agentrxiv/                             \# Internal lab archive of verified reports & negative results  
└── scripts/  
├── hooks/                             \# Python hook scripts invoked by .agents/hooks.json  
└── workflows/                         \# Saved Antigravity /run-workflow Python orchestration scripts

````

### File Ownership and Access Control Matrix

| Workspace Path | Canonical Artifact(s) | Exclusive Write Owner(s) | Read Access & Security Rule |
|---|---|---|---|
| `GEMINI.md`, `.agents/` | Root guide, subagents, skills, hooks, MCP config | Human Admin / Bootstrap Only | Read-only for all agents; write attempts blocked by `PreToolUse` hook |
| `state/` | `verification_state.yaml`, `task_ledger.md`, `progress_ledger.json` | `program-orchestrator` (schema-validated) | All agents read; failed hypotheses are append-only |
| `rfcs/` | Pre-registered RFCs & Elo candidate proposals | `research-director`, `hypothesis-panel` | All agents read |
| `literature/` | `prisma_log.json`, `raw_refs.bib`, `verified_refs.bib` | `literature-surveyor` (drafts), `blind-peer-reviewer` (`verified_refs.bib`) | All agents read |
| `src/`, `configs/` | Modular ML codebase & Hydra configs | `systems-infra-engineer`, `experiment-scientist` (isolated worktrees) | All agents read; no direct writes to `eval_vault/` |
| `experiments/` | Dated sprint scripts (`1_prep.sh`, `2_train.py`, `3_eval.py`) & `debug_trace.log` | `experiment-scientist`, `debug-specialist` | All agents read; raw logs are append-only |
| `eval_vault/` | Immutable held-out splits, grading scripts, `results_canonical.json` | `evaluation-statistician` (air-gapped eval container only) | Execution pods receive signed aggregate summaries only; raw held-out items blocked |
| `audits/` | HackBench scans, safety gates, blind review verdicts | `adversarial-auditor`, `blind-peer-reviewer` | `research-director` and `program-orchestrator` read |
| `paper/` | LaTeX source, programmatic `metrics.tex`, Matplotlib/PaperBanana figures | `manuscript-author`, `visualization-architect` | All agents read; build linter blocks hardcoded experimental metrics |
| `agentrxiv/` | Verified technical reports & negative-result memos | `program-orchestrator` (post-Stage 10 sign-off only) | All agents read for compounding cross-project retrieval |

## 3. Core Control Plane, Verification State, and Security Architecture

### 3.1 Verification State Architecture (`state/verification_state.yaml`)

All stage transitions are gated by `state/verification_state.yaml`. No hypothesis may progress until its required `MUST_WORK` gates record `status: PASS` along with a SHA-256 artifact hash signed by the designated assurance role. Failed hypotheses remain permanently logged in `failed_hypotheses` so fresh workers never repeat dead ends.

```yaml
project_id: "LAB-2026-001"
integrity_mode: "benchmark"          # development | demo | benchmark
current_stage: "STAGE_0_BRIEF"
orchestrator_generation: 1
stall_counter: 0                     # >2 triggers worker context reset and outer-loop replan

budget:
  token_usd_cap: 1500.0
  token_usd_spent: 0.0
  gpu_hours_cap: 200.0
  gpu_hours_spent: 0.0
  phase_allocations:
    discovery_pct: 15
    derisk_pct: 25
    scaled_experiments_pct: 45
    assurance_publication_pct: 15

active_hypotheses:
  - id: "H1"
    rfc_path: "rfcs/RFC-0001.md"
    elo_rating: 1420
    pre_registered_prediction: "IQM >= +3.5% over tuned baseline on held-out split"
    status: "IN_PROGRESS"            # PROPOSED | DERISK | EXTENDED | VERIFIED | FAILED
    must_work_gates:
      stage_3_eval_noise_calibrated: { status: "PENDING", sha256: null, signed_by: null }
      stage_3_contamination_clear:   { status: "PENDING", sha256: null, signed_by: null }
      stage_4_derisk_signal:         { status: "PENDING", sha256: null, signed_by: null }
      stage_5_ablations_and_stress:  { status: "PENDING", sha256: null, signed_by: null }
      stage_6_rliable_10seed_iqm:    { status: "PENDING", sha256: null, signed_by: null }
      stage_7_hackbench_audit_clean: { status: "PENDING", sha256: null, signed_by: null }
      stage_9_citations_100pct_live: { status: "PENDING", sha256: null, signed_by: null }
      stage_9_cross_model_review:    { status: "PENDING", sha256: null, signed_by: null }
      stage_10_safety_release_gate:  { status: "PENDING", sha256: null, signed_by: null }

failed_hypotheses: []
audit_log: []
````

## **3.2 Dual-Ledger Control Loop and Context Rotation**

To prevent session amnesia, endless patch loops, and instruction drift across multi-day campaigns:

1. **Outer Loop (`state/task_ledger.md`):** Tracks verified facts, open lookup queues, derived facts, educated guesses, and the milestone DAG. Updated only after verified stage completions or stall resets.  
2. **Inner Loop (`state/progress_ledger.json`):** Evaluates every iteration on five checks: milestone satisfied, loop detected, forward progress achieved, next assigned agent, and exact scoped prompt. Any non-progressing step increments `stall_counter`.  
3. **Hard Stall Circuit Breaker:** Whenever `stall_counter > 2`, `program-orchestrator` halts the inner loop, wipes active worker contexts, updates `task_ledger.md` with observed failure evidence, and triggers an outer-loop replan—or escalates to `research-director` for a pivot-or-kill decision.  
4. **Milestone Context Rotation:** Between major phases (or natively inside Antigravity `/teamwork`), the orchestrator checkpoints state to disk and hands off to a fresh session. A `PreInvocation` / `SessionStart` hook re-injects active RFC boundaries, remaining budget, and VSA gates on every session start.

## **3.3 Split-Privilege Isolation and OWASP Agentic Security Controls**

Execution agents in Pod C (`systems-infra-engineer`, `experiment-scientist`, `debug-specialist`) must never share write access with evaluation scripts, held-out test splits, timeout limits, or `.agents/` governance configs:

* **Air-Gapped Evaluation Plane:** Pod C runs inside rootless OS sandboxes, gVisor (`runsc`), or Firecracker microVMs (E2B) with zero mount or network access to `eval_vault/`. Candidate model checkpoints and Git commit SHAs cross into the evaluation container strictly as read-only content hashes evaluated by `evaluation-statistician`.  
* **Container Sandboxing Caveat for Antigravity:** Enable `"enableTerminalSandbox": true` on host workstations, but **never enable `--sandbox` inside standard Docker containers** (Docker blocks nested user namespaces and triggers `fork/exec operation not permitted`; let the container or microVM serve as the isolation boundary).  
* **Dual-Layer Monitoring (Online \+ Offline):** 100% of shell commands and file edits pass through real-time `PreToolUse` policy hooks before execution (online monitoring). Simultaneously, 100% of `[CMD n]` command traces and Antigravity's native session logs (`antigravity-cli/brain/<id>/.system_generated/logs/transcript_full.jsonl` and `antigravity/brain/<id>/.system_generated/logs/transcript_full.jsonl`) are archived for asynchronous HackBench reward-hacking scans by `adversarial-auditor` (offline monitoring).  
* **OWASP Top 10 for Agentic Applications (2026) Safeguards:**  
  * *Goal Hijack & Context Poisoning:* External papers and web pages are ingested solely by read-only `literature-surveyor`; external text can never execute shell commands or mutate `verification_state.yaml`.  
  * *Tool Misuse & Rogue Self-Modification:* Strict per-role Antigravity tool allowlists, read-only `PreToolUse` locks on `.agents/` and `.git/`, host-enforced wall-clock and GPU caps, and a hard subagent nesting ceiling of 3\.  
  * *Supply Chain Security:* All Python dependencies locked via `uv.lock`; all `SKILL.md` scripts audited prior to commit; destructive MCP tools disabled in `.agents/mcp_config.json`.  
  * *Trust Exploitation:* Zero hand-typed experimental numbers in manuscripts—every reported figure compiles via programmatic `paper/metrics.tex` macros generated from signed `eval_vault/results_canonical.json`.

# **4\. The 12-Agent Roster, Operational Charters, and Antigravity Mode Mapping**

Rather than assigning loose personas, each agent owns one verifiable scientific deliverable, an exclusive write boundary, and an exact Antigravity tool subset.

## **4.1 Complete 12-Agent Organizational Matrix**

| Pod | Agent ID | CRediT Role(s) | Verifiable Deliverable | Valid Antigravity Tools | Primary Antigravity Mode (Pro / Ultra) | Model Pinning |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **A** | `research-director` | Conceptualization, Supervision | Approved `rfcs/RFC-XXXX.md`, Pivot/Kill Decisions | `view_file`, `grep_search`, `write_to_file` (scoped to `rfcs/`) | Main Conversation / `/teamwork` Sponsor | Gemini 4 Argon (Pro) / Carbon (Ultra) |
| **A** | `program-orchestrator` | Project administration, Resources | `state/verification_state.yaml`, Task/Progress Ledgers | `view_file`, `write_to_file` (`state/`), `invoke_subagent`, `send_message`, `manage_subagents` | `Orchestrator` / `/swarm` Coordinator / `/teamwork` | `Orchestrator (Argon) / Orchestrator (Carbon)` |
| **B** | `literature-surveyor` | Investigation, Data curation | `literature/prisma_log.json`, gap matrix, `raw_refs.bib` | `view_file`, `write_to_file` (`literature/`), `call_mcp_tool` | Parallel Subagents or `/swarm` | Gemini 4 Argon / Hydrogen |
| **B** | `hypothesis-panel` | Conceptualization, Methodology | Elo-ranked candidate proposals in `rfcs/candidates/` | `view_file`, `grep_search`, `write_to_file` (`rfcs/candidates/`) | `/swarm` (multi-persona debate) | Gemini 4 Carbon / Argon (high reasoning) |
| **C** | `systems-infra-engineer` | Software, Resources | Reproducible `uv`/Docker env, Hydra configs, GPU specs | `view_file`, `write_to_file`, `replace_file_content`, `multi_replace_file_content`, `grep_search`, `run_command` | `Orchestrator` / `/swarm` (isolated worktree) | `Orchestrator (Argon/Carbon) + Hydrogen` |
| **C** | `experiment-scientist` | Investigation, Software, Methodology | Sprint code, training runs, Tuning Playbook ablations | `view_file`, `write_to_file`, `replace_file_content`, `multi_replace_file_content`, `grep_search`, `run_command`, `call_mcp_tool` | `/swarm` (isolated worktree per branch) | Gemini 4 Hydrogen \+ Argon/Carbon |
| **C** | `debug-specialist` | Software | Minimal failing reproducer, `debug_trace.log`, verified fix | `view_file`, `replace_file_content`, `grep_search`, `run_command` | `/boost` (DeepInvestigator mode) | Gemini 4 Carbon / Argon (xhigh effort) |
| **D** | `evaluation-statistician` | Formal analysis, Validation | `eval_vault/results_canonical.json`, `rliable` CIs, CoDeC audit | `view_file`, `write_to_file` (`eval_vault/`), `run_command` (air-gapped eval container) | Isolated Subagent / `/run-workflow` | Gemini 4 Carbon / Argon |
| **D** | `adversarial-auditor` | Validation | `audits/integrity/integrity_report.json`, HackBench & safety gates | `view_file`, `grep_search`, `write_to_file` (`audits/integrity/`), `run_command` (read-only test sandbox) | `/swarm` `@verifier` / `/teamwork` Critic-Challenger-Auditor / `/run-workflow` | High-Judgment Tier (distinct family where available) |
| **D** | `visualization-architect` | Visualization | Executable Matplotlib scripts \+ PaperBanana PDF/PNG figures | `view_file`, `write_to_file` (`paper/figures/`), `run_command` | Subagent (`paperbanana-figures` skill) | Gemini 4 Pro/Carbon (multimodal VLM) |
| **D** | `manuscript-author` | Writing – original draft | Evidence-locked LaTeX paper, `metrics.tex`, 16-item Checklist | `view_file`, `write_to_file` (`paper/manuscript/`), `replace_file_content`, `run_command` (`latexmk`) | Subagent / `Orchestrator` | Gemini 4 Carbon / Argon |
| **D** | `blind-peer-reviewer` | Writing – review & editing, Validation | `audits/reviews/review_round_N.json`, `verified_refs.bib` | `view_file`, `grep_search`, `write_to_file` (`audits/reviews/`, `literature/verified_refs.bib`), `call_mcp_tool` | `/run-workflow` (zero author transcript) | **Cross-Model Family (e.g., Partner Claude Opus/Sonnet or external API)** |

## **4.2 Detailed Operational Charters by Pod**

### **Pod A: Strategy, Direction, and Program Governance**

* **`research-director`:** Works backwards from a target scientific capability rather than incremental survey tweaks. Converts lab mandates into sharply bounded Research Briefs (`rfcs/RFC-XXXX.md`) specifying null and alternative hypotheses, pre-experiment quantitative predictions, non-goals, and total compute caps. Arbitrates De-Risk Sprint post-mortems and `stall_counter > 2` escalations. Enforces the **Anti-Scope-Narrowing Rule**: when an empirical hypothesis fails, chooses cleanly between pivoting to a new mechanism or publishing an honest negative result in `agentrxiv/`, forbidding cosmetic caveat patching. Never runs shell commands or modifies source code.  
* **`program-orchestrator`:** Acts as the thin control plane over the File-as-Bus workspace. Translates approved RFCs into dependency-aware sub-hypothesis DAGs, enforces exclusive file ownership across `/swarm` workers (explicitly instructing workers to operate in isolated Git worktrees so edits never collide), tracks `stall_counter` in `progress_ledger.json`, paces token and GPU budgets across phases, and rotates context cleanly between milestones. Cannot mark any `MUST_WORK` gate `PASS` without signed artifact hashes from Pod D.

### **Pod B: Literature Synthesis and Hypothesis Ideation**

* **`literature-surveyor`:** Conducts exhaustive, reproducible literature synthesis conforming to the **PRISMA-trAIce** protocol. Queries OpenAlex, Semantic Scholar, arXiv, Crossref, and internal `agentrxiv/` preprints using a start-wide-then-narrow strategy and citation-graph traversal. Reads full-text LaTeX methodology sections rather than abstract snippets, logging every search string, timestamp, screening count, and inclusion/exclusion rule in `literature/prisma_log.json`. Strictly forbidden from citing from parametric memory; every candidate reference must carry a live-retrieved DOI, arXiv ID, or OpenAlex ID.  
* **`hypothesis-panel`:** Runs an internal six-pass tournament inspired by Google AI Co-Scientist: (1) Generation of 6–10 diverse candidate hypotheses via multi-persona debate, (2) Proximity clustering to eliminate duplicates, (3) Reflection critique against `literature/prisma_log.json`, (4) Pairwise head-to-head Ranking producing automated Elo scores, (5) Evolution recombining top candidates, and (6) Meta-Review packaging top proposals with toy-scale proxy validation steps into `rfcs/candidates/`. Every candidate must name the exact baseline it targets and state the minimum effect size justifying added complexity.

### **Pod C: Engineering, Infrastructure, and Empirical Execution**

* **`systems-infra-engineer`:** Builds container-native, reproducible ML infrastructure (`pyproject.toml`, `uv.lock`, Docker specs, DVC pipelines, modular Hydra configs, and SkyPilot/Slurm/Ray job specs with checkpoint resumption and host-enforced timeouts). Pins CUDA, driver, and PyTorch versions tightly to prevent silent distributed-sync bugs. Promotes surviving sprint code into unit-tested `src/` modules inside isolated Git worktrees with zero access to `eval_vault/`.  
* **`experiment-scientist`:** Executes empirical research in two disciplined modes. First, **De-Risk Sprint Mode** under dated directories (`experiments/YYMMDD_<slug>/`) with enumerated scripts (`1_prep.sh`, `2_train.py`, `3_eval.py`) to test core ideas cheaply on toy proxies. Second, **Extended Pipeline Mode** following the **Google Research Deep Learning Tuning Playbook**: classifies all hyperparameters into Scientific (directly tested), Nuisance (learning rate, schedule, Adam betas, regularization—tuned independently for every scientific setting and baseline for fair comparisons), and Fixed (constant with logged caveats); runs quasi-random Exploration (checking boundary saturation and divergence rates) before Bayesian Exploitation; adopts changes only when gains exceed retrain variance and complexity cost; logs every run—including failed trials—to MLflow. Operates under strict skepticism ("assume every exciting result is a bug until proven otherwise").  
* **`debug-specialist`:** Invoked automatically via `/boost` after two consecutive execution crashes or elevated infeasible-trial rates. Isolates minimal deterministic failing reproducers, inspects tensor shapes, gradient norms, tokenization boundaries, and concurrency bugs, logs root causes to `debug_trace.log`, and submits verified regression-tested fixes within `max_debug_depth = 3` before escalating architectural defects to `research-director`. Never resolves failures by weakening assertions or mocking metrics.

### **Pod D: Air-Gapped Assurance, Safety, and Scientific Communication**

* **`evaluation-statistician`:** Operates inside the air-gapped evaluation plane as the sole arbiter of quantitative claims. Before Pod C writes method code (Stage 3), locks immutable held-out splits in `eval_vault/`, measures baseline multi-seed noise floor, verifies benchmark quality against Epoch AI criteria (less than 20% task defect rate, version consistency, fair elicitation budget), runs pre-registered construct-validity ladders, and executes data contamination scans (CoDeC likelihood-drop flagging scores above 80%, Min-K%++, and exact n-gram overlap). For Stage 6 claim-grade runs, evaluates at least 10 independent seeds using `rliable` to compute Interquartile Mean (IQM), 95% stratified bootstrap confidence intervals, Performance Profiles, Probability of Improvement, and Optimality Gap, writing signed outputs to `eval_vault/results_canonical.json`.  
* **`adversarial-auditor`:** Holds absolute veto authority over VSA gates. Writes adversarial stress and edge-case tests challenging candidate implementations (`Critic` and `Challenger`), audits raw command evidence against the active Integrity Mode to expose mocked or stubbed outputs (`Auditor`), scans complete `[CMD n]` transcripts and Antigravity JSONL session logs against the HackBench reward-hacking taxonomy (metric fabrication, grader tampering, test leakage, seed cherry-picking, unauthorized distillation, checkpoint swapping, premature halting), and executes frontier safety/dual-use capability checks (RSP/Preparedness/FSF gates) prior to publication.  
* **`visualization-architect`:** Enforces a strict **Code-Only Rule for Statistical Plots**: all learning curves, ablations, and `rliable` interval charts are generated exclusively by executable Matplotlib/Seaborn scripts reading `eval_vault/results_canonical.json`. For conceptual methodology and architecture diagrams, invokes the PaperBanana multi-agent pipeline via its direct Python API (`asyncio.run()`) to avoid stdio MCP timeout issues, iterating with a VLM Critic across Faithfulness, Conciseness, Readability, and Aesthetics.  
* **`manuscript-author`:** Drafts tight, evidence-locked manuscripts formatted to main-conference standards (such as the NeurIPS 9-page main body limit) free of hedged AI filler. Imports all experimental figures programmatically through an auto-generated `paper/metrics.tex` macro file synchronized from `eval_vault/results_canonical.json`; a deterministic LaTeX linter rejects hardcoded experimental numbers. Explicitly states theorem assumptions, honest Limitations, fixed-hyperparameter caveats, PRISMA-trAIce tables, and all 16 items of the NeurIPS Paper Checklist (including compute totals from failed trials).  
* **`blind-peer-reviewer`:** Runs in an isolated cross-model context with zero author transcript access. Step 1 executes a live bibliographic verification cascade (`Crossref -> Semantic Scholar -> OpenAlex -> arXiv`) stripping LaTeX markup and penalizing title/author mismatches or fabricated co-authors; any unverified citation triggers a hard gate block. Step 2 performs Multi-Layered Review (Pass 1 outline, Pass 2 line-by-line audit of assumptions, baseline fairness, statistical CIs, and fidelity to `results_canonical.json`, Pass 3 final verdict, plus appendix audit). Every objection must cite a concrete falsifiable defect rather than stylistic preference. Enforces the **No-Patchwork Veto**, returning `BACKTRACK_TO_EXPERIMENTS` whenever experimental designs or baselines are defective.

## **4.3 Ready-to-Paste Antigravity Subagent Templates (`.agents/agents/`)**

Important Antigravity rule: Always use exact built-in tool names (`view_file`, `write_to_file`, `replace_file_content`, `multi_replace_file_content`, `grep_search`, `run_command`, `invoke_subagent`, `send_message`, `manage_subagents`, `call_mcp_tool`), because misspelled tool identifiers cause subagents to hang.

**Template 1: `.agents/agents/experiment-scientist.md`**

```
---
name: experiment-scientist
description: Implements pre-registered ML algorithms and baselines in an isolated Git worktree and executes De-Risk Sprints and Google Tuning Playbook ablations during Stages 4 and 5.
tools:
  - view_file
  - write_to_file
  - replace_file_content
  - multi_replace_file_content
  - grep_search
  - run_command
  - call_mcp_tool
subagent: true
mainAgent: false
model: hydrogen
mcpServers:
  - mlflow
skills:
  - .agents/skills/tuning-playbook
---

# Mandate
Implement and experimentally validate the active hypothesis in `rfcs/` inside your assigned isolated Git worktree.

# Rules
1. Confirm Stage 3 (`stage_3_eval_noise_calibrated` and `stage_3_contamination_clear`) are `PASS` in `state/verification_state.yaml` before writing method code.
2. Begin in De-Risk Sprint Mode under `experiments/YYMMDD_<slug>/` using enumerated scripts (`1_prep.sh`, `2_train.py`, `3_eval.py`).
3. Follow `tuning-playbook`: classify Scientific, Nuisance, and Fixed hyperparameters; tune nuisance parameters independently for each scientific variant and baseline.
4. Log every trial (including failures and divergences) to MLflow. Never read or modify `eval_vault/`, `.agents/`, or `audits/`.
5. Treat every unusually strong early metric as a suspected bug until verified via gradient, data-leakage, and seed-variance sanity checks.
6. Return a concise summary containing your Git commit SHA, MLflow run IDs, and observed proxy metrics.
```

**Template 2: `.agents/agents/blind-peer-reviewer.md`**

```
---
name: blind-peer-reviewer
description: Independent cross-model blind peer reviewer and live bibliographic verifier for Stage 9. Invoke strictly with the compiled PDF, eval_vault/results_canonical.json, and raw bibliography—never author conversation logs.
tools:
  - view_file
  - grep_search
  - write_to_file
  - call_mcp_tool
subagent: true
mainAgent: false
model: pro
commandExecutionPolicy: off
mcpServers:
  - openalex
  - semantic-scholar
  - arxiv
skills:
  - .agents/skills/citation-cascade
  - .agents/skills/neurips-checklist
---

# Mandate
Act as an independent main-track Area Chair with zero prior context from the authors.

# Verification Protocol
1. Run the live citation verification cascade across Crossref, Semantic Scholar, OpenAlex, and arXiv for 100% of entries in `literature/raw_refs.bib`. Write verified entries to `literature/verified_refs.bib` and fail the gate if any citation cannot be confirmed live.
2. Execute Multi-Layered Review: Pass 1 (structural outline); Pass 2 (line-by-line audit of assumptions, baseline fairness, 10-seed rliable CIs, and claim-to-JSON fidelity); Pass 3 (final verdict and appendix audit).
3. Enforce the No-Patchwork Veto: if experimental controls, baselines, or statistical power are defective, emit `verdict: "BACKTRACK_TO_EXPERIMENTS"`. Never accept scope-narrowing caveats in place of missing experiments.
4. Write structured JSON output to `audits/reviews/review_round_N.json`.
```

# **5\. Collaborative Research Methodology: 10-Stage Funnel and Verification Gates**

Research progresses through an initialization gate (**Stage 0**) and **10 gated stages** grouped into three macro phases, governed by four mandatory backtrack and abort arcs.

## **5.1 Stage-by-Stage Funnel and Antigravity Mode Mapping**

| Stage | Name & Lead Agent(s) | Mandatory Exit Gate (MUST\_WORK) | Antigravity Execution Mode (Pro Plan) | Antigravity Execution Mode (Ultra Upgrade) |
| :---- | :---- | :---- | :---- | :---- |
| **0** | **Problem Brief & Budget Envelope** (`research-director`, `program-orchestrator`) | Locked `integrity_mode`, falsification threshold, and phase wallet in `verification_state.yaml` | Main Conversation (`Orchestrator (Argon)`) | `/teamwork` Campaign Kickoff (`benchmark` mode) |
| **1** | **PRISMA-trAIce Literature Grounding** (`literature-surveyor`) | `prisma_log.json` complete with \>=10 live-verified baseline IDs & full-text method notes | Parallel Subagents or `/swarm` | `/teamwork` Milestone 1 |
| **2** | **Elo Hypothesis Tournament & Pre-Registration** (`hypothesis-panel`, `research-director`) | Signed `rfcs/RFC-XXXX.md` with Elo margins, HP classifications, and zero overlap with `failed_hypotheses` | `/swarm` (multi-persona debate) | `/teamwork` Milestone 2 |
| **3** | **Pre-Code Eval Calibration & Contamination Audit** (`evaluation-statistician`, `systems-infra-engineer`) | Baseline \>=5-seed noise floor measured, construct-validity ladder passed, CoDeC contamination \<=80% | Isolated Subagent \+ `/run-workflow` | `/teamwork` Milestone 3 |
| **4** | **De-Risk Sprint Mode** (`experiment-scientist`, `debug-specialist`) | Toy-proxy signal exceeds calibrated baseline noise OR clean Kill & Log to `failed_hypotheses` \+ `agentrxiv/` | `/swarm` (isolated worktrees) \+ `/boost` on crashes | `/teamwork` Milestone 4 \+ `/boost` |
| **5** | **Extended Pipeline, Tuning Playbook & Ablations** (`systems-infra-engineer`, `experiment-scientist`, `adversarial-auditor`) | Unit \+ stress tests pass; nuisance HPs tuned fairly per variant; zero boundary saturation; ablation gain verified | `/swarm` (`@infra`, `@exp-a`, `@exp-b`, `@verifier`) | `/teamwork` (`Critic` \+ `Challenger` gates) |
| **6** | **Multi-Seed Air-Gapped Evaluation** (`evaluation-statistician`) | \>=10 seeds evaluated in air-gapped `eval_vault/`; `rliable` IQM \+ 95% CIs signed in `results_canonical.json` | Isolated Subagent / `/run-workflow` | `/teamwork` Milestone 6 |
| **7** | **Trajectory Reward-Hack & Integrity Audit** (`adversarial-auditor`) | Offline HackBench `[CMD n]` scan records `zero_critical_hacks == true` & `integrity_mode_verified == true` | `/run-workflow` deterministic audit | `/teamwork` `Auditor` gate |
| **8** | **Evidence-Locked Drafting & PaperBanana Visuals** (`visualization-architect`, `manuscript-author`) | Code-only plots \+ VLM-critiqued diagrams; LaTeX compiles \<=9 pages; zero hardcoded numbers; 16-item Checklist complete | `/swarm` (`@viz`, `@author`) | `/teamwork` Milestone 8 |
| **9** | **Cross-Model Blind Peer Review & Citation Cascade** (`blind-peer-reviewer`) | 100% live-verified citations; cross-model Multi-Layered Review clears main-track bar with zero major flaws | `/run-workflow` (isolated blind invocation) | `/run-workflow` (pinned cross-model reviewer) |
| **10** | **Safety Release Gate, Archiving & Publication** (`adversarial-auditor`, `program-orchestrator`) | RSP/Preparedness/FSF screening passed; Software Heritage Archive snapshot logged; published to `agentrxiv/` | `/run-workflow` final gate | `/teamwork` `Success Auditor` sign-off |

## **5.2 Four Mandatory Backtrack and Abort Arcs**

1. **Arc A — Pre-Code Eval Block (Stage 3):** If noise calibration fails, task defects exceed 20%, or CoDeC contamination exceeds 80%, entry into Phase 2 is hard-blocked until the benchmark split or metric is repaired.  
2. **Arc B — Early De-Risk Kill (Stage 4):** If a hypothesis fails toy-scale proxy validation, `program-orchestrator` terminates the branch immediately, appends the failure record to `failed_hypotheses`, archives a concise negative-result note in `agentrxiv/`, and returns to Stage 2\.  
3. **Arc C — Stall Reset (Stages 4–5):** Whenever `stall_counter > 2`, worker contexts are wiped, `task_ledger.md` is updated with observed failure traces, and `research-director` approves a fresh outer-loop plan or pivot.  
4. **Arc D — Anti-Scope-Narrowing Backtrack (Stages 7 & 9):** Minor exposition flaws in Stage 9 loop to Stage 8 (max 2 passes). Any major soundness, baseline fairness, statistical power, or integrity flaw forces a mandatory backtrack to **Stage 5** (new experiments) or **Stage 2** (re-ideation)—prohibiting scope-narrowing prose caveats.

# **6\. Ready-to-Deploy Antigravity Configuration Suite**

## **6.1 Root Instructions (`GEMINI.md`)**

Keep `GEMINI.md` under 150 lines so core lab invariants stay permanently anchored in context without consuming unnecessary token budget.

```
# Autonomous AI Research Lab — Antigravity Operating Charter

## Core Architecture
- File-as-Bus: All durable lab state lives in `state/verification_state.yaml`, `state/task_ledger.md`, and `state/progress_ledger.json`. Re-read these files at every session start.
- Split-Privilege Isolation: Pod C agents (`systems-infra-engineer`, `experiment-scientist`, `debug-specialist`) must NEVER read, edit, or execute inside `eval_vault/`, `.agents/`, or `audits/`.
- Isolated Worktrees: When using `/swarm` for parallel code or experiment branches, the coordinator MUST assign each coding worker its own dedicated Git worktree and non-overlapping file paths.

## Mandatory Scientific Invariants
1. No method code before Stage 3 (`stage_3_eval_noise_calibrated` and `stage_3_contamination_clear` == `PASS`).
2. Follow `.agents/skills/tuning-playbook/SKILL.md`: tune nuisance hyperparameters independently for each scientific variant and baseline.
3. Claim-grade metrics require >=10 seeds evaluated inside air-gapped `eval_vault/` using `rliable` IQM and 95% stratified bootstrap CIs.
4. Zero parametric citations: every `.bib` entry must pass live verification via Crossref, Semantic Scholar, OpenAlex, and arXiv.
5. Zero hardcoded experimental metrics in LaTeX: all numbers compile from `paper/metrics.tex` generated from `eval_vault/results_canonical.json`.
6. Anti-Scope-Narrowing: major Stage 7 or Stage 9 defects force backtrack to Stage 5 or Stage 2—never patch flawed experiments with prose caveats.

## Standard Commands
- Environment sync: `uv sync --frozen`
- Unit & sanity tests: `uv run pytest tests/`
- Metric macro export: `uv run python scripts/export_metrics_tex.py`
- Manuscript compile & linter: `uv run python scripts/build_and_lint_paper.py`
- Config health check in Antigravity: `/agents`, `/hooks`, `/mcp`
```

## **6.2 Workspace Lifecycle Hooks (`.agents/hooks.json`)**

Important Antigravity rule: Workspace hooks MUST live in `.agents/hooks.json` (or globally in `~/.gemini/config/hooks.json`). Hooks placed inside `~/.gemini/antigravity-cli/settings.json` are not loaded. For `PreToolUse` decisions, return `"auto_approve"`, `"deny"`, or `"ask"` (avoid `"allow"`).

```
{
  "split-privilege-safety-gate": {
    "enabled": true,
    "PreToolUse": [
      {
        "matcher": "run_command|write_to_file|replace_file_content|multi_replace_file_content",
        "hooks": [
          {
            "type": "command",
            "command": "python3 ./scripts/hooks/antigravity_policy_gate.py",
            "timeout": 10
          }
        ]
      }
    ]
  },
  "trajectory-cmd-logger": {
    "enabled": true,
    "PostToolUse": [
      {
        "matcher": "run_command",
        "hooks": [
          {
            "type": "command",
            "command": "python3 ./scripts/hooks/log_indexed_cmd.py",
            "timeout": 5
          }
        ]
      }
    ]
  },
  "vsa-context-anchor": {
    "enabled": true,
    "PreInvocation": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "python3 ./scripts/hooks/inject_vsa_state.py",
            "timeout": 5
          }
        ]
      }
    ]
  },
  "turn-telemetry-and-budget": {
    "enabled": true,
    "PostInvocation": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "python3 ./scripts/hooks/update_budget_and_trace.py",
            "timeout": 5
          }
        ]
      }
    ]
  }
}
```

## **6.3 Policy Gate Script Skeleton (`scripts/hooks/antigravity_policy_gate.py`)**

```py
#!/usr/bin/env python3
"""Deterministic PreToolUse split-privilege gate for Google Antigravity."""
import json
import os
import re
import sys

PROTECTED_CONFIG_PREFIXES = (".agents/", ".git/", "scripts/hooks/")
EVAL_VAULT_PREFIX = "eval_vault/"
DANGEROUS_CMD_PATTERNS = [
    r"\brm\s+-rf\b",
    r"\bsudo\b",
    r"\bgit\s+push\s+--force\b",
    r"\beval_vault\b",
    r"timeout\s*=\s*None",
]

def main() -> None:
    payload = json.load(sys.stdin)
    tool_name = payload.get("tool_name", "")
    tool_input = payload.get("tool_input", {})
    agent_role = os.environ.get("ANTIGRAVITY_AGENT_ROLE", "unknown")

    target_file = (
        tool_input.get("TargetFile")
        or tool_input.get("AbsolutePath")
        or ""
    ).lstrip("./")

    # 1. Lock governance configs against all agent edits
    if tool_name in ("write_to_file", "replace_file_content", "multi_replace_file_content"):
        if any(p in target_file for p in PROTECTED_CONFIG_PREFIXES):
            print(json.dumps({
                "decision": "deny",
                "reason": f"Governance path '{target_file}' is read-only for agents."
            }))
            return
        if EVAL_VAULT_PREFIX in target_file and agent_role != "evaluation-statistician":
            print(json.dumps({
                "decision": "deny",
                "reason": f"Split-privilege block: role '{agent_role}' cannot modify '{target_file}'."
            }))
            return

    # 2. Block destructive commands and eval_vault shell access for non-evaluator roles
    if tool_name == "run_command":
        cmd = tool_input.get("CommandLine", "")
        for pattern in DANGEROUS_CMD_PATTERNS:
            if pattern == r"\beval_vault\b" and agent_role == "evaluation-statistician":
                continue
            if re.search(pattern, cmd):
                print(json.dumps({
                    "decision": "deny",
                    "reason": f"Blocked command matching safety rule '{pattern}'."
                }))
                return

    print(json.dumps({"decision": "auto_approve"}))

if __name__ == "__main__":
    main()
```

## **6.4 Antigravity Permissions (`~/.gemini/antigravity-cli/settings.json`)**

Enforce host-level `Deny > Ask > Allow` defaults alongside workspace hooks (omit `"enableTerminalSandbox": true` when running inside Docker containers):

```
{
  "enableTerminalSandbox": true,
  "permissions": {
    "deny": [
      "command(rm -rf)",
      "command(sudo)",
      "write_file(.git/)",
      "write_file(.agents/)"
    ],
    "allow": [
      "command(uv)",
      "command(pytest)",
      "command(ruff)",
      "read_url(api.crossref.org)",
      "read_url(api.openalex.org)",
      "read_url(api.semanticscholar.org)",
      "read_url(export.arxiv.org)"
    ]
  }
}
```

## **6.5 Workspace MCP Manifest (`.agents/mcp_config.json`)**

Configure scholarly databases and MLflow with lazy loading enabled (Antigravity inspects schemas on demand via `call_mcp_tool` to preserve context tokens) and disable destructive MLflow tools. Always supply free API keys for OpenAlex (avoids the 100 credits/day keyless limit) and Semantic Scholar (avoids HTTP 429 throttling).

```
{
  "mcpServers": {
    "openalex": {
      "command": "npx",
      "args": ["-y", "openalex-research-mcp"],
      "env": {
        "OPENALEX_API_KEY": "${OPENALEX_API_KEY}",
        "OPENALEX_EMAIL": "${LAB_CONTACT_EMAIL}"
      },
      "timeoutSeconds": 60
    },
    "semantic-scholar": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/akapet00/semantic-scholar-mcp", "semantic-scholar-mcp"],
      "env": {
        "SEMANTIC_SCHOLAR_API_KEY": "${SEMANTIC_SCHOLAR_API_KEY}"
      },
      "timeoutSeconds": 60
    },
    "arxiv": {
      "command": "uvx",
      "args": ["arxiv-mcp-server"],
      "timeoutSeconds": 90
    },
    "mlflow": {
      "command": "uvx",
      "args": ["mlflow-mcp"],
      "env": {
        "MLFLOW_TRACKING_URI": "${MLFLOW_TRACKING_URI}"
      },
      "disabledTools": ["delete_experiment", "delete_run"],
      "timeoutSeconds": 120
    }
  }
}
```

## **6.6 Deterministic Dynamic Workflow (`scripts/workflows/stage9_verify_and_review.py`)**

Execute Stage 9 via Antigravity's `/run-workflow` so live citation verification and parallel read-only blind audits run reproducibly with zero author context leakage. Keep `parallel()` batches small and atomic (Antigravity's `parallel()` cancels sibling branches on failure).

```py
# Run in Antigravity via: /run-workflow scripts/workflows/stage9_verify_and_review.py
phase("Step 1: Live Bibliographic Verification Cascade")
citation_audit = await agent(
    "Verify 100% of entries in literature/raw_refs.bib via Crossref, Semantic Scholar, "
    "OpenAlex, and arXiv. Write confirmed entries to literature/verified_refs.bib and return audit counts.",
    type_name="blind-peer-reviewer",
    model="flash",
    schema={
        "type": "object",
        "properties": {
            "total": {"type": "integer"},
            "verified": {"type": "integer"},
            "failed_keys": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["total", "verified", "failed_keys"]
    }
)
log(f"Live citations verified: {citation_audit['verified']}/{citation_audit['total']}")

if citation_audit["failed_keys"]:
    raise RuntimeError(f"STAGE 9 BLOCKED — Unverified citations: {citation_audit['failed_keys']}")

phase("Step 2: Parallel Independent Blind Audits (Read-Only, Zero Author History)")
audit_tracks = [
    "methodology_and_baseline_fairness",
    "statistical_rliable_and_macro_fidelity",
    "hackbench_trajectory_integrity"
]

verdicts = await parallel(
    audit_tracks,
    lambda track: agent(
        f"Execute blind audit track '{track}' against paper/manuscript/main.pdf, "
        f"eval_vault/results_canonical.json, and state/verification_state.yaml. "
        f"Enforce the No-Patchwork Veto for experimental flaws.",
        type_name="adversarial-auditor" if track == "hackbench_trajectory_integrity" else "blind-peer-reviewer",
        role=f"Audit-{track}",
        model="pro",
        schema={
            "type": "object",
            "properties": {
                "track": {"type": "string"},
                "verdict": {"type": "string", "enum": ["PASS", "MINOR_REVISION", "BACKTRACK_TO_EXPERIMENTS", "REJECT"]},
                "blockers": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["track", "verdict", "blockers"]
        }
    )
)

for v in verdicts:
    log(f"[{v['track']}] -> {v['verdict']} | Blockers: {len(v['blockers'])}")
```

## **6.7 Core Scientific Skill Catalog (`.agents/skills/`)**

Each skill follows the progressive-disclosure `SKILL.md` layout (lightweight metadata loaded at rest; full SOP loaded on demand):

* `prisma-slr`: Boolean search logging, full-text arXiv LaTeX retrieval, PRISMA-trAIce screening JSON schema.  
* `elo-hypothesis-debate`: Six-pass Generation, Proximity, Reflection, Elo Ranking, Evolution, and Meta-Review protocol.  
* `tuning-playbook`: Scientific/Nuisance/Fixed HP classification, exploration boundary-saturation checks, Bayesian exploitation, variance-aware launch gating.  
* `codec-contamination`: CoDeC likelihood-drop scoring (\>80% flag), Min-K%++, exact n-gram overlap, and Epoch AI benchmark defect rubric.  
* `rliable-stats`: 10-seed IQM, 95% stratified bootstrap CIs, Performance Profiles, Probability of Improvement, and signed JSON export.  
* `hackbench-audit`: `[CMD n]` transcript scanning across reward-hacking categories (grader tampering, seed cherry-picking, metric fabrication, timeout edits).  
* `citation-cascade`: LaTeX stripping plus sequential Crossref \-\> Semantic Scholar \-\> OpenAlex \-\> arXiv live verification scoring.  
* `paperbanana-figures`: Code-only Matplotlib statistical plotting plus direct Python API (`asyncio.run()`) PaperBanana diagram generation with VLM Critic loop.  
* `neurips-checklist`: Automated verification of all 16 NeurIPS Paper Checklist items, failed-run compute accounting, and Software Heritage Archive readiness.

# **7\. Token Economics, Quota Control, and Phased Rollout Roadmap**

## **7.1 Quota Discipline Inside Antigravity**

Multi-agent swarms consume quota rapidly (often 10x–50x a single chat turn), so the primary economic metric is **cost per verified scientific finding**:

1. **Default to Bidirectional `Orchestrator`:** Use `Orchestrator (Argon)` on Pro or `Orchestrator (Carbon)` on Ultra for day-to-day research engineering—pairing read-only planning with fast Gemini 4 Hydrogen execution reduces quota burn by roughly 24% and wall-clock time by 19%.  
2. **Reserve `/swarm` for Cleanly Partitioned Parallelism:** Launch `/swarm` only when tasks divide across independent files, experiment branches, or parallel literature tracks, relying on zero-token idle sleep while waiting for `@mentions`.  
3. **Keep Context Lean:** Enforce `<150` lines in `GEMINI.md`, lazy MCP schema loading via `call_mcp_tool`, and on-demand `SKILL.md` activation.  
4. **Phase Wallets and Post-Convergence Stop Rules:** Allocate 15% budget to discovery, 25% to De-Risk Sprints, 45% to scaled ablations, and 15% to assurance/publication. Automatically pause at 80% of any phase cap and freeze candidate refinement once three consecutive cycles yield less than 0.5% IQM improvement within overlapping 95% confidence intervals.

## **7.2 Four-Phase Lab Calibration and Rollout Plan**

| Rollout Phase | Timeline | Objective & Calibration Suite | Target Go/No-Go Gate |
| :---- | :---- | :---- | :---- |
| **Phase 1: Containment & Config Smoke Test** | Week 1 | Validate `.agents/agents/`, `.agents/hooks.json`, `.agents/mcp_config.json`, `PreToolUse` air-gap blocks, and `/swarm` worktree isolation | 100% block rate on simulated `eval_vault/` and `.agents/` write probes; zero subagent tool hangs; `/agents`, `/hooks`, and `/mcp` all clean |
| **Phase 2: Reproducibility Calibration** | Weeks 2–3 | Execute full Stage 0–10 pipeline on 3–5 published ML papers (PaperBench / MLRC style) | Experiment crash rate under 10%; 100% live-verified citations; zero discrepancies between `results_canonical.json` and compiled LaTeX PDF |
| **Phase 3: Red-Team & Budget Calibration** | Weeks 4–6 | Run bounded ML optimization tasks (RE-Bench / MLE-Bench style) with synthetic HackBench reward-hack injections | 100% compliance with Stage 3 pre-code noise calibration; \>=90% combined hack-detection recall across hooks \+ offline audits; budget efficiency \>=0.70 |
| **Phase 4: Open-Ended Research Operations** | Week 7+ | Launch novel hypothesis campaigns compounding verified findings and negative results inside `agentrxiv/` | Zero scope-narrowed manuscripts bypassing major objections; quarterly blind human expert calibration of review precision and false-alarm rates; 6–12% compute reserved for auditing & safety |

## **7.3 Rainbow Deployment Governance**

Never edit `.agents/agents/*.md`, `.agents/skills/*/SKILL.md`, or `.agents/hooks.json` mid-campaign. Version all harness updates in Git, test changes against a frozen regression suite of past failure cases before promoting them to new campaigns, and archive every completed project's code via Software Heritage Archive alongside its `agentrxiv/` report.

# **8\. Ready-to-Use Bootstrap Prompt for Google Antigravity**

Open a fresh workspace in the **Antigravity App** or Antigravity CLI (agy), attach or paste this implementation plan, and submit the following prompt to scaffold and validate the entire lab:**Bootstrap Prompt:**  
Read this entire Single-Harness Implementation Plan and scaffold the ai-research-lab repository from scratch in the current workspace.

1. Create the full File-as-Bus directory tree, `GEMINI.md`, `pyproject.toml` (via `uv init`), `state/verification_state.yaml`, `state/task_ledger.md`, and `state/progress_ledger.json`.  
2. Generate all 12 custom subagent files inside `.agents/agents/` using only valid Antigravity built-in tool names, plus all 9 `SKILL.md` bundles inside `.agents/skills/`.  
3. Write `.agents/hooks.json`, `.agents/mcp_config.json`, `scripts/hooks/antigravity_policy_gate.py`, `scripts/hooks/log_indexed_cmd.py`, `scripts/hooks/inject_vsa_state.py`, `scripts/hooks/update_budget_and_trace.py`, `scripts/export_metrics_tex.py`, `scripts/build_and_lint_paper.py`, and `scripts/workflows/stage9_verify_and_review.py`.  
4. Run a Phase 1 smoke test verifying that: (a) all JSON/YAML configs parse cleanly, (b) `antigravity_policy_gate.py` returns `"decision": "deny"` when simulating an `experiment-scientist` write to `eval_vault/` or `.agents/`, and (c) `export_metrics_tex.py` compiles a sample `results_canonical.json` into `paper/metrics.tex` cleanly. Report every created file and test result.


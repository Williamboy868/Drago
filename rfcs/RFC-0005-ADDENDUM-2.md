# RFC-0005 Addendum 2: pre-registered build rules for assembly, training and hub storage (dated amendment)

- Author: research-director. Date: 2026-12-25. Amends `rfcs/RFC-0005.md` under its header rule. RFC-0005.md and ADDENDUM-1 are unchanged.
- **Scope:** RFC 4.1, 4.5, 4.6, 4.7, 4.8, 4.9, 5.2, 5.3, 6, as implemented in `src/drago_sft/assemble.py`, `decontam.py`, `packing.py`,
  `train.py`, `evaluate.py` and `configs/train/sft_rfc0005.yaml` (read, not edited, by the director).
- **When it applies.** Assembly (`drago_sft.assemble`) has not run. B1a MT is running, and no MT output, duplicate count, spot-check
  rating, training, dev or acceptance output has been seen. Every rule here is fixed **before** the 27 Dec spot-check result is known and
  before the first assembly. The code changes in R1, R2, R3(b, f, j) and R4 are made, tests pass and the notebooks are rebuilt before the
  assembly notebook runs. If the assembly runs before they are in, its output is not used (rebuild with the rules here; the mixture is not
  frozen until it passes).
- **Failed-hypotheses check (H2-D15-DECAY-AKAN).** Target uniqueness (4.6), at most 2 views, single-use replay and the uniform shuffle are
  all **kept unchanged**. A request to allow duplicate Twi targets is refused (R2). No ruling up-weights Akan replay or any stratum. **Zero overlap.**
- **Classes:** unchanged. Scientific: none. Nuisance: peak LR only. Everything here is a Fixed data or engineering rule.
- **Anti-scope-narrowing.** No acceptance check (S1-S5, T1-T4), threshold or prediction is loosened by this addendum. R1 replaces two build
  checks that cannot be met by construction in USER-ONLY mode. R2 lowers one build-time share floor only at a pre-registered step of a
  fixed ladder. Both are data-construction rules, not claim rules.

---

## R1. USER-ONLY mode: replacement build checks (pre-registered)

**Why the RFC checks cannot hold.** In USER-ONLY, RFC 4.5 drops the Twi and CS chat strata and cuts every Twi/CS tool item after its
first call turn. A no-call, no-fit or clarify item has a Twi assistant text turn and no call before it, so `cut_after_call` removes it.
Therefore the Twi+CS no-call share is 0 by construction, and the Twi+CS token share falls to about 8-12% [E] (only cut call items
remain), under the 22% floor. The multi-turn, sequential and error features also cannot survive a cut after the first call.

**Amendment name.** `USER_ONLY_AMENDMENT = "RFC-0005-ADDENDUM-2/R1"`. The build accepts exactly this string. Any other non-empty value
is a stop. The build report records the string and this file's sha256 (passed by the orchestrator as `--user-only-amendment-sha`).

**Checks in USER-ONLY** (all others in 4.1 stay as written):

| # | Check | Rule | On a miss |
|---|---|---|---|
| U1 | No Twi assistant text | `twi_chat` and `cs_chat` have 0 items; every assistant turn in `twi_tool` and `cs_tool` is a call turn (no `content`) | **stop** (pipeline defect) |
| U2 | Twi+CS no-call share | not checked; must equal 0.000 and is reported as "0 by construction (USER-ONLY)" | U1 covers it |
| U3 | Pooled no-call share | over **all** tool items (EN + cut Twi/CS), no-call + no-fit + clarify share at least 0.17. Enforced, not merely checked: if needed, Twi/CS cut call items are removed in descending `stable_hash("uo-cap", 1301, id)` order until it holds. Cap = floor(n_nocall_EN / 0.17) - n_EN_tool | never a stop (deterministic cap) |
| U4 | Twi+CS token share | reported. Floor **0.05** as a defect guard only | below 0.05: **stop** (pipeline defect) |
| U5 | Twi/CS cut call items | reported against 3,000 [E: about 5,500-6,300 at current yields] | below 3,000: **not a stop**; recorded; T2 Twi+CS predicted likelier to FAIL |
| U6 | Multi-turn (10%), sequential (5%), error (5% of call items) | computed over **EN tool items only** (EN strata are unchanged by the mode); pooled values reported | stop, as in FULL (with the R2 ladder step S) |
| U7 | EN no-call 20-30%, schemas, chat reply lengths, replay 8% and 50/50 | unchanged | unchanged |

**Not changed in USER-ONLY:** the P1 replay Akan share stays 50% of replay tokens (no compensating up-weight; that would be a new recipe
and touches the failed-hypothesis repetition rules). Dev split (300 Twi+CS items, including no-call and clarify) is unchanged. The 25 Twi
dev chat prompts are still reserved (R3 b), because they are user turns, not targets.

**Pre-registered predictions for USER-ONLY [E]** (in addition to RFC 4.5: S4 Twi and S5 likely FAIL):
- Spurious calls on Twi/CS no-call items rise, because every Twi/CS training item ends in a call. T3 is pooled, so T3 FAIL risk rises
  but is not predicted as a certain FAIL: P(T3 pass | USER-ONLY) about 0.45.
- T2 Twi+CS: P(pass) about 0.35. T1 unaffected.
- All checks run and are reported as they fall. Nothing is dropped or re-thresholded.

**Code instructions (systems-infra-engineer, `src/drago_sft/assemble.py`):**
1. `share_failures(sh, mt_mode, user_only_amendment, ...)`: delete the `waived` branch. In USER_ONLY, stop unless
   `user_only_amendment == "RFC-0005-ADDENDUM-2/R1"`; then apply U1, U4, U6 (EN-only features) and U7; skip the FULL Twi+CS band checks.
2. `shares()`: add `multi_turn_share_en`, `sequential_share_en`, `error_share_of_call_items_en`, `nocall_share_pooled`,
   `twi_cs_cut_call_items`, and a `user_only_assistant_text_turns` count (must be 0).
3. After `select_group(... TWI_TOOL ...)` and `select_group(... EN_TOOL ...)`, in USER_ONLY only, apply the U3 cap. Record items removed.
4. Fix the dev chat reservation order (R3 b).
5. Tests (`tests/test_sft_assemble.py`): USER_ONLY with the right string passes on a synthetic pool; with a wrong string stops; a Twi
   item with a text turn left after the cut stops (U1); U3 cap removes exactly the computed number; U5 below 3,000 does not stop.

---

## R2. Duplicate Twi targets and the Twi+CS no-call floor: fixed fallback ladder (FULL mode)

**Risk.** Programmatic no-fit and clarify replies come from small frame sets (`generator.py`: NOFIT 6x4x3 and CLAR 6x4x3 frames, with
`{act}` and `{label}` slots). NLLB may map many distinct English replies to one Twi string. Uniqueness then removes many no-fit and clarify
items, and the Twi+CS no-call share can fall under 0.20.

**Refused options.**
- **Allowing duplicates up to k:** refused. Target uniqueness is a hard consequence rule of failed hypothesis H2-D15-DECAY-AKAN (RFC 1, 4.6).
  Relaxing it would reopen a falsified premise.
- **More template variety:** refused for this campaign. B1a MT is already running. Adding MT input needs a new GPU pass and breaks the
  EN/Twi pairing record. It is a recommended change for any later SFT (RFC-0006 or later), not for RFC-0005.

**Ladder.** Applied by code, in order, stopping at the first step that meets the floor. No human or agent choice is involved. The
build report records `twi_nocall_ladder_step` (0-4) and the class counts at each step.

| Step | Action | Floor after the step |
|---|---|---|
| 0 | As built: uniqueness over the whole Twi/CS pool **before** sampling (confirmed), then `select_group` at 8/7/7% | 0.20-0.30 |
| 1 | **Cross-class substitution** inside the no-call group: a class shortfall is filled from the spare de-duplicated items of the other two classes (fill order no_call, no_fit, clarify; within a class by `stable_hash("select", 1301, id)`), keeping the group total at 22% and **each class at least 4%** of the group's tool items | 0.20 |
| 2 | **Shrink Twi/CS call items** (lowest priority first by the same hash; the sequential/multi/error "kept first" items are removed last) until the group share is 0.22, **only while** the Twi+CS token share stays at least 0.24 and Twi/CS tool items stay at least 5,000. The removed call items are not refilled | 0.20 |
| 3 | **Lower floor:** the Twi+CS no-call floor becomes **0.15**, each class at least 3%. Recorded in the build report as `ADDENDUM-2/R2 step 3` and in the paper's data section | 0.15 |
| 4 | Below 0.15 after step 3: **stop** as a pipeline defect (likely MT collapse). debug-specialist inspects counts only. The fix may change code bugs, never this ladder | n/a |

Step 2 can lower the Twi+CS token share. The FULL band 0.22-0.35 still applies after the ladder. A token-share miss after step 2 is not
possible by its guard. A token-share miss for another reason stops the build as in RFC 4.1.

**Pre-registered prediction [E].** P(step 0 suffices) about 0.5; P(step 3 reached) about 0.15. At step 3, Twi+CS spurious-call rate on
dev is predicted higher, and T3 risk rises slightly (T3 is pooled). No acceptance check changes.

**Structural floors (sequential 5%, multi-turn 10%, error 5% of call items).** Step S, applied before the stop:
- Raise the "kept first" fractions in `select_group` **for `en_tool_prog` only** (gold exact by construction), in steps of +0.02 from
  the current 0.08 / 0.18 / 0.08, up to 2x each (0.16 / 0.36 / 0.16). Each step re-runs the share computation.
- Still missed: stop. Public, teacher and Twi/CS strata are not touched by step S.

**Call JSON and uniqueness (confirmation).** The 4.6 uniqueness rule applies to Twi assistant **text** turns. Call turns (JSON, English
keys) are exempt. The build report counts exact-duplicate call JSONs among Twi/CS items, for information.

**Code instructions (`assemble.py`):** implement the ladder as `fill_twi_nocall(pools, targets, token_lengths) -> (mix, ladder_report)`
replacing the Twi/CS `select_group` call, implement step S as a parameter of `select_group`, and pass the step-3 floor to
`share_failures`. Tests: synthetic pools with heavy duplicates that end at each of steps 0, 1, 2, 3 and 4 (stop); a pool where the step-2
guard binds; step S raising sequential from under 5% to over 5%.

---

## R3. Implementer choices where the RFC is silent

**(a) Fixed system text not 13-gram scanned: CONFIRMED, narrowed.**
- Exempt only exact members of the frozen set: the default `system_text`, the 20 frozen paraphrases, and the literal `# Tools` line.
  Remove those exact strings before scanning. **Do not** skip the system turn as a whole.
- Tool specs in the system turn are still scanned (tool identity and description 13-grams), and so is any other system text (for example
  a public set's own system prompt). If the code currently skips the whole system turn, change it. Test: a public item whose system text
  holds a blocklisted 13-gram is removed.

**(b) 25 EN + 25 Twi dev chat prompts reserved from the chat pools: CONFIRMED, with one fix.**
- Only the first user turn is kept. The source and its EN original are excluded from training (as implemented).
- **Fix:** in USER_ONLY the `twi_chat` stratum is removed before the reservation, so 0 Twi prompts would be reserved and B2-c
  (`eot["n"] == 50`) would fail. Reserve the dev chat prompts **before** the USER_ONLY drop. The record must carry the Twi user turn only.
  Test it.
- Twi dev chat prompts are NLLB output. They are dev, not acceptance, and are never reported as Twi chat quality.

**(c) EN dev refill with programmatic items; Twi/CS shortfall stops: CONFIRMED, with a fixed tolerance.**
- EN refills are reported by class.
- Twi/CS: a shortfall of at most 20% in any (group, class) cell does **not** stop; the dev split proceeds with what remains, and the
  build report records the actual counts. The 5.4 tie rule stays "fewer than 3 call-needed dev items" in absolute terms. Over 20% in any
  cell: stop (defect). This removes a post-hoc choice if decontam hits are a little above the B1a margin.

**(d) Clarify reported separately; spurious-call rate includes clarify: CONFIRMED.**
- A call at the first assistant turn of a clarify item is a spurious call. This matches 3.5(d).
- Dev uses the scorer code that the statistician seals for set T (5.3). The sealed harness sha is printed with the dev metrics. If the
  sealed T3 clarify definition differs from the dev implementation, dev reports the sealed definition as well.
- Selection (5.4) uses only pooled tool+argument exact match on call-needed items, so this choice cannot move selection.

**(e) F2 baseline output cut at the first further role line: CONFIRMED.**
- This is the plain-text equivalent of stop id 12. Without it, F2 would be penalised for having no end-of-turn token. That would be
  unequal nuisance treatment (tuning-playbook).
- Rule, fixed now: cut the decoded text at the first line, after the generated text begins, that matches
  `^\s*(System|User|Assistant|Tool result):`. Then parse the call from the first `<tool_call>...</tool_call>` before the cut.
  Identical on dev and on set T. Generation may stop early on detection; greedy output before the cut does not change.

**(f) P1 English replay from one shard per English stratum, maths strata included: maths CONFIRMED; draw weighting CORRECTED.**
- **Maths text in replay is fine.** The 2026-12-24 decision removed maths as a *capability* and as SFT tasks (non-goal 1.1, filter 4.4).
  Replay has a different purpose: to keep the pretraining distribution, which included maths text, so that S2 (EN test loss, BLiMP)
  measures forgetting fairly. Removing maths from replay would shift the replay distribution away from the base model's distribution.
  Replay text is never formatted as a task. No up-weighting.
- **Correction (code change).** Loading one shard per English stratum and drawing by document hash gives each stratum about equal
  weight. Small strata would then be up-weighted relative to the main run, which breaks 4.7 ("No stratum is up-weighted").
  Instruction (`assemble.py`, `replay_candidates` / `draw_replay`, `fetch_replay_inputs`):
  1. EN replay tokens per epoch are split across English strata in proportion to each stratum's **token share of English in the main
     run's loaded plan** (s1 + s1a, after skip list A and load-time exclusions; read from the manifests, not hard-coded).
  2. Within a stratum, draw by `stable_hash("replay", 1301, ...)` as now. Each document is used once over both epochs.
  3. If a stratum's loaded shard cannot supply its quota for both epochs, fetch more shards of that stratum.
  4. The build report gives the replay share vs plan share per English stratum. Each must lie within ±10% relative, or ±0.5 pt absolute
     for strata under 5% of English. A miss stops the build.
  5. Akan (all shards loaded) is unchanged.

**(g) Shuffle stratified per stratum: CONFIRMED.**
- An even spread of each stratum over the epoch is a stronger form of "strata interleaved uniformly" and meets the quarter check.
- Conditions: a new permutation per epoch (seed, epoch), as in `epoch_order`. The two views of a Twi/CS item stay in different epochs.
  The P5 quarter check runs on the **packed step schedule**, not on the pre-pack order.

**(h) First-fit packing over the newest 512 open windows: CONFIRMED.**
- The bound limits how far an item moves from its shuffled position (about 8 steps of 64 windows, about 3% of an epoch). This keeps
  4.8's intent.
- Conditions: pack each epoch on its own (no item crosses an epoch). No conversation is split. Replay pieces fill gaps and are each used
  once. Report the fill ratio. P10 uses the real window count.

**(i) Pretraining z-loss kept on target tokens: CONFIRMED.**
- It is part of the objective as pretrained, so it is a Fixed hyperparameter. The coefficient is copied from the pretraining config and
  printed in the pre-launch printout and run manifest.
- It uses the same loss mask as the cross-entropy.
- **Every reported or decision loss is cross-entropy only, with no z-term:** EN and T_clean val loss for 5.4 eligibility (base and SFT
  computed by the same code), dev loss per stratum, the 5.5 drawn-piece losses, B2-b and S1. Test: the eligibility function reads `ce`,
  not `loss`.

**(j) Batched greedy decoder for dev and baseline arms: CONFIRMED, with a tie test.**
- Allowed for dev (5.3, 5.4) and for the section 6 baseline dev arms.
- **Set T (B5):** the base floor and the SFT model use the **same** decoder, the one the statistician seals (8.2). If that is
  `batched_greedy`, its sha is sealed.
- **Tie test (code change, run in B2 and in the baseline dev block):** run 32 dev prompts with both `batched_greedy` and `generate_chat`
  (greedy) on GPU. Report the share of identical outputs. For each divergence, report the reference decoder's top-1 minus top-2 logit gap
  at the first differing position. A divergence with gap > 0.05 is a bug, not a tie: stop. Ties (gap ≤ 0.05) are reported.
- The existing fp32 CPU equality test, with left padding of mixed prompt lengths, stays mandatory.

---

## R4. Hub storage and checkpoint retention

**Sizes [E].** 138M: fp32 weights about 0.55 GB, resume state (weights + AdamW moments) about 1.7 GB. 48M: about 0.2 and 0.6 GB. Free
private storage is about 26 GB of the 100 GB cap. Uploads as currently planned: B2 1.5 + B3 12 + B4 8 = 21.5 GB, which leaves about
4.5 GB (4.5%). That margin is too small.

**Rule.**
1. **Free-space floor:** private storage free must stay at least **10 GB** at all times. Pre-launch check (added to P10): projected peak
   uploads of the block + 10 GB ≤ free storage. A miss means the block does not launch. Free storage is the human's settings-page figure,
   read once before B2 and again before B3. infra also prints the sum of file sizes of the namespace's private repos via `HfApi` as a cross-check.
2. **Rolling resume slot:** at most **one** resume state per run on the hub. Upload the new one, verify its remote sha256, then delete the
   previous one. Local retention (`CheckpointManager(..., 2)`) is unchanged. The 30-minute save rule (5.2) is unchanged.
3. **After a run ends:** once the final weights are uploaded with the remote sha verified and `result.json` is uploaded, delete **all** of
   that run's resume states. This includes the model-of-record run: no resumption is planned, and B4 starts from the base model.
4. **Keep:** the final fp32 weights of **every** run (B2, all three B3 runs, B4), plus `log.jsonl`, `result.json` and `dev_rows.json`.
   Non-selected B3 finals are needed for the Stage 7 audit of the selection rule (about 1.1 GB together). Their deletion is decided only
   at Stage 10, by the human.
5. **Never touched:** anything under the pretraining prefixes (`train/d138-main-a/`, `train/dp-s3nf-nf1101/`), the base model, and the data
   pools and mixture.
6. **Expected footprint after the campaign:** about 3 GB retained. Peak transient about 2 x 1.7 GB per B3 run. Free storage stays about 20 GB.
7. **Whether deletion frees storage.** Deleting a file in a new commit may not free LFS storage that history still references. On B2, infra
   records the free-storage figure before and after deleting B2's resume states.
   - If storage is freed, the rules above stand.
   - If not, free it with `HfApi.permanently_delete_lfs_files` **restricted to SFT resume-state paths of this campaign**, never a history
     squash of the data repo. If that is unavailable: B4 runs with resume uploads **off** (finals only; a crash loses the optional B4 run).
     B3 stays at worst 12 GB, which leaves about 12.5 GB free, above the floor.
8. **Approval.** Hub deletion is permanent. As on 2026-12-24 for the main-run resume checkpoints, the orchestrator asks the human once to
   approve rules 2, 3 and 7 before B2. Until approved, no deletion runs. B4 then runs with resume uploads off if the floor in rule 1 would be breached.

**Code instructions (`src/drago_sft/train.py`, via `drago_train.ckpt`):** add a remote-keep parameter (`remote_keep=1`) to the
upload path; after the final upload and sha check, call a `prune_resume(prefix)` that lists and deletes `checkpoints/` files under the
run prefix only (guarded: refuses any path outside `prefix + "checkpoints/"`); add `--no-resume-upload`. Tests: the guard refuses a
pretraining path; `remote_keep=1` leaves one state after three saves (mock backend).

---

## Files written
- `rfcs/RFC-0005-ADDENDUM-2.md` (this file).

## Hand-off
- Orchestrator: record this file's sha256 in the audit_log before dispatching the code changes in R1, R2, R3 (a, b, c, f, j) and R4.
- Orchestrator: ask the human to approve the R4 deletion rules (2, 3, 7) before B2, and to read the free-storage figure.
- Statistician (via orchestrator): note R3 (d) and (j). The sealed harness defines T3 clarify and the set T decoder; dev follows it.

## Open questions for the human
1. **Hub deletion (R4):** may the lab permanently delete SFT **resume states** (never final weights, never pretraining checkpoints) as
   described, including LFS purge of those paths if a plain delete does not free storage?
2. **Free storage:** please read the private-storage figure on your Hugging Face settings page before B2 and again before B3.

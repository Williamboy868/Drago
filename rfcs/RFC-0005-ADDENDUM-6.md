# RFC-0005 Addendum 6: remedies for the three build-share misses in the assembly dry run (dated amendment)

- Author: research-director. Date: 2026-12-25. Amends `rfcs/RFC-0005.md` section 4.1 (build-time share checks, as implemented),
  `rfcs/RFC-0005-ADDENDUM-4.md` ruling B rule 4, and `rfcs/RFC-0005-ADDENDUM-5.md` R2 step 4-5, under the RFC header rule.
  RFC-0005.md and ADDENDUM-1 to -5 are otherwise unchanged.
- **When it applies.** Before any real assembly, dev scoring, training or spot-check rating. The only output seen is a **dry run** of
  assembly on the real B1a/B1b pools and tokenizer, FULL mode, with stand-in rated ids and dummy blocklists. It produced counts only
  (`state/task_ledger.md` line 569); no model output exists. Every rule here depends on counts, token lengths and seeded hashes only.
- **Evidence (dry run, ledger line 569 and the hand-off to the director).**
  1. Twi+CS token share **0.182** vs band 0.22-0.35. About 0.26 without ADDENDUM-4 ruling B [E, infra]. The 900-token re-run cannot help:
     B1a already dropped every chat item with any reply over 600 tokens (520 twi_chat, 128 cs_chat) and did not store them.
  2. EN no-call + no-fit + clarify share **0.332** vs band 0.20-0.30. Every EN tool item is already used, so `select_group` fills the
     missing call slots with non-call items (`src/drago_sft/assemble.py` `select_group`, "not enough calls" branch), and ADDENDUM-5 R2
     step 5 has nothing to act on.
  3. Chat replies of 300 tokens or less **0.518** vs floor 0.80 (EN chat alone 0.526). No step ever selected chat items for length.
  Other facts: dev frozen at 600; 1,281 of 3,100 teacher items removed by the ADDENDUM-5 dev-tool filter; 1,303 EN programmatic refill
  items added.
- **Failed-hypotheses check (H2-D15-DECAY-AKAN).** No Twi or Akan item is repeated, added or up-weighted; Twi tokens are unchanged in
  absolute terms. The Twi+CS share rises only because English items are removed. The 2-view cap, target uniqueness, single-use replay and
  the uniform shuffle are unchanged. **Zero overlap.**
- **Classes:** unchanged. Scientific: none. Nuisance: peak LR only. All rulings are Fixed data rules.
- **Anti-scope-narrowing.** No acceptance check or threshold (S1-S5, T1-T4) changes. **No build floor or band changes:** Twi+CS 0.22-0.35,
  EN no-call 0.20-0.30 and chat replies <=300 at least 0.80 all stay as written. The data is changed to meet them, by fixed rules, or the
  build stops. The RFC 1 predictions are not revised.

---

## R1. EN no-call share (check 2): call-only programmatic refill, so the existing 8/7/7 quotas can act

**Cause.** The EN tool pool holds exactly the 25,000 floor, so `select_group` takes every item and the class mix is the pool's own mix.
The RFC's pre-registered target (8/7/7 = 22% of EN tool items, 4.1) is never applied because there are too few call items.

**Rule.**
1. After the ADDENDUM-5 R2 step 4 refill, compute `n_EN` = the EN tool group size `select_group` will use (sum of its stratum sizes;
   25,000 here), the call slots `n_EN - sum(round(v * n_EN) for v in (0.08, 0.07, 0.07))`, and the call items available in all EN tool
   pools. `deficit = max(0, call slots - call items available)`.
2. Add `deficit` fresh programmatic EN tool items **of behaviour class `call` only** to `en_tool_prog`: training generator, `POOL_SEED`,
   training mix, indices from **4,000,000** upward in order, skipping any generated item that is not a call item or that fails a filter.
   They pass the same dev-tool, set-T, dedup, `check_record`, `screen` and `size_screen` filters as the ADDENDUM-5 refill.
3. `select_group` then runs unchanged. Its quotas take 22% no-call / no-fit / clarify by `stable_hash("select", 1301, id)`; the surplus
   non-call programmatic items are left unused (spares, never trained).
4. ADDENDUM-2 step S (as amended by ADDENDUM-3 item 3) runs after this, as now.
5. The 0.20-0.30 check is unchanged. A miss after this rule stops the build.

**Why not trim no-call items only.** Trimming without refill drops the EN tool group under the RFC 10 floor of 25,000 items
(about 1,150 items short at 0.30). Moving the upper bound is rejected: the band was pre-registered, and the RFC's own target (22%) is
reachable by a mechanism it already has.

**Expected effect [E].** EN no-call share 0.332 -> about 0.22 (8/7/7). About 2,800 call items replace about 2,800 non-call items in
selection. The model sees more call examples and fewer no-call examples in English: slightly better for T2 EN, slightly more T3 risk
(spurious calls) since set T is about 35% non-call. The Twi+CS no-call share (own check, own ladder) is not touched. Tokens: about
+0.5M per epoch (call items are longer), under 2% of the mixture; R3 absorbs its effect on the Twi+CS share. The mixture becomes a
little more programmatic (already a recorded deviation, ADDENDUM-5 R1 step 2).

## R2. Retire the 900-token re-run (ADDENDUM-4 ruling B rule 4)

The re-run is a no-op by construction: B1a stored no twi_chat or cs_chat item with any reply over 600 tokens, so a 900 cap selects the
same items. Rule 4's 900 step is removed (`TWI_CHAT_CAP_RAISED` unused; `build` runs once). The 600 cap of rule 2 stays. Rule 4's
"else stop and return to the director" is replaced by R3 below. The report keeps `cap_tokens: 600` and records
`cap_raised: "retired by ADDENDUM-6 R2 (no-op: B1a kept no reply > 600)"`.

## R3. EN chat selection for reply length and for the Twi+CS share (checks 3 and 1): one ordered rule

**Why EN chat.** Check 3 fails on EN chat (0.526) and check 1 fails because there are too many non-Twi tokens. Removing long-reply EN
chat items helps both at once and leaves every Twi token in place. Generation in every acceptance run stops at **256 new tokens**, and
"no end-of-turn within 256" counts as broken in S3 (RFC 2.4, 8.3). Training on many EN replies over 300 tokens teaches answers that run
past that limit, so the 0.80 floor protects a must-pass check and is kept.

**Definitions** (the existing `shares()` code, no new measure):
- a reply is an assistant `content` turn; its length is `len(tk.encode(content, add_special_tokens=False).ids)`;
- a **long-reply EN chat item** has at least one reply over 300 tokens;
- `share1` = Twi+CS token share; `share3` = pooled chat replies <=300 share (EN + Twi + CS chat replies).

**Rule.** Applied to the mixture after the final step S selection and the Twi/CS no-call ladder, before `share_failures`:
1. **Step B (long EN chat items).** Order the long-reply EN chat items in the mixture by **descending**
   `stable_hash("a6-en-chat", 1301, id)`. Remove them one at a time in that order until `share1 >= 0.22` **and** `share3 >= 0.80`, or the
   list is used up. An item is removed whole; it is never truncated (a cut answer teaches stopping mid-answer, as in ADDENDUM-4 B2).
2. **Step C (only if `share1 < 0.22` after step B).** Order the remaining EN chat items by descending `stable_hash("a6-en-chat-c", 1301, id)`
   and remove them one at a time until `share1 >= 0.22`, **while EN chat items stay at least 12,000** (the RFC 10 EN chat figure).
3. **Stop** (back to the director) if: `share3 < 0.80` after step B uses up the list; or `share1 < 0.22` at the 12,000 floor; or any
   check in `share_failures` misses afterwards (including share1 over 0.35). No other relaxation.
4. Removed EN chat items are not trained and are not re-used for dev, exemplars or anything else. The 25 reserved EN dev chat prompts,
   the EN/Twi disjointness record and every Twi/CS item are unchanged. EN tool items are never removed by this rule (RFC 10 floor).
5. A batched or incremental implementation is allowed only if it gives exactly the same removed set as the one-at-a-time rule.

**Not changed:** the 600-token reply cap (4.4), ruling B rules 1-2 (Twi/CS first turn pair, 600 cap), Twi/CS tool items, 4.6 caps, P1
replay rules (replay stays 8.0% of the new total, 50/50 EN/Akan). The ADDENDUM-2 R2 ladder runs first and unchanged; its step-2
token-share guard therefore sees the pre-R3 share, which is the conservative direction (fewer Twi call items removed). If the ladder ends
at step 3, the report says so (already pre-registered).

**Expected effect [E].**
- `share3` reaches 0.80 by construction or the build stops. EN chat becomes mostly short answers (at most 20% of all chat replies over
  300 tokens; none over 600). The model's English chat style shifts toward shorter answers, which fits the 256-token generation cap and
  S3. Long-form English answers are under-represented; long-form output is not a goal of RFC-0005 (1, non-goals).
- `share1` reaches 0.22 by construction or the build stops. To move from 0.182 to 0.22, at least `1 - 0.182/0.22`, about **17%** of
  conversation tokens must leave (a little more after R1's addition). Twi absolute tokens are unchanged, so per optimiser step the model
  sees about 20% more Twi than in the dry-run mix; total Twi exposure over the run is the same.
- EN chat items: about 20,000 -> 9,000-14,000 [E, wide; the count is fixed by the rule]. RFC 10 says to report it if under 12,000; step B
  may go under 12,000 (long items only), step C may not.
- **Tokens and GPU-h.** Total conversation tokens fall by about 15-20% net [E], so B3 steps and time fall in proportion (RFC 5.1 derived
  ~530 steps and ~0.85 h per run become roughly 430-450 steps and ~0.7 h). Warmup and decay are fractions of steps, so they scale.
  The fixed ~4 h B3 budget is not at risk; P10 is unchanged and re-checks it.

## R4. Report fields (build report, `addendum6` block)
- R1: call slots, call items available, deficit, refill items added (index range), items generated and skipped by reason, EN no-call
  share and class counts before and after.
- R2: the retirement note.
- R3: `share1` and `share3` before step B, after step B, after step C; EN chat items removed by step B and by step C; EN chat items and
  tokens kept; EN chat replies over 300 kept; whether the 12,000 floor bound; per-stratum tokens before and after.
- Totals: conversation tokens per epoch before and after; projected steps and P10 time.

## R5. Code and tests (systems-infra-engineer, `src/drago_sft/assemble.py`, `addendum5.py`, `tests/test_sft_assemble.py`)
- Constants: `A6_REFILL_BASE = 4_000_000`, salts `"a6-en-chat"` and `"a6-en-chat-c"`, `A6_EN_CHAT_MIN = 12_000`.
- Remove the 900 re-run branch in `build`.
- Tests on synthetic pools:
  1. an EN pool at the floor with 33% non-call reaches 0.22 +- rounding after R1; EN tool items stay at the floor; every refill item is a
     call item with index >= 4,000,000; surplus non-call items are not in the mixture;
  2. step B removes in descending hash order and stops at the first item after which both shares pass;
  3. step C runs only when `share1` still misses, and stops the build at 12,000 EN chat items;
  4. `share3` unreachable after step B -> BuildStop;
  5. `build` never re-runs at 900;
  6. no Twi/CS item, EN tool item or dev item changes under R3.
- Then re-run the dry run (real pools, stand-in rated ids, dummy blocklists) and send the `addendum6` block to the orchestrator. That dry
  run is counts only and may be used to confirm the rules work; it may not change them.

---

## Pre-registered prediction [E]
- P(real assembly passes all build checks after this addendum) about 0.8.
- Main risks: check 3 unreachable if few EN chat items have only short replies, or if Twi/CS first replies are mostly over 300 tokens
  (stop); step C hits the 12,000 floor (stop). Either stop returns to the director with counts.
- Direction for acceptance (not a revision of RFC 1): S3 broken (no end-of-turn within 256) less likely than with the dry-run mix;
  T3 slightly more at risk from R1; S4/S5/T2 Twi+CS slightly helped by a higher Twi share per step.

## Amendment string (for the build report, the audit_log and the seal notes)
`RFC-0005-ADDENDUM-6 (2026-12-25, before any real assembly, dev scoring, training or rating; from dry-run counts only): no floor, band or acceptance check changed; R1 EN tool call slots filled with call-only programmatic items (indices from 4,000,000) so select_group's 8/7/7 quotas apply, surplus non-call items unused; R2 the ADDENDUM-4 900-token re-run retired as a no-op (B1a kept no reply > 600), 600 cap kept; R3 after selection, EN chat items with any reply > 300 tokens removed whole in descending stable_hash("a6-en-chat",1301,id) order until Twi+CS share >= 0.22 and chat replies <= 300 >= 0.80, then if Twi+CS still < 0.22 other EN chat items removed in descending stable_hash("a6-en-chat-c",1301,id) order down to 12,000 EN chat items; any remaining miss stops the build.`

## Files written
- `rfcs/RFC-0005-ADDENDUM-6.md` (this file). The director has no shell; the orchestrator computes and records its sha256.

## Hand-off
- **Orchestrator:** record this file's sha256 and the amendment string in the audit_log; dispatch R5 to systems-infra-engineer; pass the
  amendment string to the statistician for the seal notes; send the new dry-run `addendum6` block back to the director only if it stops.
- **manuscript-author / model card (later):** state that English chat training data was selected for reply length (no reply over 300
  tokens beyond the 20% allowance) and down-sampled by seeded hash to meet the Twi share, giving the kept EN chat count via macros.

## Plain-language summary for the human
A trial run of the data build stopped on three pre-set checks: too little Twi in the mix (18% vs the 22% minimum), too many English
"no tool needed" tool examples (33% vs the 20-30% range), and English chat answers that are too long (only 52% are short, vs 80% required).
None of the minimums is lowered. Instead: (1) generated English tool examples that do make a call are added, so the planned 22% "no tool"
share can be picked as originally designed; (2) the planned fallback of allowing 900-token Twi answers is dropped, because those long Twi
answers were never kept and it would change nothing; (3) English chat examples with long answers are left out, by a fixed random order,
until both the Twi share and the short-answer share are met; if needed, a few more English chat examples are left out, never below 12,000.
No Twi example is added or repeated, so the Twi the model sees is the same; it just makes up a bigger part of training. English chat
answers will be shorter, which matches the 256-token answer limit used in testing. Training gets about 15-20% shorter (less GPU time,
well inside the fixed B3 budget). If any check still fails, the build stops and comes back.

**Approval needed?** No. No floor, range or acceptance check is changed, and nothing here touches your rating work. You are informed;
you may object before the real assembly runs.

## Open questions for the human
None that block this ruling. (ADDENDUM-4 rating time on 27 Dec is unchanged by it.)

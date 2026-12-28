# RFC-0005 Addendum 5: B1a id bug, argilla, teacher items vs dev tools, and the dev-only Twi no-call top-up (dated amendment)

- Author: research-director. Date: 2026-12-25. Amends `rfcs/RFC-0005.md` (sections 4.1, 4.3, 5.3, 10) under its header rule.
  RFC-0005.md and ADDENDUM-1 to -4 are otherwise unchanged.
- **When it applies.** Before any assembly, dev scoring, training or spot-check rating. B1a is complete (manifest `0cf700f6...`); the only
  outputs seen are build counts (accepted items, yields, dev cell counts). No model output on dev, no rating and no training loss exists.
  Every rule here depends on counts, ids, tools and hashes only, never on quality or on any model output.
- **Evidence:** `state/task_ledger.md` lines 547-559 (B1a complete; dev DEFECT under ADDENDUM-2 R2(c); infra diagnosis; DEVIATIONS);
  `state/handoff/sft_b1/b1a_mt_send_complete.txt`; `src/drago_sft/data/pool.py` `build_pools` (line 186: training removal by
  `r["id"] not in dev_ids`); `src/drago_sft/data/devfix.py` (`repair_dev`, `topup_twi_no`); `src/drago_sft/data/run_b1a.py`
  (`--dev-topup-twi-no`, `TOPUP_FILE`).
- **Failed-hypotheses check (H2-D15-DECAY-AKAN).** Nothing here repeats, up-weights or concentrates Akan or any stratum. Target uniqueness,
  the 2-view cap, single-use replay and the uniform shuffle are unchanged. The top-up adds dev items only. **Zero overlap.**
- **Classes:** unchanged. Scientific: none. Nuisance: peak LR only. All rulings are Fixed data rules.
- **Anti-scope-narrowing.** No acceptance check, threshold or prediction is loosened. The ADDENDUM-2 R2(c) 20% tolerance is **not**
  raised. The short cell is filled with new dev items, and if it is still short the build stops (R4).

---

## R1. argilla: option (a), accepted as a recorded deviation. No restore.

**Facts.** argilla rows have `id: null`, so all 6,000 accepted argilla records got the id `argilla-None`. One of them was picked for dev.
`build_pools` then removed every training record whose id was in `dev_ids`, which removed all 6,000. The public shortfall went to
programmatic items. EN tool before the teacher = 8,297 public + 13,703 programmatic = 22,000. Both pool floors held on the pool **after**
the removal: 22,000 EN tool items (floor 22,000) and 6,704 distinct public EN schemas (floor 1,000). The `src_twi_tool` and `src_cs_tool`
source pools also contain no argilla.

**Ruling: (a).** argilla stays out of training for RFC-0005.
1. **Why not (b).** Restoring argilla means rebuilding the pools. `split_roles` orders all public records by hash, so every role would
   change, including the Twi and CS tool sources. That means:
   - all MT tool items are re-translated (about 3.6 GPU-h, the size of the B1a run);
   - the ADDENDUM-4 spot-check draw list (`a614ef84`) and its 200 ids become invalid;
   - the 27 Dec packet timing slips, and with it B2, B3 and the 2027-01-03 ruling (RFC 9.3 cut 6).

   On the other side, there is no measured need for argilla: every floor is met without it. The removal was decided by an id bug,
   not by quality or by any output, so dropping argilla is blind to results. The cost and the deadline risk are not justified.
2. **What it changes (recorded, not hidden).** Against RFC 4.1, EN tool public is 8,297 instead of 13,000. Programmatic is 13,703
   instead of 9,000. That is about 62% of EN tool items before the teacher, against 41% planned. This mixture is more templated. Direction
   [E]: slightly higher T2 EN risk. The pre-registered probabilities in RFC 1 are **not** revised. They were set before this was seen and
   stay as they are.
3. **Schema diversity floors.**
   - The "at least 1,000 distinct public or teacher EN schemas" floor (RFC 3.5, 4.1) is met by public schemas alone: 6,704, measured
     without argilla.
   - Assembly **recomputes** the floor on the final EN tool mixture: public + teacher after R2, and programmatic refill excluded. It
     also reports the distinct programmatic random schemas (planned at least 3,000, RFC 3.5). Either below its floor: **stop**.
   - The RFC 10 rule "at least 25k EN tool items" is enforced at assembly by R2 step 4.
4. **Reporting and provenance (P9).**
   - The build report, model card and paper data section list argilla as **"loaded and scanned (6,000 accepted at scan); 0 training
     items; dev only (n = infra's count)"**.
   - argilla is not listed as training data.
   - The SEND-block line `public tool accepted: ... argilla 6000 ...` is corrected in every report to "argilla 6000 accepted at scan,
     0 in training pools". The raw log stays as it was (append-only).
   - argilla items were added to the cross-set MinHash deduper before they were removed. This means later sources may have lost
     near-duplicates of argilla rows. The report gives that count if `stats` holds it, else "not measured".
5. **Id guard (code change, assembly, stop rule).** The P6 view count is per id, so duplicate ids break it.
   - Before mixing, assembly checks that ids are unique within and across all training pool and MT files, that no id ends in `-None`,
     and that no training id equals a final dev id.
   - Any hit: **stop** (defect, back to the director).
   - The per-source count of training items comes from the pool files, not the SEND block.
6. **For later SFTs (RFC-0006 or later), not now:** derive missing source ids from row content in `public.scan`, and remove training
   items from dev by content and tool identity, not by id.

## R2. B1b teacher items that share a tool with dev

1,404 of the 3,100 accepted teacher items share a tool with the **dev sources**. The dev sources include spares that the assembly cap
discards. RFC 3.5 requires training and **dev** tools to be disjoint. The dev set is the capped set that gets scored, so only that set
binds. The rule is applied in this fixed order:

1. **Freeze dev first.** Assembly caps `dev.jsonl` to the final dev set (R3c rule) using only dev records and the dev seed. It does not
   look at teacher or training items. The final dev set (ids, per-cell counts, sha256) is written to the build report **before** step 2.
2. **Filter teacher items.**
   - A teacher item is removed if **any** tool it lists, called or distractor, matches a tool of the final dev set under the RFC 3.5
     identity rule: (i) normalised name, (ii) signature, or (iii) description 8-gram overlap of 50% or more.
   - The 4.9 decontamination (blocklists and set-T tool hashes) then runs on the survivors, as for every source.
   - No other teacher filter is added.
3. **Report:**
   - teacher items in (3,100);
   - removed by the dev-tool rule, total and by sub-rule (i)/(ii)/(iii);
   - removed by 4.9;
   - kept, by behaviour;
   - for information, how many of the 1,404 survive because they match only spares.
4. **Refill to the RFC 10 floor.**
   - If EN tool items (public + programmatic + kept teacher) are under 25,000, add `25,000 - n` fresh programmatic EN tool items.
   - They come from the training generator (`POOL_SEED`, training mix) at indices from **3,000,000** upward. B1a dev uses low
     indices, the EN dev refill starts at 1,000,000, and the top-up at 2,000,000.
   - They get the same dev-tool, set-T, dedup and `check_record` filters.
   - The refill does not try to match the behaviours of the removed teacher items. This follows the RFC 9.3 cut 3 precedent (teacher
     items replaced by programmatic ones).
   - The count is reported.
5. **If a share floor misses after steps 2-4,** only the mechanisms already pre-registered apply:
   - the `select_group` targets for EN no-call / no-fit / clarify;
   - ADDENDUM-2 step S, as amended by ADDENDUM-3 item 3, for the structural floors (sequential, multi-turn, error), on `en_tool_prog`
     only.

   If a floor still misses, the build **stops** and comes back to the director. No floor is lowered, no dev item is dropped to save a
   teacher item, and spares are never re-ordered to save teacher items.
6. The model card states the kept teacher count. "3,100" is the accepted count, not the trained count.

## R3. Infra choices

**(a) Top-up uses no_call only, with existing dev no_call tool lists: CONFIRMED.**
- A re-tooled no_fit request could become fittable under a borrowed tool list, which would give it a wrong label. A small-talk no_call
  request cannot.
- Reusing dev tool lists adds no tool, so the held-out tool set and every training split stay as they are (R4 verifies this).
- The Twi "no" cell's no_call : no_fit ratio moves toward no_call. Dev reports no_call and no_fit counts separately in that cell.
- Selection (5.4) uses only call-needed items, so the top-up cannot move the model of record.
- **Fill order:** all accepted original Twi no items stay. The cell is then filled to its target from accepted top-up items in
  `stable_hash("dev-topup-fill", DEV_SEED, id)` order. The remaining top-up items are spares.
- Top-up items go through the same NLLB settings, MT drop rules, `mt_nllb` tag and 4.9 decontamination as every dev item.

**(b) 60 CS dev frames re-drawn after the cs11 collision: CONFIRMED.**
- All 60 had the same frame only because the hash input was `argilla-None`. Re-drawing from the repaired id applies the intended rule.
- It touches the user turn only: frame + English core, so no MT is involved.
- Condition: CS dev items follow the 27 Dec human frame check. A dev item whose frame the human rejects is **re-framed**, not dropped,
  by `stable_hash("frame", id) mod` the accepted frames, user turn only. The count is reported.

**(c) dev.jsonl keeps spares and assembly caps: CONFIRMED,** with these conditions:
- the cap is deterministic: seeded hash within each (group, class) cell, from dev records and `DEV_SEED` only;
- it runs before the R2 filter;
- the final dev set is frozen in the build report;
- spares are never used for dev, the baseline, exemplars, selection, or as replacements later.

**(d) 138 dev ids made unique: CONFIRMED.**
- The new ids are content-derived (`-h<digest>`), and `en_source_id` links are updated with them.
- The R1 step 5 guard also covers dev vs training ids.

## R4. Conditions on the top-up run (B1a re-run with `--dev-topup-twi-no 96`, about 0.2 GPU-h)

1. **Training data unchanged on the real output.** The orchestrator checks that the sha256 of every training pool, MT and chunk file in
   the new B1a manifest equals its entry in `0cf700f6...`. The only allowed differences are the new dev chunk (`chunk_0085`), the dev
   files and the reports.
2. **Draw list unchanged.** `mt_items.jsonl.gz` (the ADDENDUM-4 draw list, `a614ef84`) must be byte-identical, because dev items are
   not `mt_nllb` train items.
3. Either check fails: **stop**. Do not assemble, and come back to the director.
4. **Dev cells after the fill.** The ADDENDUM-2 R2(c) rule applies unchanged: at most 20% short in any (group, class) cell. If Twi
   no-call is still over 20% short: **stop** (defect). The tolerance is not raised, and a second top-up needs a new addendum.
5. **Corrected dev counts.** The build report gives the corrected per-cell dev counts (after the R3(d) repair, the top-up and the cap)
   in place of the SEND line `dev_twi 251, dev_cs 120` and `shortfall`. That line was computed under the bug.

## Amendment string (for the build report, the audit_log and the seal notes)
`RFC-0005-ADDENDUM-5 (2026-12-25, before assembly, dev scoring, training or any rating): argilla kept out of training (id-null bug; 0 training items, dev only), reported as a deviation, no restore; ids unique across training and dev, no "-None" ids, else stop; final dev capped by seeded hash from dev records only and frozen before the teacher filter; teacher items dropped only if any listed tool matches the final capped dev set under RFC 3.5, counts reported; EN tool refilled with programmatic items (indices from 3,000,000) to 25,000 if short; schema floors recomputed (>=1,000 public/teacher, >=3,000 programmatic), miss = stop; share misses use only pre-registered steps, else stop; dev top-up no_call only on existing dev tool lists, originals first then hash order; CS dev frames re-drawn from repaired ids, rejected frames re-framed; training files and the MT draw list must be byte-identical after the top-up, else stop; R2(c) 20% tolerance unchanged.`

## Files written
- `rfcs/RFC-0005-ADDENDUM-5.md` (this file). The director has no shell, so the orchestrator computes and records its sha256.

## Hand-off
- **Orchestrator:**
  - record this file's sha256 in the audit_log with the amendment string;
  - after the top-up run, do the R4 sha comparisons (training files and draw list) before dispatching assembly.
- **systems-infra-engineer:** implement in assembly and tests:
  - R1 step 5 (id guard) and R1 step 3 (schema recompute);
  - R2 steps 1-4 (dev freeze, teacher filter with report, refill at 3,000,000);
  - R3(a) fill order and R3(b) re-framing of rejected frames;
  - the R4 step 5 report fields;
  - give the count of argilla items in dev.
- **manuscript-author and model card (later):** R1 step 4 wording, R2 step 6 kept teacher count. Numbers come through `paper/metrics.tex` only.

## Plain-language summary for the human
A bug in the data build is fixed. One dataset, argilla, has no ids on its rows. Because of that, all 6,000 of its examples looked like
the same item, and since one of them had been put in the test-style dev set, all 6,000 were kept out of training. Generated tool
examples filled the gap, so the model still gets the planned number of English tool examples and over 6,700 different real tool
definitions (the minimum is 1,000). Putting argilla back would mean translating everything again (about 3.6 GPU-hours) and redoing the
spot-check sample, which would put the 3 January deadline at risk for no measured gain. So argilla stays out, and the reports and model
card will say so plainly.

About 1,400 of the 3,100 teacher-written examples use tools that also appear in the dev candidates. Only the ones that clash with the
final dev set will be removed. If that leaves fewer than 25,000 English tool examples, generated ones fill the gap.

One small dev group (Twi "no tool needed" requests) is still short: 21 of 30. A short run of about 0.2 GPU-hours translates 96 extra
requests for dev only. It adds no new tool and changes no training file, and the lab will check that by file hashes before going on. If
the group is still short after that, the build stops. The rule is not loosened.

## Open questions for the human
1. Please run the staged B1a notebook (`5e81f50f`) with the dev top-up (about 0.2 GPU-h) before assembly, and send back its SEND block.
2. ADDENDUM-4 approval (reduced spot-check) is still pending and is not affected by this addendum.

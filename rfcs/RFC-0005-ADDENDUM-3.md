# RFC-0005 Addendum 3: rulings on the ADDENDUM-2 implementation choices (dated amendment)

- Author: research-director. Date: 2026-12-25. Amends `rfcs/RFC-0005.md` under its header rule. RFC-0005.md, ADDENDUM-1 and
  ADDENDUM-2 (`5e2fd05d...`) are unchanged.
- **When it applies.** Before the first assembly. No MT output, spot-check rating, training, dev or acceptance output has been seen.
  If the assembly runs before the one code change below (item 3) is in, its output is not used.
- **Failed-hypotheses check (H2-D15-DECAY-AKAN).** Nothing here touches target uniqueness, the 2-view cap, single-use replay or the
  shuffle, and no stratum is up-weighted. **Zero overlap.**
- **Classes:** unchanged (Scientific: none; Nuisance: peak LR only). No acceptance check, threshold or prediction is loosened.

## Rulings

**1. Exact-hash lists in decontam: CONFIRMED.** Applying the statistician's `*.exact.sha256` lists in addition to the 13-gram lists
is stricter than 4.9, never looser. A missing exact list for any SFT blocklist is a stop (it is a P7 input). The 0/9,000 programmatic,
0/2,000 dev and 0 exemplar removals are reported as they fall, per source, in the build report.

**2. Replay plan shares from `planned_draws`: CONFIRMED, with one condition.**
- `planned_draws` in `train/d138-main-a/run_manifest.json`, checked against the pinned skip list and the s1a shas, is the "main run's
  loaded plan" of ADDENDUM-2 R3(f). Shares are **token** shares of English; if `planned_draws` counts documents or draws, convert with
  the manifest token counts. Any sha mismatch is a stop.
- Quotas are still **allocated per epoch** as R3(f) step 1 says. The stop check (±10% relative, or ±0.5 pt absolute under 5% of
  English) is over both epochs combined, as implemented; with about 1.4M EN replay tokens per epoch, document size makes a per-epoch
  check on small strata noisy. Condition: per-epoch shares are also reported, and a per-epoch miss of more than **twice** the tolerance
  in any stratum is a stop.

**3. Step S raises all three kept-first fractions together: OVERRULED.**
- Raise only the fraction(s) whose floor is missed, +0.02 per step, each capped at 2x (0.16 / 0.36 / 0.16), `en_tool_prog` only.
  Re-run the share computation after each step. If raising one makes another miss, that one is raised from the next step on.
  Order inside a step: sequential, multi-turn, error. Still missed with every missing fraction at its cap: stop.
- Reason: raising fractions that already pass changes the EN programmatic mix (for example multi-turn 0.18 to 0.36 adds tokens) with
  no floor requiring it, and can move the EN token band and the 8% replay share. The minimal deterministic change is preferred.
- Test: a pool where only sequential misses leaves the multi-turn and error fractions at 0.18 / 0.08.

**4. Ladder class floors: CONFIRMED.** Step 0: no per-class floor (the `select_group` targets 8/7/7% and the group floor 0.20 apply).
Steps 1 and 2: each class at least 4% of the Twi+CS tool items. Step 3: each class at least 3%. This is the reading of R2.

**5. F2 cannot satisfy the sealed clarify check: CONFIRMED that selection is unaffected; reporting rule added.**
- Section 6 selection and the T2 floor use only tool+argument exact match on call-needed items, so neither moves.
- F2 suppresses id 12 by design (RFC 6), so the sealed `t3_no_cue` check is false for every F2 clarify item by construction. Dev
  reports the sealed result for F2 as is (never altered) and labels it "0 by construction: F2 cannot emit id 12". As a descriptive
  figure only, it also reports F2 clarify with the R3(e) cut (a role line, or id 2, with no `<tool_call>` before it) as the
  end-of-turn equivalent. Neither F2 clarify figure is used in any rule or comparison.

**6. EN original of a reserved Twi dev prompt also removed from `en_chat`: CONFIRMED.** This is the R3(b) rule ("the source and its
EN original are excluded from training"). Report the count removed.

**7. Tie test in all four baseline arms: CONFIRMED.** F1 and F2 decode under different suppression rules, so each format needs its
own test, and k changes prompt length and padding. The extra batch-1 time counts inside the section 6 dev budget (0.3 GPU-h [E]). If
P10 projects that budget to be exceeded, run the tie test on the k=3 arm of each format only (the longest prompts), and record that.

## Storage without deletion approval: ACCEPTED as written; B4 is not cut in advance
- B3 needs about 21.6 GB free (about 11.6 GB peak uploads + the 10 GB floor). Free storage is read by the human before B3. If it is
  under that figure, **B3 does not launch** and the orchestrator asks the human again for the R4 deletion approval. B3 is never
  shrunk (no LR arm is dropped and resume uploads stay on for B3), because the LR sweep is the only nuisance tuning (5.1, tuning-playbook).
- B4 (optional, descriptive seed spread only) runs with resume uploads **off** if the floor would otherwise break. Its finals (about
  1.1 GB for 2 seeds) must still fit above the 10 GB floor, or B4 does not run. A crash loses that seed: it is reported as "not run",
  with at most one repeat inside the 2.0 GPU-h B4 budget. This is acceptable because B4 feeds no rule and is the first cut (RFC 9.3).
- If deletion is approved, ADDENDUM-2 R4 rules 2, 3 and 7 apply and B4 keeps resume uploads.

## Files written
- `rfcs/RFC-0005-ADDENDUM-3.md` (this file).

## Hand-off
- Orchestrator: record this file's sha256 in the audit_log; dispatch the item 3 code change (`assemble.py` step S, with its test) and
  the item 2 per-epoch report and stop before the assembly notebook runs.

## Open questions for the human
1. Hub deletion approval (ADDENDUM-2 R4 rules 2, 3, 7) is still open. Without it, B3 needs about 21.6 GB free before launch.

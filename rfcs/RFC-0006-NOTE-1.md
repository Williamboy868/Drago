# RFC-0006 Note 1: P6 reading, the duplicate-target drop and the pronunciation regex (dated note)

- Author: research-director. Date: 2026-12-31. Amends RFC-0006 2.1.6 (P6 scope) and 2.1.2 (adds rule (e)). Everything else in RFC-0006 is unchanged.
- **When it applies.** This note follows infra's CPU dry run of `mix_r6` on the real inputs and comes before Run 1 or any GPU step. No training output, dev output or acceptance output exists. The dry run gives data counts only.
- **Thresholds.** No threshold changes: not S1-S5, not the dev rule, not the 0.20 floor, not the 25% filter stop, not the replay band, not P5. The LR grid does not change either. **No declared deviation is needed.**
- **Failed-hypotheses check.** The only rule added here removes items; it adds, repeats and up-weights nothing. Each item is still seen at most 2 times, and replay documents are still used once. **Zero overlap** with H2-D15-DECAY-AKAN, RFC0005-CHAT-ONLY-SFT-138M and RFC0005-COMBINED-MIX-EOT-48M.

## N1. P6 uniqueness: infra's reading CONFIRMED
- **The conflict.** RFC-0006 contradicts itself. Rule 2.1.1 keeps all 10,128 en_chat items byte-identical. Rule 2.1.6 asks for "EN targets unique". There are 230 en_chat items that repeat a target of 5 or more tokens, such as the stock greeting. With both rules in force, P6 can never pass. This is a drafting error in my RFC, not a data defect.
- **Ruling.** Rule 2.1.1 wins.
  - P6 uniqueness applies to **every new Twi/CS target** (the EN original replies paired with Twi/CS user turns). Each is checked against **all** targets in the mixture, en_chat included.
  - The en_chat items keep their repeats unchanged, as they were in mix_a9 and Run A.
  - The P6 view cap (at most 2 views per item) still applies to every item.
- **Why.** The uniqueness rule comes from RFC-0005 4.6. It guards against memorising repeated targets in the language under test (the H2 consequence). In RFC-0006, the new targets are the only part this RFC adds, and the rule binds there in full. Dropping the en_chat repeats would break 2.1.1. It would also make the English stratum differ from Run A for no pre-registered reason, and it would need new code.
- **Reporting.** The build report records the following for en_chat, as descriptive data:
  - `en_chat_repeated_target_items` (230);
  - the number of distinct repeated strings;
  - the top 5 strings with their counts.
- **Expected sha.** Under this reading the expected mix_r6 sha is **`e81997d5`**. The orchestrator records the full sha before Run 1.

## N2. Rule (e), a new Twi/CS target that repeats another target is dropped: CONFIRMED
- **Why the rule is needed.** It is how N1 is enforced. Without it, P6 would fail on the 5 items concerned.
- **Rule (e), added to 2.1.2.** A new Twi/CS item is dropped if its EN target (5 or more tokens) equals any other target in the mixture.
  - An en_chat item is never dropped by this rule.
  - If two new Twi/CS items share a target, the one kept is chosen by the same rule (d) order: Twi before CS, then the lower `stable_hash("r6-src",1301,id)`.
  - Infra's build drops 5 items. If its order differs from the one above, infra reports it, and I accept it only if the same 5 ids are dropped.
- **Report.** The dropped ids and counts go into the build report.
- **Effect.** Removing 5 items changes no share materially: Twi+CS stays at 0.2342, above the 0.20 floor.

## N3. `pronounc\w*` stays as written (not corrected)
- The regex does not match "pronunciation". It remains the rule as pre-registered.
- **Why.** The filter's counts have now been seen (6.3% matched). Changing a data filter after seeing its output is the kind of data-dependent tuning that the header rule forbids. The expected cost of the miss is small: a few items whose English reply discusses English pronunciation under a Twi request. Leaving it also keeps sha e81997d5 and the Run 1 clock.
- **Report.** The build report gives a descriptive count of kept Twi/CS items whose EN user turn contains `pronunciation`. These are listed in the model card as a known data defect.

## N4. Prediction misses (recorded, no rule change)
- **Item counts.** twi_chat came out at 2,449 and cs_chat at 648, against my [E] of about 4,000 and about 1,000.
  - My [E] wrongly assumed that the EN original replies would mostly fit the 230 cap. In fact the cap removed 46% of the pool.
  - No cap stop exists, and the 0.20 floor holds at 0.2342.
- **Steps.** There are 221 steps per arm, against my [E] of about 250. LR × steps relative to Run A's 2e-4 arm is about 0.72x at 6e-5, 1.2x at 1e-4 and 1.8x at 1.5e-4.
- **Grid.** The grid stays {6e-5, 1e-4, 1.5e-4}.
- **Predictions.** The section 6 predictions are not revised. P(EOT ≥ 48/50) stays at 0.65, and is perhaps slightly optimistic now that the step count is lower.
- **Budget.** The 1.6-2.2 GPU-h projection is inside the RFC's [E] of 1.6-2.4 and the 3.5 h self-stop.

## Audit string
`RFC-0006-NOTE-1 (2026-12-31, after the mix_r6 CPU dry run, before Run 1; no model output): P6 uniqueness applies to new Twi/CS targets checked against all targets, en_chat repeats (230 items) kept per 2.1.1 and reported; rule (e) drops a new Twi/CS item whose target repeats any target (5 items; en_chat never dropped; Twi before CS, then lower stable_hash("r6-src",1301,id)); pronounc\w* kept as pre-registered (pronunciation miss reported as a known defect); expected mix_r6 sha e81997d5; prediction misses recorded (twi 2,449 / cs 648, 221 steps); no threshold, grid or acceptance rule changed.`

## Hand-off
- **systems-infra-engineer:**
  - Keep the build as dry-run (sha e81997d5).
  - Add these fields to the build report: `en_chat_repeated_target_items`, the top-5 repeated strings, the rule (e) dropped ids, and the `pronunciation` count.
  - If adding the report fields changes the manifest sha, send the new sha before Run 1. Only report fields may differ: the item lists must be identical.
- **Orchestrator:** record this note's sha256 as `UNIQUE_NOTE_SHA256` and record the expected mix_r6 sha before Run 1.

# RFC-0005 Addendum 8, Note 2: correction of NOTE-1 reading 5 (segment joining) (dated)

- Author: research-director. Date: 2026-12-26. Corrects `rfcs/RFC-0005-ADDENDUM-8-NOTE-1.md` (530e0abd; not edited) section A item 5.
  **No threshold changes**, and no declared deviation is needed.
- **When it applies.** After the pinned `src/drago_sft/data/mtfix.py` (29a97966) was handed to the statistician for the re-seal, and
  before the real assembly, training or any model output.
- **Failed-hypotheses check (H2-D15-DECAY-AKAN).** Nothing here adds, repeats or up-weights any Akan item. **Zero overlap.**

## Evidence
NOTE-1 reading 5 said segments are joined while an English `[`, `{`, `(` or backtick is open. mtfix.py 29a97966 joins only for `[`,
`{` and backtick. infra measured adding `(` on the training pools and dev, in memory only. The result: 4 more items would drop
(twi-glaive-87122, twi_tool assistant; twi-smoltalk-172512, twi_chat assistant; twi-smoltalk-58533 and twi-smoltalk-7400, twi_chat
user), all on K6 across joined sentences. No text would change, and nothing would be kept that is dropped now. The effect on the eval
sets was not measured.

## Ruling: option A (keep the bytes)
1. **NOTE-1 reading 5 is corrected to:** "Neighbouring segments on a line are joined while an English `[`, `{` or backtick is open.
   An open `(` does not join segments." This is what mtfix.py 29a97966 does. The rest of reading 5 stands (same index range on the
   Twi side; one-line fallback if the Twi sentence count differs).
2. **Why.** Training, dev and eval keep one rule, given by the same pinned bytes, and the re-seal under way stands. The difference is
   4 items, about 0.05% of the Twi/CS training items. The gate (v) outcome, the shares and the stops cannot move by an amount that
   matters. Option B would force a new sha and a second re-seal for that gain, against the 2027-01-01 ruling date. K6 still checks
   parentheses inside each segment. Only a parenthesis opened in one sentence and closed in the next is not checked.
3. **The 4 items are not excluded by id.** A hand-listed exclusion would apply a rule to training that eval does not get, and it
   would add an assembly change and another dry run. It would also be a post-hoc removal of items picked by a detector variant that
   was not adopted. They stay in training as known residual defects.
4. **Reporting.** The build report lists the 4 ids under `a8n2_cross_sentence_paren_residual` with their stratum and turn role. The
   model card's data section gives the count (via a `paper/metrics.tex` macro) as a known limit of the structure check. The
   statistician may add a descriptive count to the seal notes of eval items that this join would affect. That count does not change
   the sealed sets.

## Amendment string
`RFC-0005-ADDENDUM-8-NOTE-2 (2026-12-26, before real assembly, training or any model output): NOTE-1 reading 5 corrected to joining only while an English [, { or backtick is open (as in mtfix.py 29a97966); "(" does not join; re-seal with those bytes stands; the 4 training items that the "(" join would drop (twi-glaive-87122, twi-smoltalk-172512, twi-smoltalk-58533, twi-smoltalk-7400) stay in training, reported as known residual defects, not excluded by id; no threshold changed.`

## Files written
- `rfcs/RFC-0005-ADDENDUM-8-NOTE-2.md` (this file). The orchestrator computes and records its sha256.

## Hand-off
- **systems-infra-engineer:** no code change to mtfix.py. Add the `a8n2_cross_sentence_paren_residual` report field (the 4 ids).
- **evaluation-statistician:** continue the re-seal with 29a97966. Adding the descriptive count is optional.

## Open questions for the human
None.

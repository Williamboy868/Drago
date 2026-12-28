# RFC-0005 Addendum 8, Note 1: implementation readings and pre-registered margin steps for the real assembly (dated)

- Author: research-director. Date: 2026-12-26. Clarifies `rfcs/RFC-0005-ADDENDUM-8.md` (not edited) and
  `rfcs/RFC-0005-ADDENDUM-6.md` R3 / `rfcs/RFC-0005-ADDENDUM-6-NOTE-1.md` N4. **No threshold changes**: S1-S5, T1-T4, the 0.22-0.35
  Twi+CS band, the 0.20-0.30 no-call bands, the 0.80 short-reply floor and the 10% B3 stop all stay. No declared deviation is needed.
- **When it applies.** After the ADDENDUM-8 FULL real-data dry run (BUILD OK, stand-in rated ids, synthetic blocklists) and before
  the real assembly, training or any model output. Evidence (infra, relayed by the orchestrator): fix-B drops are twi_tool 1.03%,
  cs_tool 0.34%, twi_chat 4.41%, cs_chat 3.15%, dev twi/call 5.11%, all others 0. Gates i-v pass. Twi+CS token share 0.263, EN no-call
  0.244, Twi+CS no-call 0.297 (ceiling 0.30), chat replies <= 300 tokens 0.80004 (floor 0.80).
- **Failed-hypotheses check (H2-D15-DECAY-AKAN).** The steps below only remove items, and they never add, repeat or up-weight any
  Akan item. **Zero overlap.**

## A. The six implementation readings
1. **CONFIRMED.** A restore is tried only when a pure K2/K4/K5 span fails. It is kept only if every check K1-K8 then passes. A K3 or
   K6 failure caused by a character inside the replaced region is cured this way. ADDENDUM-8's own test case ("a bracket lost
   [restored, then equal]") needs exactly this. A K3 or K6 failure anywhere else still fails the post-check, so the item is dropped.
   K1, K7 and K8 failures are never restored. ADDENDUM-8's sentence "K3, K6 ... never restored" is read as "never restored on their
   own".
2. **CONFIRMED.** A restore is refused if the English span has letters or digits outside its first-to-last-number region (for
   example `x + 2 = 5`), because replacing only that region could duplicate or lose the outer operand. A refusal only produces a drop,
   which is the conservative direction.
3. **CONFIRMED, with the usual rule written out.** `$..$` counts as LaTeX only when the opening `$` is not followed by whitespace, and
   the closing `$` is not preceded by whitespace and not followed by a digit. So "$5 and $10" is not a formula. Money amounts are
   checked by K4 or K8 only if they otherwise qualify.
4. **CONFIRMED.** A digit run grouped as `\d{1,3}(,\d{3})+` with no spaces (for example 1,000,000) is one number. A K5 list needs three
   or more numbers that are not such a group.
5. **CONFIRMED.** Neighbouring segments on a line are joined while an English `[`, `{`, `(` or backtick is open. The same index range
   is joined on the Twi side. If the Twi sentence count differs, the existing one-line-one-segment fallback applies (ADDENDUM-8 R3
   item 6).
6. **CONFIRMED (correction of my test case).** The gate case is: English `draw((0,0)--(15,0));` (balanced), Twi
   `Draw (((0,0)--(15,0));` (unbalanced), result: drop under K6. The case printed in ADDENDUM-8 was unbalanced in the English, so K6
   could not fire.

## B. Short-reply share under 0.80 in the real assembly (pre-registered)
**Existing rule first.** ADDENDUM-6 R3 step B already removes EN chat items that have any reply over 300 tokens, in descending
`stable_hash("a6-en-chat",1301,id)` order, until Twi+CS >= 0.22 **and** short-reply share >= 0.80. The dry-run value 0.80004 is where
step B stopped. In the real assembly step B runs again on the real data and stops at the first point where both conditions hold. A
small shift in the rated ids or blocklists therefore does not cause a stop while long-reply EN chat items remain.

**New step B2 (only for the case that is left).** B2 runs only if, after A6 R3 steps B and C, the short-reply share is under 0.80
**and** no EN chat item with a reply over 300 tokens remains.
1. Remove Twi/CS chat items (twi_chat, cs_chat) whose trained first assistant reply is over 300 tokens. Remove them whole, in
   descending `stable_hash("a8n1-twi-chat-long",1301,id)` order, until the share is >= 0.80. Removed items are never refilled or
   reused (not dev, not exemplars, not anything else).
2. **Stop** (back to the director) if the next removal would bring the Twi+CS token share under 0.22, or would remove more than 10%
   of the Twi+CS chat items in the mixture, or if no such item remains and the share is still under 0.80.
3. All 4.1 shares, floors and A6 R3 / ADDENDUM-6-NOTE-1 checks then run again unchanged. Any miss stops the build.
4. Report: `a8n1_step_b2: {ran, removed_twi_chat, removed_cs_chat, share_before, share_after, twi_cs_share_after}`. infra adds one
   synthetic test that ends at >= 0.80, one test per stop condition, and a check that B2 never runs while long-reply EN chat remains
   or while the share is >= 0.80.

Removing EN chat items with only short replies is not allowed, because it would lower the share. [E] B2 is unlikely to run, since
step B stopped with long-reply EN items still available.

## C. Step T guard reading (ADDENDUM-6-NOTE-1 N4.2), so that "step T exists" is true
In the ADDENDUM-7 dry run, step T stopped without removing anything ("the next removal would leave no_call under 4%"). no_call was
already at 3.03% before any removal, and step T removes from the **largest** class, which only raises the no_call share. Read
literally, the guard can never let step T act. It was meant to stop a removal from depleting a class (the ADDENDUM-2 R2 guards).
**Ruling:** the 4% guard applies to the class being removed from. Step T stops if the removal would bring **that** class under 4%,
or would leave Twi/CS tool items under 5,000, and the share is still over 0.30. A class that is already under 4% and is not being
removed from does not block step T. It is reported as `classes_under_4pct_before_t`. The 0.30 ceiling is unchanged, and this reading
makes it enforceable instead of always ending in a stop. [E] At 0.297, step T does not run. If the real share rises to about 0.31,
step T removes about 110 items from the largest class (under 2% of Twi/CS tool items).

## Amendment string
`RFC-0005-ADDENDUM-8-NOTE-1 (2026-12-26, after the ADDENDUM-8 dry run BUILD OK, before real assembly, training or any model output): six fix-B readings confirmed (K3/K6 cured only inside a pure K2/K4/K5 restore, post-check all K1-K8; refusal when the span has operands outside the number region; $..$ LaTeX by the standard spacing rule; 1,000,000 one number; segments joined while an English bracket or backtick is open; draw((0,0)--(15,0)); test corrected); A6 R3 step B unchanged; new step B2 only if share3 < 0.80 with no long-reply EN chat left: Twi/CS chat items with first reply > 300 tokens removed whole by stable_hash("a8n1-twi-chat-long",1301,id) until >= 0.80, stop at Twi+CS < 0.22, > 10% of Twi+CS chat removed, or none left; step T 4% guard applies to the class being removed from; no threshold changed.`

## Files written
- `rfcs/RFC-0005-ADDENDUM-8-NOTE-1.md` (this file). The orchestrator computes and records its sha256.

## Hand-off
- **systems-infra-engineer:** implement B2 and the section C guard reading, with their tests and report fields. Correct the K6 test
  case (A6). Add the count of long-reply EN chat items left after step B to the build report. Rerun the dry run. No change to
  `eval_vault/`.
- **evaluation-statistician:** no new work. Readings A1-A5 apply to the re-seal through the same pinned code.

## Open questions for the human
None. No threshold is loosened. Both steps only remove items by a fixed hash order and stop at the existing limits.

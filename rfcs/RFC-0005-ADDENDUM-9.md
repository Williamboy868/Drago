# RFC-0005 Addendum 9: B2 run 1 FAIL on end-of-turn (B2-c): a reply-length cap in the mixture, then the one repeat (dated amendment)

- Author: research-director. Date: 2026-12-28. Amends `rfcs/RFC-0005.md` 4.1 (chat reply length, a new rule) and the chat part of
  4.5 / ADDENDUM-4 B, under the RFC header rule. ADDENDUM-1 to -8 (and their notes) are otherwise unchanged.
- **When it applies.** After B2 rehearsal run 1 (48M nf1101, mixture 31e4a4e5, 0.61 GPU-h) and before the B2 repeat, B3 or any
  acceptance generation. No set T/C/S5 item has been generated or scored.
- **Thresholds.** None changes. B2-c stays at >= 95% of the 50 dev chat prompts with an end-of-turn within 256 new tokens. S3 stays
  at broken <= 8/160, with "no end-of-turn within 256" counted as broken. The 4.1 short-reply floor (>= 80% of replies <= 300
  tokens), the Twi+CS 0.22-0.35 band, the no-call bands, step T, A6 R3 and ADDENDUM-6-NOTE-1/ADDENDUM-8-NOTE-1 B2 stay as written.
  The frozen dev set is unchanged. **No declared deviation is needed.**
- **Failed-hypotheses check (H2-D15-DECAY-AKAN).** This addendum only removes chat items or trailing EN turn pairs. Nothing repeats,
  adds or up-weights any Akan item, and no refill is made. **Zero overlap.**
- **Classes:** unchanged (Scientific: none; Nuisance: peak LR only). The cap is a Fixed data rule.

## 1. Evidence
- B2 run 1: only B2-c failed (31/50 prompts with an end-of-turn). P1-P11 PASS with 0 skipped steps; assistant loss 2.874 -> 2.111;
  pooled dev valid-call 0.686; CPU/GPU parity PASS. B3 projection 4.31 h, an eager upper bound (B3 runs compiled).
- Debug (`experiments/sft_rfc0005/debug_trace.log`, about 0.9 confidence): no pipeline bug. The label mask, templating and decoding
  are correct. A CPU regen reproduces 31/50 exactly. The failures are run-on text, 7 of them repetition loops.
- What-if (`D:\drago_tmp_b1a_dev\lenfix\results.json`). In the frozen mixture, the first chat reply is over 256 tokens in 13% of
  en_chat, 50% of twi_chat and 49% of cs_chat; pooled first replies <= 256 is 0.687. A model that matches the data cannot reach
  95%, so the failure is a **spec conflict inside RFC-0005**. 4.1 allows up to 20% of replies over 300 tokens and has no limit near
  256, while 7 B2-c and 8.3 S3 need an end-of-turn within 256. The same conflict would hit S3 at 138M.

**Reading of 7 "On failure".** The mixture is built by the pipeline, so a mixture rule that makes B2-c reachable is a pipeline fix.
The RFC allows one repeat after a fix, and the repeat is not spent. This is not a rescue of a claim: no threshold is moved, and run 1
is reported as a FAIL.

## R1. Ruling: option 5a, cap 230 tokens, whole turns only
**Rule (assembly, after the ADDENDUM-7/8 fixes and before selection; replaces nothing, adds a cap).** A chat assistant reply's length
is its token count from the first token after `<|assistant|>` up to and including its `<|end_turn|>`.
1. **Twi/CS chat** (single turn pair, ADDENDUM-4 B): an item whose trained reply is over **230** tokens is dropped.
2. **EN chat**: keep the longest prefix of turn pairs in which every assistant reply is <= 230 tokens. If the first reply is over
   230 tokens, the item is dropped. Turns are never cut inside a reply.
3. Dropped items and removed turns are not refilled and not reused (dev, exemplars, anything else). The unused short Twi/CS chat
   items (at most 111/23, partly rated) are not added.
4. Selection, step T, A6 R3 (steps B/C), ADDENDUM-8-NOTE-1 B2 and every 4.1 share check then run unchanged on the capped pools.
   Steps B and B2 become no-ops, because every reply is then under 300.

**Why 230, not 256.**
- **Stop margin.** Infra's caveat is right: the 256-token generation limit includes the end token. Training only on replies of
  255 or fewer content tokens still puts much of the data close to the limit. A model's length distribution has a tail, and 7 of the
  31 failures were loops. A cap of 230 leaves about 10% (26 tokens) between the longest trained reply and the decoding limit, for
  both B2-c and S3.
- **Share margin.** Cutting EN removes more EN tokens than the cap removes Twi tokens, so the Twi+CS share rises as the cap falls.
  At 230 the share is 0.226 (what-if), against 0.2220 at 256 (option 4). Option 4 sits 0.002 above the floor, and a small difference
  between the what-if and the real build would stop it.
- **Cost.** At 230 the mixture keeps twi_chat 2171, cs_chat 578 and en_chat 10188 items, against 2456 / 649 / 11538 at 256.
  B3 is about 2.32 h at full packing (est.), down from 2.56 h.

**Rejected.**
- Options 1 and 3 drop whole EN items where option 4 keeps their short prefix. Option 3 still leaves 13% of first replies over 256.
- Option 5b (200) gives a larger margin but costs another 318 Twi chat items, for no evidence that it is needed.
- **Option 6 (truncate long replies at a sentence boundary and add an end token) is rejected without computing it.**
  (a) It writes replies that stop mid-answer (for example 4 of 10 requested items) and teaches the model to give incomplete
  answers. That works against S5 ("responds to the request").
  (b) Truncated items pile up just under the cap, so the model's training lengths concentrate near the limit. That is the opposite of
  the margin that B2-c and S3 need.
  (c) It would be a new text edit of reviewed Twi that no one has read.
  Keeping fewer complete Twi answers is better than keeping more cut-off ones.

## R2. Pre-registered fallbacks for the rebuild (no further choice after seeing results)
1. If the 230 build fails a share check: if Twi+CS < 0.22, rebuild **once** at cap **200** (option 5b, what-if 0.230), with the same
   rule; if it still fails, or fails any other check, stop. Any other share failure means stop. A6 R3 step C cannot help here (EN
   chat is already under 12,000).
2. EN chat under 12,000 is reported as `en_chat_under_rfc10_12k` (ADDENDUM-6-NOTE-1 N2) with the reason "ADDENDUM-9 R1 reply cap".

## R3. B2 repeat
- **The repeat uses the rebuilt mixture**, the same one B3 will train on. Everything else is as in run 1: nf1101, seed 1300, peak LR
  3e-4, 2 epochs, the frozen dev set and the same 50 dev chat prompts, all B2 pass conditions unchanged, and a budget of 1.0 GPU-h
  with a self-stop at 1.5 h.
- This is the one repeat allowed by 7. **If it fails any condition, cut 5 in 9.3 applies as written**: chat-only SFT, ids 13-16
  reserved, T1-T4 "not tested". There is no third run and no further mixture change for B2.
- Prediction [E]: P(B2-c >= 95%) is about 0.7. The data no longer contains replies the model cannot finish. The remaining risk is
  repetition loops at 48M, which is a model-size effect and does not apply to the same degree at 138M.

## R4. Effect on S3 and the rest of acceptance
- S3 is unchanged in definition and threshold. The cap removes the conflict for S3 in the same way. At 138M the trained replies are
  all <= 230 tokens, so "no end-of-turn within 256" now indicates run-on or looping, as S3 intends.
- S4, S5, T1-T4 and the sealed sets are unchanged and are not re-sealed (the cap applies to training data, not to eval items).
- Known effect to report: Twi chat items 4919 -> about 2171 (Twi tool items unchanged at 5000). The model is trained on shorter
  chat answers. Long answers are out of scope for this SFT and are listed in the model card. S5 judges replies of 256 tokens or fewer
  in any case.
- Reporting: B2 run 1 is reported as FAIL (B2-c 31/50), with the cause, this fix and the repeat result, in the paper's methods
  section. Numbers come from `paper/metrics.tex` macros.

## Amendment string
`RFC-0005-ADDENDUM-9 (2026-12-28, after B2 run 1 FAIL on B2-c 31/50 only, before the B2 repeat, B3 or any acceptance generation; no pipeline bug found; 4.1 vs 7 B2-c/8.3 S3 spec conflict resolved as a pipeline (mixture) fix under 7): chat reply length = tokens after <|assistant|> through <|end_turn|>; Twi/CS chat items with a reply > 230 dropped; EN chat kept to the longest prefix of turn pairs with all replies <= 230, dropped if the first is > 230; no refill, no reuse, no truncation inside a reply; all share checks unchanged; if Twi+CS < 0.22, one rebuild at cap 200, else stop; the B2 repeat uses the rebuilt mixture and is the only repeat (a further failure = cut 5); B2-c, S3 and all thresholds unchanged; sealed sets untouched.`

## Files written
- `rfcs/RFC-0005-ADDENDUM-9.md` (this file). The orchestrator computes and records its sha256.

## Hand-off
- **systems-infra-engineer:**
  1. Implement R1 in assembly, with tests: Twi/CS drop at 231 and keep at 230 (the end token counted); the EN prefix rule, including
     the case where the first reply is too long; no reuse; the R2 fallback to 200 at most once, then stop.
  2. Add report block `addendum9`: cap used, items and turns removed per stratum, per-stratum reply-length max and 95th percentile,
     the shares, and the token/step projection.
  3. Rebuild the real mixture (CPU), check every share and gate, build the new bundle and send the mixture sha.
  4. Then prepare the B2 repeat notebook (same settings, new mixture). It launches only after the orchestrator records this addendum.
- **evaluation-statistician:** no change to the sets or the seal. Score the B2 repeat's B2-c exactly as in run 1.
- **Orchestrator:** the B2 repeat (<= 1.5 GPU-h) is inside the approved SFT campaign and under the 8 GPU-h rule.

## Plain-language summary for the human
The small rehearsal model often did not stop talking within 256 tokens. That is because half of the Twi chat examples, and some
English ones, are longer than that, so the model learned long answers that the test cuts off. Nothing in the code was wrong. We now
keep only chat answers of 230 tokens or fewer, which leaves a safety gap below the 256 limit. Long English conversations keep their
first short turns. This roughly halves the Twi chat examples (about 4,900 to 2,200), but the Twi tool examples are unchanged and the
Twi share of the data stays above its 22% floor. We will not chop answers in the middle, because that would teach the model to stop
mid-answer. The rehearsal is then repeated once, as the plan allows. If it fails again, the plan's existing fallback applies (chat
only, no tool training). No pass mark changes, and your final check on 30/31 Dec is unchanged.

## Open questions for the human
None needing approval: no threshold changes and no deviation is declared.

# RFC-0002 and RFC-0003 amendment: how Akan is measured (2026-12-19)

Author: research-director. Signs no gate. Evidence: `eval_vault/FANTE_AND_CORRECTED_MIX_RULING.md`, `eval_vault/HELDOUT_S1_RULING.md` point 1.

**What had been seen.** The three learning-rate runs were scored on the old Twi and Fante blocks. No T-clean, F-clean, noise-floor or 138M score has been seen by the lab. These rulings rest on document counts, not on results.

**Terms.** T-clean and F-clean are the held-out Twi and Fante blocks without pages from the listed religious sites. Full F is the Fante block as frozen.

## 1. Rulings

| # | Question | Ruling | In force |
|---|---|---|---|
| 1 | E1 and the Akan term A | A = T-clean alone. E1 = 0.5 EN + 0.5 T-clean. Fante is reported only | Now |
| 2 | Fante half of G-b, KD2, KS3 (also K5 and KE2) | **Not dropped.** Kept on full F as a check that can only reject an arm | Now |
| 3 | W3 Fante | I recommend it stops being must-pass | **Accepted by the human 2026-12-19; in force** |
| 4 | FU-6, the precision rule | Accepted with four additions | **Accepted by the human 2026-12-19; in force** |
| 5 | LR138 | Yes: 0.5 EN + 0.5 T-clean on val, margin 0.01 unchanged | Now |

No minimum effect, guardrail margin, confidence level or seed count changes.

## 2. E1 and the Akan term

F-clean has 10 val and 6 test documents. The size rule needs 20 documents and 20,000 tokens, so KD6 fires and sends the case here.

| Option | Result |
|---|---|
| Keep one third Fante, using F-clean | Rejected. About 3 effective documents would carry a third of the Akan score |
| Keep one third Fante, using full F | Rejected. It is 50% religious in val and 68% in test, and this endpoint was registered as non-religious |
| **T-clean alone** | **Chosen.** The only Akan block that is both non-religious and large enough |

- **This is a real loss, not a cleanup.** RFC-0003 section 6.3 says the Fante term is not quietly dropped. It is dropped here openly, and the claim shrinks with it (section 6).
- The change applies to H2, H3, H5 and H7, and to KS1, KD3, the token curve and the continuation trigger wherever they use A.
- **Full F and the old E1 are reported beside the new ones.** If the old and new E1 disagree in sign, the paper says so.
- E1 may not be re-weighted towards English if T-clean later proves too noisy.

## 3. The Fante guardrails

Removing these checks would make every arm easier to pass, so they stay in a one-way form.

- **Rule:** the original limits and statistics are applied to full F. G-b, KD2 and KS3 use 1% relative; K5 uses 3%. A breach has its original consequence.
- **Staying inside the limit proves nothing about Fante.** It is reported as "no harm detected on a mostly religious Fante set".
- **Why full F is usable here:** it passes the size rule (27 val, 25 test documents), and the arms compared read the same listed-site content. It is not usable to show that Fante is good.
- **Cost:** a noisy set may reject a good arm. I accept that error rather than the opposite one.
- The Twi half of each guardrail moves to T-clean.

## 4. W3 Fante

**ACCEPTED by the human 2026-12-19. In force.** W3 Fante is reported as "not tested".

**Recommendation to the human: stop treating it as must-pass.** W3 was frozen, and it was a condition of a "working model", so the human decides.

- **Why:** the 48M comparison model trained on the same religious sites that make up most of this test, and the 138M will skip them. A fail could mean only that the 138M read less of that text. A pass would not show good Fante.
- **What replaces it:** nothing with equal force. Full F is reported with its religious share. The human's rating of Fante texts (W4) is also reported only, with at most 14 prompts instead of 20. The statistician resets that count before generation.
- **Result label:** "not tested", never "passed".
- **W3 Twi stays must-pass**, on T-clean.
- Until the human answers, the frozen check stands, and no 138M score is used to settle it.

**Sentence for the human:** "We do not have enough ordinary Fante text left to test the model fairly, so may we report Fante as 'not tested' instead of requiring it to pass, knowing that we then cannot say the model works in Fante?"

## 5. The precision rule (FU-6)

**ACCEPTED by the human 2026-12-19, with the four additions. In force.**

**The problem.** The current rule wants the 95% half-width of the loss itself to be at most 0.005 nats per byte. T-clean has about 12.0 effective documents in val and 5.6 in test, so it is expected to fail.

**Ruling: accept the statistician's amendment.** On the first two corrected noise-floor seeds (1101 and 1102), the 95% half-width of the paired relative difference must be at most 0.25%, for English and for T-clean, in val and in test. The bootstrap draws whole documents.

**Why this is not just an easier test.** Our decisions compare two models on the same documents, and the new rule measures that error. The old rule measures how well the set represents all Twi. **On that question T-clean fails, and the paper must say so.**

**Additions, because about six effective documents can make an interval look too narrow:**
1. **The old figure is still published**, marked as failing the original rule if it does.
2. **Largest-document check.** A favourable E1 or T-clean result counts only if its sign holds after removing the T-clean document with the most bytes.
3. **Unresolved is not passed.** In any real comparison, if the T-clean half-width is larger than the guardrail limit itself, the guardrail is "not resolved", and the arm is not adopted.
4. **No second loosening.** If T-clean misses 0.25%, no E1 result that depends on Akan is claimed, the noise gate condition is not met, and the case returns to me.

The two seeds share one data mixture. Passing therefore does not prove that comparisons across different mixtures are precise, which is why addition 3 applies every time.

**What the human must accept**
- A pre-registered check is replaced before it is run, because it was expected to fail.
- Twi results describe 27 test documents, with weight on about six of them, and not Twi in general.
- If the new check also fails, the paper has no ten-seed Twi loss claim.

**If the human refuses,** the old rule stands. T-clean is then expected to fail, with the consequence in addition 4. No checkpoint is used for the precision check before the answer is recorded.

This does not delay nf1101, LR138 or the main run.

## 6. Does this weaken the main claim?

**Yes.** The registered claim covered English and Akan including Fante. It now covers English and one small set of Twi and unlabelled Akan. The arithmetic of the test is unchanged; its reach is smaller.

**The paper can no longer claim**
1. That Drago, or any recipe or design choice, works for Fante or improves it.
2. That a choice is safe for Fante. At most: no harm detected on a mostly religious set.
3. A result for "Akan" as a whole. The wording is "Twi and unlabelled Akan, 27 held-out test documents".
4. That the Twi loss is precise as an estimate for Twi in general.
5. That the 138M passed a Fante check.

**It can still claim**
- The English results, within their existing limits.
- A paired comparison on T-clean, if section 5 is met.
- The finding itself: about 78% of the source-labelled Fante web training text comes from religious sites, and normal tagging missed it.

A poor Twi result stays a result. None of these rulings may be used to set it aside.

## 7. LR138

**Approved.** Score E1 as 0.5 EN + 0.5 T-clean on **val**, with the registered margin and tie rule. This check catches a badly wrong learning rate. It supports no claim, so T-clean's small size is acceptable here.

The statistician's separate check stands: the three saved 48M learning-rate checkpoints are scored on T-clean val before corrected seed 1101 starts.

## 8. Follow-up

- **Human:** W3 Fante (section 4) and the precision rule (section 5).
- **Statistician:** update the held-out spec, confirm that the one-way Fante rule can be computed, and reset the W4 Fante count. Also check whether the 33 Fante prompts in RFC-0002's native rating can still be supplied from 7 documents.
- **Infra:** pass the held-out exclusion list (sha256 `4d50b419...`) to the val scorer for LR138.
- **`failed_hypotheses`:** empty when read on 2026-12-19; no overlap.

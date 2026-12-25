# RFC-0003 amendment: acceptance set for W4 and primary r_ref for W5 (2026-12-24)

Owner: research-director. Written before any generation by d138-main-a. No model output has been seen. No item text appears here.
Evidence: `eval_vault/specs/acceptance_w4_w6.md` v1.0.0 (sections 2-4), `eval_vault/FOUR_WEEK_RULING.md` section 2 and its 2026-12-19 amendment, `eval_vault/specs/register_control.md` sections 2 and 11, and the human entries of 2026-12-24 in `state/verification_state.yaml` (W4 Twi pass mark 24 of 40 with additions a-c; W4 Fante dropped).

## Decision 1: the W4 prompt set is r1
**Ruling.** Use set **r1** (seal `741a87a7b067b3fcaa1d097f238e5397ecf5d80423ec4c82c236bbc20ba7e92e`). The asruled set (seal `462dc86c...`) is never generated, now or later. The choice is final once generation starts. Running the other set after seeing results would be set-shopping, and it is not allowed. This ruling still needs the human's agreement, which the orchestrator will ask for. If the human chooses asruled, that set is run exactly as sealed, and a void rating under addition (a) is reported as void.

**Reason.** The defect is in the measuring instrument, not in the model, and it was found before any output existed. In asruled, 19 of 40 prompts are defective (47.5%, against a 20% rubric limit), and at least 8 of 20 controls are defective. Addition (a) needs 17 of 20 controls to get YES, so the rating would probably be void whatever the model does. Prompts taken from dictionary headwords and numbered proverbs ask for a "continuation" of text that is not running prose, so a NO there says nothing about Twi generation. r1 leaves the decision rule as it was: pass mark 24 of 40, the same question, seeds, decoding, sampling, and additions a-c. This is not scope narrowing because no threshold moves and no claim gets smaller. r1 replaces broken inputs before measurement. It does not rescue a result.

**Limitations to report with the W4 result (mandatory):**
1. Reduced independence. The 40 prompts come from 15 documents. 12 come from 3 MoE documents, and 5 long documents give more than 2 prompts each. The effective sample is smaller than 40. Report YES counts by source (fineweb2_twi vs MoE) and by document, and give a document-clustered interval alongside the 24-of-40 verdict.
2. 2 of the 40 prompts come from the test split, not val.
3. MoE school text (register `na`, Asante and Akuapem Twi) is a different register from web Twi. Report whether MoE documents were in the training mix.
4. Controls come from only 9 test documents (at most 3 per document), so the check under addition (a) is less independent than 20 separate documents would be.
5. The exclusions are listed: all `ia_akan` documents (scanned old-orthography dictionaries and proverb lists) and 4 non-Twi pages. The result therefore says nothing about old-orthography or list-format Twi.
6. Fante generation is "not tested". The human cannot rate Fante as a native speaker.

## Decision 2: the primary W5 r_ref is 0.0238 (as registered)
**Ruling.** W5 reports **r_ref = 0.0238** as primary (109 documents, 65,695 words), so the M-PURE target is 4.38%. **0.0336** off the listed religious sites (15 documents, 3,008 words; target 5.36%) is reported next to it as a secondary reading, with the block-T off-site value 0.0331. The r1 exclusions do not change the registered value (0.0238).

**Reason.** The registered value was fixed before any output, and it gives the stricter target. Choosing the off-site value would loosen the M-PURE target by about 1 pp. That value rests on about 3,000 words from 15 documents, too few for a stable rate. Loosening a target, even on a report-only metric, needs stronger evidence than this. The off-site value is still informative because it matches the register the model was trained on and prompted with, so it is reported and not discarded.

**Limitation to report:** 94 of the 109 reference documents are pages from religious sites that the main run skipped. The primary r_ref therefore mostly describes religious-site register, not the training register. If M-PURE falls between 4.38% and 5.36%, the report must say explicitly that the verdict depends on which r_ref is used. W5 is report-only. KS2, KS6, KS7, M-CTRL and H6 remain unsettled (register_control section 11), and this ruling does not settle them.

## Not changed
No gate, pass mark, seed rule, decoding setting or W6 limit changes. W6 N = 140 (40 Twi + 100 English) with a limit of 7 each, as in the spec. `failed_hypotheses` is not touched: this ruling concerns the evaluation instrument, not a hypothesis.

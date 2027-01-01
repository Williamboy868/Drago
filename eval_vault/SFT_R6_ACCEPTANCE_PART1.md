# RFC-0006 acceptance, part 1: S1, S2, S4, S3 broken half, S5 sheet A (2026-12-31)

Owner: evaluation-statistician. Model of record r6-lr1e-4 `01024c68b7cdce8fc4d924a3f0f9e3a1a7044287a885bfc56ff6d00c17f35a8b`, base `15a54e4b...`, code bundle `33864802...`, repo HEAD `b9ab6454`. No item or reply text in this file.

## Verdicts

| Check | Numbers | Threshold | Verdict |
|---|---|---|---|
| S1 | CPU 1.7873298, GPU 1.7873367 mean target loss, 20 conversations / 3,651 targets; rel diff 3.9e-6 | <= 1% | **PASS** |
| S2 | BLiMP 78.778 -> 77.634, drop **1.144 pt** (paired 95% CI 0.907-1.377); EN test loss rise 2.352% (CI 2.322-2.383%); T_clean test rise 0.498% (CI -0.029-1.245%) | drop <= 1.0 pt; rises <= 3% | **FAIL** (BLiMP) |
| S3 broken half | broken 11/160 (8 no end-of-turn + 3 w6_check: 2 distinct4_lt_half, 1 lt5_words); EN 4, TW 6, CS 1 | <= 8/160 | **FAIL** |
| S3 copied half | not run (Kaggle CPU copy-scan) | <= 8/160 | pending, cannot change the S3 verdict |
| S4 | EN 100/100 English (Wilson 96.3-100%); Twi+CS 58/60 (88.6-99.1%): TW 38/40 (2 classed Twi), CS 20/20 | >= 95/100 and >= 55/60 | **PASS** |
| Probe (R) | English EN 10/10, CS 10/10, pooled 20/20 (Wilson 83.9-100%) | none | reported |

S3 is decided: broken 11 > 8, so the grader returns FAIL whatever the copy scan finds (`score_rows` rule). The copy scan is still needed for the R cross-tab S5 x copied.

S2 is a point-estimate rule (`sft_accept.score_s2`); the paired 95% CI of the BLiMP drop (0.907-1.377) contains 1.0, so the exceedance is not certain, but the sealed rule compares the point estimate: FAIL. Base reproduces d138 exactly (BLiMP, EN, T_clean abs diff 0.0). Dev rule 2.3 had no BLiMP term, so Run 1 eligibility did not screen for this.

Two S3/S4 rows to note: the 2 Twi-classed TW replies are the S5 not-shown rows (scored NO). Both of them, plus 4 other TW replies, are also S3-broken.

## Checks done before scoring
- Seal `d95bbb13` = SEAL_SHA256; spec `9d4922cf`, grader `780ad986`, RFC `a3356c83`, NOTE-1 `1fa397ef` all equal the seal. Grader selftest PASS.
- Hub files `sft/rfc0006/run2/01024c68b7cd/` all equal the dispatched shas: s1.json `6b9458ef...`, gens_set_C.jsonl `e2d3a87d...`, gens_probe_r6.jsonl `dd5bf637...`, s2.json `679a0d75...`, run_1798689790.json `463847a4...`.
- run JSON: MoR `01024c68`, seal `d95bbb13`, bundle `33864802`, mix `e81997d5`, set_C `5322d0bd`, set_C_meta `3fde1452`, probe `4fae9abd`, probe seeds `86f04999`, s2 payload `b17c9869`.
- Generations: 160/160 set C and 20/20 probe, one each, phase chat; every seed equals the seed rule and the sealed seed files (`b8274fe2`, `86f04999`). Stop id 12 on 152/160 (set C) and 19/20 (probe); no missing generations.
- S1 selection re-derived independently: mix_r6 manifest `e81997d5` from hub, mixture.jsonl content `bb9c2f76` = manifest; the 20 lowest `stable_hash("s1-loss", id)` non-replay items equal `s1.json` conversation_ids in order.
- s2.json: tool `44c598bd` (= seal), sft `01024c68`, base `15a54e4b`, TEST_RUN_NOT_VALID false. Its `rfc` label reads "RFC-0005 S2" (fixed string in the sealed s2_gpu.py 1.0.0), not a defect.

## S5 sheet A (built by `sft_accept_r6.py sheets`, unchanged)
- 88 rows: 58 shown Twi/CS replies + 20 EN reference + 10 mismatched controls; 2 Twi/CS replies not English by S4 -> scored NO, not shown. Max possible S5 YES = 58/60; pass needs >= 36.
- Human sheet: `eval_vault/outbox_r6/r6_s5_sheet_A.csv` sha256 `6e8ca8c03befa97ffc9830dd00c606ee22e0f9f30a6e82d4b0b5e9585b689afb` (byte copy of the grader output) and the same rows as `r6_s5_sheet_A.xlsx` `48dba1b2c82bf7b79e1a267f6009d90ee50639f4aa1d88d2c47b1eb7ffa8ae35` (YES/NO dropdown, question on tab "question"; built by `tools/r6_sheet_xlsx.py` `730dea85`, byte-reproducible, round-trip to-csv tested). Columns row/request/reply/answer/comment; no kind or item id.
- Private, statistician only: `eval_vault/sft_acceptance_r6/s5_private/` key.json `b5f7c14a...`, sheet_A.csv `6e8ca8c0...`, sheet_B.csv `7a78450b...` (not released until sheet A is returned).

## Output files (statistician only)
- `eval_vault/sft_acceptance_r6/scored_run2/s1_s2.json` `5a73a081...`
- `eval_vault/sft_acceptance_r6/scored_run2/chat_s3broken_s4.json` `fc6e6484...` (S3 without copy reports + S4, per-row flags)
- `eval_vault/sft_acceptance_r6/scored_run2/probe.json` `fef6ee1f...`
- Downloaded inputs: `eval_vault/sft_acceptance_r6/run2_inputs/sft/rfc0006/run2/01024c68b7cd/`

## Consequence (for the orchestrator and research-director; not a ruling on release)
S2 and S3 are must-pass and both FAIL. Under the RFC-0006 rule set, Tier 2 release requires S1-S4 to pass, so this model of record cannot meet it whatever S5 gives. Whether to rate sheet A anyway (S5 then informs the record only) is a decision for the director and human. No seed was re-run and no cut-off was changed.

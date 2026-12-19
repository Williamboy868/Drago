# Held-out near-duplicate resolution for shard set s1 (evaluation-statistician, 2026-12-10)

Evidence: `state/handoff/neardup_s1/heldout_neardup_report.json`, produced by `eval_vault/tools/heldout_neardup_scan.py` v1.0.0 (tool sha256 f66e2b4e1cb6...). The run covered held-out manifest sha256 f6dbce776f1f32dc..., train manifest sha256 50959f341f8216dd... and tokenizer vocab sha256 aeba3fe9.... There were 306 held-out documents in scope (all of `fineweb2_twi`, `fineweb2_fat`, `ia_akan`, `moe_curriculum`, religious included). They were compared with 80,792 Akan training documents (21.9M tokens). The positive control held: the 4 known exact duplicates were found.

Flag rule, pre-registered in `HELDOUT_S1_RULING.md` point 2b before the scan ran, and applied unchanged: a pair is flagged when it is an exact duplicate (same text_hash), or J5 >= 0.5, or c13 >= 0.2. J5 is the Jaccard similarity of 5-word shingles. c13 is the share of the smaller document's 13-grams found in the other.

## Ruling

1. **The 8 near-duplicate documents below are dropped** from every held-out set: val, test, every block, sub-stratum and religious stratum, and KD6 counting. They are **not** returned to training. This is on top of the 4 exact duplicates already dropped by the read-time exact rule. In total 12 documents leave the held-out set.
2. **The two fineweb pairs with low J5 are dropped too.** Their J5 is 0.17 and 0.25, but they are flagged on c13 (0.28 and 0.24): about a quarter of the smaller page's 13-grams occur verbatim in the other page. The flag rule was fixed before the data was seen, and I do not change it after seeing which pairs it catches. The cost is 1,713 tokens. In the `fineweb2_twi` pair, the dropped document is the non-religious page (block T), and its partner is a religious page (report-only). A non-religious page that shares a quarter of its 13-grams with a religious page is partly religious content, so removing it from T is the conservative side.
3. **Clusters, such as the Mfantse book-3 triple, are resolved greedily.** Documents are visited in ascending key order (split rank with val = 0 and test = 1, then file path relative to `heldout/`, then offset). A document is dropped when it is flagged-linked to a document already kept. The val learner version `LM_Mfantse-book-3LVersion` is kept. Both test copies (`Mfantse-LM-book-3` and `Mfantse-LM-book-3-1`) are dropped: the first by the exact rule, the second here. Running the exact rule first or folding it into the greedy pass gives the same result.
4. **No held-out document is a near copy of training text** (flagged against training: 0). The largest share of a held-out document's 5-word shingles found in one training document is 0.18 (a `fineweb2_twi` page). For MoE documents the largest is 0.047. One religious `fineweb2_twi` test document shares **1** of its 595 13-grams with training (`test/fineweb2_twi/6c1ba686cd_82210bb63c_000_00000.parquet_4-7.u16@5311`). It is report-only, below every flag, and FU-2 cross-checks it. It needs no action unless FU-2 also reports it.

## Drop list (pinned; locator = file relative to `heldout/` + `@` + token offset)

| # | Dropped locator | tokens | kind | kept partner |
|---|---|---|---|---|
| N1 | `test/moe_curriculum/stg_178cb61c9b_8c559e4_LM_Asanti-Twi-book-3Lversion.pdf.u16@0` | 5,340 | cross-split, J5 0.94 | `val/moe_curriculum/stg_072f2787ac_209f3c_Asanti-Twi-book-3-LM-TVersion.pdf.u16@0` |
| N2 | `test/moe_curriculum/stg_1f04f15724_8ae93f4e79_Mfantse-LM-book-3-1.pdf.u16@0` | 14,275 | cross-split, J5 0.56 | `val/moe_curriculum/stg_acb6dafef3_72bec6b2b0_LM_Mfantse-book-3LVersion.pdf.u16@0` |
| N3 | `test/moe_curriculum/stg_9eda45c835_5c_LM-Akuapem-Twi-section-7-TVersion.pdf.u16@0` | 3,216 | cross-split, J5 0.89 | `val/moe_curriculum/stg_737ba5f495_23_LM-Akuapem-Twi-section-7-LVersion.pdf.u16@0` |
| N4 | `test/moe_curriculum/stg_c567ce7c62_9d1_LM-Asante-Twi-section-5-TVersion.pdf.u16@0` | 6,400 | cross-split, J5 0.70 | `val/moe_curriculum/stg_fc46944602_c35_LM-Asante-Twi-section-5-LVersion.pdf.u16@0` |
| N5 | `test/moe_curriculum/stg_7707814bd4_4954c27e7d_Akuapem-Twi-LM_Year-3-LV.pdf.u16@0` | 7,500 | within test, J5 0.92 | `test/moe_curriculum/stg_604311c892_ca649d2557_Akuapem-Twi-LM_Year-3.pdf.u16@0` |
| N6 | `test/moe_curriculum/stg_9f9def5795_32ffc2_LM-Mfantse-section-8-TVersion.pdf.u16@0` | 6,852 | within test, J5 0.86 | `test/moe_curriculum/stg_652151a8f5_d0d505_LM-Mfantse-section-8-LVersion.pdf.u16@0` |
| N7 | `val/fineweb2_fat/7e60b84274_25ae84a63c_000_00000.parquet_0-1.u16@0` | 546 | within val, c13 0.28 | `val/fineweb2_fat/39ec2b9225_25ae84a63c_000_00000.parquet_0-1.u16@1754` |
| N8 | `test/fineweb2_twi/b6d14cca4a_f28f53a31f_000_00000.parquet_0-4.u16@9864` | 1,167 | within test, c13 0.24 | `test/fineweb2_twi/4546297520_82210bb63c_000_00000.parquet_4-7.u16@0` (religious) |

Total: 8 documents, 45,296 tokens: val 1 / 546, test 7 / 44,750.

## Expected result (infra's audit must reproduce it exactly)
| | val tokens / docs | test tokens / docs |
|---|---|---|
| Block T | 78,413 / 82 (unchanged) | 58,823 / 71 |
| Block F | 35,394 / 27 | 35,542 / 25 |
All four are measurable (at least 20,000 tokens and at least 20 documents).

## Text for infra (the orchestrator passes it on word for word; infra cannot read eval_vault)
> **Held-out near-duplicate drop, shard set s1 (statistician ruling 2026-12-10).** In `drago_train/heldout.py`, after the existing exact dedupe, drop a pinned list of 8 held-out documents. Each is identified by its locator `<file relative to heldout/>@<offset>`: N1 to N8, as listed by the orchestrator.
> 1. Apply the list only when the held-out manifest sha256 equals `f6dbce776f1f32dc357e837cc695cce5852710e608999192e3975fde632e3312`. On any other manifest, raise. A new shard set needs a new scan and a new list; the list never carries over silently.
> 2. Each locator must exist in the sidecars and have the n_tokens listed. Otherwise raise. Never skip silently.
> 3. Dropped documents leave every held-out consumer: val and test loss, blocks T and F, sub-strata, the religious stratum, KD6 and the audit tables. They are not added to training.
> 4. The audit prints a third stage, "near-duplicate drops: 8 docs, 45,296 tokens (val 1 / 546, test 7 / 44,750)". After it, KD6 must read exactly: T val 78,413 / 82, T test 58,823 / 71, F val 35,394 / 27, F test 35,542 / 25. Any other number means the list was misapplied.
> 5. The rule behind the list, for the record (you do not recompute similarity): a pair is a near duplicate when it is an exact duplicate, or the Jaccard of 5-word shingles is at least 0.5, or at least 20% of the smaller document's 13-grams are in the other. Documents are visited in key order (split rank val = 0 and test = 1, then path, then offset). A document is dropped if it is linked to a document already kept. The val copy therefore always wins over the test copy, and inside a split the lowest locator wins.
> 6. Add a test: a fixture manifest with a listed locator is dropped; a wrong sha256 raises; a missing locator raises.

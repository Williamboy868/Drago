# Result: same-size public reference models on the W2/W3 measurements (v1.0.0, 2027-01-01)

Owner: evaluation-statistician. Spec `specs/baselines_fair_d138.md` v1.0.0, sha256 `4cb1666f99e13bf4e3afb8d1108a43937f1ed0103b0151a4c83940f2e7516ff5` (sealed before any reference score existed; unchanged). Tool `tools/baselines_fair_d138.py` 1.0.0 `f4d12764...`, notebook `kaggle_baselines_fair_d138_gpu` 1.0.0. One Kaggle session, T4 x1, **0.71 GPU-h** (wall), test split, 3,223 documents, locators `774bea29...`.

**Status: DESCRIPTIVE, single seed (one checkpoint per model), NOT an acceptance test, NOT a gate input, NOT claim-grade.** The W2 and W3 verdicts stay as registered (against nf1101). Nothing was re-run.

## 1. Inputs checked
- All 10 output files were re-hashed by the statistician against the SEND block and `outputs_manifest.json`, and again after they were copied to `baselines_fair_d138/run_output/`: `prep.json` fda2dcab, `results_baselines_fair_d138.json` cf589e1f, `scores/blimp_drago_d138.json` 90c0392c, `scores/blimp_pythia_160m.json` 86112dd1, `scores/blimp_smollm2_135m.json` 150ce36b, `scores/heldout_drago_d138.json` bb7b1a50, `scores/heldout_pythia_160m.json` 7ee5e822, `scores/heldout_smollm2_135m.json` d6ff98f9, `outputs_manifest.json` 31136f62, `SEND_THIS_BLOCK_BACK.txt` 3ed97553. All match.
- The models are identified by their hashes: Drago `15a54e4b...`, SmolLM2-135M `80521b40...`, Pythia-160m `29d2e457...`. Counts are EN s3 1,958 / s2 1,169, T 71, T-clean 27, F 25, as pinned.
- **Independent recomputation.** From the stored per-document nats and the record's byte counts (`heldout_doc_nats.json` 85d0bbe7), the spec's own function `acceptance_d138.paired` (de34c696, 10,000 reps, seed 20261224) reproduces all 12 paired deltas and 95% intervals in the results file with difference 0. This is a CPU bootstrap of stored numbers. No model was run.
- Sanity checks 7.1, 7.3 and 7.4 pass. Drago's rescoring reproduces the record: the largest relative difference of L per block is 2.1e-9 (tolerance 1e-4), and rescored BLiMP equals the record 0.7878 exactly. `HARNESS_MISMATCH` = False.

## 2. Ruling on the failed check `pythia_160m_short_docs` (check 7.2)
**What it tests.** It takes the 20 shortest English test documents that fit in a single window, in the model's own tokenization. For each it compares the windowed held-out scorer with one direct pass of `Scorer.score` (the BLiMP scorer). They must agree within 1e-3 nats per document.

**What happened.**

| Model | Largest difference (nats per document) | Result |
|---|---|---|
| Drago | 5.9e-5 | pass |
| SmolLM2 | 2.7e-4 | pass |
| Pythia-160m | **8.38e-3** | **fail**, 8.4x the tolerance |

- For Pythia, the 20 check documents have 70 to 98 scored targets, 7,972 stored bytes in total, and per-document nats of 245 to 434. The file stores only the largest difference, not the per-document ones, so which document failed is not known.
- Relative to a document's loss the difference is at most 3.4e-5. That is below the 1e-4 relative tolerance the spec uses for Drago's rescoring.
- **Likely cause (not proven).** Both paths use the same hidden-state function: fp32, eager attention, right padding with the attention mask. They differ only in how documents are batched, the padded length, and `logsumexp` versus `log_softmax`. So this is a numerical-consistency difference, not a different sequence definition. Pythia's known large activations make fp32 round-off larger, which would fit. This cannot be confirmed without a re-run, and none was made.

**Effect on each block (worst case).** Take the worst rate per token: 8.38e-3 nats divided by the fewest targets among the check documents (70), which is 1.20e-4 nats per token. Apply it to every token of every Pythia document. It moves Pythia's L by at most:

| Block | Worst-case shift (nats per byte) | Distance of the nearer CI end from 0 | Margin |
|---|---|---|---|
| EN | 2.6e-5 | 0.0178 | about 690x |
| en_s2 | 2.6e-5 | 0.0018 | about 70x |
| T | 6.2e-5 | 0.748 | more than 10,000x |
| T-clean | 6.2e-5 | 0.699 | more than 10,000x |
| F | 6.3e-5 | 0.530 | more than 8,000x |

- **Stress test.** Every Pythia document was shifted by plus or minus 1x and 10x this rate times its target count, and the paired bootstrap was rerun. No interval changed sign. The worst case was en_s2 at -10x, where the interval moved from [-0.0090, -0.0018] to [-0.0088, -0.0016].
- The single-model intervals for Pythia's L move by the same amount or less.
- **BLiMP is not affected.** Check 7.2 tests only the windowed held-out path. BLiMP is scored by `Scorer.score` for all three models.

**Ruling.** The spec does not say what follows from a failed check 7.2. Section 7 says only that any failed check is reported. Only check 7.3 triggers `HARNESS_MISMATCH`, and rule 8.8 gates only a result where Drago is below SmolLM2 on English, which did not occur. On the most conservative reading, the **Pythia held-out rows are usable with a stated caveat**:
- They are reported beside nf1101, with the failed check disclosed in the table note or the text.
- A comparative sentence about Pythia is allowed only because the worst-case bound cannot change any reading (every margin is more than 10x, and the builder asserts this).
- If a later investigation finds an error in the windowed path that is larger than the bound, the Pythia held-out rows are withdrawn (Arc D), not patched with a caveat.

The Pythia BLiMP row and all SmolLM2 rows are usable as they are. Required caveat sentence (meaning fixed, wording may be adapted): *"For Pythia-160m one harness self-check failed: on the 20 shortest English test documents the windowed scorer and a direct pass differed by up to 0.0084 nats per document (tolerance 0.001); applied as a worst case to every token, this moves its loss on any block by at most 0.00006 nats per byte, which changes no reading."* Use macros `\MetricsFairChecksShortDocsMaxDiffNatsPythia`, `\MetricsFairChecksShortDocsTolNats`, `\MetricsFairChecksPythiaBoundMicroNatsPerByteF` (in micro-nats per byte; divide by 1e6, or quote "at most 0.0001" at 4 dp).

## 3. Readings under the sealed section 8, and the permitted sentences
delta = L(Drago) - L(reference), in nats per stored byte. Negative means Drago has the lower loss. 95% paired document bootstrap.

| Block | SmolLM2-135M: delta [95% CI] | Reading | Pythia-160m: delta [95% CI] | Reading |
|---|---|---|---|---|
| EN (0.8 s3 + 0.2 s2) | +0.0717 [+0.0699, +0.0736] (+11.9%) | Drago **higher** | -0.0198 [-0.0218, -0.0178] (-2.9%) | Drago **lower** |
| T-clean (27) | -0.6412 [-0.7011, -0.5435] (-37.9%) | Drago lower | -0.8047 [-0.8664, -0.6990] (-43.3%) | Drago lower |
| T-clean without its largest document (35,585 B) | -0.6263 [-0.7125, -0.5157] | Drago lower | -0.7889 [-0.8791, -0.6664] | Drago lower |
| T full, "Twi all" (71) | -0.6260 [-0.6603, -0.5842] (-35.3%) | Drago lower | -0.7960 [-0.8335, -0.7477] (-40.9%) | Drago lower |
| F full, source-labelled Fante (25; 19 of 25 documents and 69.5% of bytes from religious sites) | -0.4399 [-0.5523, -0.3652] (-24.4%) | below 0, **descriptive only** | -0.6059 [-0.7181, -0.5299] (-30.7%) | below 0, **descriptive only** |
| BLiMP, accuracy delta | -0.0163 [-0.0196, -0.0131] | Drago **lower accuracy** | +0.0019 [-0.0014, +0.0051] | **no difference resolved** |

- **Levels** (nats per byte): Drago EN 0.6742, T-clean 1.0528, T 1.1481, F 1.3655; SmolLM2 0.6025, 1.6940, 1.7741, 1.8054; Pythia 0.6940, 1.8575, 1.9441, 1.9715.
- **BLiMP** (paradigm mean of 67 paradigms, 60,293 items): Drago 0.7878 [0.7848, 0.7907], SmolLM2 0.8041 [0.8012, 0.8069], Pythia 0.7859 [0.7830, 0.7888].
- Secondary variants (spec 4(a) and (b): without the final end-of-text target, and with the decoded-byte denominator) have the same sign in every block. They are reported and never used in a comparative sentence.

### Sentences, word for word where the spec fixes them
Every comparative sentence carries the scope clause of rule 2: **"(one checkpoint each; intervals over test documents [BLiMP: items]; training-seed variance not measured)"**. No sentence reads a between-model difference as a property of the model, the architecture or the recipe.

- **English (EN).** "Drago has higher held-out loss per byte than SmolLM2-135M on this test block." "Drago has lower held-out loss per byte than Pythia-160m on this test block." The two references disagree, so **"lower than same-size public models" is not permitted for English.** Each model is named with its own result. The SmolLM2 result is reported even though it does not favour Drago.
- **Twi, T-clean and T full.** "Drago has lower held-out loss per byte than SmolLM2-135M on this test block" and the same for Pythia-160m. Both references resolve lower, so in the abstract and conclusion Drago **may** say "lower held-out loss per byte than same-size public models" on the Twi test block. Rule 3: this must be in **the same sentence** as the English result against SmolLM2. Rule 4: it must be marked as expected from the reference models' training data. T-clean keeps its sign without its largest document against both references.
- **Fante (F).** The Fante claim stays "not tested" (rule 6). The F rows go in the table as descriptive values, printed with their religious-site share (19 of 25 documents, 69.5% of bytes). There is no comparative sentence about Fante in the abstract or conclusion. In the body, write only "loss on the source-labelled Fante held-out set" with the numbers and the share, not "Drago is better at Fante".
- **BLiMP.** "Drago has lower BLiMP accuracy than SmolLM2-135M." Against Pythia-160m: "no difference resolved". Do **not** write "tie", "matches", "on par" or "comparable". The sealed wording is "no difference resolved". Add rule 7: BLiMP has been public since 2019 and may be in either reference corpus; this was not audited.
- **Allowed abstract and conclusion sentence.** This is a template that meets rules 2-4. The author may shorten it but must keep every element: *"On the Twi test block, Drago has lower held-out loss per byte than two same-size public models (SmolLM2-135M and Pythia-160m), while on English it has higher loss than SmolLM2-135M and lower loss than Pythia-160m (one checkpoint each; intervals over test documents; training-seed variance not measured). The Twi difference is expected from those models' English-centric training data and is not evidence for the architecture, the training recipe or the data mixture."* If BLiMP is mentioned: *"... and lower BLiMP accuracy than SmolLM2-135M, with no difference resolved against Pythia-160m."*
- **English exposure caveat (rule 5; required wherever the SmolLM2 English row is discussed).** *"According to its model card, SmolLM2's training data include FineWeb-Edu, the source of our English held-out block, which is held out from Drago only; SmolLM2 may therefore have trained on these documents, and its lower English loss cannot be put down to data scale alone. Pythia's Pile predates FineWeb-Edu, but both draw on Common Crawl. This exposure was not audited."* **The author must check the SmolLM2-135M model card and cite it (and the Pythia/Pile paper or card). Cite the cards, not this file.** The claim must come from the card as read, and its citation must pass `verify_citations.py`.
- **Text caveat (section 3).** The reference models read the tokenizer-v0-normalised text. On English, the decoded text is 0.16% (s3) and 0.23% (s2) of bytes shorter than the stored text, because of the intra-word apostrophe folding. The direction of the effect is unknown. The Twi and Fante text is byte-identical. The denominator is the stored bytes, the same for all three models and as in the paper.
- **Pythia check caveat.** The sentence in section 2.
- Rule 8 (Drago below SmolLM2 on English) did not occur. The W2/W3 verdicts and their registered wording are unchanged. The SmolLM2 and Pythia rows sit beside nf1101 in the loss table and on the BLiMP line.

## 4. Canonical file and macros
These results are in `results_canonical.json` 1.3.5 (see `RESULTS_CANONICAL_NOTES.md`). The values are in the metrics groups below. The readings and this ruling are in the unexported `baselines_fair_descriptive` block.

| Group | Contents |
|---|---|
| `fair_level_drago`, `fair_level_smollm`, `fair_level_pythia` | L, CI, bits per byte and document count per block |
| `fair_delta_smollm`, `fair_delta_pythia` | delta, CI, relative % and its CI per block; T-clean without its largest document; F religious share |
| `fair_blimp` | accuracies, CIs and paired deltas |
| `fair_secondary_smollm`, `fair_secondary_pythia` | secondary variants only |
| `fair_checks` | self-check values, the Pythia bound and margins, the decoded-byte percentages, GPU-h |

Block keys are `en`, `en_s3`, `en_s2`, `t_clean`, `t`, `f`. Macro examples:
- `\MetricsFairDeltaSmollmEn`, `\MetricsFairDeltaSmollmEnLo`, `\MetricsFairDeltaSmollmEnHi`, `\MetricsFairDeltaSmollmEnRelPct`
- `\MetricsFairDeltaPythiaTClean`, `\MetricsFairDeltaPythiaTCleanWoLargest`
- `\MetricsFairLevelSmollmTClean`, `\MetricsFairLevelPythiaF`
- `\MetricsFairBlimpSmollm`, `\MetricsFairBlimpDeltaPythiaLo`
- `\MetricsFairDeltaSmollmFReligiousBytesPct`

**Compute.** The run counts as base-model evaluation work:
- `\ComputeBaselinesFairDonethreeeightGpuHours` = 0.71
- base total with estimates 83.1316 -> 83.8416 (prints 83.84); logged 82.6316 -> 83.3416
- `\SummaryComputeProjectTotalGpuHours` 95.79 -> 96.50 = `budget.gpu_hours_spent` 96.5
- At 2 dp, 83.84 + 12.66 = 96.50 exactly (asserted at build).

The appendix compute table needs a new row, "Fair-baseline scoring, three models", so that its rows add up to the base total.

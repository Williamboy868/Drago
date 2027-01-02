# Spec: same-size public reference models on the W2/W3 measurements (v1.0.0, 2027-01-01)

Owner: evaluation-statistician. Written and hashed **before any score of SmolLM2-135M or Pythia-160m on BLiMP or on the held-out test blocks exists.** The Drago values on these blocks are already known (they are in the paper). Only the reference values are new.
Trigger: Stage 9 round 1, methodology track, MAJOR 1 (`audits/reviews/review_round_1_methodology_and_baseline_fairness.json`). The only registered W2/W3 comparison model (nf1101: 47.5M parameters, 0.40B tokens, religious-site text kept) could not lose, and the fair same-size comparison was never run. Human approval 2027-01-01: evaluation-only fix, under 1 GPU-h.

**Status: DESCRIPTIVE. NOT an acceptance test, NOT a gate input, NOT claim-grade; SINGLE SEED** (one training run per model). The W2 and W3 verdicts stay exactly as registered (against nf1101). The rows defined here are descriptive baselines that sit beside nf1101 and support or limit the comparative sentences in the abstract and conclusion. SmolLM2-135M and Pythia-160m are English-centric models trained on far more data than Drago (see their model cards; the author cites the cards, not this spec). A Twi difference in Drago's favour is therefore expected from the training data alone and says nothing about the architecture or the recipe.

## 1. Models (identified by content hash)
| Key | Identity | Load |
|---|---|---|
| `drago_d138` (model of record) | private hub `train/d138-main-a/milestones/step-00022888.safetensors`, sha256 `15a54e4bea0969cded0a8222267382b3d01fa0a78f2f007580567911265774ed`; config `twin138_dense`; tokenizer v0 `2ce5027cb9bc77553008bd0d7c42cce0548e79a7498916de7135d4c424e44f92` | `benchmarks_d138.load_drago` (tool sha256 `abbd9385...`), loader `generate.py` `3a2c647b...`, model code byte-identical to bundle `b8cf340b...`; fp32 |
| `smollm2_135m` | `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, `model.safetensors` sha256 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` | `benchmarks_d138.load_hf`: transformers, fp32, eager attention, its own `tokenizer.json`; bos = eos = `<|endoftext|>` |
| `pythia_160m` | `EleutherAI/pythia-160m` @ `50f5173d932e8e61f858120bcb800b97af589f46`, `model.safetensors` sha256 `29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270` | same; bos = eos = `<|endoftext|>` |

These are the same pinned files already scored in `specs/benchmarks_d138.md`. No other checkpoint is scored.

## 2. Inputs and their hashes
- **Held-out test blocks:** the test split of held-out manifest `f6dbce776f1f32dc357e837cc695cce5852710e608999192e3975fde632e3312` (private hub `shards/s1/heldout/`, already on the hub; nothing new is uploaded). Loaded with `drago_train.heldout.load_heldout` (sha256 `2ebea482...`, bundle `b8cf340b...`), val and test together for the dedupe, `check_hashes=True`, pinned near-duplicate drops `configs/heldout/s1_neardup_drops.json` (`53dc17f3...`); blocks by `drago_train.val_eval.block_of` (`d15d8397...`); religious-site list `4d50b41964542ac4d232f222c02d8b702b6f22c24603551235f90b54fcdeaf5e` (T-clean = block T without the listed documents). Selection code and pinned counts are those of `acceptance_d138.py` 1.2.0 (sha256 `de34c696903697c8e2bbc2c12fa4571332587d450708ae81303d9ac5b87c4fbb`), the tool of the W2/W3 record: EN s3 1,958 / s2 1,169, T 71, T-clean 27, F 25 documents. The notebook refuses any other count.
- **Drago side of record:** `eval_vault/acceptance/d138_run/acceptance_A/heldout_doc_nats.json` (sha256 `85d0bbe74a60bd4405ee67d8708f912549429d762b23e2b08a1a82b2749f71b5`; per-document nats of the model of record, written by the W2/W3 run) and `heldout_test.json` (`6b60f3e2ff232d88cdd143af230fdaa181d3cb7c88385281e494daefaf2ff2f2`). The notebook requires that its test documents, in order, have exactly the locators, groups, site flags and byte counts of that file.
- **BLiMP:** test split `ad35031c61ee6bdff6940d11d860401dabef71fb0569eff096e35d5acccfe573`, rebuilt inside the notebook from the 67 public `nyu-mll/blimp` parquet files at revision `877fba0801ffb7cbd8c39c1ff314a46f053f6036` (each sha256-pinned) by `acceptance_d138.py` `blimp-fetch` (the W2 rule). 60,300 items, 7 flagged identical pairs skipped, 60,293 scored, 67 paradigms. Drago value of record: `acceptance_A/blimp.json` (`e78447b215b20f803c3e28d8d248c3d42140e786519b936d0c923248217f1449`), 0.7878.

## 3. The text the reference models read
The held-out shards store token ids only. Each test document is `<|bos|>` + body + `<|eos|>` in tokenizer v0. The reference models read `decode(body)`: exactly the text Drago was scored on, after the tokenizer v0 normaliser (NFC; look-alike Akan glyphs folded to ɛ, ɔ, Ɛ, Ɔ; a curly or grave apostrophe between two word characters folded to `'`).
Measured on the **val** split only while writing this spec (no test document was decoded): the Akan blocks are byte-identical (T 82 of 82 and F 27 of 27 val documents; decoded bytes equal stored bytes). The English decoded text is 0.145% (s3) and 0.271% (s2) shorter in bytes than the stored text, from the apostrophe folding. Re-encoding the decoded text reproduces the stored tokens for all 3,344 val documents.
The original, unnormalised text sits in the hub `final/` parquet. Using it would mean downloading the English `final/` shards, far more than this check is worth. It is not used. Consequence, stated with the results: the reference models see straight apostrophes inside English words where the source had curly ones. The direction of this effect is not known. Its reach is bounded by the 0.15-0.27% of English bytes that changed; the Twi and Fante text is unaffected.

## 4. Held-out loss (the W2 EN and W3 measurements)
- **Sequence per document:** Drago: the stored tokens (as in the record). Reference model: its bos + `encode(decode(body))` (no special tokens added by the tokenizer) + its eos. The W2/W3 record scored every target of the stored sequence, the final `<|eos|>` included, so each reference model also scores its own end-of-text token. (The record therefore departs from `document_layout.md` rule 1. That is noted, not changed.)
- **Windows:** `drago_train.evalhook.window_plan`, window 2,048, stride 1,024 (every model has at least 2,048 positions), each target scored once; fp32; head applied 256 positions at a time; right padding with the attention mask.
- **Unit: nats per UTF-8 byte**, denominator = the stored `bytes` of each document (the sidecar value). This denominator is the same for all three models and the same as in the paper. Bits per byte = nats per byte / ln 2 are also reported.
- **Blocks:** EN = 0.8 L(s3) + 0.2 L(s2); T-clean (27); T full, "Twi all" (71); F full, source-labelled Fante (25), with its religious-site share; s3 and s2 separately. L of a set = sum of nats / sum of bytes.
- **Secondary (reported, never in a comparative sentence):** (a) every model without its final end-of-text target; Drago's variant comes from the in-notebook rescoring; (b) the reference models with the decoded-text byte count as the denominator.

## 5. BLiMP (the W2 BLiMP measurement)
Sentence score = sum of log P of the sentence tokens after the model's bos (no eos), fp32, through one scorer for all three models (`benchmarks_d138.Scorer.score`). Item credit 1 if good > bad, 0.5 if |difference| <= 1e-6, else 0. `blimp_acc` = unweighted mean over the 67 paradigms of the per-paradigm accuracy. Drago is rescored in the same notebook by the same scorer. Its value of record stays 0.7878, and the difference between the rescored and the recorded value is reported.

## 6. Intervals (as in the paper)
- **Loss, paired:** delta = L(Drago) - L(reference); negative means Drago has the lower loss. Function `paired` of `acceptance_d138.py` `de34c696...`, unchanged: paired document bootstrap, documents resampled within source for EN (0.8 s3 + 0.2 s2), 10,000 reps, `numpy.random.default_rng(20261224)`, 95% percentile interval, plus the relative difference in %. The Drago per-document nats are those of record (section 2). T-clean also without its largest document (by bytes), 2,000 reps, as in the record.
- **Loss, single model:** the same document bootstrap of L alone (same seed, 10,000 reps).
- **BLiMP:** each model: item bootstrap stratified by paradigm, 10,000 reps, seed 20261224 (the W2 rule). Paired: delta = acc(Drago, rescored) - acc(reference) on the same resampled items, stratified by paradigm, 10,000 reps, seed 20261224.
- Single seed: no IQM across seeds, no probability of improvement, no test. Intervals are over test documents or items; training-seed variance is not measured.

## 7. Sanity checks (Invariant 8), in the notebook, before the summary
1. Counts and the locator, group, site and byte match with the record (section 2) hold.
2. For each model, on the 20 shortest English test documents (single window), the windowed scorer equals one direct pass of `Scorer.score` within 1e-3 nats per document.
3. Drago rescoring reproduces the record: relative difference of L per block at most 1e-4, and |rescored BLiMP - 0.7878| at most 0.0005. If either fails, every output carries `HARNESS_MISMATCH` and no comparative sentence is written until the cause is found.
4. Every reference document has at least one scored token, and no reference tokenizer produces an unknown-token id on the test text (counted, not printed).
Any failed check is reported in the SEND block. Nothing is re-run selectively.

## 8. Pre-stated reading (fixed now, before any reference score)
For each block (EN, T-clean, T full, F full) and for BLiMP, and for each reference model r:
- loss interval entirely below 0 (BLiMP: entirely above 0): "Drago has lower held-out loss per byte than r on this test block" (BLiMP: "higher BLiMP accuracy than r");
- interval entirely above 0 (BLiMP: entirely below 0): "higher loss than r" (BLiMP: "lower accuracy than r");
- interval includes 0: "no difference resolved".
Rules for the paper:
1. The SmolLM2 and Pythia rows go beside nf1101 in the loss table and the BLiMP line. W2/W3 verdicts are unchanged and keep the registered wording.
2. Every comparative sentence carries: one checkpoint each, interval over test documents (items), training-seed variance not measured. No sentence reads a between-model difference as a property of the model, architecture or recipe (round 1 minor 3).
3. Abstract and conclusion: "lower than same-size public models" on a block only if the interval resolves Drago lower against **both** references on that block. If the two disagree, each model is named with its own result. If Drago is higher than a reference on English, that is said in the same sentence as any Twi advantage. The English result is never dropped while a Twi result is kept.
4. A Twi or Fante advantage over these English-centric models is expected from their training data. It is not presented as evidence for the architecture, the recipe or the data mixture.
5. English exposure, not audited: SmolLM2's training data include FineWeb-Edu according to its model card (the author must check and cite this). FineWeb-Edu is the source of the English held-out block, which is held out from Drago only, so SmolLM2 may have trained on these documents. Pythia's Pile predates FineWeb-Edu, but both draw on Common Crawl. A lower SmolLM2 English loss therefore cannot be put down to data scale alone. A higher Drago English loss is reported all the same.
6. Fante stays "not tested". F rows are descriptive and printed with their religious-site share.
7. BLiMP has been public since 2019 and may be in either reference corpus; not audited.
8. If Drago is lower than SmolLM2 on English (a surprising result), it is reported only after checks 7.1-7.4 pass. The author then states the exposure caveat of rule 5 and the byte-denominator rule of section 4.

## 9. Budget, order and stop rule
One Kaggle session, GPU T4 x1. Estimate about 0.4-0.6 GPU-h including downloads [E]. The record took 687 s for the 138M and the 48M model together, and 139 s for Drago BLiMP, on one T4. **Hard cap 1.0 GPU-h:** no step starts after 0.85 h of wall time; a step the guard interrupts keeps no partial score and is listed as missing. Order: held-out SmolLM2, held-out Pythia, BLiMP Drago, BLiMP SmolLM2, BLiMP Pythia, held-out Drago (rescoring check). One run; nothing is re-run selectively. Seeds play no part in scoring (no sampling).

## 10. Outputs: no text leaves the notebook
The decoded test text exists only in the session's temporary directory, never in the Output folder and never in a printed line. Outputs: per-document nats keyed by locator, per-item BLiMP score differences keyed by item id, aggregates and checks. The SEND block prints the sha256 of every file in the Output folder (Stage 7 finding F2) and the headline numbers. Tool `eval_vault/tools/baselines_fair_d138.py`; notebook built by `eval_vault/tools/build_baselines_fair_d138_notebook.py`; the payload of code and pins is on the private hub under `eval_private/baselines_fair_d138/` (write-once), and every member is sha256-checked.

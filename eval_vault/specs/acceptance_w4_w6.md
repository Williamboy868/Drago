# Spec: acceptance tests W4, W5, W6 for d138-main-a (v1.0.5, 2026-12-24; section 7 covers the notebooks and W1-W3; 7a the resume of notebook A; 6a the Excel rating sheets)

Owner: evaluation-statistician. Written before any generation and before any Drago model output was seen. Signs no gate. No item or prompt text is in this file; text is only in `eval_vault/acceptance/` (git-ignored). Rules: `FOUR_WEEK_RULING.md` section 2 and its 2026-12-19 amendment, `specs/register_control.md` sections 2, 3 and 11, and the human decision of 2026-12-24 (W4 Twi pass mark 24 of 40 with additions a-c; W4 Fante dropped, so no Fante prompt is generated or rated, and Fante generation is reported as "not tested").

## 1. What is sealed
| Item | Value |
|---|---|
| Builder | `tools/build_acceptance_sets.py` v1.0.0, sha256 `eff773ae10e6e81a1a1dce88a0c9b31d57ace1dfb7b8aa8b62bc528871459b44` |
| Inputs | held-out manifest `f6dbce77...`, tokenizer v0 `aeba3fe9...`, near-dup drops, `specs/heldout_religious_sites.json`, detector `30bb56b7c6aac270` |
| Set **asruled** (the amendment exactly) | seal `462dc86c42d9048897d7b00feae94d9e78a720ad17587565621dcf88223c7a2a` |
| Set **r1** (proposed repair, section 3) | seal `741a87a7b067b3fcaa1d097f238e5397ecf5d80423ec4c82c236bbc20ba7e92e` |
| Rating question, decoding, seed rule, sheet layout | `acceptance/<set>/protocol.json`, sha256 `d0234d5a...`, the same in both sets |
| Rater instructions / blank sheet | `acceptance/RATING_INSTRUCTIONS.txt` `29587653...`; `acceptance/rating_sheet_TEMPLATE.csv` `cf67bcc2...` |

The seal is the sha256 of the sorted map of file name to sha256 in `build_report.json`. **Only one set is used.** It is chosen before any generation (section 5). The other set is never generated.

**Decoding (both sets).** 128 new tokens, temperature 0.7, top-p 0.9, one sample per prompt, never re-sampled; ids 0, 1, 3, 4 and 5-511 are excluded from sampling; batch 1, fp32. W4 Twi uses `<|twi|>`. W6 English is untagged. W5 uses `<|twi|>`, `<|twi-en|>` and untagged. Seed per prompt = `int(sha256("drago-gen-v1|1001201|" + prompt_id)[:15], 16)`, where 1001201 = 1,000,000 + model seed 1201. The seed is the same for every tag condition of a prompt, and the torch generator is reset before each prompt. **Effective seed (added 2026-12-24, rule unchanged):** `src/drago_model/generate.py` (sha `3a2c647b...`) samples on a CPU `torch.Generator`, which uses only the low 32 bits, so the effective seed is `seed mod 2**32`. Checked: the 140 r1 prompt ids (W4 40 = W5 40, W6 100) have 140 distinct effective seeds. W1's 10 generation prompts are not sealed yet; when they are, they take ids `W1-<k>` under the same rule, and the distinctness check is repeated over all 150 ids before generation. The acceptance notebooks carry `generate.py` separately; `dist/` stays unchanged. When the token limit is hit, the last partial word is dropped before the text is rated or checked (`w6_check.display_trim`). Controls are cut at whole words too, so length does not reveal the source.

**Model.** d138-main-a fp32 weights at 100% (`final_milestone_fp32`, sha `15a54e4b...` in the run manifest). The sha256 is checked before generation.

## 1a. Decisions recorded 2026-12-24 (`state/verification_state.yaml` protocol_amendment; `rfcs/RFC-0003-AMENDMENT-ACCEPTANCE-SET.md`)
- **Set r1 is used.** asruled is never generated.
- **W5 primary r_ref = 0.0238** (as registered); 0.0336 (off the listed sites) is reported as secondary.
- The sealed prompts and controls may be embedded in a **private** Kaggle notebook.
- **The W1 CPU half runs in a fresh Kaggle CPU session** and is reported as "CPU (Kaggle)", not laptop.
- `moe_curriculum` was in the training mix. Its held-out documents, which supply 12 r1 prompts and 3 controls, were not. The W6 copied check covers any overlap.

## 2. Counts (aggregate)
| | asruled | r1 |
|---|---|---|
| Eligible val docs, block T | 22 (pure 4, light-mix 18) | 14 (pure 4, light-mix 7, MoE 3) |
| W4 Twi prompts | 40 from 22 docs, all val; 17 from `ia_akan` | 40 from 15 docs (38 val, 2 test); fineweb2_twi 28, MoE 12 |
| Controls (test) | 20 from 19 docs; 7 from `ia_akan` | 20 from 9 docs (at most 3 per doc) |
| W5 Twi prompts | 44 (both positions of the 22 docs) | the 40 W4 prompts |
| W6 English prompts | 100 (fineweb-edu s3 57, s2 43), the same in both sets | |
| Repeats | 10 of the W4 prompts (`drago-w4rep-v1` rank) | |
| W6 N, limit each | 140, at most 7 (floor of 5% of 140) | |

## 3. Defect found in the asruled set (format review, before generation)
I reviewed the text of every eligible document, without any model output.
- **All 10 `ia_akan` documents in the val pool are scanned old-orthography books with OCR errors.** Seven are dictionaries (headword entries) and three are numbered proverb collections, so none is running prose. They supply **17 of the 40** W4 prompts and **7 of the 20** controls. One val web page (`1e2c510f`, 2 prompts) is mostly Catalan.
- **Defect rate of W4 prompts: 19 of 40 = 47.5%**, against the 20% limit of the benchmark-quality rubric. Among the controls, at least 8 of 20 are defective: the 7 `ia_akan` texts and a mostly-English page, which the W6 English-share rule flags as broken. Two more controls, in Lingala and in Efik/Ibibio, are labelled `akan_pure`, because the detector only finds English words.
- **Consequence.** Addition (a) needs 17 of 20 controls to get YES. With 8 or more defective controls, the rating would probably not count. The dictionary prompts also push the model's YES rate down for reasons unrelated to the model.
- **r1** (`VARIANTS["r1"]` and `EXCLUSION_REASONS` in the builder):
  1. Excludes `ia_akan` and four non-Twi web pages (Catalan, Lingala, Efik/Ibibio, mostly English).
  2. Admits MoE curriculum documents (register `na`; human-written school text in Asante and Akuapem Twi).
  3. Gives documents of at least 600 words four positions (start, 1/4, 1/2, 3/4).
  4. Uses every val position (38) and tops up from 1 test document.
  5. Draws controls from 9 test documents.
  
  The pass mark stays at 24 of 40, and the question, seeds and decoding are unchanged. **What r1 changes in the ruled rule:** (i) more than 2 prompts per document for 5 long documents, (ii) 2 test-split prompts, (iii) MoE admitted, (iv) the listed exclusions. Costs: 12 of the 40 prompts come from 3 MoE documents, which reduces independence, and the controls come from 9 documents.

## 4. W5: r_ref (computed locally; aggregates only)
Detector `30bb56b7c6aac270` (lock checked). Documents: `akan_pure`, gold, non-religious, val + test, near-dup drops and repeated hashes excluded.
| Reading | Docs | Words | English words | r_ref |
|---|---|---|---|---|
| **As registered** (section 2 of register_control) | 109 | 65,695 | 1,566 | **0.0238** |
| Block T / block F | 86 / 23 | 43,094 / 22,601 | 991 / 575 | 0.0230 / 0.0254 |
| Off the listed religious sites | 15 | 3,008 | 101 | 0.0336 |
| Block T off the listed sites | 13 | 2,595 | 86 | 0.0331 |
| Without the r1-excluded documents | 107 | 65,383 | 1,556 | 0.0238 |

94 of the 109 documents are pages from the listed religious sites, which the main run skipped. The registered value therefore describes mostly religious-site register. The off-site value rests on about 3,000 words. W5 is reported only, so both values are reported. The M-PURE target is r_ref + 2.0 pp: 4.38% as registered, 5.36% off-site. Because the W4 Fante prompts were dropped, W5 covers Twi only: P-TWI as in section 2, plus P-CS (50 AsanteTwiSenti dev prompts, `splits/asantetwisenti/mcs_prompts_dev.jsonl`, `e6b1b15b...`). The KS2/KS6/KS7/H6 designs remain unsettled (register_control section 11).

## 5. W6: broken / copied (`tools/w6_check.py` v1.0.0, `42c9d5d5...`)
- Cut-offs are those of the ruling. Words and English share come from `register_metric`. 13-grams use normaliser v1 through `verify_scan.py` 1.1.0 (`c165457c...`). Limits are floor(0.05 x N); N = 140 gives 7.
- **Self-test passed.** It covers: short text, a looping text, English under `<|twi|>`, and digits-only (all broken); English untagged (not broken); copied texts with share 100% and exactly 50% (flagged); shares of 27% and 0% (not flagged); texts with fewer than 13 words (cannot be copied); a list from other continuations and incomplete coverage (both refused).
- **Cut-offs on human-written text, before any model output.** The 40 true continuations of the W4 prompts and the 100 English true continuations were checked. Broken: **0 of 140** in both sets. Twi English share was at most 0.30, distinct 4-gram share at least 0.92 (asruled) and 0.95 (r1), and word count at least 32. Controls: asruled 1 of 20 broken (the mostly-English page), r1 0 of 20.
- **Copied, local end-to-end test on real shards** (s1a GhanaNLP training shards, 126k tokens): 20 of 20 training windows flagged (share 1.0), and 0 of 60 held-out human texts flagged (share 0.0).
- **Not yet tested:** the copied rate of held-out human text against the full training corpus (s1, 5.02B tokens, plus s1a). Those shards are on the hub, so this must run on Kaggle (CPU). The cut-off is fixed now. The human windows go into the same scan list as the continuations, so both are measured in one pass. The scan covers every shard in the manifests, including documents on skip list A that were never trained; this can only over-flag (conservative).

## 6. Steps after the model is chosen
1. GPU notebook: generate W4/W5/W6 (and W1's 10 prompts), write `gen.jsonl`, then `w4_rating.py items` and `w6_check.py make-list` (human windows included).
2. CPU notebook: `verify_scan.py --locate` on s1 and on s1a with the list, giving two reports.
3. Locally: `w6_check.py check --reports ...`, `w4_rating.py sheets`; the human rates sheet A, then sheet B at least a day later; `w4_rating.py score`.

## 6a. Excel rating sheets (v1.0.5, 2026-12-24, before any rating)
Excel splits CSV cells that hold line breaks (80 cells in sheet A, 13 in sheet B), so the human rates in xlsx. `sheet_A.xlsx` (sha `5199b8c81b4d5381b748156fce5d0c2c6cddaf13364df2f940ae1c781c5d5c84`) and `sheet_B.xlsx` (sha `412bc4578fba4f4a0d29ef5b22bee48ab2a0ebdae61852d2732a15be69e2082d`) are a **display format of the sealed sheets, not new items**: built by `tools/w4_xlsx.py` 1.0.0 (sha `3f21183ad752c28a621e6d6f923b47c65b85c4e9f4a1ceaa36af2a4342a02340`) from `sheet_A.csv` / `sheet_B.csv` after checking them against `sheets_sha256` in `key.json`; the same rows, order and columns, line breaks kept, a YES/NO dropdown on the answer column, nothing locked; the build is byte-reproducible. The sealed CSVs, `key.json` and every seal are unchanged. `w4_xlsx.py to-csv RATING_DIR A|B FILLED.xlsx` writes `FILLED.csv` for `w4_rating.py score` and refuses if the header, the item ids or their order, or any beginning or continuation differ from the sealed CSV, if anything is filled outside the 5 columns or below the last item, or if an answer is not YES, NO or blank. An unfilled xlsx converts back byte-identical to the sealed CSV. Tested locally with dummy answers in a scratch folder (accepted by `score`; dummies deleted; no `w4_result.json` written).

## 7. Notebooks and the W1-W3 procedures (added 2026-12-24, v1.0.2; before any generation or test-split score)
Tool `tools/acceptance_d138.py` 1.1.0; notebooks built by `tools/build_acceptance_notebooks.py` 1.1.0 into `acceptance/kaggle_private/` (git-ignored, PRIVATE): A `kaggle_accept_d138_A_gpu.ipynb` (sha `d858c902fc2fb99ca3ccd1b9ffebac678babb568e27014cba34699a02a8c02d9`), B `kaggle_accept_d138_B_cpu.ipynb` (sha `3e1446a6a878c2c37af17593b76786eb99d3992856176973f742980a6de3f114`). Kaggle limits a notebook to 1 MB (v1.0.3), so each embeds one xz payload (about 214 KB) whose 36 files are each sha256-checked: the 13 files the notebooks use from the pinned bundle `b8cf340b...`, byte-identical to it (`dist/` unchanged), `generate.py` `3a2c647b...`, the tools, the sealed r1 and W1 sets, P-CS and the decision stamp. BLiMP test is not embedded: notebook A downloads the 67 public parquet files of `nyu-mll/blimp` at revision `877fba08...` (each sha256-pinned from `raw/blimp/FETCH_LOG.tsv`), rebuilds the split by the `build_blimp.py` rule and refuses unless it equals `ad35031c...` (checked against the real public files on 2026-12-24). No sealed item leaves the private notebooks. Every command that loads a 138M model refuses any file but `15a54e4b...`; nf1101 (`9f0910d4...`) is loaded only for W2/W3. No other milestone is scored.
- **W1 prompts (sealed, seal `020aebd5a3087fa656855aecf10881ac63ae71ebf49e8bb3b5d754b300576bf6`, `acceptance/w1/`).** From the 20 fixed W1 documents: 5 English (untagged) and 5 block-T (`<|twi|>`), lowest `sha256("drago-w1gen-v1|" + text_hash)` per block; prompt = longest whole-word prefix of the decoded document within 32 tokens; ids `W1-1`..`W1-10`. Effective seeds: 150 of 150 distinct (W1 + r1), and 200 of 200 with the 50 P-CS prompts (checked again in both notebooks before generation).
- **W1 loss** = pooled nats over the stored ids of the 20 documents divided by the number of stored ids, fp32, `evalhook.heldout_nats_per_byte` with the id count as denominator (the definition of the fp16 milestone check). GPU (A) and CPU (Kaggle, B) must agree within 1% relative. Token-identical generations are reported, not required.
- **W2 BLiMP:** `blimp/SCORING.md`, test split, 67 paradigms, flagged items skipped; interval: item bootstrap stratified by paradigm, 10,000 reps. Pass: `blimp_acc` >= 0.700 (point value).
- **W2 EN and W3:** test split of manifest `f6dbce77...` (val and test loaded together for the dedupe, pinned near-duplicate drops applied); test counts pinned in the tool (EN s3 1,958 / s2 1,169, T 71, T-clean 27, F 25 documents). Both models scored fp32, windows 2,048 / stride 1,024. delta = L(138M) - L(nf1101); paired document bootstrap (documents resampled within source for EN = 0.8 s3 + 0.2 s2), 10,000 reps, 95% percentile interval. EN and T-clean pass only if the upper bound is below 0; T-clean must also keep its sign without its largest document (heldout_loss v1.4.0 addition 2). Full F is reported with its religious-site share and is "not tested". Full T is descriptive.
- **W5 and W6 are computed locally** (v1.0.3) from notebook A's Output and B's two scan reports, because the register detector's lexicon does not fit in a notebook; the code and rules are unchanged.
- **W5:** as section 4 with the display trim applied; bootstrap over prompts, 10,000 reps (M-CTRL stratified by prompt set). Reported only.
- **W6:** the scan list holds the 140 counted continuations plus 140 human windows (`w6_calib_human.jsonl`) and the 20 controls, as calibration. Only the 140 continuations count (limit 7 each). A human window flagged copied is reported.
- **Order and budget:** A runs inputs, downloads, a speed probe that stops the run above 8 GPU-h, W1, all 380 generations, BLiMP, test losses, the scan list. B needs A's version Output as its only input.

## 7a. Notebook A version 1 stopped; resume rule (v1.0.4, 2026-12-24, after generation, before any held-out score)
Kaggle version 1 of A (tool 1.1.0, `9ae087e8...`) finished steps 1-4 (inputs, W1 GPU loss, all 380 continuations) and BLiMP, then stopped in the held-out step with CUDA out of memory: the unchunked head built fp32 logits of 16 x 2,048 x 40,960 (5 GiB per tensor) while the notebook kernel itself still held 7.5 GiB from the in-kernel speed probe. No held-out score was produced.
- **Fix (tool 1.2.0, builder 1.2.0):** the held-out scorer computes the head 256 positions at a time (`chunked_nll`; same definition as `DenseLM.token_nll`; on the tiny 40,960-vocab model it equals the unchunked result bitwise at T 1,000 and within 9.5e-7 nats per token (fp32 rounding) at 4 x 2,047). Each model is freed and the CUDA cache emptied between the 138M and nf1101 passes; peak memory is recorded. The speed probe and the GPU query run in child processes; the kernel checks it never initialised CUDA. BLiMP scoring is unchanged.
- **Resume, no re-sampling:** notebook A 1.2.0 never generates. Its only input is version 1's Output. `resume-check` requires `inputs.json`, `w1_loss_gpu.json`, `gen.jsonl`, `gen.meta.json` written by tool 1.1.0 for the model of record and decision stamp, not a test run; `gen.jsonl` must equal the sha256 in its own `gen.meta.json`, hold each of the 380 planned (set, prompt, condition) exactly once with the rule seed and one sample (T 0.7, top-p 0.9, 128 tokens), and the seals and seeds in `inputs.json` must equal those checked again now. The four files are copied byte-identical; steps 1-4 are skipped; steps 5-6 run. If version 1 kept no Output, nothing is regenerated without a new decision.
- **W2 BLiMP rule:** BLiMP is recomputed in the resumed run with the unchanged scorer, and the recomputed `blimp.json` is the W2 BLiMP result of record. Version 1's value (0.7878, interval [0.7848, 0.7907], 60,293 items) is kept as `resume/failed_run_blimp.json` and both are reported with their difference. BLiMP scores 60,293 of the 60,300 test items because 7 items have identical good and bad sentences; `build_blimp.py` flags these as `identical_pair_excluded_from_scoring` (count pinned).
- Notebook shas are in `acceptance/kaggle_private/build_info.json` and in MANIFEST.


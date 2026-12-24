# Spec: acceptance tests W4, W5, W6 for d138-main-a (v1.0.0, 2026-12-24)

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

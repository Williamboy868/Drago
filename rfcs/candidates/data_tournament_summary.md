# Stage 2 tournament summary: Drago P1 data recipe (DRAGO-001)
Author role: hypothesis-panel. Date: 2026-12-03. Match log: `rfcs/candidates/data_elo_log.json` (22 matches).
Packaged candidates: `DATA-CAND-001.md` (E1, winner), `DATA-CAND-002.md` (C1, runner-up and mandatory shuffled control), `DATA-CAND-003.md` (E2, RQ1 arm).

Inputs re-read on resume: `state/verification_state.yaml` (program_brief, `P1_PRETRAIN.data_recipe_draft`, compute_envelope, audit_log; `failed_hypotheses` is empty), `rfcs/RFC-0001.md` (fixed: 495.5M looped sandwich, 40,960 byte-level BPE, 4K context, WSD with an 80/20 split, 10B planning tokens), `literature/gap_matrix.data_{english,akan,math,mixing}.md` and `literature/notes/data_*`. `agentrxiv/` is empty, so no prior lab result conflicts with any candidate. Citations use only keys in `literature/raw_refs.data_*.bib`. These keys are provisional until `verified_refs.bib` is signed.

**Number tags.** **[L: key]** = a value reported in the cited source. **[X]** = an extrapolation, a lab estimate or a planning value (including figures taken from RFC-0001 or the gap matrices' own "EST" figures). Nothing else is used.

## 0. Binding human decisions applied (state file, 2026-12-03)
| Decision | How every candidate applies it |
|---|---|
| Languages: English plus all Akan varieties (Asante, Akuapem, Fante/Mfantse); EN-Twi code-switching allowed | Per-variety epoch accounting and per-variety held-out loss; code-switching enters only through natural web text (no public training corpus exists [gap_matrix.data_akan]) |
| P1 = cleaned English CC derivatives + fundamental maths + Twi books/datasets; target "Ghanaian high-school student" | English comes only from FineWeb / FineWeb-Edu. Code is **0% by default** (it is not on the human's list; a 2% code arm is a flagged screen arm only) |
| Akan Bibles, all varieties, with a capped share, decontamination and orthography mapping | Religious bucket ≤10% of Akan tokens seen in every phase (hard cap) with a target of 8% [X]; verse-ID decontamination; orthography map |
| jw.org NWT INCLUDED (human risk acceptance, audit_log 2026-12-03) | Separate shard, tag `jw_tos_risk`, `release_droppable=true`; counts against the religious cap; jw.org-origin text ≤50% of the religious bucket [X] |
| MoE Ghana SHS Akan curriculum INCLUDED (~1-2M tokens [X, human estimate], 3 varieties) | Tag `moe_copyright_risk`, droppable; L/T (learner/teacher) duplicates removed; **one learner section per year x variety (9 sections) held out** as Twi eval, with the teacher-manual counterparts of those sections also removed |
| Internet Archive Akan books: pre-1931 PD + listed modern books INCLUDED; MT tracts EXCLUDED | PD: orthography map + OCR cleanup + native spot-check; IA Bibles (Akuapem NT 1870, Asante NT 1905) go to the religious bucket; modern books tagged `ia_modern_risk`; the two 1930 items wait for the rights check required by the state file |
| Twi tweets (AsanteTwiSenti, AfriSenti Twi) EVAL-ONLY | Never trained on; the training corpus is decontaminated against them; the AsanteTwiSenti multilingual subset is the code-switching dev/test set |
| STANDING: licence risk accepted for all sources; record only | Licence is recorded per source (§2.4) and is **not** a judging criterion. Quality exclusions (MT text) and contamination rules still apply |
| Free tier; ~10B planning tokens | All recipes total exactly 10.0B tokens [X]; P1 compute unchanged from RFC-0001 (~29 TPU-h v5e-8 [X]) |

## 1. Conventions
- **Token budget.** 10.0B total [X]. Stable phase = first 8.0B, decay = last 2.0B, per the RFC-0001 WSD row 43 [X]. The LR schedule is **identical in every arm**, so ordering effects cannot be confused with LR decay [L: dx_luo2025lrdecay].
- **Equal per-source totals.** Every packaged recipe and every RQ1 arm uses the **same per-source token totals as C1**. Only the timing differs. This is what makes "staged vs shuffled at equal tokens" (RQ1) a clean contrast.
- **Epoch caps.** Non-religious Akan: ≤16 epochs per source and per variety [X]. This sits inside the useful-repetition limit of ~16 epochs [L: dx_muennighoff2023dataconstrained] and the 15-20x mixture optimum [L: dx_sedova2026mixture], and follows UniMax's explicit epoch-cap principle [L: dx_chung2023unimax]. Both cited limits were measured at constant LR, so tolerance under WSD is untested. Religious text: ≤8 epochs per version [X].
- **Proxy fidelity (epoch-matched subsampling).** At proxy scale the unique Akan pool is subsampled by the token-budget ratio (Tier A 0.75B/10B = 0.075; Tier B 1.2B/10B = 0.12) [X], so proxies see the **same epoch counts and shares** as the full run. This follows the low-resource subsampling design of [L: dx_jeha2026mix] (200M-token target pool). Held-out sets are never subsampled.

## 2. Common data specification (shared by all candidates)
### 2.1 Akan unique pool (all EST; replace with measured BPE counts at Stage 3)
| Bucket | Sources | Unique tokens (central [range]) |
|---|---|---|
| Web/news/wiki | MADLAD-400 `ak` clean (4.7M tokens in MADLAD's own tokenisation [L: da_madlad_card]), FineWeb2 twi_Latn 15 MB / fat_Latn 0.55 MB parquet [L: da_fineweb2_api], Goldfish pool 64.8 MB [L: da_goldfish_twi], Glot500-c, GlotSparse news, tw.wikipedia 4,749 articles [L: da_twi_wiki_api]; deduplicated; Bible-like passages moved to the religious bucket | 20M [10-30M] [X] |
| Parallel (Akan side) | Azunre 25,421 pairs [L: da_azunre2021parallel], GhanaNLP incl. 5,001 Fante pairs [L: da_gyamfi2026ghananlp], MAFAND train split only | 1.2M [X] |
| Speech transcripts | MGhana-ST (recurring prompts deduplicated [L: da_acquaye2026mghanast]), UGAkan-Impaired, UGSpeech transcribed subset | 0.5M [X] |
| MoE SHS curriculum | Learner + teacher materials, Years 1-3, Asante/Akuapem/Mfantse, L/T deduplicated, 9 held-out sections removed | 1.35M [0.9-1.8M] [X] |
| IA books, non-scripture | Christaller 1881 (2.3 MB OCR, bilingual [L: da_archive_christaller]), Rattray 1916 [L: da_archive_rattray1916], Tshi lessons, New Script, modern IA books (`ia_modern_risk`) | 1.0M [X] |
| **Non-religious total** | | **24M [15-35M] [X]** |
| Religious | IA PD Bibles + Anyamesem 1855 [L: da_archive_anyamesem], eBible/BibleTTS text [L: da_meyer2022bibletts], Bible Society of Ghana editions, **NWT all varieties** (~1M per variety [X]) | ~5M [X] |
| Not in default | JW300 jw.org periodicals (Twi 13.6M + JW 1.85M tokens per the tokenizer track, via the gap matrix [X]); excluded on **quality and domain grounds**, not licence: inconsistent diacritics [gap_matrix.data_akan row 9], and it would be the largest single Akan source while purely religious. Open question H3 |
| Fante/Mfantse subset | MoE Mfantse (~0.45M [X]), FineWeb2 fat, GlotSparse fat, GhanaNLP Fante, NWT/Bible Fante | ~1-1.5M [X]; still capped at 16 epochs |

Variety labels exist in no public dataset [gap_matrix.data_akan]. A variety classifier is seeded with the MoE curriculum and the IA items, both of which are variety-labelled by construction, and is then re-checked with GlotLID/AfroLID re-LID [L: da_kargaran2023glotlid, da_adebara2022afrolid]. LID precision on low-resource web text is known to be weak [L: da_kreutzer2021quality].

### 2.2 Processing order
NFC → Akan look-alike canonicalisation (RFC-0001 row 31; human review, Q6) → **old-orthography → modern map** for pre-1931 IA items and old Bibles, using a rule table reviewed by the native speaker. The map runs after OCR cleanup. A 200-line native spot-check per item follows. If the error rate exceeds 5% [X], the item drops to a 4-epoch cap; if it exceeds 15% [X], it is excluded. Then dedup (MinHash, per source and across sources [L: de_fineweb2024, de_lee2021dedup]) → domain classifier (religious vs non-religious) → decontamination (2.3) → provenance tagging (2.4) → shard by tag.

### 2.3 Decontamination (run after normalisation so spelling variants match)
1. **Eval-only sets are never trained on.** These are the frozen eval_vault suite; FLORES-200/FLORES+ aka/twi ("should not be used as training data" [L: da_flores200_readme]); MAFAND test [L: da_lafand_repo]; Nsanku; AsanteTwiSenti and AfriSenti Twi (human decision); the 9 MoE held-out sections; MGhana-ST test prompts; African Storybook items used as eval [L: da_africanstorybook]; and fresh lab maths probes in EN and Twi in the GSM1k style [L: dm_zhang2024gsm1k].
2. **13-gram overlap plus MinHash near-duplicate removal** against all of the above. FineMath uses 13-gram decontamination [L: dm_card_finemath]. n-gram matching misses rephrasings [L: de_yang2023rephrased], so the Akan and maths corpora (small) also get **embedding-similarity** decontamination. English gets n-gram only, for cost. At ~1x Chinchilla, contamination effects are largest [L: de_bordt2024].
3. **Bible verse-ID decontamination.** Every religious passage (all versions, all varieties, NWT, and Bible text found in web pools; MADLAD `ak` is "much but not all bible" [L: da_madlad_card]) is mapped to verse IDs. A verse whose ID appears in any Bible-domain eval is removed from **every** version, because different translations of the same verse are paraphrases that n-grams miss. Whole books are held out for a religious-domain held-out loss.
4. UDHR is removed if any eval uses it. tw.wikipedia gets an embedding check against FLORES, whose sources are Wikimedia domains [gap_matrix.data_akan row 7].
5. Output: a contamination report for the Stage 3 gate `stage_3_contamination_clear` (signed by Pod D, not by this panel).

### 2.4 Provenance tags and licence record (record only; not a ranking factor)
Each document carries `{source_id, variety, domain, licence_record, risk_tag, release_droppable, orth_mapped, heldout_excluded}`. Shards are split by `risk_tag`, so a release build can exclude them by config.

| Source | Licence record | risk_tag |
|---|---|---|
| FineWeb, FineWeb-Edu, FineMath, FineWeb2 | ODC-By + CC ToU [L: de_fineweb2024, dm_card_finemath, de_doc_cc_terms] | none |
| MADLAD `ak` | CC-BY-4.0 vs odc-by conflict [L: da_madlad_card] | licence_conflict |
| Glot500-c, Goldfish/NLLB-mined, GlotSparse | packaging CC0 / mixed; underlying text not owned by packagers [L: da_glot500_card, da_glotsparse_card] | mixed_upstream |
| tw.wikipedia, BibleTTS text | CC BY-SA | share_alike |
| Cosmopedia maths-audience subsets | Apache-2.0; Mixtral-generated [L: dm_card_cosmopedia] | synthetic_generator |
| MAFAND train, Alabi twi_text_c3, UGSpeech | CC-BY-NC / NC-ND [L: da_lafand_repo, da_alabi2019massive, da_ugspeech_mirror] | nc_licence |
| MoE SHS curriculum | (c) MoE, no open licence (human risk acceptance) | moe_copyright_risk |
| IA modern books | likely in copyright (human risk acceptance) | ia_modern_risk |
| IA pre-1931 | uploader NOT_IN_COPYRIGHT flag only | pd_uploader_flag |
| Bible Society of Ghana editions | permission not obtained (standing policy) | bsg_permission_pending |
| NWT (jw.org) | ToS prohibits text-and-data mining (human risk acceptance) [L: da_cashdan2025jw300] | jw_tos_risk |
| DCLM-Baseline (screen arm only) | CC-BY-4.0, "research use only" [L: de_doc_dclm_baseline] | research_only |

**Release caveat (not a licence judgement).** Dropping a shard before release does not remove it from weights already trained on it. A release without `jw_tos_risk` / `moe_copyright_risk` / `ia_modern_risk` data needs a re-run of P1 (~29 TPU-h v5e-8 [X]) or a decision at the Stage 10 gate. Screen arm S10 measures what dropping jw.org text costs (open question H2).

## 3. Pass 1: Generation (9 candidates, 6 personas)
| ID | Persona | One-sentence hypothesis | Predicted effect | Proxy test |
|---|---|---|---|---|
| D1 | Scaling-law theorist | A static shuffled mixture with Twi capped at ~16 epochs is the loss-optimal recipe at 500M/10B | best or tied primary loss | cap arms {8,16,32} |
| D2 | Data-centric researcher | Putting maths and the cleanest Twi in the WSD decay improves maths and Akan at equal tokens | maths-probe loss -0.03 to -0.06 nats/byte [X] | decay-composition arm |
| D3 | Developmental (human RQ1 form) | English-only for the first 40%, then Twi + maths, beats shuffled | prior negative | staged vs shuffled |
| D4 | Optimisation specialist | COOLDOWN: Twi heavily up-sampled early, reduced late | Akan loss gain | decreasing schedule arm |
| D5 | Evaluation skeptic | Augmented Twi views (paraphrase/back-translation) beat raw repetition | Akan loss at ≤4 epochs | augmented vs repeated |
| D6 | Contrarian | Twi at 20-30% of tokens, the Jeha optimum for 380-600M [L: dx_jeha2026mix] | Akan large gain | share sweep |
| D7 | Systems/efficiency engineer | 6B tokens suffice (RQ8), so cut P1 compute | equal fluency at 0.6x compute | token curve |
| D8 | Data-centric (knowledge-light) | FineWeb-Edu score band 2-3 instead of ≥3 improves later abstention (RQ3) | CAP-KNOW after P3 | post-P3 only |
| D9 | Evaluation skeptic (Ghanaian English) | Up-weighting Ghanaian-English domains improves EN-Twi code-switch loss | CS loss | domain arm |

## 4. Pass 2: Proximity
| Cluster | Members | Merge rule | Survivor |
|---|---|---|---|
| K1 static mix | D1, D7 | Token budget is read off checkpoints of the same run (RQ8 curve) | C1 |
| K2 dynamic Twi/maths timing | D2, D4 | One experiment (Twi timing direction) falsifies both | C2 (D4 as reverse arm, later E3) |
| K3 staged | D3 | distinct | C3 |
| K4 augmentation | D5 | distinct | C4 |
| K5 English composition | D8, D9 | Same English-source experiment | C5 |
| K6 Twi-max | D6 | distinct | eliminated in Pass 3 |

## 5. Pass 3: Reflection
- **D6 eliminated (refuted).** 2-3B Akan tokens over ~29M unique is ~70-100 epochs [X]. That is beyond the 15-20x mixture optimum [L: dx_sedova2026mixture], and larger models overfit sooner [L: dx_sedova2026mixture]. Jeha's 0.33 / 0.14 optimal shares at 380M / 600M [L: dx_jeha2026mix] assume 200M unique tokens, about 7x our pool. Its useful lesson is kept: bilingual mixing beat HP tuning by 5.7-12.9% on target loss [L: dx_jeha2026mix], so Twi stays in the mix at the epoch cap.
- **C3 kept, flagged negative prior.** Mixed beat staged in 15/15 configs at 110M [L: dx_hwang2026exposure]. Staged introduction did not change final loss at 1.1-3B [L: dx_foroutan2025revisiting]. Sequential L1→L2 causes L1 forgetting [L: dx_gogoulou2024shift, dx_shen2024bambino]. The supporting side: a two-stage recipe is optimal for small target corpora, but with the target ratio raised *late*, not English first [L: dx_akimoto2024m3]. C3 is kept because RQ1 is a registered question and must be tested as asked (anti-scope-narrowing).
- **C4 kept, flagged blocked.** It needs a Twi generator (teacher deferred to the human), and the human excludes MT Twi on quality grounds. Simplified second views beat repetition at 124-256M [L: dx_roque2025beyond], but translationese costs -0.87% understanding / -2.35% generation [L: da_doshi2024translationese].
- **C5 kept, flagged.** Its primary endpoint (RQ3 abstention) exists only after P3. Knowledge-light evidence is one abstract-level paper [L: dx_cohen2026knowledgeless] plus LaCy at 334M [L: dx_ujvary2026lacy]. The edu classifier is biased toward academic text [L: de_doc_fineweb_edu_clf]. C4 filters "may disproportionately remove" minority-dialect text [L: de_c4doc2021], which is a reason to keep a FineWeb score-2 band in every recipe.
- **Maths/code evidence used by all.** FineMath targets high-school to early-undergraduate content [L: dm_benallal2025smollm2]. arXiv-heavy maths gives no gain [L: dm_shao2024deepseekmath, dm_wang2023mathpile]. Maths added only in the anneal lifted GSM* 28.5→52.0 at 1B [L: dm_olmo2024olmo2]. SmolLM2 maths shares were 0→5→10→14% across stages [L: dm_benallal2025smollm2]. 25% code was best for NL reasoning at 470M [L: dm_aryabumi2024code], but code is off the human's P1 list, so it is a flagged arm only. TinyGSM is excluded: it is GSM8K-seeded, which is a contamination risk [L: dm_liu2023tinygsm].

## 6. Pass 4: Round-robin (5 survivors, 10 matches)
Judge criteria, in order: falsifiability on P1 metrics; information gain per TPU-hour; effect-size plausibility; confounding risk. Licence is not a criterion.
| Entrant | W-L | Elo after Pass 4 |
|---|---|---|
| C2 Mix-then-anneal | 4-0 | 1258.24 |
| C1 Shuffled capped mix | 3-1 | 1229.89 |
| C3 Literal staged | 2-2 | 1200.74 |
| C5 Knowledge-light EN | 1-3 | 1169.44 |
| C4 Augmented Twi | 0-4 | 1141.70 |

## 7. Pass 5: Evolution (top 3 recombined; 12 re-ranking matches)
- **E1 = C1 totals + C2 placement.** Per-source totals are equal to C1. Maths 4%→14% and Akan 3.5%→7% from stable to decay. The MoE curriculum and IA books are concentrated in the decay. Attribution arms move only maths or only Akan.
- **E2 = E1 + a 10% developmental warm-start.** Simple English first (readability-ordered FineWeb-Edu [L: dx_zhang2025curriculum]; warm-start then shuffle gave +2.6% at the last checkpoint at constant LR [L: dx_zhang2025curriculum]). Twi enters at 10%, not 40%.
- **E3 = C1 totals + COOLDOWN.** Akan is 4.75% of stable tokens and 2.0% of decay tokens [X]; a decreasing schedule beat an increasing one [L: dx_li2024upsample].

## 8. Final Elo table
| Rank | Entrant | Final Elo | Fate |
|---|---|---|---|
| 1 | **E1 Capped mix-then-anneal** | **1277.90** | DATA-CAND-001 (winner) |
| 2 | C1 Shuffled capped mix | 1244.99 | DATA-CAND-002 (runner-up; the mandatory control) |
| 3 | E2 Developmental warm-start | 1218.41 | DATA-CAND-003 (RQ1 arm) |
| 4 | C2 Mix-then-anneal (unmatched totals) | 1204.76 | superseded by E1 |
| 5 | E3 COOLDOWN | 1186.37 | Tier A screen arm |
| 6 | C5 Knowledge-light EN | 1169.44 | deferred to the RQ3 RFC |
| 7 | C3 Literal staged | 1156.43 | **kept as the confirmatory RQ1 arm** (tested as asked) |
| 8 | C4 Augmented Twi | 1141.70 | deferred (generator + MT exclusion) |

## 9. Shared token table (all recipes, 10.0B; per-source totals identical) [X]
| Source | Total tokens | Share |
|---|---|---|
| English: FineWeb-Edu score ≥3 | 7.18B | 71.8% |
| English: FineWeb-Edu score-2 band (register breadth; .gh domains x2 [X]) | 1.80B | 18.0% |
| Maths: FineMath-4+ | 0.45B (<0.05 epochs of 9.6B [L: dm_card_finemath]) | 4.5% |
| Maths: Cosmopedia khanacademy/openstax/auto_math_text subsets | 0.10B | 1.0% |
| Maths: lab-generated arithmetic (single-digit, reversed/scratchpad formats [L: dm_lee2023arith]) | 0.04B | 0.4% |
| Maths: Twi maths templates (lab-generated number words and word problems, native-checked) | 0.01B | 0.1% |
| Akan non-religious (24M unique x ~16 epochs) | 0.386B | 3.86% |
| Akan religious (≤8% of Akan; jw.org ≤50% of this) | 0.034B (~6.8 epochs of ~5M) | 0.34% |
| Code | 0 (S12 arm: 0.20B Stack-Edu Python+Shell [L: dm_card_stackedu]) | 0% |
| **Total** | **10.00B** | Akan 4.2%, maths 6.0%, EN 89.8% |

The Akan share (4.2%) is **supply-limited**, not chosen. The literature optimum at this size would be ~14-33% [L: dx_jeha2026mix] if 200M unique tokens existed. More unique Twi is therefore the single highest-value lever (open question H1).

## 10. Proxy campaign (pre-registered in DATA-CAND-001 §7; per-run costs from RFC-0001 §4.2: Tier A LR-grid ~0.107 h, Tier A 0.75B ~0.30 h, Tier B 1.2B ~0.68 h on v5e-8 [X])
| Block | Content | Runs | v5e-8 TPU-h [X] | v3-8 (x3.2) [X] |
|---|---|---|---|---|
| LR grids | 3-point peak-LR grid for each of the 6 confirmatory arms plus 1 dense config, Tier A 0.25B tokens, 1 seed (tuning-playbook) | 21 | 2.2 | 7.2 |
| Screen | 12 looped arms + 2 dense cross-checks (C1, E1 on D-P), Tier A 48M, 0.75B tokens, 2 seeds | 28 | 8.4 | 26.9 |
| RQ2 confirm | Twi cap {8,16,32}, Tier A, 10 seeds | 30 | 9.0 | 28.8 |
| RQ1 + winner confirm | C1, E1, E2, C3, Tier B 89M, 1.2B tokens, 10 seeds | 40 | 27.2 (20.4 if C1 is shared with the RFC-0001 Tier B looped default) | 87.0 (65.3) |
| **Total** | | 119 | **46.8 (40.0 shared)** | **149.9 (128.2)** |
| Plan-lite | RQ1 confirm at Tier A (0.30 h/run) instead of Tier B | 119 | 31.6 | 101.1 |

This **exceeds the remaining de-risk allocation**: 50 h minus RFC-0001's 41.5 h leaves 8.5 h. A human decision is needed (H4).

## 11. Points of agreement across the panel
1. Shuffled C1 is the control in every comparison and the default P1 recipe if nothing beats it.
2. Per-source totals are matched across arms and the WSD schedule is identical.
3. Twi is capped at ~16 epochs and up-sampled to the cap, never beyond.
4. Religious ≤10% of Akan; jw.org ≤50% of religious; verse-ID decontamination.
5. Code 0% in P1 unless the human adds it.

## 12. Open questions for the human
- **H1** More unique Twi is the biggest lever (supply-limited at 4.2%). Are there further sources: Bureau of Ghana Languages, Ghanaian newspapers, radio transcripts, community collection for Mfantse?
- **H2** jw.org NWT (and the MoE / modern-IA shards): accept that a public release requires a P1 re-run without the `*_risk` shards (~29 TPU-h), or decide at Stage 10?
- **H3** JW300 periodicals (~15M tokens, religious, inconsistent diacritics) are excluded on quality/domain grounds by default. Do you agree?
- **H4** Proxy budget: 40-47 v5e-h (Plan-lite 31.6) against 8.5 h of de-risk remaining. Options: raise the cap, reallocate from scaled_experiments, or approve Plan-lite.
- **H5** Code in P1: keep 0% (your list) or allow a 2% Python/shell arm (S12)?
- **H6** Orthography: please review the old→modern mapping table and do the 200-line spot-checks for the pre-1931 items.

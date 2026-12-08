# Task Ledger (Outer Loop). Owner: program-orchestrator

Updated only after a verified stage completion, a human decision, or a stall reset.

## Mandate
Drago: a ~500M-parameter **English + Twi** model trained with a human-like developmental curriculum
(P1 pretrain → P2 mid-train → P3 post-train). It is not a leaderboard model. It should excel at
scripting (shell/Python), tool calls, RAG and college-level maths, and know the limits of its knowledge.
The canonical spec is `program_brief` + `program_phases` in `state/verification_state.yaml`.
No architecture commitments before Stage 2 produces an approved RFC.

## Verified Facts (human decisions, 2026-12-02)
- Languages: English and Twi only. Other languages are out of scope.
- P1 pretraining: cleaned English Common Crawl derivative + fundamental maths, with Twi from books,
  web and datasets, because Common Crawl Twi coverage is thin. The aim is language competence, not knowledge volume.
- P1 exit persona: "Ghanaian high-school student" (fluent EN/Twi, fundamentals).
- P2 mid-training: SFT + RL (+ other techniques) for tool calls and shell/Python scripting;
  teacher-student training for mathematics using a frontier LLM teacher.
- P3 post-training: chat template, long context, thinking.
- Final persona: "peak college student", strong within its domains, with no knowledge of unseen topics.
- Twi scope = all Akan varieties (Asante Twi, Akuapem Twi, Fante).
- English–Twi code-switching is supported in both understanding and generation.
- Native-speaker evaluation: the lab owner (native Akan speaker).
- Context length: delegated to the lab. Working target 32K (floor 16K), confirmed at Stage 2.
- Model size: ~500M unique parameters, FINAL, trained directly (no 270M stage). All Akan varieties kept.
- Default loop schedule for experiments: mean ~2 training loops, more at inference. Fall back to dense if looped loses at matched FLOPs.
- Planning estimate: 500M looped full program ~165 TPU-h (~9.5 wk of Kaggle TPU quota); dense ~108 TPU-h (~6.2 wk).
- Architecture direction: looped / recurrent-depth transformer is the leading hypothesis (RQ9), to be validated against a standard transformer. Not yet a fact.
- Checkpoint storage: Hugging Face Hub (private repos, token in platform secrets only).
- Compute: no local NVIDIA GPU. Free tiers only (Kaggle GPU/TPU, Colab), with checkpointing.
- (2026-12-03) RFC-0001 architecture APPROVED. Fallback chain: looped dense → looped MoE → standard dense (K1/K2/K7).
- (2026-12-03) P1 data: include Akan Bible translations for all varieties (Asante, Akuapem, Fante), with these conditions:
  - Check the licence for each version. Public-domain editions can be used directly; modern Bible Society of Ghana editions need permission or a recorded risk decision.
  - jw.org NWT INCLUDED (human override 2026-12-03; ToS risk accepted; provenance-tagged so it can be dropped before public release).
  - Cap the Bible's share of the Akan data.
  - Decontaminate against Bible-domain evals.
  - Map old orthography to modern.

- (2026-12-03, STANDING) Data licence risk is accepted by default. The project is non-commercial and for public good. Don't ask the human for each source; just record provenance and licence per source. Quality filters and eval decontamination still apply.

- (2026-12-03) Data cleaning platform: Modal (Starter $30/month credits). Training platforms are unchanged.
- (2026-12-03, revised) RFC-0002: code is 0% in P1, with no code test arm. Code and scripting are left to P2.

## Open Lookup Queue
### Needs the human
- [x] (2026-12-05) Asante BECE test BUILT (evaluation-statistician): 540 items.
  - dev 2009-12: 155 MCQ + 65 P2; locked test 2013-19: 265 MCQ + 55 P2.
  - 50 exclusions; 15 WAEC reuse groups deduped.
  - Files: eval_vault/bece_asante/.
  - Blocklist: eval_vault/blocklists/bece_asante.txt (24,830 hashes), handoff copy at state/handoff/blocklist_bece_asante.txt.
- [ ] (human) Answer-check sheet eval_vault/bece_asante/answer_check_sheet.csv (50 dev items). Rule: >=47/50 agree -> trust the keys.
- [ ] (infra) Stage-2 decontamination, so blocklists apply without re-running stage 1. On resume, re-dispatch the evaluation-statistician with the same brief: wiseman blog 2009-2019, ~439 MCQ + 150 P2; dev/test split; scoring spec; 50-item native answer-check sheet; hashed decontam blocklist. Check eval_vault/ for partial output first. Remind the human at the next session or status check.
- [ ] Target deadline for the program (sets gpu_hours_cap from weekly quotas)
- [ ] Agent token-spend cap (or confirm agents run under a flat subscription)
- [x] Apply to Google TPU Research Cloud: YES (human 2026-12-03). [ ] Human submits form at sites.research.google/trc using docs/applications/trc_application_draft.md; [ ] on acceptance, infra re-plans compute_envelope (TPU type, quota window, GCS bucket cost)
- [ ] Teacher model for P2 maths distillation: human chooses later; licence/terms review required (BLOCKING for P2 only)
- [ ] Second native Akan rater (recommended before claim-grade Twi results)
  - (2026-12-05) Silver gate scoring: the human scores ALONE (Yaw not rating). The kit's W and Y blocks are both filled by the human, at least a day apart. The 29 overlap clips therefore measure INTRA-rater consistency, not inter-rater agreement: report them as such. A single-rater gate is a recorded limitation.
### For the agents (Stage 1)
- [ ] (infra) Verify current Kaggle/Colab free quotas, accelerator types, session limits, storage limits, terms of service
- [ ] (infra) HF Hub checkpoint plan: verify private-repo storage limits, history pruning, rate limits; retention policy; resume-from-Hub test across Kaggle TPU/GPU and Colab
- [ ] (infra) Where the tokenized corpus lives (HF dataset repo vs. Kaggle datasets) and streaming throughput to TPU
- [ ] (infra) Measure real tokens/sec for 1B on Kaggle TPU vs. T4x2 (RQ7), including resume correctness
- [ ] Akan corpora inventory per variety (Asante/Akuapem/Fante): sizes, licences, orthography (books, religious text, news, radio transcripts, public datasets)
- [ ] Code-switched English–Twi data sources (social media, transcripts) and how to evaluate code-switching
- [ ] Existing Twi/Akan NLP benchmarks and test sets; gaps that need a lab-built eval
- [ ] Evidence on curriculum ordering / developmental pretraining for LMs
- [ ] Knowledge-light pretraining + retrieval reliance; abstention training methods
- [ ] Looped / recurrent-depth / universal transformers: training stability, loop schedules, truncated backprop, knowledge vs. reasoning trade-off, test-time loop scaling, TPU/XLA implementations (RQ9, RQ10)
- [ ] Small-model (≤ 2B) recipes for tool use, code execution RL, and maths distillation
- [ ] Tokenizers for low-resource languages with diacritics (ɛ, ɔ)
- [ ] Eval suites per capability (EN fluency, maths, tool calling, scripting-by-execution, RAG faithfulness, long context, hallucination/abstention)

### Data leads found by orchestrator (2026-12-03, pending human licence decision)
- [x] (INCLUDED, human accepted risk 2026-12-03; fetch at training time; manifest state/data_sources/moe_akan_curriculum.tsv) Ministry of Education Ghana, curriculumresources.edu.gh: SHS Year 1-3 learner materials (8 sections/yr) and teacher manuals for Asante Twi, Akuapem Twi and Mfantse.
  - Format: free PDFs, born-digital InDesign files. Text extracts cleanly, with correct ɛ/ɔ, and is mostly in Akan.
  - Size: about 18k characters per learner section. L and T versions look like duplicates, so dedupe them.
  - Rights: the site says "©2026 Ministry of Education", and no open licence was found. Needs MoE/NaCCA permission or a recorded risk decision.
  - Use: hold out part of it as a Twi eval set. It is the biggest known Fante source.
- [ ] Kumawood movie dialogue (Asante): no Twi subtitle files were found, only English subtitles. Would need ASR plus native review. Commercial copyright.
- [ ] Asante/Twi–English parallel corpora:
  - GhanaNLP parallel corpora, arXiv 2603.13793 (dialect-labelled)
  - Mendeley x3f8w84s7h (16k pairs, dialect unstated)
  - HF ghananlpcommunity/twi-english-parallel-text

- [x] (EVAL-ONLY, human 2026-12-03) Twi tweets: AsanteTwiSenti (10,095 tweets; "multilingual" label = code-switched EN-Twi) and AfriSenti Twi. Stage 3: statistician locks them as code-switching test/dev sets. Training corpus must be decontaminated against them.
- [ ] (human 2026-12-05) WASSCE + BECE Akan past papers (all 3 varieties): collect as an EVALUATION benchmark (P1 exit persona = SHS student); training use limited to older-year comprehension passages, if any. Inventory requested from literature-surveyor -> literature/data_sources/wassce_bece_akan.tsv; then the statistician designs the held-out set. WAEC copyright; standing risk policy applies, tag the provenance.
  - (2026-12-05, surveyor result) No WASSCE Akan papers were found online; only Chief Examiners' reports (2011-14, 2016-19) and one sample/scheme PDF. BECE on Kuulchat (typed web pages): Asante 29 sittings (1990-2024), Akuapem 28 (1991-2022), each 40 MCQ + ~34 theory items. Questions are free; solutions are behind a premium paywall. Fante is available only from paid Word Publishers. Answer provenance unknown everywhere. No exam-derived Akan benchmark exists (AfriMMLU-Twi is translated MMLU; Afri-MCQA-Twi has 537 cultural MCQs). Kuulchat is typed web text, so the FineWeb2 Twi corpus may contain it: it must be in the decontamination blocklist.
  - (2026-12-05, surveyor round 2) FREE answers: wisemaneducationsite.blogspot.com, BECE Asante Twi 2009-2019. 439 MCQ with answers, plus 150 P2 items (comprehension and lexis, 2010-14). The author is unattributed; 7/7 spot-checks plausible; answers need native verification. None free for Akuapem, Fante or WASSCE. The MySchoolGist PDF is a syllabus, not a marking scheme.
- [ ] (human, open) Synthetic code-switching in training: allow a small capped share, or real mixing only?
- [ ] (human) Provide a few hundred natural EN-Twi mixed sentences for the code-switching test set.

### Additional Akan book leads (orchestrator search, 2026-12-03; for the Akan surveyor or the data pipeline to verify)
- [x] Internet Archive public-domain items ADDED to the recipe (human 2026-12-03); manifest at state/data_sources/internet_archive_akan_pd.tsv. Modern IA items: INCLUDED, risk accepted by human 2026-12-03 (tag ia_modern_risk).
- MoE site: no more Akan learner books beyond the 94 already in the manifest. The "Ghanaian Language(s)" series are cross-language documents in English, each re-uploaded 10-20 times under the same file size. Nzema is not Akan, so exclude it.
- Internet Archive (283 hits for Akan-language texts):
  - Likely public domain:
    - Christaller dictionary 1881
    - Anyamesem mu nsem 1855
    - Akuapem NT 1870
    - Asante NT 1905
    - Tshi lessons 1911
    - Rattray proverbs 1916
    - Rattray "Akan-Ashanti folk-tales" 1930, bilingual (1930 US works have been public domain since 2026-01-01; verify)
    - "The New Script" 1930
  - Modern, rights to check:
    - "Me Nko Me Yam: Agorɔ Bi" (1960 Twi play)
    - "Nyansapɔw" (2000)
    - "Akan Nsɛmfuasekyerɛ" (2006)
    - "Afapim Mmiennsa Nwoma"
    - UDHR in Akan (x3)
    - Twi/Fante "Prayer That Jesus Taught" (2025)
    - Bible Society Asante/Akuapem Bibles (DBS uploads)
  - Religious, other: islamhouse.com Akan Islamic books (licence to check). LDS Fante/Asante hymnbooks are copyright Intellectual Reserve; exclude unless the human decides otherwise.
  - EXCLUDE: about 60 "Twi ... Tract" items from one uploader, at least one labelled "Google Cloud Translation". These are machine-translated.
- Still to check:
  - Bloom Library: the API refused our anonymous request; check its language filter by hand.
  - USAID/FHI360 "Learning" early-grade readers in Asante, Akuapem and Fante, P1-P3 (2014-2023; 15M+ materials). No download location found yet. Ask GES or FHI360 whether they are on the Global Digital Library.
  - Bureau of Ghana Languages publications. Not digitised online; would need direct contact.

- (2026-12-04, native review of smoke run) FineWeb2 twi_Latn is heavily BIBLE text, in Twi and in mislabelled foreign scripts, with verse numbers glued into words. Consequences:
  - The non-religious Akan estimate (~24M) is probably inflated. Re-derive it after the bible_web tagging.
  - Web Bible text must count toward the RFC-0002 Bible cap.
  - The whole-document script filter dropped real Twi chapters. Changed to line-level stripping.
  - (2026-12-04, smoke re-run after fixes, 100-doc sample, preliminary) fineweb2_twi: 98/100 docs kept (was 87); bible_web = 42% of docs, 56% of chars. moe_curriculum para_dup 23% (learner/teacher copies, expected). ia_akan overlap 0% is not meaningful in smoke (2 IA items). Real figures come from the full RUN_GROUP a run. Output still UNDECONTAMINATED: statistician blocklist needed before training.

- (2026-12-04, MEASURED: full RUN_GROUP a run, reduce exit 0; UNDECONTAMINATED) Final est. tokens:
  - fineweb2_twi 6.90M (4,358/6,023 docs; bible_web = 54% of docs and 64% of chars; chapter_dup 26.5%, exact_dup 803; 0% overlap with the IA Bibles, which use a different translation and orthography)
  - ia_akan 3.62M (17 docs)
  - moe_curriculum 1.35M (62/215 docs; 47 dropped for quality:mean_word_len. ROOT CAUSE: split_sections took contents-page rows as section headings, so the dropped docs were tiny TOC fragments (~15k words) and the real text landed in oversized sections. Volume is unchanged (~1.19M words), but the MoE HOLDOUT SELECTION IS INVALID: the held-out sections were fragments, and the real text went to training. moe_curriculum must be redone (REDO_SOURCES) and stage 2 recomputed before the statistician locks the MoE eval)
  - waxal_aka 0.87M (10,106 utterances)
  - fineweb2_fat 0.56M
  - kasaspeech ~0 (32,951 train rows share text with held-out splits; read-prompt corpus; expected)
  - TOTAL Akan ~13.3M tokens. Non-religious approx. 7-8M, versus the RFC-0002 estimate of ~29M pool / 20M web non-religious. Web non-religious Twi is ~2.5M, not ~20M.
  - Consequence: at a 16-epoch cap the gold Akan share is about 1%, not 4.2%. RFC-0002 §3.3 re-derivation is needed. The silver tier (H5), enabling the disabled Bible sources (cap-limited) and new non-religious sources now matter much more.

- (2026-12-05, MEASURED: redo run; moe_curriculum re-processed; stage 2 rebuilt over groups a+b; reduce exit 0; UNDECONTAMINATED) Final est. tokens:
  - Gold, ~13.4M: fineweb2_twi 6.90M, ia_akan 3.62M, moe_curriculum 1.36M (224 sections, 94 final after L/T dedup + holdout), waxal_aka 0.87M, fineweb2_fat 0.56M, kasaspeech ~0.
  - Silver, ~23.0M: ghana_podcasts 22.49M, twi_health_google 0.52M (915 docs), kumawood_stt ~0 (8 docs; effectively dead).
  - TOTAL ~36.4M tokens, conditional on the silver gate.
  - Silver review kit: 143 clips (ghana_podcasts 53, twi_health_google 88, kumawood_stt 2), 29 double-rated. The pool was limited by native_review sampling of 200 per source before filtering. Kumawood cannot be judged; drop it from silver.
  - Still needed: the human's paste of the printed MoE holdout selection, to confirm no fragment flags.
- (2026-12-06, MEASURED: silver register redo, stage 1 done; reduce hit the time budget, exit 3; decontam ACTIVE bece_asante sha256:7df3a1d6a32e) Silver segment words by English share, before the en_dominant drop:
  - ghana_podcasts: 0-5% 6.74M | 5-10% 3.59M | 10-20% 4.78M | 20-40% 3.73M | 40-60% 1.04M | >60% 0.28M (dropped). So ~34% of podcast words are near-pure Twi, and ~76% are <=20% English.
  - kumawood_stt: 1.09M words at 0-5%, but nearly all of it is lost to the too_short and cross-mirror filters.
  - Gold register (est tokens):
    - akan_pure + light: fineweb2_twi 5.52M, ia_akan 1.56M, moe 0.97M, waxal 0.86M, fineweb2_fat 0.54M
    - mixed: fineweb2_twi 1.35M, ia_akan 1.87M, moe 0.37M
  - CAVEAT: the ia_akan 40-60% band is probably the bilingual Christaller dictionary / Rattray texts (bilingual reference, not code-switching). It should get its own tag, not <|twi-en|>. IA Bibles (old orthography) show 5-10% English, probably false positives from old spelling.
- (2026-12-07, MEASURED: group c stage 1 DONE, 4 workers, ~8 h each, ~94k tokens/s per worker, no failures, decontam bece_asante applied at stage 1) Kept est. tokens:
  - c_fineweb_edu_s3 8.14B (cap 8.26B)
  - c_fineweb_edu_s2 2.08B
  - c_finemath_4plus 0.527B
  - c_cosmo_auto_math_text 56.7M
  - c_cosmo_openstax 55.7M
  - c_cosmo_khanacademy 18.2M (source exhausted below its 23M cap)
  - Total ~10.88B. Remaining for English: light stage 2 (global exact dedup + any new blocklists).
- (2026-12-07) Silver redo: stage 1 used the whole 11 h session twice (twi_health_google is slow; hub 429s on per-file HEAD marker checks while the 4 group-c workers ran), so reduce got ~0 s both times (exit 3 at its first file). The review kit was still built from stage-1 survivors: 200 clips (ghana_podcasts 82, twi_health_google 75, kumawood_stt 43), 29 double-rated. Reduce is still to run.
- (2026-12-07, MEASURED: Akan reduce COMPLETE, groups a+b, exit 0, decontam ACTIVE bece_asante; register-tagged) Final est. tokens:
  - Gold 13.31M: fineweb2_twi 6.90M, ia_akan 3.62M, moe_curriculum 1.36M, waxal_aka 0.87M, fineweb2_fat 0.56M.
  - Silver 29.39M (pending native gate): ghana_podcasts 24.30M (pure 9.16 / light 11.10 / mixed 4.04), twi_health_google 5.08M (0.65 / 3.27 / 1.16), kumawood_stt 0.011M.
  - TOTAL 42.70M. By register: akan_pure ~15.0M, akan_light_mix ~18.6M, akan_mixed ~8.8M (20.6%; includes ia_akan 1.87M of bilingual reference), en_dominant ~0.23M (gold only).
  - OPEN: (a) kumawood_stt lost 3,710 docs to speech_cross_mirror_holdout after having 1.09M near-pure words at stage 1; suspected false positives on short generic dialogue lines; investigate. (b) Light mix (5-20% English; 9.1M podcast tokens in the 10-20% band) currently takes the pure <|twi|> tag: director to reconsider the tag boundary. (c) Light English stage 2 (RUN_REDUCE_EN) still to run.
- (2026-12-07) Kumawood over-drop ROOT CAUSE: the cross-mirror rule also matched bare clip ids. Kumawood ids are per-film indices (00013.flac), so they collided across films and every unit was dropped (old rule kept 0/328 sample units).
  - Fix: clip ids are qualified by film. Kumawood text matching is at segment level with N=6 words (measured collision floor ~0.3% at >=6 words); matching segments are cut out, and a unit is dropped only on heavy overlap. Other sources are unchanged.
  - Expected recovery ~2.7M tokens. Needs a reduce re-run only.
  - New register `bilingual_reference` (8 ia_akan items; RFC-0002 calls the class `bilingual_ref`: align the name).
  - RFC-0002 updated: Akan share ~1.1% without silver, ~5.8% with; <|twi|> only on akan_pure (<=5%); light mix untagged.
- (2026-12-07, human) Pipeline runs stay on Kaggle. The orchestrator and agents do NOT run the pipeline from the local machine against the HF hub or use the HF token locally; offline unit tests only.
- (2026-12-07) Stage-2 wipes are now source-scoped (Stage2Scope): the Akan reduce touches only groups a+b, the English light reduce only c_en; separate reports (stats.* / stats_light.*) and indexes. The English reduce started earlier runs an OLD bundle that still writes the shared reports/stats.* and final/_index.jsonl: refresh the Akan report after it finishes.
## Derived Facts
- RAG is the intended source of factual knowledge, so CAP-KNOW (abstain/retrieve) is a first-class target.
- Twi fluency cannot be validated by automatic metrics alone, so native-speaker evaluation is required.

## Educated Guesses (unverified; must not be treated as facts)
- Twi data will be orders of magnitude smaller than English, so up-sampling and tokenizer choices will dominate Twi quality.
- Curriculum ordering may help less than data quality; RQ1 tests this against a shuffled control.
- Free-tier-only timeline estimate (2026-12-02, unmeasured; assumes Kaggle TPU v3-8 ~20 h/wk + 2xT4 ~30 h/wk, 1B dense on 20B tokens, superseded by 500M decision): Stages 0-3 3-6 wk; proxy sprints 3-6 wk; P1 9-12 wk (bottleneck); P2 4-8 wk; P3 3-6 wk; eval/review 2-4 wk. Total ~6-10 months. GPU-only route ~12-15 months. Replace with measured throughput at Stage 3 (RQ7).
- 500M revision: dense 500M on 20B tokens takes P1 to ~5-6 weeks of TPU quota (total ~5-8 months). A looped 500M costs by effective depth, e.g. ~1.4B-equivalent if a 300M core loops 4x (P1 ~13-16 weeks), unless training uses fewer or randomized loops.

## Milestone DAG
- M0 Stage 0 brief ✅ (program brief) + budget envelope ⏳ → M1 literature grounding (RQ1–RQ6, Twi data inventory)
  → M2 RFCs for P1 → M3 eval suite + noise floor (EN, Twi, maths) → M4 proxy-scale curriculum sprints
  → M5 P1 full run → P1 exit gates → P2 (same loop) → P3 (same loop) → M9 review → M10 release

### Next-step plan (orchestrator, 2026-12-06; human to confirm decisions D1-D4)
- Track A, finish P1 data:
  - A1: silver register redo (running) -> stats -> native rescoring (W, then Y) -> silver-score -> H5 gate input.
  - A2: group c English + maths. Throughput test on 1 shard first. NOTE: sources.yaml uses fineweb-edu sample/10BT (score>=3 only), but RFC-0002 row 6 also needs the score-2 band (1.80B, .gh x2), which is not in that sample. Source mismatch to fix.
  - A3: final reduce with all blocklists.
- Track B, Stage 3 (gates stage_3_eval_noise_calibrated, stage_3_contamination_clear):
  - B1: statistician assembles the eval suite (EN, maths, BECE, MoE holdout, tweets CS, speech test transcripts, Afri-MCQA/AfriMMLU-Twi, purity metric) and blocklists for each.
  - B2: contamination audit (codec-contamination skill).
  - B3: infra builds the JAX training stack (baseline only), tokenizer (BPE + register special tokens, trained on the final mix sample), shard/stream format and resume tests, RQ7 throughput.
  - B4: noise floor = multi-seed baseline proxy runs (needs TPU quota).
- Track C, Stage 4 de-risk sprints: only after both Stage 3 gates PASS.
- Human decisions:
  - D1: RFC-0002 budget option (blocks approval).
  - D2: group c approach (full pipeline on Kaggle vs light path vs Modal).
  - D3: TRC application status.
  - D4: commit the pending changes.

- (2026-12-06) Group-c notebook built: src/drago_data/notebooks/kaggle_group_c.ipynb.
  - Stage 1 only; light English path; per-source token caps; NUM_WORKERS/WORKER_ID parallel workers.
  - Sources renamed c_* (RUN_GROUPS["c_en"]).
  - TODO before the final global reduce: the main notebook's ALL_SOURCES covers groups "abc" (legacy c), NOT c_en, so add c_en. English stage 2 must take the light path (no global MinHash).
  - Local throughput ~100k tokens/s per process with LID stubbed. 355 tests pass.

## Stall / Replan History
- (none)

## 2026-12-07 English light reduce finished (old bundle, Kaggle, ~5.3 h)
- Decontamination ACTIVE (bece_asante sha256:7df3a1d6a32e). Est tokens final:
  c_fineweb_edu_s3 7,973,244,770; c_fineweb_edu_s2 2,076,417,211; c_finemath_4plus 526,579,168;
  c_cosmo_auto_math_text 56,725,578; c_cosmo_openstax 55,703,722; c_cosmo_khanacademy 18,193,788. Total ~10.707B.
- Run used the OLD bundle: wrote the shared reports/stats.* and final/_index.jsonl, not stats_light / _index_light.jsonl.
  Akan rows in that report are the pre-fix values (kumawood_stt 22 docs / 11,464 tokens; no bilingual_reference).
- Open: after the new-bundle Akan reduce, the English index/report must be regenerated or salvaged (English shards themselves are protected by Stage2Scope).
- Next: human runs the Akan reduce on Kaggle with the 529,737-byte bundle.

## 2026-12-07 Final-decontamination step added to the main notebook (infra, offline only)
- New: src/drago_data/holdout_blocklists.py; notebook settings BUILD_HOLDOUT_BLOCKLISTS=True, HOLDOUT_BLOCKLIST_SOURCES=["moe_curriculum","waxal_aka"].
  Reduce cell order: salvage English index -> build holdout_<source>.txt on hub _blocklists/ -> resolve -> Akan reduce -> verdict (DATA CLEANING: COMPLETE / NOT COMPLETE).
- Silver sources + kasaspeech holdouts deliberately NOT blocklisted (single-paragraph merged units: one 13-gram hit drops the unit; wipe risk unmeasured).
- 403 tests pass offline; bundle dist/drago_data_bundle.zip 540,398 bytes. Not run against the live hub. Uncommitted.
- Still without blocklists: eval-only sets never collected (tweets, AfriSenti, FLORES, MAFAND, AfriSwitch, AfriMMLU-Twi, Afri-MCQA) and all English/maths benchmarks. Plan: filter at tokenise/shard time, not another reduce.
- Next: human uploads the bundle and runs the Akan reduce on Kaggle.

## 2026-12-08 Final Akan reduce finished on Kaggle: DATA CLEANING: COMPLETE (bundle 540,398 bytes, ~3.1 h)
- Blocklists applied: bece_asante 7df3a1d6a32e (24,830), holdout_moe_curriculum 41ba54cbb20d (37,340), holdout_waxal_aka f7b3008d8e8b (60,186). No blocklist: kasaspeech, kumawood_stt held-out splits (exact / cross-mirror rules only). ghana_podcasts and twi_health_google have no holdout parquet.
- Est tokens final: fineweb2_twi 6,901,701; ia_akan 3,615,619; moe_curriculum 1,214,514; waxal_aka 867,137; fineweb2_fat 559,337; kasaspeech 1,881 (gold 13.16M).
  ghana_podcasts 24,299,685; twi_health_google 5,080,030; kumawood_stt 1,450,836 (silver 30.83M). Akan total 43.99M.
- Register (est tokens): akan_pure 16.19M, akan_light_mix 18.78M, akan_mixed 6.92M, bilingual_reference 2.03M (all ia_akan), en_dominant 0.07M.
- Kumawood fix confirmed: 22 -> 3,595 docs (cross-mirror drops gone). Earlier "~2.7M tokens" expectation was wrong; 2.63M is the char count.
- moe_curriculum lost 10.86% of chars to its own holdout blocklist (17 docs dropped, 83 docs cut, 264 paragraphs): above the 10% warning. Not inspected; size is consistent with 19 of 224 sections held out and teacher-guide copies. Open: confirm it is copies, not boilerplate.
- English index/report salvaged to final/_index_light.jsonl and reports/stats_light.* (English total ~10.707B, bece_asante only).
- Stage 2 markers complete for all 9 Akan sources. No further cleaning run planned; later blocklists are applied at tokenise/shard time.

## 2026-12-08 Director proposal rfcs/RFC-0001-AMEND-002.md (NOT approved; awaiting human size decision)
- Current 495M looped plan does not fit 2xT4 / 200 h (P1 alone ~385-411 h est., whole programme ~712 h). All figures unmeasured arithmetic (30% MFU, ctx 2048, 30 h/week assumed).
- Options (whole programme charged): A looped 89M @2.0B tok 164 h; B looped 140M @3.0B tok 181 h (director's pick); C looped 191M @3.0B 182 h; D dense 138M @3.0B 130 h. Only D still fits at 20% MFU.
- Director ruling: H1 (495M) is withdrawn before test, not failed; new hypothesis in RFC-0003 at the chosen size; RFC-0002 needs a full amendment (stale pool counts, TPU budgets).
- State fields to update once the human decides: program_brief.parameter_budget, model_size_policy, fallback_chain, platform rows, RQ7/8/9/12 wording, H1 entry; ledger items B3 (JAX stack), B4, D3 (TRC).
- Human questions open: target device + RAM; weekly Kaggle GPU quota; looping stays headline?; 200 h counted per 2xT4 session-hour?

## 2026-12-08 Stage 3 evaluation suite assembled (evaluation-statistician); nothing scored
- eval_vault/SUITE.md, NOISE_FLOOR_PLAN.md, CONTAMINATION_PLAN.md, eval_spec.yaml, specs/heldout_loss.md, specs/register_control.md, graders/register_metric.py; MANIFEST 239 entries. eval_vault/ stays uncommitted.
- Ready: bece_asante (keys provisional), blimp, arc_easy, gsm8k, afrimgsm_twi, afrimmlu_twi (monitor only), mafand_en_twi, afrisenti_twi, asantetwisenti, reasoning_primitives (lab-built E2; director to confirm).
- Spec only (data on private hub): held-out loss sets (E1 + all loss guardrails; NO held-out carve-out exists for English, maths, web Akan, IA books), speech test transcripts, native ratings.
- Gated (needs human): FLORES-200/FLORES+, AfriSwitch. Rejected: Afri-MCQA Twi (image-grounded). 
- Blocklists: 10 files, 2,608,415 hashes merged; handoff copies in state/handoff/blocklist_<name>.txt. To be applied at tokenise/shard time. 8-gram scan lists for short items are scan-only.
- Findings: r_cs = 0.507 (AsanteTwiSenti dev English-word rate; M-CS band 0.254-0.761); Cyrillic U+0511/U+0510 used for Akan letters in AfriMMLU/AfriMGSM Twi and NOT mapped in configs/data/akan_normalisation.yaml; KS2/KS7 rules fire ~50% of the time under no effect (60 pairs, threshold 0.50).
- Noise floor proposal: 5 seeds x 0.75B tokens + LR grid = 4.5B training tokens at the 48M baseline; exceeds the 8 GPU-hour approval limit; no Stage 3 budget line. Needs human approval after S0 throughput.
- Infra to do: held-out carve-out per specs/heldout_loss.md, blocklists at shard time + verification scan, arithmetic generator hold-out rule, map U+0511/U+0510.

## 2026-12-08 RFC-0003 (DRAFT) written; RFC-0002 amended (DRAFT); awaiting human approval
- RFC-0003: model v1 139,624,448 params (d768, 6q:2kv, FFN 2048, 4 / 9x{2,3} / 4), PyTorch fp16, 3.0B tokens; hypothesis H7 (proposed id) replaces H1 (withdrawn before test). Thresholds unchanged. Test at 48M/0.4B tokens x 10 seeds, 89M scale check, one full run. S0 throughput first (expected 78.2k / 114.1k / 25.4k tok/s) with step-down rule.
- Budget (2xT4 session-hours, charged x1.15): 182.2 of 200, 17.8 unallocated; de-risk needs 85.3 h vs 50 h allocation (needs human). Fails at 25% MFU (219 h). All est., unmeasured.
- RFC-0002: arms kept C1, SV (after silver gate), E1; register control tested on tagged C1 runs; NT arm does not fit (KR2 not tested); H3/H4 arms, screens, Tier B/C cut as "not tested". Silver capped at 10% (0.30B): pure first.
- Continuation contingency (RFC-0003 s13): dev-only trigger, +0.5B (6.3 h) or +1.0B (12.6 h), gold Akan only, P1 decay ends at 10% of peak LR.
- Director did NOT read eval_vault (role file forbids); rulings 1-9 on the suite rest on orchestrator summaries -> statistician must confirm each (E2 task list, noise floor 10 x 0.4B + grid = 4.3B tokens, M-CS band [0.254, 0.60], KS2/KS7 exact binomial, P1-exit thresholds, reuse of noise-floor runs as D-P control).
- Human sign-offs open: five assumptions (quota, cap unit, fallback, de-risk share, device), context 2,048 vs 4,096 (+6.6 h), D-F 3 seeds, 3-point LR grid, 10% LR floor, second data arm E1 vs NT, C3/RQ1 and H4 not run, silver-first rule, 60 vs 100 rating pairs, per-block go-ahead over 8 h.
- State fields still stale (to update on approval): fallback_chain, TPU platform rows, TRC, 500M checkpoint line, RQ7/8/9/12 wording, phase allocations, active_hypotheses.
- RFC-0001 row 18 slip noted by director (effective depth at T=3 is 35, not 31).

## 2026-12-08 Tokenizer v0 code + Kaggle notebook written (infra, offline only; not run on real data; uncommitted)
- src/drago_data/tok/ (byte-level BPE via tokenizers==0.23.3), configs/data/tokenizer.yaml, tokenizer_lookalikes_extra.yaml (U+0511, U+0510, U+A7AB), notebooks/kaggle_tokenizer.ipynb. 435 tests pass. Bundle 582,653 bytes. Pipeline fingerprints untouched.
- Specials ids 0-511 fixed: 0 <|pad|>, 1 <|bos|>, 2 <|eos|> (human decision), 3 <|twi|>, 4 <|twi-en|>; 5-23 named reserved (lang, variety, chat, tool, think, retrieval, abstain); 24-511 <|reserved_NNN|>. Shared layout helper tok.build.assemble_document.
- Defaults: vocab 40,960 (optional 32,768 / 49,152); English sample 1.5 GB; silver on, 100 MB cap; temperature tau 3.3, Akan repeat cap 6; bilingual_reference + en_dominant included; 2% EN / 5% Akan held back for the report.
- Held-out exclusion in the sample: document rule + ia_akan book-block rule applied; Bible-chapter rule NOT applied (final docs carry no book/chapter ids) -> sharder must settle this and the work-global block numbering.
- Deviation to review: look-alike normalisation applies to every string (not only Akan context), e.g. curly apostrophe -> straight in English.
- Human to do: push nine benchmark blocklists (state/handoff/blocklist_*.txt), upload bundle, run notebook SMOKE=True then SMOKE=False.

## 2026-12-08 RFC-0003 and RFC-0002 APPROVED by the human; lab in STAGE_3_EVAL_CALIBRATION
- State: H7 registered (H1 under withdrawn_hypotheses), fallback looped -> dense twin, phase allocations 10/45/40/5 (20/90/80/10 h), pause points 16/72/64/8 h.
- Director marked both RFCs approved. KS2/KS7 now 100 untied pairs + 20 repeats (120 judgements); provisional kill at <=41 wins [E], exact threshold owed by the statistician.
- Tight spots noted by director: phase headrooms 5.7/4.7/4.3/3.1 h, so an ablation promotion, the 89M transfer checks or a continuation each need a cross-phase move approved by the human; discovery pause fires if dense throughput < ~88% of expected.
- Running: statistician (rulings check, noise-floor plan, exact KS thresholds, revised held-out rule); infra (PyTorch dense baseline + training stack + S0 dense throughput notebook; NO looped code per Invariant 1).
- Open with human: waiver to write the looped forward pass for S0 speed measurement only; target device + RAM; real weekly Kaggle quota; RFC-0002 hypotheses H2/H5/H6 not yet registered in state (orchestrator to do); README status edit uncommitted.

## 2026-12-08 Statistician: rulings check done (eval_vault/RULINGS_CHECK.md); suite re-pointed at RFC-0003 / H7
- All nine director rulings confirmed (2 with conditions; objection: embedding check for GSM8K not runnable -> number-masked 13-gram scan list built instead).
- KS2/KS7 exact: n=100 untied, kill at W <= 41; false-kill 4.43% each (joint 4.43-8.86%); power 0.62 / 0.91 / 0.99 at true win rate 0.40 / 0.35 / 0.30. Tie-reduced thresholds: 90:36, 80:32, 70:27, 60:23, 50:18, 40:14, 30:10.
- Noise floor v2.0.0: 10 seeds (1101-1110) x 0.4B + 3 x 0.1B LR grid at 48M dense; charged hours = 1,374,000 / v; reuse as D-P control OK under listed conditions (fp16 mitigation ladder applied later would void it -> D-P re-run 11.2 h). Ten-point pass rule for stage_3_eval_noise_calibrated written.
- Held-out spec v1.1.0 (handoff copy updated): Bible-chapter rule removed (religious docs = separate report-only stratum); book rule per final document keyed by text_hash; fineweb2_fat hold-out raised 5% -> 15% for KD6 (needs human accept).
- P1-exit thresholds: procedure only, sealed after S89 and before P1-LR.
- For the director: put exact KS numbers in RFC-0002; RFC-0003 s6.4 prints 30 h discovery (state: 20 h); no rule for data-arm results if looping is killed (arms are trained on the looped model); masked-scan substitute; 0.5 factor in P1-exit rule unsourced.
- For the human: 15% Fante hold-out; go-ahead for the noise-floor block (> 8 GPU-h) when ready; optional product-level P1-exit bar; native tasks (100-pair rating, detector check, prompt labels, 50-item benchmark checks).

## 2026-12-08 Post-approval amendments written into RFC-0003 (PA-1..PA-11) and RFC-0002 (director)
- PA-1 no S0 / no Invariant-1 waiver; PA-2 model stays 139.6M, step-down not in force, 200 h = planning figure (projection: 192 h at 95% speed, 243 h at 75%, 364 h at 50%; v1 speed first known at P1-LR, ~109 h in); PA-3 edge targets; exact KS2/KS7 rule; noise-floor reuse conditions; K7 kill-only caveat; GSM8K masked scan accepted (+ auditor paraphrase review if H2 met on maths alone); held-out spec v1.1.0.
- RFC-0002 s0.7a: rule if looping is killed. Case A (kill before data arms): arms run on dense 48M vs the D-P runs, 12.0 h each. Case B (kill at K7): results "tested on the looped model only", adoption needs a one-seed dense 89M check (5.7 h per arm, replaces the looped transfer check).
- Without S0: discovery 12.0 h, total 179.9 h, headroom 20.1 h (state still carries 14.3 / 182.2 / 17.8 in older entries).
- Open with human: Fante 15% hold-out; 20-pair tie reserve (max 140 judgements); which NPU / phone and what speed is usable; K6 (looped much slower than predicted -> stop and re-plan) and K7 stay as written?; real weekly quota.
- Director moved the fp16-vs-fp32 check and looped resume test to the first job of H-LR (after gates). Statistician to confirm: dense adoption check method, tie-reserve validity, non-religious reading of E1.

## 2026-12-08 PyTorch dense baseline + training stack built (infra; CPU-tested only; uncommitted; no looped code)
- src/drago_model/ (blocks + dense transformer; export-friendly; ONNX export test passes when onnx installed), configs/model/{p48,s89_dense,twin138_dense,tiny}.yaml; src/drago_train/ (shard format spec, loader, AdamW + WSD schedule ending at 10% of peak, fp16 GradScaler, DDP via torchrun, exact resume, 30-min atomic checkpoints, background hub upload under train/<run>/, stability detectors, per-byte held-out loss hook, throughput summary per run); src/infra/ENVIRONMENT.md.
- Parameter counts reproduce RFC-0003 exactly: P48 47,525,632; dense S89 88,097,280; twin 138,443,264.
- 482 tests pass, 1 skipped (ONNX, optional extra). torch==2.15.0, safetensors==0.8.0 in a `train` extra. Separate bundle dist/drago_train_bundle.zip (~40 KiB).
- Never run on CUDA: fp16 scaler, fused AdamW, NCCL DDP, peak-memory logging, real hub upload untested. Micro-batch per T4 at ctx 2,048 / vocab 40,960 unmeasured (logits ~0.8 GB per sequence).
- Choices where the RFCs were silent (residual init, QK-norm form, z-loss 1e-4, eps values, decay rules, warmup form, packing without cross-doc mask): listed in src/drago_train/DESIGN.md; director to confirm.
- Deferred to Stage 4 (looping only): injection adapter, loop-count sampling, state-norm alarm, per-loop KV caches, depth-28.25 init.
- Next: sharder (tokenise + blocklists + held-out carve-out per spec v1.1.0) once tokenizer v0 report is in; first short GPU smoke of the dense stack on Kaggle.

## 2026-12-08 Tokenizer v0 trained on Kaggle (real run); report for vocab 49,152 received (other sizes' numbers not yet seen)
- vocab 49,152: sha256 4c9177b155ed..., sample manifest e1c714202b6b...; train 11.8 min; session ~1.95 h.
- Bytes/token on the held-back slice: English 4.519, Akan 4.373 (pure 4.34, light mix 4.47, mixed 4.30); gold written Akan lower (fineweb2_twi 3.70, ia_akan 3.66, moe 3.69, fineweb2_fat 3.58, Bible 3.35) vs silver speech (podcasts 4.67, health 4.70, kumawood 4.61).
- e-open/o-open words: 91% one token, 0.36% split into > 3 pieces. 460 of 48,640 ordinary tokens unused in 300 MB.
- Look-alike evidence: no mapped look-alike survives normalisation; U+0511/U+0510 not seen in the sample. Unmapped characters are foreign scripts and maths symbols in English text; in Akan text only trace counts (modifier apostrophes U+02BC/U+02B9 ~70, CJK ~150, Cyrillic u 22).
- FINDING: variety labels. 3,992 of 4,013 Akan eval-slice docs have variety "unknown" (not asante/akuapem/fante); only 20 fante + 1 akuapem labelled. Temperature up-sampling by variety therefore acted on one "unknown" group, and the per-variety held-out loss in E1 / G-b / K5 / KD6 may have almost no labelled data. Needs statistician + director + infra (what the variety field actually holds per source).

## 2026-12-08 Tokenizer v0 uploaded to hub (tokenizer/v0/vocab={32768,40960,49152}); 40,960 taken as the registered size
- bytes/token EN / Akan: 32,768 -> 4.383 / 4.251; 40,960 -> 4.462 / 4.321; 49,152 -> 4.519 / 4.373. e/o-open words split > 3 pieces: 0.59% / 0.43% / 0.36%. Session 1.96 h.
- 40,960: vocab sha256 aeba3fe9590fabf61b9954ab985bb4e56ed97aa07e51264c4684aef108876960; sample manifest e1c714202b6b.... RFC-0003's parameter count assumes 40,960; differences between sizes are ~1.5% in tokens, so no reason to change (orchestrator recommendation; human has not objected yet).
- Sample exclusions: 563 held-out docs, 1,212 book-block paragraphs in 6 docs, 6 blocklist hits (afrisenti_twi 2, arc_easy 2, mafand_en_twi 1, afrimmlu_twi 1).
- Dispatched infra: tokenise-and-shard step (carve-out per spec v1.1.0, per-stratum shards, recipe applied by the loader, verification scan, variety-label investigation).

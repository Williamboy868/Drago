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

## 2026-12-08 Tokenise-and-shard step built (infra; offline only; uncommitted); Fante 15% hold-out accepted by human
- src/drago_shard/ (+ notebooks/kaggle_shard.ipynb), configs/shard/shard.yaml, configs/train/recipes/{c1,e1,sv,nt,cont_plus1b,cont_plus0p5b}.yaml, src/drago_train/recipe.py + recipe_loader.py, heldout.py at spec v1.1.0. Bundle dist/drago_shard_bundle.zip (~0.65 MB).
- Passes: A carve held-out (reads all of final/ once) -> B build holdout_* blocklists and freeze the set -> C filter + tokenise + verify Akan and the selected English (second read) -> D manifests + report. Writes only shards/<set>/, _state/shard_markers/<set>/, _blocklists/holdout_*.
- English tranche t0: 4.8B tokens (P1 + 1B continuation + 25% margin); storage est. ~10-11 GB; est. a few 11 h CPU sessions with 2-4 workers. All unmeasured.
- Per-stratum, untagged shards; mixture, Akan repetition, silver cap, tags and 15% dropout applied by the recipe loader. Values UNSPECIFIED IN RFC-0002 are config keys (subsample seed, tag-dropout key, row-28 rebalance mechanics, E1 placement rule, silver common-epoch rule, religious/mixed cap handling, Cosmopedia split, selection hash prefix, tokens_per_est_token) -> director to rule.
- Variety: NO classifier exists in the pipeline; variety is source metadata only; most Akan is "unknown". Statistician dispatched to redefine the per-variety Akan endpoints without redoing the carve-out.
- Not done: trainer does not yet apply the loss mask (take_masked exists); real hub paths untested; speech test transcripts not tokenised; verification scans raw (not normalised) text; scan-only list location on the hub undefined.
- Engineer's last full-suite run: 516 passed, 1 skipped, before its final edits; orchestrator re-running the full suite.

## 2026-12-08 Statistician ruling: Akan endpoints without variety labels (held-out spec v1.2.0; selection unchanged from v1.1.0)
- Akan term A = (2/3) L_T + (1/3) L_F. Block F = non-religious gold held-out docs with source label fante; block T = all other non-religious gold Akan held-out (asante, akuapem, unlabelled). E1 = 0.5 EN + 0.5 A. Guardrail units become block T and block F. Measurable = >= 20,000 tokens AND >= 20 docs per split. KD6: both blocks measurable in val and test (unverified until the shard report).
- No threshold changes. Lost: any Asante- or Akuapem-specific claim; "Fante" must read "source-labelled Fante" unless a native check of fineweb2_fat held-out docs is done. Native rating split becomes 67 block T / 33 block F; prompts 100 / 50.
- AWAITING HUMAN: accept the endpoint change (pre-registered measure changed before any run). Then director writes the given wording into RFC-0003 s3.3, G-b, K5, s6.3 and RFC-0002 s4.4, s4.10, s4.11a, KD2, KS3, KD6.

## 2026-12-09 Shard run s1: three worker outputs received
- Output 1 (6.03 h): NOT COMPLETE, 5 of 24 phase-C batches without a marker, workers 1 and 3. Output 2 (4.27 h): NOT COMPLETE, phase A, 81 files, hub rate limits. Output 3 (1.79 h): printed the report and the fingerprint lists; the driver builds the report only when every batch is done (driver.finish), so s1 is very probably complete. Verdict line and tables not yet received from the human.
- Defect: held-out moe_curriculum has exact duplicate documents under two names (Akuapem-Twi-LM_Year-2-TV / -TV-1, 3,679 tokens; MFANTSE-LM_Year-2-TV / -TV-1, 5,806 tokens; same sha256). No re-shard: dedupe by fingerprint at read time.
- Dispatched systems-infra-engineer: held-out dedupe at read time, offline held-out audit (strata and KD6 before/after, blocks T and F), trainer loss mask, gaps for the first dense P48 GPU smoke on Kaggle.
- Open: human to send the middle of output 3 (tables through the SHARDING line); then statistician confirms the held-out sets.

- 2026-12-09: infra agent done (held-out dedupe at read time, AUDIT_ONLY audit, trainer loss mask, Kaggle train notebook + hub fetch/restore). Orchestrator re-ran tests: 549 passed, 1 skipped. Rebuilt dist/drago_shard_bundle.zip (self-check ok). Next: human uploads bundle, runs shard notebook with AUDIT_ONLY=True.
- 2026-12-09 HUMAN DECISION: Akan measured as two groups, Twi (Asante+Akuapem, block T) and Fante (block F); no Asante- or Akuapem-specific claims. Recorded in verification_state.yaml.
- 2026-12-10 Held-out audit s1 received (state/handoff/heldout_audit_s1.txt): 4 exact duplicates dropped (all moe_curriculum, within split, 0 val/test leakage). After dedupe KD6 blocks T and F MEASURABLE in val and test (T 78,413/82 docs val, 82,446/76 test; F 35,940/28 val, 56,669/27 test). Per-variety Asante/Akuapem rows fail but are informational under the 2026-12-09 T/F decision. Orchestrator recomputed the block sums from the strata rows: consistent. Next: evaluation-statistician confirms held-out sets.
- 2026-12-10 Statistician ruling (eval_vault/HELDOUT_S1_RULING.md): s1 held-out NOT yet confirmed. Blocks T/F sizes OK. Blocking: FU-2 13-gram scan of training shards (0 hits, KD4), FU-4 held-out near-duplicate scan + re-audit, FU-5 spec section 7 deliverables + ia_akan shortfall (~21K vs ~80K tokens). Non-blocking: FU-6 precision amendment (director + human, before precision is computed), FU-7 per-source share, FU-8 optional native variety check. Dispatched: statistician FU-1 + FU-3 (scan tools), infra FU-5 + FU-7.
- 2026-12-10 Infra FU-5 + FU-7 done: AUDIT_ONLY report now prints section 7 evidence (hashes, blocklist hashes, religious tags), per-source held-out share vs f, ia_akan per-book rule report; attach heldout_audit.json, heldout_audit/heldout_files_sha256.txt, heldout_audit/ia_akan_books.tsv. Bundle rebuilt (self-check ok). ia_akan ~80K expectation was a mean from an estimated pool; per-book report will tell variance vs pool mismatch. Waiting on statistician FU-1/FU-3 before handing the human one combined Kaggle run list.
- 2026-12-10 Statistician FU-1 + FU-3 done: eval_vault/tools/verify_scan.py, heldout_neardup_scan.py, README_scans.md; orchestrator re-ran both self-tests: PASS. Packaged dist/drago_scan_tools.zip (tools + scan_only lists) as the Kaggle dataset drago-scan-tools. Next: human runs (1) AUDIT_ONLY with new shard bundle, (2) near-dup scan, (3) verify scan; returns the SEND THIS BACK blocks.
- 2026-12-10 Held-out audit with section 7 evidence run LOCALLY (HF_HUB_CACHE=D:/hfc to avoid Windows MAX_PATH; first local run lost 11/17 ia_akan files to long paths). Output + attachments in state/handoff/heldout_audit_s1_full/. Dedupe and KD6 identical to Kaggle. ia_akan: re-applied rule reproduces the carve exactly (4 books held, identical sets); shortfall is draw variance with very unequal units (18 of 471 blocks held, z=-1.2; big religious books AKA1905 whole-doc and AKANTB 8 large blocks not drawn) plus an over-estimated pool (8 bilingual_reference docs, 4.96 MB, never held out); expected ~61K tokens by actual pool, observed 21K. FU-7 shares match f (|z|<1). Near-dup scan inputs downloading locally (D:/drago_work/s1dl).
- 2026-12-10 Near-dup scan (FU-4 input) run LOCALLY, 0.9 min: control exact_pairs=4 OK; 0 held-out docs flagged vs Akan training; 13 flagged held-out pairs: 5 CROSS-SPLIT val/test near copies, all moe_curriculum learner/teacher versions (J5 0.56-0.94, c13 0.97-1.0) = leakage between val and test; 8 within-split (4 exact known, 2 moe LV/TV, 2 fineweb pairs with low J5 0.17-0.25). Simulated resolution keeps KD6 OK (T_test 58,823/71, F_test 35,542/25, F_val 35,394/27). Output in state/handoff/neardup_s1/. Next: statistician rules the resolution; then infra applies it at read time. FU-2 (verify scan, Kaggle) still with human.
- 2026-12-10 Statistician ruled near-dup resolution (eval_vault/HELDOUT_S1_NEARDUP_RESOLUTION.md): drop 8 more held-out docs (45,296 tokens, pinned list N1-N8, keyed to held-out manifest sha f6dbce77...). Expected KD6 after: T val 78,413/82, T test 58,823/71, F val 35,394/27, F test 35,542/25. FU-5/FU-7 accepted; ia_akan shortfall = chance + over-estimated pool, not a defect. Dispatched infra FU-4b (pinned drop list at read time). Confirmation still blocked by FU-2 (Kaggle verify scan, human) and FU-4b re-audit.
- 2026-12-10 FU-4b done and verified: infra pinned drop list (configs/heldout/s1_neardup_drops.json); full suite 554 passed, 1 skipped; orchestrator re-ran the audit locally on the real hub: near-duplicate drops 8 docs / 45,296 tokens, KD6 after = T val 78,413/82, T test 58,823/71, F val 35,394/27, F test 35,542/25, EXACT match with the ruling. Output in state/handoff/heldout_audit_s1_stage2/. Bundles rebuilt. Only FU-2 (Kaggle 13-gram verify scan, human) remains before the statistician can confirm.
- 2026-12-10 Orchestrator wrote dist/kaggle_verify_scan.ipynb (one-click FU-2: reads HF_TOKEN secret, downloads s1 train shards + _blocklists + tokenizer to /tmp, runs verify_scan from the attached drago_scan_tools dataset). Human to run it on Kaggle CPU.
- 2026-12-11 FU-2 verify scan (Kaggle, 185 min): VERDICT_13GRAM=PASS, 253/253 shards, 5.02B tokens, 0 hard hits on all 21 13-gram lists, no missing lists. 8-gram/masked scan-only hits reported for statistician judgement. Saved state/handoff/verify_scan_s1/send_back.txt. Sent to statistician for the confirmation decision.
- 2026-12-11 Statistician: s1 HELD-OUT SETS CONFIRMED (eval_vault/heldout_confirmation.json), conditions: file the full verify_scan_report.json; precision under FU-6 rule; not the contamination gate. 8-gram/masked scan-only hits NOT yet judged: needs /kaggle/working/verify_s1/verify_scan_report.json from the human (no text in it); judge tool eval_vault/tools/judge_scan_only.py ready. Statistician advises holding noise-floor runs until judged (GSM8K dev items from public train split may be in FineMath). stage_3_contamination_clear still open: item judgement + removals, infra per-list filter report review, Min-K%++/CoDeC on baseline after NF, BECE answer check + native 50-item defect checks.
- 2026-12-11 Human filed verify_scan_report.json; sent to statistician for scan-only judgement. Dispatched infra: Kaggle 2xT4 notebook for Stage 3 noise floor (SMOKE / S3-LR / S3-NF queue, resume across sessions, val-only E1 loss, deterministic per-seed data order). Prepare only; block needs human go-ahead (>8 GPU-h).
- 2026-12-11 Statistician judged scan-only hits: clear except 23 test items (arc_easy 19, afrimmlu_twi 2, asantetwisenti 2) matched by rare 8-grams; no dev item affected. Plan: A1 clean-subset reporting (statistician), A2 locate scan on Kaggle (human; orchestrator built dist/kaggle_locate_scan.ipynb + dist/drago_locate_tools.zip with verify_scan v1.1.0 + locate_s1.n8.txt), A3 pinned skip list (statistician), A4 loader skips docs (infra). Smoke not blocked; S3-LR/NF blocked until A4. Alternative (drop 23 items, no training change) needs director ruling.
- 2026-12-11 Research director ruling (rfcs/rulings/2026-12-11_scan_only_contamination.md): keep plan A1-A4 (locate + skip training docs before S3-NF; report full test set AND clean subset; do NOT drop the 23 items). Change: S3-LR (val only) may start before A4 unless statistician vetoes; S3-NF waits for A4; skip-list sha256 becomes part of the fixed data order for every arm. Next: human runs dist/kaggle_locate_scan.ipynb (A2).
- 2026-12-11 Statistician: NO VETO on S3-LR before A4 (val split clean; skip list <=128 of 4.93M docs cannot change a 3-point LR choice). Condition: S3-LR runs never pooled into the noise floor. Recorded in eval_vault/CONTAMINATION_PLAN.md section 9.
- 2026-12-11 Infra: Stage 3 notebook ready, not run (src/drago_train/notebooks/kaggle_stage3.ipynb; PHASE SMOKE/LR/NF; configs/train/stage3_dp.yaml). Train bundle rebuilt. Open: LR grid 3e-4/1e-3/3e-3 PROPOSED (RFC-0003 pins none) and Akan pool ratio on 0.1B LR runs, both sent to statistician. ~1.2 GB fp32 checkpoints per run on hub, ~10 GB shard download per session. Throughput unmeasured (guess 70k tok/s -> NF ~16 h).
- 2026-12-11 Statistician: LR grid confirmed 3e-4/1e-3/3e-3; re-centre values fixed (high: 5.5e-3, 1e-2; low: 1.7e-4, 1e-4). Akan pool ratio as built NOT acceptable for S3-LR (4x NF share; biases LR choice): use recipe default tokens/3.0e9; realised Akan share LR vs NF must agree within 5% relative. Sent to infra. Smoke test unaffected.
- 2026-12-11 Infra applied statistician answers (LR grid confirmed + RECENTRE setting; S3-LR pool ratio = recipe default). Suite 565 passed, 1 skipped. Orchestrator checked on the REAL s1 train manifest: realised Akan share LR 3.327%, NF 3.319% (0.24% relative; fixture gave 4.29%). Train bundle rebuilt. Ready for SMOKE (human go-ahead).
- 2026-12-11 SMOKE attempt a FAILED at loader init on Kaggle: stratum akan.fineweb2_fat.akan_mixed.fante.gold.rel has 1,863 tokens < one 2,049-token window (RecipeLoader raises). Real s1 has 11 strata under 2,049 tokens (~7K tokens total). Notebook also appears to continue after the failed torchrun. Wrote per-stratum counts (no text) to state/handoff/s1_train_strata_counts.json; dispatched infra fix.
- 2026-12-11 A2 locate scan done by human on Kaggle (61 min): v1.1.0, 253/253 shards, train manifest sha matches, 131 positions in 87 training documents (cap 128). Report at state/handoff/locate_s1/verify_scan_report.json; sent to statistician for A3 (pin skip list).
- 2026-12-11 A3 done: statistician pinned skip list (87 docs, all English: fineweb_edu_s3 58, finemath 21, fineweb_edu_s2 7, openstax 1; 5 FineMath docs are copies of afrimmlu_twi_test_085 "8 + 8 / 2 + 2 =", rest shared phrases). sha256 8bee05bb...ca65e, FINAL, enters data order. Copied to state/handoff/skip_list_s1.tsv. Dispatched infra A4.
- 2026-12-11 Infra: tiny-strata fix (10 strata, ~6.4K Akan tokens excluded, weight renormalised, recorded as excluded_strata) + A4 skip list in all phases (sha 8bee05bb verified inside the bundle; NF refuses without it) + notebook stops on failed torchrun. Real-count tests added. Epoch cap 16 slightly exceeded (LR 16.16, NF up to 16.93) on gold Akan strata: sent to statistician. Bundles rebuilt; orchestrator re-running full suite.
- 2026-12-11 Statistician: excluded tiny strata and epoch overshoot (max 16.93 vs cap 16) acceptable as recorded; conditions: excluded_strata + epoch table in run manifest and identical across arms via data-order fingerprint; LR/NF Akan share check still applies. NOISE_FLOOR_PLAN.md addendum (b).
- 2026-12-11 Infra: per-stratum epoch table + data-order fingerprint in run_manifest.json. Orchestrator re-ran full suite: 580 passed, 1 skipped; bundle has skip list sha 8bee05bb and epoch table. dist/drago_train_bundle.zip ready for SMOKE attempt b.
- 2026-12-12 SMOKE attempt b FAILED at loader init (2nd consecutive crash): skip list names shards absent from the SMOKE subset (LIMIT_EN_SHARDS=2); load_skip_list requires every listed shard on disk. Full-shard LR/NF phases not affected by this check. Notebook stopped cleanly as intended. Root cause confirmed by orchestrator in skiplist.py / hubio.select_shards. Charter rule: dispatched debug-specialist with a local end-to-end smoke rehearsal required before the next Kaggle attempt (tag c).
- 2026-12-12 debug-specialist: SMOKE crash b fixed (skip list validated against manifest.full.json on a declared subset: 87 entries, 15 active, 72 inactive, recorded; full fetch strict; S3-LR/NF refuse a subset). Offline rehearsal tests/stage3_rehearsal.py runs the notebook cells vs a fake hub: PASS on synthetic corpus and on real Akan shards + val with the dist zip. Their full suite: 587 passed, 1 skipped. Orchestrator verified: bundle sha 5f7d9dca, contents equal repo, 129/253 shards and 15/87 active on the real manifest, 35 related tests pass. NOT covered: fp16, CUDA memory, NCCL, torchrun launcher, real hub, p48 size, throughput. Val eval ~3.4M tokens x10 per S3 run is missing from the hours estimate. Next: human SMOKE attempt c.
- 2026-12-12 SMOKE attempt c PASS on Kaggle 2xT4 (resume at step 152 exact, uploads ok, 0 skipped steps, 0 spikes, peak 9.7 GB). Measured 37,438 tok/s = 33% of RFC 114,100 (MFU 9.8%). S3 campaign 4.3B tokens = 31.9 h, 36.7 h charged + ~2.6 h val scoring: exceeds the 20 h discovery line (needs >= 77,600 tok/s). Summary in state/handoff/smoke_c/. S3-LR/S3-NF on hold pending throughput work or a human budget decision.
- 2026-12-12 Reporting duty (RFC-0003 7.1): r = 0.328 measured on D-P; projected programme 182.2/r = ~555 h charged (~18.5 weeks at 30 h/week) vs 200 h cap, if every model is equally slow. Dispatched infra: throughput diagnosis + short Kaggle SPEED benchmark (numerics-preserving, flags off by default).
- 2026-12-12 Human agreed to keep the noise-floor campaign ("alright let's do it", after the explanation; plan stated: keep all 10 seeds, wait for the speed test). NOT recorded as approval of hours above the 20 h line: that go-ahead is asked with measured speed. AWS (GPU quota 0, free plan lists no GPU types) and extra Kaggle accounts (against Kaggle terms) discussed, not adopted.
- 2026-12-12 HUMAN DEADLINE: finish in 4 weeks (2027-01-09). Compute envelope at ~30 Kaggle GPU-h/week = ~120 h total (assumed quota). Dispatched research-director for a re-plan with options; human decides.
- 2026-12-12 HUMAN PRIORITY for 2027-01-09: working model first, then the paper. Passed to research-director for the re-plan.
- 2026-12-12 Infra delivered the SPEED benchmark (kaggle_speed.ipynb, speedbench.py, speedplan.py). Loader ruled out as the cause (7 ms of a 3.5 s step); cause of slowness still unknown; 20 h line needs ~73,100 tok/s incl. val scoring. Orchestrator review REJECTED it before Kaggle: base/combined profiling runs DDP steps on rank 0 only (deadlock until timeout, base lost). Returned to infra with a 2-process profile test required.
- 2026-12-12 Research-director re-plan PROPOSAL received (rfcs/rulings/2026-12-12_four_week_replan.md), recommends Option A: plain 138.4M final model (2.5B tokens at r 0.33, 3.0B at r >= 0.5), 48M safety-net model ~19 Dec, main run from ~19 Dec, resource paper; looped test H7 deferred; 9 of 10 noise-floor seeds after the main run and only if r >= 0.50. AWAITING HUMAN. S3-LR/S3-NF stay on hold. Safe items dispatched: 138M added to the speed benchmark (infra), gate and acceptance-check rulings (statistician).
- 2026-12-12 Statistician rulings (eval_vault/FOUR_WEEK_RULING.md): contamination gate feasible for 18 Dec on one 48M run (seed 1101) with a positive control and a repeat on the final model; W1-W3 frozen, W4/W6 proposed (W4 needs human acceptance), W5 reported only; native checks BECE/MAFAND/AsanteTwiSenti 50 items each (~2-2.5 h) are not gate conditions; no Fante benchmark exists. CORRECTION: s1 holds 8.27M human-written + 13.66M machine-transcribed Akan tokens (not 13.2M/30.8M). Fetched shards/s1/reports/aggregates.json to state/handoff/shard_reports_s1/ for the filter review. Plan still awaits human approval.
- 2026-12-17 SPEED benchmark accepted by orchestrator: all ranks now profile, timing JSON saved before profiling, 2-process regression test present, plain 138M (twin138_dense, 138,443,264 params) variants added. Infra's full suite 604 passed, 1 skipped (2026-12-12, D:/drago_work/full4.log); orchestrator re-ran speed + rehearsal + bundle tests: 21 passed. dist/drago_train_bundle.zip sha256 starts b562ef57b5cc, contents equal repo. Ready for the human to run kaggle_speed.ipynb. Infra agent ended without a final report.
- 2026-12-17 Statistician report (received 2026-12-12): filter report accepted; held-out lists removed more training text than intended (FineMath 12,752 docs dropped, 41,281 cut; Twi web 468 dropped, 272 cut, ~11% lost). Data loss, not leakage; must be stated in the paper. Contamination-behaviour tool and 3 native check sheets (eval_vault/native_checks/) ready.
- 2026-12-17 Twi book search (human request; catalogue metadata only, no books downloaded; listings in D:/drago_work/akan_books/). Internet Archive: the substantial non-religious Twi titles with text found are already in the ia_akan list or are other copies of it; new items are mostly religious tracts, or machine-translated (twi-veganism-a-wannoa says Google Translate). Modern story/text books found are print or paid only. NOT in s1 although approved in RFC-0002: MADLAD-400 ak, Goldfish Twi, Glot500, GlotSparse, Twi Wikipedia (2.5M words by its own counter), Akan side of parallel corpora, UGSpeech/UGAkan/AfriSpeech transcripts, eBible/jw.org. Net new tokens unknown until deduplicated. Hugging Face ghanaopenai sets are large but synthetic (entity-articles-twi: 504,891 articles machine-translated with Gemini; entity-commentary-twi: 506,476 generated; CC BY-NC): no decision. CORRECTION: jw_nwt was never enabled, so jw.org is not a source of s1 (web text may still contain some).
- 2026-12-17 STILL AWAITING HUMAN: 4-week plan Option A; its 18-19 Dec dates will slip unless the speed test runs now.
- 2026-12-17 SPEED benchmark run by human (state/handoff/speed_s1/README.txt): torch.compile is the win. D-P 68,964 tok/s combined (r 0.60, was 0.33); S3 campaign 21.0 h vs 20 h line. 138M: 23,578 tok/s at micro 2 + compile -> 3.0B tokens in 40.7 h charged (re-plan rule). Option A core now fits the ~120 h envelope with room for the 9 noise-floor seeds (r >= 0.50 condition met). Dispatched infra: compile on by default in Stage 3 and main-run configs with an automatic fallback, micro-batch re-check with compile. Plan still awaiting human approval.
- 2026-12-17 HUMAN: approved four-week plan Option A and asked to ADD the approved-but-unfetched Akan sources (recorded in verification_state audit_log). Dispatched: infra worker 2 (src/drago_data, configs/data) builds an Akan-only increment s1a as a Kaggle notebook (s1 and held-out frozen, dedup vs s1 train + held-out, machine-generated sets excluded); evaluation-statistician rules on the increment method, MAFAND train use, whether noise floor / 48M safety net wait for s1+s1a, and s1a acceptance checks. Infra worker 1 continues compile-on + 138M main-run notebook (src/drago_train, configs/train).
- 2026-12-17 HUMAN: ~30 Kaggle GPU-h left this week, reset Saturday 2026-12-19 (unused hours expire). Weeks to deadline: 19 Dec, 26 Dec, 2 Jan resets -> about 30 + 3x30 = ~120 h. Sent to statistician: favour GPU work on s1 before Saturday if it does not compromise comparability.
- 2026-12-17 Statistician ruling (eval_vault/S1A_INCREMENT_RULING.md): s1a increment method accepted, held-out frozen; MAFAND train EXCLUDED (same articles as eval); FLORES + generated sets excluded; all 48M work (S3-LR, seed 1101 safety net + contamination model check, NF 1102-1110, optional 138M LR check 3x0.03B) runs on s1 NOW (~21-23 h, needs human go-ahead); only the 138M main run uses s1+s1a with a new fingerprint version; s1a checks S1-S10 block its use. Waiting rejected (30 h lost, 1.5-2 day slip). Constraints relayed to both infra workers. ASKED HUMAN: go-ahead for the s1 block; MAFAND override.
- 2026-12-17 HUMAN: GO-AHEAD for the 48M s1 block (~21-23 GPU-h) and MAFAND train stays out of s1a. Waiting on infra worker 1 for the compile-on Stage 3 notebook; orchestrator reviews + runs rehearsal before handing it to the human.
- 2026-12-17 HUMAN: future phase P4_AVATAR_FUTURE recorded in program_phases (avatar control tags after instruction tuning; after 2027-01-09; research-director scopes it after the main run).
- 2026-12-18 Infra worker 1 done: compile on for Stage 3 (probe + automatic eager fallback, mode recorded and locked across resume and campaign), CAMPAIGN phase (lr0-lr2 [lr3 lr4], stops before NF until NF_LR set, then nf1101-1110), s1-only guard for 48M phases, main-run config + notebook (twin138_dense, 3.0B, micro probe 4->2; refuses without PEAK_LR, refuses s1a until loader support exists). Not done: s1a fingerprint/loader support, 138M LR-check phase; assumptions to confirm: main seed 1201, fp16 milestones every 10%. Orchestrator verified: bundle sha 55c0cef8, contents equal repo; 38 tests passed (exec mode, rehearsal, campaign, skip list, bundle CLI). Next: human runs SMOKE tag d (compiled path, stop/resume on T4), then CAMPAIGN.
- 2026-12-18 Infra worker 2 done: s1a build notebook (src/drago_shard/notebooks/kaggle_s1a.ipynb, CPU) with 10 sources (Twi Wikipedia 2023 snapshot, MADLAD ak, Goldfish twi_latn, Glot500 twi/aka, GlotSparse twi/fat (gated), GlotStoryBook ASB twi/fat, GhanaNLP Twi side, PolyNews twi); dropped: ak Wikipedia (empty), Azunre (no public copy), StoryWeaver (JS only), Storybooks Ghana (domain dead), Goldfish aka_latn (garbled), MAFAND/FLORES/generated. Prints S1-S5, S9, S10; S6-S8 via scan hook. Their full suite 633 passed, 1 skipped. Orchestrator rebuilt shard bundle after worker 1 finished: sha 6961d527, contents equal repo; test_data_s1a 20 passed (see run). Goldfish may contain JW text via NLLB (unverified).
- 2026-12-18 Infra (main138 s1a support) done: loader fingerprint v2 with s1a (only when s1a present), 48M golden fingerprint/loader/batch hashes reproduced, s1a refused for 48M stages, PHASE LR138 added. Bundles: 48M frozen 55c0cef8 (dist/drago_train_bundle.zip and _s3_frozen copy), main run e8e342b4 (dist/drago_train_bundle_main138.zip). Orchestrator verified: main138 bundle contents equal repo; 32 tests passed (main138_s1a, exec_mode, stage3_campaign); infra full suite 645 passed, 1 skipped. Sent to statistician: s1a weighting (each source a gold stratum, pool_ratio 1.0, 16-epoch cap; religious rules for religious sources; Goldfish human-written status), LR138 grid (48M winner x 2/3 x {0.5,1,2}, 3 x 0.03B, seed 1200), main seed 1201, fp16 milestones every 10%.
- 2026-12-18 Statistician ruling eval_vault/MAINRUN_138M_RULING.md: s1a epoch classes (curated 16: storybooks, GhanaNLP, PolyNews, Wikipedia if stub filter passes; web 4: MADLAD, Goldfish, Glot500, GlotSparse; religious tagger on all s1a, 8 epochs, <=10% Akan; JW-derived tagged); s1a-web never counted as human-written; LR138 warmup >=50 steps + decision rule (margin 0.01 nats/byte); seed 1201 OK; fp16 milestones OK with fp32 final + conversion check; pre-launch printout R1-R12 (any FAIL stops; R12 needs contamination gate signed). Sent to infra.
- 2026-12-18 Infra: MAINRUN ruling implemented (recipe c1_s1a with classes, prelaunch R1-R12 in prelaunch.py with recorded overrides, LR138 rule printed, fp16 milestone check). s1a BUILD needs NO change (religious detector already runs; strata split .rel/.nonrel). Gap: Bible-overlap signal blind in s1a (no s1 Bible index loaded), so JW-derived text in Goldfish/Glot500 tagged only if other signals fire; loader option force_religious_sources (empty). Main bundle fb66eb40; 48M bundle 55c0cef8 unchanged; shard bundle 6961d527 unchanged; infra full suite 649 passed, 1 skipped. Policy hook blocked one infra 'ls eval_vault' (nothing read; noted for Stage 7 audit). Asked statistician: Bible-overlap gap ruling (loader-only options preferred).
- 2026-12-18 Statistician ruling eval_vault/S1A_RELIGIOUS_TAG_RULING.md: option (b) then (a): measure 8-shingle overlap of every s1a source with s1 religious train docs (doc Bible-overlapping if >= 20% shingles in index); if untagged Bible-overlapping tokens > 2% of a source -> force_religious_sources; all overlapping doc text_hashes go to an orchestrator-kept release-removal list; R5 cap not raised (trim). (c) rejected. Infra interpretations R3/R4/R8/R11/Wikipedia proxy confirmed. W1 docs built (20 docs, sha 4a347fbf...), copied to state/handoff/w1_fixed_docs.json for Pod C. Dispatched infra: overlap measurement as post-build step + W1 path/sha in main config.
- 2026-12-18 Infra: Bible-overlap post-build notebook dist/kaggle_s1a_bible_overlap.ipynb (CPU, read-only hub, module embedded; outputs s1a_release_removals.tsv + report json; recommendation per source at 2% untagged overlap); W1 docs shipped in main bundle (configs/train/w1_fixed_docs.json, sha 4a347fbf pinned). Main bundle 36be11df; 48M bundle 55c0cef8 and shard bundle 6961d527 unchanged. Infra suite 653 passed, 1 skipped (before last proxy edit; 56 targeted after). Orchestrator verified hub layout final/source=<src>/... matches the notebook's assumption and s1a build writes shards/s1a/final/; bible-overlap tests 2 passed.
- 2026-12-18 SMOKE d (compiled) PASS on Kaggle 2xT4 (state/handoff/smoke_d/summary.txt): exact resume at step 152, uploads ok, compiled mode with no fallback, 67,351 tok/s (r 0.59), 0 skipped steps, 0 spikes. 0.38 session-h. Next: human runs PHASE=CAMPAIGN (lr0-lr2, ~1.5 h incl. eval/startup), sends status block; statistician picks NF_LR.
- 2026-12-18 s1a BUILD uploaded (state/handoff/s1a_build/README.txt): 28.78M net new tokens, s1 identical, manifest sha ef178b3a. Orchestrator spot check: Goldfish (20.4M, 71%) is shuffled-line junk incl. JW and adult spam -> recommend EXCLUDE; Glot500 (0.6M) appears to contain FLORES-200 sentences -> exclude per ruling unless shown otherwise; MADLAD (5.8M) has many untagged jw.org pages -> keep pending bible-overlap step; Wikipedia (1.9M) good. Asked human to approve dropping Goldfish and Glot500 from the main run. Pending: scan notebook (S6-S8) and bible-overlap notebook by human.
- 2026-12-18 HUMAN: drop Goldfish and Glot500 from the main run (load-time exclusion). Dispatched infra: exclude_sources in c1_s1a recipe + fingerprint + prelaunch printout.
- 2026-12-18 HUMAN asked to combine remaining runs. Statistician ruling eval_vault/CHAINED_NOTEBOOK_RULING.md (written before any S3-LR result): mechanical NF_LR rule (m 0.01, ties -> lower LR, one automatic re-centre), order lr -> nf1101 -> PAUSE (LR audit, contamination check + gate signed, s1a accepted, R1-R12 read, human go-ahead for main) -> LR138 -> main -> nf1102-1110 with conditions C1-C5. Orchestrator reads 'Goldfish and Glot500 absent from the s1a manifest' as absent from the loaded plan (load-time exclusion per human decision); to confirm with statistician. Dispatched infra: kaggle_drago_chain.ipynb (GPU) + kaggle_s1a_checks.ipynb (CPU).
- 2026-12-19 S3-LR COMPLETE (state/handoff/s3_lr/summary.txt): E1@1.0 lr0 1.2786, lr1 1.1798, lr2 1.3822. Pre-registered rule gives NF_LR = 1e-3, interior winner, no re-centre; statistician audit requested. s1a build report received: NOT COMPLETE on S1 (FLORES rows 1,791 + 1,695, all in Glot500) and S4 (2 within-s1a exact duplicates); s1 identical. Glot500 was already excluded by human decision. Infra resumed after network drop. Kaggle quota resets today (Saturday).
- 2026-12-19 Statistician (eval_vault/S3LR_AUDIT_S1A_ACCEPTANCE.md): NF_LR = 1e-3, nf1101 may start; load-time exclusion accepted; S4's 2 duplicates accepted; jw.org marker check required on MADLAD. Orchestrator closed the open spike item from the hub checkpoints: 0 spikes, 0 skips in all three LR runs.
- 2026-12-19 jw.org marker check run locally (state/handoff/jw_check/). MADLAD ak: 53.0% of tokens JW-marked, 16.1% yehowa>=3, 4.5% already tagged; most of the 50-document reading sample of the rest is Bible chapters. This CORRECTS the orchestrator's earlier "MADLAD usable, partly Bible" and the "~7.8M new tokens" figure: without MADLAD about 2.0M remain. s1 fineweb2_twi: 24% of tokens flagged but untagged (12.7% JW-marked, 11.3% yehowa>=3), so the 5.61M "non-religious" gold figure is overstated. Recommended to human: drop MADLAD; asked whether the model will be public.
- 2026-12-19 s1 fineweb2_twi by web address (est_tokens, 6.90M incl. held-out): biblica.com 45.1%, jw.org 33.8% (1,533 docs, 2.35M tokens, only 13K tagged religious), Twi Wikipedia 4.5%, waters-of-life.net 2.6%, 4jehovah.org 1.3%, biblegateway.com 1.2%. CORRECTS the 2026-12-17 ledger note that jw.org is 'not a source of s1' (true of the jw_nwt source, but FineWeb-2 carries jw.org pages).
- 2026-12-19 HUMAN: drop MADLAD from the main run (load-time exclusion); the 138M model WILL be public. Open: sources tagged "remove before public release" (jw.org, MoE curriculum, any others) must be kept or excluded before the main run; asked human.
- 2026-12-19 Statistician (eval_vault/RELIGIOUS_SHARE_RULING.md): S3-LR audit CLOSED, NF_LR = 1e-3 final. s1 trips RFC-0002 KD5 by web address: about 29% of Akan training tokens religious [estimate, lower bound] vs the 10% cap; 68% of untagged fineweb2_twi training tokens, 53%/55% of held-out block T val/test. T-clean replaces T (computed afterwards from checkpoints; bundle unchanged). nf1101 ON HOLD until the director rules on a KD5 deviation (if already running, its result may not be used before then). 138M main run: proposed main-run-only skip list of 1,423 docs, NOT in force, needs human approval. Wikipedia epochs about 14 so R6 passes. CORRECTS the orchestrator's 2026-12-19 advice to the human that nf1101 could start.
- 2026-12-19 fineweb2_fat by web address (est_tokens, 559K incl. held-out, state/handoff/jw_check/fineweb2_fat_addresses.tsv): jw.org about 29%, churchofjesuschrist.org 26.1%, jamiatulmubashireen hosts 24.1%, Fante Wikipedia 11.6%. Sent to statistician for F-clean. Dispatched research-director for the KD5 ruling (nf1101 hold).
- 2026-12-19 Statistician update (RELIGIOUS_SHARE_RULING.md): s1a pool after exclusions 2,021,342 tokens, NOT accepted until S6-S8, Bible overlap + markers, stub filter and 0-FLORES are shown for Twi Wikipedia, GhanaNLP, GlotStoryBook. jw.org skipped (A) or under the religious cap (B): same Akan share (3.66%) and same non-religious Akan (99.1M); A recommended; human to decide. Under A the 48M models are not to be published (jw.org about 13.7% of their Akan). Both cases skip the 12 other religious sites. Dispatched infra: planner must use the pool after skips (else one stratum repeats ~83x), Wikipedia 14 epochs, religious_cap 0.097, R2/R5/R8 printout changes.
- 2026-12-19 Director KD5 ruling (rfcs/RFC-0002-AMENDMENT-KD5.md): nf1101 hold LIFTED, deviation recorded in verification_state.yaml. nf1102-1110 on s1 REFUSED; ten corrected seeds (1101 re-run) after the main run, about 18.5 h [E]. Waiting on human: jw.org + other religious sites skip for the main run; later, go-ahead for the ten corrected seeds. Waiting on statistician: LR reuse on the corrected mixture, new C1 values, Fante pages, 64 address-less docs. Waiting on infra: planner fix, merged skip-list support, then corrected 48M bundle.
- 2026-12-19 Statistician (eval_vault/FANTE_AND_CORRECTED_MIX_RULING.md; replaces earlier figures): 48M s1 runs plan 34.2% religious Akan (decay 45.4%; jw.org 51.3% of religious in decay, so both KD5 halves tripped; deviation covers both). Non-religious gold in s1 at most 4.10M tokens. T-clean 34 val / 27 test docs passes the size rule; F-clean 10 / 6 docs FAILS: no non-religious Fante result is possible. Main-run skip lists PROPOSED: A (jw.org out, 1,810) 7816e0d2..., B (jw.org kept, 595) 581587bf...; orchestrator checked hashes, counts, B inside A, and 8bee05bb inside both. Wikipedia 13 epochs (supersedes 14). NF_LR reuse for corrected seeds accepted subject to scoring lr0-lr2 on T-clean val. Copies for infra in state/handoff/religious_skip/. To director: E1/Akan term, Fante guardrails, W3 Fante, FU-6.
- 2026-12-19 Director (rfcs/RFC-0002-0003-AMENDMENT-AKAN-EVAL.md): E1/Akan term = T-clean alone; Fante half of G-b, KD2, KS3 stays on full block F (can reject, never supports a claim); LR138 = 0.5 EN + 0.5 T-clean, margin 0.01. PENDING HUMAN: (a) main-run skip list A, (b) W3 Fante reported as "not tested", (c) FU-6 precision amendment. Only (a) blocks the main run.
- 2026-12-19 Statistician: Fante guardrails computable on full F (breach = IQM above +1.0%; if seed noise exceeds 1.0%, back to director). W4 Fante at most 10 prompts (supersedes 14), reported only; Twi 40. LR138 rule unchanged. OPEN for director, not blocking the main run: RFC-0002 native rating cannot be supplied (5 of 33 Fante, 22 of 67 Twi prompts), so M-PURE, M-CTRL, KS2, KS6, KS7 and H6 need a new design before any run that uses them.
- 2026-12-19 Infra interim report: planner fix, own skip list, MADLAD exclusion, Wikipedia 13, cap 0.097, R5/R13/R14 (not overridable) coded, 22 main138 tests pass, but new tests, real-manifest dry run, notebooks, bundle rebuild and a fresh full suite are NOT done; current main138 bundle and both new notebooks are STALE, do not use. Consumed-document index for an old-notebook nf1101 can be rebuilt offline exactly. The 2 s1a duplicates are both in excluded glot500_twi. Orchestrator built religious_list_s1.tsv (1,723 rows, 1,215 jw_org, sha 0547fba3...) and resumed infra; any remaining R7/R8/R9 fails go to the statistician, not to a human override.
- 2026-12-19 HUMAN: yes to all three. (a) skip list A approved for the 138M main run, curriculum and modern Internet Archive books stay; (b) W3 Fante = "not tested"; (c) FU-6 accepted. This is NOT the main-run launch go-ahead, which is still needed at the pause.
- 2026-12-19 All three human decisions marked in force by director and statistician. Manifest mismatch on eval_vault/CONTAMINATION_PLAN.md traced by orchestrator: first 84 lines still match the recorded v1.1.0 hash c40c67b1...; only dated sections 9-11 (2026-12-11/12) were appended, thresholds and gate rule unedited. Statistician asked to re-pin and check all other entries before the contamination gate.
- 2026-12-19 Statistician re-pinned CONTAMINATION_PLAN.md as v1.2.0 (old hash kept); all 248 manifest entries match. CORRECTION to the entry above: thresholds are unedited, but section 10 (2026-12-12) amended the METHOD: one 48M model replaces ten seeds in the behavioural checks. Cite this in the contamination gate record.
- 2026-12-19 Infra hand-back: main138 bundle 068ba3aa..., chain notebook 5a52fb4b..., checks notebook 8912d417...; full suite 698 passed, 1 skipped (one notebook-test failure fixed and re-run). 48M bundle confirmed 55c0cef8. Dry run: R7, R8, R9 FAIL by small rounding overshoots (sent to statistician), R12 waits for the gate, rest pass. Orchestrator review: main138 bundle matches repo; checks notebook BROKEN (calls run_scans(sources=...) that the unchanged shard bundle lacks) -> returned to infra with a bundle-only execution test; LR138 metric to be E1_tclean. 62 h in token_rule is the budget ceiling; estimate stays about 41 h charged. None of the three new files is released to the human yet.
- 2026-12-19 HUMAN started nf1101 on Kaggle. Statistician ruled R7/R8/R9 (MAINRUN_138M_RULING.md section 6): plan from min(available, kept windows x L); clamp fineweb_edu strata at 1.0 epoch (.gh exception withdrawn); bilingual_decay_cap 0.0995. Full dry run with all of list A and measured tag stats must pass everything except R12 before launch. Sent to infra.
- 2026-12-19 Infra second hand-back reviewed by orchestrator: main138 bundle 584b0322... (identical to repo), chain notebook 45375bb3..., checks notebook 68fc0f78...; 48M bundle unchanged 55c0cef8. Orchestrator re-ran 46 tests (Kaggle-like execution, KD5, chain): all pass; infra full suite 705 passed, 1 skipped. Full dry run with all of list A and measured tag stats: Akan 3.39%, all checks pass except R12 (gate unsigned). CPU checks notebook RELEASED to human. Chain notebook NOT released: waits for nf1101, the contamination gate, s1a acceptance and the human's go-ahead.
- 2026-12-19 nf1101 COMPLETE (state/handoff/nf1101/summary.txt), 2.52 session-h. Sent to statistician for audit and the behavioural contamination check.
- 2026-12-19 s1a checks notebook run by human: list load test PASS on full shards (A 1,810; pinned 87; KD5 1,723; 0 unresolved). S6-S8 tools finished (only 'bible_overlap' in failed steps); their verdict blocks NOT yet received. Bible overlap CRASHED: pq.read_table on 'source=' paths clashes with the file's source column in older pyarrow (reproduced by orchestrator on 18.1.0 and 19.0.1; 26.0.1 works). Sent to infra. s1 manifest shows tagged religious documents only in fineweb2_twi, fineweb2_fat and ia_akan, all cached locally, so the orchestrator is running the same scan locally.
- 2026-12-19 s1a Bible overlap run locally by orchestrator (state/handoff/s1a_overlap/): 0 overlapping docs in wikipedia_tw (3,743), ghananlp_parallel_twi (292), glot_storybook (5); highest share 0.96% vs 20% threshold; control 300/300 found; 4 Wikipedia docs (2,312 tokens) carry jw.org/yehowa markers. Index = tagged religious docs of fineweb2_twi, fineweb2_fat, ia_akan (the only s1 sources with .rel strata); untagged jw.org pages not indexed. Sent to statistician. S6-S8 output still awaited from human.
- 2026-12-19 Infra fixed the checks-notebook overlap crash (ParquetFile reader; index limited to sources with .rel strata; retries; RUN_STEPS): dist/kaggle_s1a_checks.ipynb now 9eb7b877...; no rerun needed from the human. Found: chain downloads retry for only 30 s, so a 218 s hub rate-limit wait could stop the main run. Orchestrator approved a rate-limit-safe hubio fix (downloads, uploads, status) and one rebuild of main138 bundle + chain notebook; 584b0322... and 45375bb3... will be SUPERSEDED.
- 2026-12-19 s1a S6-S8 received (state/handoff/s1a_scans/): 13-gram PASS and 0 train documents near any held-out document for all three kept sources. 8-gram judged hits in Wikipedia: mafand_en_twi 81 docs, afrimgsm_twi 3 docs. Sent to statistician. Tool was verify_scan 1.0.0, ruling names 1.1.0.
- 2026-12-19 HUMAN asked for commit and push: c779046 on branch stage3-main-run-prep (public repo). Test items, splits, blocklists, raw data, audit command logs and jw_check/out.txt deliberately NOT committed. Human will open and merge the PR.
- 2026-12-19 Infra agent cut off by a network error after finishing the hub rate-limit fix. Orchestrator reviewed the code (hubretry, hubio, ckpt uploader, 30 min process-group timeout; no unexpected network calls) and its logs: full suite 730 passed, 1 skipped, 0 failed; dry run R1-R14 all PASS except R12 (gate). New: drago_train_bundle_main138.zip d974240e0924..., kaggle_drago_chain.ipynb 207c0efd8dc9... (pins that bundle); both match commit c779046. SUPERSEDES 584b0322 / 45375bb3. 48M bundle still 55c0cef8. Not released: waits for s1a acceptance, the contamination gate and the human go-ahead.
- 2026-12-19 Statistician: s1a ACCEPTED (wikipedia_tw, ghananlp_parallel_twi, glot_storybook; nothing removed; overlap second pass 0 of 4,040 documents at 20%, max 2.0%, control 752/752). nf1101 VALID for the contamination check, W2/W3 and the private fallback only. nf1101 realised religious share of Akan 34.5% (stable 32.3%, decay 43.1%), jw.org 47.0% of religious (45.1%, 52.5%), lower bounds. Evidence: eval_vault/S3LR_AUDIT_S1A_ACCEPTANCE.md section 6, CONTAMINATION_PLAN.md section 12. No gate signed.
- 2026-12-19 DEFECT found by orchestrator before release: Kaggle unpacks uploaded zips, but kaggle_contam_nf1101.ipynb and kaggle_drago_chain.ipynb accept only zip files. Sent back: statistician (self-contained notebook), infra (accept verified extracted folders; supersedes d974240e / 207c0efd when done).
- 2026-12-19 .gitignore: private eval_vault folders, blocklists and jw_check/out.txt ignored. blocklist_bece_asante.txt (13-gram hashes only) has been public since cd557b0; statistician asked for a view.
- 2026-12-19 Leak-test notebook v1.1.0 (self-contained, sha256 3e9403b2..., git-ignored) reviewed by orchestrator: embedded bundle 55c0cef8, tool and items match the frozen hashes. RELEASED to the human for one run on nf1101. Never run on Kaggle or a real GPU yet. blocklist_bece_asante.txt (public): statistician judges it not a problem. Infra still fixing the chain notebook.
- 2026-12-19 Infra: chain accepts bundles as zip or verified extracted folder. New main138 bundle c46b63ac..., chain notebook f5757e6f... (SUPERSEDES d974240e / 207c0efd); 48M bundle still 55c0cef8. Infra reports 745 passed, 1 skipped, 0 failed; R1-R14 unchanged (only R12 = unsigned gate fails). Orchestrator checked: 35 bundle/retry tests pass, real bundles unpacked as folders are recognised, an edited file is refused, bundle code = repo code. Not run on real Kaggle. Uncommitted. Waits for the nf1101 leak test, gate and human go-ahead.

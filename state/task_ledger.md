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
- [ ] **REMINDER (human asked 2026-12-05): build the Asante BECE test.** It was PAUSED mid-run by the human. On resume, re-dispatch the evaluation-statistician with the same brief: wiseman blog 2009-2019, ~439 MCQ + 150 P2; dev/test split; scoring spec; 50-item native answer-check sheet; hashed decontam blocklist. Check eval_vault/ for partial output first. Remind the human at the next session or status check.
- [ ] Target deadline for the program (sets gpu_hours_cap from weekly quotas)
- [ ] Agent token-spend cap (or confirm agents run under a flat subscription)
- [x] Apply to Google TPU Research Cloud: YES (human 2026-12-03). [ ] Human submits form at sites.research.google/trc using docs/applications/trc_application_draft.md; [ ] on acceptance, infra re-plans compute_envelope (TPU type, quota window, GCS bucket cost)
- [ ] Teacher model for P2 maths distillation: human chooses later; licence/terms review required (BLOCKING for P2 only)
- [ ] Second native Akan rater (recommended before claim-grade Twi results)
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

## Stall / Replan History
- (none)

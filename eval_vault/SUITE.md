# Drago Stage 3 evaluation suite (v1.2.0, 2026-12-08)

Owner: evaluation-statistician. Scope: phase P1 (pretraining) and the hypotheses of RFC-0003 (H7, approved 2026-12-08) and the amended RFC-0002 (H2, H5, H6, approved 2026-12-08). **v1.2.0:** the Akan loss is built from block T (Twi and unlabelled Akan) and block F (source-labelled Fante), not from three varieties, because the data has no variety labels (`specs/heldout_loss.md` v1.2.0). Model tiers: 48M proxies at 0.4B tokens (every claim-grade result), the 89M check at 0.75B tokens (one seed), and the 139.6M v1 model at 3.0B tokens (one run, no comparative claim). Context 2,048. Token layout: `specs/document_layout.md`. The director's rulings on this suite are checked in `RULINGS_CHECK.md`. v1.0.0 mapped the claims of RFC-0001, which is withdrawn.
Nothing in this suite has been scored on any model. Every dataset id, revision, split size and licence below was checked live on 2026-12-07/08 without authentication; the URL and revision are in each `DATASHEET.md` and each `raw/<name>/FETCH_LOG.tsv`.

Conventions (as in `bece_asante/`): `<name>/SPLIT.md`, `SCORING.md`, `DATASHEET.md`; locked splits in `splits/<name>/`; blocklist in `blocklists/<name>.txt` with a handoff copy in `state/handoff/blocklist_<name>.txt`; SHA-256 of every file in `MANIFEST.json`. Dev = anything used for tuning, selection, thresholds or the noise floor. Test = Stage 6 only.

## 1. Benchmark table

| Benchmark | Language / variety | What it measures | Items (dev / test) | Metric | Source and licence | Status |
|---|---|---|---|---|---|---|
| `bece_asante` | Asante Twi | JHS-level language and culture: MCQ + short answer | 220 / 320 | option log-likelihood `acc_norm`; P2 match + native judgement | Wiseman blog; WAEC copyright, no licence | ready; keys provisional until the human's 50-item answer check |
| `blimp` | English | grammatical minimal pairs, 67 paradigms | 6,700 / 60,300 | pair accuracy, mean over paradigms | `nyu-mll/blimp` @877fba08; CC BY 4.0 | ready |
| `arc_easy` | English | grade-school science knowledge (closed-book probe) | 570 / 2,375 (+2,248 few-shot pool) | option log-likelihood `acc_norm` | `allenai/ai2_arc` ARC-Easy @210d026f; CC BY-SA 4.0 | ready |
| `gsm8k` | English | maths word problems | 500 / 1,319 (+8 exemplars) | 8-shot answer accuracy; solution loss/byte | `openai/gsm8k` main @740312ad; MIT | ready |
| `afrimgsm_twi` | Twi (variety unlabelled) | maths word problems in Twi | 50 / 200 (+8 exemplars) | 8-shot answer accuracy; question loss/byte | `masakhane/afrimgsm` twi @8e4268d2; Apache-2.0 | ready; native quality check outstanding |
| `afrimmlu_twi` | Twi (variety unlabelled) | translated MMLU, 5 subjects (knowledge monitor) | 81 / 497 (+24 exemplars) | option log-likelihood `acc_norm` | `masakhane/afrimmlu` twi @96f24761; Apache-2.0 | ready as a monitor; native quality check outstanding |
| `mafand_en_twi` | Twi + English, news | non-religious Twi loss; translation-style probe | 1,254 / 1,495 pairs | Twi loss/byte; cross-lingual gain; chrF++ (report only) | `masakhane-io/lafand-mt` @c1a42350; CC BY-NC 4.0 | ready; native quality check outstanding |
| `afrisenti_twi` | Twi tweets (informal, mixed) | informal-register loss; few-shot sentiment (report only) | 361 / 949 (+2,835 pool) | loss/byte; macro-F1 | `masakhane/afrisenti` twi @eb42667d; CC BY-NC-SA 2.0 | ready; 673 upstream cross-split duplicates removed |
| `asantetwisenti` | Asante Twi + English tweets | code-switch loss; reference rate r_cs; 50 M-CS prompts | 1,047 / 1,047 (+50 prompts) | loss/byte untagged and `<|twi-en|>`; English-word rate | Zenodo 14506733; CC BY 4.0 | ready; r_cs = 0.507 frozen |
| `reasoning_primitives` | English / symbolic (synthetic) | RFC-0003 endpoint E2: variable assignment, hop induction, addition | 1,600 / 4,000 (8 tasks) | 5-shot exact match, IQM over tasks | lab-built, seed 20261208 | ready; ruled to be E2 of RFC-0003 (2026-12-08) |
| held-out loss sets | English, maths, Akan per variety x domain | E1 and every loss endpoint and guardrail | to report | loss per UTF-8 byte | private hub | **spec only** (`specs/heldout_loss.md` v1.1.0); no carve-out report received |
| speech test transcripts (WAXAL, KasaSpeech, silver) | spoken Akan, code-switched | spoken and silver-like loss | to report | loss/byte | private hub `holdout_staging/` | **spec only** (`specs/heldout_loss.md` section 5) |
| register control (M-PURE, M-CS, M-CTRL) | Akan, 3 varieties | pure-Twi vs mixed generation | 150 Twi prompts (private) + 50 mixed (built) | English-word rate with the pipeline detector; same-prompt M-CTRL over 200 prompts | grader built; prompts from private hold-out | **partly ready** (`specs/register_control.md` v1.1.0): grader, r_cs, P-CS, band [0.254, 0.60] ready; r_ref and P-TWI need the carve-out |
| native ratings (KS2, KS7, Twi fluency) | Akan | quality and purity, blind pairwise | 100 pairs + 20 repeats | exact binomial kill rule (41 wins or fewer of 100), self-agreement | human rater | **spec only**; single rater |
| FLORES-200 / FLORES+ | aka_Latn, twi_Latn | general-domain Akan | | | `facebook/flores` @71abf77d and `openlanguagedata/flores_plus` @286d1e92, both `gated: auto`; CC BY-SA 4.0 | **gated: needs human**; not downloaded, no blocklist |
| AfriSwitch Akan | EN-Twi code-switched speech transcripts | code-switch loss | | | `intronhealth/AfriSwitch`, `gated: manual` | **gated: needs human**; not downloaded, no blocklist |
| Afri-MCQA Akan/Twi | Twi | cultural MCQ | 214 / 322 upstream | | `Atnafu/Afri-MCQA` @8b8c53df; CC BY-NC 4.0 | **rejected**: image-grounded. The schema has `image` and audio columns and the inspected rows ask about the picture ("this washing powder", "these men"). Not answerable by a text-only LM |
| AfriXNLI Twi | Twi | NLI | 450 / 600 upstream | | `masakhane/afrixnli` @e3ca06b3; Apache-2.0 | **not included**: 3-way NLI on a base LM without fine-tuning; the lab's notes record a 0.4B African-language model at 33.5 (chance) on AfriXNLI. Can be added if the director wants it |
| Nsanku | Ghanaian languages MT | | | | only `ghananlpcommunity/nsanku-tts-benchmark-audio` found on the Hub | **not found** as a text benchmark; no blocklist. RFC-0002 names it as an eval-only set to decontaminate against |
| Belebele | reading comprehension | | | | `facebook/belebele` @c8e56b6f | **not usable for Akan**: no `aka_Latn` / `twi_Latn` config in the repo |

English choices and the alternatives not chosen (ARC-Challenge, MMLU, HellaSwag, CoLA, MATH) are argued in the `DATASHEET.md` of `blimp`, `arc_easy` and `gsm8k`.

## 2. Blocklists

| Name | 13-gram hashes | sha256 (first 12) | Items without an item-level 13-gram | Also uncovered by the 8-gram scan list |
|---|---|---|---|---|
| bece_asante | 24,830 | 7df3a1d6a32e | 14 of 540 | (no scan list) |
| blimp | 1,730,717 | 6304cf86dafb | 26,954 of 67,000 | 3,081 |
| arc_easy | 124,930 | a84041fd8718 | 4 of 2,945 | 0 |
| gsm8k | 226,501 | f00b40d8c11f | 0 of 1,819 | 0 |
| afrimmlu_twi | 83,941 | cfbc7906d79e | 2 of 578 | 0 |
| afrimgsm_twi | 23,055 | 81defdbf99a2 | 0 of 250 | 0 |
| mafand_en_twi | 149,710 | 0a29ab06471e | 186 of 2,749 | 41 |
| afrisenti_twi | 43,442 | 6a0186ba1ee0 | 3,426 of 4,145 | 2,297 |
| asantetwisenti | 128,075 | cebd0d48b390 | 1,381 of 2,094 | 796 |
| reasoning_primitives | 82,000 | 20cda5e4b6fc | 0 of 5,600 | 0 |

- Scan-only lists (not training filters): 8-gram lists in `blocklists/scan_n8/`; a number-masked 13-gram list for GSM8K in `blocklists/scan_masked/gsm8k.m13.txt` (154,051 hashes).
- Built from the full item text: stems, options (lettered and unlettered), stem + answer, passages, solutions, both sides of translation pairs, English originals of translated items, as-published and canonical glyph forms, and file-order streams where a dump of the file would read as running text.
- **Items too short for a 13-gram blocklist** are mainly BLiMP sentences and tweets. What protects them: stream hashes (a dump of the dataset file is caught even when single items are short); the scan-only 8-gram lists in `blocklists/scan_n8/`, used in the contamination report and not as a training filter because 8-grams also match ordinary text; the rule that X/Twitter is not scraped; the fact that BLiMP sentences are template-generated; and, for additions in `reasoning_primitives`, the operand hold-out rule in its `SPLIT.md`, which no n-gram list can replace. Details and thresholds: `CONTAMINATION_PLAN.md`.
- **Likely present in FineWeb-Edu / FineWeb2** (the reason the lists exist): `arc_easy` (public exam questions on study sites), `gsm8k` (widely quoted; FineMath and Cosmopedia may hold GSM-style text), the English originals of `afrimmlu_twi` (MMLU test items), the English side of `mafand_en_twi` (Ghanaian news; `.gh` domains are up-weighted x2 in the recipe), `bece_asante` (typed web pages). Low prior: `blimp`, tweets, the Twi translations.
- `state/handoff/blocklist_blimp.txt` is 29 MB. All ten handoff files load with `drago_data.decontam.load_blocklist`.

## 3. Claim -> metric -> benchmark

Every claim-grade row is a 48M-tier result with 10 seeds. Loss endpoints use the held-out sets of `specs/heldout_loss.md` (spec only). "NF" = noise floor (`NOISE_FLOOR_PLAN.md`).

### RFC-0003 (H7: looped against plain at matched compute)
| Claim / criterion | Metric | Benchmark, tier | Measurable today? |
|---|---|---|---|
| E1: L-48 beats D-P-tok by >= 0.02 nats/byte, 97.5% interval | loss/byte, 0.5 EN + 0.5 A, with A = (2/3) block T + (1/3) block F, untagged | held-out test half; 48M, 10 seeds | No: carve-out not reported |
| E2: >= +2.0 points, 97.5% interval | IQM of 8 task accuracies at T = 2 | `reasoning_primitives` test; 48M | Yes |
| Floor rule | dev IQM against 11.1 points (majority level); NF_97.5(10) against 2.0 | `reasoning_primitives` dev; D-P noise-floor runs | After the noise floor |
| G-a: deficit against D-F <= 0.05 (3 seeds, point estimate, kill-only) | E1 aggregate | held-out; 48M | No |
| G-b: Akan no worse than D-P-tok by > 1%: A, block T, block F | relative loss per seed pair | held-out; 48M | No; KD6 unverified |
| G-c: loss at T = 4 <= loss at T = 3 + 0.05 | E1 aggregate at T = 3, 4 | held-out; 48M | No |
| K1: L-48 worse than D-P, interval excluding 0 | E1 aggregate | held-out; D-P = the noise-floor runs | No |
| K2: H0 holds against D-P-tok | E1, E2 | held-out; `reasoning_primitives` | E2 part only |
| K3: more than 1 of 10 looped seeds diverges | training logs | infra | not an eval-suite metric |
| K4: G-c fails, or reasoning at T = 4 below T = 2 | E1 at T; E2 at T = 2, 4 | held-out; `reasoning_primitives` | E2 part only |
| K5: block T's or block F's ratio (L-48 / D-P-tok) worse than English's by > 3% | ratio of IQM ratios (`specs/heldout_loss.md` section 4) | held-out; 48M | No |
| K6: looped speed below 0.548 of D-P | throughput | infra, S0 | not an eval-suite metric |
| K7: g140 = g89 + 0.72 x (g89 - g48) below the minimum effect | E1, E2 gains at 48M and 89M | same sets; 89M pair, seed 1101 | E2 part only; noise 2.45 x seed SD |
| P1 health check: v1 no worse than the 89M looped run | E1 aggregate, test | held-out; 139.6M | No |
| Secondary: maths-solution loss | loss/byte | `gsm8k` Metric B | Yes, conditional on the contamination checks |
| Secondary: code-switched loss | loss/byte | `asantetwisenti` dev (and test at Stage 6); `afrisenti_twi`; KasaSpeech (spec) | tweets yes |
| Secondary: Akan loss by block and by source-labelled sub-stratum (reported only) | loss/byte | held-out | No |
| Secondary: closed-book knowledge probe | `acc_norm` | `arc_easy`; `afrimmlu_twi` | Yes |
| Secondary: curve T = 1..4 | E1, E2 at each T | held-out; `reasoning_primitives` | E2 part only |
| Continuation trigger (section 13): a, b, c | M-PURE, M-CS, M-CTRL on dev prompts | register control; 139.6M | b only |
| Continuation trigger: d, e | Akan and English val loss; `blimp_acc` dev | held-out val; `blimp` dev | BLiMP only; thresholds by `specs/p1_exit_thresholds.md` |

### RFC-0002 as amended (arms C1, SV, E1 on the looped 48M model; C1 = block H-L)
| Claim / criterion | Metric | Benchmark | Measurable today? |
|---|---|---|---|
| H2 primary: E1 recipe beats C1 by >= 0.01 nats/byte, 98.75% interval | E1 aggregate (Akan non-religious) | held-out | No |
| H2 maths: >= 0.03 nats/byte, 98.75% interval | `gsm8k_solution_loss` | `gsm8k` | Yes, conditional (ruling 7; `CONTAMINATION_PLAN.md` section 5a) |
| KD1, KD2; guardrails EN, block T and block F <= +1.0% against C1 | relative loss | held-out | No |
| KD3: Akan term A rising over 60-80% of tokens | slope of A on val | held-out val; C1 runs and P1 | No |
| KD4: eval item found in a training shard | n-gram scan | all blocklists | lists ready; the scan runs where the data is |
| KD5 | loader audit | infra | not an eval-suite metric |
| KD6: block F and block T each >= 20,000 tokens and >= 20 documents in val and in test | shard report | held-out | **Unverified** until the shard report |
| Transfer check (section 0.7): same sign at 89M | sign of the decisive endpoint | held-out; 89M, one seed | No |
| H5 endpoint, KS1, KS4: SV beats C1 by >= 0.01, 95% interval | Akan term A (human-written, non-religious) | held-out | No |
| KS3 | relative loss, EN, block T, block F | held-out | No |
| KS0 | native scoring kit | infra + human | not an eval-suite metric |
| KS2, KS7 | exact binomial on 100 pairs: kill at 41 wins or fewer; KS2 also at self-agreement of 13 of 20 or fewer | native rating | human only; one rater |
| KS6 | M-PURE(SV) - M-PURE(C1) > +1.0 pp | register control | No: needs P-TWI and r_ref |
| H6, KR1 | IQM of same-prompt M-CTRL >= 0.5 x (0.507 - r_ref), 95% interval excluding 0 | register control, 200 prompts; C1 runs | No: needs P-TWI and r_ref |
| KR3' | M-PURE under `<|twi|>` above the same model's untagged rate | register control | No |
| KR2 | not tested (no NT arm) | | |
| M-CS in [0.254, 0.60] | rate on the 50 mixed prompts | `asantetwisenti` prompts | Yes, once a tagged model exists |
| M-PURE <= r_ref + 2.0 pp (P1 target) | rate on the 150 Twi prompts | register control; 139.6M | No |
| Loss under the correct / wrong tag | loss/byte per condition | held-out; `asantetwisenti`; `mafand_en_twi`; `afrisenti_twi` | public sets yes |
| Secondary: religious loss | loss/byte, content partly seen | held-out religious stratum | No; supports no claim |
| Secondary: English minimal pairs | `blimp_acc` | `blimp` | Yes |
| Secondary: AfriMGSM question loss | loss/byte | `afrimgsm_twi` | Yes; reported only, not a maths measure |
| Maths in Twi | | | **Not measurable** |
| Code-switch loss on AfriSwitch; any FLORES probe | | | **Not available** (gated) |
| H3, H4, NT arm | | | not tested (RFC-0002 section 0.6) |

### Program-brief capabilities at P1
| Capability / exit gate | Covered by | Not covered |
|---|---|---|
| CAP-EN, `p1_english_fluency` | EN held-out loss; `blimp`; `arc_easy` | reading comprehension; generation fluency |
| CAP-TW, `p1_twi_fluency_human` | Akan held-out loss (A, block T, block F); `bece_asante`; `mafand_en_twi`; `afrimmlu_twi` (monitor); register control; native rating | No measure exists for Asante or Akuapem separately; Fante only as source-labelled text |
| CAP-MATH (basic), `p1_basic_math` | `gsm8k`; addition tasks; FineMath loss | maths in Twi |
| Code-switching | `asantetwisenti`; `afrisenti_twi`; M-CS; KasaSpeech (spec) | AfriSwitch |
| CAP-KNOW, TOOL, SCRIPT, RAG, CHAT, LONG, THINK | none | P2/P3 capabilities; not in this suite |

## 4. Claims that cannot be measured with what exists today
1. **Every loss endpoint, guardrail and loss-based kill** of both RFCs: no carve-out report has been received. No run from S3-LR onward may start before it is confirmed (`specs/heldout_loss.md` section 7).
2. **KD6** for blocks T and F (shard report pending).
2a. **Any statement about Asante or Akuapem separately.** The data has no per-document variety label (`RULINGS_CHECK.md` section G).
3. **M-PURE, same-prompt M-CTRL, H6, KR3', KS6 and the P1 purity target**: need P-TWI, r_ref and tokenizer v0.
4. **KS2, KS7, Twi fluency**: one native rater.
5. **Maths in Twi**; **AfriSwitch**; **FLORES**.
6. **Quality of the Twi benchmarks**: the 50-item native checks are outstanding, so `afrimmlu_twi`, `afrimgsm_twi`, `mafand_en_twi` and the tweet sets support reporting, not claims.
7. **Token counts of long few-shot prompts** (GSM8K, AfriMGSM, MAFAND, BECE): unverified until tokenizer v0 is trained (`specs/document_layout.md` section 3).

## 5. Open decisions
See `RULINGS_CHECK.md` sections A, D and F. In short:
- Director: accept the number-masked scan in place of the embedding check, or name who runs one; rule on what happens to the data arms if looping is killed; note the K7 false-kill risk; add the exact KS2/KS7 numbers to RFC-0002.
- Human: go-ahead for the noise-floor block (fits the 20 h discovery line only above 77,600 tokens/s; evaluation time is extra); S0 measures looped models before the Stage 3 gates; whether to name a product-level bar for P1 exit; the native tasks.
- Infra: carve-out to `state/handoff/heldout_loss_spec.md` v1.1.0 and its stratum report; blocklists at shard time and the verification scan including the masked GSM8K list; the arithmetic hold-out rule of `reasoning_primitives/SPLIT.md`.

---
candidate: DATA-CAND-001
title: "Capped mix-then-anneal at equal per-source tokens (E1)"
author_role: hypothesis-panel
date: 2026-12-03
elo: 1277.90 (rank 1 of 8; 5-0 in Pass 5)
research_questions: [RQ1 (ordering at equal tokens), RQ2 (Twi up-sampling/epoch cap), RQ8 (token curve, read off checkpoints)]
fixed_architecture: RFC-0001 (495.5M looped sandwich; 40,960 byte-level BPE; 4K context; WSD 80/20). Not changed here.
shared_spec: rfcs/candidates/data_tournament_summary.md sections 0-2 (human decisions, conventions, Akan pool, processing, decontamination, provenance/licence record)
tags: "[L: key] = value from the cited source; [X] = extrapolation, lab estimate or planning value"
---

# DATA-CAND-001: Capped mix-then-anneal (E1)

## 1. Hypothesis
At **equal per-source token totals**, the same model and the same WSD schedule, putting more of the maths and the cleanest Akan text (the MoE SHS curriculum and the orthography-mapped IA books) into the WSD decay phase gives lower maths and Akan held-out loss than spreading every source uniformly (the shuffled control C1, DATA-CAND-002). It does this without hurting English.

**Mechanism.** High-quality data seen while the LR decays has the largest effect per token: decay-stage data gains [L: dx_hu2024minicpm]; maths in the anneal only, GSM* 28.5→52.0 at 1B with no OLMES loss [L: dm_olmo2024olmo2]; SmolLM2 final stage with 14% maths [L: dm_benallal2025smollm2]. For small target-language corpora, raising the target ratio in the final stage is loss-optimal [L: dx_akimoto2024m3]. The counter-evidence is that an ascending-quality advantage shrinks under deep decay [L: dx_luo2025lrdecay]. This is why E1 keeps C1's totals and tests placement directly instead of assuming it helps.

## 2. H0 / H1 (pre-registered)
- **H0:** E1 minus C1 is **not** ≤ -0.01 nats/byte on the primary endpoint **and not** ≤ -0.03 nats/byte on maths-probe loss.
- **H1:** At Tier B (10 seeds), E1 beats C1 on the primary endpoint by ≥0.01 nats/byte **or** on maths-probe loss by ≥0.03 nats/byte, with the 98.75% stratified bootstrap CI of the IQM difference excluding 0, **and** all guardrails hold.
- **Primary endpoint:** held-out loss in nats per UTF-8 byte, 0.5 x EN + 0.5 x Akan. Akan is the mean of Asante, Akuapem and Mfantse non-religious held-out sets, which include the 9 MoE held-out sections. This is the same definition as RFC-0001 E1.
- **Secondary:** maths-probe loss/byte (fresh lab probes in EN and Twi); religious-domain Akan loss (reported only); code-switch loss on the AsanteTwiSenti multilingual dev set; per-variety loss; English minimal-pair grammar accuracy (BLiMP-style, as in [L: de_babylm2023findings]).
- **Guardrails (all must hold):** EN loss ≤ +1.0% relative to C1; each Akan variety ≤ +1.0% relative to C1; religious-domain Akan loss is not part of any guardrail.
- **Multiplicity:** one family of 4 confirmatory tests vs C1 (E1-primary, E1-maths, E2-primary, C3-primary), so Bonferroni gives 98.75% CIs. Statistics via `rliable` IQM, owned by evaluation-statistician.
- **Thresholds** may be **raised** after Stage 3 noise calibration, never lowered, and are frozen before the first Tier B run.

**Panel prior [X]:** P(maths endpoint met) ≈ 0.55; P(primary endpoint met) ≈ 0.25; P(H1) ≈ 0.6. Predicted E1 minus C1 [X]: primary -0.005 to -0.015; maths -0.02 to -0.06; EN 0 to +0.5% relative; Akan -0.5% to -2% relative.

## 3. Baseline
**C1 (DATA-CAND-002):** identical per-source totals, uniformly shuffled across the whole run, with the same tokenizer, model, WSD, seeds and tuning budget. C1 is also RFC-0001's fixed P1 data mixture, so the Tier B C1 runs can be shared with the architecture track if seeds match.

**Minimum effect that justifies the added complexity:** 0.01 nats/byte primary or 0.03 nats/byte maths [X]. E1's added complexity is low: two sampling tables instead of one and no extra compute. So the bar is half of RFC-0001's 0.02 architecture threshold [X].

## 4. Token-share table (10.0B; per-source totals identical to C1) [X]
| Source | Stable (0-8.0B) | % of stable | Decay (8.0-10.0B) | % of decay | Total |
|---|---|---|---|---|---|
| EN FineWeb-Edu ≥3 (decay: school-readability band, Flesch 50-80 [X]) | 5.96B | 74.5% | 1.22B | 61.0% | 7.18B |
| EN FineWeb-Edu score-2 band (.gh domains x2) | 1.44B | 18.0% | 0.36B | 18.0% | 1.80B |
| **English subtotal** | 7.40B | 92.5% | 1.58B | 79.0% | 8.98B |
| FineMath-4+ | 0.25B | 3.1% | 0.20B | 10.0% | 0.45B |
| Cosmopedia maths-audience subsets | 0.05B | 0.6% | 0.05B | 2.5% | 0.10B |
| Lab arithmetic (single-digit; plain + reversed + scratchpad [L: dm_lee2023arith]) | 0.02B | 0.25% | 0.02B | 1.0% | 0.04B |
| Twi maths templates | 0 | 0% | 0.01B | 0.5% | 0.01B |
| **Maths subtotal** | 0.32B | **4.0%** | 0.28B | **14.0%** | 0.60B |
| Akan non-religious | 0.2576B | 3.22% | 0.1288B | 6.44% | 0.3864B |
| Akan religious (Bibles incl. NWT) | 0.0224B | 0.28% | 0.0112B | 0.56% | 0.0336B |
| **Akan subtotal** | 0.28B | **3.5%** | 0.14B | **7.0%** | 0.42B |
| Code | 0 | 0% | 0 | 0% | 0 |
| **Total** | 8.00B | 100% | 2.00B | 100% | 10.00B |

**Akan composition by phase (non-religious, tokens seen) [X].** Each source is capped at 16 epochs in total; E1 puts ~60% of the MoE and IA epochs into the decay.
| Akan source (unique) | Stable | Decay | Total epochs |
|---|---|---|---|
| Web/news/wiki (20M) | ~223M | ~97M | 16 |
| Parallel + speech (1.7M) | ~18M | ~9M | 16 |
| MoE SHS curriculum (1.35M) | ~8.6M | ~13.0M | 16 |
| IA books, non-scripture (1.0M) | ~6.4M | ~9.6M | 16 |

## 5. Twi up-sampling, epoch caps, variety balance and the Bible cap
- **Up-sampling:** UniMax-style, with each Akan source up-sampled to exactly its epoch cap and no further [L: dx_chung2023unimax]. The cap is 16 epochs per source and per variety (Asante, Akuapem, Mfantse) [X], inside ~16 useful epochs [L: dx_muennighoff2023dataconstrained] and the 15-20x mixture optimum [L: dx_sedova2026mixture]. The resulting Akan share is 4.2% overall (3.5% stable, 7.0% decay). It is supply-limited and well below the 0.14-0.33 optimum for a 200M-token pool [L: dx_jeha2026mix].
- **Variety balance:** natural proportions under the shared cap (no variety exceeds 16 epochs). Mfantse (~1-1.5M unique [X]) is therefore ~3-5% of Akan tokens [X]. Per-variety tokens seen are logged for every run.
- **Bible / religious cap:** religious ≤10% of Akan tokens in **each phase** (hard cap; target 8.0%: stable 0.0224/0.28, decay 0.0112/0.14); jw.org-origin (NWT) ≤50% of the religious bucket [X]; ≤8 epochs per Bible version [X] (actual ~6.8 epochs of ~5M unique). Bible-like passages found in web pools count against the cap. JW300 periodicals are not in the default (summary §2.1, H3).
- **Code-switching:** natural web code-switching only; the tweet sets are eval-only.

## 6. Maths and code
- **Maths:** 6.0% overall, 4% stable → 14% decay. School-level sources only: FineMath-4+ [L: dm_benallal2025smollm2], Cosmopedia khanacademy/openstax subsets [L: dm_card_cosmopedia], lab arithmetic and Twi templates. Excluded on contamination or quality grounds (not licence): TinyGSM (GSM8K-seeded [L: dm_liu2023tinygsm]), OpenWebMath (MATH/MMLU overlaps [L: dm_wang2023mathpile]), arXiv-heavy sets (no gain [L: dm_shao2024deepseekmath]).
- **Code:** 0% by default (not on the human's P1 list). Screen arm S12 tests 2% Stack-Edu Python+Shell [L: dm_card_stackedu], motivated by [L: dm_aryabumi2024code] (25% code best for NL reasoning at 470M) and code→tool-assisted maths [L: dm_shao2024deepseekmath]. Human decision H5.

## 7. Licence record, decontamination, orthography
As in summary §2.2-2.4: provenance tags on every document; `risk_tag` shards (`jw_tos_risk`, `moe_copyright_risk`, `ia_modern_risk`, `bsg_permission_pending`, `nc_licence`, ...) are droppable by config. 13-gram + MinHash + embedding (Akan, maths) decontamination against all eval-only sets, including FLORES, MAFAND test, Nsanku, AsanteTwiSenti/AfriSenti, the MoE held-out sections **and their teacher-manual counterparts**, and lab maths probes. Bible verse-ID decontamination across all versions. Old-orthography mapping with a native spot-check gate (5% / 15% thresholds [X]). Licence is recorded, not ranked (standing human policy).

## 8. Proxy validation plan (RQ1 / RQ2; shuffled control and ≥10 seeds at proxy scale)
Architecture: the RFC-0001 looped default at Tier A (48M, 0.75B tokens) and Tier B (89.3M, 1.2B tokens), seq 2048. Epoch-matched subsampling of the Akan pool (ratio 0.075 / 0.12) [X]. Held-out sets are fixed and never subsampled. Every arm has the same WSD shape scaled to its budget.

**Step 0, LR grids (tuning-playbook).** 3-point log-spaced peak-LR grid for each confirmatory arm (C1, E1, E2, C3, cap8, cap32) plus one dense D-P config, at Tier A with 0.25B tokens and 1 seed, re-centred if the best point is at an edge. 21 runs, ~2.2 v5e-h [X].

**Step 1, Tier A screen (2 seeds; screening only, never a claim).** 28 runs, ~8.4 v5e-h [X].
| Arm | Content | Question |
|---|---|---|
| S1 | C1 shuffled control | control |
| S2 | E1 | winner |
| S3 | E1 maths-only (Akan timing as C1) | attribution |
| S4 | E1 Akan-only (maths timing as C1) | attribution |
| S5 | E2 warm-start (DATA-CAND-003) | RQ1 |
| S6 | C3 literal staged, EN-only first 40% | RQ1 as asked |
| S7 | E3 COOLDOWN (Akan 4.75% stable → 2.0% decay) | RQ2 timing [L: dx_li2024upsample] |
| S8 / S9 | C1 with Twi cap 8 / 32 epochs (EN fills the difference) | RQ2 |
| S10 | C1 without jw.org shards (religious bucket shrinks; EN fills) | cost of dropping NWT (H2) |
| S11 | C1 with DCLM-Baseline replacing FineWeb-Edu ≥3 | English-source gap G1 [L: de_dclm2024] |
| S12 | C1 + 2% code (EN reduced) | H5 |
| D1 / D2 | C1 and E1 on the dense D-P proxy | ranking stability under the fallback chain |

**Step 2, RQ2 confirmatory (Tier A, 10 seeds).** Twi cap 8 vs 16 (=C1) vs 32. 30 runs, ~9.0 v5e-h [X]. Endpoint: Akan aggregate loss/byte, with the EN guardrail. Two contrasts, so 97.5% CIs. Caveat: smaller models tolerate more repetition [L: dx_sedova2026mixture], so a Tier A optimum is an **upper bound** on the cap for 495M. A cap above 16 is adopted only if Tier B S1-vs-cap evidence agrees.

**Step 3, RQ1 + winner confirmatory (Tier B, 10 seeds).** Arms C1 (shuffled control), E1, E2, C3: 40 runs, ~27.2 v5e-h, or ~20.4 if the C1 runs are shared with RFC-0001 Tier B [X]. The family of 4 tests in §2 uses 98.75% CIs.

**Seed/scale substitute (charter invariant 3, pre-registered).** 10 seeds at Tier B, **plus** sign agreement with the Tier A screen. A Tier A/Tier B sign disagreement → no transfer claim; default to C1 and escalate. Ranking at ~150M predicts the 1B winner ~80% of the time [L: dx_magnusson2025datadecide]. Tier B (89M) is below that scale, so an optional Tier C (191M) 2-seed check of C1 vs E1 (~9 v5e-h [X]) is recommended if the human funds it. The full P1 run itself is a single recipe and supports no comparative claim.

**Total:** 46.8 v5e-h (40.0 with sharing), or 149.9 / 128.2 on v3-8. Plan-lite (Step 3 at Tier A) is 31.6 v5e-h / 101 v3-h [X]. Every block exceeds 8 h, so each needs human approval. This exceeds the 8.5 h of de-risk allocation left after RFC-0001 (H4).

## 9. Hyperparameter classification (draft)
| Class | Hyperparameters |
|---|---|
| Scientific | Recipe timing {C1, E1, E2, C3, E3, S3, S4}; Twi epoch cap {8, 16, 32}; jw.org inclusion; English source (FineWeb-Edu vs DCLM); code share {0, 2%} |
| Nuisance (per arm) | Peak LR (3-point grid per arm). Warmup and weight decay are inherited from the RFC-0001 Tier A tuned values for the looped default; if the best LR sits at a grid edge, the grid is extended |
| Fixed | Tokenizer v0; RFC-0001 proxy architecture; WSD shape (identical decay start and length); batch; seq 2048; seeds list; held-out sets; decontamination pipeline; epoch-matched subsampling ratio; per-source totals (for the RQ1 arms) |

## 10. Kill criteria (outcomes are escalations, never caveats)
| ID | Trigger | Consequence |
|---|---|---|
| KD1 | Neither E1 endpoint meets its minimum effect with the CI excluding 0 | P1 uses C1 (DATA-CAND-002); E1 appended to failed_hypotheses (via orchestrator) |
| KD2 | Any guardrail breach (EN or any variety > +1% vs C1) | Kill E1 even if maths improves |
| KD3 | In C1 Tier B runs, Akan held-out loss rises over the last 25% of the stable phase, or RQ2 shows cap 8 better than 16 beyond the noise floor | Change the cap for **all** arms to the RQ2 winner before P1 (not a kill of E1) |
| KD4 | Any eval item found in a training shard after the decontamination report | Invalidate the affected runs; back to Stage 3 (Arc A) |
| KD5 | Loader audit: religious > 10% of Akan in any phase, or jw.org > 50% of religious | Block the run until fixed |
| KD6 | Mfantse non-religious held-out < 20K tokens [X] | Per-variety guardrail not computable; escalate (RFC-0001 Q7) |
| KD7 | Tier A and Tier B disagree in sign on the E1-C1 primary difference | No transfer claim; default to C1; escalate to research-director |

## 11. Compute
- P1 full run: unchanged from RFC-0001 (~29 TPU-h v5e-8 / ~94 v3-8 [X]). The recipe changes sampling only.
- Data pipeline: CPU sessions for filtering, dedup and n-gram decontamination; embedding decontamination on the small corpora (Akan ~30M tokens, maths 0.6B) ~3 T4-h [X].
- Proxy campaign: §8.

## 12. Citations (keys in literature/raw_refs.data_*.bib; provisional until verified)
dx_hu2024minicpm, dm_olmo2024olmo2, dm_benallal2025smollm2, dx_akimoto2024m3, dx_luo2025lrdecay, dx_chung2023unimax, dx_muennighoff2023dataconstrained, dx_sedova2026mixture, dx_jeha2026mix, dx_li2024upsample, dx_magnusson2025datadecide, dm_lee2023arith, dm_liu2023tinygsm, dm_wang2023mathpile, dm_shao2024deepseekmath, dm_card_cosmopedia, dm_card_stackedu, dm_aryabumi2024code, de_dclm2024, de_babylm2023findings, plus the shared-spec keys in data_tournament_summary.md §2.

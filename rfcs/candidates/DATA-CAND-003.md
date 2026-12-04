---
candidate: DATA-CAND-003
title: "Developmental English warm-start, then capped mix-then-anneal (E2); carries the literal staged RQ1 arm (C3)"
author_role: hypothesis-panel
date: 2026-12-03
elo: 1218.41 (rank 3 of 8); literal staged C3 = 1156.43 (rank 7, kept as a confirmatory arm because RQ1 must be tested as asked)
research_questions: [RQ1 (primary)]
fixed_architecture: RFC-0001 (unchanged)
shared_spec: rfcs/candidates/data_tournament_summary.md sections 0-2
tags: "[L: key] = value from the cited source; [X] = extrapolation, lab estimate or planning value"
---

# DATA-CAND-003: Developmental warm-start (E2) and literal staged arm (C3)

## 1. Hypothesis
**E2:** A short developmental phase, the first 10% of tokens (1.0B) of simple English ordered easy-to-hard by readability, followed by DATA-CAND-001's capped mix-then-anneal, beats the shuffled mixture (C1) at equal per-source tokens. The human's "language first, then skills" philosophy is applied in its least risky form: Twi enters at 10% of training, not 40%.

**C3 (literal RQ1):** English only for the first 40% (4.0B), then English + Twi + maths, then the same decay as E1 and E2.

**Evidence for.** Easy-to-hard warm-start then shuffle cut steps-to-baseline by 18-45% and gave +2.6% at the last checkpoint at 0.5B / 10B tokens [L: dx_zhang2025curriculum], using Flesch / MTLD difficulty signals [L: dx_zhang2025curriculum]. Simplified text first was best at 124M [L: dx_roque2025beyond].
**Evidence against.** That gain was at constant LR and shrinks under decay [L: dx_luo2025lrdecay]. Curricula were mostly null in BabyLM [L: de_babylm2023findings, dx_warstadt2025babylm]. Global developmental ordering had no effect [L: de_feng2024cds]. Bilingual staged lost to mixed in 15/15 configs [L: dx_hwang2026exposure]. Staging gave no final benefit at 1.1-3B [L: dx_foroutan2025revisiting]. L1→L2 sequencing causes forgetting [L: dx_gogoulou2024shift, dx_shen2024bambino].

## 2. H0 / H1 (part of the 4-test family in DATA-CAND-001 §2; 98.75% CIs)
- **H0 (RQ1):** E2 minus C1 > -0.01 nats/byte on the primary endpoint (0.5 EN + 0.5 Akan loss/byte), and likewise C3 minus C1.
- **H1 (RQ1):** E2 (or C3) beats C1 by ≥0.01 nats/byte, CI excluding 0, with guardrails EN and each variety ≤ +1% relative.
- **Attribution (secondary, reported):** E2 minus E1 isolates the warm-start; E2 minus C3 isolates "Twi at 10% vs 40%".
- **Minimum effect** 0.01 nats/byte [X]. A staged recipe adds a third sampling table and a pre-sorted English shard: low complexity, so the same bar as E1.
- **Panel prior [X]:** P(E2 meets H1) ≈ 0.15; P(C3 meets H1) ≈ 0.07; P(C3 breaks an Akan guardrail) ≈ 0.35.
- **Anti-narrowing rule:** if staged loses, RQ1 is answered "no" at this scale. Reframing it as "helps only for Fante" or "only early in training" after seeing data is prohibited.

## 3. Token-share tables (10.0B; per-source totals identical to C1) [X]
**E2**
| Source | Warm-start W (0-1.0B) | Stable (1.0-8.0B) | % of stable | Decay (8.0-10.0B) | % of decay | Total |
|---|---|---|---|---|---|---|
| EN FineWeb-Edu ≥3 | 1.00B (Flesch ≥70 [X], ascending MTLD) | 4.96B | 70.9% | 1.22B | 61.0% | 7.18B |
| EN score-2 band | 0 | 1.44B | 20.6% | 0.36B | 18.0% | 1.80B |
| Maths (FineMath / Cosmopedia / arithmetic / Twi templates) | 0 | 0.32B | 4.57% | 0.28B | 14.0% | 0.60B |
| Akan non-religious | 0 | 0.2576B | 3.68% | 0.1288B | 6.44% | 0.3864B |
| Akan religious | 0 | 0.0224B | 0.32% | 0.0112B | 0.56% | 0.0336B |
| Code | 0 | 0 | 0 | 0 | 0 | 0 |
| **Total** | 1.00B | 7.00B | 100% | 2.00B | 100% | 10.00B |

The warm-start documents are drawn from the FineWeb-Edu ≥3 pool and removed from the later pool, so English totals match C1. The maths and Akan sub-composition is as in DATA-CAND-001 §4.

**C3 (literal staged)**
| Source | Phase A (0-4.0B) | Phase B (4.0-8.0B) | % of B | Decay (8.0-10.0B) | Total |
|---|---|---|---|---|---|
| EN FineWeb-Edu ≥3 | 3.20B | 2.76B | 69.0% | 1.22B | 7.18B |
| EN score-2 band | 0.80B | 0.64B | 16.0% | 0.36B | 1.80B |
| Maths | 0 | 0.32B | 8.0% | 0.28B | 0.60B |
| Akan non-religious | 0 | 0.2576B | 6.44% | 0.1288B | 0.3864B |
| Akan religious | 0 | 0.0224B | 0.56% | 0.0112B | 0.0336B |
| **Total** | 4.00B | 4.00B | 100% | 2.00B | 10.00B |

Phase A is shuffled English (not readability-ordered), so C3 tests language order alone.

## 4. Twi up-sampling, epochs, Bible cap, maths, code
Identical totals and caps to C1/E1: 16 epochs per Akan source and variety; religious ≤10% of Akan in every phase in which Akan appears (target 8%); jw.org ≤50% of religious; ≤8 epochs per Bible version; maths 6% total (E2 4.57% stable → 14% decay; C3 8% in phase B → 14% decay); code 0%. Because Akan is compressed into 90% (E2) or 60% (C3) of training, the **per-step** Akan density is higher (C3 phase B 7.0%), but epoch totals are unchanged.

## 5. Licence record, decontamination, orthography
As in summary §2.2-2.4. The readability-sorted warm-start shard is produced after decontamination.

## 6. Proxy validation plan
Both arms run in the DATA-CAND-001 §8 campaign: Tier A screen S5 (E2) and S6 (C3), 2 seeds each; then Tier B confirmatory with 10 seeds each, against C1 (shuffled control) and E1, with 98.75% CIs. Cost share: Tier A ~1.2 v5e-h and Tier B ~13.6 v5e-h for the two arms [X]. An LR grid per arm is included in Step 0. The phase boundaries (1.0B / 4.0B) scale with each proxy's budget (10% / 40%). **Forgetting diagnostic (reported):** English held-out loss at the end of phase A vs the end of training, and Akan loss trajectory after introduction [L: dx_gogoulou2024shift].

## 7. Hyperparameter classification
Scientific: curriculum order (C1 / E1 / E2 / C3). Nuisance: peak LR per arm. Fixed: per-source totals, WSD shape (the decay is identical across arms, so staging is not confused with LR decay [L: dx_luo2025lrdecay]), the rest as in DATA-CAND-001 §9. The optimiser state is continuous across phases (no LR re-warm), unlike [L: dx_akimoto2024m3].

## 8. Kill criteria
| ID | Trigger | Consequence |
|---|---|---|
| KE1 | E2 and C3 both fail H1 vs C1 | RQ1 answered "no" at proxy scale; both appended to failed_hypotheses with a negative-result memo (via orchestrator); P1 uses E1 or C1 |
| KE2 | C3 (or E2) breaks an Akan guardrail (> +1% on any variety) | Kill that arm; report as evidence that late Twi introduction hurts |
| KE3 | Tier A / Tier B sign disagreement | No transfer claim; escalate |
| KE4-KE6 | Contamination, religious-cap audit, Mfantse held-out size | As KD4-KD6 in DATA-CAND-001 |

## 9. Compute
P1 is unchanged (~29 TPU-h v5e-8 [X]). Pipeline extra: sorting ~1B English tokens by Flesch/MTLD is CPU only [X].

## 10. Citations
dx_zhang2025curriculum, dx_roque2025beyond, dx_luo2025lrdecay, de_babylm2023findings, dx_warstadt2025babylm, de_feng2024cds, dx_hwang2026exposure, dx_foroutan2025revisiting, dx_gogoulou2024shift, dx_shen2024bambino, dx_akimoto2024m3, plus the shared-spec keys in data_tournament_summary.md §2.

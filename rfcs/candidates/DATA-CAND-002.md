---
candidate: DATA-CAND-002
title: "Shuffled UniMax-capped static mixture (C1): runner-up, default P1 recipe and mandatory shuffled control"
author_role: hypothesis-panel
date: 2026-12-03
elo: 1244.99 (rank 2 of 8)
research_questions: [RQ2 (primary: Twi epoch cap), RQ1 (control side), RQ8 (token curve from checkpoints)]
fixed_architecture: RFC-0001 (unchanged)
shared_spec: rfcs/candidates/data_tournament_summary.md sections 0-2
tags: "[L: key] = value from the cited source; [X] = extrapolation, lab estimate or planning value"
---

# DATA-CAND-002: Shuffled capped mixture (C1)

## 1. Hypothesis
A single static, uniformly shuffled mixture, with every Akan source up-sampled to a 16-epoch cap (Akan 4.2%, maths 6%, English 89.8%, code 0%), is the best P1 recipe at 495M / 10B tokens. Neither a cap of 8 nor one of 32 improves the Akan aggregate loss by ≥0.01 nats/byte without breaking the English guardrail. No timing variant (DATA-CAND-001, DATA-CAND-003, the literal staged arm) beats it at equal per-source tokens.

**Evidence.** Mixed beat staged in 15/15 bilingual configs at 110M [L: dx_hwang2026exposure]. Staged introduction left final loss unchanged at 1.1-3B [L: dx_foroutan2025revisiting]. Mixing with abundant English tolerates 15-20x repetition of a small target corpus [L: dx_sedova2026mixture]. Bilingual mixing beat HP search by 5.7-12.9% on the target language's loss [L: dx_jeha2026mix]. An English share well above 40% does not degrade non-English loss at ≥1.1B [L: dx_foroutan2025revisiting]. K=2 languages is the benign case for the curse of multilinguality [L: dx_chang2023curse, dx_longpre2025atlas].

## 2. Role and H0 / H1
- **As the control** it is the comparator for every RQ1 arm (DATA-CAND-001 §2 family, 98.75% CIs). If no arm meets its threshold, **C1 is the P1 recipe**.
- **Own question (RQ2).** H0: cap 16 is within 0.01 nats/byte of the better of caps 8 and 32 on the Akan aggregate (or the better cap breaks the EN guardrail). H1: cap 8 or cap 32 beats cap 16 by ≥0.01 nats/byte on the Akan aggregate loss, 97.5% CI excluding 0, with EN ≤ +1% relative.
- **Minimum effect to change the cap:** 0.01 nats/byte on the Akan aggregate [X].
- **Panel prior [X]:** P(16 is kept) ≈ 0.6; P(32 wins at Tier A) ≈ 0.3, which would be an upper bound for 495M because smaller models overfit later [L: dx_sedova2026mixture]; P(8 wins) ≈ 0.1.

## 3. Token-share table (identical in stable 0-8B and decay 8-10B) [X]
| Source | Total | Share (every phase) |
|---|---|---|
| EN FineWeb-Edu score ≥3 | 7.18B | 71.8% |
| EN FineWeb-Edu score-2 band (.gh domains x2) | 1.80B | 18.0% |
| FineMath-4+ | 0.45B | 4.5% |
| Cosmopedia maths-audience subsets | 0.10B | 1.0% |
| Lab arithmetic | 0.04B | 0.4% |
| Twi maths templates | 0.01B | 0.1% |
| Akan non-religious (24M unique x ~16 epochs) | 0.386B | 3.86% |
| Akan religious (Bibles incl. NWT) | 0.034B | 0.34% |
| Code | 0 | 0% |
| **Total** | **10.00B** | Akan 4.2% / maths 6.0% / EN 89.8% |

Stable = 8.0B of the same mix and decay = 2.0B of the same mix. Only the LR changes (RFC-0001 WSD).

## 4. Twi up-sampling, epochs, varieties, Bible cap
- Each Akan source and variety is up-sampled to 16 epochs, never beyond [L: dx_chung2023unimax; X for the value 16]. The arms tested are 8 epochs (Akan ≈2.1% [X]) and 32 epochs (≈8.3% [X]); EN absorbs the difference.
- Varieties keep natural proportions under the shared cap; Mfantse is ~3-5% of Akan [X]; per-variety tokens are logged.
- Religious ≤10% of Akan tokens (target 8%); jw.org NWT ≤50% of religious; ≤8 epochs per version [X]; Bible-like web text counts against the cap. JW300 periodicals are not in the default (H3).

## 5. Maths and code
Maths 6.0% throughout (school-level: FineMath-4+, Cosmopedia khanacademy/openstax, lab arithmetic, Twi templates), close to SmolLM2's mid-run maths shares of 5-10% [L: dm_benallal2025smollm2]. Code 0% by default (screen arm S12 at 2%; human question H5).

## 6. Licence record, decontamination, orthography
Identical to summary §2.2-2.4 (provenance tags, droppable `*_risk` shards, 13-gram + MinHash + embedding decontamination, Bible verse-ID decontamination, MoE held-out sections and their teacher-manual counterparts removed, orthography map with native spot-check). Licence is recorded, not ranked.

## 7. Proxy validation plan
C1 is arm S1 in the Tier A screen, the cap-16 arm in the RQ2 confirmatory set (Tier A, 10 seeds, with caps 8 and 32) and the control in the RQ1 Tier B confirmatory set (10 seeds). The full plan and costs are in DATA-CAND-001 §8. C1's own share of the campaign: Tier A 2 + 10 seeds (~3.6 v5e-h) and Tier B 10 seeds (~6.8 v5e-h, or 0 extra if shared with the RFC-0001 Tier B looped default) [X]. **RQ8:** evaluate the Tier B C1 runs and the full P1 run at every 10% of tokens to produce the token-vs-loss curve per language, at no extra compute.

## 8. Hyperparameter classification
Scientific: Twi epoch cap. Nuisance: peak LR (3-point grid per cap arm). Fixed: as in DATA-CAND-001 §9.

## 9. Kill criteria
| ID | Trigger | Consequence |
|---|---|---|
| KC1 | Any RQ1 arm (E1, E2, C3) meets its threshold vs C1 | C1 is not the P1 recipe; it remains the reported control |
| KC2 | Cap 8 or 32 meets the RQ2 threshold (32 confirmed at Tier B, see DATA-CAND-001 §8) | Change the cap in every recipe |
| KC3 | Akan held-out loss rises over the last 25% of the stable phase at Tier B | Repetition overfit; adopt cap 8 and escalate (repetition under WSD is untested [gap_matrix.data_mixing gap 3]) |
| KC4 / KC5 / KC6 | Contamination, religious-cap audit, Mfantse held-out size | As KD4-KD6 in DATA-CAND-001 |

## 10. Compute
P1 ~29 TPU-h v5e-8 / ~94 v3-8 (RFC-0001) [X]; data pipeline as in DATA-CAND-001 §11.

## 11. Citations
dx_hwang2026exposure, dx_foroutan2025revisiting, dx_sedova2026mixture, dx_jeha2026mix, dx_chung2023unimax, dx_chang2023curse, dx_longpre2025atlas, dm_benallal2025smollm2, plus the shared-spec keys in data_tournament_summary.md §2.

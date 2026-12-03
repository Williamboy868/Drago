# Gap matrix: data_math (maths + code content of P1), 2026-12-03

Program context: ~500M looped LM, ~10B total tokens, persona "Ghanaian high-school student", knowledge-light, P2 teaches scripting/college maths. All evidence below is from >=470M models and mostly >=100B tokens unless stated; nothing found at 10B tokens total.

## Corpus comparison
| Corpus | Tokens | Licence | Level | Notes / risk | Key |
|---|---|---|---|---|---|
| FineMath-4+ / 3+ | 9.6B / 34B | ODC-By 1.0 (+CC ToU) | HS to early undergrad, step-by-step | decontaminated 13-gram vs GSM8K/MATH/MMLU/ARC; English | dm_benallal2025smollm2, dm_card_finemath |
| OpenWebMath | 14.7B | ODC-By 1.0 (+CC ToU) | mixed, advanced-leaning, forum Q&A | 195 MATH + 65 MMLU-STEM exact matches (MathPile paper); no own contamination analysis | dm_paster2023owm, dm_wang2023mathpile |
| InfiMM-WebMath | 40B (3+ 20.5B, 4+ 8.5B) | ODC-By 1.0 | academic-leaning | EN+ZH, multimodal origin; 4+ plateaus after ~10 epochs | dm_han2024infimm, dm_card_infimm |
| MegaMath (Web-Pro 15.1B) | 371.6B total | ODC-By | not labelled | LLM-rewritten Web-Pro best at 1B; 13-gram decontam | dm_zhou2025megamath, dm_card_megamath |
| Nemotron-CC-Math 4+ / 3+ | 52B / 133B | NVIDIA Open Data Licence, gated, Phi-4 caveat | mostly forum/Q&A | no sub-1B ablations | dm_karimimahabadi2025nemotroncc, dm_card_nemotronccmath |
| MathPile | 9.5B | CC BY-NC-SA 4.0 | 88% arXiv; textbooks 0.19B (K-12 38, college 369) | non-commercial; arXiv subset hurt in tests | dm_wang2023mathpile, dm_card_mathpile |
| Proof-Pile-2 / AlgebraicStack | 55B (code 11B, OWM 15B, arXiv 29B) | mixed (component licences) | advanced / formal | 7% of MATH test problems have 30-gram hits | dm_azerbayev2023llemma |
| AutoMathText | ~200GB | CC-BY-SA-4.0 | web/arXiv/code scored by Qwen-72B | contains Python and Jupyter subsets | dm_zhang2024automathtext, dm_card_automathtext |
| Cosmopedia v1 | >25B | Apache-2.0 | audience-targeted incl. khanacademy, openstax, auto_math_text subsets | Mixtral-generated; SmolLM2 uses v2 at 4% in decay | dm_card_cosmopedia |
| TinyGSM | 12.3M problems (~1.8B tok) | not stated; GPT-3.5 generated | grade-school word problems, Python solutions | GSM8K-seeded: contamination/inflation risk | dm_liu2023tinygsm |
| Stack-Edu | 125B (Python 21.8B, Shell 3.13B) | no explicit licence; per-file via Stack v2 | educational code | SWH download needed | dm_benallal2025smollm2, dm_card_stackedu |
| The Stack v2 / StarCoderData | 900B / ~250B tokens | "other", per-file permissive/no_license, gated, opt-outs | raw GitHub (Python 233GB, Shell 19.8GB) | licence audit needed | dm_lozhkov2024starcoder2, dm_card_stackv2, dm_card_starcoderdata |
| SwallowCode / SwallowMath | 16.1B / 2.3B | Llama 3.3 Community Licence | rewritten Python / FineMath-4+ | licence encumbered | dm_fujii2025rewriting |

## Gap matrix (design dimension x evidence)
| Dimension | Evidence strength | What the literature says | Open question | Keys |
|---|---|---|---|---|
| Maths corpus choice for school-level content | Moderate | FineMath explicitly targets HS/early-undergrad; OWM/InfiMM/MathPile skew advanced; arXiv-heavy subsets give no gain or hurt | No corpus is tagged grade-school vs college; Ghana/WAEC-style curriculum content absent | dm_benallal2025smollm2, dm_shao2024deepseekmath, dm_wang2023mathpile |
| Maths share in a general mix | Weak at small scale | SmolLM2 stages: 0% -> 5% -> ~10% -> 14% (1.7B, 11T); 135M/360M include math from start (share unreported); OLMo 2 adds math only in anneal | No study varies math share vs EN language quality at 10B tokens / 500M | dm_benallal2025smollm2, dm_olmo2024olmo2 |
| Code in pretraining at small scale | Moderate | 470M: 25% code best for NL reasoning (+3.4%), >=75% code hurts knowledge (-31%); code->tool-assisted maths helps 1.3B (GSM8K+Python 17.4 vs 11.4) | Share at 10B total tokens; Python-only vs +shell; interplay with Twi share | dm_aryabumi2024code, dm_shao2024deepseekmath, dm_ma2023codestage |
| Annealing / mid-training | Moderate (scale >= 1B) | OLMo 2 1B: single 50B-token anneal; math mix lifts GSM* 28.5->52.0 without lowering OLMES; SmolLM2 stage 4 14% math + 24% Stack-Edu; code in cooldown +3.6% NL reasoning | Fraction of budget to reserve for decay at 10B tokens; whether very-high math share in decay hurts fluent Twi | dm_olmo2024olmo2, dm_benallal2025smollm2, dm_wang2025octothinker, dm_aryabumi2024code |
| Synthetic arithmetic / curricula | Weak-moderate | Plain format plateaus ~85% addition; reversed/scratchpad reach ~100% with 1-4k samples; models do not length-generalise; TinyGSM gives 63-66% GSM8K at 125-350M after fine-tuning | Behaviour with BPE single-digit tokens and looped depth; fraction of P1 vs P2 | dm_lee2023arith, dm_liu2023tinygsm |
| Contamination of maths evals | Moderate | OWM exact overlaps with MATH/MMLU-STEM; Llemma 7% MATH problems with 30-gram hits; GSM1k gaps up to ~13 pts, Phi/Mistral worst; TinyGSM GSM8K-seeded | Need fresh held-out maths probes for Drago (Twi/EN, GSM1k-like); benchmark-style synthetic data in P1 forbidden or flagged | dm_zhang2024gsm1k, dm_xu2024leakage, dm_azerbayev2023llemma, dm_wang2023mathpile |
| Licensing | Documented | ODC-By sets are clean; MathPile NC; Nemotron gated; Stack/Stack-Edu per-file; Swallow Llama-licence | Whether a private-then-public release permits ODC-By/CC-BY-SA mix | cards |
| Twi / non-English maths | None | Every maths corpus found is English (OWM English only, FineMath English) | Twi number words and word problems must be created or translated | (gap, no source) |

## Top gaps
1. No evidence for math/code share at ~10B tokens / ~500M; must be settled by proxy-scale ablation in Stage 4.
2. No school-level-tagged corpus; need a filter on FineMath-4+/Cosmopedia (khanacademy, openstax).
3. No Twi maths data at all.
4. Interaction of digit tokenization, looped depth and arithmetic format untested.
5. Math-share effect on English language quality never isolated in a published ablation.

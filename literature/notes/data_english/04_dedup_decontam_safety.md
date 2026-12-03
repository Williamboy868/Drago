# Deduplication, decontamination, PII, toxicity (retrieved 2026-12-03)

## Dedup
- Lee et al. (de_lee2021dedup, abstract): near-duplicates and repeated substrings in LM datasets; dedup cuts verbatim memorised output ~10x and same/better accuracy with fewer steps.
- FineWeb (Sec 3.4): MinHash 5-gram 112 hashes (14x8); per-snapshot dedup beats global dedup (global removes data of higher relative quality from old dumps).
- RefinedWeb: MinHash 9,000 hashes + exact suffix-array 50-token spans; DCLM: Bloom filter, within 0.2 Core of MinHash at 7B-2x, scales past 10TB; Dolma: URL/doc/paragraph Bloom dedup (53.2% docs removed by URL dedup).
- SemDeDup (de_semdedup2023, abstract): embedding-cluster dedup; ~15% efficiency on C4 text; mainly shown on LAION.
- Muennighoff (App O, via Sec 7 summary): dedup did not improve downstream on already-clean C4; larger effect on noisy data.
- Practical: Drago uses an already-deduplicated derivative (FineWeb/DCLM), so only cross-source dedup (web vs Cosmopedia vs Gutenberg/Simple Wikipedia/CHILDES) and train/eval overlap checks are needed; compute is small (a few billion tokens).

## Decontamination
- Dolma: Bloom-filter mixer with benchmark text; Cosmopedia: 10-gram + SequenceMatcher >0.5 against 8 benchmarks. Nemotron-CC: NOT decontaminated.
- Singh et al. ConTAM (de_contam2024, abstract): n-gram metrics sensitive to n; larger n and ignoring rare matches give false negatives; longest contaminated substring a better signal. Yang et al. (de_yang2023rephrased): n-gram decontam misses rephrased/translated tests; 8-18% of HumanEval in some corpora. Bordt (de_bordt2024): up to 1.6B params, 40B tokens, up to 144 repeats; contamination overfits at Chinchilla scale, forgotten beyond ~5x Chinchilla tokens.
- Implication: Drago at ~10B tokens for 500M is ~1x Chinchilla (20 tok/param) -> inside the regime where small contamination DOES inflate scores. Decontaminate English corpora against the eval_vault benchmark list before use (Stage 3 gate stage_3_contamination_clear), using n-gram (13-gram-ish) plus embedding/LLM-based check for rephrasings.

## PII / toxicity
- FineWeb: regex anonymisation (email, public IP); toxicity only via URL blocklist; datasheet says harmful docs remain. Dolma: regex email/IP/phone, mask <=5 spans per doc else drop; toxicity fastText (Jigsaw) threshold 0.4, removing 5.5-7.3% (chosen over 29-35% at low threshold).
- Longpre (de_longpre2023): toxicity filters reduce toxic generation but hurt QA; quality filter raises toxicity. C4 doc (de_c4doc2021): blocklist filtering disproportionately removes minority-related text.
- Implication: apply a light toxicity filter (Dolma-high) and regex PII on top of FineWeb; do not use the C4 badwords list (may remove Ghanaian English / African-American English text; not tested for Ghanaian English specifically).
- Gap: no retrieved study of PII/toxicity filtering effects at <=500M.

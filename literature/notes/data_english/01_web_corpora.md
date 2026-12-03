# Cleaned Common Crawl derivatives (retrieved 2026-12-03; all numbers quoted from fetched text, section refs given)

## FineWeb (de_fineweb2024, arXiv 2406.17557)
- ~15T tokens, 96 CC snapshots (Abstract, Sec 3.3). Licence ODC-By 1.0 + Common Crawl ToU (App A/B). HF card also says ODC-By; 114 dump subsets through CC-MAIN-2025-26; sample-10BT / 100BT / 350BT subsets exist (card).
- Extraction: trafilatura on WARC (not WET). Base filters: URL blocklist, fastText English >=0.65, MassiveText quality+repetition filters (~36T tokens). Dedup: MinHash, 5-grams, 112 hashes = 14 buckets x 8 (~75% similarity). Global dedup (~4T kept) gave little gain; older dumps lost up to 90% and what remained was worse; per-snapshot dedup (~20T) matched RefinedWeb (Sec 3.4). C4 filters minus terminal-punctuation (that one removed ~30% tokens) plus 3 custom heuristics (~22% tokens) (Sec 3.6).
- Ablation models: 1.71B Llama arch, GPT-2 tokenizer; filtering ablations ~28B tokens, some dedup runs 350B; >70 models (~80k H100-h). Evals: CSQA, HellaSwag, OBQA, PIQA, SIQA, WinoGrande, ARC, MMLU. Beats RefinedWeb, C4, Dolma, RedPajama, SlimPajama (exact table values not read).
- PII: regex anonymisation of emails and public IPs (Sec 3.7). Toxicity: only URL blocklist; datasheet admits many toxic docs remain (App A).
- Limitation for Drago: ablations are 1.71B / <=350B tokens; no sub-500M ablation.

## FineWeb-Edu (inside FineWeb paper Sec 4; cards)
- 1.3T tokens at threshold 3 (paper). Classifier: Llama-3-70B-Instruct annotated 460k pages 0-5; linear head on frozen Snowflake arctic-embed-m, trained on 410k; threshold 3 -> F1 82% (Sec 4). Classifier card: Apache-2.0, "targets primary and grade-school education and may underperform on higher-education content", "may overfit to academic-looking content", per-class overall accuracy 0.71, score-5 recall 0.01.
- MMLU 33->37%, ARC 46->57% vs FineWeb (Sec 4). Threshold 3 chosen as trade-off between knowledge/reasoning benchmarks and HellaSwag. (5.4T "score-2" size is reported by the GneissWeb search snippet, not read in the FineWeb text I fetched.)
- Dataset card: ODC-By.

## DCLM-Baseline (de_dclm2024, arXiv 2406.11794)
- Pool 240T tokens / 200B docs; Baseline 3.8T tokens (card: "4T token / 3B document", 7.2 TB). Card licence CC-BY-4.0, "intended for research use only", not intended for production-ready models.
- Pipeline: Resiliparse extraction, RefinedWeb heuristics, Bloom-filter dedup (MinHash alternative within 0.2 Core at 7B-2x), fastText classifier (positives OpenHermes-2.5 + r/ELI5, top 10%); this beat conventional positives (Wikipedia, OpenWebText2) by ~3.5 Core (Sec 4.4, Table 5). Stricter top-10% > top-15/20%.
- Competition scales (Table 1): 412M/8.2B tok, 1.4B/28.8B, 2.8B/55.9B, 6.9B/138B. Note 412M at 8.2B tokens is the closest published scale to Drago (500M, ~10B tokens).
- Table 8: at 0.14T tokens, DCLM-Baseline Core 44.1, MMLU 38.3 vs FineWeb-Edu 38.7 / 26.3; at 0.28T 48.9/50.8 vs 41.9/37.3. At 7B-1x RefinedWeb leads open sets (Core 36.9) vs C4/Dolma/RedPajama (Table 2).
- Human quality judgments have limited value for identifying good training data (Intro).

## RefinedWeb (de_refinedweb2023, arXiv 2306.01116)
- ~5T tokens; 600GT public extract under ODC-By 1.0 (+CC ToU). Pipeline: URL filter (4.6M-domain blocklist + word score), trafilatura on WARC, CCNet fastText LID >=0.65, MassiveWeb-style heuristics, line-wise corrections, MinHash (9,000 hashes, 5-grams) + exact suffix-array substring (>50 tokens) + URL dedup. ~90% of CC docs removed overall.
- Small-scale: 1B models @27GT: RefinedWeb 56.2% vs Pile 54.3, C4 55.7, OSCAR-21.09 55.0; 3B @60GT: 59.8 vs 58.2/59.6 (aggregate zero-shot, 18 tasks). Heuristics only, no ML quality filter.

## Dolma (de_dolma2024, arXiv 2402.00159)
- ~3T tokens (CC 2,479B of Table 1); released ODC-By, toolkit Apache-2.0. CC pipeline: CCNet fastText LID English>=0.5, Gopher rules + one C4 rule, toxicity fastText (Jigsaw) at threshold 0.4 removing 5.5-7.3%, PII regex (email, IP, phone; docs with <=5 spans masked, denser dropped), dedup URL (53.2% docs), doc, paragraph (Bloom filter). Heuristic filters improved 1.2B OLMo ablations (<=150B tokens). Decontamination: Bloom-filter mixer feature (details in App L not read).

## Nemotron-CC (de_nemotroncc2024, arXiv 2412.02595)
- 6.3T tokens (4.4T real globally deduped + 1.9T synthetic), 99 snapshots. HQ subset 1.1T (0.6T real + 0.5T synthetic). Terms: Common Crawl ToU; classifiers on HF; NOT decontaminated, rephrased text not fact-checked (Sec 6).
- Ensemble of 3 classifiers (2 Snowflake-embed regressors trained on Mistral-8x22B / Nemotron-340B labels + DCLM fastText); FineWeb-Edu excluded for licence reasons. 8B/1T-token results (Table 5): HQ MMLU 59.0 vs DCLM 53.4, FineWeb-Edu 42.9. Synthetic rephrasing of low-quality data: avg +1.5 (Table 10).
- No sub-8B experiments. Argues DCLM and FineWeb-Edu contain ~80% near-duplicates "diminishing returns after four epochs" (Sec 1, citing Muennighoff).

## C4 (de_c4t5_2019 arXiv 1910.10683; de_c4doc2021 arXiv 2104.08758; card de_doc_c4)
- en: 305 GB, 364.9M train docs; en.noblocklist 380 GB; ODC-BY + CC ToU (card). langdetect >=99% English; blocklist "badwords" filter. Dodge et al.: blocklist filtering "disproportionately removes text from and about minority individuals"; unexpected sources (patents, US military sites). Relevant to Drago because Ghanaian/African-English dialect text may be down-weighted by C4-style filters.

## GneissWeb (de_gneissweb2025, arXiv 2502.14907) abstract only
- ~10T tokens, sharded exact substring dedup + quality-filter ensemble; +2.73 pts avg over FineWeb-V1.1.0 on 11 benchmarks (+1.75 on 20). Not evaluated at <=1B in what I read. Licence not retrieved.

## Common Crawl Terms of Use (de_doc_cc_terms)
- No explicit AI-training permission or prohibition; Sec 9 indemnity covers claims from "developing, training, or deploying AI Systems"; content owners' separate terms apply; page recommends counsel for commercial use. Drago implication: any CC derivative is ODC-By/CC-BY on the compilation only; copyright of underlying pages is not cleared; keep derived-from provenance + release private until Stage 10.

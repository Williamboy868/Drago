# Educational-quality classifiers vs other filters; knowledge vs reasoning (retrieved 2026-12-03)

Evidence
- FineWeb-Edu (de_fineweb2024 Sec 4): gains concentrated on knowledge/reasoning-benchmarks (MMLU 33->37, ARC 46->57); threshold 3 chosen because higher thresholds hurt HellaSwag (the paper text I read states the trade-off, figure values not read).
- SmolLM2 (de_smollm2_2025 Sec 3.2, Table 1): at 1.7B/350B tokens FineWeb-Edu leads MMLU, ARC, OpenBookQA; DCLM leads HellaSwag and CommonsenseQA. Chosen 60/40 FineWeb-Edu/DCLM. 135M/360M recipe: DCLM filtered with the FineWeb-Edu classifier (score 0 removed, 1-2 downsampled), 2T/4T tokens. IMU-1 (de_imu1_2026 Sec 4): 430M model, 72B tokens, DCLM-edu threshold >2.75 -> >3.2 across stages plus Cosmopedia-v2; avg 0.560 (0.574 with EMA) vs SmolLM2-360M (4T tokens) 0.586.
- DCLM (Table 8): at 0.14T/0.28T tokens DCLM-Baseline beats FineWeb-Edu on Core and MMLU at 7B scale. Classifier choice matters: OH-2.5 + ELI5 positives (instruction-like, explanatory) beat Wikipedia/OWT2 positives by ~3.5 Core.
- Nemotron-CC (Appendix B, Table 9): DCLM classifier values informativeness, FineWeb-Edu scores educational level; they prefer different domains. Ensemble raises HQ share to 25%.
- Classifier card: FineWeb-Edu targets "primary and grade-school education", may over-score academic-looking text. => The classifier is a proxy for textbook-like, explanatory prose; it correlates with knowledge-dense text.
- Longpre (de_longpre2023, 1.5B, 28 models): quality filtering improves nearly all downstream tasks (+1-6% on QA) but increases toxic generation; toxicity filtering lowers toxic generation but hurts QA and toxicity identification; filter effect on a domain not predictable from text characteristics; books + diverse web best.
- Edu-QuRating (de_eduqurating2026): single educational scalar may be too coarse; multi-criteria raters; single-run comparisons only (preliminary).

Implication for Drago (language-first, knowledge-light, Ghanaian high-school persona)
- No paper tests a "knowledge-light" filter directly. All evidence favours knowledge-benchmark gains from edu filters, which is the opposite of the RQ3 goal (more knowledge makes abstention training harder). Edu-filtering still plausibly helps fluency/grammar (explanatory prose, clean sentences), but gains on HellaSwag/commonsense come from DCLM-style filtering or lower edu threshold.
- Candidate lever: use the FineWeb-Edu scorer at a LOW threshold (2) or as a "clean prose" gate, plus down-weighting of high-score academic/technical docs; this has not been evaluated anywhere in the retrieved literature -> own proxy experiment.
- Knowledge capacity (de_allenzhu2024cap abstract): ~2 bits/param => 500M params ~1B bits; a 500M model cannot store broad facts regardless; knowledge-heavy data wastes capacity (abstract only; junk-data findings not read).

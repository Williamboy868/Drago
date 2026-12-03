# Child-like, developmental, synthetic-textbook data (retrieved 2026-12-03)

## TinyStories (de_tinystories2023 arXiv 2305.07759; card de_doc_tinystories)
- GPT-3.5/GPT-4-generated short stories using ~1,500 basic words (3-4 y/o vocabulary); 3 random words + random story features per prompt for diversity. HF card: 2,141,709 rows, 7.62 GB, licence cdla-sharing-1.0; V2-GPT4 file is larger; GPT-3.5 stories lower quality.
- Models 1M-~35M params (largest mentioned ~80M), GPT-Neo-based, 1-8 layers, ctx 512; single V100 <= ~30 h. GPT-4 grading (grammar, creativity, consistency) over ~50 prompts. Grammar learned at smallest sizes; consistency/creativity need scale; depth helps context tracking, width helps factual knowledge.
- Limits: narrow domain; evaluation GPT-4-graded; cannot rule out template matching; teaches fluency, not breadth. Useful as a fluency/grammar-only seed, not as the main corpus for a 500M model.

## BabyLM (de_babylm2023findings 2504.08165; de_babylm2024findings 2412.05149; de_babylm2025findings ACL only)
- 2023 corpus (100M words Strict / 10M Strict-Small): OpenSubtitles 31%, Simple Wikipedia 15%, QED 11%, Gutenberg 10%, Wikipedia 10%, BNC dialogue 8%, CBT 6%, CHILDES 5%, children's stories 3%, Switchboard 1% (Table 1). ~56% transcribed/scripted speech, ~40% child-directed or child-appropriate.
- 2024 corpus: child-oriented 39%->70%; Wikipedia dropped except Simple Wikipedia; CHILDES 29M; 1,000 child-appropriate Gutenberg books 26M words; OpenSubtitles 20M; Simple Wikipedia 15M; BNC dialogue 8M; Switchboard 1M.
- Results: winners trained 450+ (Strict) / 2000+ (Strict-Small) epochs (2023, Sec 7.2); BLiMP within ~3% of humans for best model; Strict barely better than Strict-Small despite 10x data (Sec 7.1). Curriculum learning mostly unsuccessful (2023: modest; 2024 regression beta=-3.6, p=0.055). Training FLOPs correlated with score (beta=2.7). Top 2024 system GPT-BERT (causal+masked hybrid). Near-chance on EWoK (max 58.4%): world knowledge is not learned from 100M words.
- 2025 findings (Charpentier et al.): title/venue only, full text not read; interaction track beat baselines per snippet.
- Caveat: BabyLM tests syntax/BLiMP and GLUE, not open-ended fluent generation; mostly encoder or <=125M models.

## Child-directed speech (de_feng2024cds 2408.03617; de_bunzeck2026cds 2606.01045)
- Feng: GPT-2 small/RoBERTa-base, 29M-word corpora x 20/50 epochs. Zorro: BabyLM mix 82.9%, OpenSubtitles 81.0, TinyDialogues (synthetic CDS) 78.5, CHILDES 78.3, Wikipedia(+Simple) 78.2 (Table 1). Global developmental ordering: no effect (Table 3); local discourse order matters for CHILDES (shorter utterances). Conclusion: "child language input is not uniquely valuable"; diverse source mixture best.
- Bunzeck (abstract only): CDS-trained models produce grammatical completions earlier and assign better slot-filler probability; FineWeb-Edu-trained models better on minimal pairs; comprehension benchmarks understate CDS.
- Edman (de_edman2023simple abstract): simplifying vocabulary/complexity did not help; only shorter context size helped (+12% BLiMP avg).
- => Developmental ordering of data = weak evidence for RQ1's English-first staging; this supports testing staged vs mixed empirically, not assuming a benefit. Note RQ1 is about English-then-Twi language order, not CDS ordering; no retrieved paper tests that directly (see bilingual BabyLM hits 2406.11418, 2610.20102 left for the Twi data track).

## Synthetic textbooks
- phi-1 (de_phi1_2023, abstract only): 1.3B code model, textbook-quality web + GPT-3.5 synthetic textbooks, HumanEval 50.6%.
- Cosmopedia (blog de_doc_cosmopedia_blog; card de_doc_cosmopedia_ds): ~25B tokens, >30M files, Mixtral-8x7B-Instruct, >10k H100 hours; formats textbook/blog/stories/WikiHow; audiences young children, high school, college, researchers; 10-gram + SequenceMatcher(>0.5) decontamination against MMLU/HellaSwag/PIQA/SIQA/Winogrande/OBQA/ARC; card licence apache-2.0 (blog states none); cosmo-1b (Llama-2 arch, 1B) beats TinyLlama on ARC/OBQA/MMLU but trails phi-1.5. Diversity risk: repeated "Once upon a time" openings; dedup goal <1%. Caveat: generator Mixtral-8x7B licence (Apache-2.0 per model; not verified here) and factual errors.
- Cosmopedia v2 used at 4% in SmolLM2 final stage (~30B tokens); IMU-1 uses Cosmopedia-v2 + Pleias SYNTH.
- WRAP (de_wrap2024 arXiv 2401.16380): rewrite C4 web in 4 styles (Easy/Medium=Wikipedia-like/Hard/QA) with Mistral-7B; 1:1 real:synthetic; 128M/350M/1.3B models; 1.3B with Synthetic+C4 avg 49.4 vs 47.4 half-C4 on general tasks (Table 1); synthetic-only hurts some Pile domains; "can not impart new knowledge, only help pre-train faster" (Sec 5.2); 350M model on ~15% of C4 reportedly beats 1.3B on all C4 (Sec 1). Cost: ~25k A100-h per 85B tokens with Mistral-7B. Nemotron-CC Table 10: rephrasing low-quality data +1.5 avg.
- Pipeline cost: Drago has no GPU hours to spare for tens of billions of synthetic tokens; use existing released synthetic sets (Cosmopedia, TinyStories) and optionally a small rephrased subset.
- Licence caution: outputs of closed teacher models (TinyStories: GPT-3.5/4) are subject to provider terms; the card licence is cdla-sharing-1.0; provider-term implications not verified here -> flag for human.

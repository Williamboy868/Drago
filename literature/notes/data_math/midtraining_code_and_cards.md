# Grouped notes: mid-training, code corpora, dataset cards (retrieved 2026-12-03)

## DeepSeekMath (2402.03300, dm_shao2024deepseekmath) -- arxiv.org/html
- Corpus 120B math tokens from CC via iterative fastText (seed OWM), 4 rounds. 7B base from DeepSeek-Coder-v1.5, 500B tokens: 56% DeepSeekMath, 4% AlgebraicStack, 10% arXiv, 20% GitHub code, 10% NL (Sec 2.3).
- 1.3B ablation (Sec 5.1.1, Tables 6-7): math-only MATH 13.1; code 400B then math 150B: 15.3; general-text then math: 14.4. With Python tool use GSM8K+Python: code->math 17.4 vs math-only 11.4. Mixed single stage: best MATH+Python 13.5 but lower plain MATH 12.1.
- arXiv-only corpora (MathPile, ArXiv-RedPajama) no notable gains, sometimes decline (Sec 5.1.2, Tables 8-9; DeepSeek-Coder 7B MATH 12.5 -> 11.5 with MathPile).
- Decontam: 10-gram vs GSM8K, MATH, CMATH, AGIEval.
- Relevance: code pretraining helps tool-assisted maths (RQ12) at 1.3B.

## OLMo 2 (2501.00656, dm_olmo2024olmo2) -- first 100k of 229k chars
- Dolmino mid-training: LR linearly to 0; 1B final = single 50B-token anneal; 7B 3x50B souped; 13B 3x100B + 300B. High-quality subset 832.6B tok (DCLM-Baseline 752B, FLAN 17B, peS2o 58.6B, Wiki 3.7B, StackExchange 1.26B). Math mix 10.7B (TinyGSM-MIND 6.48B, MathCoder2 synthetic books 3.87B, TuluMath 230M, ...).
- Table 11 (50B-token runs): pretrain ckpt OLMES 69.6 / GSM* 28.5; +Math 75.7 / 52.0; +Ins 74.2 / 46.0; +Math+Ins 75.7 / 46.5. 7B GSM8K 24.1 -> 67.5 after mid-training (Table 9).
- Relevance: math injected only in last stage can move GSM8K a lot, with no loss on the general OLMES average. Scale >> Drago.

## Swallow rewriting (2505.02881, dm_fujii2025rewriting)
- SwallowCode 16.1B tok (Python from Stack v2; syntax check, Pylint, 2 LLM rewrites); SwallowMath 2.3B (rewrite of FineMath-4+). Llama-3.1-8B continual pretrain ~50B. vs Stack-Edu: HumanEval +17.0, HumanEval+ +17.7; SwallowMath GSM8K +12.4, MATH +7.6. Licence Llama 3.3 Community Licence. Python only.

## phi-1 (2306.11644, dm_gunasekar2023textbooks)
- 1.3B, ~6B filtered code tokens + <1B synthetic textbook tokens, ~50B tokens seen (~8 passes of 7B). HumanEval 50.6, MBPP 55.5. 350M ablation: unfiltered 12.19 -> filtered 17.68 -> + textbooks 20.12 HumanEval. Python only. Training data not clearly released.

## The Stack v2 / StarCoder2 (2402.19173, dm_lozhkov2024starcoder2) -- first 100k of 265k chars
- Table 1: Python 233.29 GB (v2-dedup), Shell 19.82 GB (10.68M files). Licences: permissive + unlicensed included, copyleft and commercial-restricted excluded (Sec 2.1); opt-out removal of 1,561 repos / 22,066 files. Jupyter/Kaggle notebooks included (Kaggle Apache 2.0). Decontam removes HumanEval/MBPP/APPS/GSM8K/DS1000 strings (Sec 3.3).

## AutoMathText (2402.07625, dm_zhang2024automathtext)
- 11.26M docs (>200GB) from OWM, arXiv, AlgebraicStack scored by Qwen-72B; ~750 A100-hours. Mistral-7B CPT ~2.5B tok: MATH 14.26 -> 16.14, GSM8K 44.12 -> 45.41 (Table 2); Gemma-2B MATH 10.16 -> 11.02. Dataset card CC-BY-SA-4.0; has code-python and Jupyter subsets.

## Dataset cards (licence summary)
FineMath ODC-By; OWM ODC-By; InfiMM ODC-By; MegaMath ODC-By; Cosmopedia Apache-2.0; AutoMathText CC-BY-SA-4.0; MathPile CC BY-NC-SA 4.0 (commercial variant exists); Nemotron-CC-Math NVIDIA Open Data Licence, gated, Phi-4 licence caveat; Stack-Edu no explicit licence (SWH IDs, per-file licence via Stack v2); Stack v2 / StarCoderData "other" (per-file licence, gated, SWH terms). CC-derived sets additionally bound by Common Crawl ToU.
Other-track overlap: MiniCPM (2404.06395) and Llama 3 (2407.21783) annealing notes exist in literature/notes/components/ and were not re-read here.

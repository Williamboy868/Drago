# Arithmetic curricula, synthetic GSM data, contamination (grouped note)
Retrieved 2026-12-03 via arxiv.org/html.

## Teaching Arithmetic to Small Transformers (2307.03381, key dm_lee2023arith)
- NanoGPT 10.6M (6L/6H/384d, char-level, absolute pos) up to GPT-2 124M. Formats: plain (MSD first), reversed output, simplified scratchpad, detailed scratchpad (Fig. 1).
- Plain addition plateaus ~85% at 10k samples; reverse phase transition at ~1k-4k samples; simplified scratchpad 100% at ~2k samples; detailed scratchpad 100% 3-digit at ~1k (Sec 4.2, 6.1, Fig 3/5/8).
- Fine-tuning plain models on 4-digit data forgets 1-3 digit addition (Fig 9). Models fail length generalisation to unseen digit counts. Text+arithmetic mixing studied in Sec 9 (not read: truncated).
- Relevance: output-reversal / CoT formats in the arithmetic data; check tokenizer digit splitting (RFC: single-digit splits).

## TinyGSM (2312.09241, key dm_liu2023tinygsm)
- 12.3M synthetic GSM-style problems with Python solutions, GPT-3.5-turbo generated (~1.8B tokens); seeds GSM8K train + GSM-IC. 13-gram decontam: 22 matches of 11.0M.
- Table 1 pass@1: 125M 63.1, 350M 65.9, 1.3B 68.2, 2.7B 74.3 (fine-tuned phi-1.5-family bases). Table 2: random-init 125M 53.1 vs pretrained 63.3; 350M 55.5/65.9; 1.3B 57.3/68.2. Verifier: 1.3B+1.3B 81.5%.
- LR 1e-4, batch 1024, <=20k steps. Dataset licence not stated; GPT-3.5 generation raises terms-of-use question.
- Relevance: Python-as-solution format for grade-school maths at 125M-350M (supports RQ12 and P2); but is fine-tuning stage, and pretraining helps +10 pts at all sizes.

## GSM1k (2405.00332, key dm_zhang2024gsm1k)
- 1,250 human-written problems matching GSM8k difficulty. Accuracy gaps GSM8k->GSM1k (App. D Table 1): phi-2 56.9->49.5; Phi-3-mini-4k 78.2->68.4; phi-1 32.4->27.6; Mistral-7B 38.1->35.3; Llama-2-7B 14.1->11.8. Spearman 0.32 (p=0.03) between GSM8k log-likelihood and gap (Sec 5.4).
- Phi and Mistral families overfit most; models trained with textbook/benchmark-like synthetic data show larger gaps. Release committed under MIT licence by end 2025 (unverified whether released).
- Relevance: Drago's eval must not rely on GSM8K alone; train on GSM-style synthetic data inflates it.

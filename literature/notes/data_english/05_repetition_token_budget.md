# Repetition and token budgets (retrieved 2026-12-03)

## Repetition (de_muennighoff2023, arXiv 2305.16264)
- >400 runs, 10M-9B params, up to 900B tokens, C4, GPT-2-style arch. Fit R_D* ~ 15.39, R_N* ~ 5.31 (App A). 4 epochs: 8.7B model loss +0.5% vs unique (Sec 6); downstream differences insignificant to ~4 epochs (Sec 7); meaningful gains to ~16 epochs, then diminishing extremely fast (Sec 6). Under fixed data, scale epochs faster than params (Sec 5). Code augmentation (up to 50%) ~2x effective tokens; perplexity filtering helps; dedup did not help on clean C4.
- Caveat: scale 10M-9B on C4; formula cannot represent loss going up with too many epochs. Chinchilla (de_chinchilla2022) runs were <1 epoch.
- 2026 follow-ups (abstract only): de_dcaug2026: standard AR pretraining overfits badly over many epochs, token-noise/FIM augmentation delays overfitting; de_softq2026: 72M-1.4B, masked-input regularisation worth ~1.3x unique data, SoftQ scaling law models size x data interaction when data repeats.
- SmolLM2 (de_smollm2_2025): aimed to stay under 4-5 epochs of its data; "Infi-WebMath4+ plateaued after ~80B tokens (~10 epochs)". BabyLM winners: 450-2000+ epochs over 100M/10M words (de_babylm2023findings Sec 7.2) -- a small-data regime where multi-epoch works for syntax but not for knowledge (EWoK ~chance).

## Token budgets for small models
- Chinchilla (de_chinchilla2022, Table 3 Approach 1): 400M -> 8.0B tokens; 1B -> 20.2B tokens (~20 tokens/param; ratio is my arithmetic from the table, not stated in text). Approach 3 exponents a=0.46, b=0.54. Data-quality caveat in paper.
- Over-training (de_gadre2024, abstract): 104 models 11M-6.9B, scaling laws hold into over-trained regime.
- Quality-aware law (de_subramanyam2025, abstract): data-quality parameter Q; higher quality reduces needed model size/compute; synthetic noise experiments (NMT, AR modelling) only.
- Observed ~0.4B-class data points:
  * IMU-1 (de_imu1_2026): 430M, 72B tokens (170 tok/param), 36.6h on 8xH200; avg 0.560 vs SmolLM-360M@600B 0.560 and SmolLM2-360M@4T 0.586; 70M-proxy ablation only; one mixture.
  * DCLM 412M @8.2B tokens (1x), DCLM-baseline Core ~ (Table 1 scale; per-model Core not extracted).
  * SmolLM2-135M @2T, 360M @4T (DCLM-edu filtered web + Stack-Edu + FineMath + Cosmopedia) (Sec 6).
  * TinyStories: 1M-35M params suffice for grammatical stories on a closed-domain corpus (de_tinystories2023).
  * BabyLM: ~125M models on 10-100M words reach near-human BLiMP via hundreds of epochs.
- No retrieved paper gives "tokens needed for fluent open-domain English at 500M". Evidence brackets: ~1B tokens (many epochs, narrow data) for grammar/closed-domain; ~8-10B tokens (Chinchilla) for competent open-domain; 70B+ for benchmark-competitive. For Drago (10B total planning budget shared with Twi, maths), English at ~3-5B unique tokens + epochs is plausible but UNTESTED -> needs Stage 4 proxy sweep (e.g. 60-125M models at 2/5/10 tokens-per-param ratios with fluency metric).
- Knowledge capacity (de_allenzhu2024cap, abstract): ~2 bits/param; at 500M ~1e9 bits.

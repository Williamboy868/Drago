# KasaSpeech (EN-Twi code-switched), method notes, retrieved 2026-12-04
Sources fetched: Kaggle API view (responsibleailab/ghana-english-twi-code-switched-speech-corpus), HF card ghanaopenai/Ghana_English-Twi_Code-switching_Speech, HF datasets-server /info, /statistics, /first-rows, /rows, /search.

- Kaggle: "54,855 transcribed recordings ... over 95 hours of manually transcribed speech", Apache 2.0, 4,047,593,236 bytes, version 1 "Initial release", updated 2026-08-05.
- HF (public, three mirrors: ghanaopenai, ghananlpcommunity, Kennethdot/...Speech; Kennethdot/...ASR is gated and says CC BY 4.0). Citation on card: Dotse, K. (2026).
- Splits: train 50,965 (83.94 h), validation 2,159 (6.80 h), test 1,731 (4.84 h). 71 speakers. Columns: speaker_id, age_range, gender, prompt_set, transcript, duration, split, audio, file_name, error.
- Transcript length (train): mean 59.27 chars, median 47, max 526.
- Orthography: sampled rows contain e-open, o-open and diacritic-bearing Twi; English words hyphen-suffixed in Twi style ("Check-i", "a-freeze").
- DUPLICATION (measured by datasets-server /search on train, substring matches): "Gyae dede no, I am trying to focus" 1,094 rows; "Sende me MoMo" 699; "Laptop no a-freeze" 475. First-100-rows list shows three speakers sharing the same sentences. Two 100-row windows (offset 0, offset 30,000) overlap ~12%; within-window duplicates imply an effective pool of ~750-1,600 sentences. Estimated unique text 11k-17k words versus 0.58M total words. The draft recipe figure (0.8-1M words) does not hold for unique text.
- Data hygiene: `prompt_set` has 6 malformed rows containing CSV fragments ("standard,4.05,Me' looking for it\""), suggesting a shifted row in the source CSV.
- Licence conflict: Apache-2.0 (Kaggle, HF ghanaopenai) vs CC BY 4.0 (HF Kennethdot gated). Recorded only.
- Recommendation: use train as a ~1k-sentence code-switch style set (dedupe); keep validation+test EVAL-ONLY; do not count toward volume.

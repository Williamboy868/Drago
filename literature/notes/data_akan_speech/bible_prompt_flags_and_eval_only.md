# Bible/fixed-prompt corpora and eval-only registers, retrieved 2026-12-04

## Bible-read speech (adds no text beyond Bible; flagged)
- ghananlpcommunity/ghana-speech (CC BY-NC 4.0): 1,411,467 segments, 2,246.89 h, 42 configs. Akuapem_Twi_twi 52,650 seg / 63.25 h; Asante_Twi_twi 143,383 / 200.02 h; Fante_fat 60,933 / 122.03 h. KASA-42 model card states the corpus is Bible audio (source_file encodes book/chapter/verse). Useful point: aligned machine-readable Fante Bible text, which gap_matrix.data_akan row 24 listed as unverified.
- AfriSpeech/open-bible-speech-african (CC BY-SA 4.0): Twi Akuapem 70.7 h, Twi Asante 78.6 h; Open.Bible + Faith Comes By Hearing.
- ghanaopenai/twi-trigrams-speech-text-parallel: 166,156 three-word clips, text previews scriptural; page says CC BY 4.0 in prose and CC BY-NC in the badge (conflict).
- d3vnerd/twi_dataset: first rows are Psalm 1 ("Nhyira ne onipa a ɔnnante abɔnefoɔ agyina mu"), so Bible; MIT tag.

## Fixed prompts
- FISD (Ashesi, GitHub): ~130 sentences per speaker per language, same sentences across ~200 speakers; sources: Wizard-of-Oz finance prompts, phonetically balanced sentences, common phrases. 10% "10p" archive is the evaluation split (not strict). HF mirrors (ghanaopenai twi 31,250 rows, akuapem 28,564, fante 28,593; ghananlpcommunity; michsethowusu fante gated) reuse it.
- KasaSpeech: see kasaspeech.md.
- AfriSpeech-200: speakers read prompted sentences (card calls annotation "[Needs More Information]").
- WAXAL TTS: phonetically balanced scripts.

## Eval-only register (do not train)
KasaSpeech val+test; WAXAL aka_asr val+test (speaker-disjoint); UG mirror tests; FISD 10p + mirror test splits; MGhana-ST test; AfriSwitch Akan (5.00 h, 1,345 utts, CMI 28.20, 2.89 switches/utt, YouTube/podcast, bilingual annotators with meta-review, CC BY 4.0, test-only); AfriSpeech-200 test; ghana-speech-eval (65 configs; Twi/Fante: bible_*, finance_*, lds_Asante_Twi, lds_Fante_fat, unicef_Asante_Twi 196 clips, waxal_Asante_Twi, jw_fante_fat; "Evaluation only"); meetkai/ghana-asr-eval-clips ("Evaluation only"); Kumawood val/test (held out by film); Common Voice Twi 24.0 test 21 clips.
Cross-mirror rule: because UG/WAXAL/Paywinful mirrors probably share recordings, any clip in one source's test split must be removed from every other mirror's train.

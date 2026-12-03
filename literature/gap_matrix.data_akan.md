# Gap matrix: Akan data inventory (Stage 1, data-recipe track, retrieved 2026-12-03)
Extends gap_matrix.tokenizer.md. Token figures are mostly NOT measured; "words/MB" are from dataset cards. Estimates marked EST.

## Source inventory
| # | Source | Variety | Size (as retrieved) | Domain | Orthography | Licence / terms | Access | Eval-contamination risk | Keys |
|---|---|---|---|---|---|---|---|---|---|
| 1 | MADLAD-400 `ak` | mixed Twi/Akan + Fante, unlabelled | clean 4.8K docs, 210K sent, 4.7M tok, 24.8M chars; noisy 19.5K docs 12.3M tok | web, "much but not all bible" | not checked | card conflict: CC-BY-4.0 text vs odc-by metadata; CC content terms | HF | medium: web may include jw.org/Bible/FLORES-adjacent text | da_kudugunta2023madlad, da_madlad_card |
| 2 | FineWeb2 twi_Latn | mostly Asante? (unlabelled) | 6,087 docs, 15 MB parquet | web | not checked | ODC-By; CC content | HF | medium | da_penedo2025fineweb2, da_fineweb2_api |
| 3 | FineWeb2 fat_Latn | Fante (claimed) | 349 docs, 0.55 MB parquet | web | not checked | ODC-By | HF | medium; LID-precision suspect | same |
| 4 | Glot500-c twi/aka/fat | mixed | twi 14.2k rows, aka 22.3k rows, fat n/a | aggregate of 150+ sources incl Wikipedia, Bible | mixed | packaging CC0; source licences per-source (not read) | HF | high (aggregates FLORES-era sources? not checked) | da_imani2023glot500, da_glot500_card |
| 5 | GlotSparse twi_Latn / fat_Latn | Asante / Fante | size not shown | news (akannews.com) | not checked | packaging CC0; text rights NOT owned by packager; site terms not read | HF gated | low | da_glotsparse_card |
| 6 | NLLB-mined (via Goldfish pool) | Twi mixed | Goldfish Twi pool 64.8 MB total (NLLB 77%, eBible 10%, Wikipedia 7.6%, Glot500 4.7%) | web/Bible/wiki | mixed | mixed; NLLB mined data, jw-derived possible | HF/OPUS | medium | da_goldfish_twi, da_nllb2022 |
| 7 | Wikipedia tw | Twi (variety unlabelled) | 4,749 articles, 8,878 pages (live API) | encyclopaedic, possibly template/MT | not checked | CC BY-SA | dumps | medium (FLORES sources are Wikimedia domains) | da_twi_wiki_api |
| 8 | Wikipedia ak | n/a | 0 articles (closed/merged) | - | - | - | - | - | da_twi_wiki_api |
| 9 | JW300 / jw.org derived (Twi 13.6M tok, JW 1.85M, from tokenizer track) | Akuapem (mostly) | see tokenizer matrix | religious periodicals | inconsistent diacritics | RED: site terms prohibit text-and-data mining; Masakhane denied permission and stopped | OPUS (status unverified) | high | da_cashdan2025jw300 |
| 10 | Bible (various; eBible, Bible Society) | Asante, Akuapem, Fante | ~0.66M tok Asante (tokenizer track) | religious | good | UNCLEAR: translation copyrights differ per version; eBible/BibleTTS text under CC-BY-SA claims for TTS data | various | high (Bible in MADLAD, Glot500, NLLB) | da_meyer2022bibletts |
| 11 | BibleTTS Akuapem+Asante | both | up to 86 h/lang; text = Bible | religious, read speech | good | CC-BY-SA | OpenSLR | high | da_meyer2022bibletts |
| 12 | MAFAND-MT Twi | Twi (variety unlabelled) | size not extracted | news | professional | CC-BY-NC-4.0; sources vary by news site | GitHub/HF | EVAL-ONLY (test) | da_adelani2022mafand, da_lafand_repo |
| 13 | FLORES-200 / FLORES+ aka_Latn, twi_Latn (Akuapem, Asante) | Akan, Akuapem, Asante; no Fante | 3,001 sentences/lang in dev/devtest/test | web articles translated | professional | CC BY-SA 4.0; "should not be used as training data"; gated | HF gated | EVAL; training on it = contamination | da_flores200_readme, da_floresplus_card |
| 14 | GhanaNLP parallel corpora | Twi, Fante (Coastal), +3 | 41,513 pairs total; Fante 5,001 pairs | general, translated | professional | claimed commercial-friendly; NOT verified; no dataset URL on arXiv page | unknown | check vs FLORES overlap | da_gyamfi2026ghananlp |
| 15 | Azunre En-Akuapem parallel | Akuapem | 25,421 pairs | mixed (Bible/news/etc.) | crowdsourced errors | not retrieved | arXiv/GitHub | unknown | da_azunre2021parallel |
| 16 | Alabi twi_text_c3 etc. | Twi | not retrieved | web/Bible/JW | noisy | cc-by-nc-4.0 (HF tag) | HF | JW-derived | da_alabi2019massive |
| 17 | MGhana-ST (transcript-translations) | Twi (Asante+Akuapem mixed) 7.87 h; Fante 1.99 h | Financial Inclusion Speech Dataset | fintech prompts | CC BY 4.0 | HF | ~130 recurring prompts: duplicates inside | da_acquaye2026mghanast |
| 18 | UGSpeechData (Akan) | Akan (varieties unverified) | thousands of hours, transcripts for subset | image descriptions | CC BY-NC-ND 4.0 per mirror (unverified): non-commercial, no derivatives | Mendeley/GitHub | - | da_ugspeech_mirror, da_issaka2024ghanaian |
| 19 | UGAkan-ImpairedSpeechData | Akan | 50.01 h w/ transcripts | atypical speech | CC BY 4.0 | Mendeley | low | da_wiafe2026impaired |
| 20 | Asante Twi tweets (Gyimah 2025) | Asante | "large-scale", size unknown | social media | informal, CS likely | not stated | unknown | AfriSenti-like overlap | da_issaka2024ghanaian |
| 21 | African Storybook | Akuapem 2, Asante 4, Fante 3 stories (~16 KB) | children's stories | good | CC BY 4.0 footer (per-story NC possible) | GitHub/web | low | da_asp_source, da_africanstorybook |
| 22 | archive.org public domain | old Akuapem/Asante/Fante | Christaller 1881 (2.3 MB OCR, bilingual), Rattray 1916 (0.4 MB, bilingual), Anyamesem 1855 (0.3 MB) | dictionaries, proverbs, scripture | OLD orthography + OCR noise | NOT_IN_COPYRIGHT flags (uploader); Rattray 1930 lending-restricted | archive.org | low | da_archive_* |
| 23 | Modern books (Twi basic course 1995, Kotey 1998) | - | - | - | - | in copyright | - | - | coordinator list |
| 24 | Fante Bible, JW Mfantse, Wisconsin course, SOAS Brown 1913, Bloom, Bureau of Ghana Languages | Fante etc. | - | - | - | UNVERIFIED (403/not fetched) | - | - | - |
| 25 | CulturaX, mC4, OSCAR, CC-100 | none | no Akan | - | - | - | - | - | da_culturax_card |
| 26 | HPLT 2.0 | ? | not confirmed | web | - | cc0 packaging | HF | - | da_hplt2_card |

## Estimated clean usable Akan volume (EST, to be replaced by measured counts)
Anchor: best known deduplicated pool for Twi (Goldfish) ~65 MB raw text (~10-12M words at ~5.5-6 bytes/word, EST), of which ~10% eBible and part JW-derived/NLLB. MADLAD ak clean 24.8M chars (~4M words) overlaps this pool heavily. So union of web Twi after dedup is about 5-12M words (EST); with Bible text (~0.5M words) and parallel pairs (~25K+5K pairs, ~0.5M words) it hardly changes.
| Variety | EST clean unique words, licence-safe-ish | Comment |
|---|---|---|
| Asante Twi | ~3-8M (mostly web/news/Wikipedia; unlabelled mixture) | variety labels do not exist; need classifier |
| Akuapem Twi | ~1-2M (Bible, parallel pairs; JW excluded if red) | most of the volume is JW (red) |
| Fante | <0.5M (FineWeb2 fat 0.55 MB parquet, GlotSparse fat unknown, GhanaNLP 5K pairs, 3 storybooks) | essentially no pretraining-scale data |
| Code-switched EN-Twi | ~0 public | none found |
Token conversion requires measured BPE fertility on Twi (tokenizer matrix found none): at 2-3 tokens/word (EST) the whole Akan pool is ~15-35M tokens, i.e. below 0.1B. That is far under any plausible RQ2/RQ8 target and implies up-sampling, augmentation or acquiring new data.

## Gaps
| Dimension | Evidence | Open question | Keys |
|---|---|---|---|
| Volume | strong: all sources tiny (<~65 MB union) | no measured token counts anywhere | da_goldfish_twi, da_kudugunta2023madlad |
| Fante | very weak: ~0.5 MB web + 5K translated pairs + 2 h speech | monolingual Fante at scale does not exist publicly; needs community collection | da_penedo2025fineweb2, da_gyamfi2026ghananlp |
| Dialect labels | none in any dataset | train a variety classifier; ask human to label seed set | da_issaka2024ghanaian, da_acquaye2026mghanast |
| Licence | JW300 red; MAFAND NC; UGSpeech NC-ND; FLORES eval-only; Bible versions unclear; packaging CC0 does not cover text | legal position on web-scraped Ghanaian news | da_cashdan2025jw300, da_lafand_repo |
| LID quality | FineWeb2/MADLAD note LID weakness; Kreutzer audit general | Twi/Fante LID precision not measured; re-LID with GlotLID/AfroLID | da_kreutzer2021quality, da_kargaran2023glotlid, da_adebara2022afrolid |
| Diacritics | tokenizer track weak; no data-level normalisation study | e/ɛ, o/ɔ stripped in many web texts (ASCII-ised Twi) -- prevalence unmeasured | tokenizer matrix |
| Code-switching | no corpus, no eval | evaluation: use survey metrics; construct from tweets/transcripts | da_winata2022codeswitch |
| Synthetic/MT | positive for Indic (filtered translationese, small loss); AfriqueLLM: synthetic helps, Twi only in expansion | Twi MT quality unknown, can introduce translationese + English calques; knowledge-light goal (RQ3) may favour it | da_doshi2024translationese, da_yu2026afrique |
| Contamination | FLORES+ gated, MAFAND test, MGhana-ST repeated prompts | need n-gram/embedding decontamination vs FLORES/MAFAND/Nsanku in all web pools | da_floresplus_card, da_acquaye2026mghanast |

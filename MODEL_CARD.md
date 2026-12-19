# Drago-138M (draft model card)

**Developer:** Niena Labs · **Status:** not yet trained · **Version:** 0.1 (draft, 2026-12-17)

> Draft. Items marked *TBD* are filled in after training and evaluation. Final numbers must come from
> `eval_vault/results_canonical.json` (via the statistician's export), never typed in by hand.

## Model summary
Drago is a small bilingual base language model for **English and Akan (Twi and Fante)**. It's built to run on modest
hardware such as laptops, phones and a Raspberry Pi 5. It's a pretrained base model: it continues text and has not been
tuned to follow instructions or chat.

## Architecture
| | |
|---|---|
| Type | Decoder-only transformer, plain (not looped) |
| Parameters | 138,443,264 |
| Layers / width | 17 layers, hidden size 768 |
| Attention | 6 query heads, 2 key-value heads (grouped-query), head size 128, RoPE positions |
| Feed-forward | SwiGLU, hidden size 2,048 |
| Normalisation | RMSNorm (pre-norm) |
| Vocabulary | 40,960 tokens (Drago tokenizer v0, trained on English and Akan) |
| Context length | 2,048 tokens |

Config: `configs/model/twin138_dense.yaml`.

## Training
| | |
|---|---|
| Tokens | 3.0B |
| Hardware | Kaggle 2× NVIDIA T4, fp16 mixed precision, compiled with `torch.compile` |
| Batch | 131,072 tokens per step |
| Expected compute | about 41 GPU-hours (measured speed 23,578 tokens/s) |
| Learning rate | *TBD* (short check before the main run) |

## Training data
- **English and maths:** FineWeb-Edu, FineMath, and Cosmopedia (Khan Academy, OpenStax, auto-math-text).
- **Akan, human-written (about 8.3M tokens):** Ghana Ministry of Education curriculum texts, public-domain books from
  the Internet Archive (Christaller's dictionary, Rattray's proverbs and folk tales, the New Testament), and Twi and
  Fante web text from FineWeb-2.
- **Akan, machine-transcribed speech (about 13.7M tokens):** WAXAL, KasaSpeech, Ghana podcasts, Kumawood film audio,
  and Twi health recordings. This text is filtered and kept separate from the human-written text.
- **Akan, being added now:** Twi and Akan Wikipedia, MADLAD-400, Goldfish, Glot500, GlotSparse, the Twi side of
  English–Twi sentence pairs, and free CC-licensed storybooks. Net new tokens are *TBD* after deduplication.
- **Deliberately excluded:** AI-generated Twi, MAFAND-MT training text, FLORES text, and 87 English documents that
  overlap test questions.

Akan is a small share of training (about 3–5% of tokens), with the human-written Akan repeated up to 16 times. Some
religious text is included: about 2.7M tokens are tagged, and the true share is higher, because about a third of the FineWeb-2
Twi text is untagged jw.org pages.

## Evaluation (all results TBD)
- **Twi:** AfriMMLU-Twi, AfriMGSM-Twi, AfriSenti-Twi, AsanteTwiSenti, BECE Asante Twi, and English↔Twi translation
  (MAFAND).
- **English:** ARC-Easy, GSM8K, BLiMP, and reasoning primitives.
- **Held-out Akan text:** loss on unseen Twi and Fante text, reported separately.
- **Human check:** Twi quality ratings by a native speaker.

All scores will also be reported on a clean subset that leaves out 23 test items whose rare 8-word phrases also appear
in the training data.

## Intended use
Research on low-resource Akan language modelling, and a base for later fine-tuning in Twi or English, for example
teaching aids or text tools. It's small enough to run on edge devices.

## Limitations and risks
- **Small and briefly trained:** expect frequent factual errors and weak reasoning. It will not match large models in
  either language.
- **Little Akan data:** Twi output may be ungrammatical, mix in English, or sound like Bible or classroom text. Fante is
  weaker than Twi.
- **Varieties not separated:** Asante and Akuapem Twi are measured together, so no claims are made for either one alone.
- **Held-out Twi text** doesn't cover the newly added sources (Wikipedia, storybooks), so it doesn't measure quality on
  those kinds of text.
- **Data licences:** some sources have unclear or non-commercial terms. Provenance is tagged per document so they can be
  removed before release.
- **Not safety-tuned.** Don't use it for medical, legal or educational decisions without human review.

## Licence and release
*TBD*: not yet decided whether the model will be public.

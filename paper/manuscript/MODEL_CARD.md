# Model card: Drago base model (`d138-main-a`)

Draft. By Williams Adusei, Niena Labs. Values marked `TODO(name)` are filled from `paper/metrics.tex` before release; the name in
brackets is the macro to use.

**This model is not a "working model" under the lab's own pre-registered definition.** It failed the check for broken
generations (W6), and the native-speaker fluency rating (W4) did not count. Read "Known issues" first.

## Model

- Plain dense causal language model, `twin138_dense`, TODO(MetricsTrainRunUniqueParams) parameters.
- Context TODO(SummaryDesignContextLen) tokens. Byte-level BPE tokenizer, TODO(SummaryDesignVocabSize) entries.
- Trained once (one seed) on TODO(MetricsTrainRunTokensSeenBillion) billion tokens, fp16 on free Kaggle GPUs.
- File of record: the fp32 final milestone, sha256
  `15a54e4bea0969cded0a8222267382b3d01fa0a78f2f007580567911265774ed`.
- A base model: it continues text. It is not an assistant.

## Intended use

- Research on small English and Akan language models.
- A starting point for fine-tuning.
- Text continuation experiments in English, Twi and English-Twi mix.

Not intended for: use by end users without further tuning and safety testing; factual question answering; medical,
legal, financial or other high-stakes use; translation; any use that depends on Fante support.

## Languages

| Language | Status |
|---|---|
| English | Tested (grammar benchmark and held-out loss) |
| Twi (Asante and Akuapem pooled) | Held-out loss tested. Native fluency **not shown** |
| Fante | **Not tested** |

Register tags: `<|twi|>` asks for pure Twi and `<|twi-en|>` for mixed Twi-English. The tags shift register, but
`<|twi-en|>` did **not** produce more English than `<|twi|>`, so mixing control is not shown. On mixed prompts the
model largely follows the prompt's own register.

## Known issues

1. **Repetition loops (W6 FAIL).** Under the registered decoding (temperature and nucleus sampling, no penalty), too
   many continuations broke down, mostly by looping, in both languages. TODO(MetricsWsixBroken / MetricsWsixN, limit
   MetricsWsixLimit).
2. **Native fluency not shown (W4 not counted).** The single rater rejected too many of the human-written controls,
   agreed with themselves too rarely, and rated the repeat sheet on the same day. The model's score was also below
   the pass mark. TODO(MetricsWfourYes / MetricsWfourN; controls MetricsWfourControlsYes).
3. **Akan got worse late in training.** During the final learning-rate decay, held-out Akan loss rose (Twi and
   source-labelled Fante) while English improved. The released checkpoint is the final one, as pre-registered, not the
   one with the lowest Akan loss. TODO(MetricsDiagDecayTCleanRelPct, MetricsDiagDecayFRelPct).
4. **Risk of copying text word for word.** The model fitted repeated pure-Akan training text very closely. Affected
   source classes: school curriculum text, Wikipedia, speech transcripts and web Twi. No continuation met the copy
   criterion, TODO(MetricsWsixCopied / MetricsWsixN), but that check does not exclude shorter verbatim recall, and a
   regurgitation probe is still owed.
5. **Religious-register effects.** Much Akan text on the web is religious. Listed religious sites were skipped and
   religious text was capped in training, but it remains in the data, and about half of the full Akan evaluation text
   comes from religious sites. Religious phrasing in Twi output is to be expected, and behaviour may differ between
   religious and everyday text. This has not been measured separately for generation.
6. **Contamination.** The behavioural check could not assess English. Akan benchmarks were not flagged, but the check
   only detects text read many times. Any GSM8K score must carry its membership value,
   TODO(MetricsContamBenchmarksGsmeightkMinkAuroc), just below the threshold.
7. No safety tuning: output may be false, offensive or contain personal information that filters missed.

## Recommended decoding

**Ban repeated 4-grams (no-repeat n-gram size 4), repetition penalty 1.0 (off).** This setting was **chosen after
seeing the acceptance result (post-hoc)**.

> Post-hoc, descriptive, not pre-registered. Not an acceptance result. The acceptance result is W6 FAIL (14/140) under
> T 0.7, top-p 0.9.

Decoding study: fresh prompts, temperature 0.7, top-p 0.9, 128 new tokens, one sample per prompt and arm. Broken
continuations, with exact 95% intervals:

| Repetition penalty, 4-gram ban | Twi (n=40) | English (n=100) | Pooled (n=140) |
|---|---|---|---|
| 1.0, off (reference) | 12 [0.166, 0.465] | 7 [0.029, 0.139] | 19 [0.084, 0.204] |
| **1.0, on (suggested)** | 2 [0.006, 0.169] | 1 [0.000, 0.055] | 3 [0.004, 0.061] |
| 1.1, off | 5 [0.042, 0.268] | 9 [0.042, 0.164] | 14 [0.056, 0.162] |
| 1.1, on | 3 [0.016, 0.204] | 1 [0.000, 0.055] | 4 [0.008, 0.072] |
| 1.2, off | 4 [0.028, 0.237] | 4 [0.011, 0.099] | 8 [0.025, 0.110] |
| 1.2, on | 2 [0.006, 0.169] | 1 [0.000, 0.055] | 3 [0.004, 0.061] |

Source: `eval_vault/DECODING_STUDY_D138_RESULT.md`.

Caveats:
- The Twi prompts are religious-register text, so no number here is comparable with W6.
- The ban works on tokens while part of the broken-output rule counts words, so it makes that part harder to fail by
  construction.
- No native speaker judged the output, and no copy scan was run. Banning repeats can also suppress legitimate Twi
  repetition.

## Licence

The model weights are licensed under **Apache-2.0**. The training corpus is not released, and its sources keep their own
licences.

## Data provenance (summary)

- English: FineWeb-Edu, FineMath, Cosmopedia (synthetic textbooks).
- Akan, human-written or human-transcribed: FineWeb2 Twi and Fante web text, Internet Archive books, the Ghana
  Ministry of Education SHS Akan curriculum, Twi Wikipedia, GhanaNLP, GlotStoryBook and WAXAL transcripts.
  (KasaSpeech was prepared but contributed no training tokens.)
- No machine-transcribed speech was used.
- Excluded: jw.org and other listed religious sites, Goldfish, Glot500 and MADLAD-400 Akan, MAFAND-MT training text,
  and all Twi tweet corpora (evaluation only).
- Every document is tagged with source, licence string and risk. Some sources carry copyright risk (no open licence was
  found for the curriculum; some modern books). The training corpus is not released.

## Evaluation summary

| Check | Outcome |
|---|---|
| W1: loads and runs on GPU and CPU | PASS |
| W2: English grammar and held-out loss | PASS. TODO(MetricsWtwoBlimpAccPct, MetricsWtwoEnRelPct) |
| W3: Twi held-out loss, non-religious sites | PASS against a smaller comparison model. TODO(MetricsWthreeTwiRelPct). Fante not tested |
| W4: native-speaker fluency | **NOT COUNTED** (not passed) |
| W5: register control | Reported only; mixing control not shown |
| W6: broken and copied output | **FAIL** (broken output); copy criterion not met by any continuation |

One training run; intervals are over test items, not training seeds. The one rater is the project owner. No public
model was compared on the acceptance checks.

## Downstream benchmarks (descriptive, single seed)

Run after acceptance, not pre-registered as acceptance, one training run per model, intervals over test items only.
The full table, with SmolLM2-135M and Pythia-160m on the same items, is in the technical report.

| Benchmark | This model | Chance |
|---|---|---|
| BECE Asante, Paper 1 | TODO(MetricsBenchBeceAsantePoneDragoAccNorm) | TODO(MetricsBenchBeceAsantePoneChance) |
| AfriMMLU Twi | TODO(MetricsBenchAfrimmluTwiDragoAccNorm) | TODO(MetricsBenchAfrimmluTwiChance) |
| ARC-Easy | TODO(MetricsBenchArcEasyDragoAccNorm) | TODO(MetricsBenchArcEasyChance) |
| SciQ | TODO(MetricsBenchSciqDragoAccNorm) | TODO(MetricsBenchSciqChance) |
| PIQA | TODO(MetricsBenchPiqaDragoAccNorm) | TODO(MetricsBenchPiqaChance) |
| HellaSwag | TODO(MetricsBenchHellaswagDragoAccNorm) | TODO(MetricsBenchHellaswagChance) |

The Twi choice scores are at chance. Do not rely on this model for question answering.

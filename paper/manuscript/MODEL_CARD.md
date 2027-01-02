---
license: apache-2.0
language:
- en
- ak
pipeline_tag: text-generation
tags:
- base-model
- akan
- twi
- failed-acceptance
inference: false
---

<!-- Experimental values on this card are copied, at display precision, from paper/metrics.tex, which is generated from the
project's canonical results file (sha256 20180cbb43b37aa70a6750d3d5d8b415229892dec9669f0352bf2da77e89b852). -->

# Drago-138M (base model, `d138-main-a`)

By Williams Adusei, Niena Labs.

**This model is not a "working model" under the lab's own pre-registered definition.** It failed the check for broken
generations (W6), and the native-speaker fluency rating (W4) did not count. Read "Known issues" first.

## Model

- Plain dense causal language model, `twin138_dense`, 138,443,264 parameters.
- Context 2,048 tokens. Byte-level BPE tokenizer, 40,960 entries.
- Trained once (one seed) on 3.0 billion tokens, fp16 on free Kaggle GPUs.
- File of record: the fp32 final milestone, sha256
  `15a54e4bea0969cded0a8222267382b3d01fa0a78f2f007580567911265774ed`.
- Tokenizer file `tokenizer.json`, sha256 `2ce5027cb9bc77553008bd0d7c42cce0548e79a7498916de7135d4c424e44f92`. The usage code checks the weights hash only; check the tokenizer hash yourself.
- A base model: it continues text. It is not an assistant.

## Intended use

- Research on small English and Akan language models.
- A starting point for fine-tuning.
- Text continuation experiments in English, Twi and English-Twi mix.

Not intended for: use by end users without further tuning and safety testing; factual question answering; medical,
legal, financial or other high-stakes use; translation; any use that depends on Fante support.

## How to use

Technical report: https://github.com/Williamboy868/Drago/blob/main/paper/Drago-138M-technical-report.pdf

The model needs the Drago code, not the `transformers` library: https://github.com/Williamboy868/Drago

```bash
pip install git+https://github.com/Williamboy868/Drago
pip install torch safetensors tokenizers
```

You also need `model.safetensors` and `tokenizer.json` from this repository, and `configs/model/twin138_dense.yaml` (included in this repository at that path, and in the code repository). Other reserved control ids (variety tags, chat and tool ids) were not evaluated on this base model.

```python
from tokenizers import Tokenizer
from drago_model.generate import load_milestone, generate

tk = Tokenizer.from_file("tokenizer.json")
model = load_milestone("model.safetensors",
                       "15a54e4bea0969cded0a8222267382b3d01fa0a78f2f007580567911265774ed",
                       "configs/model/twin138_dense.yaml")
ids = [tk.token_to_id("<|bos|>")] + tk.encode("Ghana is a country", add_special_tokens=False).ids
new = generate(model, ids, seed=0, temperature=0.7, top_p=0.9, max_new_tokens=128,
               eos_id=tk.token_to_id("<|eos|>"))
print(tk.decode([i for i in new if i >= 512]))   # ids below 512 are reserved control ids
```

## Languages

| Language | Status |
|---|---|
| English | Tested (grammar benchmark and held-out loss) |
| Twi (Asante and Akuapem pooled) | Held-out loss tested. Native fluency **not shown** |
| Fante | **Not tested** |

Register tags: `<|twi|>` asks for pure Twi and `<|twi-en|>` for mixed Twi-English. The tags shift register, but
`<|twi-en|>` did **not** produce more English than `<|twi|>`, so mixing control is not shown.

## Known issues

1. **Repetition loops (W6 FAIL).** Under the registered decoding (temperature 0.7, top-p 0.9, no penalty), 14 of 140
   continuations broke down (limit 7), mostly by looping, in both languages.
2. **Native fluency not shown (W4 not counted).** The single rater accepted only 14 of 20 human-written controls, repeat
   agreement was too low, and the repeat sheet was rated on the same day. The model's continuations received 21 of 40
   acceptable judgements, below the pass mark.
3. **Held-out Akan loss rose late in training.** Over the final learning-rate decay, Twi-clean loss rose by 4.8% and
   source-labelled Fante loss by 6.8%, while loss on the repeated training text fell. This matches a pre-registered
   memorisation reading in one run; the cause is not identified. The released checkpoint is the final one, as
   pre-registered, not the one with the lowest Akan loss.
4. **Risk of copying text word for word.** The model fitted repeated pure-Akan training text very closely. Affected
   source classes: school curriculum text, Wikipedia, speech transcripts and web Twi. 0 of 140 continuations met the copy
   criterion, but that check does not exclude shorter verbatim recall. The instruction-tuned preview is a fine-tune of this model and carries the same risk.
   **Regurgitation probe (run after release): PASS.** The model was given prefixes of training documents, with greedy
   decoding. Over 1,149 items it reproduced the true continuation exactly in 1 (0.087%, 95% interval 0.002 to 0.484%) and met the
   probe's copied criterion in 5 (0.435%, 95% interval 0.141 to 1.013%). On the control set, 0 of 104 were exact. On items that target
   personal-data strings (200), the string was reproduced exactly in 2 greedy and 3 sampled cases. An auditor
   found none of the flagged items to be a private individual's data. Limits: only memorisation that a training-text
   prefix can uncover, one run; targeting by pattern misses names alone, and the phone pattern also matches ISBNs;
   sampling favoured longer documents; the English items came from about 2.8% of English windows; the control set is
   small; the chat fine-tuning data was not probed. This does not show that the model does not memorise.
5. **Religious register.** Much Akan text on the web is religious. Listed religious sites were skipped and religious text
   was capped in training, but it remains in the data, and about half of the full Akan evaluation text comes from
   religious sites. Expect religious phrasing in Twi output. This has not been measured separately for generation.
6. **Contamination.** The behavioural check could not assess English. Akan benchmarks were not flagged, but the check only
   detects text read many times. For GSM8K the membership score is 0.5999 (95% interval 0.5794 to 0.6236); the interval
   includes the threshold 0.60, so the check is inconclusive.
7. **No safety tuning and no red-teaming.** The model was never tested with adversarial or harmful prompts. Output may be false or offensive, including false statements about real people, organisations and political parties. **Personal data:** before training, e-mail addresses, IP addresses, Ghanaian phone numbers and international numbers written with a leading "+" were replaced by placeholders, which the model sometimes writes (`<EMAIL>`, `<PHONE>`, `<IP>`). Names, postal addresses, ID numbers and other phone formats (for example North American numbers written without "+") were not filtered, and sampled outputs contain phone numbers, postal addresses and web addresses. Do not treat any name, contact detail or address in the output as real or correct.

## Decoding suggestion

**Ban repeated 4-grams (no-repeat n-gram size 4), with no repetition penalty.** This setting was **chosen after seeing the
acceptance result (post-hoc)**. It is the suggested default (post-hoc, descriptive), chosen after seeing the acceptance failure, from a small study on fresh prompts. The
study is descriptive, not pre-registered and not an acceptance result. The acceptance result remains W6 FAIL.

Six arms were run: repetition penalty 1.0, 1.1 and 1.2, each with and without the ban, at temperature 0.7 and top-p 0.9,
with one sample per prompt. The suggested setting was picked by a pointer rule fixed before the outputs were seen; it
had the same pooled broken count as penalty 1.2 with the ban, and ties go to the lower penalty, then to n-gram off.

Broken continuations, with exact (Clopper-Pearson) 95% intervals on the proportion (the English intervals in per cent). This is the same study as Table 11 of the technical report:

| Arm | Twi | English (interval in %) | Pooled | Twi: English share, mean | Mean words, Twi / English |
|---|---|---|---|---|---|
| Reference: penalty 1.0, ban off | 12 of 40 [0.166, 0.465] | 7 of 100 [2.86%, 13.89%] | 19 of 140 [0.084, 0.204] | 0.091 | 79.8 / 93.1 |
| Suggested: penalty 1.0, ban on | 2 of 40 [0.006, 0.169] | 1 of 100 [0.03%, 5.45%] | 3 of 140 [0.004, 0.061] | 0.061 | 79.4 / 92.6 |
| Penalty 1.1, ban off | 5 of 40 [0.042, 0.268] | 9 of 100 [4.20%, 16.40%] | 14 of 140 [0.056, 0.162] | 0.136 | 76.6 / 93.8 |
| Penalty 1.1, ban on | 3 of 40 [0.016, 0.204] | 1 of 100 [0.03%, 5.45%] | 4 of 140 [0.008, 0.072] | 0.098 | 71.3 / 92.0 |
| Penalty 1.2, ban off | 4 of 40 [0.028, 0.237] | 4 of 100 [1.10%, 9.93%] | 8 of 140 [0.025, 0.109] | 0.111 | 75.4 / 92.3 |
| Penalty 1.2, ban on | 2 of 40 [0.006, 0.169] | 1 of 100 [0.03%, 5.45%] | 3 of 140 [0.004, 0.061] | 0.068 | 73.7 / 95.1 |

- The Twi prompts of that study are religious-register text, so it is not comparable with W6.
- The ban works on tokens while part of the broken-output rule counts words, so it makes that part harder to fail by
  construction.
- No native speaker judged the output, and no copy scan was run. Banning repeats can also suppress legitimate Twi
  repetition.
- The `generate` function above does not implement the ban.
- English share and length are shown because anti-repetition settings can change register and length.

## Evaluation summary

| Check | Outcome |
|---|---|
| W1: loads and runs on GPU and CPU | PASS |
| W2: English grammar and held-out loss | PASS (BLiMP 78.8%; English test loss below the pre-registered floor model) |
| W3: Twi held-out loss, non-religious sites | PASS against the pre-registered floor model. Fante not tested |
| W4: native-speaker fluency | **NOT COUNTED** (not passed) |
| W5: register control | Reported only; mixing control not shown |
| W6: broken and copied output | **FAIL** (broken output); copy criterion not met by any continuation |

The floor model is a smaller private model whose weights are not released. One training run; intervals are over test
items, not training seeds. The one rater is the project owner.

**Disclosed deviation in the floor model's data.** The floor model's data broke a registered cap, and this is a disclosed
deviation. Religious text was limited to 10% of Akan tokens in every phase, but realised 34.5% (32.3% in the stable phase,
43.1% in the decay). The share of jw.org text among religious tokens was 47.0% overall (45.1% stable, 52.5% decay),
against a per-phase cap of 50%, so that cap was exceeded in the decay. All these shares are lower bounds. The religious
tags had missed most jw.org text, which was found by web address. The deviation was granted after the floor model's
learning-rate runs and before any noise-floor score had been seen. The planned ten-seed models were to use a different,
corrected Akan mixture; they were not run. The floor model's Twi losses should be read with its religious share beside
them.

## Same-size public models (after acceptance, descriptive)

On the Twi test block, Drago has lower held-out loss per byte than two same-size public models (SmolLM2-135M and
Pythia-160m), while on English it has higher loss than SmolLM2-135M and lower loss than Pythia-160m, and lower BLiMP
accuracy than SmolLM2-135M, with no difference resolved against Pythia-160m (one checkpoint each; intervals over test
documents [BLiMP: items]; training-seed variance not measured). The Twi difference is expected from those models'
English-centric training data and is not evidence for the architecture, the training recipe or the data mixture.

Held-out loss in nats per stored byte (lower is better). Differences are Drago minus the reference, with 95% paired
intervals over documents.

| Test block (documents) | Drago | SmolLM2-135M | Difference | Pythia-160m | Difference |
|---|---|---|---|---|---|
| English (3,127) | 0.6742 | 0.6025 | +0.0717 [0.0699, 0.0736] | 0.6940 | -0.0198 [-0.0218, -0.0178] |
| Twi-clean (27) | 1.0528 | 1.6940 | -0.6412 [-0.7011, -0.5435] | 1.8575 | -0.8047 [-0.8664, -0.6990] |
| Twi, all (71) | 1.1481 | 1.7741 | -0.6260 [-0.6603, -0.5842] | 1.9441 | -0.7960 [-0.8335, -0.7477] |
| Source-labelled Fante (25), descriptive only | 1.3655 | 1.8054 | -0.4399 [-0.5523, -0.3652] | 1.9715 | -0.6059 [-0.7181, -0.5299] |

| BLiMP test split | Accuracy [95% interval] | Drago minus reference [95% interval] |
|---|---|---|
| Drago | 0.7878 [0.7848, 0.7907] | |
| SmolLM2-135M | 0.8041 [0.8012, 0.8069] | -0.0163 [-0.0196, -0.0131] |
| Pythia-160m | 0.7859 [0.7830, 0.7888] | +0.0019 [-0.0014, +0.0051] (no difference resolved) |

Caveats:

- **English exposure.** According to its technical report (arXiv:2502.02737), SmolLM2's training data include FineWeb-Edu, the source of our
  English held-out block, which is held out from Drago only; SmolLM2 may therefore have trained on these documents, and
  its lower English loss cannot be put down to data scale alone. Pythia's Pile predates FineWeb-Edu, but both draw on
  Common Crawl. This exposure was not audited.
- **Fante** is not tested. Religious sites hold 19 of the 25 documents and 69.5% of the bytes of that set.
- **BLiMP** has been public since 2019 and may be in either reference corpus; this was not audited.
- **Text normalisation.** The reference models read the normalised text of our tokenizer pipeline. On English, the decoded
  text is 0.16% and 0.23% of bytes shorter than the stored text in the two strata (apostrophe folding); the direction of
  the effect is unknown. Twi and Fante text is byte-identical.
- **Failed harness check.** For Pythia-160m, on the 20 shortest English test documents the windowed scorer and a direct
  pass differed by up to 0.0084 nats per document (tolerance 0.001); as a worst-case
  extrapolation applied to every token, this gives about 0.00006 nats per byte. It is not a bound for longer
  documents or for Twi or Fante text, where the discrepancy was not measured. The smallest margin of a difference over
  this figure is about 70 times (the s2 stratum of the English block), and it changes no reading.

## Downstream benchmarks (descriptive, single seed)

Run after acceptance, not pre-registered as acceptance, one training run per model, no register tag, intervals over test
items only. The full table, with SmolLM2-135M and Pythia-160m on the same items, is in the technical report.

Scores are length-normalised accuracy on the test items. The n-gram contamination scan flagged 19 of 2,375 ARC-Easy items and 2 of 497 AfriMMLU Twi items; without them the scores are 0.468 and 0.228. The behavioural contamination check could not assess English, so the English scores are not shown to be free of contamination.

| Benchmark | This model | Chance |
|---|---|---|
| BECE Asante, Paper 1 | 0.283 | 0.250 |
| AfriMMLU Twi | 0.227 | 0.250 |
| ARC-Easy | 0.467 | 0.250 |
| SciQ | 0.688 | 0.250 |
| PIQA | 0.613 | 0.500 |
| HellaSwag | 0.319 | 0.250 |

The model shows no usable ability on the Twi choice tasks. Do not rely on it for question answering.

## Chat version

An instruction-tuned checkpoint is published separately as a **research preview that failed its acceptance tests**:
https://huggingface.co/williamboy868/Drago-138M-chat-en (licence CC-BY-NC-4.0, not Apache-2.0). Read its card before
using it.

## Licence

The weights of this base model are licensed under **Apache-2.0**. The training corpus is not released, and its sources keep their own licences. The licence covers the weights only and grants no rights in any training text the model reproduces (see Known issues 4). Some training sources carry copyright risk (school curriculum text for which no open licence was found; some modern books); the project owner accepted that risk for this public release.

## Data provenance (summary)

- English: FineWeb-Edu, FineMath, Cosmopedia (synthetic textbooks).
- Akan, human-written or human-transcribed: FineWeb2 Twi and Fante web text, Internet Archive books, the Ghana
  Ministry of Education SHS Akan curriculum, Twi Wikipedia, GhanaNLP, GlotStoryBook and WAXAL transcripts.
  (KasaSpeech was prepared but contributed no training tokens.)
- No machine-transcribed speech was used.
- Excluded: pages from jw.org and other listed religious sites (skipped by web address at load time; text copied from them onto other sites may remain, so this card does not claim the model saw no jw.org text), Goldfish, Glot500 and MADLAD-400 Akan, MAFAND-MT training text,
  and all Twi tweet corpora (evaluation only).
- Every document is tagged with source, licence string and risk. Some sources carry copyright risk (no open licence was
  found for the curriculum; some modern books).

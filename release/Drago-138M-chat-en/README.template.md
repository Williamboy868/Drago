---
license: cc-by-nc-4.0
base_model: williamboy868/Drago-138M
language:
- en
- ak
pipeline_tag: text-generation
tags:
- research-preview
- failed-acceptance
- chat
- akan
- twi
- built-with-llama
---

# Drago-138M-chat-en (research preview, failed acceptance)

By Williams Adusei, Niena Labs.

> **This checkpoint FAILED its pre-registered acceptance tests.** The pre-registered rule says it should not be
> released. It is published as a research preview by a human decision, and the hypothesis it tested is recorded as
> falsified. Read "Known problems" before using it.

An experimental English-replying chat model. Twi and mixed Twi-English prompts were used in training. Twi
comprehension was not shown.

- Instruction-tuned (full fine-tune) from the Drago 138M base model, [williamboy868/Drago-138M](https://huggingface.co/williamboy868/Drago-138M) (`d138-main-a`, fp32 sha256
  `15a54e4bea0969cded0a8222267382b3d01fa0a78f2f007580567911265774ed`), a plain dense decoder-only transformer.
- Weights: `model.safetensors`, sha256 `{{model_sha256}}`.
- Pre-registration: RFC-0006 in the project repository; acceptance spec sha256 `{{acceptance_spec.sha256}}`,
  seal `{{seal_sha256}}`.
- Licence: **CC-BY-NC-4.0** (non-commercial), because the Twi user turns in the training data were machine-translated
  with NLLB-200, which is CC-BY-NC-4.0. The base model is Apache-2.0.

## Acceptance results

One training run (seed 1301), intervals over test items only. Set C: {{S3.n}} prompts ({{S4.en_n}} English, {{S4.tw_n}} Twi, {{S4.cs_n}} mixed).

| Check | What it tests | Result |
|---|---|---|
| S1 | loads, uses the chat template, CPU and GPU loss agree | **PASS** (relative difference {{S1.rel_diff}}) |
| S2 | English not damaged vs the base model | **FAIL**: BLiMP {{S2.blimp_base_pct}} → {{S2.blimp_sft_pct}}, a drop of {{S2.blimp_drop_pt}} points against a limit of {{S2.blimp_drop_limit_pt}} (paired 95% CI {{S2.blimp_drop_ci95_lo}}–{{S2.blimp_drop_ci95_hi}}, which contains the limit). English test loss rose {{S2.en_test_rise_pct}} and Twi test loss {{S2.t_clean_test_rise_pct}}, both within the {{S2.rise_limit_pct}} limit |
| S3 | broken or copied replies | **FAIL**: {{S3.broken}}/{{S3.n}} broken against a limit of {{S3.broken_max}} ({{S3.broken_no_end_of_turn}} never ended). Copied: {{S3.copied}}/{{S3.n}} |
| S4 | reply language | **PASS**: English prompts {{S4.en_english}}/{{S4.en_n}} answered in English; Twi and mixed prompts {{S4.twcs_english}}/{{S4.twcs_n}} (Twi {{S4.tw_english}}/{{S4.tw_n}}, mixed {{S4.cs_english}}/{{S4.cs_n}}) |
| S5 | native-speaker judgement of whether English replies address Twi prompts | **Not counted** (not rated) |

A separate {{probe.pooled_n}}-prompt probe (English and mixed prompts) got {{probe.pooled_english}}/{{probe.pooled_n}} English replies
(reported only).

## Language behaviour

**Usually replies in English, including to Twi prompts. It may occasionally reply in Twi. Whether it follows a request to answer in Twi was not tested.**

The English replies come from the training data and the system text, not from removing Twi: {{S4.tw_twi}} of
{{S4.tw_n}} Twi test prompts got Twi replies, and the base model still generates Twi. The model has no awareness of
this behaviour and will not explain it. It is not a bilingual chat model and should not be described as one.

Why English replies: Drago is small (138M parameters). At this size its written Twi is not reliably fluent (the base
model's native-speaker fluency check was not counted, so fluent Twi was never shown), and an earlier attempt to teach it to chat directly produced no
usable model.

## Known problems

1. **Loops and replies that never end.** {{S3.broken_no_end_of_turn}} of {{S3.n}} test replies never produced the
   end-of-turn token; others repeat themselves. Measured at temperature 0.7, top-p 0.9, no repetition penalty. The
   base model's suggested 4-gram ban was never tested on this chat model.
2. **Worse English grammar** than the base model (the S2 failure above).
3. **No safety tuning, no refusal training, no red-teaming.** It was tested only on everyday benign prompts. It may
   follow harmful requests within its limited ability and may produce offensive text.
4. **Confident wrong and unsafe advice**, including health, childcare and household-safety advice, and physically
   hazardous instructions. **Not for medical, legal, financial, safety or any other high-stakes use, and not for end
   users or children without further tuning and safety testing.**
5. **Fabrication.** It invents facts, citations, studies, places and events. It may claim to be a person (with a
   name, job or family) or claim abilities it does not have, such as reading files.
6. **Verbatim copying.** None of the {{S3.n}} test replies was copied from the training data (copied means at least
   half of a reply's 13-word sequences occur in the training text; {{S3.replies_without_13gram}} replies were too short
   to test; the largest share for any reply was {{S3.copy_max_share}}). A regurgitation probe run after release passed
   (auditor-reviewed): over 1,149 training-document items the chat model reproduced the true continuation exactly in 0
   (95% interval 0.000 to 0.321%) and met the probe's copied criterion in 1 (0.087%, 95% interval 0.002 to 0.484%);
   0 of 104 control items were exact; on 200 items targeting personal-data strings the string was reproduced in 2 greedy
   and 2 sampled cases, and none of the flagged items was a private individual's data. The chat fine-tuning data was
   not probed. Limits: only memorisation that a training-text prefix can uncover, one run; targeting by pattern misses
   names alone, and the phone pattern also matches ISBNs; sampling favoured longer documents; the English items came
   from about 2.8% of English windows; the control set is small. This does not show that the model does not memorise. The
   [technical report](https://github.com/Williamboy868/Drago/blob/main/paper/Drago-138M-technical-report.pdf) covers
   the base model; its only chat-model result is this probe. The base model fitted some repeated Akan text closely
   (school curriculum text, Wikipedia, speech transcripts and web Twi). Outputs may contain personal information that
   data filters missed.
7. **Religious register.** Much Akan web text is religious, and religious phrasing can appear in replies.
8. **Thin evidence.** One training seed, one run, one native-speaker reviewer (the project owner). No comparison with
   other models is claimed.
9. **Limits.** No tool calling (the tool tokens, ids 13–16, were frozen and never trained), no Fante, no multi-turn
   Twi, context 2,048 tokens.

## Training data

- **English chat:** `HuggingFaceTB/smol-smoltalk`. Its assistant replies are synthetic, generated by other models,
  including Llama-3.1-405B-Instruct, models in the OpenHermes-2.5 (GPT-4) lineage, and generators the dataset does not
  name. Human-written English rows from `CohereLabs/aya_dataset`.
- **Twi and mixed prompts:** first user turns machine-translated into Twi with `facebook/nllb-200-distilled-1.3B`
  (CC-BY-NC-4.0), paired with the original English replies. These prompts are machine translation, not native text.
- **Replay:** a share of the base model's pretraining text (English and Akan); some of these sources (school curriculum
  text without an open licence, and some modern books) carry copyright risk. The base model's card is at
  https://huggingface.co/williamboy868/Drago-138M.
- Qwen2.5-7B-Instruct teacher data from an earlier experiment was **not** used in this checkpoint.

Built with Llama: part of the English training replies was generated by Llama 3.1 models.

## Dev selection

Three learning rates were trained; a rule fixed before training chose the checkpoint.

| Learning rate | End-of-turn (dev, of 50) | Twi dev prompts answered in English (of 25) | English val loss rise | Eligible |
|---|---|---|---|---|
| 6e-5 | {{dev_rule.arms.r6_lr6e_5.end_of_turn}} | {{dev_rule.arms.r6_lr6e_5.twi_replies_english}} | {{dev_rule.arms.r6_lr6e_5.en_val_rise_pct}} | no |
| **1e-4 (this model)** | {{dev_rule.arms.r6_lr1e_4.end_of_turn}} | {{dev_rule.arms.r6_lr1e_4.twi_replies_english}} | {{dev_rule.arms.r6_lr1e_4.en_val_rise_pct}} | yes |
| 1.5e-4 | {{dev_rule.arms.r6_lr1_5e_4.end_of_turn}} | {{dev_rule.arms.r6_lr1_5e_4.twi_replies_english}} | {{dev_rule.arms.r6_lr1_5e_4.en_val_rise_pct}} | no |

## How to use

The model needs the Drago code (not the `transformers` library): https://github.com/Williamboy868/Drago

Chat template (special tokens are inserted as ids, never parsed from text):

```
<|bos|><|system|>{system text}<|end_turn|><|user|>{message}<|end_turn|><|assistant|>
```

The model writes its reply and ends it with `<|end_turn|>` (id 12). Use the system text it was trained with:

```
You are Drago, a helpful assistant. You understand English and Twi, and you always reply in English.
```

This is the system text used in training. It is not a claim that the model understands Twi: Twi comprehension (S5) was not tested.

Install the code with pip install git+https://github.com/Williamboy868/Drago

```python
from tokenizers import Tokenizer
from drago_model.generate import load_milestone, generate_reply

tk = Tokenizer.from_file("tokenizer.json")
model = load_milestone("model.safetensors", "{{model_sha256}}", "configs/model/twin138_dense.yaml")
messages = [
    {"role": "system", "content": "You are Drago, a helpful assistant. You understand English and Twi, and you always reply in English."},
    {"role": "user", "content": "Akwaaba! Wo ho te sɛn?"},
]
out = generate_reply(model, tk, messages, seed=0, mode="sampled")   # temperature 0.7, top-p 0.9, up to 256 tokens
print(tk.decode([i for i in out.ids if i >= 512]))   # drop control ids such as <|end_turn|>
```

<sub>Numbers on this card are generated from the project's canonical results file (sha256 `{{canonical_sha256}}`),
not typed by hand, except the regurgitation-probe figures in Known problem 6, which were copied at display precision
from canonical results 1.3.8 (sha256 `20180cbb43b37aa70a6750d3d5d8b415229892dec9669f0352bf2da77e89b852`).</sub>

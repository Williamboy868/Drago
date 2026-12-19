# Spec: token layout for every scorer (v1.0.0, 2026-12-08)

Owner: evaluation-statistician. Binding for every `SCORING.md` in `eval_vault/`. Where a `SCORING.md` says "document-start token", "BOS" or "end-of-document", it means the tokens below. Source: infra's report on tokenizer v0 (`state/task_ledger.md`, 2026-12-08) and the layout helper `drago_data.tok.build.assemble_document`. Tokenizer v0 (vocabulary 40,960) has since been trained; infra reports about 4.46 bytes per token on English and 4.32 on Akan. The statistician has not run it on the eval items, so the per-item counts in section 3 are still bounds or estimates.

## 1. Special tokens (tokenizer v0)
| Token | id | Use in scoring |
|---|---|---|
| `<|pad|>` | 0 | never an input position that is scored; masked out of every loss |
| `<|bos|>` | 1 | first token of every scored sequence; conditioned on, never scored |
| `<|eos|>` | 2 | never a scored target; ends generation |
| `<|twi|>` | 3 | register tag, directly after `<|bos|>`; conditioned on, never scored |
| `<|twi-en|>` | 4 | register tag, same position and rule |
| ids 5-511 | reserved | never produced by a scorer; banned in generation |

Training layout: `<|bos|>`, optional register tag, text, `<|eos|>`.

## 2. Rules
1. **Stand-alone text** (loss per byte on held-out documents, tweets, sentences; BLiMP sentences): ids = `<|bos|>` + optional tag + `encode(text)`. The scored targets are exactly the tokens of `encode(text)`. `<|eos|>` is not appended as a target. The byte denominator is the UTF-8 length of the text as stored in the split file.
2. **Conditions.** "untagged" = no tag token. "`<|twi|>`" / "`<|twi-en|>`" = that one tag after `<|bos|>`. Untagged documents are in the training distribution (15% tag drop), so untagged scoring is not out of distribution.
3. **Prompt + continuation** (option log-likelihood, solution loss, conditioned loss): ids = `<|bos|>` + optional tag + `encode(prompt)` + `encode(continuation)`. Prompt and continuation are encoded separately and concatenated, so the boundary is the same for every option. Only continuation tokens are scored. Few-shot exemplars are part of the prompt: one `<|bos|>` at the start, no `<|eos|>` between exemplars.
4. **Generation.** Input = `<|bos|>` + optional tag + `encode(prompt)`. Ids 0, 1, 3, 4 and 5-511 are excluded from sampling and from greedy choice. Generation ends at `<|eos|>`, at the stop string of the benchmark, or at the token limit, whichever comes first. `<|eos|>` is not part of the output text.
5. **Context limit 2,048 tokens**, counting `<|bos|>`, the tag, the prompt and the maximum continuation or generation length. If a few-shot item does not fit, exemplars are dropped from the front, one at a time, until it fits; the number used is logged per item. If the zero-shot form still does not fit, the item is not scored and is counted as `skipped_context` in the report. The same tokenizer serves every Drago model, so the same items are affected for every arm.
6. **Long documents** (held-out loss): the first window starts with `<|bos|>` (+ tag); later windows carry no `<|bos|>`, as `assemble_document` does for split documents. Window 2,048, stride 1,024; in every later window only the second half is scored, so each token is scored once.
7. **Text normalisation.** The tokenizer's own normaliser (NFC and look-alike mapping) is applied to all text, for every model and arm alike. Split files already hold canonical Akan letters.
8. **Reference models from outside the lab** use their own start token and no register tag. Their scores are never compared in a claim with tagged Drago conditions.
9. The scorer calls `assemble_document` for the layout and drops the final `<|eos|>` from the targets (rule 1). The scorer is run by the statistician; it is not model code.

## 3. Fit check done without a tokenizer
A byte-level BPE never produces more tokens than UTF-8 bytes. Largest prompt in bytes:
| Benchmark | Largest prompt (bytes) | Fits in 2,048 tokens? |
|---|---|---|
| `reasoning_primitives` (5-shot, all 8 tasks) | 632 (+ 8 generated) | **Yes, guaranteed** |
| `arc_easy` 5-shot | 762 + 783 | Yes, guaranteed |
| `afrimmlu_twi` 5-shot | 1,182 + 508 | Yes, guaranteed |
| `gsm8k` 8-shot | 3,915 + up to 848, + 256 generated | **Unverified per item.** About 1,070 prompt tokens at 4.46 bytes per token, more with single-digit numbers; expected to fit; rule 5 applies if not |
| `afrimgsm_twi` 8-shot | 2,438 + up to 663, + 256 generated | **Unverified per item.** About 720 prompt tokens at 4.32 bytes per token; expected to fit; rule 5 applies if not |
| `mafand_en_twi` 5-shot probe | 1,852 + up to 2,522 | **Unverified**; rule 5 applies |
| `bece_asante` 3-shot with passages | not measured | **Unverified**; rule 5 applies |

The measured token counts and the number of items touched by rule 5 are recorded once tokenizer v0 is trained, before the noise-floor runs are scored.

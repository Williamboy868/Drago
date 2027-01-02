# Drago

Drago is a small bilingual **English + Akan (Twi)** language model built by Niena Labs (Ghana). The base
model has 138M parameters and is sized to run on edge devices: a Raspberry Pi 5 with an NPU, laptops
with integrated GPUs, and phones. The goal is a model that writes pure Twi when asked, and the English–Twi mix that
Ghanaians use every day when asked for that; the base model does not yet do this reliably (see *Results*).

Most multilingual models see only a few million Akan tokens, mostly religious text. Drago treats Akan as a
first-class language. Its data comes from school curriculum, books, web text, Wikipedia and speech
transcripts, and a native speaker evaluates the model.

> **Status (2 Jan 2027):**
> - The **138M base model is trained** (3.0B tokens) and has been through its acceptance tests. It is a research
>   base model, not a working assistant (see *Results*). It is public as
>   **[Drago-138M](https://huggingface.co/williamboy868/Drago-138M)** (Apache-2.0).
> - An English-replying chat fine-tune, **[Drago-138M-chat-en](https://huggingface.co/williamboy868/Drago-138M-chat-en)**,
>   is public as a **research preview that failed its pre-registered acceptance tests** (CC-BY-NC-4.0). Read its
>   model card before using it.
> - The **technical report** on the base model passed blind review (three rounds) and is published in this repo:
>   **[Drago-138M technical report (PDF)](paper/Drago-138M-technical-report.pdf)**. It is not on arXiv yet.
> - A **regurgitation probe** of both models passed (2 Jan 2027). An auditor found no private person's data among
>   the flagged items. See *Technical report* below, and the model cards for its limits.

## Plan

| Phase | What it teaches | Status |
|---|---|---|
| **P1 pretraining** | English and Akan language competence | Done: base model `d138-main-a` |
| **P2 tool calling** | Calling developer-defined tools in English, Twi and mixed Twi–English | Not achieved: the combined chat + tool fine-tune (RFC-0005) failed its rehearsals and was cut. The tool tokens are reserved but untrained |
| **P3 chat** | Following instructions and holding a conversation | Research preview only: English replies (RFC-0006), failed acceptance |

Maths and coding were **removed** from the plan on 24 Dec 2026: a 138M model is too small to be good at them,
so effort goes into tool calling instead. Drago is meant to get facts from tools and retrieval rather
than memory, and to say when it doesn't know. It is not a leaderboard model.

## The base model

| | |
|---|---|
| Name | `d138-main-a` (model `twin138_dense`) |
| Parameters | 138,443,264 (tied input/output embeddings) |
| Shape | plain dense transformer: 17 layers, width 768, 6 query heads / 2 KV heads, FFN 2,048 |
| Context | 2,048 tokens |
| Training | 3.0B tokens, seed 1201, warmup-stable-decay schedule, fp16 on free Kaggle 2×T4 |
| Model of record | fp32 final milestone, sha256 `15a54e4b…` |

The first plans were a 500M looped transformer in JAX (RFC-0001), then a 140M looped transformer (RFC-0003).
Under the four-week deadline the lab trained one **plain dense 138M model** instead. The looped-versus-dense
test (H7) is deferred until after 9 January. A private 48M model trained on an earlier data version is
kept as a safety net and is used to rehearse fine-tuning runs.

See [rfcs/RFC-0003.md](rfcs/RFC-0003.md), [the four-week re-plan](rfcs/rulings/2026-12-12_four_week_replan.md) and
[the base-model decision](rfcs/RFC-0003-DECISION-BASE-MODEL.md).

### Tokenizer

A byte-level BPE tokenizer with a 40,960-token vocabulary, so Akan letters such as ɛ and ɔ never become
unknown tokens. The first 512 ids are special tokens with fixed positions: `<|pad|>`, `<|bos|>`, `<|eos|>`,
the register tags `<|twi|>` (pure Twi) and `<|twi-en|>` (mixed Twi–English), and reserved slots that the
chat + tool fine-tune now uses for roles, end of turn, tool calls and tool results.

## Results (base model)

The base model was tested against acceptance checks fixed before it was scored:

| Check | Result |
|---|---|
| W1: loads and runs on GPU and CPU with matching loss | PASS |
| W2: English grammar (BLiMP) and English held-out loss | PASS |
| W3: Twi held-out loss (non-religious text) | PASS. Fante: **not tested**, so no claim that the model works in Fante |
| W4: native-speaker fluency rating | **Not counted**: the rating checks did not meet their pre-set thresholds, so the score is reported but not used |
| W5: register control (pure vs mixed Twi) | Reported only |
| W6: broken generations | **FAIL**: 14 of 140 generations were broken, mostly repetition loops |

Because W4 and W6 did not pass, the base model is **not** described as a working model. A post-hoc decoding
study found that blocking repeated 4-grams removes most repetition loops; the model card recommends it.

One data hypothesis failed and is on record. The recipe put repeated, human-written Akan text into the final
learning-rate decay, expecting held-out Akan loss to improve. Instead, held-out Akan loss rose during the decay
while loss on the repeated training text fell. One run cannot separate the data mix from the decay itself, so
the cause is not identified (see `failed_hypotheses` in [state/verification_state.yaml](state/verification_state.yaml)
and [rfcs/RFC-0003-ADDENDUM-1.md](rfcs/RFC-0003-ADDENDUM-1.md)).

A fair comparison with public models of the same size (SmolLM2-135M and Pythia-160m), scored with the same
harness on the same held-out text and BLiMP items, is in the [technical report](paper/Drago-138M-technical-report.pdf).
Drago's held-out Twi loss is much lower than both; on English held-out loss and BLiMP it falls between them. Each
model was trained once (one seed), so these are descriptive comparisons, not claim-grade ones.

## Technical report

**[Drago: a small bilingual English–Akan (Twi) base model, its corpus, evaluation and acceptance results](paper/Drago-138M-technical-report.pdf)**
(Williams Adusei, Niena Labs, January 2027). It covers the base model only: data, tokenizer, model, the
pre-registered acceptance results, the fair baseline comparison, the decoding study, the failed decay hypothesis,
compute, and safety. The chat preview appears only in the regurgitation probe.

- **Review:** three rounds of blind review (methodology and baseline fairness, statistics and number fidelity,
  command-log integrity) and a final confirmation of the last changes. All 55 references were checked live; 50
  resolve in the literature databases and 5 are dataset or model-card web pages.
- **Numbers:** every number in the paper is generated from the canonical results file
  (`eval_vault/results_canonical.json`, version 1.3.8) through `paper/metrics.tex`; none is typed by hand.
- **Regurgitation probe (RGP-138):** prompts made from training-document prefixes, greedy decoding, 1,149 items per
  model. The base model reproduced the true continuation exactly once and closely 5 times; the chat preview 0 and 1
  times; 0 of 104 control items were exact for either. On items built around personal-data patterns, every hit
  was checked by an auditor, and none was a private individual's data. This does not show that the models do not
  memorise; the limits are listed in the report and on the cards.
- **Not in this version:** figures (planned for a later version), and multi-seed results.
- **Rebuild:** the LaTeX source is in `paper/manuscript/`; build with
  `uv run python scripts/build_and_lint_paper.py` (needs a LaTeX install such as MiKTeX or TeX Live).

To cite it:

```bibtex
@techreport{adusei2027drago,
  title       = {Drago: a small bilingual English--Akan (Twi) base model, its corpus, evaluation and acceptance results},
  author      = {Adusei, Williams},
  institution = {Niena Labs},
  year        = {2027},
  type        = {Technical report},
  url         = {https://github.com/Williamboy868/Drago/blob/main/paper/Drago-138M-technical-report.pdf}
}
```

## Fine-tuning

### Chat + tool calling (RFC-0005): failed, cut

One supervised fine-tune was meant to teach both chat and tool calling, with Twi and mixed Twi–English data made
with **NLLB-200** translation. On the 48M rehearsal model the combined version failed its end-of-turn check twice,
so tool calling was cut. The chat-only version then produced no run that met its training checks, so it was cut
too. Both are recorded as failed hypotheses. See [rfcs/RFC-0005.md](rfcs/RFC-0005.md) and its addenda.

### English-reply chat (RFC-0006): research preview, failed acceptance

A new pre-registered attempt trained the base model to **reply in English** to English, Twi and mixed
prompts, because at 138M parameters its written Twi is not reliably fluent.

- **Data:** English chat (smol-smoltalk, whose replies were written by other models including Llama 3.1, plus
  human-written aya rows), and Twi and mixed first user turns made with NLLB-200, paired with the original
  English replies. About 12% of training tokens replayed pretraining text.
- **Result:** it replied in English to almost every prompt, English, Twi or mixed, and copied no training text.
  It **failed** two must-pass checks: English grammar (BLiMP) dropped more than allowed, and too many replies
  were broken (loops, or never ending the turn). Native-speaker judgement of Twi understanding was not counted.
- **Release:** the pre-registered rule said no release. By the project owner's decision, after a copy scan and a
  safety review, it is published as a clearly labelled research preview:
  **[williamboy868/Drago-138M-chat-en](https://huggingface.co/williamboy868/Drago-138M-chat-en)** (CC-BY-NC-4.0).
  It has no safety tuning, gives confident wrong advice and invents facts. It is not for end users.

Instruction-tuning experiments used 12.66 GPU-hours in all. See [rfcs/RFC-0006.md](rfcs/RFC-0006.md) and the
model card source in [release/Drago-138M-chat-en/](release/Drago-138M-chat-en/).

## Data (RFC-0002)

Pretraining is English-dominant with Akan deliberately up-weighted. All the usable Akan text is used and
repeated (within per-source epoch caps); the English is a subset of a much larger pool.

| | Sources |
|---|---|
| English | FineWeb-Edu, FineMath, Cosmopedia |
| Akan, human-written | Ministry of Education SHS curriculum, Internet Archive books, FineWeb2 Twi and Fante web text, Twi Wikipedia, GhanaNLP Twi, GlotStoryBook, human-transcribed speech |
| Akan, religious | Bible translations, capped |

Decisions made along the way:
- jw.org and other religious websites are **excluded** from the main run.
- Goldfish, Glot500 and MADLAD-400 Akan are **excluded** (web junk, test-set overlap, or nearly all
  religious text).
- MAFAND-MT training text is excluded because it shares articles with an evaluation set.
- Twi tweet corpora are **evaluation only**.

Every Akan document is labelled by how much English it contains (pure, lightly mixed, mixed), and training
used register tags (`<|twi|>`, `<|twi-en|>`) to try to make pure or mixed Twi controllable. The tags shift
register, but the test did not show that the mixed tag produces more English than the pure one, so mixing
control is not shown. Akan is measured as two groups: Twi (Asante + Akuapem pooled) and Fante.

### The data pipeline (`src/drago_data/`)

```
ingest → extract text (PDF) → Unicode NFC + Akan look-alike normalisation
→ language ID (GlotLID) → foreign-script line stripping → per-language quality filters
→ machine-translation-junk and PII filters → Bible-domain tagging + verse-number stripping
→ holdout routing → eval decontamination → exact, MinHash, chapter- and paragraph-level dedup
→ register tagging (share of English words) → parquet shards with provenance tags
```

Every document keeps its source, variety, licence and provenance tag. Held-out splits are routed away from
training, and text that overlaps an evaluation set is removed with hashed n-gram blocklists. The pipeline
runs as Kaggle notebooks and writes to a private Hugging Face dataset repo, resuming across sessions from
state stored on the Hub.

## Evaluation

The suite was built and locked before any model code:

- **English:** BLiMP (grammar), plus ARC-Easy, SciQ, PIQA and HellaSwag as descriptive benchmarks.
- **Akan:** a benchmark built from BECE Asante Twi exam papers, AfriMMLU, and the AfriSenti and
  AsanteTwiSenti tweet sets for informal and code-switched Twi.
- **Register control:** an automatic measure of how much English the model produces when asked for pure Twi
  and when asked for a mix.
- **Held-out loss** on English and each Akan group, with religious and non-religious text scored separately.
- **Native-speaker ratings** for fluency and purity, with blind control items.
- **Contamination audit:** passed (gate `stage_3_contamination_clear`, 19 Dec 2026).

Test items, held-out splits and blocklists are kept out of this repository.

## Repository layout

| Path | Contents |
|---|---|
| `src/drago_data/` | Data pipeline and tokenizer (see [DESIGN.md](src/drago_data/DESIGN.md)) |
| `src/drago_shard/` | Tokenised training shards |
| `src/drago_model/` | Model code and generation (including chat generation) |
| `src/drago_train/` | Pretraining stack: campaign runner, checkpoints, bundle verification |
| `src/drago_sft/` | Fine-tuning stack (RFC-0005): chat template, tool harness, data generation, training, Kaggle notebooks |
| `src/drago_r6/`, `src/drago_r6_run2/` | English-reply chat fine-tune and its acceptance generation (RFC-0006) |
| `release/` | Model card sources for Hugging Face releases |
| `configs/` | Data, held-out, shard, model and training configs |
| `tests/` | Unit tests |
| `rfcs/` | Design documents (RFCs), addenda and rulings |
| `literature/` | Literature reviews, licence checks and verified references |
| `state/` | Lab state: decisions, task ledger, progress ledger |
| `eval_vault/`, `audits/` | Evaluation specs, rulings and integrity audits (access-restricted roles; test items are not committed) |
| `paper/` | Technical report on the base model ([PDF](paper/Drago-138M-technical-report.pdf); LaTeX source in `paper/manuscript/`) |
| `scripts/` | Lab tooling: state validation, gate signing, citation verification, metric export |

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                    # install dependencies
uv run pytest tests/                       # run the tests
uv run python scripts/lab/validate_state.py
```

Large jobs run as Kaggle notebooks (in each package's `notebooks/` folder). They read the Hugging Face
token from Kaggle Secrets (`HF_TOKEN`). Locally, keep the token in an env file **outside** the repo, and
never commit it.

## How the lab works

Drago is developed by an **agent-run research lab**: AI agent roles (literature surveyor, hypothesis panel,
research director, infrastructure engineer, experiment scientist, evaluation statistician, auditors and
others) working through a 10-stage research funnel, from literature review to a safety-gated release. The
human lab owners make the key decisions and do the native-speaker evaluation.

Rules the lab enforces:
- No model code until the evaluation and contamination checks are in place.
- Acceptance checks are written and sealed before a model is scored; results that miss them are reported,
  not explained away.
- Claim-grade results need multiple seeds and are reported with IQM and 95% bootstrap CIs.
- Every citation is live-verified, and the paper contains no hand-typed numbers.
- Failed hypotheses are recorded, never deleted.

The operating rules are in [CLAUDE.md](CLAUDE.md) and [GEMINI.md](GEMINI.md).

## Release

The code is public. Every release goes through a safety review first, and both model cards were re-checked and
updated on 2 Jan 2027 with the regurgitation probe result and a link to the report.

| Release | Licence | Status |
|---|---|---|
| [Drago-138M-chat-en](https://huggingface.co/williamboy868/Drago-138M-chat-en) (research preview, failed acceptance) | CC-BY-NC-4.0, because its Twi prompts were translated with NLLB-200, which is non-commercial | **Public** (1 Jan 2027) |
| [Drago-138M](https://huggingface.co/williamboy868/Drago-138M) base model | Apache-2.0 | **Public** (1 Jan 2027) |
| [Technical report (PDF)](paper/Drago-138M-technical-report.pdf) | | **Published in this repo** (2 Jan 2027); arXiv later |
| New Akan and code-switching evaluation sets | | Later, where source licences allow |

The training datasets stay private; each source's provenance is tracked so a release can be filtered.
Total compute so far is 96.5 logged GPU-hours on free Kaggle GPUs (83.8 for the base model, 12.7 for
instruction tuning), plus at most about 8.3 GPU-hours of smoke tests, crashed attempts and rehearsals that were not
logged. The regurgitation probe ran on CPU.

## Team

- **Williams Adusei**, co-founder of Niena Labs: project lead
- **Yaw Adomako**, co-founder of Niena Labs: collaborator

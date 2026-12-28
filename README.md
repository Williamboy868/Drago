# Drago

Drago is a small bilingual **English + Akan (Twi)** language model built by Niena Labs (Ghana). The base
model has 138M parameters and is sized to run on edge devices: a Raspberry Pi 5 with an NPU, laptops
with integrated GPUs, and phones. It is meant to write pure Twi when asked, and the English–Twi mix that
Ghanaians use every day when asked for that.

Most multilingual models see only a few million Akan tokens, mostly religious text. Drago treats Akan as a
first-class language. Its data comes from school curriculum, books, web text, Wikipedia and speech
transcripts, and a native speaker evaluates the model.

> **Status (25 Dec 2026):** the **138M base model is trained** (3.0B tokens) and has been through its
> acceptance tests. It is a research base model, not yet a working assistant (see *Results*). A combined
> **chat + tool-calling fine-tune** (RFC-0005) is being prepared: its training data is being generated on
> Kaggle now. The deadline for the model and the technical report is **9 January 2027**.

## Plan

| Phase | What it teaches | Status |
|---|---|---|
| **P1 pretraining** | English and Akan language competence | Done: base model `d138-main-a` |
| **P2 tool calling** | Calling any developer-defined tool, including unseen ones, in English, Twi and mixed Twi–English | In progress, combined with chat (RFC-0005) |
| **P3 chat** | Following instructions and holding a conversation | In progress, combined with P2 (RFC-0005) |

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
| W1: English and Akan held-out loss | PASS |
| W2: English grammar (BLiMP) and English held-out loss | PASS |
| W3: Twi held-out loss (non-religious text) | PASS. Fante: **not tested**, so no claim that the model works in Fante |
| W4: native-speaker fluency rating | **Not counted**: the rating checks did not meet their pre-set thresholds, so the score is reported but not used |
| W5: register control (pure vs mixed Twi) | Reported only |
| W6: broken generations | **FAIL**: 14 of 140 generations were broken, mostly repetition loops |

Because W4 and W6 did not pass, the base model is **not** described as a working model. A post-hoc decoding
study found that blocking repeated 4-grams removes most repetition loops; the model card will recommend it.

One data hypothesis failed and is on record: putting repeated, human-written Akan text into the final decay
phase of training made Twi held-out loss worse, not better (see `failed_hypotheses` in
[state/verification_state.yaml](state/verification_state.yaml)).

## Chat + tool fine-tune (RFC-0005, in progress)

One supervised fine-tune on the base model teaches both chat and tool calling:

- **Format:** tools are given as one JSON spec per line under `# Tools`; the model answers, asks a
  clarifying question, or emits a tool call; results come back in a tool-result turn.
- **Data (about 63k conversations):** public tool-calling and chat datasets (xLAM, ToolACE, Hermes, glaive,
  when2call, smoltalk, aya and others, each tagged by source), programmatic tool conversations, about
  3,000 English conversations written by **Qwen2.5-7B-Instruct** as a teacher, and Twi and mixed Twi–English
  versions made with **NLLB-200** translation and checked by a native speaker.
- **Training:** a learning-rate sweep of three runs, after a rehearsal on the 48M model, about 20 GPU-hours
  in all on Kaggle.
- **Acceptance:** sealed chat and tool test sets (S1–S5, T1–T4) built before training. The fine-tuned model
  ships only if its must-pass checks pass.

See [rfcs/RFC-0005.md](rfcs/RFC-0005.md) and its addenda, and [rfcs/P2_TOOL_CALLING_SCOPE.md](rfcs/P2_TOOL_CALLING_SCOPE.md).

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

Every Akan document is labelled by how much English it contains (pure, lightly mixed, mixed), which is what
lets the model be trained to produce pure Twi or mixed Twi on request. Akan is measured as two groups: Twi
(Asante + Akuapem pooled) and Fante.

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

- **English:** BLiMP (grammar), ARC-Easy (school science).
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
| `src/drago_sft/` | Chat + tool fine-tune: chat template, tool harness, data generation, training, Kaggle notebooks |
| `configs/` | Data, held-out, shard, model and training configs |
| `tests/` | Unit tests |
| `rfcs/` | Design documents (RFCs), addenda and rulings |
| `literature/` | Literature reviews, licence checks and verified references |
| `state/` | Lab state: decisions, task ledger, progress ledger |
| `eval_vault/`, `audits/` | Evaluation specs, rulings and integrity audits (access-restricted roles; test items are not committed) |
| `paper/` | Technical report (in preparation) |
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

The code is public. After a safety review we plan to release:
- the **138M base model** openly;
- the **chat + tool model** under a **non-commercial** licence (CC-BY-NC-4.0), because its Twi data was
  translated with NLLB-200, which is non-commercial;
- a technical report and, where source licences allow, the new Akan and code-switching evaluation sets.

The training datasets stay private; each source's provenance is tracked so a release can be filtered.

## Team

- **Williams**, co-founder of Niena Labs: project lead
- **Yaw Adomako**, co-founder of Niena Labs: collaborator

# Drago

Drago is a small bilingual **English + Akan** language model of about 140M parameters, built by Niena Labs
(Ghana). It covers the three major Akan varieties: Asante Twi, Akuapem Twi and Fante. It is meant to write
pure Twi when asked, and the English–Twi mix that Ghanaians use every day when asked for that. It is sized
to run on an edge device without a large GPU.

Most multilingual models see only a few million Akan tokens, mostly religious text. Drago treats Akan as a
first-class language: the data is curated from books, school curriculum, Bible translations, web text and
speech transcripts, and a native speaker evaluates the model.

> **Status:** research in progress. Data cleaning is finished and the evaluation suite is assembled. The
> tokenizer is being trained. The model plan (RFC-0003) and the data recipe (RFC-0002) are approved. The lab
> is in Stage 3 (evaluation calibration); no model code is written until that stage's gates pass.
> **No model weights exist yet.**

## Goals

Training follows a "developmental" curriculum in three phases:

| Phase | What it teaches | Exit persona |
|---|---|---|
| **P1 pretraining** | English and Akan language competence, plus fundamental maths | A Ghanaian high-school student |
| **P2 mid-training** | Tool calls, Python and shell scripting, and maths (taught by a teacher model) | |
| **P3 post-training** | Chat, long context (target 32K) and step-by-step reasoning | A strong college student |

Drago is meant to be capable within its domains, to get facts from retrieval (RAG) rather than memory, and to
say when it doesn't know. It is not a leaderboard model.

## Architecture (RFC-0003, approved)

The leading hypothesis is a **looped (recurrent-depth) transformer**: a prelude, a weight-shared core run
several times, and a coda. Looping keeps the weight file small, because the core's parameters are reused on
every pass. It is tested against a standard transformer at matched compute, with the success and kill
criteria fixed before any run. If the looped model loses, the full run trains a plain dense transformer of
the same size and cost.

| | Planned value |
|---|---|
| Parameters | about 139.6M unique |
| Shape | width 768; 4 prelude layers, 9 shared core layers run 2 or 3 times, 4 coda layers |
| Pretraining | about 3.0B tokens, context 2,048 |
| Framework | PyTorch, fp16 |
| Hardware | free Kaggle 2×T4 GPUs, within a 200 GPU-hour budget for the whole programme |
| Weight file | roughly 70 MB at 4-bit quantisation |

The first plan (RFC-0001) was a 500M model trained in JAX on TPUs. It was withdrawn before any run: on free
T4 GPUs its pretraining run alone was estimated at nearly twice the whole budget. The hour figures in the
new plan are estimates until a throughput test on a real T4 session confirms them.

See [rfcs/RFC-0003.md](rfcs/RFC-0003.md) for the design, the test plan and the budget,
[rfcs/RFC-0001-AMEND-002.md](rfcs/RFC-0001-AMEND-002.md) for the size options that were considered, and
[rfcs/RFC-0001.md](rfcs/RFC-0001.md) for the original design.

### Tokenizer

A byte-level BPE tokenizer with a 40,960-token vocabulary, so Akan letters such as ɛ and ɔ never become
unknown tokens. The first 512 ids are special tokens with fixed positions: `<|pad|>`, `<|bos|>`, `<|eos|>`,
the register tags `<|twi|>` (pure Twi) and `<|twi-en|>` (mixed Twi–English), and reserved slots for chat,
tools, reasoning and retrieval in the later phases. The code is in `src/drago_data/tok/` and trains from
[kaggle_tokenizer.ipynb](src/drago_data/notebooks/kaggle_tokenizer.ipynb).

## Data (RFC-0002, approved)

The P1 mix is English-dominant, with Akan and maths deliberately up-weighted. Code is 0% in P1; scripting
comes in P2.

The cleaned pool, as estimated token counts:

| | Tokens | Sources |
|---|---|---|
| English and maths | about 10.7B | FineWeb-Edu, FineMath, Cosmopedia |
| Akan, human-written ("gold") | about 13.2M | web text, books, school curriculum, human-transcribed speech |
| Akan, machine-transcribed ("silver") | about 30.8M | podcasts, health TV, Kumawood films |

Pretraining uses about 3.0B tokens of this. All the Akan text is used and repeated; the English is a subset.
Akan is about 4% of what the model sees with gold only, and about 14% if the silver tier is included.

Every Akan document is labelled by how much English it contains (pure, lightly mixed, mixed), which is what
lets the model be trained to produce pure Twi or mixed Twi on request.

Akan sources:
- Ministry of Education SHS curriculum materials (Asante, Akuapem, Fante).
- Internet Archive books, both public-domain and modern.
- Bible translations for every variety, capped at 10% of Akan tokens.
- FineWeb2 Twi and Fante web text.
- Human-transcribed speech corpora.
- Machine-transcribed speech, which is filtered and included only if it passes native-speaker scoring
  (scoring is in progress).

Twi tweet corpora are **evaluation only**.

See [rfcs/RFC-0002.md](rfcs/RFC-0002.md) for the mix, the repetition caps and the experimental arms.

### The data pipeline (`src/drago_data/`)

```
ingest → extract text (PDF) → Unicode NFC + Akan look-alike normalisation
→ language ID (GlotLID) → foreign-script line stripping → per-language quality filters
→ machine-translation-junk and PII filters → Bible-domain tagging + verse-number stripping
→ holdout routing → eval decontamination → exact, MinHash, chapter- and paragraph-level dedup
→ register tagging (share of English words) → parquet shards with provenance tags
```

Every document keeps its source, variety, licence and provenance tag, so any source can be removed later.
Dataset test splits are routed to holdout, and a leak guard checks that this happens. Text that overlaps an
evaluation set is removed with hashed n-gram blocklists, built from the benchmarks and from the held-out
splits.

The pipeline is CPU-only. It runs as a **Kaggle notebook**
([src/drago_data/notebooks/kaggle_data_pipeline.ipynb](src/drago_data/notebooks/kaggle_data_pipeline.ipynb))
or on Modal, and writes to a private Hugging Face dataset repo. Runs resume across sessions from state
stored on the Hub.

| Run group | Sources |
|---|---|
| `a` | Akan text and human-transcribed speech |
| `b` | Machine-transcribed ("silver") speech |
| `c` | English and maths |

## Evaluation

The suite is built before any model code, with locked dev and test splits:

- **English:** BLiMP (grammar), ARC-Easy (school science), GSM8K (maths word problems).
- **Akan:** a new benchmark built from BECE Asante Twi exam papers, plus AfriMGSM, AfriMMLU, MAFAND news
  text, and the AfriSenti and AsanteTwiSenti tweet sets for informal and code-switched Twi.
- **Register control:** an automatic measure of how much English the model produces when asked for pure Twi
  and when asked for a mix.
- **Held-out loss** on English, maths and each Akan variety, with religious and non-religious text scored
  separately.
- **Native-speaker ratings** for fluency and purity.

Test items are kept out of this repository.

## Repository layout

| Path | Contents |
|---|---|
| `src/drago_data/` | Data pipeline and tokenizer (see [DESIGN.md](src/drago_data/DESIGN.md)) |
| `configs/data/` | Pipeline, filter, dedup, normalisation, tokenizer and source configs |
| `tests/` | Unit tests |
| `rfcs/` | Design documents (RFCs) and hypothesis tournament results |
| `literature/` | Systematic literature reviews, gap matrices and verified references |
| `state/` | Lab state: decisions, task ledger, progress ledger, data-source manifests |
| `eval_vault/`, `audits/` | Evaluation suite, results and integrity audits (access-restricted roles; test items are not committed) |
| `paper/` | Technical report (later stages) |
| `scripts/` | Lab tooling: state validation, gate signing, citation verification |
| `docs/` | Applications and archived plans |

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                    # install dependencies
uv run pytest tests/                       # run the tests
uv run python scripts/lab/validate_state.py

# Build the code bundle to upload to Kaggle (written to dist/)
uv run python -m drago_data bundle
```

Push the recipe to the Hugging Face repo. The token comes from an env file kept **outside** the repo:

```bash
uv run --env-file "$HOME/.drago.env" python -m drago_data push-recipe --hub-repo <org>/<private-dataset-repo>
```

Never commit tokens. On Kaggle, supply `HF_TOKEN` through Kaggle Secrets.

## How the lab works

Drago is developed by an **agent-run research lab**: a set of AI agent roles (literature surveyor, hypothesis
panel, research director, infrastructure engineer, experiment scientist, evaluation statistician, auditors and
others) working through a 10-stage research funnel. The stages run from literature review and hypothesis
tournaments through calibrated evaluation, de-risking sprints and multi-seed experiments, to review and a
safety-gated release. The human lab owners make the key decisions and do native-speaker evaluation.

Rules the lab enforces:
- No model code until evaluation noise and contamination are calibrated.
- Claim-grade results need at least 10 seeds and are reported with IQM and 95% bootstrap CIs.
- Every citation is live-verified.
- No hand-typed numbers in the paper.
- Failed hypotheses are recorded, never deleted.

The operating rules are in [CLAUDE.md](CLAUDE.md) and [GEMINI.md](GEMINI.md), and the full blueprint is in
`Autonomous AI Research Lab — Harness-Agnostic Implementation Plan.md`.

## Release

The repository and datasets are private for now. We plan to openly release the weights, code, a technical
report and the new Akan and code-switching evaluation sets after a safety review, wherever source licences
permit. Each source's provenance is tracked so the release can be filtered.

## Team

- **Williams**, co-founder of Niena Labs: project lead 
- **Yaw Adomako**, co-founder of Niena Labs: collaborator

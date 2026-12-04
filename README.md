# Drago

Drago is a bilingual **English + Akan** language model of about 500M parameters, built by Niena Labs (Ghana).
It covers the three major Akan varieties: Asante Twi, Akuapem Twi and Fante. It also handles the
English–Twi code-switching that Ghanaians use every day.

Most multilingual models see only a few million Akan tokens, mostly religious text. Drago treats Akan as a
first-class language: the data is curated from books, school curriculum, Bible translations, web text and
speech transcripts, and a native speaker evaluates the model.

> **Status:** research in progress. Stage 2: the architecture is approved and the data recipe is in draft.
> The data pipeline is running. **No model weights exist yet.**

## Goals

Training follows a "developmental" curriculum in three phases:

| Phase | What it teaches | Exit persona |
|---|---|---|
| **P1 pretraining** | English and Akan language competence, plus fundamental maths | A Ghanaian high-school student |
| **P2 mid-training** | Tool calls, Python and shell scripting, and maths (taught by a teacher model) | |
| **P3 post-training** | Chat, long context (target 32K) and step-by-step reasoning | A strong college student |

Drago is meant to be capable within its domains, to get facts from retrieval (RAG) rather than memory, and to
say when it doesn't know. It is not a leaderboard model.

## Architecture (RFC-0001, approved)

The leading hypothesis is a **looped (recurrent-depth) transformer**: a prelude, a weight-shared core run
several times, and a coda. This is tested against a standard transformer at matched compute. If the looped
model loses, the lab falls back to a looped MoE, then to a standard dense transformer.

See [rfcs/RFC-0001.md](rfcs/RFC-0001.md) for the full design and the pre-registered kill criteria.

## Data (RFC-0002, draft)

The P1 mix is English-dominant, with Akan and maths deliberately up-weighted. The draft gives English about
90% (FineWeb-Edu), maths about 6% (FineMath) and Akan about 4%, rising in the final training phase. Code is
0% in P1; scripting comes in P2.

Akan sources:
- Ministry of Education SHS curriculum materials (Asante, Akuapem, Fante).
- Internet Archive books, both public-domain and modern.
- Bible translations for every variety, capped at 10% of Akan tokens.
- FineWeb2 Twi and Fante web text.
- Human-transcribed speech corpora.
- Machine-transcribed speech, which is filtered and included only if it passes native-speaker scoring.

Twi tweet corpora are **evaluation only**.

See [rfcs/RFC-0002.md](rfcs/RFC-0002.md) for the mix, the repetition caps and the experimental arms.

### The data pipeline (`src/drago_data/`)

```
ingest → extract text (PDF) → Unicode NFC + Akan look-alike normalisation
→ language ID (GlotLID) → foreign-script line stripping → per-language quality filters
→ machine-translation-junk and PII filters → Bible-domain tagging + verse-number stripping
→ exact, MinHash, chapter- and paragraph-level dedup → eval decontamination → holdout routing
→ parquet shards with provenance tags
```

Every document keeps its source, variety, licence and provenance tag, so any source can be removed later.
Dataset test splits are routed to holdout, and a leak guard checks that this happens.

The pipeline is CPU-only. It runs as a **Kaggle notebook**
([src/drago_data/notebooks/kaggle_data_pipeline.ipynb](src/drago_data/notebooks/kaggle_data_pipeline.ipynb))
or on Modal, and writes to a private Hugging Face dataset repo. Runs resume across sessions from state
stored on the Hub.

| Run group | Sources |
|---|---|
| `a` | Akan text and human-transcribed speech |
| `b` | Machine-transcribed ("silver") speech |
| `c` | English and maths |

## Repository layout

| Path | Contents |
|---|---|
| `src/drago_data/` | Data pipeline (see [DESIGN.md](src/drago_data/DESIGN.md)) |
| `configs/data/` | Pipeline, filter, dedup, normalisation and source configs |
| `tests/` | Unit tests |
| `rfcs/` | Design documents (RFCs) and hypothesis tournament results |
| `literature/` | Systematic literature reviews, gap matrices and verified references |
| `state/` | Lab state: decisions, task ledger, progress ledger, data-source manifests |
| `eval_vault/`, `audits/` | Evaluation results and integrity audits (access-restricted roles) |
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

- **Williams**, co-founder of Niena Labs: project lead and native Akan speaker
- **Yaw Adomako**, co-founder of Niena Labs: collaborator

# TPU Research Cloud application: draft project description

Fill in your name, email, organisation and country directly on the form at
https://sites.research.google/trc/. They are not stored here. Edit the text below as you see fit.

---

## Project title
Drago: a small open bilingual English–Akan language model trained with a developmental curriculum

## Summary
Akan (Twi and Fante) is the most widely spoken language family in Ghana. It has millions of speakers,
yet almost no capable language models exist for it. Most "multilingual" models see only a few million
Akan tokens, often only religious text, and they handle the English–Twi code-switching that Ghanaians
use every day poorly.

Drago is a ~500M-parameter bilingual English + Akan language model. It covers all three major
varieties (Asante Twi, Akuapem Twi and Fante), and it is trained from scratch with a human-like
developmental curriculum:
1. Pretraining on cleaned English web text, school-level mathematics and all the Akan text we can
   assemble (books, school curriculum materials, Bible translations, web text).
2. Mid-training for tool use, Python and shell scripting, and mathematics.
3. Post-training for chat, long context (up to 32K) and step-by-step reasoning.

The model is meant to be fluent and capable within its domains, and to rely on retrieval rather than
memorised facts.

## Research questions
- **Looped / recurrent-depth transformers at small scale.** Does a weight-shared looped core
  (4-layer prelude, 9-layer shared core run 2–3 times, 4-layer coda) beat a standard transformer at
  matched compute for a low-resource language?
- **Can test-time loop scaling serve as a cheap "thinking" mechanism for a small model?**
- **Data mixing under extreme scarcity.** What are the best up-sampling and repetition limits for
  ~10–30M tokens of Akan inside a ~10B-token English-dominant mixture? Does a staged "developmental"
  curriculum beat a shuffled one?
- **Tokenisation for Akan.** How should a tokenizer handle Akan's special characters (ɛ, ɔ) and the
  look-alike characters found in real-world text?
- **Evaluation.** Which code-switching and Akan-variety evaluations are needed? Our evaluation is
  pre-registered and multi-seed, with native-speaker judgement.

## Why TPUs
Today the project runs only on free-tier Kaggle and Colab accelerators. These have weekly quotas and
9–12-hour session limits, which puts the full program at roughly 5–8 months of wall-clock time.

The codebase is being built in JAX (Flax/Optax/Orbax), targeting TPU from the start. Our compute plan:

| Phase | Compute |
|---|---|
| Proxy-scale de-risking sprints (≥10 seeds per arm) | ~40 TPU-hours |
| Main pretraining run (~10B tokens) | ~100–170 TPU-hours |
| Post-training | ~60 TPU-hours |

TRC access would let us run the claim-grade multi-seed experiments properly instead of cutting seeds.
It would also turn a months-long, session-fragmented schedule into weeks.

## Openness and publication
- We plan to publish a technical report covering:
  - the methods and pre-registered hypotheses, including negative results;
  - the multi-seed evaluation, reported with confidence intervals;
  - the new Akan and code-switching evaluation sets, where licensing permits.
- Weights and code are planned for open release after a safety review.
- We will acknowledge TRC in all outputs and share feedback on the JAX-on-TPU experience.

## Team
Williams, co-founder of Niena Labs (Ghana) and a native Akan speaker, leads the project.
Collaborator: Yaw Adomako, co-founder of Niena Labs.

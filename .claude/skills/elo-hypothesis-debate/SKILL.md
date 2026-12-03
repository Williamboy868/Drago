---
name: elo-hypothesis-debate
description: Six-pass Co-Scientist-style hypothesis tournament (Generation, Proximity, Reflection, Elo Ranking, Evolution, Meta-Review). Use for Stage 2 ideation.
user-invocable: false
---

# Elo Hypothesis Tournament SOP

## Pass 1: Generation
Produce 6–10 candidates, each from a named persona. Each candidate: one-sentence hypothesis,
mechanism, baseline, predicted effect (metric + size), proxy-scale test, est. cost.

## Pass 2: Proximity
Pairwise similarity by mechanism + targeted metric. Merge candidates that would be falsified by the
same experiment. Record clusters.

## Pass 3: Reflection
For each candidate: supporting / contradicting evidence (cite `literature/raw_refs.bib` keys only),
novelty vs. `agentrxiv/` and `failed_hypotheses`, feasibility within the budget. Drop refuted ones.

## Pass 4: Elo ranking
Round-robin (or Swiss for > 8) head-to-head debates. Judge criteria, in order: falsifiability,
expected information gain per GPU-hour, effect-size plausibility, risk of confounding.
Elo: start 1200, K = 32, `E_a = 1 / (1 + 10^((R_b - R_a)/400))`, `R_a' = R_a + K (S_a - E_a)`.
Log every match to `rfcs/candidates/elo_log.json`: `{a, b, winner, rationale, ratings_after}`.

## Pass 5: Evolution
Recombine/strengthen the top 3 (combine mechanisms only when the experiment can still attribute the effect).
Re-rank the evolved variants against the originals.

## Pass 6: Meta-review
Write top 2–3 as `rfcs/candidates/CAND-XXX.md` with: Elo, hypothesis, H0/H1, baseline,
min. effect size, HP classification draft, proxy validation plan, kill criteria, compute, citations.

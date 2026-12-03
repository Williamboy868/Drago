---
name: codec-contamination
description: Benchmark quality and data-contamination audit SOP - n-gram overlap, Min-K%++ and CoDeC-style likelihood-drop scoring, Epoch AI benchmark defect rubric. Use at Stage 3 before any method code.
user-invocable: false
---

# Contamination & Benchmark Quality SOP

## A. Exact overlap (training corpus vs. eval sets)
- Normalise (lowercase, collapse whitespace, strip punctuation); 13-gram overlap per eval item against
  the training-corpus manifest (Bloom filter / suffix array for large corpora).
- Report the contaminated-item fraction per benchmark; items with any 13-gram hit are listed in
  `eval_vault/contamination/overlap_<bench>.json`. Report scores on the clean subset as well.

## B. Membership-inference signals on reference models
- **Min-K%++**: per-item normalised log-likelihood over the lowest-k% tokens; compare against
  paraphrased / post-cutoff control items.
- **CoDeC-style likelihood drop**: measure how in-context examples change the item likelihood; a large
  confidence drop indicates memorisation. Flag benchmark scores > 80%.

## C. Benchmark quality rubric (Epoch-style)
Sample >= 50 items per benchmark and check: wrong/ambiguous labels, broken formatting, answer leakage
in the prompt, version drift vs. the published scores. Task-defect rate must be < 20%.
Elicitation: identical prompt templates, few-shot seeds and decoding for every model compared.

## Output
`eval_vault/gates/stage_3_contamination_clear.json` (schema `audits/schemas/gate_verdict.schema.json`):
`{gate, hypothesis_id, verdict: "PASS|FAIL", signed_by: "evaluation-statistician", evidence: [...],
details: {benchmarks: [{name, version, overlap_frac, mink_flag, codec_score, defect_rate, verdict}]}, generated_at}`.
Any FAIL → Arc A: hard block until the split or metric is repaired.

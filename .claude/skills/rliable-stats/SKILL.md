---
name: rliable-stats
description: Multi-seed statistics SOP - IQM, 95% stratified bootstrap CIs, performance profiles, probability of improvement, optimality gap, signed JSON export. Use for Stage 3 noise floor and Stage 6 claim-grade evaluation.
user-invocable: false
---

# rliable Statistics SOP

## Inputs
Score matrix per method: shape `(n_seeds, n_tasks)`, normalised per task (state the normalisation).

## Procedure
```python
from rliable import library as rly, metrics
import numpy as np
scores = {"baseline": base_mat, "candidate": cand_mat}
agg = lambda x: np.array([metrics.aggregate_iqm(x), metrics.aggregate_mean(x),
                          metrics.aggregate_median(x), metrics.aggregate_optimality_gap(x)])
point, ci = rly.get_interval_estimates(scores, agg, reps=50000)          # stratified bootstrap
poi, poi_ci = rly.get_interval_estimates({"cand,base": (cand_mat, base_mat)},
                                         metrics.probability_of_improvement, reps=2000)
```
(Install `rliable` in the eval environment only. If unavailable, implement a stratified bootstrap
by resampling seeds within each task, 50k reps, percentile CIs.)

## Requirements
- >= 10 seeds for claim-grade (or the RFC's pre-registered substitute); >= 5 for the Stage 3 noise floor.
- Seeds are fixed before running; never drop or re-run individual seeds.
- Report IQM + 95% CI, probability of improvement + CI, performance profiles.
- Claim "improvement" only if the CI of the IQM difference excludes 0 AND exceeds the noise floor.

## Export → `eval_vault/results_canonical.json`
Fields: `schema_version, hypothesis_id, git_sha, checkpoints{name: sha256}, seeds[], tasks[],
metrics{method: {iqm, iqm_ci_low, iqm_ci_high, mean, ...}}, probability_of_improvement{...},
generated_at, signed_by: "evaluation-statistician"`. Validate against
`audits/schemas/results_canonical.schema.json`.

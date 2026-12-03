# eval_vault/ (AIR-GAPPED evaluation plane)

Writer: **evaluation-statistician only** (enforced by scripts/hooks/policy_gate.py).
Other roles may read only aggregate outputs (`results_canonical.json`, `gates/`, `noise_floor.json`,
`MANIFEST.json`). `splits/`, `graders/`, `contamination/` are visible to evaluation-statistician only.
Pod C roles cannot read anything here.

| Path | Content |
|---|---|
| `eval_spec.yaml` | Frozen eval suite: benchmarks, versions, prompts, few-shot seeds, decoding |
| `MANIFEST.json` | SHA-256 of every locked split |
| `splits/` | Immutable held-out splits |
| `graders/` | Scoring code |
| `contamination/` | Overlap / Min-K%++ / CoDeC reports |
| `noise_floor.json` | Baseline >=5-seed noise floor (Stage 3) |
| `gates/` | Gate verdict artifacts (`audits/schemas/gate_verdict.schema.json`) |
| `results_canonical.json` | Claim-grade results (`audits/schemas/results_canonical.schema.json`) |

Hook-level isolation is a policy layer, not a sandbox. For real air-gapping, run evaluation in a
separate container/VM with only this directory and read-only checkpoints mounted.

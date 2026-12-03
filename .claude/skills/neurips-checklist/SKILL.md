---
name: neurips-checklist
description: NeurIPS Paper Checklist SOP - all 16 items, failed-run compute accounting, archive readiness. Use at Stage 8 (author) and Stage 9 (reviewer).
user-invocable: false
---

# NeurIPS Paper Checklist SOP

Answer each item Yes / No / NA with a justification and a section pointer, in `paper/manuscript/checklist.tex`:
1. Claims match the contributions and results
2. Limitations discussed
3. Theory: assumptions and complete proofs
4. Experimental result reproducibility (all information needed)
5. Open access to data and code
6. Experimental setting/details (splits, HPs, how they were chosen)
7. Statistical significance (error bars, CIs, how computed, number of seeds)
8. Compute resources: per-run hardware/time AND total, **including failed and preliminary runs**
9. Code of Ethics compliance
10. Broader impacts (positive and negative)
11. Safeguards for high-risk-of-misuse releases (model weights, scraped data)
12. Licenses for existing assets (datasets, models, code)
13. New assets documented
14. Crowdsourcing / human subjects
15. IRB approvals
16. Declaration of LLM usage (this lab is agent-run: describe it)

## Compute accounting
Sum GPU-hours from every `experiments/**/run_log.jsonl` (all statuses) plus the eval runs; report
in the paper by stage. Mismatch with `state/verification_state.yaml` budget spend is a reviewer finding.

## Archive readiness
Code tagged, `uv.lock` committed, configs + data manifest hashes recorded, Software Heritage snapshot
requested at Stage 10.

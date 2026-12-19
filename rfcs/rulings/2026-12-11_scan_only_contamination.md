# Ruling 2026-12-11: scan-only 8-gram hits on 23 test items (shard set s1)

Author: research-director. Status: ruling. It amends the plan in one place only (S3-LR sequencing, point 4 below). It signs no gate.

**Basis.** My role file bars me from `eval_vault/`, so I did not open `eval_vault/contamination/scan_only_judgement_s1.json`, `NOISE_FLOOR_PLAN.md` or `CONTAMINATION_PLAN.md`. This ruling rests on the orchestrator's summary of them and on `state/task_ledger.md` (entries of 2026-12-11). It holds only if that summary is accurate. The evaluation-statistician should confirm it.

## Facts relied on

- The registered 13-gram scan passed: 253/253 s1 shards, 5.02B tokens, 0 hits on all 21 lists. The held-out sets are confirmed.
- The scan-only 8-gram and masked lists flag 23 test items: arc_easy 19 (0.65%), afrimmlu_twi 2 (0.35%), asantetwisenti 2 (0.10%). Each item matched only 1-5 rare 8-grams. The statistician reads them as most likely shared phrases, not copies. No dev item is affected.
- None of the three test sets is a decision endpoint in RFC-0003 or RFC-0002. The RFC-0003 endpoints are E1 (held-out loss on val/test of the carved held-out sets) and E2 (reasoning primitives). Code-switched loss uses the AsanteTwiSenti **dev** split only (RFC-0003 §3.3 and §6.5 ruling 9; RFC-0002 §0.10). The pre-registered H7 test is therefore not exposed to these items. Exposure is limited to reported benchmark numbers, the later phase gates and comparison with published results.

## Decision

1. **Keep the current plan, A1-A4.** Locate the training documents behind the 23 items (A2), pin a skip list (A3) and skip those documents in the loader (A4) before S3-NF. Report every benchmark on the full official test set and on the clean subset (A1).
2. **Reject the alternative.** The 23 items stay in the scored test sets. The plan is not amended to drop them.
3. **"Both" means A1 + A4, not item-dropping + A4.** The clean-subset report already gives the "items dropped" view as a secondary number. Removing the items from the primary score would add nothing and would cost comparability.

## Reasons

1. **Comparability.** For arc_easy, AfriMMLU-Twi and AsanteTwiSenti, published numbers use the full official test sets. A primary score on a 23-item-short set cannot be compared with them, and every table would need a footnote. Under A1 the full set stays primary and the clean subset sits next to it.
2. **Invariant 8 needs a measurement, and A1 supplies it.** The full-minus-clean difference shows directly whether the flagged items score better than the rest. Dropping the items would delete that check. There is also a hard ceiling: even if every flagged item flipped from wrong to right, accuracy could rise by at most 0.65 pp (arc_easy), 0.35 pp (afrimmlu_twi) or 0.10 pp (asantetwisenti). The statistician reports this ceiling with each score. With 2 items, the afrimmlu_twi and asantetwisenti clean-subset differences are reported but not tested.
3. **Removing the source is cheap, and only cheap now.** A2 costs about 1.5-3 h of free Kaggle CPU and one human-run notebook, which is already built. Losing at most 128 documents out of 5.02B tokens has no measurable cost. The timing is what decides it. PA-6 condition 2 (RFC-0003 §6.4) requires the same data order in every arm. Skipping documents after S3-NF would break that condition and force either a 2.2 h charged bridge check or a full 11.2 h D-P re-run. Before S3-NF it costs nothing on the GPU.
4. **The locate scan also produces evidence.** Right now "shared phrases, not copies" is an inference from match counts. A2 shows the actual documents. If any of them is a real copy of an item (for example a page of ARC questions), that is a blocklist gap. It must be found before claim-grade runs, not after a good result turns up.
5. **The delay is small.** The GPU smoke test is not blocked, and A2 is a CPU job that can run alongside it. The noise floor already waits on the human's go-ahead (>8 GPU-h).

## What changes, in which plan

| Plan | Change |
|---|---|
| `eval_vault/CONTAMINATION_PLAN.md` (statistician) | No change of method. The statistician records this ruling as the basis for A1-A4, and adds the worst-case ceiling (flagged items / N) to the Stage 6 reporting rule |
| RFC-0003 §6.3 / §6.4 | (a) **S3-LR may start before A4.** It chooses a learning rate on the val split only, it is not reused as the D-P control, and dropping at most 128 documents from 5.02B tokens cannot move that choice. The statistician may veto this, because the statistician owns the Stage 3 gate. (b) **S3-NF may not start before A4 is in place and verified.** (c) The pinned skip list, with its SHA-256, becomes part of the fixed data-order condition (PA-6 condition 2). Every arm uses it: S3-NF, H-LR, H-L, H-T, H-F, ablations, S89 and P1 on s1. Any later change to it triggers PA-6 condition 6 (bridge check) |
| Task DAG (orchestrator) | A2 runs alongside the smoke test. The S3-NF go-ahead request to the human states that A4 is done |

## Pre-registered contingencies (fixed now, before the locate results)

- **A2 locates more than 128 documents.** Do not raise the cap quietly. The statistician reports the count and the type of documents. If the total is under 0.01% of tokens, the director rules on a cap raise. If it is over, the director rules on a re-shard. In both cases S3-NF waits.
- **A2 finds a real copy of an item.** The statistician treats it as a blocklist defect. The fix extends to every item from the same source page or dataset, and the statistician re-judges before A3 is pinned.
- **A2 cannot run within 3 days of the S3-NF go-ahead (no human time).** It escalates to me. I will not drop the doc-skip step to save time. The alternative is to wait, and waiting costs no GPU-hours.

## Who does what

| # | Action | Owner |
|---|---|---|
| 1 | Run `dist/kaggle_locate_scan.ipynb` on Kaggle CPU (A2), alongside the GPU smoke test if quota allows; return the send-back block | human |
| 2 | Pin the skip list of at most 128 documents with its SHA-256 (A3); apply the contingencies above; confirm the "Basis" summary of this ruling | evaluation-statistician |
| 3 | Make the loader skip the pinned documents with no re-shard, add a test, and record the skip-list SHA in the run-info data-order fingerprint (A4) | systems-infra-engineer |
| 4 | Full and clean-subset reporting with the worst-case ceiling, at Stage 6 and in every benchmark table (A1) | evaluation-statistician |
| 5 | Update the task ledger and DAG; allow S3-LR before A4 unless the statistician vetoes; hold S3-NF until A4 is verified; log this ruling in `state/verification_state.yaml` | program-orchestrator |

Overlap with `failed_hypotheses`: none. This is a data-hygiene ruling, not a hypothesis.

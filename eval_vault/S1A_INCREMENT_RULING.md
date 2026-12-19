# Statistician ruling: Akan increment s1a and the s1 runs before 19 Dec (2026-12-17)

Basis: human decisions 2026-12-17 (Option A approved; add the RFC-0002 Akan sources; machine-generated sets excluded), `heldout_confirmation.json`, `NOISE_FLOOR_PLAN.md`, `CONTAMINATION_PLAN.md`, `FOUR_WEEK_RULING.md`, `mafand_en_twi/SPLIT.md`, `state/handoff/speed_s1/README.txt`. The orchestrator reports that 30 Kaggle GPU-h expire on Sat 19 Dec and that s1a cannot be on the hub before then. No Drago model has been scored. This ruling signs no gate. [E] means an estimate.

## 1. Held-out sets and eval overlap
- **The increment method is accepted. The held-out sets stay FROZEN** (manifest f6dbce77..., files b15f257e..., the 12 read-time drops). Nothing is redrawn. The direction is fixed: when an s1a document collides with a held-out document or an eval item, **the s1a document is dropped and the held-out or eval item stays**.
- **Known limit, to be stated in the paper.** Blocks T and F measure the s1 source mix. Wikipedia, storybook and MADLAD text gets no held-out share, so W3 and E1 do not measure the new registers. No new held-out set is carved, because W3 is frozen.
- **MAFAND train: EXCLUDED from s1a.** `mafand_en_twi/SPLIT.md` rule 6 applies. The train, dev and test splits come from the same Ghanaian news sentences in article order, probably from the same outlets and period (unverified). Two problems follow:
  - Adjacent sentences of one article share names and events, and a 13-gram scan does not catch that.
  - 186 of the Twi sentences are too short to have a 13-gram, and 41 have no 8-gram coverage either.
  - Training on MAFAND train turns the only out-of-domain human-translated Twi news set into an in-domain one. The gain is about 0.1-0.15M Twi tokens [E], under 2% of the 8.27M gold tokens. The cost is too high for that gain.
  - **If the human overrides this,** `mafand_en_twi` becomes in-domain and report-only. It leaves the CAP-TW evidence and supports no statement about Twi.
- **Other parallel corpora (GhanaNLP, Azunre), Wikipedia, storybooks, MADLAD, Goldfish, Glot500, GlotSparse: allowed**, subject to the checks in section 3.
  - BECE is protected at 13-grams on its passages (137), its items and its page streams. Storybook folk tales (Ananse) are the most likely overlap with BECE Paper 2 passages.
  - AfriMMLU-Twi global-facts and geography items are the most likely overlap with Wikipedia.
  - Any hit removes the s1a document. Eval items are never dropped for s1a.
  - Exclude any text from the FLORES-200 dev or devtest sets, and any machine-translated or generated set (ghanaopenai, or any card that says machine-translated).

## 2. Noise floor, LR grid and the 48M safety net: run on s1 NOW
**Decision: all 48M science stays on frozen s1. Only the 138M product run uses s1 + s1a.**

Runs that may start on s1 now, in this fixed order, with the s1 bundle, skip list 8bee05bb and the s1 data-order fingerprint:

| Order | Run | Est. |
|---|---|---|
| 1 | S3-LR, 3 x 0.1B (+2 re-centre runs if the winner is at an edge) | about 2 h |
| 2 | Seed 1101, 0.4B: safety net, NF seed and G4 contamination run in one | about 2 h |
| 3 | S3-NF seeds 1102 to 1110, in order | about 17 h |
| 4 (optional) | 138M LR check, 3 x 0.03B | about 1.5 h |

The total is about 21-23 h and fits the 30 h. The block is over 8 GPU-h and goes past the 20 h discovery line (21.0 h), so it needs the human's explicit go-ahead. Seeds that do not finish by Saturday continue next week, in order, on the same bundle, manifest and GPU type. No seed is dropped or re-run.

**Why these runs stay valid when the main run is on s1 + s1a:**
1. The noise floor serves contrasts between 48M arms: H6, H5, and the deferred looped test. Reuse condition 3 (same shard manifest) holds as long as those arms also run on s1 alone.
   - **Rule:** any 48M arm that uses `noise_floor.json` runs on the s1 manifest 50959f34 with the s1 fingerprint.
   - An arm on s1 + s1a cannot use this noise floor. It needs its own block, about 18.5 h charged at the measured speed (corrected 2026-12-19; this line first said about 5 h).
2. The 138M run is never compared through the noise floor. W2 and W3 compare two single runs with document-bootstrap intervals (`FOUR_WEEK_RULING.md` section 2).
   - They now also differ in data: the 138M run has more Akan. W3 was already weak, and this makes it weaker.
   - Wording: "138M on s1 + s1a vs 48M on s1". No statement credits size or data for a difference.
3. **LR.**
   - The 48M winner is used only by 48M runs on s1, so it is valid as it stands.
   - The 138M LR check measures a learning rate, not a data effect. An Akan-only increment of a few percent of tokens cannot move a 3-point log grid, so it may run on s1.
4. **G4 on seed 1101 (s1) counts for `stage_3_contamination_clear`.**
   - s1a gets no behavioural check of its own. It is covered by the n-gram scans of section 3 and by the mandatory repeat of section 6 on the final 138M model, before any of its scores is reported (`FOUR_WEEK_RULING.md` section 1, condition 2).
   - The gate artifact lists the evidence for s1 and s1a separately.

**Cost:**
- **Run now:** 0 days of slip and 0 extra GPU-h.
- **Wait for s1 + s1a:**
  - The 30 h expire unused.
  - The LR grid, the safety net and the G4 judgement are serialised after s1a acceptance, adding about 1.5-2 days to the main-run start [E].
  - The 9 NF seeds (about 17 h) then compete with the main run for next week's quota and very likely do not fit before 9 Jan, so `stage_3_eval_noise_calibrated` stays PENDING.
- **Waiting is rejected.**

## 3. s1a acceptance checks (all must be reported; any FAIL blocks use)
| # | Check | Pass threshold |
|---|---|---|
| S1 | Provenance manifest per source: id, revision, commit or dump date, URL, licence tag, docs, bytes, tokenizer-v0 tokens (tokenizer sha aeba3fe9...) | Complete for every source. MAFAND (all splits), FLORES and machine-generated sets absent |
| S2 | Same Akan pipeline as s1: same normaliser config sha, language ID, quality and length filters, register and religious tags; filter report per source (dropped, cut, characters removed) | Config shas equal to s1. Per-source report present |
| S3 | Akan only | 0 documents carry the English side of a parallel pair. Share of documents above the s1 Akan English-word threshold is reported per source |
| S4 | Exact dedup (normalised sha256) vs s1 train, s1 held-out (val + test, after drops) and within s1a | 0 exact matches remain. Counts removed are reported per target |
| S5 | Near-dup vs s1 train, same MinHash parameters as s1 | Flagged s1a documents removed. Count reported |
| S6 | `heldout_neardup_scan.py`, same version and parameters as `state/handoff/neardup_s1`, s1a vs held-out | Control exact_pairs reproduced. After removal, **0 held-out documents flagged**. The pre-removal count is reported per held-out source; more than 5 from one source comes to me before acceptance |
| S7 | `verify_scan.py` v1.1.0 (tool sha recorded) on all s1a shards, 21 plain 13-gram lists | **0 positions** on every list. Coverage 100%, 0 sha mismatches, list shas equal to the frozen lists |
| S8 | 8-gram and masked scan-only lists on s1a | `verify_scan_report.json` filed. I judge it with `judge_scan_only.py`. Every judged hit on a dev or test item removes the s1a document **at build time** |
| S9 | s1 untouched | s1 train manifest 50959f34, held-out manifest f6dbce77, files b15f257e, skip list 8bee05bb and KD6 numbers all byte-identical |
| S10 | Net yield | Net new tokens after S4-S8, reported per source with the religious share. No threshold from me. Under about 0.5M net new tokens the slip is probably not worth it [E]: the director and the human decide |

## 4. Data-order fingerprint and skip list
- **48M arms:** the fingerprint is unchanged and byte-identical to the one of seed 1101. The loader refuses s1a shards in any run tagged S3-LR, S3-NF or a 48M arm.
- **Main run:** a new fingerprint version. It adds the s1a manifest sha, the s1a source list, the s1a stratum weights, and the recomputed `excluded_strata` and epoch table for s1 + s1a.
  - The 2,049-token tiny-stratum rule and the epoch cap of 16 (overshoot reported) apply to s1a strata.
  - s1a sources are separate strata, so their realised token share is reportable.
- **Skip list:**
  - s1 stays 8bee05bb, unchanged, and is applied to the s1 shards in the main run.
  - s1a gets **no skip list**, because every hit is removed at build time (S8). Its fingerprint field holds "none" so it cannot be confused with a missing file.
- **Held-out:** confirmation is extended to s1 + s1a by an addendum to `heldout_confirmation.json` once S4, S6, S7 and S9 pass. The held-out sets themselves do not change.

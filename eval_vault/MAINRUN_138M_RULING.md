# Statistician ruling: 138M main run on s1 + s1a (2026-12-18)

Answers the infra proposals relayed by the orchestrator on 2026-12-18. Builds on `S1A_INCREMENT_RULING.md`. No model scored; signs no gate. [E] = estimate.

## 1. s1a weighting
**Not all s1a is "human-written".** In the lab, gold means human-written. Web-crawled Akan can hold machine-translated, templated or bot text that nobody has checked, and 16 epochs would multiply any such defect 16 times. Every s1a source still enters as a gold-tier stratum for the loader, since C1 reads gold only and silver means speech transcripts. They get two different caps:

| Class | Sources | Epoch cap | Paper label |
|---|---|---|---|
| s1a-curated | GlotStoryBook (African Storybook twi/fat), GhanaNLP Twi side, PolyNews twi, Twi Wikipedia **after the stub filter below** | 16 (as s1 gold non-religious) | human-written, curated |
| s1a-web | MADLAD-400 ak clean, Goldfish twi_latn, Glot500 twi/aka, GlotSparse twi/fat | **4** | web-crawled Akan, authorship unverified |

- **Religious.** Any document the s1 religious tagger marks, or any source whose manifest domain is religious, follows the religious rules: 8 epochs, and religious text at most 10% of Akan in every phase. This includes the JW- or Bible-derived share of Goldfish (NLLB) and Glot500.
  - Run the tagger on every s1a document. Do not rely on the manifest domain alone.
  - JW-derived text must carry the tag, because tagged sources must be removable before any public release.
- **Wikipedia stub filter.** Apply the s1 minimum length. Report the share of articles that share a template (the same first 8-gram after normalisation in 20 or more articles). If that share is above 30% of documents, Wikipedia moves to s1a-web, at 4 epochs.
- **Separate counts.** The corpus table reports s1a-web separately. Its tokens are never added to the "human-written Akan" count (8.27M in s1).
- **English stays the residual.** A higher Akan share is accepted within the limits in section 4.

## 2. LR138 check
**What 0.03B tokens (229 steps) can do.** It is a guard against divergence and a gross mis-scaling. It is not an optimiser. Short runs favour high learning rates, so the scaled 48M winner (x 512/768) is the main estimate and the check only overrules it on clear evidence.
- **Warmup: at least 50 steps,** not 5. Five steps at fp16 mixes warmup instability with the learning-rate effect. The rest of the shape stays: constant, then decay from 80% to 10% of peak. Seed 1200, pool_ratio = tokens / 3.0e9 and milestones as proposed are accepted. The check may run on s1 or on s1 + s1a; record which.
- **Valid run:** no unrecovered loss spike, no NaN or inf, fewer than 2% of steps skipped by the fp16 scaler.
- **Decision rule.** Use the E1 aggregate on val at 1.0, with margin m = 0.01 nats/byte (E1 = 0.5 EN + 0.5 T-clean since 2026-12-19; rule and margin unchanged):
  1. Take the lowest valid E1.
  2. If another valid run is within m of it, choose the **lower** learning rate among the tied runs.
  3. **0.5x wins by more than m:** run one more at 0.25x and apply the same rule to all four runs.
  4. **2x wins by more than m:** use 2x. No 4x run: the short-horizon bias points upward, and higher learning rates carry more fp16 risk over 23k steps.
  5. **No valid run:** stop and report to the director.
- **Record before launch.** The rule and the margin are fixed now. The 0.5 E1 values are reported but play no part in the decision.

## 3. Seed 1201 and the 10% milestones
- **Seed 1201: accepted.** It is outside the noise-floor list and different from the LR seed.
- **fp16 milestone weights every 10%: accepted for curves, the 30% and 60% generation checks, and the early-finish fallback.** Conditions:
  1. Resumable checkpoints keep the fp32 master weights and the optimiser state, so resume stays exact.
  2. **The scored final artifact is the fp32 weights at 100%,** and the W1 sha256 refers to that file. An fp16 copy may be shipped as well, under its own sha.
  3. Every milestone records its sha256, its token count and the run fingerprint.
  4. **fp16 conversion check** at the first milestone and at 100%:
     - no inf or NaN;
     - max |weight| below 65,504;
     - mean val loss on the 20 fixed W1 documents agrees within 0.1% relative between fp16 and fp32.
     - If the check fails, milestones switch to fp32.

## 4. Realised-share printout: the human checks these before the main run proceeds
Each line prints PASS or FAIL. **Any FAIL stops the launch.**

| # | Line | PASS if |
|---|---|---|
| R1 | s1a acceptance | S1-S10 of `S1A_INCREMENT_RULING.md` reported and accepted by the statistician; s1a manifest sha equals the accepted one |
| R2 | Skip lists | list A `7816e0d2...` (1,810 entries) in force on s1; s1a field = "none". The s1 nf1101 keeps 8bee05bb |
| R3 | Total tokens | Equals the token rule (3.0B, or the reduced value set before launch) |
| R4 | Akan share of the run | at most 15% of tokens, and within 5% relative of the recipe's computed value |
| R5 | Religious | at most 10% of Akan tokens in **each** phase, counting tagged, listed and marked documents; jw.org at most 50% of religious (KD5) |
| R6 | Per-source concentration | no single s1a source above 25% of Akan tokens; s1a-web together at most 50% of Akan tokens |
| R7 | Epochs | max 16 for s1 gold and s1a-curated, 8 for religious, 4 for s1a-web; overshoot from the one-window rule at most 6% |
| R8 | English | no English stratum above 1.0 epoch, except Khan Academy text, at most 4 (the `.gh` exception is withdrawn, section 6) |
| R9 | Mixed / bilingual caps | mixed at most 25% stable and 10% decay; bilingual at most 10% in decay |
| R10 | Excluded tiny strata | at most 0.1% of Akan tokens, listed |
| R11 | Tag dropout | realised 15% plus or minus 1 pp |
| R12 | Gates | `stage_3_contamination_clear` signed (G4 on seed 1101 judged) |

The printout states the realised Akan tokens split three ways: s1 gold, s1a-curated and s1a-web. The paper uses these numbers.

## 5. In force since 2026-12-19 (human decisions)
- **Skip list A approved** for the main run: `contamination/merged_skip_A_jw_skipped.tsv`, sha256 `7816e0d2067c15112ce92aa572931342e7c1fb47c912b74164da47898cf5de3e`. **List B is unused.**
- Settings: `religious_cap` 0.097; Twi Wikipedia 13 epochs; epochs planned from the pool left after skipping.
- MADLAD, Goldfish and Glot500 excluded. s1a acceptance is still open (S6-S8, overlap and marker check, stub filter).
- W3 Fante is "not tested"; W3 Twi is must-pass on T-clean.
- The model card may not claim "no jw.org text". The s1 48M models stay private.

## 6. Dry-run failures R7, R8, R9 (2026-12-19, before any 138M score)
All limits stay. The plan changes.
- **R7: accepted, amended.** The pool used for epochs is the smaller of (a) the tokens available to the run and (b) the windows the loader really keeps x window length. (b) uses the loader's own window count, after skips and tags, not floor(tokens / L).
- **R8: accepted, amended.** Clamp at 1.0 epoch for every `c_fineweb_edu` stratum, counted on kept windows. The excess goes pro rata to the other strata of the same source, none of which may pass 1.0. The clamp must not touch the maths strata: Khan Academy keeps its exception (at most 4). The `.gh` exception is withdrawn.
- **R9: accepted.** `bilingual_decay_cap` 0.0995. R9 still tests the realised share against 10%.
- **Before launch:** repeat the dry run with the full list A (including the 87 English entries) and measured tag statistics. Every line except R12 must pass.

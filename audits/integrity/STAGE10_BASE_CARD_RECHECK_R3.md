# Stage 10 re-check, round 3: base model card (williamboy868/Drago-138M)

- Role: adversarial-auditor (Pod D). integrity_mode: development. Nothing was uploaded. No file outside `audits/integrity/` was modified.
- Authority: `rfcs/RFC-0003-ADDENDUM-2.md`, condition C4 (items 1, 3, 5a, 5b).
- Card under review: `paper/manuscript/MODEL_CARD.md`, sha256 `24005d3f506abcd96eced6cc97eb868f52b95376e5a93feefe0dd447d4442818` (recomputed; it matches the submitted hash).
- Released card: git `03dfea1` (sha256 `9741206d...`, per R2). Scope: `git diff 03dfea1 -- paper/manuscript/MODEL_CARD.md`, 3 hunks.
- Numbers reference: `paper/metrics.tex`, plus the compiled `paper/manuscript/main.pdf` (built 00:29:42, after `decoding.tex` and `model.tex` were last changed at 00:29:32, so the PDF reflects the current sources).
- Method: a script parsed every `\newcommand` in `metrics.tex` and rebuilt each of the six card table rows from the macros, using the same rounding as Table 11 (Twi and pooled CIs: `round(Pct/100, 3)`; English CIs: `Pct` to 2 dp; share to 3 dp; words to 1 dp; half-up). It then did an exact string match against the card. The PDF Table 11 rows were taken with `pdftotext -layout` and compared by eye, cell by cell.

## Verdict: PASS

## Closed-list items
| Item | Result | Evidence |
|---|---|---|
| 5a / R2-F1 (Penalty 1.1, ban on, pooled upper) | FIXED | Card `4 of 140 [0.008, 0.072]`; macro `...RponeoneNgfourPooledCiHighPct`=7.1537 gives 0.072; PDF Table 11 prints 0.072. |
| 5b / R2-F2 (double rounding) | FIXED | `decoding.tex` now rounds every Twi and pooled CI cell with `\rd{3}{\fpeval{<Pct>/100}}` (all 6 rows, 24 cells). Only one cell differs between the Pct route and the 4-dp route (`RponetwoNgzero` pooled high: 10.9489% gives 0.109, not 0.110). The card and the PDF both print 0.109. |
| Card table = Table 11 | PASS, 6 of 6 rows match exactly | Every row rebuilt from the macros matches the card string. The PDF Table 11 (p. "Table 11: Post-hoc decoding study") matches the card in all 36 cells, including arm labels, counts, the English intervals in %, the share and the mean words. |
| 3 (KD5 disclosure) | PASS | Card lines 145-152 against `model.tex` lines 57-69 and the PDF. It has the 10% cap; realised 34.5% overall, 32.3% stable, 43.1% decay; jw.org 47.0% overall, 45.1% stable, 52.5% decay, against the 50% per-phase cap, exceeded in the decay; "All these shares are lower bounds"; the tags missed jw.org text, which was found by web address; the deviation was granted after the learning-rate runs and before any noise-floor score was seen; the ten-seed models were to use a different, corrected Akan mixture and were not run. All values equal the `SummaryDataNfoneonezeroone*` macros at 1 dp. |
| 1 (Pythia sentence) | PASS | The card now reads "this gives about 0.00006 nats per byte" (macro 62.8673e-6). "at most" appears nowhere in the card (grep). The not-a-bound sentence is kept, and "about 70 times" comes from `PythiaMarginOverBoundEnStwo`=70.3321. This matches `results.tex` lines 128-131. |

## Carried passes (re-verified on the whole file, not just the diff)
- The YAML header (lines 1-13) is unchanged: `license: apache-2.0`, `inference: false`, languages en/ak, tags unchanged. The diff has no hunk before line 107.
- No overclaim: every added line is a disclosure, a caveat or a descriptive number. No capability claim was added.
- No PII: jw.org is a domain. The personal-data section (line 100) is unchanged.
- No dual-use content was added. The "no safety tuning, no red-teaming" item is unchanged.
- Banned descriptors: "bilingual", "speaks Twi", "cannot speak Twi" and "with Twi understanding" all have 0 hits.
- Regurgitation: line 93 still says "a regurgitation probe is still owed" and that the instruction-tuned preview carries the same risk. RGP-138 still has not run, so this is correct (ADDENDUM-2 C6 stays open for the paper/posting step).

## Advisory notes (non-blocking, no action required for this gate)
- A1. Precision typography: the card prints the caps as "10%" and "50%". The PDF prints `\pct{}` as "10.0%" and the jw cap as "50%". The values are identical and both caps are integers, so no number disagrees.
- A2. Naming: the card calls the model "the floor model" and `model.tex` calls it "the comparison model". The card uses "floor model" consistently with its own W2/W3 rows, which were in the released card, so the name is not ambiguous.

## Gate effect
R2-F1 is closed, and R2-F2 is closed on both the paper and the card side. Nothing in the card diff now blocks the Stage 10 base-card gate (`audits/integrity/gates/stage_10_safety_release_gate.json`), which can close against card sha256 `24005d3f506abcd96eced6cc97eb868f52b95376e5a93feefe0dd447d4442818`. Uploading the card to Hugging Face is a separate action that this audit did not do and does not authorise. RGP-138 (C6) is still owed before the paper is posted.

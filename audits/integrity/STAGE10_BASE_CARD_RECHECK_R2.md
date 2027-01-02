# Stage 10 re-check, round 2: base model card (williamboy868/Drago-138M)

- Role: adversarial-auditor (Pod D). integrity_mode: development. Nothing was uploaded.
- Card under review: `paper/manuscript/MODEL_CARD.md`, sha256 `498ff1e6816b829dc702e1be4f2d22d5e4450d495f31b5c81daff3565c1d05f1` (hash recomputed and it matches).
- Released card: git `03dfea1`, sha256 `9741206d4a8a47353b3e075205db42eed1a551fabdc1fa5f7e0d037eed6687a3` (hash recomputed and it matches).
- Gate: `audits/integrity/gates/stage_10_safety_release_gate.json`, sha256 `16e196d5a35baba0a069ac1675fd3fe965cbbcc6f8a042c177526833da139cce`. It stays re-opened until this card edit passes.
- Numbers reference: `paper/metrics.tex`. Its header shows source `results_canonical.json` sha256 `f22719bd1fde...` (the metrics.tex file itself has sha256 `8d31b4b3...`). I also checked against the compiled `paper/manuscript/main.pdf`, Table 11.
- Scope: only the diff `git diff 03dfea1 -- paper/manuscript/MODEL_CARD.md`, which has 3 hunks: +17/-7 lines, starting at card line 107.

## Verdict: FAIL (one typed number does not match)

## Findings

### F1 (major, blocks the gate): Penalty 1.1 with the ban, pooled upper interval
The card prints `4 of 140 [0.008, 0.071]`. The macro is `\MetricsDecstudyRponeoneNgfourPooledCiHigh` = 0.0715, and `...CiHighPct` = 7.1537%, so the true value is 0.071537. At 3 dp that is **0.072**. The paper's Table 11 prints **0.072**. The card also says this is "the same study as Table 11", so the two tables disagree on this cell. Fix: change `0.071` to `0.072` in the "Penalty 1.1, ban on" row. Then recompute the sha and re-submit.

### F2 (advisory, does not block): double rounding in the Penalty 1.2, ban off pooled upper interval
The card prints 0.110, which matches Table 11 and the 4-dp macro 0.1095 rounded to 3 dp. But the unrounded value is 10.9489% = 0.109489, which is 0.109 at 3 dp. Both the card and the paper get this by rounding the already-rounded 4-dp macro again. This is not a card-vs-paper mismatch. The paper side should be fixed by the statistician or the author, either by rounding from the `Pct` macro or by exporting 3-dp macros. If the paper changes, the card must change with it.

### Checks that passed
- (a) Every other typed number in the diff matches metrics.tex at the printed precision. This covers all 6 arms: Twi, English (%), pooled counts and intervals, English share and mean words. It also covers 34.5, 10, 47.0, 50, 52.5 (the `SummaryDataNfoneonezeroone*` macros), Pythia 20 docs / 0.0084 / 0.001 / 0.00006 (`PythiaBoundMicroNatsPerByteF` = 62.87e-6) and "about 70 times" (`PythiaMarginOverBoundEnStwo` = 70.33). I checked that the "70 times" comes from the margin macro and not from `ShortDocsMinTargetsPythia` = 70. It does. The rows the card now adds match Table 11 in the compiled PDF, apart from F1.
- (b) The diff does not touch the YAML header (lines 1-13). `license: apache-2.0` and `inference: false` are still there. The diff adds no capability claims; every added line is a caveat, a disclosure or descriptive numbers. No PII (jw.org is a website domain). No dual-use content. The licence section was not changed.
- (c) The word "bilingual" and the phrases "speaks Twi", "cannot speak Twi" and "with Twi understanding" appear nowhere in the card. This applies to the whole file, not just the diff.
- (d) The religious-share deviation is honest and matches the paper (model.tex lines 66-76). It gives the 10% cap, the realised share of 34.5% as a lower bound, and jw.org at 47.0% against a per-phase cap of 50%, exceeded in the decay phase (52.5%). It says both shares are lower bounds and does not describe the breach as a caveat only. The Pythia wording is now honest. It calls 0.00006 a worst-case extrapolation, says explicitly that it is not a bound for longer documents or for Twi or Fante, and gives the smallest margin (English s2, about 70 times). This matches results.tex lines 129-131. The tie-break wording ("lower penalty, then n-gram off") matches decoding.tex lines 12-13.
- Regurgitation probe: card line 93 (not changed by the diff) still says "a regurgitation probe is still owed" and that the instruction-tuned preview carries the same risk. RGP-138 has not run, so saying the probe is pending is correct. The card does not use the ID "RGP-138", which is acceptable.

## To close the gate
Fix F1, recompute the card sha256 and ask for a re-check of that one line. Once F1 is fixed, nothing else in this diff stands in the way.

# Check of the research-director's rulings against the suite files (2026-12-08)

Owner: evaluation-statistician. The director may not read `eval_vault/` and ruled from the orchestrator's summary. Each ruling was checked against the files. "Confirmed" means the files support it as written. "Confirmed with conditions" means it holds only if the listed conditions are met. Nothing has been scored on any model.

## A. The nine rulings

| # | Ruling | Where | Verdict | Check and what changed in the suite |
|---|---|---|---|---|
| 1 | E2 = `reasoning_primitives` (8 tasks, 5-shot exact match, IQM), if it covers the three families, prompts fit 2,048 tokens, chance levels are reported | RFC-0003 section 3.3, section 6.5 row 1 | **Confirmed** | (a) Families: variable assignment (3 tasks), multi-hop induction (2), n-operand addition (3). (b) Longest prompt is 632 bytes; a byte-level BPE gives at most one token per byte, so it fits. This is a bound; no token count is measured because tokenizer v0 is not trained. (c) Chance table added: majority-answer IQM on dev is 11.1 points; uniform 10.0. The loop curve is now T = 1..4. Changed: `reasoning_primitives/SCORING.md` (section 2a, floor rule), `SPLIT.md` |
| 2 | One noise-floor campaign: 10 dense seeds x 0.4B + 3 x 0.1B grid = 4.3B tokens, hours = 1,194,000 / v, charged to discovery; runs reused as the D-P control | RFC-0003 section 6.4, section 9 S-1 | **Confirmed with conditions** | Design accepted. Reuse accepted under eight conditions (section B). Two corrections: discovery is 20 h in the state file, not the 30 h printed in section 6.4, so the campaign fits only if v >= 77,600 tokens/s; and evaluation time (planning figure 1.5 h charged, unmeasured) is not in the formula. Changed: `NOISE_FLOOR_PLAN.md` rewritten as v2.0.0 |
| 3 | Tweet reference kept; M-CS band [0.254, 0.60] | RFC-0002 section 0.10 row 3 | **Confirmed** | r_cs = 0.507 on 1,047 dev tweets; 0.5 x r_cs = 0.2535. The switch-point band is dropped to reported-only, as ruled. Changed: `asantetwisenti/SCORING.md`, `specs/register_control.md` |
| 4 | English share uses the pipeline definition, names in the denominator | RFC-0002 section 0.10 row 4, section 4.11a | **Confirmed** | This is what the grader already does (`graders/register_metric.py`, detector `30bb56b7c6aac270`). No change to code |
| 5 | Same-prompt M-CTRL over all 200 prompts; M-CS on the 50 mixed prompts; M-PURE on the 150 Twi prompts | RFC-0002 section 0.10 row 5 | **Confirmed** | Adopted exactly. The same sampling seed is used for the three conditions of a prompt. One consequence stated for the record: the 150 Twi prompts carry three quarters of the weight, so the unchanged threshold of 22.9-25.4 pp is harder to meet than before. Only P-CS exists; P-TWI needs the carve-out. Changed: `specs/register_control.md` v1.1.0 |
| 6 | KS2 / KS7: interval rule on 100 untied pairs | RFC-0002 section 0.10 row 6, section 4.10 | **Confirmed; exact numbers supplied** | Kill at **41 wins or fewer of 100**. Numbers in section C. One addition the director should see: the self-agreement clause of KS2 adds rater-dependent false kills. Changed: `specs/register_control.md` section 7 |
| 7 | GSM8K solution loss is H2's maths endpoint if its blocklist is applied at shard time; AfriMGSM question loss reported only; maths in Twi not measurable | RFC-0003 section 6.5 row 7; RFC-0002 section 0.10 row 7 | **Confirmed with one objection** | The blocklist exists (226,501 hashes, every item has a 13-gram). **Objection:** the ruling also requires "the statistician's embedding check (PR-6c)". I cannot run it: no shard access, no embedding model. I built a number-masked 13-gram scan list instead (154,051 hashes) and wrote its rule. The director must accept that substitute or say who runs an embedding check. Changed: `gsm8k/SCORING.md`, `afrimgsm_twi/SCORING.md`, `CONTAMINATION_PLAN.md` section 5a, `blocklists/scan_masked/gsm8k.m13.txt` |
| 8 | No evaluated run before the held-out carve-out exists; Fante 20K check unverified | RFC-0003 section 6.3 items 7, 8; RFC-0002 section 0.10 | **Confirmed** | Still true: no carve-out report has reached me. KD6 was first restated per variety; that is superseded by section G (blocks T and F), because the data has no variety labels. I raised the Fante web fraction to 15% because 5% of 0.56M tokens cannot reach that. Changed: `specs/heldout_loss.md` v1.1.0 |
| 9 | FLORES and AfriSwitch not available; Afri-MCQA Twi rejected | RFC-0003 section 6.5 row 9; RFC-0002 section 0.10 row 9 | **Confirmed** | Both are gated on the Hub; nothing was downloaded and no blocklist exists for them, so "decontaminated against them" is not true and cannot be claimed. Afri-MCQA is image-grounded. Nsanku was not found as a text benchmark either |

## B. Conditions for reusing the noise-floor runs as the D-P control (ruling 2)
Full text in `NOISE_FLOOR_PLAN.md` section 4. In short: the same ten seeds in every arm; the same data order per seed; the same shards, tokenizer, precision policy, schedule and software; the learning rate chosen first; all hashes and thresholds frozen and the gate signed before any looped confirm run; no seed dropped; D-P re-scored at Stage 6 with the same scorer as the other arms; a two-seed bridge check if the software, GPU type or shards change.

**The condition most likely to break:** RFC-0003 section 7.2 allows the fp16 mitigation ladder to be applied "to all arms" after events in the looped learning-rate grid. That grid runs after S3-NF. If the ladder is applied then, the D-P runs were trained under a different precision policy, the reuse is void, and D-P has to be run again (11.2 h charged).

## C. KS2 / KS7 exact numbers (ruling 6), for the RFC
Rule: ties excluded; n untied pairs; SV wins W; silver is dropped if W <= k(n), the largest k with P(X <= k) <= 0.05 under Binomial(n, 0.5).

| Quantity | Value |
|---|---|
| Threshold at n = 100 | **W <= 41** |
| False-kill rate, one rule | **4.43%** (k = 42 would give 6.66%) |
| Joint false-kill rate, KS2 and KS7 | **4.43% to 8.86%**; 8.67% if independent |
| Power at true win rate 0.40 | **0.62** |
| Power at true win rate 0.35 | **0.91** |
| Power at true win rate 0.30 | **0.99** |
| Power at 0.45 | 0.24 |
| Thresholds if ties reduce n | 95: 38; 90: 36; 85: 34; 80: 32; 70: 27; 60: 23; 50: 18; 40: 14; 30: 10. Inconclusive below 30 |
| Self-agreement clause | 20 repeated pairs; fires at 13 or fewer agreeing. False-kill 8.7% at a true consistency of 0.80, 2.2% at 0.85, 0.2% at 0.90 |

The director's estimates (0.62 and 0.91) match. Caveat: pairs from one seed pair are not fully independent, so the true false-kill rate may be somewhat higher than 4.43%.

## D. Method sign-offs

| Item | Where | Verdict | Reasons and conditions |
|---|---|---|---|
| C1 control runs (block H-L) shared between RFC-0003's looped confirm and RFC-0002's data arms | RFC-0002 sections 0.5, 0.6, 0.11 | **Signed off with conditions, and one open question** | A shared control is valid; the Bonferroni levels already in use hold under any dependence. Cost: an unlucky set of C1 seeds moves H7, H2, H5 and H6 in the same direction, so the four results are not independent pieces of evidence, and reports must say so. Conditions: same ten seeds and data-order rule; H-L checkpoints hashed and frozen before any data arm starts; no C1 seed dropped or re-run; same shards and software, else the two-seed bridge check. **Open question for the director:** the data arms are trained on the looped model. If K1, K2, K3 or K7 kills looping, P1 is the plain twin, and the recipe and silver results were never tested on that architecture. The 89M transfer check also names the looped 89M run as its control. The RFCs have no rule for this case |
| K5 comparator changed from D-F to D-P-tok; D-F at 3 seeds | RFC-0003 section 5 K5, section 3.4 G-a, section 9 S-2 | **Signed off** | With 10 paired seeds D-P-tok gives a ratio with an interval; three D-F seeds cannot. The statistic is now fixed (`specs/heldout_loss.md` section 4). Two things to state in any report: K5 now compares looping with a model that repeats the Akan data 1.46 times more often, so it measures "loops against more passes", not "loops against more layers"; and G-a on three seeds is a point estimate with no interval, usable only as a kill check. D-F seeds are fixed as 1101, 1102, 1103 |
| Two-point scale fit g140 = g89 + 0.72 x (g89 - g48) for K7 | RFC-0003 section 5.1 | **Arithmetic confirmed; signed off as a kill-only rule, with an objection on its error rate** | 0.72 is correct (0.7219). Objections: (1) the fit has no spare point, so linearity cannot be checked; (2) with a one-seed 89M pair, SD(g140) = 2.45 times the seed SD, about 5.5 times the noise of the 48M contrast, and K7 uses the point value. If the true gain sits at the minimum effect K7 fires half the time; to keep false kills under 10% the true gain must exceed the minimum effect by about 3.1 seed SDs. Whether that is harmless depends on the seed SD, which is unknown until the noise floor; I will report it before the looped runs; (3) the proxies have 8.3 tokens per parameter and P1 has 21.5, so g140 is a prediction for a model P1 is not. The rule can only remove looping, never support a claim, so it does not threaten a false positive; it does risk a false kill |

## E. Other items handled in this pass
| Item | Outcome |
|---|---|
| P1-exit thresholds (RFC-0003 S-9) | Procedure written: `specs/p1_exit_thresholds.md`. Values come from the 48M and 89M runs and the Stage 3 seed SD, and are sealed before the first step of P1-LR. The factor that defines "not good enough" is my choice and has no source; the human or director may name a product-level bar before the freeze |
| Token layout | `specs/document_layout.md`: `<|bos|>` first, optional tag, text; `<|eos|>`, tags and `<|bos|>` are never scored; ids 0, 1, 3, 4 and 5-511 are banned in generation. Every `SCORING.md` points to it |
| Bible-chapter held-out rule | Removed. Religious documents follow their source's document rule; the book rule is per document, keyed by `text_hash` (`specs/heldout_loss.md` v1.1.0; copy at `state/handoff/heldout_loss_spec.md`) |
| Claim mapping | `SUITE.md` and `eval_spec.yaml` now point at H7 and the amended RFC-0002, at 48M / 89M / 139.6M, context 2,048 |

## F. Found while reading the RFCs (not mine to decide)
1. RFC-0003 section 6.4 says the discovery line is 30 h; the state file says 10% = 20 h.
2. Block S0 sits in Stage 3 and measures the looped models (L-48 and v1). Charter invariant 1 allows no method or model code before both Stage 3 gates pass, and RFC-0003 section 6.3 itself says only the plain baseline may be built before that. One of the two has to give, by the human's decision.
3. RFC-0002 PR-6(b) (Bible verse-ID matching) cannot be met: the data has no verse, book or chapter ids. No Bible-domain eval is in the suite, so nothing decisive depends on it.

## G. Ruling on the Akan endpoints when the data has no variety labels (added 2026-12-08)

### G.1 What was found, and when
The registered Akan term is the mean of Asante, Akuapem and Fante held-out losses. Infra reports that the pipeline has no variety classifier: the stub returns "unknown", and variety exists only as a source-level label. On the tokenizer's held-back slice, 3,992 of 4,013 Akan documents were "unknown". The largest non-religious sources (`fineweb2_twi`, `ia_akan`) carry no label. Labels exist for the MoE editions (Asante, Akuapem, Fante) and for `fineweb2_fat` (Fante, language identification unchecked).

**Audit note.** This change is made on 2026-12-08. At this time no model of any kind has been trained, no checkpoint exists, no held-out document has been scored and the shard report has not been produced. `eval_vault/` holds no `noise_floor.json`, no `results_canonical.json` and no gate artifact. The reason is a fact about the data fields, found by reading pipeline code. The selection of held-out documents is not touched. No threshold is changed. The new weights (2/3, 1/3) are derived from the old ones (1/3 each) and not from any measurement.

### G.2 Options
| Option | What it is | Native-speaker time | What could be claimed | What must not be claimed | Verdict |
|---|---|---|---|---|---|
| (a) Per-variety terms only where a source label exists, plus an "unlabelled" stratum; aggregate over whatever is measurable | Asante = MoE Asante only; Akuapem = MoE Akuapem only; Fante = MoE Mfantse + `fineweb2_fat`; unlabelled = the rest | none | Loss on school-textbook text in each Twi variety | "No regression in Asante / Akuapem": each term is a few sections of one textbook series, so variety and genre cannot be told apart. An equal-weight mean would also give half of the Akan term to about 100K tokens of textbook prose, and its make-up would depend on which strata happen to be large enough | Rejected as the endpoint. Its cells are kept as reported-only sub-strata |
| (b) One pooled Akan loss, Fante as a separate guardrail | byte-pooled non-religious loss | none | Akan loss overall; Fante separately | Anything per Twi variety. Also: with byte pooling the weight of Fante would be set by the hold-out fractions (15% against 5%), an accident of the carve-out | **Recommended in the fixed-weight form below** |
| (c) Build a variety label | a lexical classifier, or hand labels | Classifier: about 300 documents labelled twice (roughly 4 to 6 hours) for validation, plus training data that today exists only as MoE textbooks. Hand-labelling only the held-out Twi documents: roughly 150 to 250 documents, 2 to 4 hours, once | Per-variety losses, if validation passes | Until validated: everything per variety. A classifier trained on MoE text would learn the textbook series, not the variety | Not for this campaign. See G.5 for what validation it would need |

### G.3 Recommended definition (now in `specs/heldout_loss.md` v1.2.0, sections 3 and 4)
- **Block F** = eligible held-out documents whose source-assigned variety is `fante`. **Block T** = every other eligible held-out document (labels asante, akuapem, unknown). Eligible = gold, human-written, non-religious.
- **Akan term A = (2/3) x L_T + (1/3) x L_F.** E1 = 0.5 x EN + 0.5 x A. The H5 endpoint and KD3 use A.
- Wherever an RFC says "each Akan variety" (G-b, K5, KD2, KS3), the units are **block T and block F**.
- A block is measurable in a split with at least **20,000 tokens and 20 documents**. **KD6:** both blocks measurable in val and in test.
- Per-source and per-label cells (for example MoE Akuapem) are reported, with no rule attached.

Why 2/3 and 1/3: the registered mean gave each variety one third. Fante can still be measured and keeps its third. Asante and Akuapem cannot be separated, so their two thirds go to the one block that contains both. This is the smallest change to the registered weighting that the labels allow.

### G.4 Effect on the registered thresholds
**No threshold changes.** E1 margin 0.02 (H7) and 0.01 (H2), H5 margin 0.01, G-b / KD2 / KS3 1.0%, K5 3%, G-a and G-c 0.05, KD3's rule: all as registered. Only the text they are computed on changes.

Two side effects, stated so they are not found later:
1. The per-variety rules had three units and now have two. There is one fewer chance for a guardrail to fire. Each remaining unit holds more text, so each is measured more precisely.
2. A regression confined to Akuapem (or to Asante) inside block T can be hidden by the rest of the block. The design can no longer detect it.

### G.5 What must not be claimed under the recommended option
- "No regression in Asante Twi", "no regression in Akuapem Twi", or any per-variety result for those two.
- "Fante" without the words "source-labelled", until a native check of the `fineweb2_fat` held-out documents is done.
- That block T is Twi only: `ia_akan` may hold Fante books.
- That the model "covers all three varieties equally". The brief's scope line (all Akan varieties) is served by training data, not shown by any measurement.

**If a variety label is wanted later.** It may enter as a reported breakdown at any time. It may carry a guardrail or endpoint only through an RFC amendment made before the first looped run, and only if: labels are made without seeing any model output; at least 100 documents per variety are labelled; a repeat pass on 20% gives self-agreement of at least 0.85; for a classifier, accuracy against those labels is at least 0.90 per variety on text that is not MoE; and each variety then meets the 20,000-token and 20-document rule in both splits. One rater only, so the result would still carry that limit.

### G.6 Wording for the research-director
**RFC-0003 section 3.3, row E1, replace the Akan sentence with:**
"Akan = (2/3) x L_T + (1/3) x L_F, where L_F is the loss on non-religious, human-written held-out text whose source is labelled Fante, and L_T is the loss on all other non-religious, human-written Akan held-out text (Asante, Akuapem and unlabelled). Amended 2026-12-08 before any run: the data has no per-document variety label, so the registered mean of three varieties cannot be computed. Fante keeps its registered weight of one third. No threshold is changed."

**RFC-0003 section 3.4 G-b:** replace "in aggregate and for each variety" with "for the Akan term, for block T and for block F".
**RFC-0003 section 5 K5:** replace "Any Akan variety's loss ratio" with "The loss ratio of block T or of block F".
**RFC-0003 section 6.3 item 8 and RFC-0002 KD6:** "Block F and block T must each hold at least 20,000 tokens and 20 documents of non-religious, human-written held-out text in the validation split and in the test split, as read from the shard report. Unverified until that report."
**RFC-0002 section 4.4 primary endpoint and section 4.10 H5 endpoint:** the same Akan sentence as for E1.
**RFC-0002 section 4.4 guardrails, KD2, KS3:** replace "each Akan variety" with "block T and block F".
**RFC-0002 section 4.10 native ratings:** replace "34 Asante, 33 Akuapem, 33 Fante" with "67 from block T, 33 from block F". **Section 4.11a prompt set:** replace "50 per variety" with "100 from block T, 50 from block F".
**Both RFCs, non-claims:** "No result of this programme is specific to Asante or to Akuapem. Losses on the Asante and Akuapem school-text sections are reported only."


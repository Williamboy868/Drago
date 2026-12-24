# Figure plan: the 138M main run d138-main-a (2026-12-24)

Author: research-director. This is a plan only; the visualization-architect draws the figures. No new score was seen in writing it.

**Readers, in order:** the founder, then readers of the model card, then readers of the paper.

**Inputs (read-only)**
- `state/handoff/main_run_logs/`: four session logs, three LR138 logs, `lr138_decision.json`, and the run manifests of d138-main-a and nf1101.
- `configs/train/main_d138.yaml` and `configs/train/recipes/c1_s1a.yaml`.
- `eval_vault/MAINRUN_DECAY_AKAN_RISE_RULING.md`, used here for context only.

## 0. Rules for every figure

### Honesty
1. **A figure shows what was logged, not why.** The rise in Akan loss during the decay is shown in full, with the line "Cause under diagnosis; see the statistician's ruling". No figure says "overfitting", "memorisation" or "data shift" as a finding.
2. **The held-out Akan measures in the logs are superseded.** T and F are the full Twi and Fante sets, each about half pages from religious websites that training mostly skipped. The registered Twi measure (T-clean, the set without those pages) was not logged in the main run. Every figure that shows T or F carries this footnote: "T and F here are the full held-out sets, about half from religious websites that training mostly skipped. The registered Twi measure (T-clean) was not logged and is still to be scored."
3. **Fante:** never write "Fante works" or "Fante got worse in general". Write "loss on the source-labelled Fante held-out set".
4. **No comparison that the data cannot support:**
   - no comparison with nf1101 or public models in the "now" set;
   - nothing that credits size, data or recipe for a difference;
   - no single milestone shown as "best".
5. **Units.** Training loss is in nats per **token**. Held-out loss is in nats per **byte**. They never share an axis.
6. **Y axes** need not start at zero. When one doesn't, say so in the caption, or use the change-from-baseline form described for figure 5.

### Plain explanations, repeated where a figure first needs them
- **Nats per byte:** "How surprised the model is, on average, by each byte of text it has never seen. A byte is about one letter. **Lower is better.**"
- **Stable and decay phases:** "For the first 80% of training the learning rate stays high (stable phase). In the last 20% it is lowered step by step (decay phase)."
- **The data mix changes at 80%:** "From 80% the Akan part of the data moves toward pure Twi text."

### Marks used throughout
| Mark | Where | How to draw it |
|---|---|---|
| Phase boundary | 2.4B tokens (80%) | Solid vertical line, labelled "decay starts". Decay region lightly hatched, not coloured |
| Session boundaries | 0.916B, 1.817B, 2.655B tokens, from the `resumed` events | Thin dashed lines, labelled S1 to S4 |
| Milestones | Every 10% (0.3B steps) | Small ticks on the x axis |
| X axis | Tokens seen | Billions (0 to 3.0), with % of run as a second axis |

### Accessibility
- **Colour is never the only cue.** Every line differs by line style and marker shape, and is labelled at its end.
  - English: solid line, circle markers.
  - Twi (T): dashed line, square markers.
  - Fante (F): dotted line, triangle markers.
- One colourblind-safe palette, and the figure must also read in greyscale.
- **Phone width:** one column, at most 2 panels stacked vertically, about 9 cm wide. No figure needs zooming to read.
- **Large type:** at least 11 pt at final size for axis labels and line labels, 10 pt for footnotes.
- At most 4 lines per panel, and short titles phrased as the figure's question.
- Alt text for each figure, equal to its plain-language caption plus the key numbers.
- Any smoothing is stated, and the raw values are shown faintly behind the smoothed line.

### Route to publication
- The "now" figures are **internal** and labelled "Internal: training log, not a reported result".
- Before any figure appears in the model card or the paper, its numbers must come from `eval_vault/results_canonical.json`, entered by the evaluation-statistician. Paper text takes its numbers from `paper/metrics.tex`.
- Section 3 marks each figure with its route.

## 1. Figures that can be drawn now (descriptive, internal)

### Figure 1. Did training run smoothly?
**Data**
- `step` events from the four session logs, in order: `tokens`, `loss`, `grad_norm`, `skipped_total`, `spike_count`, `tokens_per_s`.
- The checkpoint, milestone and upload events.

**Panel (a): training loss**
- Y: training loss, nats per token.
- Raw points faint. Running median over 200 logged points in bold.
- Footnote: "About 97% of training tokens are English, so this line mostly shows English. It says nothing about Twi."

**Panel (b): throughput and stability**
- Y left: throughput, thousand tokens per second. Draw the median per session as a step line.
- Y right, or stacked as a small strip: cumulative skipped steps (0 to 7) as markers at the step where each skip happened.
- Text box: "7 skipped steps out of 22,888 (fp16 overflow); 0 loss spikes; 0 non-finite values".

**Marks:** sessions and phase boundary.

**Caption:** "The run trained for 3.0 billion tokens over four Kaggle sessions. The loss fell steadily, with no crashes or spikes, and only 7 of 22,888 steps were skipped. Throughput fell from about 26,500 to about 21,700 tokens per second across the sessions, for reasons not yet known."

### Figure 2. How was the learning rate chosen?
**Data:** `lr138_decision.json` (three runs, metric `E1_tclean`, margin 0.01, tie rule), plus `loss` against `tokens` from `lr138a/b/c.jsonl`.

**Panel (a): the decision**
- X: peak learning rate on a log scale (3.33e-4, 6.67e-4, 1.33e-3).
- Y: score E1 (half English, half T-clean), nats per byte, lower is better.
- Mark a band of 0.01 above the lowest point, labelled "within the margin = a tie".
- Mark the chosen run with a ring and the label "chosen: lowest learning rate among the tied runs (rule set in advance)".

**Panel (b), optional:** training loss of the three short runs against tokens (0 to 0.03B).

**Caption:** "Three short trial runs tested three learning rates. Two scored within the pre-set margin of each other, and the rule set in advance picked the lower one. These runs are 1% of the main run's length; they check for a badly wrong setting, not for the best one."

### Figure 3. What did the learning rate do?
**Data:** `lr` against `tokens` from the step events.
- Y: learning rate, linear scale.
- Mark the warmup, the stable phase and the decay phase.
- A small panel, which may sit above figure 4.

**Caption:** "The learning rate warmed up, held steady for the first 80% of training, then fell to 10% of its peak in the last 20%."

### Figure 4. Did the model get better on text it never saw?
**Data:** the 10 `heldout_val` events (fractions 0.1 to 1.0): `EN`, `T`, `F`.

**Layout:** two stacked panels with separate y axes.
- (a) English.
- (b) Twi (T) and Fante (F).
- Y: held-out loss, nats per byte, with "lower is better" printed on the axis.
- Each point labelled at 0.1, 0.8 and 1.0.

**Marks:** phase boundary and the decay hatch. The T and F footnote from rule 2.

**Title:** "Held-out loss: English kept improving; Twi and Fante loss rose in the last 20%".

**Caption:** "Loss on unseen English fell for the whole run. Loss on the unseen Twi and Fante sets fell until about 80%, then rose during the final phase. The cause is being diagnosed. These Twi and Fante sets are not yet the registered measure."

### Figure 5. What changed in the last 20%?
**Data:** the `EN`, `T` and `F` values at 0.7, 0.8, 0.9 and 1.0.
- Y: percent change from the 0.8 value. The zero line is bold, labelled "no change"; below zero is better.
- X: 0.8, 0.9, 1.0.
- One line per measure, each with its end value printed. EN -3.8%, T +3.6% and F +6.8% are the values to check against.
- Show 0.7 as a small dot before the boundary, so readers see the run was flat just before it.
- Avoids the misleading-axis problem because all three share one fair scale.

**Caption:** "From 80% to the end, English loss fell by about 4%, while Twi loss rose by about 4% and Fante loss by about 7%. Most of the rise came in the last tenth. Why is not yet known."

### Figure 6. What did the model read before and during the final phase?
**Data:** the per-phase Akan shares rebuilt by the statistician from the main bundle (ruling section 3 table, produced by `tools/mainrun_mix_by_phase.py`). This needs a copy for the visualization-architect (section 4).

**Chart:** paired horizontal bars, stable against decay, one row per group:
- pure Akan;
- bilingual reference;
- mixed;
- speech transcripts (waxal);
- religious (capped).

Bars are told apart by hatching. The values are printed on the bars.

**Footnote:** "Akan is 3.39% of the tokens in both phases. Rows are overlapping views of the same data, not parts adding to 100%." This is needed because ia_akan and the register rows overlap. Alternatively, show only the register rows, plus religious, as a separate fact.

**Caption:** "In the final phase the Akan data moved strongly toward pure Twi text: from 15% to 42% of the Akan read. Bilingual reference text fell from 33% to 10%. The total amount of Akan stayed the same."

### Figure 7. How many times was each Akan source read?
**Data:** the `epochs` map in each `step` event (cumulative times read, per stratum).

**Grouping:** by source and register, parsed from the stratum name `lang.source.register.variety.tier.rel`. Groups:
- pure Akan of waxal_aka, moe_curriculum, ghananlp and Twi Wikipedia, combined by token weight;
- other non-religious Akan;
- religious Akan;
- English (FineWeb-Edu).

**Axes:** y is times read, from 0 to 19; x is tokens. Draw a horizontal reference line at 16 labelled "registered cap per source". Some strata reach 17 to 19 through the permitted per-window overshoot; footnote that.

**Caption:** "Most Akan text was read 10 to 16 times, while English was read about once. The pure Twi sources were read faster in the final phase than before. This shows what was repeated, not whether repetition caused the loss rise."

## 2. Figures that wait for the diagnosis or later evaluation

| # | Question | Needs | Who produces the numbers |
|---|---|---|---|
| L1 | Where exactly did the Twi loss go up? | Paired scores of milestones 0.7-1.0 on the same val documents, split by block: T-clean, T on religious sites, F, F-clean (descriptive only), and by source and register. Show the change from 0.8, one panel per block. If F-clean is shown it is labelled "too small to measure reliably" | Statistician: the Kaggle CPU diagnosis |
| L2 | Did the model learn its training text by heart? | Loss on about 30 drawn training documents per Akan source and register group against unseen val, 0.7-1.0, one line each. Both lines on one axis, labelled "read in training" and "never seen" | Statistician: same notebook |
| L3 | What is the registered Twi score of the final model? | T-clean and E1 with T-clean at the 1.0 model, with the paired interval and the largest-document check (FU-6 addition 2) | Statistician; results_canonical.json |
| L4 | Does the model pass the "working model" checks? | W1-W6 on the fp32 1.0 model. A pass or fail table with the threshold beside each result, and W3 Fante shown as "not tested" | Statistician, the human for W4; results_canonical.json |
| L5 | How does it compare with the 48M fallback and public models? | W2 and W3 paired intervals against nf1101, plus public model scores. Captions follow the wording rules: "this checkpoint", "one training run", nothing credited to size or data | Statistician; results_canonical.json |
| L6 | How much does a result move between training seeds? | The ten corrected 48M seeds, with the run-to-run spread. This is about 48M models, not the 138M, and must say so | Statistician, after the seeds run |
| L7 | Is the final model free of benchmark leakage? | The contamination re-check on the 1.0 model, with the positive control. English is shown as "uninformative" if it is, never as "clean" | Statistician |

- **L1 and L2 decide how figure 4's caption is updated.** Until then the caption stays "cause under diagnosis".
- **If the diagnosis finds a measurement fault,** figures 4 and 5 are withdrawn and redrawn from re-scored points.
- **Milestone curves are descriptive.** They are never used to pick a delivered model; that would be post-hoc selection (statistician ruling section 5).

## 3. Route of each figure

| Figure | Internal now | Model card | Paper |
|---|---|---|---|
| 1 Smooth run | Yes | After the statistician enters the summary numbers (skips, spikes, tokens, sessions) | Same |
| 2 Learning-rate pick | Yes | Optional, same route | Same |
| 3 Learning-rate schedule | Yes | Yes, from the config (no measured result) | Yes, from the config |
| 4 Held-out loss curve | Yes, with footnote | Only after L1 and L3. Superseded T and F shown beside T-clean, never alone | Same, via results_canonical.json |
| 5 Last 20% | Yes, with footnote | Same as 4 | Same as 4 |
| 6 Data mix by phase | Yes | Yes, from the statistician's registered mix table | Same |
| 7 Repetition | Yes | Optional, from the run's registered epoch table | Same |
| L1-L7 | No | Only via results_canonical.json | Only via results_canonical.json and `paper/metrics.tex` |

## 4. What the visualization-architect needs
1. **Statistician's mix table.** The per-phase table from ruling section 3 (stable/decay by register, source and religious), or the output of `tools/mainrun_mix_by_phase.py`, as a copy in `state/handoff/`. The figure needs only the numbers, not the ruling text.
2. **Stratum groups.** The group mapping for figure 7 is fixed here: parse the stratum names. No other input is needed.
3. **Output.** Figures go to `paper/figures/internal/` or another folder the orchestrator names, each with its alt text. Each figure carries the "internal" label until it has gone through results_canonical.json.

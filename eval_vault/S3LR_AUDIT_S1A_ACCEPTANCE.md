# Statistician ruling: S3-LR audit and s1a acceptance status (2026-12-19)

Applies `CHAINED_NOTEBOOK_RULING.md` sections 1 and 3. Signs no gate.

## 1. S3-LR audit: NF_LR = 1e-3, provisional. nf1101 may start now
| Run | Peak LR | E1 recomputed from EN, T, F | Behind lr1 |
|---|---|---|---|
| lr0 | 3e-4 | 1.27858 | 0.099 |
| lr1 | 1e-3 | **1.17978** | - |
| lr2 | 3e-3 | 1.38224 | 0.202 |

Both gaps are far above the margin of 0.01: no tie, interior winner, no re-centre.

**Validity evidence** (read from `trainer.py`, `stability.py` and the notebook's event filter):
- **Skipped steps: 0 in all three runs.** Each skipped step logs its own event, the status block prints such events, and none appears. No N1, N2 or N4 event either.
- **Spikes: not shown.** A spike raises only `spike_count`, which sits in the "step" and "summary" events that the block hides. N4 fires only after 500 unrecovered steps, so in a 762-step run it misses any spike after about step 262.

**Why starting is safe.** Only lr1's validity matters. If lr1 is valid, NF_LR is 1e-3 whatever lr0 and lr2 did. If lr1 is invalid, the void path already registered (section 1, step 7) applies, at a cost of about 2 h.

**To close the audit, before `stage_3_contamination_clear` is signed:** for each run, `spike_count`, `unrecovered_spike` and `skipped_steps`. Any one of these sources is enough:
1. the `[train] summary` block in the Kaggle output, or the last `summary` line of `log.jsonl`;
2. `train_state.pt` of the final checkpoint on the hub, if it was uploaded (`skipped`, and `monitor.spike_count` / `monitor.spike_step`).

If lr1's `spike_count` is 0, the audit closes. If it is above 0, I need lr1's `log.jsonl`. Save the logs now, since Kaggle output can be lost. Also check the E1 figures against the hub, because the summary was copied from a status block.

## 2. s1a: NOT accepted yet
| Check | Ruling |
|---|---|
| Excluded sources | **Load-time exclusion is accepted.** Pause condition 4 is amended to "absent from the loaded plan": weight 0, no windows, listed in fingerprint v2 and in the pre-launch printout. The test is what the model reads |
| S1 | **PASS for the loaded sources** if the report shows 0 FLORES rows in each of them. Both FLORES counts are in excluded sources |
| S4 | 0 matches against s1 train and held-out: the leakage part passes. The 2 within-s1a duplicates are **accepted as a recorded deviation** from my threshold of 0: two repeated documents cannot leak and are negligible. Report `by_source`. If a rebuild happens, remove one copy by **doc key**; a text_hash would remove both |
| S6, S7, S8 | **Pending and blocking.** Hits in excluded sources do not block. Hits in loaded sources are removed by a rebuild |
| S9 | PASS |
| GlotSparse | 0 documents entered. Not a blocker, but the paper must not list it as used |

## 3. jw.org pages in MADLAD: marker check required
The Bible-overlap step cannot see jw.org magazine pages that share no text with s1 religious documents. Untagged, they escape the 10% religious cap, so R5 would pass on a false count.

**Rule, on NFC lower-cased text. A document is JW-marked if it has either:**
- any of: `jw.org`, `watchtower`, `watch tower`, `ɔwɛn-aban`, `yehowa adansefo`, `mmabun bisa sɛ`; or
- `kenkan wɔ` together with at least 5 language names from the site's language menu.

Documents with `yehowa` 3 or more times and no marker above are counted as religious, not as JW. The markers come from the orchestrator's samples; a Twi reader should check the spellings before the run.

**Scope:** MADLAD, GhanaNLP and the storybooks. For Wikipedia, report the counts only. **Report** per source: documents and tokens for JW-marked, `yehowa` and Bible-overlapping, each split into tagged and untagged.

**The 2% rule of `S1A_RELIGIOUS_TAG_RULING.md` now uses the union of the three signals.** If the untagged union is above 2% of a source's tokens, one of these must happen:
- **A (recommended): rebuild once** as a new shard set without the untagged flagged documents and without the three excluded sources. The build already takes a removal file. It took 1.07 h of CPU and no GPU; the scans are then repeated on the new set.
- **B: no rebuild.** The whole source is forced religious. For MADLAD that puts its ordinary Twi under the 10% cap too, so much of it would be lost.

**Reading check, under A:** 50 unflagged MADLAD documents, lowest sha256("drago-jw-v1|" + text_hash), are read. If 5 or more are jw.org or other religious pages, the markers are not good enough and B applies to MADLAD.

**The human decides between A and B**, because the 2026-12-18 decision was to keep these pages on a release-removal list with no rebuild.

## 4. Corrections to my earlier rulings
- `S1A_RELIGIOUS_TAG_RULING.md` says flagged documents are removed before release of "data or weights". **A list cannot remove text from trained weights.** If jw.org text must be out of public weights, it has to be out before the main run. s1 may also hold untagged jw.org web pages, and s1 is frozen.
- `S1A_INCREMENT_RULING.md` section 2 gave "about 5 h" for a separate ten-seed noise floor on s1 + s1a. **The right figure is about 18.5 h charged** (4.0B tokens at 68,964 tokens/s = 16.1 h, x 1.15). The decision to run on s1 stands, and the case for it is stronger.

## 6. s1a ACCEPTED for wikipedia_tw, ghananlp_parallel_twi and glot_storybook (2026-12-19)
This replaces "NOT accepted yet" in section 2. It covers these three sources of manifest ef178b3a only; the others stay excluded at load time.

| Check | Result |
|---|---|
| S1 FLORES | PASS. Both FLORES counts (1,791 and 1,695 rows) are in Glot500, which is excluded |
| S6 | PASS. 0 held-out documents flagged against 4,040 training documents; control 4 exact pairs. `NEAR_DUPLICATES_FOUND` refers to the 13 known held-out pairs, already resolved |
| S7 | PASS on Kaggle, 21 lists. **v1.0.0 accepted instead of v1.1.0:** I compared the two files, and 1.1.0 only adds `--locate`. The tool gives PASS only with full coverage, matching hashes and no list missing. For Wikipedia and GhanaNLP the PASS line was transcribed, not the per-list counts |
| S8 | PASS. `judge_scan_only.py`: **0 contaminated items**, so nothing is removed. Wikipedia touches 19 of 2,749 MAFAND items and 1 of 250 AfriMGSM; GhanaNLP 1 and 1 (one position each); storybooks none. No item has half of its 8-grams found, also when the s1 hits are added (0 of 2,749 and 0 of 250) |
| Bible overlap, markers | PASS: `S1A_RELIGIOUS_TAG_RULING.md`, last section |
| Wikipedia stub filter | PASS. No first 8-gram is shared by 20 or more articles (largest group 5), so the share is 0% against a limit of 30%. Wikipedia stays in the curated class |

- **No s1a skip list is needed.** The fingerprint field stays "none". If a removal is ever needed, a load-time list pinned by sha256 is accepted in place of a rebuild, under the same rules as the s1 list, and the fingerprint then carries its hash.
- Acceptance of s1a does not open the main run: that needs `stage_3_contamination_clear`, which needs the behavioural check on nf1101.

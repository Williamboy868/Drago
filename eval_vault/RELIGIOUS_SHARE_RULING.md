# Statistician ruling: S3-LR audit closed; religious text in s1 and MADLAD (2026-12-19)

> **Figures superseded 2026-12-19** by `FANTE_AND_CORRECTED_MIX_RULING.md` (Fante included, cut documents matched to their addresses): 34.2% not 29.3%, at most 4.10M not 4.41M, new lists and shas, Wikipedia 13 epochs not 14.

Signs no gate. No noise-floor or 138M score exists yet. Religious sites are the 13 domains listed in `tools/religious_by_url.py`, judged from domain names and sample openings. Counts are tokenizer-v0 tokens.

## 1. S3-LR audit: CLOSED
All three runs: 0 skipped steps, 0 spikes, no N1/N2/N4 (final `train_state.pt`, read by the orchestrator). All are valid. **NF_LR = 1e-3 is final.** The religious finding does not reopen it: lr1 is best on EN, T and F separately.

## 2. MADLAD dropped (human, 2026-12-19): what s1a still needs
Options A and B are moot. MADLAD is excluded at load time, like Goldfish and Glot500; no rebuild. The remaining pool is **2,021,342 tokens**: Twi Wikipedia 1,891,647, GhanaNLP Twi 126,060, GlotStoryBook 3,635.

**s1a is accepted when all of these are met for the three remaining sources:**
| Check | State |
|---|---|
| S1: 0 FLORES rows; four names excluded (`goldfish_twi`, `glot500_twi`, `glot500_aka`, `madlad_ak`) | Confirm from the report; infra adds `madlad_ak` to the exclusion list |
| S4, S9 | Accepted |
| **S6** held-out near-duplicate scan: 0 documents flagged | **Blocks** |
| **S7** 13-gram scan: 0 positions on 21 lists | **Blocks** |
| **S8** 8-gram and masked lists, judged by me | **Blocks** |
| **Bible overlap plus jw.org and `yehowa` markers**, 2% rule | **Blocks.** For Wikipedia, marker hits are read, not forced: an article about a church is not scripture |
| Wikipedia stub filter (at most 30% template share) | Blocks; printed by the loader |
| S10 yield | Above the 0.5M advisory line |

Scans may run on the whole s1a set; hits in excluded sources are ignored. A confirmed hit in a kept source needs a rebuild with a removal file, then a rescan.

## 3. What s1 holds
| s1 `fineweb2_twi`, not tagged religious | Documents | Tokens |
|---|---|---|
| Training total | 2,108 | 1,783,331 |
| jw.org | 958 | 775,778 |
| 12 other religious sites | 401 | 353,506 |
| Cut by the blocklist filter (no address left), flagged by marker | 64 | 77,308 |
| **Religious in all** | **1,423** | **1,206,592 (68%)** |

- That is 21% of the 5.61M "non-religious" gold tokens. The real figure is **at most 4.41M**.
- Running the recipe planner on the s1 manifest, religious text is **29.3%** of Akan tokens in the 48M runs (27.1% stable phase, 38.4% decay phase), not 10%. jw.org is 13.7%. These are lower bounds: `fineweb2_fat`, the remaining web pages and the other sources were not checked by address.

| Held-out block T (after all drops) | All | On religious sites | T-clean |
|---|---|---|---|
| val | 82 docs / 78,413 | 47 / 41,342 (53%) | **35 / 37,071** |
| test | 71 docs / 58,823 | 44 / 32,196 (55%) | **27 / 26,627** |

**This is also my error.** I confirmed block T on 2026-12-11 as non-religious from the provenance tag alone, as the spec allowed, and did not check addresses.

## 4. Ruling (a): 48M runs, block T, noise floor
- **Runs: s1 and the 48M bundle stay as they are.** Every 48M arm reads the same mixture, so contrasts between them and their seed spread stay valid. They describe a model with about 29% religious Akan.
- **KD5 is not mine to waive.** RFC-0002 says "religious > 10% of Akan in any phase: block the run until fixed", and by address s1 trips it. **The director must record a deviation for the 48M arms before nf1101 starts**, or before it is used if it is already running. I support the deviation on statistical grounds. This replaces my earlier unconditional "may start now".
- **Block T: T-clean replaces T** in E1, the Akan term A, the guardrails, the noise-floor gate and W3. Full T is reported beside it. The spec always meant these losses to be non-religious.
  - T-clean passes the KD6 size rule (20 documents, 20,000 tokens). Its precision check is still to come and is harder with fewer documents.
  - Documents to leave out: `specs/heldout_T_religious_sites.json`, sha256 `a53e8e1a...`. The carve-out files do not change.
  - The bundle's built-in E1 uses full T. T-clean is computed afterwards from the saved checkpoints, so the bundle is not touched.
- **W4 and W5 Twi prompts come from T-clean only.** 28 eligible `akan_pure` and `akan_light_mix` val documents remain, before the 120-word minimum. At 2 per document that can still supply 40.
- **Block F is open.** Many of its web documents contain religious wording. I need the `fineweb2_fat` addresses for held-out and training. If F-clean falls below 20 documents, F cannot be called non-religious, and the W3 Fante check goes back to the director and the human.

## 5. Ruling (b): 138M main run, for a public model
Leaving the flagged pages as they are is **not acceptable**: religious text would be 24% of Akan while R5 reported 10%. Both cases below are acceptable. In both, the untagged pages of the 12 other sites are skipped.

Planner results, 3.0B tokens, s1 + the three s1a sources, Wikipedia at 14 epochs, `religious_cap` 0.097:
| | Case A: jw.org skipped | Case B: jw.org kept under the religious cap |
|---|---|---|
| Akan share of the run | 3.66% (109.7M) | 3.66% (109.7M) |
| Non-religious Akan | 99.1M | 99.1M |
| Religious share of Akan (stable / decay) | 9.9% / 9.1% | 9.8% / 9.3% |
| jw.org share of Akan | 0% of identified pages | 2.4%, about 2.6M tokens |
| Epochs over religious text | 4.0 | 3.0 |
| Epochs, non-religious | up to 16; Wikipedia 14 | the same |
| Build work | merge one skip list | new loader code to relabel single documents, with tests |

**The choice does not change the amount of ordinary Twi.** It only decides whether jw.org pages take part of the 10% religious share from Bible text.

**Comparability with the 48M runs is the same in both cases.** The 48M runs have a 3.33% Akan share, 29.3% of it religious, and no s1a. W2 and W3 stay single-run checks; nothing is credited to size, data or the jw.org choice. No 138M score may be compared through the noise floor.

**I recommend case A.** It needs less new code, and text in public weights cannot be taken out later. The human decides.
- **Case A** also skips the 5 tagged jw.org training documents (7,269 tokens).
- **Neither case allows the claim "no jw.org text".** `fineweb2_fat`, the cut documents and the other sources were not checked by address.
- **The 48M models contain jw.org text.** Under case A they should not be published.

**List:** `contamination/proposed_skip_religious_s1.tsv`, 1,423 documents, sha256 `776946fc...`, **proposed, not in force**. 64 cut documents are matched by marker, so it is not fully exact. Infra merges it with the 87 entries of 8bee05bb under a new pinned sha, for the main run only, after the Fante documents are added. Case B uses the same list without its jw.org pages.

**Four things infra must change first:**
1. **The planner ignores skipped tokens.** `strata_table` counts the full manifest, so after the skip the `akan_pure` web stratum would be planned for 1,170,938 tokens while 225,903 remain: about **83 epochs** instead of 16. The plan must use the pool after skipping. The 87-entry list was too small, and all English, for this to matter.
2. **R6:** Wikipedia at 16 epochs is 26.5% of Akan, over 25%. Set it to **14** (24.1%).
3. **R5:** with the cap at 0.10 the stable phase comes out at 10.1-10.2% and fails. Set `religious_cap` to **0.097** for the main run. R5 must count tagged, listed and marked documents.
4. **R2:** check the merged sha for the main run; 8bee05bb stays for all 48M runs.

**R8 amended.** As I wrote it, R8 would always fail: the registered recipe gives Khan Academy text 3.5 epochs (6.8M tokens) and a 6,388-token `.gh` stratum 1.3. Both come from fixed recipe shares, not from this decision. R8 now allows these two named strata up to 4 epochs; every other English stratum stays at 1.0.

All figures are re-computed once the Fante addresses are in.

## 6. Ruling (c): what the paper must say
1. The tag-based religious detector missed most jw.org text. Give the table in section 3, and the 13 domains.
2. Non-religious human-written Akan in s1 is "at most 4.41M tokens", not 5.61M.
3. The 48M models were trained with 29.3% religious Akan by the recipe plan, against a registered cap of 10%, as a recorded deviation. The final version uses the realised share from the run's epoch table.
4. All religious shares are lower bounds: they come from addresses and markers, not from reading every document.
5. Twi loss is reported on T-clean and on full T, stating that the split was made after the learning-rate runs and before any other score.
6. MADLAD was examined and dropped, with the reason.

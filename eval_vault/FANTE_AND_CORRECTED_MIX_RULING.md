# Statistician ruling: Fante addresses, corrected 48M mixture, W2/W3 (2026-12-19)

> **2026-12-19, later:** the human approved list A, W3 Fante as "not tested", and FU-6. Open items on these below are closed; see `specs/heldout_loss.md` v1.4.0.

Follows `rfcs/RFC-0002-AMENDMENT-KD5.md`. Signs no gate. No noise-floor or 138M score exists. **The figures here replace those in `RELIGIOUS_SHARE_RULING.md`.** Shares come from the recipe planner, not from a run's epoch table.

## 1. Counts
**All 183 training documents cut by the blocklist filter now have an address**, recovered by matching their text to the originals (at least half of their 8-word shingles). The marker rule for the 64 documents is withdrawn. 112 cut documents are jw.org pages: 108 Twi, 4 Fante.

**Ten sites added**, from sample openings: churchofjesuschrist.org, islamhouse.com, emmanuel.org.uk, ko.player.fm, transology.info, ngbible.com, vanipedia.org, femissionaria.blogspot.com, bjnewlife.org, anti-el7ad.com. Not listed because unclear: message-for-you.net (automatic translation), jucelinoluz.news.

| Untagged training text | Total tokens | Religious sites | Was |
|---|---|---|---|
| `fineweb2_twi` | 1,783,331 | 1,285,302 (72%); jw.org 885,224 | 1,206,592 |
| `fineweb2_fat` | 290,966 | 226,975 (78%); jw.org 89,327 | not counted |
| **Non-religious gold in s1** | 5,614,100 | **at most 4,101,823 left** | 4.41M |

Of the Twi increase, 32,769 tokens come from the new sites and 45,941 from recovered addresses.

| 48M runs on s1 as built (plan) | Whole run | Stable | Decay |
|---|---|---|---|
| Religious share of Akan | **34.2%** (was 29.3%) | 31.5% | 45.4% |
| jw.org share of religious | 45.7% | 43.7% | **51.3%** |

So the second half of KD5 is tripped in the decay phase too. The director's deviation already covers both halves.

## 2. Held-out blocks
| Block | val docs / tokens | test docs / tokens | Size rule (20 docs, 20,000 tokens) |
|---|---|---|---|
| T-clean | 34 / 36,842 (was 35 / 37,071) | 27 / 26,627 (unchanged) | **Passes** |
| F-clean | 10 / 17,539 | 6 / 11,260 | **Fails on both counts, both splits** |

List: `specs/heldout_religious_sites.json`, sha256 `4d50b419...`. It replaces `heldout_T_religious_sites.json`.

**Fante cannot be measured on non-religious text**, and no new set can be carved: nf1101 trains on the Fante text that is left.
- **W3 Fante, my recommendation:** it stops being a must-pass check. Full block F is reported with its religious share (50% of tokens in val, 68% in test) and supports no Fante claim. Keeping it must-pass would favour nf1101, which trains on the sites the 138M skips. **The human and the director decide**, since W3 is frozen.
- **E1 and the Akan term A:** under KD6 a failed block goes to the director. I propose A = T-clean alone, with F reported only. This also touches the Fante half of guardrails G-b, KD2 and KS3.
- **LR138 uses E1c = 0.5 EN + 0.5 T-clean** in its pre-registered rule, same margin. Infra passes the held-out list to the val scorer.
- **W4 prompts from val, before the 120-word minimum:** 27 Twi documents can still supply 40. Only 7 Fante documents remain, 5 of them with 120 words, so **at most 10 prompts** (corrected; `specs/register_control.md` section 11).

## 3. Precision
**Not run.** It needs two things:
1. The FU-6 ruling, still open. It must come before any checkpoint is used for this check.
2. Per-document losses from a trained checkpoint. No local file has them.

What the files do show, with effective documents = (sum of bytes)² / sum of squares:
| Block | Effective documents, val / test | Spread per document needed for a half-width of 0.005 |
|---|---|---|
| T-clean | 12.0 / 5.6 | 0.0088 / 0.0060 |
| F-clean | 3.0 / 2.9 | 0.0044 / 0.0043 |

**I expect the 0.005 rule to fail on T-clean.** T-clean test rests on a few long documents, so its interval will be wide and may be too optimistic. FU-6 now matters more.

## 4. Skip lists: A APPROVED by the human 2026-12-19, B unused
| File in `contamination/` | Entries | sha256 | Use |
|---|---|---|---|
| `merged_skip_A_jw_skipped.tsv` | 1,810 = 87 + 1,723 | `7816e0d2...` | Main run if jw.org is out; the corrected 48M seeds in either case |
| `merged_skip_B_jw_kept.tsv` | 595 = 87 + 508 | `581587bf...` | Main run if jw.org stays |
| `jw_documents_s1.tsv` | 1,210 | `9a8cd822...` | Documents to relabel as religious if jw.org stays |

`proposed_skip_religious_s1.tsv` (1,723 documents, 5 of them tagged jw.org) now has sha256 `6a8a4d78...`, replacing `776946fc...`. The merged files use the loader's format, but **infra must load-test them on the full shards**: the English shards are not on this machine.

**Main run plan, 3.0B tokens, `religious_cap` 0.097. Wikipedia goes to 13 epochs, not 14:** at 14 it is 25.4% of Akan and fails R6.
| | jw.org out | jw.org kept |
|---|---|---|
| Akan share of the run | 3.41% | 3.41% |
| Non-religious Akan | 92.3M tokens | 92.3M tokens |
| Religious share, stable / decay | 9.9% / 9.0% | 9.8% / 9.3% |
| jw.org share of religious | 0% of identified pages | 27% |
| Wikipedia share of Akan | 24.1% | 24.1% |

## 5. NF_LR = 1e-3 on the corrected mixture: reuse accepted, with one check
- **It breaks my own rule.** The Akan share of the learning-rate runs and the noise-floor seeds had to agree within 5%. It is 3.33% against 2.42% planned, 27% lower.
- **Why I still accept it:** only about 0.9% of all training tokens change, the grid steps are about 3x apart, and lr1 leads by 0.099 against a margin of 0.01. It also leads on English alone by 0.073.
- **What is missing:** T and F were about half religious, so the ranking on T-clean is unknown.
- **Check:** score the three saved learning-rate checkpoints on T-clean val, before corrected seed 1101 starts. If lr1 is lowest on E1c by more than 0.01, 1e-3 stands. If not, the grid is re-run on the corrected mixture.

## 6. New C1 for the ten corrected seeds (`CHAINED_NOTEBOOK_RULING.md`)
The chain ends after the main run. The seeds are a separate block that needs its own human go-ahead.

**C1, all ten seeds 1101-1110:**
1. One new frozen 48M bundle, its sha recorded before the first seed.
2. s1 manifest 50959f34; s1a refused.
3. Skip list `7816e0d2...`.
4. Recipe c1 with `religious_cap` 0.097. At 0.10 the stable phase plans 10.15% and fails KD5.
5. Epochs planned from the pool left after skipping; maximum 16, plus the one-window overshoot of at most 6%.
6. Pool ratio 0.133; planned Akan share 2.42%, realised within 5% of it.
7. Same recipe hash, excluded strata and epoch table for all ten. The data order differs by seed only, and later 48M arms repeat it seed for seed.
8. KD5 audit passes in each phase before the first seed.

**C2, C4 and C5 stand**, with C4 now covering 1101 to 1110. **C3 is replaced:** all ten seeds come from one environment. If it changes partway, stop and ask me. The s1 nf1101 is never pooled.

Fingerprints can only be pinned once the bundle exists. I check them then.

## 7. W2 and W3 with nf1101 as the comparison model
- **W2: valid.** The BLiMP threshold is absolute, and the English comparison is untouched.
- **W3 Twi on T-clean: valid as a single-run check, and weaker than before.** nf1101 saw about a third religious Akan, so the 138M should win more easily. A pass shows only that the 138M beats this fallback model.
- **Wikipedia overlap:** T-clean holds 5 val and 5 test Wikipedia pages, and s1a adds the Twi Wikipedia dump. S6 and S7 must pass, and W3 is also reported without those pages.
- **W3 Fante:** not testable as a non-religious check (section 2).
- **Wording:** "138M on the corrected s1 + s1a mixture against a 48M model with about 34% religious Akan". Nothing is credited to size, data or recipe.

## 8. Paper: figures to change
34.2% planned religious Akan in the 48M s1 runs, replaced by the realised share; at most 4.10M non-religious gold tokens; 23 listed sites; about 78% of source-labelled Fante web text is religious; no non-religious Fante result can be reported.

## 9. Addition to C1 (2026-12-19)
The corrected 48M seeds use the same three planner fixes as the main run (`MAINRUN_138M_RULING.md` section 6). With pool ratio 0.133, the available tokens in the R7 rule are the subsampled pool, so a tiny stratum is never planned above its subsampled share. The `.gh` clamp should have no effect at 0.4B tokens. The planned Akan share (2.42%) is recomputed, and the fixes are in the bundle before seed 1101. The s1 nf1101 and its bundle 55c0cef8 are not touched.

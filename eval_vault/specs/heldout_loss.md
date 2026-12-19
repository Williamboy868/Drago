# Spec: held-out loss sets built from the private hub (SPEC ONLY, v1.2.0, 2026-12-08)

> **For infra: the v1.1.0 SELECTION IS UNCHANGED. Do not rebuild the carve-out.** Sections 1 and 2 (document rule, book rule, religious rule, fractions, prefixes, leak protection) are word for word those of v1.1.0. v1.2.0 changes only how the held-out documents are grouped when losses are computed (sections 3, 4, 6, 7), because the data has no per-document variety label. The shard report already planned (documents, bytes and tokens per source, source-assigned variety, religious or not, and split) is all that v1.2.0 needs.

Owner: evaluation-statistician. Audience: infra, who implements this at tokenise/shard time (`src/drago_data/tok/heldout.py` is the shared module). The statistician has no access to the private hub; nothing below was checked against the data. Every count marked "to report" is unknown until infra reports it. A copy of this file is at `state/handoff/heldout_loss_spec.md`.

**Change from v1.1.0** (made before any model was trained or scored; reason and audit note in `RULINGS_CHECK.md` section G): the Akan loss is no longer split into Asante, Akuapem and Fante. The pipeline has no variety classifier; variety exists only as a source-level label. The Akan term is now built from two blocks that the labels can support: **T** (Twi and unlabelled Akan) and **F** (source-labelled Fante), weighted 2/3 and 1/3.

**Changes from v1.0.0 to v1.1.0** (all made before any model was trained or scored):
1. The Bible-chapter rule is **removed**. Final documents carry no book or chapter ids, so it cannot be applied. Religious text now follows the document rule of its source (section 1.3).
2. The book rule no longer needs a work-wide paragraph offset. Blocks are numbered **inside each final document** and keyed by that document's `text_hash` (section 1.2).
3. `fineweb2_fat` fraction raised from 0.05 to **0.15** (section 1.1), because 5% of the measured 0.56M-token pool cannot reach 20K tokens per split.
4. KD6 is stated per split and per variety (section 3).
5. Sizes, tiers and the token layout follow RFC-0003 and the amended RFC-0002: 48M proxies at 0.4B tokens, the 89M check, 139.6M v1 at 3.0B tokens, context 2,048, layout `<|bos|>`, optional tag, text (`specs/document_layout.md`).

Anything already selected under v1.0.0 with the document rule stays selected: the document rule, its prefix strings and its other fractions are unchanged. Raising the Fante fraction only adds documents.

## 0. Why this spec exists
RFC-0003 endpoint E1, guardrails G-a, G-b, G-c, kills K1, K5, K7, and RFC-0002's H2, H5, KD2, KD3, KS1, KS3, KS4 all need held-out sets for English, maths and each Akan variety. The pipeline holds out only one MoE learner section per year and variety and the official test/validation splits of speech corpora. RFC-0003 section 6.3 item 7 therefore blocks every run from S3-LR onward until this carve-out exists and the statistician has confirmed infra's report.

## 1. Selection rules (deterministic; inputs are only fields that exist: `source`, `variety`, provenance/risk tags, `register`, `text_hash`, `text`)

Notation: `u(prefix, key) = int(sha256(prefix + "|" + key).hexdigest()[:16], 16) / 2**64`.

### 1.1 Document rule
A final training document is held out when `u("drago-heldout-v1", text_hash) < f(source)`.
Within held-out documents, `u("drago-heldout-split-v1", text_hash) < 0.5` is **val** (tuning, checkpoint selection, noise floor, P1-exit thresholds); otherwise **test** (locked, Stage 6 only).

| Source | f | Pool (measured, `state/task_ledger.md`) | Expected held-out (estimate) | Notes |
|---|---|---|---|---|
| `c_fineweb_edu_s3` | 0.0005 | 7.97B tokens | about 4.0M tokens | English, primary |
| `c_fineweb_edu_s2` | 0.0010 | 2.08B | about 2.1M | English score-2 band |
| `c_finemath_4plus` | 0.0040 | 0.527B | about 2.1M | maths loss |
| `c_cosmo_*` | 0.0100 | 0.131B | about 1.3M | synthetic maths, reported separately |
| `fineweb2_twi` | 0.05 | 6.90M | about 0.35M, of which non-religious about 0.12M | 64% of characters are `bible_web` |
| `fineweb2_fat` | **0.15** | 0.56M | about 84K, religious share unknown | see section 3 |
| `ia_akan` | section 1.2 | 3.62M, of which `bilingual_reference` 2.03M | about 80K | |
| `moe_curriculum` | existing rule | 1.21M | to report | one learner section per year x variety; teacher counterparts removed |
| `waxal_aka`, `kasaspeech`, silver sources | none | | | speech text never enters a held-out loss endpoint; official test splits are used as in section 5 |

Cost stated plainly: the Fante fraction removes about 15% of the Fante web text from training. That is the price of a Fante guardrail that can be computed. The alternative is no Fante number at all (KD6).

### 1.2 Book rule (`ia_akan`), per document
Applies to each `ia_akan` final document that is not `register = bilingual_reference` (those are never held out, RFC-0002 row 31).
1. Split the document's `text` into paragraphs: maximal runs of non-empty lines separated by one or more blank lines. If the text has no blank line, each non-empty line is a paragraph. Infra reports which case each document used.
2. If the document has **fewer than 120 paragraphs**, the document rule applies with `f = 0.05` and the whole document is held out or kept.
3. Otherwise number the paragraphs from 0 inside the document. Block `b` holds paragraphs `40b .. 40b + 39`. Block `b` is held out when `u("drago-heldout-v1", text_hash + "|" + str(b)) < 0.05`, where `text_hash` is the hash of the **whole original document**.
4. Each held-out block becomes one held-out document (paragraphs joined by a blank line). Its split is `u("drago-heldout-split-v1", text_hash + "|" + str(b)) < 0.5` for val.
5. The paragraph directly before and the paragraph directly after a held-out block are dropped from training. The training text is cut at each removed stretch into separate training documents, so no training n-gram spans a held-out block.
6. A work that the pipeline stores as several final documents is handled document by document. No work-wide numbering is needed.

In code this is `book_block_heldout(text_hash, block)` with `offset = 0`: the key changes from `work_id` to `text_hash`.

### 1.3 Religious text (replaces the Bible-chapter rule)
- A document is **religious** when it carries a religious provenance tag (`bible_web` and the other religious tags of `configs/data/`; infra lists the tag set in its report). No other signal is used.
- Religious documents follow the rule of their source: the document rule in `fineweb2_twi` / `fineweb2_fat`, the book rule in `ia_akan`. They form the stratum `religious`. They are **never** part of the primary Akan loss, of any per-variety guardrail or of the H5 endpoint, which are non-religious by definition.
- **What this cannot do.** The same Bible passage in a different translation, version or variety stays in training, because nothing in the data links the two. The religious held-out loss therefore measures the religious register on content the model has partly seen in other wording. It is reported as `religious_loss (content partly seen)` and supports no claim. No endpoint, guardrail or kill criterion in RFC-0003 or the amended RFC-0002 uses it, so nothing decisive is lost.
- What still protects it: section 2 removes exact copies, near-duplicates and any 13-gram overlap of the held-out religious documents from training, so a verbatim copy of the same translation cannot remain.
- RFC-0002 PR-6(b) (verse-ID matching against a Bible-domain eval) has no eval to serve: no Bible-domain benchmark is in the suite and Nsanku was not found. If one is added later, a verse-ID field has to be added to the pipeline first.

## 2. Leak protection (all required before any training shard is written)
1. Held-out documents and blocks go to `holdout_staging/<source>/` and never enter `final/` or a training shard.
2. Near-duplicates of held-out documents are removed from training by the existing holdout-first dedup (the mechanism already used for the MoE sections), across all sources.
3. `holdout_blocklists.py` builds `holdout_<source>.txt` (13-gram, same header) for every held-out source, including the English and maths sources, and the tokenise/shard filter applies them.
4. The verification scan of `CONTAMINATION_PLAN.md` includes these lists: 0 hits required.
5. Proxy runs subsample the Akan training pool (ratio 0.133 at 48M, 0.25 at 89M; RFC-0002 section 0.3). **Held-out sets are never subsampled** and are identical at every tier.
6. The continuation phase of RFC-0003 section 13 draws unseen English and maths documents: the document rule is applied to the whole 10.71B-token pool now, so those documents are already clean of held-out text.

## 3. Strata, blocks and the size check (KD6)

**Fields used.** For every held-out document: `source`, `variety` as assigned by the source configuration (asante / akuapem / fante / unknown; there is no classifier and no confidence score), religious or not (provenance tag), `register`, UTF-8 bytes, tokens (tokenizer v0), `text_hash`, split.

**Eligible text.** Gold, human-written, non-religious held-out documents from the document rule, the book rule and the MoE rule. Speech transcripts, silver text, `bilingual_reference` and religious documents are never eligible.

**Blocks, by a rule that needs only the reported table:**
| Block | Membership | Sources expected |
|---|---|---|
| **F** (source-labelled Fante) | eligible documents whose source-assigned variety is `fante` | `fineweb2_fat`; MoE Mfantse sections |
| **T** (Twi and unlabelled Akan) | every other eligible document: variety `asante`, `akuapem` or `unknown` | `fineweb2_twi`; `ia_akan`; MoE Asante and Akuapem sections |

Sub-strata, reported only: each (source, source-assigned variety) cell, for example `moe_curriculum / akuapem`.

**A block or sub-stratum is "measurable" in a split when it holds at least 20,000 tokens and at least 20 documents in that split.** Otherwise it is "not measurable" in that split and no number for it is reported as a result.

**KD6 (operational).** Block F must be measurable in val and in test. Block T must be measurable in val and in test. Infra's shard report decides this mechanically: sum tokens and documents over the cells of each block, per split. **Status: unverified until the shard report arrives.** If a block fails, the Akan term of section 4 cannot be computed as registered; the case is escalated under KD6 and no evaluated run starts until the director has ruled. The block is never dropped silently.

## 4. Metrics (framework-neutral; token layout in `specs/document_layout.md`)
- **Loss per byte.** For a set S of documents: `L(S) = total negative log-likelihood of the scored tokens (nats) / total UTF-8 bytes of the documents`. Documents are scored untagged, each from `<|bos|>`, in windows of 2,048 tokens with stride 1,024 (layout rule 6).
- **EN loss** = losses of `c_fineweb_edu_s3` and `c_fineweb_edu_s2` weighted 0.8 : 0.2.
- **Block losses.** `L_T = L(block T)` and `L_F = L(block F)`: all documents of the block in the split, pooled by bytes.
- **Akan term** `A = (2/3) x L_T + (1/3) x L_F`.
  The weights are fixed and do not depend on how many documents each block holds. They keep Fante at the one third it had in the registered mean of three varieties; the two thirds that belonged to Asante and Akuapem go to the one block that contains them.
- **E1 aggregate** = `0.5 x EN + 0.5 x A` (RFC-0003 section 3.3; RFC-0002 section 4.4).
- **H5 endpoint** = `A`.
- **Guardrail units.** Wherever an RFC says "each Akan variety", the units are **block T and block F**. Wherever it says "Akan aggregate", it is `A`.
- **Relative guardrails** (1% rules: G-b, KD2, KS3): `(L_arm - L_ref) / L_ref` per seed pair with the same seed, for `A`, `L_T`, `L_F` and EN; then IQM and interval across seeds.
- **K5:** per seed pair, the ratio `L(L-48) / L(D-P-tok)` for block T, for block F and for English; IQM over the 10 pairs. K5 fires if the IQM ratio of T or of F, divided by English's IQM ratio, exceeds 1.03 (point estimate; the interval is reported).
- **KD3:** `A` on **val** at the 50, 60, 70 and 80% checkpoints; "rises" = the least-squares slope over 60, 70, 80% is positive with its 95% interval across the 10 seeds excluding 0.
- **Continuation trigger** (RFC-0003 section 13.1, measure d): `A`, `L_T` and `L_F` on val.
- **RQ8 curve:** E1 aggregate on val at every 10% of tokens.
- **Reported only, never a guardrail or an endpoint:** the loss of every measurable sub-stratum (per source and source-assigned variety); maths loss (FineMath; Cosmopedia); `religious_loss (content partly seen)`; losses under the correct and the wrong register tag.

**What the labels do and do not mean.**
- Block T is not "Asante" and not "Akuapem". It holds web text and books with no variety label, plus school text in both varieties. It may contain some Fante books from `ia_akan`.
- Block F is Fante **by source label**. The language identification behind `fineweb2_fat` has not been checked.
- `moe_curriculum / asante` and `moe_curriculum / akuapem` are the only text with a known Twi variety. Each is a few sections of one school textbook series. A difference there cannot be separated from a difference on textbook prose, so these cells are reported and carry no rule.

## 5. Speech test splits (already in `holdout_staging/`)
| Set | Split | Unit | Metric | Role |
|---|---|---|---|---|
| WAXAL `aka` ASR | validation = dev, test = test | unique transcript; a transcript that also occurs in any training document is dropped and counted | loss per byte, untagged | spoken Akan loss; reported; not in E1 or the H5 endpoint |
| KasaSpeech | validation = dev, test = test | unique transcript absent from the train split (read-prompt corpus) | loss per byte untagged and under `<|twi-en|>`; English-word rate | second code-switch loss; if fewer than 300 unique transcripts survive, reported only |
| ghana_podcasts, twi_health_google, kumawood_stt | official validation/test where they exist | merged unit | loss per byte | silver-like loss; diagnostic inside H5 only |

## 6. Precision rule (replaced by v1.4.0 at the end of this file; the 0.005 figure is still published)
For each stratum the document-bootstrap 95% half-width of `L(S)` is computed on the baseline (10,000 reps). Required: at most 0.005 nats/byte for EN, for block T and for block F. The selection is frozen at v1.1.0 and fractions are not raised again; a block that misses the precision is escalated under KD6 before any looped run.

## 7. What the statistician receives, and the confirmation step
The stratum table (documents, bytes, tokens per source x source-assigned variety x religious x split), the selection manifest as hashes, the sha256 of every held-out parquet file, the holdout blocklist hashes and the list of religious tags used. The statistician forms blocks T and F from the table, applies the 20,000-token and 20-document rule of section 3, checks sections 1 and 6, and writes the result to `eval_vault/heldout_confirmation.json`. Until that file says `confirmed`, no run from S3-LR onward may start (RFC-0003 section 6.3 item 7).

## Amendment v1.3.0 (2026-12-19): T-clean, and Fante as a one-way check
Basis: `rfcs/RFC-0002-0003-AMENDMENT-AKAN-EVAL.md`. Replaces section 4 where they differ. The held-out files do not change. No T-clean, F-clean, noise-floor or 138M score had been seen.
- **T-clean** = block T without the documents in `specs/heldout_religious_sites.json` (sha256 `4d50b419...`): 34 val, 27 test documents.
- **A = L(T-clean). E1 = 0.5 EN + 0.5 L(T-clean).** The old A and E1 (full T and full F) are reported beside them.
- **Guardrails G-b, KD2, KS3, KE2:** units are EN, T-clean and **full block F** (27 val, 25 test documents). Per seed pair, `(L_arm - L_ref) / L_ref`, then the IQM. **Breach = IQM above +1.0%.** The spec did not say whether the point value or the interval decides; it is the point value, as already written for K5. The interval is reported.
- **G-b "in aggregate"** now equals its T-clean check, because A is T-clean alone.
- **K5:** unchanged formula, limit 1.03, on T-clean and on full F.
- **Full F is one-way.** A breach rejects the arm. No breach is reported as "no harm detected on a mostly religious Fante set".
- **Scope:** only for arms that read the same Akan mixture rules. It is not used for the 138M against the s1 nf1101.
- **Noise gate:** condition 4 of `NOISE_FLOOR_PLAN.md` still requires a 95% noise floor of at most 1.0% on full F. Above that, the Fante check would reject arms by chance, and the case goes to the director.
- W3 Fante and the precision rule: settled in v1.4.0 below.

## Amendment v1.4.0 (2026-12-19): precision rule (FU-6) and W3 Fante, in force
Accepted by the human on 2026-12-19, before any precision check or T-clean score (`state/verification_state.yaml`; `rfcs/RFC-0002-0003-AMENDMENT-AKAN-EVAL.md` sections 4 and 5).
- **Precision rule:** on corrected noise-floor seeds 1101 and 1102, the 95% half-width of the paired relative loss difference is at most 0.25%, for EN and for T-clean, in val and in test. The bootstrap draws whole documents, 10,000 reps.
- **Additions:**
  1. The old figure (half-width of the loss itself, limit 0.005 nats/byte) is still published and marked as failing if it fails.
  2. A favourable E1 or T-clean result counts only if its sign holds without the T-clean document with the most bytes.
  3. In any real comparison, a T-clean half-width above the guardrail limit means "not resolved", and the arm is not adopted.
  4. No second loosening. If T-clean misses 0.25%, no Akan-dependent E1 result is claimed, the noise-gate condition is not met, and the case goes to the director.
- **Test split:** seeds 1101 and 1102 are scored on test for this check only. Only the half-widths are reported, never the test losses or their differences.
- **W3 Fante:** reported as "not tested", never "passed". Full block F is reported with its religious share. W3 Twi stays must-pass, on T-clean.

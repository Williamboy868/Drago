# Spec: held-out loss sets built from the private hub (SPEC ONLY, v1.0.0, 2026-12-08)

Owner: evaluation-statistician. Audience: the infra role, who implements this in a Kaggle notebook next to the data pipeline. The statistician did not and may not access the private hub; nothing below was checked against the data. Every count marked "to report" is unknown until infra reports it.

## 0. Finding that makes this spec necessary
RFC-0001 endpoint E1 and RFC-0002 section 4.4 need held-out sets for English, maths and each Akan variety, non-religious and religious separately ("MoE held-out sections, web and IA held-out"). The pipeline as read on 2026-12-08 (`src/drago_data/holdout.py`, `splits.py`, `configs/data/holdout.yaml`, `sources.yaml`) holds out only (a) one MoE learner section per year x variety and (b) the official test/validation splits of speech corpora. **No held-out split exists for FineWeb-Edu, FineMath, Cosmopedia, FineWeb2 Twi/Fante or the Internet Archive books.** Without them E1 cannot be computed. They must be carved out before tokenising and sharding.

## 1. Selection rule (deterministic, document level, applied to the post-dedup `final/` pool)
- A final training doc becomes held-out when `u = int(sha256("drago-heldout-v1|" + content_hash)[:16], 16) / 2**64 < f(source)`.
- Within the held-out docs, `v = int(sha256("drago-heldout-split-v1|" + content_hash)[:16], 16) / 2**64`: `v < 0.5` is **val** (dev: LR tuning, checkpoint selection, noise floor), otherwise **test** (locked, Stage 6 only). RFC-0001 section 3.5 requires the tuning split to be disjoint from the test split; this rule gives that.
- Fractions `f` and targets:

| Stratum (source) | f | Target size | Notes |
|---|---|---|---|
| `c_fineweb_edu_s3` | 0.0005 | about 4M tokens (2M val, 2M test) | English, primary EN loss |
| `c_fineweb_edu_s2` | 0.0010 | about 2M tokens | English score-2 band; reported separately and pooled by training share |
| `c_finemath_4plus` | 0.0040 | about 2M tokens | "maths loss/byte" (RFC-0001 secondary) |
| `c_cosmo_*` | 0.0100 | about 1.3M tokens | synthetic maths; reported separately |
| `fineweb2_twi`, `fineweb2_fat` | 0.05 | about 0.35M + 0.03M tokens | by `domain` (bible_web vs other) and `variety` |
| `ia_akan` (not `bilingual_reference`) | section rule below | about 5% of each work | books: hold out sections, not whole works |
| `moe_curriculum` | existing 9 sections | to report | already held out; teacher counterparts already removed |
| silver sources | none | | silver never enters a held-out loss endpoint (RFC-0002 section 4.10) |

- **Books (`ia_akan`).** 17 docs cannot be split by document. Each work is cut into consecutive blocks of 40 paragraphs; block `b` of work `w` is held out when `sha256("drago-heldout-v1|" + work_id + "|" + str(b))` gives `u < 0.05`. The paragraph before and after a held-out block are dropped from training (no 13-gram may straddle the boundary). `bilingual_reference` works are excluded from held-out sets (RFC-0002 row 31).
- **Bible text (all sources with a verse or chapter id).** Held out by chapter across every version: chapter `(book, chapter)` is held out when `sha256("drago-heldout-bible-v1|" + book + "|" + str(chapter))` gives `u < 0.03`, and that chapter is then removed from training in **every** translation and variety. Otherwise the same chapter in another translation stays in training and the religious held-out loss measures memorised content. Web Bible text without ids (`bible_web`) falls under the document rule and is reported as `religious_web`.
- English fractions are tiny on purpose: the loss is the cheapest metric to make precise and English is plentiful. Akan fractions are 5% because the pool is small; 5% of non-religious gold is the price of a measurable per-variety guardrail.

## 2. Leak protection (all required before any training shard is written)
1. Held-out docs move to `holdout_staging/<source>/` and never enter `final/`.
2. Near-duplicates of held-out docs are removed from training with the existing holdout-first dedup (the same mechanism as for the MoE sections).
3. `holdout_blocklists.py` builds `holdout_<source>.txt` for every new held-out source (13-gram, same header) and the tokenise/shard filter applies them.
4. The contamination scan of `CONTAMINATION_PLAN.md` includes these lists: 0 hits required.
5. Proxy runs subsample training data (RFC-0002 row 19); held-out sets are never subsampled.

## 3. Strata and reporting (aggregate tables only leave the notebook)
For every held-out doc keep: `source`, `variety` (asante / akuapem / fante / unknown, with classifier confidence), `domain` (religious / non-religious), `tier` (gold only), `register`, `en_word_share`, byte length. Infra reports per stratum and split: docs, bytes, tokens (tokenizer v0). The statistician needs these counts to (a) confirm **KD6** (Mfantse non-religious held-out >= 20K tokens) and (b) fix the weights below.

## 4. Metrics (framework-neutral)
- **Loss per byte.** For a stratum S: `L(S) = sum over docs of the document's summed token negative log-likelihood (nats) / sum over docs of UTF-8 bytes`. Documents are scored untagged (no register token), each from its document-start token, in windows of the training context length (2,048 at proxy scale) with a stride of half the window; only the second half of each later window is scored, so every token is scored once with at least half a window of context.
- **EN loss** = `L(c_fineweb_edu_s3 ∪ c_fineweb_edu_s2)` weighted by their training-token shares (about 0.8 : 0.2, RFC-0002 section 2.3).
- **Akan loss per variety** (asante, akuapem, fante) = `L` over that variety's **non-religious, gold, human-written** held-out docs: web + IA + MoE, pooled by bytes. Docs with variety `unknown` or classifier confidence below the pipeline's threshold are reported as a fourth stratum and are not in any per-variety number.
- **Akan aggregate** = unweighted mean of the three variety losses. **E1 primary aggregate** = `0.5 * EN + 0.5 * Akan aggregate` (RFC-0001 section 3.2; identical in RFC-0002 section 4.4).
- **H5 endpoint** (RFC-0002 section 4.10) = the same Akan aggregate; speech-derived and silver-like text is excluded by construction.
- **Secondary, reported:** religious Akan loss (verse-held-out chapters; `religious_web`); maths loss (FineMath; Cosmopedia); per-source losses; tagged-condition losses (correct tag and wrong tag, RFC-0002 section 4.11a) on docs that are tag-eligible.
- **KD3** (Akan held-out loss rising over the last 25% of the stable phase): the Akan aggregate on **val**, at every checkpoint (at least every 5% of tokens), compared across the last 25% of the stable phase; "rises" = the least-squares slope over those checkpoints is positive with its 95% CI (across seeds) excluding 0.
- **RQ8 curve:** the E1 aggregate on val at every 10% of tokens.
- Relative guardrails ("no worse than X by more than 1%"): `(L_arm - L_ref) / L_ref` per seed pair, then IQM and CI across seeds.

## 5. Speech test splits (already in `holdout_staging/`; spec for their use)
| Set | Split | Unit | Metric | Role |
|---|---|---|---|---|
| WAXAL `aka` ASR | validation = dev, test = test (speaker-disjoint upstream) | unique transcript (exact-duplicate transcripts collapsed; a transcript that also occurs in any training doc is dropped and counted) | loss per byte, untagged | "spoken Akan" loss; reported; **not** in E1 or the H5 endpoint |
| KasaSpeech | validation = dev, test = test | unique transcript; drop every transcript whose text occurs in the train split (read-prompt corpus: 32,951 train rows share text with held-out rows per the task ledger) | loss per byte untagged and under `<|twi-en|>`; English-word rate with the lab detector | second code-switch loss beside AsanteTwiSenti; report how many unique transcripts survive; if fewer than 300, report only |
| ghana_podcasts, twi_health_google, kumawood_stt | official validation/test | merged unit | loss per byte | machine transcripts: "silver-like" loss, reported only inside H5 as a diagnostic (a silver win here is expected and proves nothing) |

Sampling: all units of the split are scored (no subsampling); sizes to report.

## 6. Size check and precision rule
For each stratum, compute the document-bootstrap 95% half-width of `L(S)` on the baseline (10,000 reps). Requirement: half-width <= 0.005 nats/byte for EN and for each Akan variety. If a stratum misses it, its fraction `f` is raised before the first proxy run (never after results), or the stratum is declared not measurable and escalated (this is KD6 for Fante). Model-to-model comparisons use the same docs, so most of this sampling error cancels; the rule guards against a held-out set too small to be stable.

## 7. What the statistician receives
Aggregate tables per stratum and checkpoint (bytes, nats, docs), the selection manifest as content hashes (no text), the sha256 of every held-out parquet file (to record in `MANIFEST.json`), and the holdout blocklist hashes. Held-out text itself stays on the hub under `holdout_staging/`; scoring runs there.

# drago_data: P1 data-preparation pipeline (design)

Data infrastructure only (no model or method code). Owner: systems-infra-engineer. Date: 2026-12-03.
Binding inputs: `state/verification_state.yaml` (`data_recipe_draft`, standing policy: licence risk accepted, never drop for licence, always record provenance),
RFC-0001 row 31 (text normalisation) and Q6, manifests in `state/data_sources/`.
Mixing ratios, up-sampling and the Bible cap enforcement are NOT here (RFC-0002). Shards are addressable so the mixer can do it.

## 1. Stage diagram

```
 manifests / HF / local ──► [a] ingest adapters (shard = PDF | IA item | parquet row-group range | file)
                              │  [b] extract: pypdf + header/footer/page-number strip; djvu OCR tidy
                              ▼
   STAGE 1 (per shard, resumable, parallel-safe; writes stage1/<source>/<shard>.parquet + .done.json)
   [c] normalise (NFC, look-alike table, apostrophe, old-orthography hook)
   [g] PII scrub (before anything is sampled or written)
   [d] LID per sentence (GlotLID) → lang, twi_share, en_share, code_switched; variety stub
   [f] MT/junk heuristics (tag or drop per rule)
   [e] quality filters (akan | en | en_light configs) → drop counts + dropped samples
   [i] eval decontamination (13-gram hash blocklist file, supplied later)
   [j] holdout routing (MoE: 1 learner section per year x variety) ──► holdout_staging/ (never training)
                              ▼
   STAGE 2 (global, resumable, state pickled after every shard)
   [h] holdout docs registered first → exact dedup → MinHash-LSH near-dup (scope-aware) → optional line boilerplate
                              ▼
   final/source=…/lang=…/variety=…/tag=…/<shard>.parquet  +  final/_index.jsonl (sha256, n_docs)  +  reports/stats.{json,md}
```

Why this order: PII first so dropped-sample files for native-speaker review and all shards never contain raw PII. Normalisation before LID so e-open/o-open
are canonical when LID and the stopword/char heuristics see them. Decontamination before holdout/dedup so a leaked doc never enters the dedup index.
Holdout docs enter the dedup index before any training doc, so near-copies of held-out sections (L/T versions, "-1" re-uploads) are removed from training.

## 2. Tool choices and reasons

| Choice | Reason |
|---|---|
| **datasketch** (MinHash + LSH) instead of datatrove | The Akan pool is tiny (<~65 MB) and needs custom logic datatrove's executor model does not give for free: holdout-first registration, per-`provenance_tag` scope policies (Bible versions never collapsed), provenance carried on every doc, tag-vs-drop thresholds, one pickled resumable state. datatrove's MinHash is a 4-stage disk pipeline built for multi-TB and its Python 3.14/Kaggle image compatibility is unverified. **Limit:** datasketch keeps the LSH in RAM. Fine for Akan + MoE + IA (<1M docs). For the English pool (FineWeb-Edu is already deduped; FineMath is deduped) set `near_dup.enabled: false` (exact dedup stays on) or run datatrove MinHash separately if RFC-0002 needs cross-source English near-dup at scale. |
| **pypdf** (not pymupdf) | Pure Python, permissive licence, no native build on Kaggle/Colab. pymupdf is AGPL. Risk: PDFs with non-Unicode font encodings may garble e-open/o-open; check `ascii_twi_suspect` and look-alike counts in the first run. |
| **GlotLID v3 via fastText** | Covers `twi_Latn`, `aka_Latn`, `fat_Latn`, `eng_Latn` and is cited in the Akan gap matrix. Model is downloaded at runtime (`hf_hub_download`) on the platform, never stored locally. `HeuristicLID` (function words + e-open/o-open) is a dependency-free fallback for tests/emergencies only; `fallback_to_heuristic` defaults to false so a missing model fails loudly. |
| **HF parquet streaming via `HfFileSystem` + pyarrow** (not `datasets`) | Shard = (file, row-group range) gives exact deterministic resumption without `.skip(n)` scans; no `datasets` dependency; nothing stored locally. Token read by `huggingface_hub` from `HF_TOKEN` or Kaggle secret only. |
| **Parquet (zstd), Hive-style partition dirs** | Addressable by source, tag, language, variety without scanning; `_index.jsonl` carries sha256 per shard (data manifest). |

## 3. Per-stage notes

- **Normalisation.** Table in `configs/data/akan_normalisation.yaml`, header "PENDING HUMAN REVIEW (RFC-0001 Q6)". Applied only in Akan context (source hint = akan, or doc has >= 3 canonical/look-alike markers) and only inside words that also contain Latin letters, so genuine Greek/Cyrillic words and English maths (epsilon) are untouched. Ambiguous candidates (Greek capital Epsilon, digit 3) are listed but `enabled: false`. Apostrophe: curly/modifier variants between letters mapped to U+0027 (a guess, flagged). ASCII-ised Twi (no e-open/o-open) is only tagged `ascii_twi_suspect`, never "repaired".
- **Old orthography.** `OldOrthographyMapper` hook + `configs/data/old_orthography.yaml` stub (`enabled: false`, no rules). Old sources (year <= 1930 or `orthography: old`) get tag `orthography_old_unmapped` so they can be routed or excluded later.
- **LID / code-switching.** Sentence-level LID; doc is code-switched if both languages hold >= 15% of sentences, or >= 15% of sentences contain function words of both languages. Such docs are tagged `code_switched`, never discarded by LID, and use the gentle Akan filter. Variety: `VarietyClassifier` protocol with `StubVarietyClassifier` (returns source-declared variety or `unknown`); swap in the trained model later.
- **Filters.** `filters_akan.yaml` (gentle: no stopword or terminal-punctuation rule, wide word-length band, loose repetition), `filters_en.yaml` (Gopher/C4/FineWeb-style), `filters_en_light.yaml` (FineWeb-Edu, FineMath: sanity checks only). A test asserts the same Twi text passes the Akan config and fails the English one. Every drop is counted per `source -> stage:reason`; a seeded reservoir of up to 50 dropped docs per reason is written to `stage*/<source>/samples/dropped_samples/` for native-speaker review.
- **MT/junk.** Rules in `mt_junk.yaml`, each `drop | tag | off`: `uploader_tract` (`Twi ... Tract`, default drop, matches the recipe's exclusion), digitisation boilerplate (tag), `mt_marker_strings` (stub), `high_english_in_akan_source` (tag), templated sentences (tag), OCR garbage (tag). Tags are `junk:<rule>`.
- **PII.** Email, Ghana phones (+233 / 00233 / 0XX, mobile 02x/05x, landline 03x), generic international phones, IPv4 (octet-validated, version strings like 1.2.3.4.5 untouched), IPv6. Placeholders `<EMAIL> <PHONE> <IP>`. Phone matching can be skipped per source (digit-heavy maths).
- **Dedup.** Exact: BLAKE2b of case/punctuation/whitespace-normalised text, per language group (akan, en), across sources; first-seen wins, so `source_priority` order matters. Near-dup: 5-word shingles, 128 perms. Default: Jaccard >= 0.80 drops the later copy anywhere in the language group. Policy `scope: work` (Bible, JW): only copies inside the same `work_id` (same version) are dropped at >= 0.90; similar docs in other versions get tag `near_dup_cross` and are kept. Similarity >= 0.60 outside the drop scope is tagged `near_dup_cross`. Optional line boilerplate (off by default).
- **Decontamination.** Blocklist file: `# drago-ngram-blocklist ngram=13 hash=blake2b-8 normaliser=v1` header (REQUIRED), then one 16-hex hash per line; `drago_data.decontam.ngram_hashes` / `write_blocklist` is the shared hashing function (the evaluation-statistician owns the scheme; we only consume hashes). Several blocklists are merged (`--blocklist` repeatable, env `DRAGO_BLOCKLIST` os.pathsep-separated, notebook `BLOCKLISTS`); the blocklist name is the file stem without `blocklist_` (`blocklist_bece_asante.txt` -> `bece_asante`); a wrong/missing header, n different from the config, another hash scheme or normaliser, a malformed hash line or a duplicate name raises. Without a blocklist the run proceeds, the report says `UNDECONTAMINATED` and the CLI warns.
  - **Stage 1** (unchanged): whole doc dropped, `decontam:eval_ngram_hit`; pairs extracted in stage 1 are checked too.
  - **Stage 2 (reduce)** applies ALL blocklists to every training doc BEFORE dedup (a contaminated doc never enters the dedup index; holdout docs are not touched). This is what covers shards stage 1 processed without (or with older) blocklists, so stage 1 never has to be rerun. Policy `reduce_action` in `configs/data/decontam.yaml` (default **cut**): paragraphs (blank-line separated; lines if the doc has no blank lines) overlapped by a matching 13-gram are removed and the rest of the doc kept, so one exam passage inside a book or podcast transcript costs one paragraph, not the document. n-grams may straddle paragraph boundaries, so the scan runs over the continuous token stream and cuts every paragraph an n-gram touches; the remainder is re-scanned and must be clean. A doc is dropped whole instead when it has fewer than `cut_min_paragraphs` (4) paragraphs (short web pages), the cut would remove more than `cut_max_share` (50%) of its chars, or fewer than `cut_min_remaining_chars` (200) remain. `drop` and `tag` modes exist. Counts per source in stats: `decontam:<blocklist>` (docs dropped, with dropped samples), `decontam_cut:<blocklist>` (docs cut) and removed chars `decontam_cut_<blocklist>`; the stats table has a `decontam (drop / cut / pairs)` column and the header reads `Decontamination: ACTIVE (<name> sha256:<12 hex>, ...)`.
  - **Pairs.** `pairs/` is raw stage-1 output and may be unfiltered. Stage 2 filters every pairs shard (en or akan side hit => pair dropped, `pairs:decontam:<blocklist>`) into `pairs_clean/<source>/`; **only `pairs_clean/` may be used for training**.
  - **State and restart.** Stage 2 records the blocklist set (name + full sha256 + hash count) and the policy in `state/decontam_state.json` (hub: `_state/state/decontam_state.json`). When the set (or policy) differs on the next reduce, stage 2 is invalidated through the REDO machinery (`_state/redo/stage2_invalid.json`; `prepare_reduce` wipes dedup state, stage-2 markers, `final/`, `stage2/`, `pairs_clean/`) and recomputed from scratch; stage 1, `holdout_staging/` and `pairs/` are never touched. A stage 2 built before this feature counts as built with no blocklists. Restarting with FEWER blocklists than the existing stage 2 used is refused. A real reduce without blocklists is refused by the notebook (`require_decontam`).
  - **Blocklist transport.** Small private Kaggle Dataset input, or `HF_TOKEN=... uv run python -m drago_data push-blocklist --hub-repo USER/drago-p1-data --blocklist FILE [--blocklist FILE2]` (refuses a non-private repo, validates headers) to `_blocklists/`, fetched with `BLOCKLISTS_FROM_HUB = True`. The same name with different content from two places is an error.
  - **Limitation: short items.** A 13-gram cannot match an item shorter than 13 tokens (short answers, single sentences, many EN-Akan pairs). Those are NOT covered by this stage; they rely on the whole-page / whole-item hashes of the statistician's other checks. The hash scheme is unchanged here. Cost: stage 2 hashes every 13-gram of every doc (pure Python, roughly 1M n-grams/s), so decontamination adds time proportional to corpus size.
- **Holdout.** `select_holdout`: per (year, variety) over learner_material work_ids, pick min of sha256(seed|year|variety|work_id). All files of the chosen section (L/T versions, re-uploads) route to `holdout_staging/`. Selection is computed from the manifest before any fetching and saved to `holdout_selection.json` (never re-rolled once it exists). Year/section/version are parsed from file names; inferred values are flagged.
- **Resumability.** Per-shard `.done.json` written last; atomic parquet writes (tmp + rename); dedup state pickled atomically after each shard. A host-enforced wall-clock budget (`max_hours`, default 8; CLI `--max-hours`) stops before starting a shard that may not finish (1.2 x longest shard so far) and exits with code 3; rerun the same command. All network calls have timeouts and bounded retries. `push`/`pull` sync the output dir with a private HF dataset repo so a new session resumes from the hub.

## 4. Thresholds (all initial, to calibrate)

Every numeric threshold in `configs/data/*.yaml` is initial and must be calibrated against the dropped-sample review: Akan filter limits (min 40 chars / 8 words, alpha >= 0.50, non-Latin <= 0.15, dup lines <= 0.50, n-gram repetition 0.30/0.25/0.20), English filter limits, LID shares (0.80 / 0.15), dedup (0.80 drop, 0.60 tag, 0.90 for Bible scope, min 20 words), header/footer rule (>= 40% of pages, edge 2 lines), `ascii_suspect` ratio 0.002, junk-rule shares, token estimate (2.5 tok/word Akan, 1.3 English; replace with measured tokenizer fertility).

## 5. Running it (Kaggle / Colab, CPU is fine)

CLI (output dir should be on `/kaggle/working`, 20 GB cap; the hub sync is the durable store):
```
pip install -q pyyaml pyarrow datasketch pypdf numpy huggingface_hub fasttext-predict
export HF_TOKEN=...   # on Kaggle: Add-ons > Secrets; the CLI copies the secret into the env itself
PYTHONPATH=src python -m drago_data run --config configs/data/pipeline.yaml \
    --out /kaggle/working/drago_data --hub-repo <user>/<private-dataset-repo> \
    --max-hours 8 [--blocklist /kaggle/input/drago-eval-blocklist/blocklist.txt] [--sources moe_curriculum,ia_akan]
# exit code 3 = time budget reached, progress saved: rerun the identical command (or `pull` first in a fresh session).
```
Notebook cell:
```python
import subprocess, sys, os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")      # never print it
os.chdir("/kaggle/working/drago-lab")                                   # repo clone / uploaded dataset incl. state/data_sources
r = subprocess.run([sys.executable, "-m", "drago_data", "run", "--out", "/kaggle/working/drago_data",
                    "--hub-repo", "USER/drago-p1-data", "--max-hours", "8"], env={**os.environ, "PYTHONPATH": "src"})
print("exit", r.returncode)   # 3 => rerun this cell
```
Subcommands: `run` (stage1+stage2+report), `stage1`, `stage2`, `report`, `push`, `pull`. Smoke test: `--sources fineweb2_fat --max-docs 50 --no-push`.

## 6. Open questions for the human (updated 2026-12-03 after orchestrator answers)

Resolved and applied: **Q2** unmapped old-orthography docs enter training, tagged `orthography_old_unmapped` so the mixer can down-weight them (rules come later from the human). **Q4** whole-year Y2/Y3 MoE learner files are split by internal section headings (`section_heading_regex` in `sources.yaml`, default `Section N` / Twi equivalents, repeated running headings merged); one section per year x variety is held out. If a file has no detectable headings it stays one section and the `single_section_policy` flag in `holdout_selection.json` shows it. **Q6** optional pair-extraction stage (see 7b). **Q7** English stays on FineWeb-Edu (RFC-0002). Q5 (Bible locations) pending: stubs left.

Still open:
1. **Review `configs/data/akan_normalisation.yaml`** (RFC-0001 Q6): the 10 enabled look-alike mappings, the two disabled candidates, the apostrophe form.
2. **Section heading wording**: confirm the Akan word(s) used for "section" in the Y2/Y3 PDFs (the default regex is a guess: `section`, `ɔfã`, `ɔfa`, `nkyekyɛmu`, `kyekyɛmu`).
3. **Threshold calibration**: review `dropped_samples/` and `near_dup_cross` tags after the first run; calibrate Akan filter and 0.80/0.60/0.90 Jaccard thresholds.
4. **Old-orthography rules** for the 1855-1930 IA texts (stub).
5. **Bible/JW locations, version ids, per-version licence notes** (stubs, orchestrator will supply).
6. **Variety labels**: `fat_Latn` is labelled `fante` on trust; `twi_Latn` stays `unknown` until the classifier is trained.
7. Two 1930 IA items still need the rights check; they are processed and recorded, not dropped.
8. **Pair quality**: review a sample of `pairs/` (adjacent-line and delimiter heuristics; dictionary entries are the weakest case).

## 7. Modal runner (data cleaning on modal.com; training stays on Kaggle/Colab/TRC)

Decision 2026-12-03: cleaning runs on Modal (serverless CPU). Code: `src/drago_data/modal_app.py`, config `configs/data/modal.yaml`, extra `[modal]` (`uv sync --extra modal`). The Kaggle/Colab CLI is unchanged and still works.

**Map -> reduce.**
```
local: plan (shard list, dry-run cost estimate, spend guard) -> refuses above cap
  prepare()      1 container: fix holdout selection (never re-rolled), list pending shards (done markers skipped)
  map_shard()    N CPU containers via .map: ONE shard per call -> Volume /vol/out/stage1|holdout_staging|pairs (unique paths)
  reduce_and_push() 1 big-memory container: stage 2 (holdout-first, exact + MinHash dedup, boilerplate) + report -> push to private HF repo
```
Exact dedup and MinHash need all documents, hence the single reduce container (`reduce`: 4 CPU, 16 GB, 12 h; resumable via the pickled state on the Volume; if it hits its budget, rerun the same command). GlotLID (fastText) runs on CPU; no GPU is requested (`gpu_per_s: null`; add one only for a future model-based step).
**Storage.** Durable output = private HF dataset repo (pushed by the reduce step; `upload_large_folder` is resumable). The Volume `drago-data-work` holds working state and caches only: stage-1 shards and done markers, the dedup LSH pickle, `HF_HOME` cache with the GlotLID model. A killed run is resumed by relaunching: finished shards are skipped, map retries are idempotent.
**Secrets.** `modal.Secret.from_name("hf-token")` must expose `HF_TOKEN`; the code never reads, prints or stores it (create it with `modal secret create hf-token HF_TOKEN=...` in your terminal, not in a file in this repo).
**Cost control.** `estimate_cost` = shards x estimated seconds per source (config guesses, calibrate from `seconds` in done.json) + cold starts, x (cores x cpu rate + GiB x mem rate) per second, + the reduce container, x `safety_factor` 1.5. Rates in `modal.yaml` are assumptions marked "verify at modal.com/pricing". `check_spend` raises `SpendGuardError` before anything launches if the estimate exceeds `--max-spend` (default $10/run); it warns above 50% of the $30 monthly credit. The estimate is an upper bound (the local planner cannot see markers already on the Volume). Concurrency is capped by `max_containers` (50).
**Invoke.**
```
uv sync --extra modal && modal token set ...           # once, interactive
modal run src/drago_data/modal_app.py --hub-repo USER/drago-p1-data --dry-run                  # estimate only
modal run src/drago_data/modal_app.py --hub-repo USER/drago-p1-data --sources moe_curriculum,ia_akan --max-docs 50   # small smoke
modal run src/drago_data/modal_app.py --hub-repo USER/drago-p1-data --blocklist /vol/blocklist/blocklist.txt
```
Put the evaluation-statistician's blocklist on the Volume (`modal volume put drago-data-work blocklist.txt /blocklist/blocklist.txt`). Caveats: concurrent HF listing/requests are rate limited (1000 per 5 min), so keep `max_containers` modest for HF-streaming sources; the Modal functions have not been run against a live account (only the offline helpers are tested).

### 7b. Parallel pairs (`configs/data/pairs.yaml`, `pairs.py`)
For bilingual IA items (`extra.bilingual`), stage 1 also extracts EN-Akan pairs: `delimiter` (`english = twi` on one line) and `adjacent_lines` (EN line then Akan line, or reverse), decided by LID. Pairs are normalised and PII-scrubbed, checked against the eval blocklist, exact-deduplicated per shard, and written to `pairs/<source>/<shard>.parquet` with source, identifier, licence, provenance_tag, variety, year, domain, work_id, tags. They are never written into monolingual shards. Initial heuristics, to calibrate.

## 8. Speech-transcript sources (human decision 2026-12-04; inventory: `literature/gap_matrix.data_akan_speech.md`)

Text only: `adapters/speech.py` reads transcript + metadata columns by parquet column projection (nested `audio.path` gives an audio-id pointer; `audio`/`audio.bytes` are refused), so audio is never downloaded or kept. Local csv/tsv/jsonl transcript tables are supported for releases without an HF mirror (UGAkan-Impaired on Mendeley).
- **Gold** (`provenance_tag speech_human`, tag `speech_gold`): WAXAL `aka_asr`, KasaSpeech (HF mirror), UGSpeechData mirrors, UGAkan-Impaired, AfriSpeech Akan. One doc per UNIQUE utterance (in-shard normalised-hash dedupe; the global exact dedup in stage 2 is the hash-join that collapses the shared UG/WAXAL pool and the ~1000x repeated KasaSpeech prompts). Gentle `filters_akan_speech.yaml`.
- **Silver** (`silver_asr`): ghana-podcasts, Kumawood STT (Twi `twi_text` only), health-TV (Google transcript + Gemini transcript joined by audio id), kasagadi (gated, disabled). `speech_silver.py` + `speech_silver.yaml`: char-level agreement between two ASR transcripts, confidence threshold when a column exists, Twi LID (code-switched kept, pure English dropped), repetition/hallucination detectors, too-short/long and speech-rate checks, then merging consecutive segments per episode/film into ~4000-char units. A seeded native-review POOL (300 per source x register, SURVIVING segments only; transcript + audio id pointer + register) is written to `reports/native_review_<source>.jsonl` (shard-mergeable, equal to a uniform sample); the review kit draws its 200 clips from it (source -> register -> confidence band).
- **Register / code-mixing** (`register.py`, `register.yaml`, `en_common_words.txt`, `akan_en_homographs.txt`): word-level `en_word_share` of every Akan doc (tokens with e-open/o-open/eng or a homograph-list entry are Akan; English-lexicon tokens are English; optional GlotLID sentence override) and `register` = akan_pure (<=0.05) | akan_light_mix (<=0.20) | akan_mixed (<=0.60) | en_dominant, stored in the parquet and as `final/.../register=<r>/`. Silver: stage 1 drops segments > 0.60 English words and merges the rest per (episode, register) so pure and mixed speech never blend (needs stage 1: REDO of the 3 silver sources); stage 2 recomputes on the final text for ALL Akan docs, drops silver en_dominant, tags silver akan_mixed `silver_mixed`. Gold is only tagged, never dropped. `bilingual_reference` = dictionary / bilingual-edition ia_akan docs listed in `configs/data/bilingual_reference.tsv` (kept in sync with the IA manifest's `(bilingual)` domains by a test): their own register value (not akan_mixed), assigned in stage 2 only. `reports/stats.md` has token histograms by register and en-share band per source.
- **Holdout**: every `eval_splits` split (test/validation/dev, from file name or `split` column) goes to `holdout_staging/` raw (no quality filters). **Cross-mirror rule** (dedup stage): clip ids and transcript hashes of all holdout docs are registered first; any training doc (gold utterance or silver unit) containing one is dropped (`speech_cross_mirror_holdout`). Clip ids are qualified by the doc's group (film/episode, from `work_id`): kumawood names clips by index inside a film (`00013.flac`), so bare ids collided across films and dropped ~every unit (measured: 0 of 328 sample units survived; with group-qualified ids 93%). Per-source `speech_cross_mirror.sources.<name>` in `dedup.yaml` can switch a source to `segment` mode (kumawood_stt: N=6 words): only held-out segments of >= N words count, they are CUT out of the unit (located by word-span hash, no stage-1 data needed), and the unit is dropped if >= 50% of its words or >= 3 segments matched, if the cut leaves < 400 chars, or if a hit cannot be located (fail closed). Short generic lines are kept (tag `xmirror_short_match`). Every other source, incl. read-prompt corpora (KasaSpeech), stays exact. Stage-2 rules fingerprint (`state/stage2_rules.json`: sha256 of dedup + register config + code version): a changed fingerprint (or a stage 2 built before it existed) restarts stage 2 from scratch on the next reduce (hub: journaled like a blocklist change); stage 1 is untouched.
- Caveats: hashes are computed on raw text before look-alike normalisation; a silver unit is dropped whole if any segment is held out; the health-TV join key is the audio file name (verified to exist in both sets); `ugspeech_*` repos listed no parquet on 2026-12-04 (disabled); thresholds are initial.

## 9. Running on Kaggle (target for the notebook `notebooks/kaggle_data_pipeline.ipynb`; Modal runner stays available)

**Design.** `/kaggle/working` is disposable. The private HF dataset repo is the only durable store: shard parquet at `stage1/<source>/`, `holdout_staging/` (README: NOT FOR TRAINING), `pairs/`, `final/`, `reports/`, and resume metadata under `_state/` (done markers, `holdout_selection.json`, dedup state pickle, native-review samples). After every shard, parquet + marker go in ONE commit (so a marker implies its parquet), then the local parquet is deleted (20 GB disk). Session start pulls `_state/`, so finished shards are skipped. Every cell respects `MAX_HOURS` (default 11) via a notebook-wide clock and exits with code 3 when the budget is reached; rerun the cell in a new session. The global reduce (`run_reduce`) is a separate cell: it lists `stage1/` and `holdout_staging/` on the hub, pulls one shard at a time, dedups, pushes `final/` shards, and pushes the dedup state every 5 shards and at exit. All writers check that the repo is private and refuse otherwise (`PublicRepoError`). Smoke mode (default ON) is local only and pushes nothing.
Run groups (one per session, in order): **a** moe_curriculum, ia_akan, fineweb2_twi, fineweb2_fat, waxal_aka, kasaspeech (add the ugspeech/afrispeech sources once their stubs are enabled); **b** silver speech (ghana_podcasts, kumawood_stt, twi_health_google); **c** fineweb_edu, finemath_4plus (several sessions). Run the reduce cell after a and b (holdout clips of every speech mirror must be registered before training docs are deduplicated), and again after c.

**Steps for the human**
1. On your machine, in the repo: `uv sync --extra data` then `uv run python -m drago_data bundle` (writes `dist/drago_data_bundle.zip`, ~85 KB: src/drago_data, configs/data, the source TSVs, requirements, manifest).
2. kaggle.com > Datasets > New Dataset > upload the zip, visibility **Private**, name e.g. `drago-bundle`. (Alternative: `HF_TOKEN=... uv run python -m drago_data push-bundle --hub-repo USER/drago-p1-data` and set `BUNDLE_SOURCE = "hub"`.)
3. huggingface.co: create a fine-grained **write** token scoped to the dataset repo `USER/drago-p1-data` (the notebook creates the repo as private if missing and refuses a public one).
4. Locally, save the recipe: `HF_TOKEN=... uv run python -m drago_data push-recipe --hub-repo USER/drago-p1-data` (RFC-0002, manifests, configs, dataset card).
5. Kaggle > New Notebook > File > Import Notebook > `src/drago_data/notebooks/kaggle_data_pipeline.ipynb`. Add Input: your private bundle dataset.
6. Add-ons > Secrets > add `HF_TOKEN` (your token) and attach it to the notebook.
7. Settings: Accelerator **None (CPU)**, Internet **On**, Persistence off is fine.
8. Edit the config cell: `HUB_REPO`, keep `SMOKE = True` for the first run (2 shards/source, 50 docs/shard, nothing pushed). Run all; check the printed stats.
9. Set `SMOKE = False`, `RUN_GROUP = "a"`, run all. If it prints exit code 3 (time budget), start a new session and rerun the same cell. Then group `b`, the reduce cell, group `c` over several sessions, and the reduce cell again.
10. Review `reports/native_review_*.jsonl` and `reports/stats.md` in the HF repo (links printed in the last cell). Decontamination: put the evaluation-statistician's blocklist(s) in a small PRIVATE Kaggle Dataset (e.g. `drago-blocklists`, files `blocklist_<name>.txt`), Add Input it, and set `BLOCKLISTS = ["/kaggle/input/drago-blocklists"]` (or push them with `push-blocklist` and set `BLOCKLISTS_FROM_HUB = True`). The reduce cell then decontaminates all of stage 1's output without rerunning stage 1; when a new blocklist is added later, add it to `BLOCKLISTS` and rerun the reduce cell: it restarts stage 2 by itself. The stats header must show `Decontamination: ACTIVE (...)`.

## 10. Script stripping, Bible domain, partial duplicates (native-speaker review 2026-12-04)
Config: `configs/data/text_cleanup.yaml` (stage 1), `configs/data/dedup.yaml` (`paragraph`, `chapter_units`, `bible_web` policy). All thresholds initial.
- **Script (stage 1, `cleanup.strip_foreign_script_lines`)**: line level, not whole doc. Lines whose letters are >= 50% non-Latin are removed, stray
  non-Latin letters in kept lines too; tag `script_stripped` + `extra.script_stripped_chars`. If what remains is < 40 chars the doc is dropped
  (`script:foreign_script_only`), so a Chinese/Arabic page mislabelled `twi_Latn` still goes. Akan-hinted sources only; holdout/eval docs untouched.
- **Bible detector (all non-Bible sources)**: glued sequential verse numbers (rate + sequentiality, so `10km` does not count), Akan Bible terms
  (>= 4 distinct, dense), book/chapter heading lines, and sampled 8-word-shingle overlap with the ingested Bible sources (`state/bible_ngrams/`,
  persisted per shard, synced under `_state/`). Overlap or strong verse numbering suffices; otherwise two signals. A news paragraph that merely
  mentions `Onyankopɔn` is not tagged. Match: `domain=bible`, `provenance_tag=bible_web`, tag `bible_web`, `extra.bible_signals`.
- **Verse stripping (Bible-domain only)**: glued verse numbers/ranges, glued footnote numbers, cross-reference parentheses, line-start verse numbers;
  headings and space-separated numbers stay. Text is segmented into **chapter units** (heading lines + verse-number restart) joined by a blank line.
- **Stage 2 partial duplicates** (processing order = source priority, first copy wins): (a) chapter units of Bible-domain docs are MinHash-matched
  across sources: J >= 0.80 removes the later unit (same translation), 0.60 <= J < 0.80 only tags `near_dup_cross` (other translation);
  (b) CCNet-style exact paragraph/line dedup over the whole Akan pool (lines >= 50 normalised chars, digits-at-word-start ignored); a doc with < 30%
  left is dropped (`dedup:para_dup` / `dedup:chapter_dup`). Removed chars are counted per source (`removed_chars`, `*_from:<matched source>`);
  `reports/stats.json` has `bible_web` (docs/chars share per source) and `duplication` (incl. `share_duplicating_ia_akan`).
- Dropped samples are written per source and reason: `<stage>/<source>/samples/dropped_samples/<source>/<stage>-<reason>.<shard>.jsonl`; the
  notebook's stats cell prints every path.
- Limits: a whole-book doc with neither headings nor verse numbers is one unit (only paragraph dedup can match it); Bible-read speech utterances
  shorter than 50 chars are not paragraph-deduped; parallel Modal shards may miss the Bible index of sibling shards (stage 2 still dedups).

## 11. Group C: English + maths (own notebook `notebooks/kaggle_group_c.ipynb`, stage 1 only, parallel workers)
Targets (RFC-0002 §2.3 E1, totals over 10.0B P1 tokens), collected to target x 1.15 and then stopped (`configs/data/group_c.yaml`, overridable from the notebook): FineWeb-Edu >=3 7.18B (`c_fineweb_edu_s3`, `sample/10BT`: 14 files, 9.67M docs, ~10B tokens, checked via the Hub API 2026-12-06; switch `path_prefix` to `sample/100BT` if usable tokens fall short of 8.26B), FineWeb-Edu score-2 band 1.80B (`c_fineweb_edu_s2`, repo `HuggingFaceFW/fineweb-edu-score-2`, `data/<CC-MAIN-dump>/<NNN_NNNNN>.parquet`; that repo holds int_score >= 2, so rows are filtered to `int_score == 2` and the two bands never overlap; 24 evenly spaced files are listed, shards are visited in hash order so all dumps mix), FineMath-4+ 0.45B (`c_finemath_4plus`), Cosmopedia maths 0.10B (`c_cosmo_khanacademy` 0.02B, `c_cosmo_openstax` 0.04B, `c_cosmo_auto_math_text` 0.04B; Apache-2.0 per the dataset card; layout `data/<subset>/train-*.parquet`). Lab arithmetic and Twi maths templates are generators for later.
- **Names.** The c sources carry a `c_` prefix on purpose: an older bundle running elsewhere (the silver redo + its reduce) only lists `stage1/<name>/` for names it knows, so it can never pick up group-c data and run the full-path MinHash dedup over millions of English docs. The old `fineweb_edu` / `finemath_4plus` entries stay in `sources.yaml` disabled (legacy `RUN_GROUPS["c"]`).
- **Light English path** (`english_light.py`, selected per source by `light_path: true`): stage 1 = NFC, PII scrub, language check on 8 sampled prose sentences (`min_en_share` 0.5; formula-only text has no evidence and is kept), `filters_en_light`, exact-hash dedup inside the shard, decontamination against the hub blocklists, annotation (`extra.flesch` Flesch reading ease + tag `flesch_50_80` for 50 <= score <= 80; `extra.gh_domain` + tag `gh_domain` for hosts under `.gh`; `edu_score`, `int_score`, `dump`), tags `light_en` and `edu_score_N`, `register=na`. Skipped: Akan normalisation, Bible cleanup, MT-junk rules, 200-sentence LID, MinHash. Same parquet schema as every other source.
- **Stage 2 for English** (`Pipeline.run_stage2`, only for `light_path` sources): decontamination only when the blocklist set differs from what stage 1 applied (stored in `extra.decontam_set`), then GLOBAL EXACT dedup on a compact 64-bit key set (`dd.light_exact`, pickled with the stage-2 state; ~0.7 GB for 10M docs). No MinHash/LSH, no paragraph dedup. Akan sources are untouched.
- **Workers.** `NUM_WORKERS` / `WORKER_ID`: shard owner = `sha1(source NUL shard id) mod NUM_WORKERS`, so partitions are disjoint, complete and deterministic. Caps hold globally: a worker stops a source at `cap/NUM_WORKERS` of its own tokens, or when the tokens of ALL workers already on the hub (done markers, read at session start) reach the whole cap (so changing NUM_WORKERS mid-campaign cannot over-collect; still, do not). Tokens = `est_tokens` of kept stage-1 docs (words x 1.3), at most one shard (~8M tokens) over the cap.
- **Throughput.** Every shard marker holds `n_seen`, `docs_per_s`, `tokens_per_s`; the run prints per-shard and session rates plus the number of sessions this worker still needs (`group_c.estimate_line`).
- **Commit budget.** Per worker one commit per 600 s (never sooner than 300 s apart): 4 workers + the silver run (~20/h) = 44/h expected, 68/h worst case of the 128/h hub limit. `group_c.commit_budget` lengthens the interval automatically for more workers.
- **Stage-1-only guard (in code).** `GroupCHub` refuses every hub write outside `stage1/ holdout_staging/ pairs/ _state/stage1/` of the c sources and refuses `commit_ops` (the primitive REDO and the reduce use); `kaggle_runner.enter_stage1_only` makes `run_redo`/`run_reduce` raise; `run_stage2`/`write_report` are replaced by raising stubs. The global reduce (`kaggle_data_pipeline.ipynb`, groups a + b + c_en via `REDUCE_GROUPS`) runs once, after every group is done.

## Session budget, hub calls and the English light stage 2
- **Reserve / switches.** Main notebook: `RUN_STAGE1`, `RUN_REDUCE`, `RUN_REDUCE_EN`, `RESERVE_FOR_LATER_SHARE` (default 0.30 of `MAX_HOURS`, applied only when `RUN_REDUCE`). Stage 1 stops that early (`kr.build_pipeline(reserve_hours=...)`; a 0 h budget now means "stop", it used to mean "unlimited"). The stage-1 cell ends with a per-source done/remaining table and `ALL STAGE-1 SHARDS DONE: True/False`; the reduce cell is skipped when stage 1 in the same session is incomplete (override `REDUCE_EVEN_IF_STAGE1_INCOMPLETE`).
- **alt transcripts** (`twi_health_google`): `adapters/speech.alt_table` loads the alt repo once per process (module cache) and mirrors it to `$DRAGO_HF_CACHE/alt_<key>.json.gz`. Before: one full alt read per shard (8 shards 0.38 s vs 0.05 s on a tiny local fixture; on the hub each read is the whole alt repo over HTTP).
- **Hub calls.** `HubState` keeps ONE repo listing per session (TTL 15 min, exact after our own commits, `refresh=True` at pull_state / redo); `download` is a single GET (no HEAD) with legacy fallback; markers already local are not fetched again; group-c marker download uses 4 threads. All reads (listing, footers, opens, downloads in adapters/silver kit/hub) retry on 429 honouring Retry-After inside the run budget (`hub.retry_429`, `set_rate_limit_budget`).
- **Reduce resume.** Stage 2 outputs, done markers and the dedup state go through the same `BatchedPusher` buffer, so they land in the same commit (about every 5 min; state every 5 shards and at exit). A time-limited reduce resumes from `_state/`.
- **English.** `REDUCE_GROUPS = (a, b)`: the MinHash reduce never sees c_* sources. `Pipeline.run_stage2_light` / `kr.run_reduce_english` (notebook `RUN_REDUCE_EN`) do exact dedup + decontam for the `light_path` sources with their own state `state/light_state.pkl` (restarts itself if the blocklist set changes). Tested (time-limited + resumed). Note: an Akan blocklist-change invalidation wipes `final/` of all sources, which makes the English light state restart on its next run (by design, consistency check).


## Final decontamination pass (one reduce session)
- **Holdout blocklists** (`holdout_blocklists.py`, notebook `BUILD_HOLDOUT_BLOCKLISTS`, default True): before the Akan reduce, one blocklist `holdout_<source>.txt` per source with parquet under `holdout_staging/<source>/` (MoE held-out sections, official test/validation splits of the speech sets), built with `decontam.write_blocklist` (13-gram, same hashing, LF line ends, sorted, no timestamp), validated with `load_blocklist`, uploaded to `_blocklists/` in one `commit_ops` commit (429 retry). An identical hub copy is not re-uploaded (a changed set restarts stage 2). Only `holdout_*` names are ever written. Documents shorter than 13 tokens yield no hash and are NOT protected (printed in the table). The reduce then uses `bece_asante` + every `holdout_*` (set `BLOCKLISTS_FROM_HUB = True`).
- **English index salvage** (`salvage_english_index`, runs before the reduce): copies c_* rows of `final/_index.jsonl`, `reports/stats.json`, `reports/stats.md` into the `_light` files when those do not exist (no-op otherwise). Reads only; no shard is touched.
- **Verdict** (`decontam_verdict`): blocklists applied, per-source docs dropped / docs cut / paragraphs cut / share of chars removed (WARNING above 10%), stage-2 completion per source, final line `DATA CLEANING: COMPLETE | NOT COMPLETE (<reason>)`. Stage 2 now also counts `decontam_paras:<name>` (paragraphs cut).
- **Risk**: silver units are one space-joined paragraph (< `cut_min_paragraphs`), so any 13-gram hit drops the whole unit; gold speech docs are single utterances (dropped whole). Recurring show intros/outros or prompts shared between a holdout split and train can remove a large share of a speech source; the verdict warns.
- **Source selection** (notebook `HOLDOUT_BLOCKLIST_SOURCES`, default `["moe_curriculum", "waxal_aka"]`; `"all"`/`None` = every source with holdout parquet): blocklists are built only for the listed sources; the others get a `skipped` table row and are listed in the verdict ("Held-out splits without a blocklist"). A `holdout_<source>.txt` already on the hub for an unselected source is excluded from `resolve_blocklists(exclude_names=...)` (printed, not deleted), so the stage-2 record holds only bece_asante + the selected holdout blocklists. If an earlier stage 2 used an excluded file, the reduce refuses to restart with fewer blocklists (RedoError): select that source again.

## Tokenizer v0 (`src/drago_data/tok/`, notebook `notebooks/kaggle_tokenizer.ipynb`, 2026-12-08)

Byte-level BPE with Hugging Face `tokenizers` (Rust), pinned `0.23.3` (`pyproject.toml`, `uv.lock`, `configs/data/tokenizer.yaml`; the notebook installs the pin with `--no-deps` if Kaggle ships another version, because the vocabulary hash is only reproducible per version). Settings: `configs/data/tokenizer.yaml`. Code and both tokenizer configs ship in the existing bundle (`src/drago_data/**` and `configs/data/**`); the pipeline's own configs and fingerprints (stage-2 rules = dedup + register config + code version) are not touched.

**Normalisation (RFC row 31).** NFC, then the look-alike table, then the apostrophe rule, then NFC, saved inside `tokenizer.json` as Rust `Replace` regexes (`tok/normalise.py`). The table is read from `configs/data/akan_normalisation.yaml` (the pipeline's file) plus `configs/data/tokenizer_lookalikes_extra.yaml` (tokenizer only: U+0511, U+0510, U+A7AB). A char mapped to two targets raises. The word rule is exact (a look-alike is replaced only inside a word that contains an ASCII Latin letter; word = `[\p{L}\p{N}_]+`, which is Python's `\w`). Tests compare it with `drago_data.normalize.Normalizer` on an Akan fixture and on 3,000 random strings. One deliberate difference: the pipeline normalises only "Akan context" documents (hint or >= 3 markers); a tokenizer sees a bare string, so the rules apply everywhere (English `don’t` becomes `don't`).

**Pre-tokenisation (rows 32-33).** One `Split` regex then byte-level: single digits; letters + combining marks with at most one leading non-letter; an indent after a newline is one unit; other whitespace runs are units, the last space of a run joins the next word (GPT-4 style). Row 33 asks for "runs kept as units": whitespace runs are, but a run before a word loses its final space to the word.

**Special tokens (row 34).** ids 0..511 are plain vocabulary entries at the START of the vocabulary, not "added tokens": added tokens are matched inside raw text, so `<|twi|>` typed in a document would become a control id. Here it encodes as ordinary bytes (tested, including training on text full of such strings). Loaders put control ids in front themselves. Names are fixed in `tok/specials.py`; new roles may only replace a `<|reserved_NNN|>` slot.

| id | string | purpose | status |
|---|---|---|---|
| 0 | `<|pad|>` | padding | P1 |
| 1 | `<|bos|>` | document start (human decision) | P1 |
| 2 | `<|eos|>` | end of text (human decision) | P1 |
| 3 | `<|twi|>` | register tag, `akan_pure` docs (RFC-0002 row 29) | P1 |
| 4 | `<|twi-en|>` | register tag, `akan_mixed` and gold `en_dominant` docs | P1 |
| 5 | `<|en|>` | English language tag | reserved |
| 6-8 | `<|asante|>` `<|akuapem|>` `<|fante|>` | Akan variety tags | reserved |
| 9-12 | `<|system|>` `<|user|>` `<|assistant|>` `<|end_turn|>` | chat roles / turn end | reserved |
| 13-16 | `<|tool_call|>` `<|/tool_call|>` `<|tool_result|>` `<|/tool_result|>` | tool use | reserved |
| 17-18 | `<|think|>` `<|/think|>` | reasoning span | reserved |
| 19-22 | `<|retrieved_doc|>` `<|/retrieved_doc|>` `<|cite|>` `<|/cite|>` | retrieval | reserved |
| 23 | `<|abstain|>` | abstain | reserved |
| 24-511 | `<|reserved_024|>` ... `<|reserved_511|>` | unassigned | reserved |

**Document layout** (lab decision; one helper, `tok.build.assemble_document(tk, pieces, tag)`, used by the sharder and the evaluation scorer): `<|bos|>`, the register tag if the document has one, the text, `<|eos|>`. A document split across context windows: only the first piece carries `<|bos|>` (and the tag), only the last carries `<|eos|>`. The tag is only `<|twi|>` or `<|twi-en|>` (the 15% tag drop and loss masking belong to the loader).

**Sample** (`tok/sample.py`, streams `final/` through `final/_index.jsonl` and `_index_light.jsonl`, one parquet in RAM at a time; Akan, about 0.1-0.3 GB of text, is held in RAM). All gold Akan; silver behind `INCLUDE_SILVER` (cap `silver_max_bytes`, chosen by hash); English: fixed `english_bytes`, split over the six sources in proportion to their estimated tokens (`reports/stats_light.json`, else index `n_docs`), docs picked by hash from the hash-ordered shards until each source's byte budget. All registers are included by default, including `bilingual_reference` and `en_dominant`: they are part of what the model reads, so token statistics should see them (their byte shares are printed; switch with `INCLUDE_REGISTERS`). Control tags are never in the sample. A hash-selected slice (2% English, 5% Akan) is held back for the report and never used for merges.

**Temperature sampling (row 35).** Group share proportional to `natural_tokens ** (1/tau)`, tau = 3.3 (the only value in the lab's literature, `gap_matrix.tokenizer.md`, tk_foroutan2025parity; not tuned). Groups: English and asante / akuapem / fante / unknown (`temperature_level: variety`; `language` gives English vs Akan). English is the fixed anchor, so the total sample is `english_bytes / share_en`; each Akan group is repeated `target / available` times (at most `max_repeat` = 6; below 1 it is sub-sampled), as integer repeats plus a hash-chosen fraction. Repetition only weights the BPE counts. The notebook prints natural tokens, target share, available MB, repeat, effective MB and effective share per group, and the effective byte share per language / variety / register.

**Exclusions** (counted and printed): (a) lab held-out sets, `tok/heldout.py`, spec `state/handoff/heldout_loss_spec.md`: document rule with `u = sha256("drago-heldout-v1|" + text_hash)`, val/test split, `ia_akan` book blocks (40 paragraphs, held-out block plus the paragraph on each side removed; `bilingual_reference` works exempt). The Bible-chapter rule exists as a tested function but is NOT applied: final/ documents have no book/chapter field (`extra.book`, `extra.chapter`, or per-paragraph ids are missing). The book rule is applied per document with paragraph offset 0, because the offset of a document inside its work is not stored; the run prints how many works span several documents. (b) 13-gram hits on every blocklist found under `_blocklists/` (the `Decontaminator` of stage 2, one hit drops the doc). The run refuses to start unless the ten names in `tokenizer.yaml` (`decontam.required_blocklists`: the nine benchmark lists plus `bece_asante`) are on the hub, and prints the `push-blocklist` command.

**Training and report.** One sample, one or more vocabulary sizes (default 40,960; alternatives 32,768, 49,152 via `VOCAB_SIZES`); strict mode fails if the sample cannot yield the requested size. Report (markdown + json) on the held-back slice: bytes/token for English, each variety, each register, Bible vs non-Bible, per source; share of Akan words with e-open/o-open split into more than 3 pieces; unused tokens (eval slice, and eval + 300 MB of training sample); 100 most frequent Akan-only tokens; letters outside Latin + Akan letters with counts, mapping and look-alike survivors (evidence for the human's table review).

**Hub writes.** `tok/store.py` writes only under `tokenizer/<version>/vocab=<N>/` (`tokenizer.json`, `metadata.json`, `report.json`, `report.md`, `sample_manifest.json`), all sizes in ONE commit, refuses an existing version unless `CONFIRM_OVERWRITE`, and rejects any path outside the prefix. The check for an existing version runs before the sample is built.

Estimates (not measured on the real data): sample 1-3 h (download of about 4-6 GB of English shards, 13-gram checks of about 1.5 GB), training 0.3-1 h per vocabulary size on 4 CPUs (a local 10 MB benchmark trained at about 2 MB/s), peak RAM 8-16 GB of Kaggle's 29 GB.

# drago_train / drago_model: design notes (Stage 3, plain dense baseline only)

Scope. RFC-0003 section 6.3 item 1: until `stage_3_eval_noise_calibrated` and `stage_3_contamination_clear` are PASS, only the plain
baseline exists. There is no looped model, no shared core, no loop count or schedule, no recurrent-depth switch anywhere in
`src/drago_model` or `src/drago_train` (a test greps for it). Deferred to Stage 4 because they only serve looping: the injection
adapter and its extra norms, the state-norm alarm N3, per-loop KV caches, loop-count sampling `T(seed, step)` (C3), truncated/full
backprop-through-loops options, the mitigation ladder items that touch loop-state norm/adapter, residual-init depth 28.25.

## Model (`src/drago_model`)
Pre-norm decoder: tied embedding (one parameter; the head is `embed.weight`), N x [RMSNorm, GQA attention, RMSNorm, SwiGLU], final
RMSNorm. RoPE base 500,000 on all 128 head dims, per-head QK-norm, no biases, no dropout (config field exists, default 0), z-loss 1e-4.
Parameter arithmetic is `parameter_breakdown(cfg)`; tests assert P48 = 47,525,632, S89 dense = 88,097,280, twin = 138,443,264 (all equal
to RFC-0003 sections 4.1-4.3).

Export-friendliness (human decision: Pi 5 + NPU, Intel iGPU laptops, phones). No tensor-dependent Python control flow; RoPE in real
arithmetic (rotate-half on cos/sin tables, positions gathered by index); GQA by expand+reshape (no repeat_interleave); attention takes
an optional past K/V plus an additive mask and RETURNS the new K/V, so a fixed-size cache needs only static shapes (`causal_mask`
builds the mask from a validity vector); no in-place ops and no custom autograd functions in forward. Known awkward spots for
converters: `scaled_dot_product_attention` (fine on ONNX opset 14+, may be decomposed by OpenVINO/NPU compilers), the fp32 up-cast in
RMSNorm (a Cast pair; quantising converters must keep it fp32), the `rope_cos[positions]` Gather. One optional test exports the tiny
model (fixed sequence length, opset 17) and compares logits with PyTorch (`uv sync --extra export`; skips without onnx/onnxruntime). No quantisation,
no device-specific code.

## Shard format v1 (`shards.py`)
uint16 little-endian token arrays `<stratum>-<idx>.u16`; documents `bos [tag] text eos` from `assemble_document`, never split across
shards; `manifest.json` with per-shard sha256, n_tokens, n_docs, stratum label, split (loader reads only `train`). A sample is L+1 consecutive tokens of
a stratum's concatenated shards (stride L, one-token overlap), documents packed without a cross-document mask. The sharder must write this.

## Loader (`loader.py`)
Global sample counter n. Stratum of sample n = pure function of (seed, n) against mixture weights; inside a stratum a fresh seeded
permutation per epoch. Order is independent of GPU count and accumulation; state = (n, per-stratum counts) (gives shard/offset and
per-source epoch counts). Saved and restored exactly. Every rank reads the full global batch indices and uses its slice.

## Training (`trainer.py`)
AdamW(0.9, 0.95, eps 1e-8), wd 0.1 on in-block matrices only (none on any 1-D weight, QK-norm included, nor on the embedding), clip 1.0,
WSD schedule (warmup 2% of steps, constant to 80%, linear decay so the last step is 10% of peak). fp16 autocast + GradScaler, fp32
master weights and moments (the residual stream is fp32 because embeddings are fp32). Peak LR has no default.

Two-GPU scheme: DistributedDataParallel, one process per GPU, NCCL, launched as `torchrun --nproc_per_node=2 -m drago_train train ...`
from a notebook subprocess. Why: (1) the notebook process never initialises CUDA, so crashes and OOM cannot poison the Jupyter kernel and
the run is identical to what a plain `torchrun` job does; (2) `torch.multiprocessing.spawn` from a notebook cell needs picklable entry points
and is fragile in Kaggle kernels; (3) DataParallel is single-process, GIL-bound and slower on PCIe T4 pairs; (4) the alternative the RFC allows
(two independent seeds, one per card, section 6.1) needs no code at all: run two single-GPU `train` commands with
`CUDA_VISIBLE_DEVICES=0/1`. Which is faster on the real pair is not known until a real run reports `steady_tokens_per_s`
(1 GPU) against `steady_tokens_per_s` (2 GPUs). Gradient accumulation uses `no_sync`. CPU and 1-GPU paths are the same code with world 1.
DDP is tested on CPU with gloo (2 processes; matches the 1-process run to 1e-4: only all-reduce summation order differs).

Exact resume: checkpoint holds fp32 weights (safetensors), AdamW state, scaler, step/token/skip counters, loader state, Python/NumPy/
torch CPU/CUDA RNG states of every rank, stability-monitor state, config hashes. A changed model/train config is refused. CPU test:
N steps straight == N/2 + resume + N/2, **bitwise** (parameters and both Adam moments, with and without dropout). On GPU bitwise equality is
not promised: atomics in some CUDA kernels and fused-optimizer / NCCL reduction order are not deterministic; RFC C4's 0.001-nat bound applies there.

Checkpoints (`ckpt.py`): interval at most 1800 s (config rejects more), atomic directory rename, sha256 in `meta.json`, keep last 2
full states, fp16 weights-only milestone every 10% of tokens, fallback to the previous checkpoint if the newest fails verification.
Upload (optional): daemon thread, queue of one, post-upload sha256 comparison with 3 retries, failures logged not raised, checkpoints
pinned against retention until uploaded, prefix must match `train/<run>/` and every path is checked (no `..`, no other prefix). The real
`HfHubBackend` is untested here (no token on this machine); tests use a fake hub.

Guards: wall clock (`max_wall_s` minus `stop_margin_s`, default 11.5 h minus 10 min), `max_session_tokens`, a `STOP` file in the run
dir, SIGTERM/SIGINT; each ends with a checkpoint and `status` in the summary.

Logs: `log.jsonl` (step, loss, lr, grad_norm, loss_scale, tokens_per_s, peak_mem_gb, skipped steps, spike count, per-source epochs,
detector events N1/N2/N4, checkpoint/upload events). End-of-run summary (printed, in the log and in `run_manifest.json`): steady-state
tokens/s (first 10 steps of the session and all checkpoint time excluded), tokens/s per GPU, peak memory, wall clock, GPU-hours
(device-hours) and session-hours, MFU against the T4 fp16 peak, and the ratio to the RFC-0003 7.1 figure (114,100 for P48, 39,400 for
the twin; the figures are for 2xT4, so the ratio is only comparable on that pair; no RFC figure exists for S89 dense). `run_manifest.json`
also holds the seed, model/train config hashes, git commit (or bundle hash) and the hardware/software fingerprint.

Held-out loss (`evalhook.py`): nats per UTF-8 byte, window = context, stride = half, later windows score their second half; unit-tested
against a brute-force per-token computation. It scores documents it is handed; it chooses no data.

## Shard format additions and recipe loader
Shard format v1 is unchanged (uint16 LE tokens, manifest with sha256, n_tokens, stratum, split). Additive: a `.docs` table per shard (document length +
64-bit key from `doc_key`) and `strata` attrs in the manifest (group, source, register, variety, tier, domain, flesch_50_80, gh). Old loaders ignore both.

`recipe.py` plans a run from a recipe YAML (`configs/train/recipes/`): caps, religious/mixed/bilingual limits, pure-first rule, silver dose, decay
placement, maths ramp, proxy pool ratio. Arms (C1 default, E1, SV, NT, continuations) are configs only; no arm is named in code. Values the RFC leaves
open are config keys marked UNSPECIFIED IN RFC-0002 and are listed in the shard report. `recipe_loader.py` draws windows per stratum by phase weights
(phase decided by tokens consumed), inserts the register tag after bos with 15% dropout decided by the stored document key, returns a loss mask that
hides the tag target, subsamples the Akan pool for proxies (fixed across seeds), resumes exactly from `state_dict`, and can start from a previous
run's counts (`start_counts`). It refuses strata whose shards are all held out and never reads the held-out split.

Loss mask (done): the trainer calls `take_masked` when the loader has it (the recipe loader) and passes the mask to `DenseLM.forward(loss_mask=...)`: ce and z-loss are means over
scored targets. Accumulation weights each micro-batch by its scored count over the scored count of the whole global batch (times world), so the gradient is the exact
per-scored-token mean however the masked targets fall across micro-batches and ranks; with an all-True mask the weights are 1/accum (the old path, unchanged). Tested:
gradient equality against one full-batch masked forward for several micro sizes, tag targets hidden end to end through the recipe loader, 2-process gloo run with a lopsided mask.
The plain `ShardLoader` has no mask (every target counts). Not done: no GPU run.

## Held-out reader, hub read paths, Kaggle notebook
`heldout.py`: the one place held-out files are enumerated. Exact duplicates are dropped at read time over the WHOLE held-out set (val and test together; representative = lowest
(split rank, path, offset), val before test, so a val/test duplicate keeps the val copy and is reported as leakage between splits). Fingerprints: file sha256 (manifest) and
per-document `text_hash` (the `.docs.jsonl` sidecar; the manifest itself carries none). `load_heldout(root)` returns kept documents with tokens and bytes in the form
`evalhook.heldout_nats_per_byte` takes; every rank gets the same list. `drago_shard.heldout_audit` prints the audit offline.
`hubio.py`: `fetch_train_shards` (manifest + chosen shards, sha256-verified, idempotent, per-group shard caps for a smoke) and `restore_latest_checkpoint` (newest checkpoint whose
meta.json hashes verify, else the previous one). `HfReader` is the real reader, untested against the real hub. CLI: `fetch-shards`, `restore`, `train --recipe <name> --set k=v
--hub-repo --upload-prefix`. Checkpoint upload happens every `upload_every`-th interval checkpoint and always at the end of a session.
`notebooks/kaggle_train.ipynb` (built by `_build_notebook.py`): fetch, restore, `torch.distributed.run` as a subprocess, report block. Never run so far; the notebook process never imports torch.

## Versions
Dev/test: torch 2.15.0 (CPU wheel), safetensors 0.8.0, Python 3.12 (`pyproject.toml`, `uv.lock`). Kaggle: torch is not installed from the
bundle. The notebook (when one exists) must use the image's torch, print `drago_train fingerprint` (torch, CUDA, cuDNN, NCCL, driver, GPUs) and the
run manifest records it. Code uses only APIs available since torch 2.3 (`torch.amp.GradScaler("cuda")` with a fallback, SDPA, DDP); it has been
run only on 2.15 CPU. Whether Kaggle's CUDA build supports the fused AdamW and SDPA kernels on sm75 is unmeasured.

## Not done
No GPU run of any kind; no real hub upload; no tokenizer-backed sharder; no torch.compile; no Docker spec; no Hydra (plain YAML dataclasses).

## Stage 3 campaign (D-P noise floor), added 2026-12-11
`campaign.py` (pure) + `configs/train/stage3_dp.yaml` define the runs: S3-LR `lr0..lr2` (seed 1100, 0.1B, grid 3e-4, 1e-3, 3e-3 confirmed by the statistician; re-centre values fixed in the config; pool ratio = recipe default so the Akan share per token equals S3-NF's) and S3-NF `nf1101..nf1110` (0.4B, one LR set by the human from the statistician's ruling). `notebooks/kaggle_stage3.ipynb`
(SMOKE / LR / NF, `RUN_QUEUE`, resumes from the hub, stops `MAX_HOURS` after start). Trainer additions: explicit `milestone_fracs` (fp32 full weights, uploaded, queued behind resume checkpoints, never superseded), `eval_fracs` + `eval_fn`
(val-only E1 curve: `val_eval.ValEvaluator`, logs EN / T / F / A / E1), and `train/<run>/run_manifest.json` (status, milestones with sha256, shard-manifest / tokenizer / held-out-manifest / uv.lock hashes, GPU type, precision policy, tokens/s, git, sessions).
The training process forbids the test split (`heldout.forbid_split`); `fetch-heldout-val` and `load_heldout(splits=("val",))` never request or open a test file or sidecar. Data order is a function of (seed, shard manifest, recipe, total tokens) only: independent of model, micro-batch and world size (tested).
Unmeasured: tokens/s, memory at micro-batch 4, upload time of the 6 fp32 milestones (190 MB each) plus 570 MB resume checkpoints per run (hub storage about 1.2 GB + resume files per run, never pruned).

## Subset fetches, the skip list and the offline rehearsal, added 2026-12-12
SMOKE fetches 2 English shards per stratum, so most of the 87 pinned skip-list entries name shards that are not there (15 active, 72 inactive on the real s1 manifest). `skiplist.load_skip_list` validates
EVERY entry against the hub's full manifest (`manifest.full.json`, its sha256 pinned) and applies those whose shard was fetched; totals are printed, logged (event `skip_list`) and stored in `run_manifest.json`
(`data.skip_list`). Without a `subset` field in manifest.json nothing may be missing. `campaign.require_full_shards`, called by the train command in every rank, refuses S3-LR / S3-NF on a subset.
Before every Kaggle attempt run `uv run --no-sync python tests/stage3_rehearsal.py --phase LR --bundle dist/drago_train_bundle.zip` (and `--real <local shards/s1>`): it executes the notebook's cells against a fake hub with
2 gloo processes. Its docstring and `NOT_COVERED` list what it cannot show (fp16, CUDA memory, NCCL, torchrun's launcher on Windows, the real hub). The suite runs its synthetic mode.

## Speed flags and the SPEED benchmark (2026-12-12)
SMOKE c ran at 37,438 tokens/s (33% of the RFC-0003 7.1 figure). The cause is NOT established; `speedbench` (notebooks/kaggle_speed.ipynb) measures it.
- Flags (all OFF by default, not in `TrainConfig.hash()`, same model / batch / token stream; kernels only, so floating-point noise): `sdpa_backend` (auto|flash|efficient|math|cudnn),
  `compile` (+ `compile_backend`; `model.compile()` in place, state_dict keys and DDP hooks unchanged, val scoring stays eager), existing `loss_chunk`.
- Measured locally (CPU, one core): `RecipeLoader.take_masked(64)` = 3.5 ms for a 131,072-token batch (real stratum shapes, tags, skip list); both ranks build the whole batch: about 7 ms of a
  3.5 s step. So batch prefetch was NOT implemented. Kaggle's CPU/disk is untested; the benchmark times the loader code path there too only through the `data` column (synthetic shards).
- `Trainer.timing` (None by default) records CUDA-event marks inside `_optimizer_step`: loop_start, fwd0, hid (forward hook on final_norm, eager only), fwd1, bwd1 per micro-batch, loop_end, clip1, opt1.

## Main run on s1 + s1a (data-order fingerprint version 2)
`RecipeLoader(..., s1a_root=, s1a_manifest_sha256=)` merges the s1a train manifest (Akan-only, same tokenizer, no subset, strata labels disjoint from s1) into the plan. Every s1a source is its own
stratum (ordinary gold Akan strata: 16-epoch cap, 8 for religious, tiny-stratum exclusion, tags by register). s1 shards keep the pinned skip list (`8bee05bb`); s1a shards are never touched by it
(`skip_list` field of the s1a part = `"none"`). `data_order_fingerprint()` gains `version: 2` and `s1a: {manifest_sha256, sources, strata, skip_list_sha256: "none", stratum_weights}` ONLY when s1a is
present; without it the fingerprint, loader state and batches are byte-identical to the s1-only loader (golden values in `tests/test_main138_s1a.py`). The 48M phases refuse `--s1a-root`.
`--print-data-plan` prints the realised Akan share and per-stratum epochs. Optional `PHASE = "LR138"` of `kaggle_main138.ipynb`: 3 x 0.03B proposal grid (`configs/train/main_d138.yaml`, block `lr138`).

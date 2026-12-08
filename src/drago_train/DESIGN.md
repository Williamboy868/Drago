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

## Versions
Dev/test: torch 2.15.0 (CPU wheel), safetensors 0.8.0, Python 3.12 (`pyproject.toml`, `uv.lock`). Kaggle: torch is not installed from the
bundle. The notebook (when one exists) must use the image's torch, print `drago_train fingerprint` (torch, CUDA, cuDNN, NCCL, driver, GPUs) and the
run manifest records it. Code uses only APIs available since torch 2.3 (`torch.amp.GradScaler("cuda")` with a fallback, SDPA, DDP); it has been
run only on 2.15 CPU. Whether Kaggle's CUDA build supports the fused AdamW and SDPA kernels on sm75 is unmeasured.

## Not done
No GPU run of any kind; no real hub upload; no tokenizer-backed sharder; no torch.compile; no Docker spec; no Hydra (plain YAML dataclasses).

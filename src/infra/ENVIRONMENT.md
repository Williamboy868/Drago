# Environment record (systems-infra-engineer)

Updated 2026-12-08. Nothing here is a GPU measurement.

| Item | Value | Source |
|---|---|---|
| Dev machine | Windows 11 x86_64, 4 CPU threads, no NVIDIA GPU | `nvidia-smi` absent |
| Python | 3.12.16 | uv |
| torch | 2.15.0 (CPU wheel on Windows; CUDA build on Linux per `uv.lock`) | `pyproject.toml` pins |
| safetensors | 0.8.0 | pin |
| numpy | 2.5.5 (locked) | `uv.lock` |
| Target training hardware | Kaggle 2xT4 (sm75, 16 GB each, fp16 only, no NVLink assumed) | RFC-0003 |
| Kaggle torch / CUDA / NCCL / driver | UNKNOWN until a run prints them | `python -m drago_train fingerprint` and `run_manifest.json` |

Pins vs Kaggle: torch/CUDA/NCCL/driver are NOT pinned for Kaggle (the image decides, and a reinstall costs minutes and can break the
kernel); they are recorded per run. The pinned versions apply to the dev/test environment only.

Windows note: the Windows torch wheel has no libuv; `torch.distributed.run` fails there with the c10d store. Tests start the two DDP
processes by hand with `USE_LIBUV=0`. Linux/Kaggle uses `torchrun`.

## RFC-0005 data notebooks (B1a, B1b), 2026-12-25

| Item | Pin |
|---|---|
| B1b vLLM environment (isolated venv in /kaggle/tmp/vllm) | vllm==0.8.5.post1, transformers==4.51.3 (not yet run on Kaggle) |
| B1b teacher | Qwen/Qwen2.5-7B-Instruct @ a09a35458c702b33eeacc393d103063234e8bc28, fp16; fallback Mistral-7B-Instruct-v0.3 @ c170c708 |
| B1a MT model | facebook/nllb-200-distilled-1.3B @ 7be3e24664b38ce1cac29b8aeed6911aa0cf0576, fp16 |
| torch / CUDA / driver on Kaggle | image default; GPU name and driver are written to each block's manifest.json |
| Dataset revisions | `src/drago_sft/data/common.py` (PINS) |

"""Regenerates kaggle_speed.ipynb: the SPEED benchmark of the dense baseline D-P on Kaggle 2 x T4 (why is the training 3x slower than RFC-0003 7.1?).
Run: uv run python src/drago_train/notebooks/_build_speed_notebook.py

Needs no hub, no HF token and no internet: it times the real Trainer step on synthetic tokens. The notebook process never imports torch; every variant is a
`torch.distributed.run` subprocess (an out-of-memory or compile error in one variant cannot stop the others). The plan lives in drago_train.speedplan (pure, tested)."""
import json
from pathlib import Path

MD = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
CODE = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def cells():
    return [
MD("""
# Drago SPEED benchmark: where do the tokens/s go? (D-P, Kaggle 2 x T4)

SMOKE c passed at 37,438 tokens/s = 33% of the RFC-0003 7.1 figure (MFU 9.8%). This notebook MEASURES, it does not tune: nothing here is a result about the model.
It trains the real D-P (47,525,632 parameters, fp16 autocast, fused AdamW, DDP, global batch 131,072 tokens) on **synthetic tokens** for a few steps per variant, with
CUDA-event timers inside the step: forward (hidden layers vs output head), backward (last micro-batch vs the others: the difference is the exposed DDP sync), clip, optimiser, host data time
and idle time, plus peak memory. Variants run one after the other, each in its own process: `gemm` (achievable matmul TFLOP/s at the model's shapes, SDPA kernels, the fp32 output
head, GPU clocks and power while busy), `base`, `sdpa_efficient`, `compile`, `gpu1`, `mb8`, `mb2`, `loss_chunk2048`, `sdpa_math`, `sdpa_flash`, then `combined` (the flags that won by >= 3%).

**Expected length: about 35 to 45 minutes. Hard stop: `MAX_MINUTES` (default 55): no new variant starts after it, a running one is killed at its own timeout.**
No hub, no secrets, no internet needed. Settings: GPU T4 x 2. Add your Kaggle Dataset that holds `drago_train_bundle.zip` as input.

When it ends, copy the block between `===== PASTE =====` markers (also in `/kaggle/working/speed_report.json`) back to the orchestrator.
"""),
CODE("""
# ---- SETTINGS: edit this cell only ----
STEPS = 8                  # timed optimiser steps per variant (about 3.5 s each at the SMOKE speed)
WARMUP = 3                 # untimed steps (the first one also pays CUDA init; for `compile` it pays the compile, reported as first_step_s)
SKIP = []                  # names of variants to leave out, e.g. ["sdpa_flash"]
RUN_COMBINED = True        # last run: the flags of every variant that beat `base` by >= 3%
N_GPUS = None              # None = every visible GPU (the plan needs 2; `gpu1` uses 1)
MAX_MINUTES = 55           # hard stop for starting new variants
TIMEOUT_S = 420            # per variant (a hung run is killed); `compile` and `combined` get 2x
WORK = "/kaggle/working"
"""),
CODE("""
# ---- Environment and code ----
import json, os, shutil, signal, subprocess, sys, time, zipfile, importlib.util
from pathlib import Path
T0 = time.time()
gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines() if shutil.which("nvidia-smi") else []
print("GPUs:", *gpus, sep=chr(10) + "  ")
if len(gpus) < 1:
    raise RuntimeError("No GPU: sidebar Session options > Accelerator > GPU T4 x2.")
NGPU = int(N_GPUS or len(gpus))
INPUT = Path("/kaggle/input")
hits = sorted(INPUT.rglob("src/drago_train/__init__.py")) if INPUT.exists() else []
if hits:
    root = hits[0].parents[2]
else:
    zips = sorted(INPUT.rglob("drago_train_bundle*.zip")) if INPUT.exists() else []
    if not zips:
        raise RuntimeError("No bundle under /kaggle/input. Add the private Dataset that contains drago_train_bundle.zip (Add Input).")
    root = Path(WORK) / "bundle"
    zipfile.ZipFile(zips[0]).extractall(root)
for need, mod in {"safetensors": "safetensors", "pyyaml": "yaml"}.items():
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", need], check=True)
ENV = dict(os.environ, PYTHONPATH=str(root / "src"))
sys.path.insert(0, str(root / "src"))
from drago_train import speedplan, campaign            # pure python, no torch
subprocess.run([sys.executable, "-m", "drago_train", "fingerprint"], env=ENV, cwd=str(root), check=True)
OUT = Path(WORK) / "speed"
OUT.mkdir(exist_ok=True)
print("code root:", root, "| GPUs:", NGPU)
"""),
CODE("""
# ---- One variant = one torch.distributed.run process group; nothing here can stop the next variant ----
RESULTS, SPECS = {}, {}
def gpu_mem_used():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split() if x.strip().isdigit()]

def cleanup(name):
    # torchrun's workers may not share its process group: kill anything left of THIS variant by its own command line, then wait for the GPUs to be empty
    if shutil.which("pkill"):
        subprocess.run(["pkill", "-9", "-f", f"drago_train.speedbench --variant {name} "], capture_output=True)
    for _ in range(15):
        if not any(m > 600 for m in gpu_mem_used()):
            return
        time.sleep(2)
    print("    WARNING: GPU memory still in use after cleanup:", gpu_mem_used(), "MiB")

def run_variant(name, spec):
    SPECS[name] = spec
    if spec.get("world", 1) > NGPU:
        RESULTS[name] = {"variant": name, "status": "skipped", "error": f"needs {spec['world']} GPUs"}
        return
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(spec["world"]), "-m", "drago_train.speedbench",
           *speedplan.variant_args(name, spec, OUT, STEPS, WARMUP)]
    log = OUT / f"{name}.log"
    t = TIMEOUT_S * (2 if spec.get("compile") else 1) * (2 if str(spec.get("model", "")).startswith("twin138") else 1)
    print(f"--- {name}: {spec.get('why', '')}" + chr(10) + "    " + " ".join(cmd[3:]), flush=True)
    for old in OUT.glob(f"{name}.r*.json"):
        old.unlink()
    with open(log, "w") as lf:
        p = subprocess.Popen(cmd, env=ENV, cwd=str(root), stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = p.wait(timeout=t)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            rc = "TIMEOUT"
    cleanup(name)
    tail = log.read_text(errors="replace")[-1500:]
    RESULTS[name] = speedplan.collect(OUT, name, spec["world"], rc, tail)
    r = RESULTS[name]
    print("    ->", r["status"], (f"{r['tokens_per_s']:,.0f} tokens/s, first step {r.get('first_step_s', 0):.0f} s, peak {r.get('peak_alloc_gb', 0):.1f} GB" if r["status"] == "ok" and r.get("tokens_per_s") else r.get("error", "")[:300]), flush=True)

def over_time():
    return time.time() - T0 > MAX_MINUTES * 60

def run_chain(name):
    # the 138M run: micro-batch 4, then 2, then 1, each only after the previous failed
    n = name
    while n:
        if over_time():
            RESULTS[n] = {"variant": n, "status": "not_run", "error": "MAX_MINUTES reached"}
            return
        run_variant(n, speedplan.VARIANTS[n])
        if RESULTS[n]["status"] == "ok":
            return
        n = speedplan.FALLBACK.get(n)

def run_combined():
    flags = speedplan.combine(RESULTS)                 # needs only base and whichever variants have run; the tail is never waited for
    print("combined flags:", flags)
    if flags and not over_time():
        run_variant("combined", dict(flags, why="every flag that beat base by >= 3%", world=max(1, min(2, NGPU))))
    return flags

COMBINED = None
for name in speedplan.ORDER:
    if name in SKIP:
        continue
    if name == "combined":
        COMBINED = run_combined() if RUN_COMBINED else None
        continue
    if name == "d138_combined":
        spec = speedplan.combine_d138(RESULTS, COMBINED) if RUN_COMBINED else None
        if spec and not over_time():
            run_variant(name, spec)
        continue
    if over_time():
        RESULTS[name] = {"variant": name, "status": "not_run", "error": "MAX_MINUTES reached"}
        continue
    if name == "d138":
        run_chain(name)
        continue
    run_variant(name, speedplan.VARIANTS[name])
    if name == "base" and RESULTS[name]["status"] != "ok" and not over_time():
        print("    base failed: retrying once (every comparison depends on it)")
        run_variant(name, speedplan.VARIANTS[name])
"""),
CODE("""
# ---- Table and report ----
print(chr(10).join(speedplan.table({k: v for k, v in RESULTS.items() if k != "gemm"})))
g = RESULTS.get("gemm", {})
if g.get("status") == "ok":
    print(); print("MICRO (gemm):", json.dumps({k: v for k, v in g.items() if k not in ("traceback_tail", "step_s")}, indent=1, default=str))
b = RESULTS.get("base", {})
if b.get("profile"):
    print(); print("BASE top GPU kernels (ms per optimiser step):")
    for r in b["profile"]["top_kernels"][:15]:
        print(f"  {r['ms_per_step']:>8.1f} ms {r['pct_of_gpu_kernel_time']:>5.1f}%  x{r['calls_per_step']:<5} {r['op']}")
    print("  attention kernels seen:", b["profile"]["attention_kernels_seen"])
cfg = campaign.load(root / "configs" / "train" / "stage3_dp.yaml")
ok2 = lambda m: [r["tokens_per_s"] for r in RESULTS.values() if r.get("status") == "ok" and r.get("tokens_per_s") and r.get("world", 2) == 2 and r.get("model") == m]
best, best138 = max(ok2("p48") or [0]), max(ok2("twin138_dense") or [0])
if best:
    h = speedplan.campaign_hours(cfg, best)
    print(); print(f"best D-P speed {best:,.0f} tokens/s -> Stage 3 campaign {h['campaign_h']:.1f} h (training {h['train_only_h']:.1f} h + val {h['val_h']:.1f} h + checkpoints/start-up); needed for 20 h: {speedplan.needed_tokens_per_s(cfg):,.0f}")
PLAN138 = speedplan.main_run_plan(best138) if best138 else None
if PLAN138:
    print(f"138M main run (re-plan 5.1 rule): best measured {best138:,.0f} tokens/s, r = {PLAN138['r138']:.2f} -> tokens = {PLAN138['tokens_B']:.1f}B, {PLAN138['hours_charged']:.1f} h charged")
else:
    print("138M: no successful run (see the table): not feasible at micro-batch 1 on 16 GB, or the run was cut by MAX_MINUTES")
rep = {"results": RESULTS, "combined_flags": COMBINED, "plan_138M": PLAN138, "minutes": round((time.time() - T0) / 60, 1), "torch": b.get("torch"), "cuda": b.get("cuda"), "device": b.get("device")}
(Path(WORK) / "speed_report.json").write_text(json.dumps(rep, indent=1, default=str))
print(); print("===== PASTE ====="); print(json.dumps(rep, default=str)); print("===== PASTE =====")
"""),
    ]


def main():
    nb = {"cells": cells(), "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    Path(__file__).with_name("kaggle_speed.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

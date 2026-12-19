"""SPEED benchmark worker: `torch.distributed.run --nproc_per_node W -m drago_train.speedbench --variant NAME --out DIR ...` (one process group per variant).

It builds the REAL Trainer (real p48 model, fp16 autocast + GradScaler, fused AdamW, DDP, loss mask path) on synthetic shards and times Trainer._optimizer_step, with
CUDA-event marks inside the step (forward, backward, clip, optimiser) and the host time of the data call. Nothing is downloaded. The variant list and the
chosen/combined flags live in speedplan (pure python). A variant that fails (out of memory, compile error, unsupported kernel) writes status "failed" with the error
and exits 0, so the notebook goes on with the next variant. `--variant gemm` is the micro-benchmark (matmul TFLOP/s, SDPA kernels, the fp32 output head)."""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .config import TrainConfig
from .perf import event as _event
from .trainer import Trainer, init_dist


def gpu_state() -> list[dict]:
    """nvidia-smi snapshot: SM clock vs max, power vs limit, temperature, active throttle reasons (hex). Empty if nvidia-smi is unavailable."""
    for reasons in ("clocks_throttle_reasons.active", "clocks_event_reasons.active"):
        try:
            r = subprocess.run(["nvidia-smi", f"--query-gpu=index,name,clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu,utilization.gpu,{reasons}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20)
            if r.returncode == 0 and r.stdout.strip():
                keys = ["index", "name", "sm_clock_mhz", "sm_clock_max_mhz", "power_w", "power_limit_w", "temp_c", "util_pct", "throttle_reasons_hex"]
                return [dict(zip(keys, [x.strip() for x in ln.split(",")])) for ln in r.stdout.strip().splitlines()]
        except Exception:  # noqa: BLE001
            pass
    return []


class MaskedSynth:
    """ShardLoader plus a loss mask of the recipe loader's kind (about 1% of targets masked), so the masked-loss code path is the one timed. Same call signature as RecipeLoader."""
    def __init__(self, inner, seed: int = 0):
        self.inner, self.rng = inner, np.random.default_rng(seed)

    def take_masked(self, n: int):
        b = self.inner.take(n)
        return b, self.rng.random((n, b.shape[1] - 1)) > 0.01

    def take(self, n: int):
        return self.inner.take(n)

    def state_dict(self):
        return self.inner.state_dict()

    def load_state_dict(self, s):
        self.inner.load_state_dict(s)


def _breakdown(events: list, data_s: float, wall_s: float) -> dict:
    """ms per optimiser step from the CUDA-event marks of one step."""
    ev = [(lab, e) for lab, e in events]
    t = lambda a, b: a.elapsed_time(b)                                   # noqa: E731
    out = {"fwd": 0.0, "fwd_hidden": 0.0, "fwd_head": 0.0, "bwd": 0.0, "bwd_last_micro": 0.0, "bwd_other_micros": 0.0, "clip": 0.0, "opt": 0.0}
    bwds, hid_seen = [], False
    f0 = f1 = loop0 = loop_end = clip1 = opt1 = None
    prev = None
    for lab, e in ev:
        if lab == "loop_start":
            loop0 = e
        elif lab == "fwd0":
            f0 = e
        elif lab == "hid":
            out["fwd_hidden"] += t(f0, e)
            hid_seen = True
            hid = e
        elif lab == "fwd1":
            out["fwd"] += t(f0, e)
            if hid_seen:
                out["fwd_head"] += t(hid, e)
            f1 = e
        elif lab == "bwd1":
            bwds.append(t(f1, e))
        elif lab == "loop_end":
            loop_end = e
        elif lab == "clip1":
            clip1 = e
        elif lab == "opt1":
            opt1 = e
    out["bwd"] = sum(bwds)
    if bwds:
        out["bwd_last_micro"] = bwds[-1]
        out["bwd_other_micros"] = statistics.mean(bwds[:-1]) if len(bwds) > 1 else 0.0
    out["clip"], out["opt"] = t(loop_end, clip1), t(clip1, opt1)
    span = t(loop0, opt1)
    out["other_in_step"] = span - out["fwd"] - out["bwd"] - out["clip"] - out["opt"]          # host-to-device copies, loss scaling, ce accumulation, launch gaps
    out["data"] = data_s * 1e3
    out["gpu_span"] = span
    out["idle"] = max(0.0, wall_s * 1e3 - out["data"] - span)                                 # host time outside the marked GPU span (final float() sync, python)
    out["wall"] = wall_s * 1e3
    return out


def run_training_variant(a, ctx, save=lambda r: None) -> dict:
    from drago_model import load_model_config
    from .loader import ShardLoader
    from .shards import make_synthetic
    mc = load_model_config(a.model)
    out = Path(a.out)
    root = out / "synthetic_shards"
    if ctx.main and not (root / "manifest.json").exists():
        make_synthetic(root, tokens_per_shard=a.tokens_per_shard, vocab_size=mc.vocab_size, seed=1)
    if ctx.world > 1:
        torch.distributed.barrier()
    cfg = TrainConfig(seq_len=a.seq_len, peak_lr=3e-4, total_tokens=10**10, global_batch_tokens=a.global_batch_tokens, micro_batch_seqs=a.micro_batch, precision="fp16",
                      loss_chunk=a.loss_chunk, sdpa_backend=a.sdpa, compile=a.compile, compile_backend=a.compile_backend, shard_root=str(root), seed=1,
                      ckpt_interval_s=1500.0)
    loader = MaskedSynth(ShardLoader(root, cfg.seq_len, cfg.seed))
    tr = Trainer(mc, cfg, out / f"run_{a.variant}", ctx, loader=loader)
    cuda = ctx.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    if cuda and not a.compile:
        tr.model.final_norm.register_forward_hook(lambda m, i, o: tr.timing["events"].append(("hid", _event())) if tr.timing is not None else None)
    res = {"gpu_before": gpu_state() if (cuda and ctx.main) else []}
    walls, bds, skipped0 = [], [], 0
    for i in range(a.warmup + a.steps):
        tr.timing = {"events": [], "data_s": 0.0} if cuda else None
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        ce, gn, sk = tr._optimizer_step()
        if cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tr.step += 1
        if i == 0:
            res["first_step_s"] = dt
        if i >= a.warmup:
            walls.append(dt)
            skipped0 += int(sk)
            if cuda:
                bds.append(_breakdown(tr.timing["events"], tr.timing["data_s"], dt))
    tr.timing = None
    if cuda and ctx.main:
        res["gpu_after"] = gpu_state()
    med = statistics.median(walls)
    res.update({"step_s": [round(w, 4) for w in walls], "median_step_s": med, "mean_step_s": statistics.mean(walls), "tokens_per_s": cfg.global_batch_tokens / med,
                "tokens_per_s_mean": cfg.global_batch_tokens / statistics.mean(walls), "skipped_steps_in_window": skipped0, "last_loss": ce, "accum": tr.accum})
    if bds:
        res["breakdown_ms"] = {k: round(statistics.mean(b[k] for b in bds), 2) for k in bds[0]}
    if cuda:
        res["peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
        res["peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 2**30
    res["status"] = "ok"
    save(res)                                                  # the timing result is on disk BEFORE the profiled steps: a profiler failure or hang cannot lose it
    if a.profile:
        try:                                                   # ALL ranks run the same profiled steps (DDP sync and all_reduce are collective); only rank 0 wraps them in the profiler
            res.update(_profile(tr, report=ctx.main))
        except Exception as e:  # noqa: BLE001
            res["profile_status"] = f"failed: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
        save(res)
    return res


def _profile(tr, report: bool, steps: int = 2) -> dict:
    """Run `steps` optimiser steps on EVERY rank; with report=True (rank 0) they run inside torch.profiler and the top kernels are returned. A profiler problem on rank 0
    (enter/exit/analysis) is reported in profile_status and never changes what the other ranks do."""
    from torch.profiler import ProfilerActivity, profile
    cuda = tr.ctx.device.type == "cuda"
    prof, out = None, {}
    if report:
        try:
            prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA] if cuda else [ProfilerActivity.CPU])
            prof.__enter__()
        except Exception as e:  # noqa: BLE001
            prof, out["profile_status"] = None, f"failed at start: {type(e).__name__}: {str(e)[:150]}"
    if cuda:
        torch.cuda.synchronize()
    for _ in range(steps):
        tr._optimizer_step()
        tr.step += 1
    if cuda:
        torch.cuda.synchronize()
    if prof is None:
        return out
    try:
        prof.__exit__(None, None, None)
        rows = []
        for e in prof.key_averages():
            if cuda:
                us = getattr(e, "self_device_time_total", None)
                us = getattr(e, "self_cuda_time_total", 0.0) if us is None else us
            else:
                us = e.self_cpu_time_total                      # CPU run (tests): host kernels
            if us > 0:
                rows.append((us, e.key, e.count))
        rows.sort(reverse=True)
        tot = sum(r[0] for r in rows) or 1.0
        top = [{"op": k[:90], "ms_per_step": round(us / 1e3 / steps, 2), "calls_per_step": c // steps, "pct_of_gpu_kernel_time": round(100 * us / tot, 1)} for us, k, c in rows[:22]]
        attn = [r["op"] for r in top if any(w in r["op"].lower() for w in ("flash", "efficient", "fmha", "attention", "cutlass"))]
        out.update({"profile": {"gpu_kernel_ms_per_step": round(tot / 1e3 / steps, 1), "top_kernels": top, "attention_kernels_seen": attn}, "profile_status": "ok"})
    except Exception as e:  # noqa: BLE001
        out["profile_status"] = f"failed in analysis: {type(e).__name__}: {str(e)[:150]}"
    return out


def run_micro(a, ctx) -> dict:
    """Isolated costs on cuda:0: sustained fp16 matmul rate (clocks and power sampled at the end), the model's own matmul shapes, SDPA per backend, the fp32 output head."""
    import torch.nn.functional as F
    from drago_model.blocks import RMSNorm
    from drago_model.model import _nll_z
    from .perf import sdpa_context
    dev = ctx.device

    def timeit(fn, n=20, warm=4):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / n

    res = {"gpu_before": gpu_state()}
    x = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    y = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    t_end, n = time.time() + 8.0, 0
    torch.cuda.synchronize()
    t0 = time.time()
    while time.time() < t_end:
        for _ in range(10):
            x @ y
        torch.cuda.synchronize()
        n += 10
    res["sustained_gemm_4096_tflops"] = 2 * 4096**3 * n / (time.time() - t0) / 1e12
    res["gpu_after_sustained"] = gpu_state()
    shapes = {"qkv-ish (8192x512 @ 512x1024)": (8192, 512, 1024), "attn-out (8192x512 @ 512x512)": (8192, 512, 512), "ffn up (8192x512 @ 512x1408)": (8192, 512, 1408),
              "ffn down (8192x1408 @ 1408x512)": (8192, 1408, 512), "head (8192x512 @ 512x40960)": (8192, 512, 40960)}
    g = {}
    for k, (m, kk, nn_) in shapes.items():
        A, B = torch.randn(m, kk, device=dev, dtype=torch.float16), torch.randn(kk, nn_, device=dev, dtype=torch.float16)
        ms = timeit(lambda: A @ B)
        g[k] = {"ms": round(ms, 3), "tflops": round(2 * m * kk * nn_ / ms / 1e9, 1)}
    res["model_shapes_fp16"] = g
    q = torch.randn(4, 4, 2048, 128, device=dev, dtype=torch.float16, requires_grad=True)
    k_ = torch.randn(4, 4, 2048, 128, device=dev, dtype=torch.float16, requires_grad=True)
    v = torch.randn(4, 4, 2048, 128, device=dev, dtype=torch.float16, requires_grad=True)
    sd = {}
    for name in ("auto", "efficient", "math", "flash", "cudnn"):
        try:
            def fb(name=name):
                with sdpa_context(name):
                    o = F.scaled_dot_product_attention(q, k_, v, is_causal=True)
                o.backward(torch.ones_like(o))
            sd[name] = {"fwd_bwd_ms_per_layer_microbatch4": round(timeit(fb, 10), 3)}
        except Exception as e:  # noqa: BLE001
            sd[name] = {"error": str(e).splitlines()[0][:160]}
    res["sdpa_B4_H4_T2048_D128_causal"] = sd
    h = torch.randn(8192, 512, device=dev, dtype=torch.float16, requires_grad=True)
    w = torch.randn(40960, 512, device=dev, dtype=torch.float32, requires_grad=True)
    tg = torch.randint(0, 40960, (8192,), device=dev)

    def head():
        with torch.autocast("cuda", dtype=torch.float16):
            a_, b_ = _nll_z(h, w, tg, None)
        (a_ + b_).backward()
    res["head_fp32_logits_fwd_bwd_ms_per_microbatch4"] = round(timeit(head, 10), 2)
    nrm = RMSNorm(512).to(dev)
    xn = torch.randn(4, 2048, 512, device=dev, dtype=torch.float16, requires_grad=True)
    res["rmsnorm_512_fwd_bwd_ms"] = round(timeit(lambda: nrm(xn).sum().backward(), 20), 3)
    res["gpu_after"] = gpu_state()
    res["tokens_per_s"] = None
    return res


def mc_name(model: str) -> str:
    return Path(model).stem if model.endswith((".yaml", ".yml")) else model


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="drago_train.speedbench")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="p48")
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--global-batch-tokens", type=int, default=131_072)
    ap.add_argument("--sdpa", default="auto", choices=["auto", "flash", "efficient", "math", "cudnn"])
    ap.add_argument("--loss-chunk", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-backend", default="inductor")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--tokens-per-shard", type=int, default=2_000_000)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    ctx = init_dist(force_cpu=a.cpu)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    res = {"variant": a.variant, "model": mc_name(a.model), "rank": ctx.rank, "world": ctx.world, "micro_batch": a.micro_batch, "sdpa": a.sdpa, "compile": a.compile, "loss_chunk": a.loss_chunk,
           "torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(ctx.local_rank) if ctx.device.type == "cuda" else "cpu"}
    t0 = time.time()
    path = Path(a.out) / f"{a.variant}.r{ctx.rank}.json"
    save = lambda r: path.write_text(json.dumps({**res, **r, "seconds": round(time.time() - t0, 1)}, indent=1, default=str), encoding="utf-8")        # noqa: E731
    try:
        res.update(run_micro(a, ctx) if a.variant == "gemm" else run_training_variant(a, ctx, save))
        res["status"] = "ok"
    except BaseException as e:  # noqa: BLE001  (an out-of-memory or compile error must not stop the notebook: record it and exit 0)
        res.update({"status": "failed", "error": f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}", "traceback_tail": traceback.format_exc()[-1500:]})
        if ctx.device.type == "cuda":
            try:
                res["peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
            except Exception:  # noqa: BLE001
                pass
    res["seconds"] = round(time.time() - t0, 1)
    save(res)
    print(f"[speedbench] {a.variant} rank {ctx.rank}: {res['status']}" + (f" {res.get('tokens_per_s', 0):,.0f} tok/s" if res["status"] == "ok" and res.get("tokens_per_s") else f" {res.get('error', '')}"), flush=True)
    # A failed rank exits non-zero AFTER writing its JSON: torchrun's agent then stops the other ranks at once (a peer left in a collective would hang until the notebook timeout).
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())

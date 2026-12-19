"""Training loop for the plain dense baseline: AdamW + WSD schedule, fp16 autocast + GradScaler (fp32 master weights), accumulation,
DDP (torchrun) or single device, exact resume, checkpoint cadence, stability detectors, JSONL logging, time/token guards, run summary.

Two-GPU scheme (Kaggle 2xT4): DistributedDataParallel, one process per GPU, launched with `torchrun` (or torch.distributed.run)
as a subprocess of the notebook, NCCL backend. See DESIGN.md for why not DataParallel / in-notebook spawn / two independent runs.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import signal
import time
from datetime import timedelta
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from drago_model import ModelConfig, build_model, flops_per_token

from .ckpt import BackgroundUploader, CheckpointManager
from .config import TrainConfig
from .loader import ShardLoader
from .optim import build_optimizer, lr_at
from .perf import event as _event, sdpa_context
from .runinfo import dump, fingerprint, git_info, lock_sha256
from .stability import StabilityMonitor

# RFC-0003 section 7.1: expected tokens/s on 2xT4 at 30% MFU (the only per-config figures the RFC states)
RFC_EXPECTED_TOKENS_PER_S = {"p48": 114_100.0, "twin138_dense": 39_400.0}
T4_FP16_PEAK = 65e12


@dataclass
class DistCtx:
    rank: int = 0
    world: int = 1
    local_rank: int = 0
    device: torch.device = torch.device("cpu")

    @property
    def main(self) -> bool:
        return self.rank == 0


def init_dist(force_cpu: bool = False) -> DistCtx:
    """Read torchrun's environment. Single process if WORLD_SIZE is unset."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank, lr = int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available() and not force_cpu
    if world > 1 and not dist.is_initialized():
        # 30 min: rank 0 alone does the session-end upload drain (2 x stop_margin_s/2 = 10 min) and hub waits while the other rank sits in a barrier
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=30))
    if cuda:
        torch.cuda.set_device(lr)
    return DistCtx(rank, world, lr, torch.device("cuda", lr) if cuda else torch.device("cpu"))


class JsonlLog:
    def __init__(self, path: Path | None):
        self.path = path
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, rec: dict) -> None:
        if self.path is None:
            return
        rec = {"t": round(time.time(), 3), **rec}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")


def _scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


class Trainer:
    def __init__(self, model_cfg: ModelConfig, cfg: TrainConfig, run_dir: str | Path, ctx: DistCtx | None = None, uploader_backend=None,
                 loader: ShardLoader | None = None, print_fn=print, eval_fn=None, run_meta: dict | None = None):
        """eval_fn(model, device, rank, world, autocast_dtype) -> dict: collective (every rank calls it), log only; run at `cfg.eval_fracs`.
        run_meta: extra facts recorded in the hub run manifest (shard manifest sha256, tokenizer sha256, ...)."""
        if cfg.peak_lr is None:
            raise ValueError("peak_lr is a nuisance hyperparameter and has no default: set it explicitly")
        if cfg.seq_len > model_cfg.max_seq_len:
            raise ValueError(f"seq_len {cfg.seq_len} exceeds the model's max_seq_len {model_cfg.max_seq_len}")
        self.mcfg, self.cfg = model_cfg, cfg
        self.ctx = ctx or DistCtx()
        self.run_dir = Path(run_dir)
        self.print = print_fn if self.ctx.main else (lambda *a, **k: None)
        if self.ctx.main:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        self.barrier()
        self.log = JsonlLog(self.run_dir / "log.jsonl" if self.ctx.main else None)
        dev = self.ctx.device
        self.cuda = dev.type == "cuda"
        self.use_fp16 = cfg.precision == "fp16" and self.cuda
        self.world = self.ctx.world
        per_step = self.world * cfg.micro_batch_seqs
        if cfg.global_batch_seqs % per_step:
            raise ValueError(f"global batch {cfg.global_batch_seqs} seqs is not divisible by world {self.world} x micro {cfg.micro_batch_seqs}")
        self.accum = cfg.global_batch_seqs // per_step
        self.total_steps = cfg.total_steps()
        self.loader = loader or ShardLoader(cfg.shard_root, cfg.seq_len, cfg.seed, cfg.mixture)
        self.model = build_model(model_cfg, cfg.seed).to(dev)
        self.model.activation_checkpointing = cfg.activation_checkpointing
        self.model.train()
        torch.manual_seed(cfg.seed * 1_000_003 + self.ctx.rank)       # dropout / any other torch RNG use: seeded by the run seed
        random.seed(cfg.seed + self.ctx.rank), np.random.seed((cfg.seed + self.ctx.rank) % 2**32)
        self.dmodel = self.fwd = self.model
        self.exec_info: dict | None = None                              # {"mode": "compiled"|"eager", "micro_batch_seqs": ...}: part of the run record, locked for the run
        self._found = None
        self._found_loaded = False
        self._deferred_exec = bool(cfg.micro_probe) or cfg.compile_fallback or cfg.exec_mode_required is not None
        if not self._deferred_exec:                                     # plain path: compile as configured, no probe (fit() defers it when it must read the checkpoint's recorded mode first)
            self._setup_exec(None)
        self.timing: dict | None = None                                 # set by speedbench: CUDA-event marks and host data time of the NEXT optimiser steps
        self.opt = build_optimizer(self.model, cfg.peak_lr, cfg.betas, cfg.eps, cfg.weight_decay, fused=self.cuda)
        self.scaler = _scaler(self.use_fp16)
        self.monitor = StabilityMonitor(warmup_steps=max(1, round(cfg.warmup_frac * self.total_steps)))
        self.eval_fn, self.run_meta = eval_fn, dict(run_meta or {})
        self.uploaded_ok: dict[str, str] = {}
        self.uploader = (BackgroundUploader(uploader_backend, cfg.upload_prefix, self._on_upload_event)
                         if (self.ctx.main and uploader_backend is not None and cfg.upload_prefix) else None)
        self.ckpt = CheckpointManager(self.run_dir / "checkpoints", cfg.ckpt_keep, self.uploader, self.log) if self.ctx.main else None
        self.step = 0
        self.tokens_seen = 0
        self.skipped = 0
        self.next_milestone = 1
        self.w1_docs: list | None = None                                 # fixed documents for the fp16 conversion check (main run; set by the CLI)
        self.milestones_done: list[dict] = []
        self.next_eval = 0
        self.elapsed_train_s = 0.0
        self._stop_signal = False
        self._n_saves = 0
        self.status = "created"

    # ---- execution mode: compile / eager, micro-batch probe ---------------------------------------------------------------------
    def _agree_max(self, code: int) -> int:
        if self.world == 1:
            return code
        t = torch.tensor([code], device=self.ctx.device if self.cuda else "cpu")
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return int(t.item())

    def _set_micro(self, micro: int) -> None:
        per_step = self.world * micro
        if self.cfg.global_batch_seqs % per_step:
            raise ValueError(f"global batch {self.cfg.global_batch_seqs} seqs is not divisible by world {self.world} x micro {micro}")
        self.cfg.micro_batch_seqs, self.accum = micro, self.cfg.global_batch_seqs // per_step

    def _compile(self) -> None:
        self.model.compile(backend=self.cfg.compile_backend)            # in place: parameters, state_dict keys and DDP hooks are unchanged; token_nll (val scoring) stays eager

    def _uncompile(self) -> None:
        self.model._compiled_call_impl = None
        try:
            torch.compiler.reset()                                      # drop cached graphs (a new micro-batch shape must not become a dynamic-shape recompile)
        except Exception:  # noqa: BLE001
            pass

    def _probe(self, micro: int) -> float | None:
        """One forward + backward at the real micro-batch shape (and mask presence), under the real autocast / SDPA settings. Triggers the compile, so it also takes the
        ~1 min compile time that the first step would take anyway (the compiled graph is reused). Reserves the AdamW state (2 fp32 tensors per parameter), which exists only after
        the first optimiser step. Leaves no trace: no grads, RNG state restored, no optimiser step. Returns peak GB on CUDA."""
        cfg, dev = self.cfg, self.ctx.device
        cpu_rng, cuda_rng = torch.get_rng_state(), (torch.cuda.get_rng_state(dev) if self.cuda else None)
        reserve = None
        try:
            L = int(getattr(self.loader, "L", cfg.seq_len))
            g = torch.Generator().manual_seed(12345)
            ids = torch.randint(0, self.mcfg.vocab_size, (micro, L + 1), generator=g).to(dev)
            x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
            m = torch.ones(micro, L, dtype=torch.bool, device=dev) if hasattr(self.loader, "take_masked") else None
            if self.cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                reserve = torch.empty(2 * 4 * sum(p.numel() for p in self.model.parameters()), dtype=torch.uint8, device=dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=self.use_fp16), sdpa_context(cfg.sdpa_backend):
                loss, _, _ = self.model(x, y, loss_chunk=cfg.loss_chunk, loss_mask=m)
            loss.backward()
            if self.cuda:
                torch.cuda.synchronize(dev)
                return round(torch.cuda.max_memory_allocated(dev) / 2**30, 2)
            return None
        finally:
            reserve = None
            for p in self.model.parameters():
                p.grad = None
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, dev)

    @staticmethod
    def _is_oom(e: BaseException) -> bool:
        return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()

    def _setup_exec(self, prior: dict | None) -> None:
        """Choose and apply the execution mode (compile or eager) and the micro-batch, then wrap in DDP. `prior` = the "exec" record of the checkpoint being resumed.
        Rules: a run's mode is part of its record. A resumed run keeps its recorded mode and micro-batch (compile requested + recorded eager = the earlier fall-back stands;
        recorded compiled + compile now impossible = refuse, never a silent switch). `exec_mode_required` (the campaign's mode, from its first run) is enforced the same way.
        Fresh start with `compile_fallback`: try compile; if the probe fails, run eager and record why. Micro-batch: first of `micro_probe` that fits (out of memory -> next)."""
        cfg = self.cfg
        pm, req = (prior or {}).get("mode"), cfg.exec_mode_required
        if pm and req and pm != req:
            raise ValueError(f"run mode mismatch: the checkpoint was written in {pm} mode but the campaign requires {req}; refusing")
        locked = pm or req
        mode = locked or ("compiled" if cfg.compile else "eager")
        if mode == "compiled" and not cfg.compile:
            raise ValueError("this run is locked to compiled mode (checkpoint record or campaign) but compile=False; refusing to run it in a different mode")
        strict = (mode == "compiled" and locked is not None) or not cfg.compile_fallback
        cands = [int(prior["micro_batch_seqs"])] if prior and prior.get("micro_batch_seqs") else list(cfg.micro_probe or [cfg.micro_batch_seqs])
        info = {"mode": mode, "micro_batch_seqs": cands[0], "compile_requested": bool(cfg.compile), "compile_backend": cfg.compile_backend if mode == "compiled" else None,
                "sdpa_backend": cfg.sdpa_backend, "loss_chunk": cfg.loss_chunk, "compile_fell_back": False, "fallback_reason": None, "locked_by": "checkpoint" if pm else ("campaign" if req else None),
                "micro_candidates": cands, "micro_out_of_memory": [], "probe_peak_gb": None}
        probing = bool(cfg.micro_probe) or cfg.compile_fallback
        i = 0
        while True:
            micro = cands[i]
            self._set_micro(micro)
            if mode == "compiled":
                self._compile()
            if not probing:
                break
            code, err = 0, None                                         # 0 fits, 1 out of memory, 2 other failure
            try:
                info["probe_peak_gb"] = self._probe(micro)
            except Exception as e:  # noqa: BLE001
                code, err = (1 if self._is_oom(e) else 2), f"{type(e).__name__}: {str(e)[:300]}"
            code = self._agree_max(code)
            if code == 0:
                break
            if self.cuda:
                import gc
                gc.collect()
                torch.cuda.empty_cache()
            if code == 1:
                info["micro_out_of_memory"].append(micro)
                self.log({"event": "exec_probe_oom", "micro_batch_seqs": micro, "mode": mode, "error": err})
                if mode == "compiled":
                    self._uncompile()
                i += 1
                if i >= len(cands):
                    raise RuntimeError(f"out of memory at every micro-batch candidate {cands} in {mode} mode")
                continue
            self._uncompile()                                           # a compile failure (or any other probe failure)
            if mode == "compiled" and not strict:
                mode = "eager"
                info.update(mode="eager", compile_backend=None, compile_fell_back=True, fallback_reason=err or "compile failed on another rank")
                self.log({"event": "compile_fallback", "reason": info["fallback_reason"]})
                self.print(f"[train] COMPILE FAILED at start-up, falling back to eager (recorded): {info['fallback_reason']}")
                continue
            raise RuntimeError(f"probe failed in {mode} mode ({'the run is locked to this mode: refusing to continue in another' if locked else 'no fallback configured'}): {err}")
        info["micro_batch_seqs"] = micro
        self.exec_info = info
        self.log({"event": "exec_setup", **info})
        self.print(f"[train] exec mode {info['mode']}, micro-batch {micro} x accum {self.accum}" + (f", probe peak {info['probe_peak_gb']} GB" if info["probe_peak_gb"] else ""))
        self.dmodel = self.model
        if self.world > 1:
            self.dmodel = torch.nn.parallel.DistributedDataParallel(
                self.model, device_ids=[self.ctx.local_rank] if self.cuda else None, broadcast_buffers=False, gradient_as_bucket_view=True)
        self.fwd = self.dmodel

    def _on_upload_event(self, e: dict) -> None:
        if e.get("event") == "upload_ok":
            self.uploaded_ok[e["path"]] = e["sha256"]
        self.log(e)

    # ---- milestones and the val-only E1 curve -------------------------------------------------------------------------------
    def _eff_total_tokens(self) -> int:
        return self.total_steps * self.cfg.global_batch_tokens          # tokens actually trained (total_tokens need not be a multiple of the batch)

    def _next_ms_frac(self) -> float | None:
        cfg, i = self.cfg, self.next_milestone - 1
        if cfg.milestone_fracs:
            return float(cfg.milestone_fracs[i]) if i < len(cfg.milestone_fracs) else None
        f = (i + 1) * cfg.milestone_frac
        return f if f <= 1.0 + 1e-9 else None

    def _next_eval_frac(self) -> float | None:
        ef = self.cfg.eval_fracs
        return float(ef[self.next_eval]) if (self.eval_fn is not None and self.next_eval < len(ef)) else None

    def _reached(self, frac: float | None) -> bool:
        return frac is not None and self.tokens_seen >= frac * self._eff_total_tokens() - 1e-6

    def _do_milestones(self) -> None:
        crossed = []
        while self._reached(self._next_ms_frac()):
            crossed.append(self._next_ms_frac())
            self.next_milestone += 1
        if crossed and self.ctx.main:
            dtype, check = self.cfg.milestone_dtype, None
            final = max(crossed) >= 1.0 - 1e-9
            if self.cfg.milestone_fp16_check and dtype == "fp16" and (not self.milestones_done or final):
                check = self._fp16_check()
                self.log({"event": "fp16_check", "step": self.step, **check})
                if not check["ok"]:
                    dtype = "fp32"                                      # the conversion is not safe: keep this milestone in full precision
            if final and self.cfg.final_milestone_fp32:
                dtype = "fp32"
            fps = ld_fp["sha256"] if (ld_fp := (self.loader.data_order_fingerprint() if hasattr(self.loader, "data_order_fingerprint") else None)) else None
            info = {"tokens_seen": self.tokens_seen, "fraction": crossed[-1], "fractions": crossed}
            if fps:
                info["data_order_fingerprint_sha256"] = fps
            if check:
                info["fp16_check"] = check
            p = self.ckpt.save_milestone(self.step, self.model.state_dict(), info, dtype)
            sha = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))["sha256"]
            for f in crossed:
                self.milestones_done.append({"fraction": f, "step": self.step, "tokens_seen": self.tokens_seen, "file": f"milestones/{p.name}", "sha256": sha,
                                             "dtype": dtype, **({"data_order_fingerprint_sha256": fps} if fps else {}), **({"fp16_check": check} if check else {})})

    def _fp16_check(self) -> dict:
        """fp16 conversion check of the main run: (a) every float weight finite and |w| < 65,504, (b) loss on the fixed W1 documents with fp16-rounded weights within 0.1% (relative) of fp32.
        Without W1 documents the loss criterion cannot be met, so the check fails and the milestone stays fp32."""
        sd = self.model.state_dict()
        fl = [v for v in sd.values() if v.is_floating_point()]
        nonfinite = any(not bool(torch.isfinite(v).all()) for v in fl)
        max_abs = max(float(v.detach().abs().max()) for v in fl)
        res = {"nonfinite": nonfinite, "max_abs": max_abs, "limit": 65504.0, "w1_docs": len(self.w1_docs or [])}
        ok = (not nonfinite) and max_abs < 65504.0
        if not self.w1_docs:
            res.update(ok=False, reason="no W1 documents supplied: the loss criterion cannot be checked")
            return res
        from .evalhook import heldout_nats_per_byte
        docs = [(list(d), len(d)) for d in self.w1_docs]
        ac = torch.float16 if self.use_fp16 else None
        backup = {k: v.detach().clone() for k, v in sd.items()}
        try:
            l32 = heldout_nats_per_byte(self.model, docs, self.cfg.seq_len, self.ctx.device, self.cfg.eval_batch, ac)["nats_per_byte"]
            self.model.load_state_dict({k: (v.half().float() if v.is_floating_point() else v) for k, v in backup.items()})
            l16 = heldout_nats_per_byte(self.model, docs, self.cfg.seq_len, self.ctx.device, self.cfg.eval_batch, ac)["nats_per_byte"]
        finally:
            self.model.load_state_dict(backup)
        rel = abs(l16 - l32) / max(abs(l32), 1e-12)
        res.update(loss_fp32=l32, loss_fp16=l16, relative_difference=rel, ok=bool(ok and rel <= 1e-3))
        return res

    def _do_eval(self) -> None:
        crossed = []
        while self._reached(self._next_eval_frac()):
            crossed.append(self._next_eval_frac())
            self.next_eval += 1
        if not crossed:
            return
        t0 = time.time()
        was = self.model.training
        self.model.eval()
        res = self.eval_fn(self.model, self.ctx.device, self.ctx.rank, self.world, torch.float16 if self.use_fp16 else None)
        self.model.train(was)
        if self.ctx.main:
            self.log({"event": "heldout_val", "step": self.step, "tokens": self.tokens_seen, "fraction": crossed[-1], "split": "val",
                      "eval_seconds": round(time.time() - t0, 1), **res})

    # ---- distributed helpers ------------------------------------------------------------------------------------------------
    def barrier(self) -> None:
        if self.ctx.world > 1:
            dist.barrier()

    def _bcast_flag(self, flag: int) -> int:
        if self.world == 1:
            return flag
        t = torch.tensor([flag], device=self.ctx.device if self.cuda else "cpu")
        dist.broadcast(t, 0)
        return int(t.item())

    # ---- state --------------------------------------------------------------------------------------------------------------
    def _rng_state(self) -> dict:
        s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
             "cuda": torch.cuda.get_rng_state(self.ctx.device) if self.cuda else None}
        if self.world == 1:
            return {"ranks": [s]}
        out = [None] * self.world
        dist.all_gather_object(out, s)
        return {"ranks": out}

    def _set_rng_state(self, st: dict) -> None:
        ranks = st["ranks"]
        s = ranks[self.ctx.rank] if self.ctx.rank < len(ranks) else ranks[0]
        random.setstate(s["python"]), np.random.set_state(s["numpy"]), torch.set_rng_state(s["torch"])
        if self.cuda and s["cuda"] is not None:
            torch.cuda.set_rng_state(s["cuda"], self.ctx.device)

    def _train_state(self) -> dict:
        rng = self._rng_state()                                        # collective: every rank calls
        return {"opt": self.opt.state_dict(), "scaler": self.scaler.state_dict(), "step": self.step, "tokens_seen": self.tokens_seen,
                "skipped": self.skipped, "loader": self.loader.state_dict(), "rng": rng, "monitor": self.monitor.state_dict(),
                "next_milestone": self.next_milestone, "next_eval": self.next_eval, "milestones_done": self.milestones_done,
                "uploaded_ok": dict(self.uploaded_ok), "elapsed_train_s": self.elapsed_train_s,
                "model_cfg_hash": self.mcfg.hash(), "train_cfg_hash": self.cfg.hash(), "world": self.world,
                "exec": {k: (self.exec_info or {}).get(k) for k in ("mode", "micro_batch_seqs")}}

    def _save(self, final: bool = False, session_end: bool = False) -> None:
        """Every rank calls (collective state gather). Interval checkpoints are uploaded every `upload_every`-th time; the last checkpoint of a session
        (final or stopping for any reason) is always uploaded, because it is the one the next session resumes from."""
        ts = self._train_state()
        self._n_saves += 1
        if self.ctx.main:
            up = final or session_end or self._n_saves % self.cfg.upload_every == 0
            self.ckpt.save(self.step, self.model.state_dict(), ts, {"tokens_seen": self.tokens_seen, "final": final}, upload=up)
        self.barrier()

    def resume(self) -> bool:
        """Load the newest valid checkpoint (every rank reads the same files). Refuses a changed config."""
        found = self._found if self._found_loaded else CheckpointManager(self.run_dir / "checkpoints", self.cfg.ckpt_keep, None, self.log).load_latest()
        self._found, self._found_loaded = None, False
        if found is None:
            return False
        weights, ts, _ = found
        if ts["model_cfg_hash"] != self.mcfg.hash() or ts["train_cfg_hash"] != self.cfg.hash():
            raise ValueError("checkpoint was written under a different model/train config; refusing to resume (use a new run_dir)")
        pm = (ts.get("exec") or {}).get("mode")                        # older checkpoints carry no record: nothing to compare
        if pm and self.exec_info and pm != self.exec_info["mode"]:
            raise ValueError(f"checkpoint was written in {pm} mode, this process runs {self.exec_info['mode']}; refusing to resume in a different mode (use the same compile setting, or a new run_dir)")
        self.model.load_state_dict(weights)
        self.opt.load_state_dict(ts["opt"])
        self.scaler.load_state_dict(ts["scaler"])
        self.step, self.tokens_seen, self.skipped = ts["step"], ts["tokens_seen"], ts["skipped"]
        self.next_milestone, self.elapsed_train_s = ts["next_milestone"], ts["elapsed_train_s"]
        self.next_eval, self.milestones_done, self.uploaded_ok = ts.get("next_eval", 0), list(ts.get("milestones_done", [])), dict(ts.get("uploaded_ok", {}))
        self.loader.load_state_dict(ts["loader"])
        self.monitor.load_state_dict(ts["monitor"])
        self._set_rng_state(ts["rng"])
        self.log({"event": "resumed", "step": self.step, "tokens_seen": self.tokens_seen})
        return True

    # ---- one optimiser step -------------------------------------------------------------------------------------------------
    def _optimizer_step(self) -> tuple[float, float, bool]:
        cfg, dev = self.cfg, self.ctx.device
        lr = lr_at(self.step, self.total_steps, cfg.peak_lr, cfg.warmup_frac, cfg.stable_frac, cfg.final_lr_frac)
        for g in self.opt.param_groups:
            g["lr"] = lr
        # Loss mask (RFC-0002 row 29: register-tag targets are not scored). A loader that has `take_masked` (the recipe loader) supplies it; the plain
        # shard loader has none and every target counts. Masked batches are normalised by the number of scored targets of the WHOLE global batch, so the
        # gradient is the exact per-scored-token mean however many masked targets each micro-batch / rank happens to hold. With an all-True mask the
        # weights equal 1/accum and this is the unmasked path.
        tm = self.timing
        mark = (lambda label: tm["events"].append((label, _event()))) if tm is not None else (lambda label: None)
        t_data = time.perf_counter()
        take_masked = getattr(self.loader, "take_masked", None)
        if take_masked is not None:
            batch, lmask = take_masked(cfg.global_batch_seqs)
        else:
            batch, lmask = self.loader.take(cfg.global_batch_seqs), None
        r0, r1 = self.ctx.rank * self.accum * cfg.micro_batch_seqs, (self.ctx.rank + 1) * self.accum * cfg.micro_batch_seqs
        mine = batch[r0:r1]
        mine_mask = None if lmask is None else lmask[r0:r1]
        n_scored = None if lmask is None else max(1.0, float(lmask.sum()))
        ce_sum = torch.zeros((), device=dev)
        mb = cfg.micro_batch_seqs
        if tm is not None:
            tm["data_s"] = tm.get("data_s", 0.0) + time.perf_counter() - t_data
        mark("loop_start")
        for j in range(self.accum):
            t = torch.from_numpy(mine[j * mb:(j + 1) * mb]).to(dev, non_blocking=True)
            x, y = t[:, :-1].contiguous(), t[:, 1:].contiguous()
            if mine_mask is None:
                m, w = None, 1.0 / self.accum
            else:
                mj = mine_mask[j * mb:(j + 1) * mb]
                m, w = torch.from_numpy(mj).to(dev, non_blocking=True), float(mj.sum()) * self.world / n_scored
            sync = contextlib.nullcontext() if (j == self.accum - 1 or self.world == 1) else self.dmodel.no_sync()
            with sync:
                mark("fwd0")
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=self.use_fp16), sdpa_context(cfg.sdpa_backend):
                    loss, ce, _ = self.fwd(x, y, loss_chunk=cfg.loss_chunk, loss_mask=m)
                mark("fwd1")
                self.scaler.scale(loss / self.accum if m is None else loss * w).backward()
                mark("bwd1")
            ce_sum += ce.detach() / self.accum if m is None else ce.detach() * w
        if self.world > 1:
            dist.all_reduce(ce_sum), ce_sum.div_(self.world)
        mark("loop_end")
        if self.use_fp16:
            self.scaler.unscale_(self.opt)
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        finite = bool(torch.isfinite(gn))
        mark("clip1")
        if self.use_fp16:
            self.scaler.step(self.opt)
            self.scaler.update()
        elif finite:
            self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        mark("opt1")
        return float(ce_sum), float(gn), not finite

    # ---- main loop ----------------------------------------------------------------------------------------------------------
    def _install_signals(self) -> None:
        def h(signum, frame):
            self._stop_signal = True
        for s in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(s, h)
            except (ValueError, OSError):
                pass

    def fit(self) -> dict:
        cfg = self.cfg
        t_start = time.time()
        if self.uploader is not None:
            self.uploader.deadline = t_start + cfg.max_wall_s     # hub waits count against MAX_HOURS: none is taken past the end of the session
        self._install_signals()
        if self.exec_info is None:                                      # deferred set-up: needs the recorded mode / micro-batch of the checkpoint we are about to resume
            self._found, self._found_loaded = CheckpointManager(self.run_dir / "checkpoints", self.cfg.ckpt_keep, None, self.log).load_latest(), True
            self._setup_exec((self._found[1].get("exec") or None) if self._found else None)
        resumed = self.resume()
        if self.ctx.main:
            self._write_manifest(resumed)
        self.print(f"[train] {self.mcfg.name}: {self.total_steps} steps, global batch {cfg.global_batch_tokens} tokens, world {self.world}, "
                   f"accum {self.accum}, precision {'fp16' if self.use_fp16 else 'fp32'}, start step {self.step}")
        last_save = time.time()
        exs = getattr(self.loader, "excluded_strata", [])
        if exs and self.ctx.main:
            self.log({"event": "excluded_strata", "strata": exs})
            self.print(f"[train] EXCLUDED strata (no complete window): {[(e['stratum'], e['tokens']) for e in exs]}; their weight is renormalised pro rata over the others: {exs[0]['weight_redistributed_pro_rata_over_remaining_strata']}")
        sk = self._skip_info()
        if sk and self.ctx.main:
            self.log({"event": "skip_list", **sk})
            self.print(f"[train] skip list: {sk['entries_total']} documents listed, {sk['entries_active']} active (removed from the stream), {sk['entries_inactive']} inactive"
                       + (" (their shards were not fetched: SUBSET run)" if sk["subset"] else ""))
        start_step, start_tokens = self.step, self.tokens_seen
        steady_tok, steady_s, ckpt_s = 0, 0.0, 0.0
        win_tok, win_s = 0, 0.0
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        stop_reason = "complete"
        while self.step < self.total_steps:
            t0 = time.time()
            ce, gn, skipped = self._optimizer_step()
            if self.cuda:
                torch.cuda.synchronize()
            dt = time.time() - t0
            self.step += 1
            self.tokens_seen += cfg.global_batch_tokens
            self.skipped += int(skipped)
            self.elapsed_train_s += dt
            scale = float(self.scaler.get_scale()) if self.use_fp16 else None
            if self.step - start_step > cfg.throughput_warmup_steps:
                steady_tok += cfg.global_batch_tokens
                steady_s += dt
            win_tok, win_s = win_tok + cfg.global_batch_tokens, win_s + dt
            if self.ctx.main:
                for ev in self.monitor.update(self.step - 1, ce, skipped, scale):
                    self.log(ev)
                    self.print(f"[stability] {ev}")
                if self.step % cfg.log_every == 0 or self.step == 1:
                    self.log({"event": "step", "step": self.step, "tokens": self.tokens_seen, "loss": ce, "lr": self.opt.param_groups[0]["lr"],
                              "grad_norm": gn, "loss_scale": scale, "tokens_per_s": win_tok / max(win_s, 1e-9),
                              "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if self.cuda else None,
                              "skipped_total": self.skipped, "spike_count": self.monitor.spike_count,
                              "epochs": {k: round(v, 4) for k, v in self.loader.epochs().items()}})
                    win_tok, win_s = 0, 0.0
                if skipped:
                    self.log({"event": "step_skipped_nonfinite", "step": self.step, "loss_scale": scale})
            # decisions are made on rank 0 and broadcast so every rank takes the same branch
            decision = 0
            if self.ctx.main:
                el = time.time() - t_start
                if self.step >= self.total_steps:
                    decision = 0
                elif el >= cfg.max_wall_s - cfg.stop_margin_s:
                    decision, stop_reason = 1, "time_budget"
                elif cfg.max_session_tokens is not None and self.tokens_seen - start_tokens >= cfg.max_session_tokens:
                    decision, stop_reason = 1, "token_budget"
                elif self._stop_signal or (self.run_dir / "STOP").exists():
                    decision, stop_reason = 1, "stop_requested"
                if time.time() - last_save >= cfg.ckpt_interval_s:
                    decision |= 2
                if self._reached(self._next_ms_frac()):
                    decision |= 4
                if self._reached(self._next_eval_frac()):
                    decision |= 8
            decision = self._bcast_flag(decision)
            if decision & 4:
                self._do_milestones()
            if decision & 8:
                self._do_eval()
            if decision & 3:
                tc = time.time()
                self._save(session_end=bool(decision & 1))
                last_save = time.time()
                ckpt_s += last_save - tc
            if decision & 1:
                stop_reason = self._bcast_obj(stop_reason)
                break
        if self.step >= self.total_steps:
            tc = time.time()
            self._save(final=True)
            ckpt_s += time.time() - tc
            stop_reason = "complete"
        if self.uploader is not None:
            self.uploader.retry_failed()                          # uploads that failed earlier (429 / network) get one more go before the session ends
            ok = self.uploader.drain(cfg.stop_margin_s / 2)
            self.log({"event": "upload_drain", "finished": ok})
        self.status = stop_reason
        summary = self._summary(time.time() - t_start, steady_tok, steady_s, ckpt_s, start_step, stop_reason)
        if self.ctx.main:
            self.log({"event": "summary", **summary})
            self._write_manifest(resumed, summary)
            self.print("[train] summary " + json.dumps(summary, indent=1))
            if self.uploader is not None:
                self._upload_hub_manifest(summary, stop_reason, start_step)
                self.log({"event": "upload_drain_manifest", "finished": self.uploader.drain(cfg.stop_margin_s / 2)})
        self.barrier()
        return summary

    def _upload_hub_manifest(self, summary: dict, status: str, start_step: int) -> None:
        """train/<run>/run_manifest.json: what the statistician and the next session read. Sessions of earlier machines come from the restored copy."""
        hub_dir = self.run_dir / "hub"
        hub_dir.mkdir(exist_ok=True)
        prev = hub_dir / "run_manifest.json"
        sessions = []
        if prev.is_file():
            try:
                pm = json.loads(prev.read_text(encoding="utf-8"))
                sessions = [x for x in pm.get("sessions", []) if x.get("end_step", 0) <= start_step]
                for k, v in (pm.get("uploaded_files") or {}).items():       # hub-confirmed uploads of earlier sessions (the checkpoint state can lag behind them)
                    self.uploaded_ok.setdefault(k, v)
            except Exception:  # noqa: BLE001
                sessions = []
        fp = fingerprint()
        sessions.append({"start_step": start_step, "end_step": self.step, "stop_reason": status, "steady_tokens_per_s": summary.get("steady_tokens_per_s"),
                         "wall_clock_s": summary.get("wall_clock_s"), "gpu_hours": summary.get("gpu_hours"), "world": self.world, "exec_mode": (self.exec_info or {}).get("mode"), "micro_batch_seqs": self.cfg.micro_batch_seqs,
                         "gpus": [g["name"] for g in fp.get("gpus", [])], "mfu_vs_t4_fp16_peak": summary.get("mfu_vs_t4_fp16_peak"),
                         "peak_mem_gb": summary.get("peak_mem_gb")})
        man = {"run": (self.cfg.upload_prefix or "").strip("/").split("/")[-1], "prefix": self.cfg.upload_prefix, "status": "complete" if status == "complete" else status,
               "final_step": self.step, "total_steps": self.total_steps, "tokens_seen": self.tokens_seen, "total_tokens": self.cfg.total_tokens,
               "seed": self.cfg.seed, "peak_lr": self.cfg.peak_lr, "exec_mode": (self.exec_info or {}).get("mode"), "exec": self.exec_info, "model": self.mcfg.name, "model_config_hash": self.mcfg.hash(), "train_config_hash": self.cfg.hash(),
               "meta": {**self.run_meta, "uv_lock_sha256": lock_sha256(), "git": git_info(), "gpu_type": sorted({g["name"] for g in fp.get("gpus", [])}),
                        "precision_policy": "fp16 autocast + GradScaler, fp32 master weights and AdamW moments" if self.use_fp16 else "fp32 (no autocast)",
                        "fingerprint": fp, "data": self._data_info()},
               "sessions": sessions,
               "milestones": [dict(m, uploaded=f"{self.cfg.upload_prefix}{m['file']}" in self.uploaded_ok) for m in self.milestones_done],
               "uploaded_files": dict(sorted(self.uploaded_ok.items()))}
        dump(hub_dir / "run_manifest.json", man)
        self.uploader.submit(None, [hub_dir / "run_manifest.json"], "")

    def _bcast_obj(self, obj):
        if self.world == 1:
            return obj
        out = [obj]
        dist.broadcast_object_list(out, 0)
        return out[0]

    # ---- summary and manifest -----------------------------------------------------------------------------------------------
    def _summary(self, wall_s: float, steady_tok: int, steady_s: float, ckpt_s: float, start_step: int, reason: str) -> dict:
        tps = steady_tok / steady_s if steady_s > 0 else None
        exp = self.cfg.expected_tokens_per_s or RFC_EXPECTED_TOKENS_PER_S.get(self.mcfg.name)
        f = flops_per_token(self.mcfg, self.cfg.seq_len)
        s = {"status": reason, "model": self.mcfg.name, "steps_this_session": self.step - start_step, "final_step": self.step,
             "tokens_seen": self.tokens_seen, "world": self.world, "device": str(self.ctx.device),
             "steady_tokens_per_s": tps, "tokens_per_s_per_gpu": (tps / self.world) if tps else None,
             "steady_state_excludes": f"first {self.cfg.throughput_warmup_steps} steps of this session and all checkpoint/eval time",
             "checkpoint_seconds": round(ckpt_s, 2),
             "peak_mem_gb": (torch.cuda.max_memory_allocated() / 2**30) if self.cuda else None,
             "peak_mem_reserved_gb": (torch.cuda.max_memory_reserved() / 2**30) if self.cuda else None,
             "wall_clock_s": round(wall_s, 1), "gpu_hours": round(wall_s * self.world / 3600, 4) if self.cuda else 0.0,
             "session_hours": round(wall_s / 3600, 4),
             "mfu_vs_t4_fp16_peak": (tps * f / (self.world * T4_FP16_PEAK)) if (tps and self.cuda) else None,
             "expected_tokens_per_s_rfc0003_7_1": exp,
             "ratio_to_expected": (tps / exp) if (tps and exp) else None,
             "ratio_note": ("RFC figure is for 2xT4 (world 2) at 30% MFU; the ratio is only comparable on that hardware"
                            if exp else "no RFC-0003 section 7.1 figure exists for this config"),
             "skipped_steps": self.skipped, "stability_events": dict(self.monitor.n_events), "spike_count": self.monitor.spike_count,
             "unrecovered_spike": self.monitor.spike_step is not None}
        return s

    def _skip_info(self) -> dict | None:
        s = getattr(self.loader, "skip", None)
        return None if not s else {"sha256": s["sha256"], "entries_total": s["n"], "entries_active": s["n_active"], "entries_inactive": s["n_inactive"],
                                   "inactive_shards": s["inactive_shards"], "subset": s["subset"]}

    def _data_info(self) -> dict:
        ld = self.loader
        info = {"excluded_strata": getattr(ld, "excluded_strata", []), "loader": type(ld).__name__, "shard_root": str(self.cfg.shard_root), "seq_len": self.cfg.seq_len,
                "loss_mask": hasattr(ld, "take_masked"), "recipe_hash": getattr(ld, "recipe_hash", None), "pool_ratio": getattr(ld, "ratio", None),
                "strata": list(getattr(ld, "strata", [])), "skip_list_sha256": getattr(ld, "skip_sha", None),
                "skipped_documents": (ld.skip["n_active"] if getattr(ld, "skip", None) else 0), "skip_list": self._skip_info(),
                "skipped_tokens_by_stratum": dict(getattr(ld, "skipped_tokens", {}))}
        if hasattr(ld, "data_order_fingerprint"):
            info["epoch_table"] = ld.epoch_table()
            info["data_order_fingerprint"] = ld.data_order_fingerprint()
        try:
            man = json.loads((Path(ld.root) / "manifest.json").read_text(encoding="utf-8"))
            info["manifest_provenance"] = man.get("provenance", {}).get("shard_set"), man.get("subset")
        except Exception:  # noqa: BLE001
            pass
        return info

    def _write_manifest(self, resumed: bool, summary: dict | None = None) -> None:
        p = self.run_dir / "run_manifest.json"
        m = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        m.setdefault("sessions", [])
        if summary is None:
            m.update({"seed": self.cfg.seed, "model_config": self.mcfg.to_dict(), "model_config_hash": self.mcfg.hash(),
                      "train_config": self.cfg.to_dict(), "train_config_hash": self.cfg.hash(), "git": git_info(), "fingerprint": fingerprint(), "exec": self.exec_info,
                      "seed_controls": "init, data order, dropout (rank-offset torch seed)", "total_steps": self.total_steps,
                      "effective_precision": "fp16 autocast + GradScaler" if self.use_fp16 else "fp32 (no autocast)",
                      "data": self._data_info()})
            m["sessions"].append({"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "resumed": resumed, "start_step": self.step})
        else:
            m["sessions"][-1]["summary"] = summary
        dump(p, m)

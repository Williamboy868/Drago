"""Training loop for the plain dense baseline: AdamW + WSD schedule, fp16 autocast + GradScaler (fp32 master weights), accumulation,
DDP (torchrun) or single device, exact resume, checkpoint cadence, stability detectors, JSONL logging, time/token guards, run summary.

Two-GPU scheme (Kaggle 2xT4): DistributedDataParallel, one process per GPU, launched with `torchrun` (or torch.distributed.run)
as a subprocess of the notebook, NCCL backend. See DESIGN.md for why not DataParallel / in-notebook spawn / two independent runs.
"""
from __future__ import annotations

import contextlib
import json
import os
import random
import signal
import time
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
from .runinfo import dump, fingerprint, git_info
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
        dist.init_process_group("nccl" if cuda else "gloo")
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
                 loader: ShardLoader | None = None, print_fn=print):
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
        self.dmodel = self.model
        if self.world > 1:
            self.dmodel = torch.nn.parallel.DistributedDataParallel(
                self.model, device_ids=[self.ctx.local_rank] if self.cuda else None, broadcast_buffers=False, gradient_as_bucket_view=True)
        self.opt = build_optimizer(self.model, cfg.peak_lr, cfg.betas, cfg.eps, cfg.weight_decay, fused=self.cuda)
        self.scaler = _scaler(self.use_fp16)
        self.monitor = StabilityMonitor(warmup_steps=max(1, round(cfg.warmup_frac * self.total_steps)))
        self.uploader = (BackgroundUploader(uploader_backend, cfg.upload_prefix, self.log)
                         if (self.ctx.main and uploader_backend is not None and cfg.upload_prefix) else None)
        self.ckpt = CheckpointManager(self.run_dir / "checkpoints", cfg.ckpt_keep, self.uploader, self.log) if self.ctx.main else None
        self.step = 0
        self.tokens_seen = 0
        self.skipped = 0
        self.next_milestone = 1
        self.elapsed_train_s = 0.0
        self._stop_signal = False
        self.status = "created"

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
                "next_milestone": self.next_milestone, "elapsed_train_s": self.elapsed_train_s,
                "model_cfg_hash": self.mcfg.hash(), "train_cfg_hash": self.cfg.hash(), "world": self.world}

    def _save(self, final: bool = False) -> None:
        ts = self._train_state()
        if self.ctx.main:
            self.ckpt.save(self.step, self.model.state_dict(), ts, {"tokens_seen": self.tokens_seen, "final": final})
        self.barrier()

    def resume(self) -> bool:
        """Load the newest valid checkpoint (every rank reads the same files). Refuses a changed config."""
        found = CheckpointManager(self.run_dir / "checkpoints", self.cfg.ckpt_keep, None, self.log).load_latest()
        if found is None:
            return False
        weights, ts, _ = found
        if ts["model_cfg_hash"] != self.mcfg.hash() or ts["train_cfg_hash"] != self.cfg.hash():
            raise ValueError("checkpoint was written under a different model/train config; refusing to resume (use a new run_dir)")
        self.model.load_state_dict(weights)
        self.opt.load_state_dict(ts["opt"])
        self.scaler.load_state_dict(ts["scaler"])
        self.step, self.tokens_seen, self.skipped = ts["step"], ts["tokens_seen"], ts["skipped"]
        self.next_milestone, self.elapsed_train_s = ts["next_milestone"], ts["elapsed_train_s"]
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
        batch = self.loader.take(cfg.global_batch_seqs)
        mine = batch[self.ctx.rank * self.accum * cfg.micro_batch_seqs:(self.ctx.rank + 1) * self.accum * cfg.micro_batch_seqs]
        ce_sum = torch.zeros((), device=dev)
        for j in range(self.accum):
            t = torch.from_numpy(mine[j * cfg.micro_batch_seqs:(j + 1) * cfg.micro_batch_seqs]).to(dev, non_blocking=True)
            x, y = t[:, :-1].contiguous(), t[:, 1:].contiguous()
            sync = contextlib.nullcontext() if (j == self.accum - 1 or self.world == 1) else self.dmodel.no_sync()
            with sync:
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=self.use_fp16):
                    loss, ce, _ = self.dmodel(x, y, loss_chunk=cfg.loss_chunk)
                self.scaler.scale(loss / self.accum).backward()
            ce_sum += ce.detach() / self.accum
        if self.world > 1:
            dist.all_reduce(ce_sum), ce_sum.div_(self.world)
        if self.use_fp16:
            self.scaler.unscale_(self.opt)
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        finite = bool(torch.isfinite(gn))
        if self.use_fp16:
            self.scaler.step(self.opt)
            self.scaler.update()
        elif finite:
            self.opt.step()
        self.opt.zero_grad(set_to_none=True)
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
        self._install_signals()
        resumed = self.resume()
        if self.ctx.main:
            self._write_manifest(resumed)
        self.print(f"[train] {self.mcfg.name}: {self.total_steps} steps, global batch {cfg.global_batch_tokens} tokens, world {self.world}, "
                   f"accum {self.accum}, precision {'fp16' if self.use_fp16 else 'fp32'}, start step {self.step}")
        last_save = time.time()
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
                if self.tokens_seen >= self.next_milestone * cfg.milestone_frac * cfg.total_tokens:
                    decision |= 4
            decision = self._bcast_flag(decision)
            if decision & 4:
                if self.ctx.main:
                    self.ckpt.save_milestone(self.step, self.model.state_dict(), {"tokens_seen": self.tokens_seen, "fraction": self.next_milestone * cfg.milestone_frac})
                self.next_milestone += 1
            if decision & 3:
                tc = time.time()
                self._save()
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
            ok = self.uploader.drain(cfg.stop_margin_s / 2)
            self.log({"event": "upload_drain", "finished": ok})
        self.status = stop_reason
        summary = self._summary(time.time() - t_start, steady_tok, steady_s, ckpt_s, start_step, stop_reason)
        if self.ctx.main:
            self.log({"event": "summary", **summary})
            self._write_manifest(resumed, summary)
            self.print("[train] summary " + json.dumps(summary, indent=1))
        self.barrier()
        return summary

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
             "skipped_steps": self.skipped, "stability_events": dict(self.monitor.n_events), "spike_count": self.monitor.spike_count}
        return s

    def _write_manifest(self, resumed: bool, summary: dict | None = None) -> None:
        p = self.run_dir / "run_manifest.json"
        m = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        m.setdefault("sessions", [])
        if summary is None:
            m.update({"seed": self.cfg.seed, "model_config": self.mcfg.to_dict(), "model_config_hash": self.mcfg.hash(),
                      "train_config": self.cfg.to_dict(), "train_config_hash": self.cfg.hash(), "git": git_info(), "fingerprint": fingerprint(),
                      "seed_controls": "init, data order, dropout (rank-offset torch seed)", "total_steps": self.total_steps,
                      "effective_precision": "fp16 autocast + GradScaler" if self.use_fp16 else "fp32 (no autocast)"})
            m["sessions"].append({"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "resumed": resumed, "start_step": self.step})
        else:
            m["sessions"][-1]["summary"] = summary
        dump(p, m)

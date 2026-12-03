#!/usr/bin/env python3
"""Free-tier compute budget calculator for the Drago program.

Training FLOPs per token ~= 6 * N_eff + 6 * L * ctx * d   (Kaplan-style: dense matmuls + attention)
  N_eff for a looped model = N * (shared_frac_outside + core_frac * mean_loops)
Accelerator hours = FLOPs / (peak_FLOPS * MFU) / 3600; calendar weeks = hours * (1 + overhead) / weekly quota.

All hardware numbers are ASSUMPTIONS until Stage 3 measures real throughput (RQ7). Re-run with
--mfu-tpu / --mfu-t4 / --quota-* once measured.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass
class Model:
    name: str
    params: float          # unique parameters
    layers: int            # unrolled layers per forward pass (for the attention term)
    d_model: int
    loops: float = 1.0     # mean training loops over the core
    core_frac: float = 0.0 # fraction of params in the looped core

    @property
    def n_eff(self) -> float:
        return self.params * ((1 - self.core_frac) + self.core_frac * self.loops)

    @property
    def eff_layers(self) -> float:
        return self.layers * ((1 - self.core_frac) + self.core_frac * self.loops)

    def flops_per_token(self, ctx: int) -> float:
        return 6 * self.n_eff + 6 * self.eff_layers * ctx * self.d_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=2048, help="pretraining context length")
    ap.add_argument("--tpu-peak", type=float, default=420e12, help="Kaggle TPU v3-8 bf16 peak FLOPS (assumed)")
    ap.add_argument("--t4x2-peak", type=float, default=130e12, help="2x T4 fp16 tensor peak FLOPS")
    ap.add_argument("--mfu-tpu", type=float, nargs=3, default=[0.30, 0.40, 0.50], help="low mid high")
    ap.add_argument("--mfu-t4", type=float, nargs=3, default=[0.20, 0.30, 0.35], help="low mid high")
    ap.add_argument("--quota-tpu", type=float, default=20.0, help="TPU hours/week (assumed)")
    ap.add_argument("--quota-gpu", type=float, default=30.0, help="GPU hours/week (assumed)")
    ap.add_argument("--overhead", type=float, default=0.15, help="restarts, checkpoint I/O, compile")
    a = ap.parse_args()

    models = [
        Model("270M dense", 270e6, 18, 1024),
        Model("270M looped (avg 2 loops, 60% core)", 270e6, 18, 1024, loops=2, core_frac=0.6),
        Model("500M dense", 500e6, 24, 1280),
        Model("500M looped (avg 2 loops, 60% core)", 500e6, 24, 1280, loops=2, core_frac=0.6),
        Model("500M looped (4 loops, 60% core)", 500e6, 24, 1280, loops=4, core_frac=0.6),
    ]
    token_budgets = [5e9, 10e9, 20e9]

    def hours(flops: float, peak: float, mfu: float) -> float:
        return flops / (peak * mfu) / 3600

    print(f"Assumptions: ctx={a.ctx}, TPU v3-8 peak {a.tpu_peak/1e12:.0f} TFLOPS @ MFU {a.mfu_tpu}, "
          f"2xT4 peak {a.t4x2_peak/1e12:.0f} TFLOPS @ MFU {a.mfu_t4}, quotas TPU {a.quota_tpu} h/wk, "
          f"GPU {a.quota_gpu} h/wk, overhead {a.overhead:.0%}\n")
    print("P1 PRETRAINING: hours shown as mid estimate (low-high range); weeks = calendar weeks of quota")
    hdr = f"{'model':38s} {'tokens':>6s} {'FLOPs':>9s} | {'TPU h':>15s} {'TPU wk':>6s} | {'2xT4 h':>17s} {'GPU wk':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for m in models:
        for D in token_budgets:
            F = m.flops_per_token(a.ctx) * D
            th = [hours(F, a.tpu_peak, u) for u in a.mfu_tpu]
            gh = [hours(F, a.t4x2_peak, u) for u in a.mfu_t4]
            tw = th[1] * (1 + a.overhead) / a.quota_tpu
            gw = gh[1] * (1 + a.overhead) / a.quota_gpu
            print(f"{m.name:38s} {D/1e9:>5.0f}B {F:9.2e} | {th[1]:5.0f} ({th[2]:4.0f}-{th[0]:4.0f}) {tw:6.1f} | "
                  f"{gh[1]:6.0f} ({gh[2]:4.0f}-{gh[0]:5.0f}) {gw:6.1f}")
        print()

    # Rest of the program (mid estimates), per model size, dense.
    print("OTHER STAGES (dense models, mid-MFU, TPU-equivalent hours)")
    proxy = 20 * Model("50M proxy", 50e6, 8, 512).flops_per_token(a.ctx) * 1e9  # 20 runs x 1B tokens
    print(f"  Stage 3-4 proxy sprints (20 runs x 50M x 1B tok): {proxy:.2e} FLOPs = "
          f"{hours(proxy, a.tpu_peak, a.mfu_tpu[1]):.0f} TPU h or {hours(proxy, a.t4x2_peak, a.mfu_t4[1]):.0f} GPU h")
    for m in (models[0], models[2]):
        p2 = 4 * m.flops_per_token(a.ctx) * 1e9          # SFT 1B tok + RL rollouts ~3x
        p3_sft = m.flops_per_token(a.ctx) * 0.5e9
        p3_long = m.flops_per_token(32768) * 1e9         # long-context extension at 32K
        tot = p2 + p3_sft + p3_long
        print(f"  {m.name}: P2 {hours(p2, a.tpu_peak, a.mfu_tpu[1]):.0f} h, P3 {hours(p3_sft + p3_long, a.tpu_peak, a.mfu_tpu[1]):.0f} h "
              f"(TPU) -> {hours(tot, a.tpu_peak, a.mfu_tpu[1]):.0f} TPU h / {hours(tot, a.t4x2_peak, a.mfu_t4[1]):.0f} GPU h")

    # Growth 270M -> 500M vs scratch (assumed growth speed-up 1.5x, unverified; RQ11)
    s = models[2].flops_per_token(a.ctx) * 10e9
    g = s / 1.5
    print(f"\nGROWTH 270M->500M at 10B tokens: scratch {hours(s, a.tpu_peak, a.mfu_tpu[1]):.0f} TPU h vs. grown "
          f"~{hours(g, a.tpu_peak, a.mfu_tpu[1]):.0f} TPU h (assumes 1.5x speed-up; unverified, RQ11)")


if __name__ == "__main__":
    main()

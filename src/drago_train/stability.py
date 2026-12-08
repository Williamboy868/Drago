"""Numerical-stability detectors that apply to a dense model (RFC-0003 7.3), logged as events. They never change training.

N1 non-finite steps: more than 1% of optimiser steps skipped in any 500-step window (after warmup).
N2 loss-scale collapse: the scale falls on 10 consecutive updates (after warmup).
N4 unrecovered spike: a step loss more than 0.5 nats above the running smoothed loss that is not back within the reference
   (mean of the last 20 losses <= reference + 0.1) after 500 steps. The reference is the smoothed loss just before the spike. Operational reading
   of "loss spike above 0.5 nats not recovered in 500 steps"; the statistician owns the final definition for K3.
Also counted for the logs (not RFC events): `spike_count` (any step above the smoothed loss by 0.5 nats).
N3 (loop state-norm alarm) is a looped-model detector: deferred to Stage 4. N5 (fp32 vs fp16 disagreement) is a two-run
check: compare the two final losses with `n5_precision_disagreement`.
"""
from __future__ import annotations

from collections import deque

SPIKE_NATS = 0.5
N1_WINDOW, N1_FRAC = 500, 0.01
N2_RUN = 10
N4_RECOVER_STEPS = 500
RECOVER_WINDOW = 20      # recovered = mean of the last 20 step losses is back within 0.1 nats of the pre-spike reference


class StabilityMonitor:
    def __init__(self, warmup_steps: int = 0, ema: float = 0.98):
        self.warm, self.ema_beta = warmup_steps, ema
        self.skips: deque[int] = deque(maxlen=N1_WINDOW)
        self.fall_run, self.last_scale = 0, None
        self.ema_loss: float | None = None
        self.recent: deque[float] = deque(maxlen=RECOVER_WINDOW)
        self.spike_ref: float | None = None
        self.spike_step: int | None = None
        self.spike_count = 0
        self.n_events = {"N1": 0, "N2": 0, "N4": 0}
        self._active = {"N1": False, "N2": False, "N4": False}

    def update(self, step: int, loss: float, skipped: bool, scale: float | None) -> list[dict]:
        """Feed one optimiser step. Returns the events that BEGIN at this step."""
        ev: list[dict] = []
        after = step >= self.warm
        self.skips.append(int(skipped))
        if scale is not None:
            if self.last_scale is not None and scale < self.last_scale:
                self.fall_run += 1
            elif self.last_scale is not None and scale >= self.last_scale:
                self.fall_run = 0
            self.last_scale = scale
        # loss tracking (skipped / non-finite steps carry no usable loss)
        if not skipped and loss == loss and abs(loss) != float("inf"):
            if self.ema_loss is not None and loss - self.ema_loss > SPIKE_NATS:
                self.spike_count += 1
                if self.spike_step is None:
                    self.spike_ref, self.spike_step = self.ema_loss, step
            self.ema_loss = loss if self.ema_loss is None else self.ema_beta * self.ema_loss + (1 - self.ema_beta) * loss
            self.recent.append(loss)
            if self.spike_step is not None and len(self.recent) == RECOVER_WINDOW and sum(self.recent) / RECOVER_WINDOW <= self.spike_ref + 0.1:
                self.spike_step = self.spike_ref = None
                self._active["N4"] = False
        if after:
            if len(self.skips) == N1_WINDOW and sum(self.skips) > N1_FRAC * N1_WINDOW:
                self._fire("N1", step, ev, skipped_in_window=int(sum(self.skips)))
            elif sum(self.skips) <= N1_FRAC * N1_WINDOW:
                self._active["N1"] = False
            if self.fall_run >= N2_RUN:
                self._fire("N2", step, ev, scale=scale)
            elif self.fall_run == 0:
                self._active["N2"] = False
            if self.spike_step is not None and step - self.spike_step >= N4_RECOVER_STEPS:
                self._fire("N4", step, ev, spike_step=self.spike_step, reference=self.spike_ref)
        return ev

    def _fire(self, name: str, step: int, out: list, **info) -> None:
        if not self._active[name]:
            self._active[name] = True
            self.n_events[name] += 1
            out.append({"event": name, "step": step, **info})

    def state_dict(self) -> dict:
        return {"skips": list(self.skips), "fall_run": self.fall_run, "last_scale": self.last_scale, "ema_loss": self.ema_loss, "recent": list(self.recent),
                "spike_ref": self.spike_ref, "spike_step": self.spike_step, "spike_count": self.spike_count,
                "n_events": dict(self.n_events), "active": dict(self._active)}

    def load_state_dict(self, s: dict) -> None:
        self.skips = deque(s["skips"], maxlen=N1_WINDOW)
        self.fall_run, self.last_scale, self.ema_loss = s["fall_run"], s["last_scale"], s["ema_loss"]
        self.recent = deque(s["recent"], maxlen=RECOVER_WINDOW)
        self.spike_ref, self.spike_step, self.spike_count = s["spike_ref"], s["spike_step"], s["spike_count"]
        self.n_events, self._active = dict(s["n_events"]), dict(s["active"])


def n5_precision_disagreement(loss_fp32: float, loss_fp16: float, tol: float = 0.02) -> dict:
    """N5 (S0-style check): final training losses of the same seed in fp32 and fp16 differ by more than `tol` nats per token."""
    d = abs(loss_fp32 - loss_fp16)
    return {"event": "N5", "difference": d, "tolerance": tol, "fired": d > tol}

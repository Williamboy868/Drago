"""Deterministic, exactly restorable loader over token shards (format: shards.py).

Order. Global sample counter n = 0,1,2,... (one sample = one sequence of L+1 tokens). The stratum of sample n is a pure function of
(seed, n) via block-wise uniform draws against the mixture weights. Inside a stratum the c-th draw is window perm(seed, stratum, c // W)[c % W]
(a fresh permutation per epoch, W = windows in the stratum), so every window is used once per epoch. The order depends on neither the
number of GPUs nor the accumulation setting: a step takes samples [n, n + global_batch_seqs), rank r takes its slice of those.
State = {n, per-stratum draw counts}: save_state/load_state restores the stream exactly (C2: shard, offset, per-source epoch counts).
"""
from __future__ import annotations

import bisect
from pathlib import Path

import numpy as np

from .shards import DTYPE, verify_manifest

BLOCK = 1 << 16


class ShardLoader:
    def __init__(self, root: str | Path, seq_len: int, seed: int, mixture: dict[str, float] | None = None, verify: bool = False):
        self.root, self.L, self.seed = Path(root), int(seq_len), int(seed)
        m = verify_manifest(root, check_hashes=verify)
        self.vocab_size = m["vocab_size"]
        by: dict[str, list[dict]] = {}
        for s in m["shards"]:
            if s["split"] != "train":
                continue                      # held-out splits are never read by the training loader
            by.setdefault(s["stratum"], []).append(s)
        if not by:
            raise ValueError("manifest has no split=train shards")
        self.strata = sorted(by)
        self._shards: dict[str, list[dict]] = by
        self._cum: dict[str, list[int]] = {}
        self._maps: dict[tuple[str, int], np.ndarray] = {}
        self.windows: dict[str, int] = {}
        for st in self.strata:
            cum, tot = [], 0
            for s in by[st]:
                tot += max(0, (s["n_tokens"] - 1) // self.L)
                cum.append(tot)
            self.windows[st], self._cum[st] = tot, cum
            if tot == 0:
                raise ValueError(f"stratum {st}: no complete window of {self.L + 1} tokens")
        w = mixture or {st: float(self.windows[st]) for st in self.strata}      # default: proportional to size
        missing = set(self.strata) - set(w)
        if missing:
            raise ValueError(f"mixture lacks strata {sorted(missing)}")
        tot_w = sum(w[s] for s in self.strata)
        self.weights = np.array([w[s] / tot_w for s in self.strata])
        self._edges = np.cumsum(self.weights)
        self.n = 0
        self.counts = {st: 0 for st in self.strata}
        self._u_block, self._u = -1, None
        self._perm_key, self._perm = {}, {}

    # ---- pure helpers -------------------------------------------------------------------------------------------------------
    def _uniform(self, n: int) -> float:
        b = n // BLOCK
        if b != self._u_block:
            self._u = np.random.default_rng([self.seed, 0x5A17, b]).random(BLOCK)
            self._u_block = b
        return float(self._u[n % BLOCK])

    def _window_index(self, st: str, c: int) -> int:
        e, j = divmod(c, self.windows[st])
        if self._perm_key.get(st) != e:
            sid = hash_str(st) & 0xFFFFFFFF
            self._perm[st] = np.random.default_rng([self.seed, 0xE90C, sid, e]).permutation(self.windows[st])
            self._perm_key[st] = e
        return int(self._perm[st][j])

    def _read(self, st: str, w: int) -> np.ndarray:
        k = bisect.bisect_right(self._cum[st], w)
        base = self._cum[st][k - 1] if k else 0
        key = (st, k)
        if key not in self._maps:
            s = self._shards[st][k]
            self._maps[key] = np.memmap(self.root / s["file"], dtype=DTYPE, mode="r")
        off = (w - base) * self.L
        return np.asarray(self._maps[key][off:off + self.L + 1], dtype=np.int64)

    # ---- API ----------------------------------------------------------------------------------------------------------------
    def take(self, count: int) -> np.ndarray:
        """Next `count` samples of the global stream as int64 (count, L+1). Advances the state."""
        out = np.empty((count, self.L + 1), dtype=np.int64)
        for i in range(count):
            si = min(int(np.searchsorted(self._edges, self._uniform(self.n), side="right")), len(self.strata) - 1)
            st = self.strata[si]
            out[i] = self._read(st, self._window_index(st, self.counts[st]))
            self.counts[st] += 1
            self.n += 1
        return out

    def close(self) -> None:
        """Release the memory maps (needed on Windows before the shard files can be deleted)."""
        for m in self._maps.values():
            try:
                m._mmap.close()
            except Exception:  # noqa: BLE001
                pass
        self._maps.clear()

    def epochs(self) -> dict[str, float]:
        return {st: self.counts[st] / self.windows[st] for st in self.strata}

    def state_dict(self) -> dict:
        return {"n": self.n, "counts": dict(self.counts), "seq_len": self.L, "seed": self.seed, "strata": list(self.strata)}

    def load_state_dict(self, s: dict) -> None:
        if s["seq_len"] != self.L or s["seed"] != self.seed or s["strata"] != self.strata:
            raise ValueError("loader state does not match this loader (seq_len, seed or strata differ)")
        self.n, self.counts = int(s["n"]), {k: int(v) for k, v in s["counts"].items()}


def hash_str(s: str) -> int:
    """Stable (process-independent) string hash; Python's hash() is salted per process."""
    import hashlib
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little")

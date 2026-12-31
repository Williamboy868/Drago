"""RFC-0005 4.8: segments, the shifted loss mask, per-epoch shuffle, first-fit packing and the block-diagonal document mask.

A segment is one whole conversation or one P1 replay piece. `mask` is the template's aligned mask (True where ids[i] is a target); the
model predicts ids[i] from position i-1, so inside a segment x = ids, y[i] = ids[i+1], m[i] = mask[i+1] and the last position has no
target. Nothing crosses a segment boundary: not the targets, not the attention, not the RoPE positions."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

from drago_data.tok.specials import N_RESERVED

from . import template as T
from .assemble import to_messages
from .data.common import stable_hash

SEQ_LEN = 2048
MAX_OPEN = 512                      # first-fit looks at the newest 512 open windows (bounds how far an item can move in the schedule)


@dataclass
class Segment:
    ids: np.ndarray                 # int32
    mask: np.ndarray                # bool, aligned with ids
    stratum: str
    item_id: str
    lang: str = "en"


def conversation_segment(rec: dict, tk) -> Segment:
    r = T.render(to_messages(rec), tk)
    return Segment(np.asarray(r.ids, np.int32), np.asarray(r.loss_mask, bool), rec.get("stratum", "dev"), rec["id"], rec.get("lang", "en"))


def replay_segments(ids: np.ndarray, tagged: bool, doc_id: str, akan: bool, max_len: int = SEQ_LEN) -> list[Segment]:
    """Pretraining layout cut into pieces: full loss, except the register tag (masked in pretraining too)."""
    mask = np.ones(len(ids), bool)
    mask[0] = False
    if tagged:
        mask[1] = False
    return [Segment(ids[a:a + max_len].astype(np.int32), mask[a:a + max_len], "p1", f"{doc_id}#{k}", "akan" if akan else "en")
            for k, a in enumerate(range(0, len(ids), max_len))]


def load_replay(npz, epoch: int, max_len: int = SEQ_LEN) -> list[Segment]:
    lens, start = npz["lens"], np.cumsum(npz["lens"]) - npz["lens"]
    tokens, tagged, akan, ep = npz["tokens"], npz["tagged"], npz["akan"], npz["epoch"]
    out = []
    for i in np.flatnonzero(ep == epoch):
        out += replay_segments(tokens[start[i]:start[i] + lens[i]], bool(tagged[i]), f"p1-{i}", bool(akan[i]), max_len)
    return out


def epoch_order(segs: list[Segment], seed: int, epoch: int, by: str = "items") -> list[int]:
    """A fresh seeded permutation with the strata interleaved uniformly: each stratum is shuffled and spread evenly over the epoch,
    by item count ("items") or, with "tokens", by cumulative tokens (same permutation and offsets; only the positions differ)."""
    if by not in ("items", "tokens"):
        raise ValueError(f"interleave must be 'items' or 'tokens', not {by!r}")
    strata: dict[str, list[int]] = {}
    for i, s in enumerate(segs):
        strata.setdefault(s.stratum, []).append(i)
    rng = np.random.default_rng([seed, epoch, 0x51])
    keys = []
    for name in sorted(strata):
        idx = strata[name]
        perm = rng.permutation(len(idx))
        offset = rng.random()
        if by == "items":
            at = [(j + offset) / len(idx) for j in range(len(idx))]
        else:
            n = np.array([len(segs[idx[p]].ids) for p in perm], np.float64)
            at = ((np.cumsum(n) - n + offset * n) / n.sum()).tolist()
        keys += [(at[j], int(rng.integers(1 << 62)), idx[p]) for j, p in enumerate(perm)]
    return [i for _, _, i in sorted(keys)]


def pack(order: list[int], segs: list[Segment], max_len: int = SEQ_LEN, max_open: int = MAX_OPEN) -> list[list[int]]:
    """Greedy first-fit of whole segments, in the given order."""
    windows: list[list[int]] = []
    open_: list[list] = []                       # [free, window index]
    for i in order:
        n = len(segs[i].ids)
        if n > max_len:
            raise ValueError(f"{segs[i].item_id}: {n} tokens do not fit a window (conversations are never split)")
        slot = next((o for o in open_ if o[0] >= n), None)
        if slot is None:
            windows.append([])
            slot = [max_len, len(windows) - 1]
            open_.append(slot)
            if len(open_) > max_open:
                open_.pop(0)
        windows[slot[1]].append(i)
        slot[0] -= n
        if slot[0] == 0:
            open_.remove(slot)
    return windows


def fill_ratio(windows: list[list[int]], segs: list[Segment], max_len: int = SEQ_LEN) -> float:
    """Share of the packed windows' positions that hold tokens (reported per epoch)."""
    return sum(len(segs[i].ids) for w in windows for i in w) / (max(1, len(windows)) * max_len)


def window_arrays(window: list[int], segs: list[Segment], max_len: int = SEQ_LEN):
    """(x, y, m, pos, seg) int64/bool arrays of length max_len. Padding has seg -1, no target, and sees only itself."""
    x, y = np.zeros(max_len, np.int64), np.zeros(max_len, np.int64)
    m, pos, seg = np.zeros(max_len, bool), np.zeros(max_len, np.int64), np.full(max_len, -1, np.int64)
    a = 0
    for k, i in enumerate(window):
        s = segs[i]
        n = len(s.ids)
        x[a:a + n] = s.ids
        y[a:a + n - 1] = s.ids[1:]
        m[a:a + n - 1] = s.mask[1:]
        pos[a:a + n] = np.arange(n)
        seg[a:a + n] = k
        a += n
    return x, y, m, pos, seg


def block_mask(seg: torch.Tensor) -> torch.Tensor:
    """(B,T) segment ids -> additive (B,1,T,T): causal inside a segment, nothing across segments."""
    T_ = seg.shape[1]
    causal = torch.ones(T_, T_, dtype=torch.bool, device=seg.device).tril()
    allow = causal & (seg[:, :, None] == seg[:, None, :]) & (seg[:, :, None] >= 0)
    allow |= torch.eye(T_, dtype=torch.bool, device=seg.device)
    out = torch.zeros(allow.shape, dtype=torch.float32, device=seg.device)
    return out.masked_fill_(~allow, torch.finfo(torch.float16).min)[:, None]


def batch(windows: list[list[int]], segs: list[Segment], device, max_len: int = SEQ_LEN):
    """(x, y, loss_mask, positions, attention mask) tensors for a list of windows."""
    arr = [np.stack(a) for a in zip(*(window_arrays(w, segs, max_len) for w in windows))]
    x, y, m, pos, seg = (torch.from_numpy(a).to(device) for a in arr)
    return x, y, m, pos, block_mask(seg)


# ------------------------------------------------------------------------------------------------------------- the schedule
def quarter_check(windows: list[list[int]], segs: list[Segment], step_windows: int, tolerance: float = 0.10) -> tuple[bool, dict]:
    """RFC 4.8: in each quarter of the schedule (by steps) every stratum's token share is within +-10% (relative) of its overall share.
    `windows` is the whole schedule in order (all epochs)."""
    overall: Counter = Counter()
    n_steps = -(-len(windows) // step_windows)
    quarters = [Counter() for _ in range(4)]
    for w, win in enumerate(windows):
        q = min(3, 4 * (w // step_windows) // n_steps)
        for i in win:
            n = len(segs[i].ids)
            overall[segs[i].stratum] += n
            quarters[q][segs[i].stratum] += n
    total = sum(overall.values())
    out, ok = {}, True
    for s, v in sorted(overall.items()):
        share = v / total
        rel = [quarters[q][s] / max(1, sum(quarters[q].values())) / share - 1 for q in range(4)]
        out[s] = {"share": round(share, 4), "relative_deviation_by_quarter": [round(x, 4) for x in rel]}
        ok = ok and all(abs(x) <= tolerance for x in rel)
    return ok, out


def view_counts(windows: list[list[int]], segs: list[Segment]) -> Counter:
    return Counter(segs[i].item_id for w in windows for i in w)


def role_target_check(segs: list[Segment], n: int = 100, seed: int = 1301) -> dict:
    """P3: on sampled conversations, find the assistant spans from the ids alone and compare them with the loss mask."""
    conv = [s for s in segs if s.stratum != "p1"]
    conv = sorted(conv, key=lambda s: stable_hash("p3", seed, s.item_id))[:n]
    role = {T.SYSTEM: "system", T.USER: "user", T.ASSISTANT: "assistant", T.TOOL_RESULT: "tool"}
    tokens: Counter = Counter()
    targets: Counter = Counter()
    wrong = 0
    for s in conv:
        cur, inside = "bos", False
        for i, t in enumerate(s.ids.tolist()):
            if t < N_RESERVED and t in role:
                cur, inside = role[t], False
            expect = cur == "assistant" and inside
            if t == T.ASSISTANT:
                inside = True
            elif t == T.END_TURN:
                inside = False
            tokens[cur] += 1
            targets[cur] += bool(s.mask[i])
            wrong += bool(s.mask[i]) != expect
    return {"sampled": len(conv), "tokens_by_role": dict(tokens), "targets_by_role": dict(targets), "mismatched_positions": wrong,
            "ok": wrong == 0 and all(targets[r] == 0 for r in tokens if r != "assistant")}

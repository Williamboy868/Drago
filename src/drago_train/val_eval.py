"""E1 held-out VALIDATION loss for the training loop (spec state/handoff/heldout_loss_spec.md sections 3 and 4): EN, block T, block F, VAL SPLIT ONLY.

The test split is never opened by anything here: `heldout.forbid_split("test")` is set when this module builds an evaluator, `load_heldout` is asked for
`splits=("val",)` only (no test file, sidecar or token is read), and `ValEvaluator` has no way to name another split. The full dev-suite scoring is the
statistician's scorer; this is the cheap curve logged during training.

  EN      = 0.8 L(c_fineweb_edu_s3) + 0.2 L(c_fineweb_edu_s2)             (each L: nats / UTF-8 bytes, pooled over the source's val documents)
  T, F    = L(block): eligible = source in kd6 sources, gold, non-religious, not bilingual_reference; F = source-assigned variety fante, T = all other
  A       = (2/3) T + (1/3) F ;  E1 = 0.5 EN + 0.5 A
Optional `exclude_sites` (statistician 2026-12-19, LR138): a JSON list of val documents (locator `<file>@<offset>`, block T or F) that come from religious sites. They stay in T and F (the full numbers are
always reported) and are LEFT OUT of T_clean / F_clean; E1_tclean = 0.5 EN + 0.5 T_clean. The director has yet to confirm which metric decides LR138 (config lr138.metric).
Documents are scored untagged in windows of `window` tokens with stride window/2 (evalhook). Documents are sharded across ranks by index; the sums are
all-reduced, so every rank returns the same numbers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist

from . import heldout as ho
from .evalhook import heldout_nats_per_byte

ELIGIBLE_SOURCES = ("fineweb2_twi", "fineweb2_fat", "ia_akan", "moe_curriculum")
GROUPS = ("en_s3", "en_s2", "T", "F")


def block_of(d: ho.HDoc) -> str | None:
    if d.source == "c_fineweb_edu_s3":
        return "en_s3"
    if d.source == "c_fineweb_edu_s2":
        return "en_s2"
    if d.source in ELIGIBLE_SOURCES and d.tier == "gold" and d.domain == "non_religious" and d.register != "bilingual_reference":
        return "F" if d.variety == "fante" else "T"
    return None


class ValEvaluator:
    def __init__(self, root: str | Path, window: int = 2048, batch_size: int = 8, neardup="pinned", log=lambda s: None, exclude_sites: str | Path | None = None,
                 exclude_sites_sha256: str | None = None):
        ho.forbid_split("test")
        self.window, self.batch_size = int(window), int(batch_size)
        hs = ho.load_heldout(root, log=log, neardup=neardup, splits=("val",))
        self.groups: dict[str, list[tuple[list[int], int]]] = {g: [] for g in GROUPS + (("T_clean", "F_clean") if exclude_sites else ())}
        self.exclude = self._load_exclude(root, exclude_sites, exclude_sites_sha256) if exclude_sites else None
        found = {"T": 0, "F": 0}
        for d, t in zip(hs.docs, hs.tokens):
            assert d.split == "val"
            g = block_of(d)
            if g:
                if self.exclude is not None and g in ("T", "F"):
                    if (d.file, d.offset) in self.exclude["val"]:
                        found[g] += 1                          # religious-site document: stays in T / F, is not in T_clean / F_clean
                    else:
                        self.groups[g + "_clean"].append((t.tolist(), d.bytes))
                self.groups[g].append((t.tolist(), d.bytes))
        if self.exclude is not None:
            want = self.exclude["val_blocks"]
            if found != want:
                raise ValueError(f"religious-site list: {found} val documents found in blocks T / F, the list names {want} (another held-out set or a near-duplicate drop changed the val documents): refusing")
        empty = [g for g, v in self.groups.items() if not v]
        if empty:
            raise ValueError(f"no validation documents for {empty}: the E1 curve cannot be computed")
        self.summary = {g: {"docs": len(v), "bytes": sum(b for _, b in v), "tokens": sum(len(t) for t, _ in v)} for g, v in self.groups.items()}
        self.heldout_summary = hs.summary

    @staticmethod
    def _load_exclude(root, path, sha) -> dict:
        raw = Path(path).read_bytes()
        if sha and hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("religious-site list sha256 differs from the expected one: refusing")
        d = json.loads(raw.decode("utf-8"))
        msha = hashlib.sha256((Path(root) / "manifest.json").read_bytes()).hexdigest()
        if d.get("heldout_manifest_sha256") != msha:
            raise ValueError(f"religious-site list is for held-out manifest {d.get('heldout_manifest_sha256')}, this is {msha}: refusing")
        val = {tuple(x["locator"].rpartition("@")[::2]) for x in d["docs"] if x["locator"].startswith("val/")}
        blocks = {"T": sum(1 for x in d["docs"] if x["locator"].startswith("val/") and x["block"] == "T"), "F": sum(1 for x in d["docs"] if x["locator"].startswith("val/") and x["block"] == "F")}
        return {"val": {(f, int(o)) for f, o in val}, "val_blocks": blocks, "sha256": hashlib.sha256(raw).hexdigest()}

    def __call__(self, model, device, rank: int = 0, world: int = 1, autocast_dtype=None) -> dict:
        vec = []
        names = [g for g in self.groups]
        for g in names:
            mine = self.groups[g][rank::world]
            r = heldout_nats_per_byte(model, mine, self.window, device, self.batch_size, autocast_dtype) if mine else {"nats": 0.0, "bytes": 0, "n_tokens_scored": 0}
            vec += [r["nats"], float(r["bytes"]), float(r["n_tokens_scored"])]
        t = torch.tensor(vec, dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(t)
        v = t.tolist()
        out: dict = {}
        for i, g in enumerate(names):
            out[g] = v[3 * i] / max(1.0, v[3 * i + 1])
            out[f"{g}_tokens_scored"] = int(v[3 * i + 2])
        out["EN"] = 0.8 * out["en_s3"] + 0.2 * out["en_s2"]
        out["A"] = (2.0 / 3.0) * out["T"] + (1.0 / 3.0) * out["F"]
        out["E1"] = 0.5 * out["EN"] + 0.5 * out["A"]
        if "T_clean" in out:
            out["E1_tclean"] = 0.5 * out["EN"] + 0.5 * out["T_clean"]
        return out

"""Data recipe planner: recipe config (configs/train/recipes/*.yaml) + stratum sizes + run size -> per-phase sampling weights.

Pure arithmetic, no I/O except `load_recipe`. The recipe loader (recipe_loader.py) and the shard report (availability at 0.4B / 1.13B / 3.0B / 4.0B)
both call `plan_run`, so they cannot disagree. Rules implemented (RFC-0002 section 0 is authoritative; row numbers are section 2.2):

- Akan gold: every stratum is up-sampled to `epoch_cap` epochs of its (proxy-subsampled) pool, never beyond (row 11; UniMax water-filling when a
  fixed `share` is requested instead). Religious strata: epoch cap `religious_epoch_cap`, and religious <= `religious_cap` of Akan seen (row 12).
- Mixed-register cap (row 26): (akan_mixed + gold en_dominant) <= 25% of (Akan seen - bilingual_reference) over the run; <= 10% in the decay phase.
- Decay phase (rows 4, 28): gold Akan only (silver is stable-only); bilingual_reference <= 10% of decay Akan; mixed <= 10%. Excess moves to the
  stable phase and is replaced in the decay by akan_pure strata first, then akan_light_mix (per-stratum totals unchanged).
- Decay-placement family: `akan.decay_placement: {source: fraction of the epochs in the decay}` for akan_pure / akan_light_mix strata only.
- Silver (RFC-0002 0.4): dose = min(epoch_cap x silver pool, `run_share_ceiling` x run tokens), stable phase only, akan_pure first at up to
  epoch_cap epochs, the rest at one common epoch count over akan_light_mix and akan_mixed (<= epoch_cap), then the row-26 cap lowers silver mixed first.
- Proxy fidelity (row 19): the unique Akan pool is subsampled by `pool_ratio` (default run tokens / 3.0e9); held-out sets are never touched here.
- English / maths are the residual and fixed shares of each phase; inside them the split by source and the stratum choice follow the recipe.
Every number a rule needs is a recipe value; values the RFC does not give are marked `UNSPECIFIED IN RFC-0002` in the recipe file.
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

MIXED_REGISTERS = ("akan_mixed", "en_dominant")


def load_recipe(path: str | Path) -> dict[str, Any]:
    r = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for k in ("name", "phases", "akan", "tags"):
        if k not in r:
            raise ValueError(f"{path}: recipe lacks `{k}`")
    ends = [float(p["end"]) for p in r["phases"]]
    if ends != sorted(ends) or abs(ends[-1] - 1.0) > 1e-9:
        raise ValueError(f"{path}: phase `end` values must increase and finish at 1.0")
    return r


def strata_table(manifest: dict) -> dict[str, dict]:
    """label -> attrs + {"tokens", "docs"} (split=train shards only)."""
    out: dict[str, dict] = {}
    for st, a in (manifest.get("strata") or {}).items():
        out[st] = dict(a, tokens=0, docs=0)
    for s in manifest["shards"]:
        if s["split"] == "train" and s["stratum"] in out:
            out[s["stratum"]]["tokens"] += int(s["n_tokens"])
            out[s["stratum"]]["docs"] += int(s.get("n_docs", 0))
    return out


@dataclass
class RunPlan:
    recipe: str
    total_tokens: int
    ratio: float
    phases: list = field(default_factory=list)       # {"name", "start", "end", "tokens", "weights": {stratum: w}}
    seen: dict = field(default_factory=dict)         # stratum -> tokens seen over the run
    pool: dict = field(default_factory=dict)         # stratum -> unique tokens available to this run (after the Akan proxy subsample)
    epochs: dict = field(default_factory=dict)       # stratum -> epochs over that pool
    akan_share: dict = field(default_factory=dict)   # phase -> Akan share of the phase (gold + silver)
    warnings: list = field(default_factory=list)
    over_cap: list = field(default_factory=list)     # strata the recipe would have to repeat more than their cap

    def summary(self) -> dict:
        return {"recipe": self.recipe, "total_tokens": self.total_tokens, "pool_ratio": round(self.ratio, 4),
                "akan_share": {k: round(v, 5) for k, v in self.akan_share.items()}, "over_cap": self.over_cap, "warnings": self.warnings}


def _waterfill(caps: dict[str, float], budget: float) -> dict[str, float]:
    """UniMax: equal allocation per stratum, a stratum never above its cap, unused budget redistributed."""
    out = {k: 0.0 for k in caps}
    left, open_ = float(budget), {k for k, c in caps.items() if c > 0}
    while open_ and left > 1e-9:
        share = left / len(open_)
        done = {k for k in open_ if caps[k] - out[k] <= share + 1e-12}
        if not done:
            for k in open_:
                out[k] += share
            break
        for k in done:
            left -= caps[k] - out[k]
            out[k] = caps[k]
        open_ -= done
    return out


def _is_mixed(a: dict) -> bool:
    return a["register"] in MIXED_REGISTERS


def plan_run(recipe: dict, strata: dict[str, dict], total_tokens: int, ratio: float | None = None) -> RunPlan:
    A, S = recipe["akan"], recipe.get("silver", {}) or {}
    total = float(total_tokens)
    if ratio is None:
        ratio = A.get("pool_ratio", "auto")
        ratio = min(1.0, total / float(A.get("pool_ratio_reference_tokens", 3.0e9))) if ratio in (None, "auto") else float(ratio)
    plan = RunPlan(recipe["name"], int(total_tokens), float(ratio))
    ph = recipe["phases"]
    names = [p["name"] for p in ph]
    starts = [0.0] + [float(p["end"]) for p in ph[:-1]]
    frac = [float(p["end"]) - s for p, s in zip(ph, starts)]
    ptok = [f * total for f in frac]
    last = len(ph) - 1

    akan = {k: v for k, v in strata.items() if v["group"] == "akan"}
    gold = {k: v for k, v in akan.items() if v["tier"] == "gold"}
    silver = {k: v for k, v in akan.items() if v["tier"] == "silver"} if S.get("enabled") else {}
    pool = {k: v["tokens"] * ratio for k, v in akan.items()}
    for k, v in strata.items():
        if v["group"] != "akan":
            pool[k] = float(v["tokens"])
    plan.pool = pool
    cap_e = float(A["epoch_cap"])
    rel_e = min(cap_e, float(A.get("religious_epoch_cap", cap_e)))
    ecap = {k: (rel_e if v["domain"] == "religious" else cap_e) for k, v in gold.items()}
    for k, v in gold.items():                    # s1a epoch classes (main run only: recipes without `akan.s1a_classes` are untouched): a stratum carries `s1a_class` set by the loader
        c = v.get("s1a_class")
        if c:
            ecap[k] = min(ecap[k], float(A["s1a_classes"][c]["epoch_cap"]))
        sc = (A.get("s1a_source_epoch_cap") or {}).get(v.get("source"))        # per-source cap below the class cap (statistician: Twi Wikipedia 14)
        if c and sc is not None:
            ecap[k] = min(ecap[k], float(sc))

    # ---- step 1: run-wide tokens seen per gold stratum
    if A.get("mode", "caps") == "caps":
        seen = {k: ecap[k] * pool[k] for k in gold}
    else:
        seen = _waterfill({k: ecap[k] * pool[k] for k in gold}, float(A["share"]) * total)
    rc = float(A.get("religious_cap", 1.0))

    def religious_trim() -> bool:
        rel = sum(v for k, v in seen.items() if gold[k]["domain"] == "religious")
        non = sum(v for k, v in seen.items() if gold[k]["domain"] != "religious") + sum(seen_s.values())
        if rel > rc / (1 - rc) * non + 1e-6:
            f = (rc / (1 - rc) * non) / rel if rel else 1.0
            for k in seen:
                if gold[k]["domain"] == "religious":
                    seen[k] *= f
            return True
        return False

    def mixed_trim(seen_g: dict, seen_s: dict, cap: float) -> None:
        """Lower silver mixed first, then gold mixed, until mixed <= cap of (Akan seen - bilingual)."""
        for tier_seen, tier in ((seen_s, silver), (seen_g, gold)):
            allv = {**{k: v for k, v in seen_g.items()}, **{k: v for k, v in seen_s.items()}}
            allt = {**gold, **silver}
            mixed = sum(v for k, v in allv.items() if _is_mixed(allt[k]))
            rest = sum(v for k, v in allv.items() if not _is_mixed(allt[k]) and allt[k]["register"] != "bilingual_reference")
            if mixed <= cap / (1 - cap) * rest + 1e-9:
                return
            mt = sum(v for k, v in tier_seen.items() if _is_mixed(tier[k]))
            if mt <= 0:
                continue
            target = max(0.0, mt - (mixed - cap / (1 - cap) * rest))
            for k in tier_seen:
                if _is_mixed(tier[k]):
                    tier_seen[k] *= target / mt
    seen_s: dict[str, float] = {}
    if silver:
        sp = {k: pool[k] for k in silver}
        dose = min(float(S["epoch_cap"]) * sum(sp.values()), float(S["run_share_ceiling"]) * total)
        pure = {k: v for k, v in silver.items() if v["register"] == "akan_pure"}
        rest_k = {k: v for k, v in silver.items() if v["register"] != "akan_pure"}
        pure_seen = min(float(S["epoch_cap"]) * sum(sp[k] for k in pure), dose)
        for k in pure:
            seen_s[k] = pure_seen * sp[k] / max(sum(sp[j] for j in pure), 1e-9)
        rem = dose - pure_seen
        pool_rest = sum(sp[k] for k in rest_k)
        e = min(float(S["epoch_cap"]), rem / pool_rest) if pool_rest else 0.0
        for k in rest_k:
            seen_s[k] = e * sp[k]
        plan.warnings.append(f"silver dose {dose / 1e6:.1f}M tokens: pure first {pure_seen / 1e6:.1f}M, rest at {e:.2f} epochs")
    for _ in range(30):                      # the religious cap and the mixed cap share a denominator: iterate to a fixed point
        before = (sum(seen.values()), sum(seen_s.values()))
        religious_trim()
        mixed_trim(seen, seen_s, float(A["mixed_cap"]["stable"]))
        if abs(before[0] - sum(seen.values())) < 1e-3 and abs(before[1] - sum(seen_s.values())) < 1e-3:
            break

    # ---- phase allocation
    alloc: dict[str, list[float]] = {}
    place = A.get("decay_placement") or {}
    place_regs = tuple(A.get("decay_placement_registers", ["akan_pure", "akan_light_mix"]))
    for k, v in seen.items():
        a = gold[k]
        d = frac[last]
        if a["source"] in place and a["register"] in place_regs and len(ph) > 1:
            d = float(place[a["source"]])
            other = [frac[i] for i in range(last)]
            row = [(1 - d) * f / max(sum(other), 1e-9) for f in other] + [d]
        else:
            row = list(frac)
        alloc[k] = [v * x for x in row]
    sph = [n for n in (S.get("phases") or ["stable"]) if n in names]
    for k, v in seen_s.items():
        w = [frac[i] if names[i] in sph else 0.0 for i in range(len(ph))]
        alloc[k] = [v * x / max(sum(w), 1e-9) for x in w]
    if A.get("decay_rebalance", True) and len(ph) > 1:
        _decay_rebalance(alloc, gold, last, A, plan)
    for k, row in alloc.items():
        plan.seen[k] = sum(row)

    # ---- English and maths
    maths_split = recipe.get("maths_split", {})
    eng_split = recipe.get("english_split", {})
    gen = recipe.get("maths_generated_share", {}) or {}
    mult = recipe.get("english_stratum_multiplier", []) or []
    flt = recipe.get("english_phase_filter", []) or []
    en = {k: v for k, v in strata.items() if v["group"] != "akan"}
    clamp_src = list(recipe.get("english_clamp_sources") or [])
    clamp_e = float(recipe.get("english_clamp_epochs", recipe.get("english_max_epochs", 1.0)))
    en_used: dict[str, float] = {}
    for p in range(len(ph)):
        n = names[p]
        akan_p = sum(row[p] for row in alloc.values())
        maths_p = (float((recipe.get("maths_share") or {}).get(n, 0.0)) + (float(gen.get(n, 0.0)) if recipe.get("fold_generated_maths", True) else 0.0)) * ptok[p]
        eng_p = ptok[p] - akan_p - maths_p
        if eng_p < -1e-6:
            raise ValueError(f"recipe {recipe['name']}: phase {n} Akan + maths exceed the phase")
        plan.akan_share[n] = akan_p / ptok[p] if ptok[p] else 0.0
        for kind, amount, split in (("maths", maths_p, maths_split), ("english", eng_p, eng_split)):
            def comp(src: str) -> float | None:
                for pat, w in split.items():
                    if fnmatch.fnmatchcase(src, pat):
                        return float(w)
                return None
            members = {k: v for k, v in en.items() if comp(v["source"]) is not None}
            allowed = {}
            for k, v in members.items():
                ok = True
                for f in flt:
                    if n in f.get("phases", []) and fnmatch.fnmatchcase(v["source"], f["source"]) and f.get("require_flesch_50_80") and not v.get("flesch_50_80"):
                        ok = False
                if ok:
                    allowed[k] = v
            if amount > 0 and not allowed:
                raise ValueError(f"recipe {recipe['name']}: no {kind} strata available in phase {n}")
            by_src: dict[str, dict] = {}
            for k, v in allowed.items():
                by_src.setdefault(v["source"], {})[k] = v
            sw = {s: comp(s) for s in by_src}
            tw = sum(sw.values()) or 1.0
            for s, ks in by_src.items():
                m = {k: v["tokens"] * _mult(mult, v) for k, v in ks.items()}
                tm = sum(m.values()) or 1.0
                if kind == "english" and any(fnmatch.fnmatchcase(s, pat) for pat in clamp_src):
                    # statistician 2026-12-19 (R8): c_fineweb_edu strata are never planned above `english_clamp_epochs` of their pool; the excess goes to the other strata of the SAME source
                    part = amount * sw[s] / tw
                    room = {k: max(0.0, clamp_e * float(ks[k]["tokens"]) - en_used.get(k, 0.0)) for k in ks}
                    got = {k: 0.0 for k in ks}
                    left, live = part, set(ks)
                    while left > 1e-9 and live:
                        tl = sum(m[k] for k in live) or 1.0
                        over = [k for k in live if left * m[k] / tl > room[k] - got[k] + 1e-9]
                        if not over:
                            for k in live:
                                got[k] += left * m[k] / tl
                            left = 0.0
                            break
                        for k in over:
                            left -= room[k] - got[k]
                            got[k] = room[k]
                            live.discard(k)
                    if left > 1e-9:                                     # no headroom left in the source: spread the remainder pro rata (flagged in over_cap)
                        tl = sum(m.values()) or 1.0
                        for k in ks:
                            got[k] += left * m[k] / tl
                    for k in ks:
                        en_used[k] = en_used.get(k, 0.0) + got[k]
                        alloc.setdefault(k, [0.0] * len(ph))[p] += got[k]
                    continue
                for k in ks:
                    alloc.setdefault(k, [0.0] * len(ph))[p] += amount * sw[s] / tw * m[k] / tm
    for k in alloc:
        plan.seen[k] = sum(alloc[k])
    for p in range(len(ph)):
        plan.phases.append({"name": names[p], "start": int(round(starts[p] * total)), "end": int(round(float(ph[p]["end"]) * total)),
                            "tokens": ptok[p], "weights": {k: row[p] / ptok[p] for k, row in alloc.items() if row[p] > 0 and ptok[p]}})
    # ---- epochs and caps
    max_en = float(recipe.get("english_max_epochs", 1.0))
    for k, v in plan.seen.items():
        pl = pool.get(k, 0.0)
        plan.epochs[k] = v / pl if pl else float("inf") if v > 0 else 0.0
        a = strata[k]
        if a["group"] == "akan":
            cap = (float(S.get("epoch_cap", cap_e)) if a["tier"] == "silver" else ecap.get(k, cap_e))
        else:
            cap = max_en
        if v > 0 and plan.epochs[k] > cap + 1e-6:
            plan.over_cap.append({"stratum": k, "epochs_needed": round(plan.epochs[k], 3), "cap": cap, "pool_tokens": int(pl)})
    return plan


def _mult(rules: list, a: dict) -> float:
    m = 1.0
    for r in rules:
        if fnmatch.fnmatchcase(a["source"], r["source"]) and bool(a.get("gh")) == bool(r.get("gh", False)):
            m *= float(r["factor"])
    return m


def _decay_rebalance(alloc: dict, gold: dict, last: int, A: dict, plan: RunPlan) -> None:
    """Row 28: bilingual_reference <= bil_cap of decay Akan, mixed <= mixed_cap['decay'] of (decay Akan - bilingual). Excess moves to the
    earlier phases; the same number of tokens moves into the decay from akan_pure strata first, then akan_light_mix (totals unchanged)."""
    def dec(k): return alloc[k][last]
    def move(ks, amount, to_decay: bool) -> float:
        tot = sum((alloc[k][last] if not to_decay else sum(alloc[k][:last])) for k in ks)
        if tot <= 0 or amount <= 0:
            return 0.0
        amount = min(amount, tot)
        for k in ks:
            avail = alloc[k][last] if not to_decay else sum(alloc[k][:last])
            x = amount * avail / tot
            early_tot = sum(alloc[k][:last])
            if early_tot <= 0 and not to_decay:
                alloc[k][0] += x
            for i in range(last):
                share = alloc[k][i] / early_tot if early_tot > 0 else 0.0
                alloc[k][i] += x * share if not to_decay else -x * share
            alloc[k][last] += x if to_decay else -x
        return amount
    g = [k for k in gold if k in alloc]
    pure = [k for k in g if gold[k]["register"] == "akan_pure" and gold[k]["domain"] != "religious"]     # movers into the decay are never religious (row 12 holds in every phase)
    light = [k for k in g if gold[k]["register"] == "akan_light_mix" and gold[k]["domain"] != "religious"]
    bil = [k for k in g if gold[k]["register"] == "bilingual_reference"]
    mix = [k for k in g if _is_mixed(gold[k])]
    for kind, ks, cap in (("bilingual_reference", bil, float(A.get("bilingual_decay_cap", 1.0))), ("mixed", mix, None)):
        D = sum(dec(k) for k in g)
        if kind == "bilingual_reference":
            excess = sum(dec(k) for k in ks) - cap * D
        else:
            c = float(A["mixed_cap"]["decay"])
            bil_d = sum(dec(k) for k in bil)
            excess = sum(dec(k) for k in ks) - c * (D - bil_d)
        if excess > 1e-6:
            out = move(ks, excess, to_decay=False)
            back = move(pure, out, to_decay=True)
            back += move(light, out - back, to_decay=True)
            plan.warnings.append(f"decay {kind} excess {excess / 1e6:.2f}M moved to the stable phase; {back / 1e6:.2f}M pure/light moved in")

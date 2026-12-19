"""Real s1 train stratum counts (tests/fixtures/s1_train_strata_counts.json: tokens and docs per stratum, no text) and the planner view of them."""
import json
import math
from pathlib import Path

L = 2048
FIX = Path(__file__).parent / "fixtures" / "s1_train_strata_counts.json"
TAGGED_REGISTERS = ("akan_pure", "akan_mixed", "en_dominant")        # c1 tag map (en_dominant: gold only); the tagged fraction is 1 - dropout = 0.85


def counts() -> dict[str, dict]:
    return json.loads(FIX.read_text(encoding="utf-8"))["strata"]


def attrs_of(label: str) -> dict:
    p = label.split(".")
    return {"group": p[0], "source": p[1], "register": p[2], "variety": p[3], "tier": p[4], "domain": "religious" if p[5] == "rel" else "non_religious",
            "flesch_50_80": "fl" in p[6:], "gh": "gh" in p[6:]}


def planner_strata() -> dict[str, dict]:
    return {k: dict(attrs_of(k), tokens=v["n_tokens"], docs=v["n_docs"]) for k, v in counts().items()}


def realised_epochs(recipe: dict, total_tokens: int, ratio: float | None) -> list[dict]:
    """Per used stratum: windows in the manifest, windows the loader keeps (Akan: ceil(ratio x windows), at least 1), draws the plan asks for, and epochs over
    the kept windows. Tagged documents add one token each (about 85% of the eligible ones)."""
    from drago_train.recipe import plan_run
    st = planner_strata()
    plan = plan_run(recipe, st, total_tokens, ratio)
    used = sorted({k for p in plan.phases for k, w in p["weights"].items() if w > 0})
    out = []
    for k in used:
        a, v = st[k], st[k]
        tagged = round(0.85 * v["docs"]) if (a["register"] in TAGGED_REGISTERS and (a["register"] != "en_dominant" or a["tier"] == "gold")) else 0
        w = (v["tokens"] + tagged - 1) // L
        if w <= 0:
            out.append({"stratum": k, "tokens": v["tokens"], "windows": 0, "kept": 0, "draws": plan.seen.get(k, 0.0) / L, "epochs": None, "plan_epochs": plan.epochs.get(k)})
            continue
        kept = max(1, math.ceil(plan.ratio * w)) if a["group"] == "akan" and plan.ratio < 1.0 else w
        draws = plan.seen.get(k, 0.0) / L
        out.append({"stratum": k, "tokens": v["tokens"], "windows": w, "kept": kept, "draws": draws, "epochs": draws / kept, "plan_epochs": plan.epochs.get(k)})
    return out

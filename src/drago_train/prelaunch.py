"""Pre-launch checks R1-R12 of the 138M main run (statistician ruling MAINRUN_138M_RULING, item 5). Each check is PASS or FAIL with the numbers behind it; any FAIL stops the launch
unless the human names that check in an explicit override, which is recorded in the run manifest. Pure functions of (RecipeLoader, config inputs): no torch, no network.

Definitions where the ruling leaves room (flagged in the report to the orchestrator):
- R4 "recipe value" = the run-wide Akan share the recipe plan asks for BEFORE the weight of excluded strata is renormalised away; "realised" = after it.
- R3 token rule (replan 5.1) = min(cap, rule_hours x r / rule_divisor) billion tokens, r from the config.
- R5 / R9 shares use the realised sampling probabilities of each phase.
- R12 reads the gate record from a file (JSON or YAML; the key `stage_3_contamination_clear` anywhere in it, value `PASS` or a mapping/entry with status/result `PASS`).
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

MIXED = ("akan_mixed", "en_dominant")
GATE = "stage_3_contamination_clear"
NO_OVERRIDE = {"R5", "R13", "R14"}       # KD5 (RFC-0002 amendment section 6): any failure blocks the launch; there is no recorded override without a new amendment
JW_DECISIONS = ("kept", "excluded")
JW_LIST_SHA = {"excluded": "7816e0d2067c15112ce92aa572931342e7c1fb47c912b74164da47898cf5de3e"}          # merged skip list A (jw.org skipped), approved by the human 2026-12-19; "kept" is refused


def token_rule(cfg: dict) -> int:
    r = cfg.get("token_rule") or {}
    cap = float(cfg["total_tokens"])
    return int(min(cap, float(r.get("hours", 62)) * float(r["r"]) / float(r.get("divisor", 8.12)) * 1e9)) if r.get("r") else int(cap)


def read_gate(path: str | Path | None) -> tuple[bool, str]:
    if not path or not Path(path).is_file():
        return False, f"no gate record file ({path})"
    raw = Path(path).read_text(encoding="utf-8")
    try:
        doc = json.loads(raw)
    except ValueError:
        doc = yaml.safe_load(raw)

    def ok(v) -> bool:
        if isinstance(v, str):
            return v.strip().upper() == "PASS"
        if isinstance(v, dict):
            return any(str(v.get(k, "")).strip().upper() == "PASS" for k in ("status", "result", "state", "verdict"))
        return False

    def find(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == GATE:
                    return v
                r = find(v)
                if r is not None:
                    return r
            if o.get("gate") == GATE or o.get("name") == GATE:
                return o
        elif isinstance(o, list):
            for v in o:
                r = find(v)
                if r is not None:
                    return r
        return None

    v = find(doc)
    return (ok(v), f"{GATE} = {v if v is not None else 'not found'} ({path})")


def evaluate(ld, *, total_tokens: int, expected_tokens: int | None, expected_s1a_sha: str | None, gate_record: str | None,
             expected_skip_sha: str | None = None, jw_decision: str | None = None) -> list[dict]:
    A = ld.recipe["akan"]
    t = ld.realised_table()
    rows_ = t["strata"]
    out: list[dict] = []

    def add(i: int, name: str, ok: bool, detail: str):
        out.append({"id": f"R{i}", "name": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    # R1 / R2
    add(1, "s1a manifest sha256 equals the accepted one", bool(ld.s1a_root and expected_s1a_sha and ld.s1a_sha == expected_s1a_sha),
        f"loaded {ld.s1a_sha}, accepted {expected_s1a_sha}" if ld.s1a_root else "no s1a manifest loaded (s1-only run)")
    fp = ld.data_order_fingerprint()
    ok2 = bool(expected_skip_sha and ld.skip_sha == expected_skip_sha and (not ld.s1a_root or fp["s1a"]["skip_list_sha256"] == "none"))
    add(2, "merged main-run s1 skip list = the sha set in the config, s1a skip list none", ok2,
        (f"main-run skip-list sha is NOT SET in the config: launch stopped until it is (loaded: {str(ld.skip_sha)[:8]})" if not expected_skip_sha else
         f"loaded s1 skip list {str(ld.skip_sha)[:8]}, configured {expected_skip_sha[:8]}, s1a field {fp.get('s1a', {}).get('skip_list_sha256', 'n/a (no s1a)')}"))
    # R3
    add(3, "total tokens = token rule", expected_tokens is not None and int(total_tokens) == int(expected_tokens),
        f"tokens {int(total_tokens):,}, rule value {int(expected_tokens):,}" if expected_tokens is not None else "no expected token count supplied")
    # R4
    recipe_share = sum(v for k, v in ld.plan.seen.items() if ld._attrs.get(k, {}).get("group") == "akan") / ld.total_tokens
    real = t["akan_share_run"]
    rel = abs(real - recipe_share) / recipe_share if recipe_share else 1.0
    add(4, "Akan <= 15% of the run and within 5% (relative) of the recipe value", real <= 0.15 and rel <= 0.05, f"realised {real:.4%}, recipe {recipe_share:.4%}, relative difference {rel:.2%}")
    # per phase shares
    akan = [k for k in ld.strata if ld._attrs[k].get("group") == "akan"]
    phases = [p["name"] for p in ld.plan.phases]
    per = {}
    for i, name in enumerate(phases):
        w = ld.realised_weights(i)
        a = sum(w[k] for k in akan)
        r = sum(w[k] for k in akan if ld._attrs[k].get("domain") == "religious")
        b = sum(w[k] for k in akan if ld._attrs[k].get("register") == "bilingual_reference")
        m = sum(w[k] for k in akan if ld._attrs[k].get("register") in MIXED)
        per[name] = {"akan": a, "rel": r / a if a else 0.0, "bil": b / a if a else 0.0, "mixed": m / (a - b) if a - b else 0.0}
    kd = ld.kd5_audit()
    if kd is None:
        add(5, "KD5 half 1: religious (tagged + listed addresses + markers) <= 10% of Akan in every phase", False,
            "NO ADDRESS LIST SUPPLIED (--religious-list): the audit cannot count listed addresses; tag-only share " + "; ".join(f"{k} {v['rel']:.2%}" for k, v in per.items()))
    else:
        k5 = ld.kd5_list
        tagged_docs = sum(int(s.get("n_docs", 0)) for st in akan if ld._attrs[st].get("domain") == "religious" for s in ld._shards[st])
        by_addr = {st: v for st, v in k5["by_stratum"].items() if ld._attrs[st].get("domain") != "religious"}
        add(5, "KD5 half 1: religious (tagged + listed addresses + markers) <= 10% of Akan in every phase (no override)", all(v["religious_share"] <= 0.10 + 1e-9 for v in kd.values()),
            f"documents: {tagged_docs:,} tagged, {sum(v['docs'] for v in by_addr.values()):,} counted by address ({sum(v['tokens'] for v in by_addr.values()):,} tokens); "
            + "; ".join(f"{n} {v['religious_share']:.2%} (tagged {v['tagged_part']:.2%} + address {v['address_part']:.2%})" for n, v in kd.items()))
    # R6
    tot = max(1.0, t["akan_tokens_run"])
    bysrc: dict[str, float] = {}
    for st, r in rows_.items():
        if r["s1a"]:
            bysrc[r["source"]] = bysrc.get(r["source"], 0.0) + r["tokens"]
    web = t["akan_tokens_by_class"]["s1a_web"] / tot
    worst = max(bysrc.items(), key=lambda kv: kv[1], default=("-", 0.0))
    add(6, "no s1a source > 25% of Akan tokens; s1a-web <= 50%", worst[1] / tot <= 0.25 and web <= 0.50, f"largest s1a source {worst[0]} {worst[1] / tot:.2%}; s1a-web {web:.2%}")
    # R7
    bad = [(k, r["epochs"], ld.epoch_cap_of(k)) for k, r in rows_.items() if r["group"] == "akan" and r["epochs"] > ld.epoch_cap_of(k) * 1.06 + 1e-9]
    mx = max(((r["epochs"] / ld.epoch_cap_of(k)), k, r["epochs"]) for k, r in rows_.items() if r["group"] == "akan")
    add(7, "epochs <= cap (16 gold/curated, 8 religious, 4 web) + 6% overshoot", not bad,
        (f"{len(bad)} over: " + "; ".join(f"{k} {e:.2f} > {c:g}" for k, e, c in bad[:6])) if bad else f"highest relative to cap: {mx[1]} {mx[2]:.2f} epochs ({mx[0]:.1%} of its cap)")
    # R8
    en = [(k, r["epochs"]) for k, r in rows_.items() if r["group"] != "akan"]
    allow = ld.recipe.get("english_epoch_allow") or []

    def lim(k: str) -> float:
        a = ld._attrs.get(k, {})
        return max([1.0] + [float(x["epochs"]) for x in allow if x.get("stratum") == k or (x.get("source") and x.get("source") == a.get("source") and not x.get("stratum"))])

    bad8 = [(k, e) for k, e in en if e > lim(k) + 1e-9]
    add(8, "English at most 1.0 epoch (Khan Academy up to 4)", not bad8,
        ("; ".join(f"{k} {e:.3f} > {lim(k):g}" for k, e in bad8[:6])) if bad8 else f"max {max((e for _, e in en), default=0.0):.3f} over {len(en)} English strata; allowed above 1.0: "
        + (", ".join(f"{k.split('.')[1] if '.' in k else k} {e:.2f}/{lim(k):g}" for k, e in en if lim(k) > 1.0) or "none")) 
    # R9
    mc, bc = A["mixed_cap"], float(A.get("bilingual_decay_limit", A.get("bilingual_decay_cap", 1.0)))
    last = phases[-1]
    ok9 = all(per[n]["mixed"] <= float(mc[n]) + 1e-9 for n in phases if n in mc) and per[last]["bil"] <= bc + 1e-9
    add(9, "mixed <= 25% stable and <= 10% decay; bilingual <= 10% decay", ok9, "; ".join(f"{n}: mixed {per[n]['mixed']:.2%}" for n in phases) + f"; bilingual {last} {per[last]['bil']:.2%}")
    # R10
    ex = [e for e in ld.excluded_strata if ld._attrs.get(e["stratum"], {}).get("group") == "akan"]
    ex_tok = sum(e["tokens"] for e in ex)
    pool = ex_tok + sum(ld._cum[k][-1] for k in akan)
    add(10, "excluded tiny strata <= 0.1% of Akan tokens", ex_tok <= 0.001 * pool, f"{len(ex)} excluded ({ex_tok:,} of {pool:,} Akan manifest tokens = {ex_tok / max(1, pool):.4%}): " + ", ".join(f"{e['stratum']} ({e['tokens']})" for e in ex))
    # R11
    el = sum(v[0] for v in ld._tag_stats.values())
    kept = sum(v[1] for v in ld._tag_stats.values())
    drop = 1 - kept / el if el else float("nan")
    add(11, "tag dropout 15% +/- 1 point", el > 0 and abs(drop - 0.15) <= 0.01, f"{el:,} tag-eligible documents, {1 - kept / max(1, el):.2%} without the tag" if el else "no tag-eligible documents")
    # R12
    ok12, d12 = read_gate(gate_record)
    add(12, "stage_3_contamination_clear signed (PASS)", ok12, d12)
    # R13 / R14: KD5 half 2 and the recorded jw.org decision (RFC-0002 amendment KD5 section 6)
    if kd is None:
        add(13, "KD5 half 2: jw.org <= 50% of religious in every phase (no override)", False, "NO ADDRESS LIST SUPPLIED (--religious-list)")
    else:
        add(13, "KD5 half 2: jw.org <= 50% of religious in every phase (no override)", all(v["jw_of_religious"] <= 0.50 + 1e-9 for v in kd.values()),
            "; ".join(f"{n} {v['jw_of_religious']:.2%} of religious ({v['jw_share_of_akan']:.2%} of Akan)" for n, v in kd.items()))
    if jw_decision == "kept":
        ok14, d14 = False, "'kept' needs the jw.org relabelling code (jw.org pages relabelled as religious and held under the cap), which does not exist: REFUSED"
    elif jw_decision == "excluded":
        ok14 = ld.skip_sha == JW_LIST_SHA["excluded"]
        d14 = f"jw_org_decision = 'excluded'; loaded skip list {str(ld.skip_sha)[:8]}, list A is {JW_LIST_SHA['excluded'][:8]}" + ("" if ok14 else ": DOES NOT MATCH")
    else:
        ok14, d14 = False, f"jw_org_decision = {jw_decision!r}: no decision recorded"
    add(14, "Human decision on jw.org text recorded (kept | excluded) and matching the loaded skip list (no override)", ok14, d14)
    return out


def lines(rows: list[dict], overrides: set[str] | None = None, ld=None) -> list[str]:
    ov = (overrides or set()) - NO_OVERRIDE
    L = []
    if ld is not None and ld.s1a_root:
        L.append("EXCLUDED s1a sources (not trained on; human decision): " + (", ".join(f"{k} {v['tokens']:,} tokens" for k, v in sorted(ld.s1a_excluded.items())) or "none")
                 + f" | trained s1a sources: {', '.join(ld.s1a_sources)}")
    L.append("PRE-LAUNCH CHECKS R1-R12 (any FAIL stops the launch unless the human overrides it by name; overrides are recorded in the run manifest):")
    for r in rows:
        tag = r["status"] + (" (OVERRIDDEN by the human)" if r["status"] == "FAIL" and r["id"] in ov else "")
        L.append(f"  {r['id']:<4}{tag:<30}{r['name']}: {r['detail']}")
    L.append("R5, R13, R14 (KD5) cannot be overridden.")
    return L


def blocked(rows: list[dict], overrides: set[str] | None = None) -> list[str]:
    return [r["id"] for r in rows if r["status"] == "FAIL" and r["id"] not in ((overrides or set()) - NO_OVERRIDE)]

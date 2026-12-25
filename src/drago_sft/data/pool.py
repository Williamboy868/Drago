"""Builds the EN training pools, the disjoint MT source pools and the dev split (RFC 4.1, 4.5, 5.3). CPU only.

Order: public parse -> hold out dev schemas -> dev items -> training items with no tool matching a dev tool -> role split (en / twi / cs),
so an EN item and its Twi or CS derivative are never both in training.

RFC-0005 Addendum 1: top-up cascade argilla -> When2Call -> (Toucan, not loaded) -> ToolACE -> Hermes -> glaive -> programmatic; floors on
EN tool items and schemas; gold-tool position balanced by seeded hash and checked."""
from __future__ import annotations

import shutil
from pathlib import Path

from . import generator as G
from . import public
from .common import OLD_CODE_TOOL_RE, Deduper, ToolIndex, file_sha256, record_text, stable_hash, tool_keys, unit, write_jsonl

POOL_SEED = 1303
DEV_SEED = 1304
CASCADE = ["xlam", "argilla", "when2call", "toucan", "toolace", "hermes", "glaive"]        # RFC 4.1 priority order
NOT_LOADED = {"toucan"}                                   # Addendum 1 R7: its quota is carried on at its position
TOUCAN_NOTE = "0/100 usable in a seeded sample; reasons: plain-text results, parallel calls"
MIN_EN_TOOL, TEACHER_ITEMS, MIN_SCHEMAS = 25000, 3000, 1000
FLOORS = {"en_tool": MIN_EN_TOOL - TEACHER_ITEMS, "schemas": MIN_SCHEMAS}          # B1a pool; the teacher part (B1b) adds 3,000
GOLD_TOLERANCE = 0.15                                     # Addendum 1 R2: +-15% relative
GOLD_ROUNDING = 4                                         # infra's choice, not in the addendum: one rounding unit per tool count 2..5
QUOTA = {"xlam": 8000, "argilla": 6000, "when2call": 2200, "toucan": 1200, "toolace": 800, "hermes": 500, "glaive": 2000}
SIZES = {"en_tool_public": 13000, "en_tool_prog": 9000, "src_twi_tool_public": 3900, "src_twi_tool_prog": 3100,
         "src_cs_tool_public": 1900, "src_cs_tool_prog": 1500, "en_chat_smoltalk": 16000, "en_chat_aya": 4000,
         "src_twi_chat": 8600, "src_cs_chat": 2200}
DEV_SRC = {"en": {"call": 195, "no": 60, "clarify": 45}, "twi": {"call": 150, "no": 48, "clarify": 36}, "cs": {"call": 120, "no": 40, "clarify": 30}}


def mix_class(rec: dict) -> str:
    return "clarify" if rec["behaviour"] == "clarify" else "no" if rec["behaviour"] in ("no_call", "no_fit") else "call"


def build_dev(public_recs: list[dict], sizes: dict = DEV_SRC) -> tuple[dict[str, list[dict]], ToolIndex, set[str]]:
    """Dev sources per group. 10% of public schemas (by signature hash) are held out; half of the EN call items come from them."""
    held = [r for r in public_recs if mix_class(r) == "call" and r["behaviour"] == "call"
            and unit("dev-schema", tool_keys(next(t for t in r["tools"] if t["name"] == r["messages"][1]["tool_call"]["name"]))[1]) < 0.10]
    held.sort(key=lambda r: (len(r["tools"]), stable_hash("dev-pick", r["id"])))
    used: set[str] = set()
    index = ToolIndex()
    out: dict[str, list[dict]] = {}
    pi, fi = iter(held), 0
    for group, need in sizes.items():
        recs: list[dict] = []
        got = {"call": 0, "no": 0, "clarify": 0}
        for r in pi:
            if got["call"] >= need["call"] // 2:
                break
            used.add(r["id"])
            gold = r["messages"][1]["tool_call"]["name"]
            r["tools"] = [t for t in r["tools"] if t["name"] == gold or unit("dev-schema", tool_keys(t)[1]) < 0.10]
            recs.append(r)
            got["call"] += 1
        while any(got[k] < need[k] for k in need):
            r = G.item(fi, DEV_SEED, G.DEV_MIX, "dev")
            fi += 1
            k = mix_class(r)
            if got[k] < need[k]:
                recs.append(r)
                got[k] += 1
        for r in recs:
            r["split"] = "dev"
            for t in r["tools"]:
                index.add(t)
        out[group] = recs
    return out, index, used


def _gold(rec: dict) -> str | None:
    return next((m["tool_call"]["name"] for m in rec["messages"] if "tool_call" in m), None)


def balance_gold(recs: list[dict]) -> None:
    """RFC 3.5 'gold position uniform': among call items with n tools, the hash rank decides the gold slot (rank % n). The other
    tools keep their seeded-hash order. Gold = the first called tool."""
    groups: dict[int, list[dict]] = {}
    for r in recs:
        if _gold(r) and len(r["tools"]) > 1:
            groups.setdefault(len(r["tools"]), []).append(r)
    for n, group in groups.items():
        for rank, r in enumerate(sorted(group, key=lambda r: stable_hash("gold-pos", r["id"]))):
            gold = next(t for t in r["tools"] if t["name"] == _gold(r))
            rest = [t for t in r["tools"] if t is not gold]
            r["tools"] = rest[: rank % n] + [gold] + rest[rank % n:]


def gold_histogram(recs: list[dict]) -> dict:
    """Gold-tool position over call items with at least 2 tools; 'expected' is what uniform placement gives for their tool counts."""
    calls = [r for r in recs if _gold(r)]
    multi = [r for r in calls if len(r["tools"]) > 1]
    observed: dict[int, int] = {}
    expected: dict[int, float] = {}
    for r in multi:
        pos = next(i for i, t in enumerate(r["tools"]) if t["name"] == _gold(r))
        observed[pos] = observed.get(pos, 0) + 1
        for p in range(len(r["tools"])):
            expected[p] = expected.get(p, 0.0) + 1 / len(r["tools"])
    return {"call_items": len(calls), "with_distractor": len(multi), "with_distractor_share": round(len(multi) / len(calls), 4) if calls else 0.0,
            "positions": {str(p + 1): {"observed": observed.get(p, 0), "expected": round(e, 2), "relative_deviation": round(observed.get(p, 0) / e - 1, 4)}
                          for p, e in sorted(expected.items())}}


def gold_position_failures(hist: dict) -> list[str]:
    return [p for p, v in hist["positions"].items()
            if abs(v["observed"] - v["expected"]) > max(GOLD_TOLERANCE * v["expected"], GOLD_ROUNDING)]


def code_audit(recs: list[dict], n: int = 20) -> list[dict]:
    """Addendum 1 R6: kept items that the old substring rule would have dropped (a called tool, or any tool of a no-call item)."""
    hit = []
    for r in recs:
        called = {m["tool_call"]["name"] for m in r["messages"] if "tool_call" in m}
        old = [t for t in r["tools"] if (t["name"] in called or not called)
               and (OLD_CODE_TOOL_RE.search(t["name"]) or OLD_CODE_TOOL_RE.search(t["description"]))]
        if old:
            hit.append((stable_hash("code-audit", r["id"]), {"id": r["id"], "tools": [{"name": t["name"], "description": t["description"]} for t in old]}))
    return [x for _, x in sorted(hit, key=lambda x: x[0])[:n]]


def split_roles(recs: list[dict], sizes: dict[str, int]) -> dict[str, list[dict]]:
    """Hash order, then consecutive slices in proportion to `sizes` (all scaled down together if there are too few)."""
    recs = sorted(recs, key=lambda r: stable_hash("role", POOL_SEED, r["id"]))
    scale = min(1.0, len(recs) / max(1, sum(sizes.values())))
    out, a = {}, 0
    for name, n in sizes.items():
        b = a + int(n * scale)
        out[name] = recs[a:b]
        a = b
    return out


def build_pools(out: Path, raw: Path, count, counter_name: str, use_xlam: bool = True, load=None, sizes: dict = SIZES,
                quota: dict = QUOTA, dev_sizes: dict = DEV_SRC, log=print, floors: dict = FLOORS) -> dict:
    """`load(source) -> rows` is injectable (tests); by default it downloads the pinned files and deletes them after reading."""
    def default_load(source):
        paths = public.download(source, raw)
        rows = public.read_rows(paths)
        shutil.rmtree(raw / source, ignore_errors=True)
        return rows
    load = load or default_load
    out.mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    dedup = Deduper()
    fresh = lambda rec: dedup.add(record_text(rec))
    want = dict(quota)
    public_recs: list[dict] = []
    skipped = []
    carry, origins = 0, {}
    for source in CASCADE:
        if source in NOT_LOADED:
            carry += want[source]
            continue
        if source == "xlam" and not use_xlam:
            skipped.append("xlam (USE_XLAM off)")
            carry += want[source]
            continue
        need = want[source] + carry
        log(f"[pool] {source}: loading (quota {need})")
        try:
            rows = load(source)
        except Exception as e:
            if source != "xlam":
                raise
            skipped.append(f"xlam ({type(e).__name__}: gated repo not readable with this token)")
            log(f"[pool] xlam skipped: {type(e).__name__}")
            carry += want[source]
            continue
        if source == "argilla":                              # Addendum 1 R5: every distinct origin value, over the whole file
            for row in rows:
                value = str(row.get("origin"))
                o = origins.setdefault(value, {"rows": 0, "dropped_xlam_origin": 0})
                o["rows"] += 1
                o["dropped_xlam_origin"] += value.lower().startswith("xlam")
        got = list(public.scan(source, rows, need, stats, fresh, count))
        del rows
        public_recs += got
        carry = max(0, need - len(got))
        log(f"[pool] {source}: {len(got)} accepted of {stats[source]['tried']} tried")

    audit = code_audit(public_recs)
    dev, dev_tools, dev_ids = build_dev(public_recs, dev_sizes)
    before = len(public_recs)
    public_recs = [r for r in public_recs if r["id"] not in dev_ids and not any(dev_tools.matches(t) for t in r["tools"])]
    public_removed = before - len(public_recs)

    roles = split_roles(public_recs, {"en_tool": sizes["en_tool_public"], "src_twi_tool": sizes["src_twi_tool_public"], "src_cs_tool": sizes["src_cs_tool_public"]})
    for recs in roles.values():
        balance_gold(recs)
    # programmatic items make up whatever the public cascade left short, per role
    prog_want = {k: sizes[f"{k}_prog"] + max(0, sizes[f"{k}_public"] - len(roles[k])) for k in roles}
    n_prog = sum(prog_want.values())
    prog, i, prog_removed = [], 0, 0
    while len(prog) < n_prog and i < 3 * n_prog:
        r = G.item(i, POOL_SEED)
        i += 1
        if any(dev_tools.matches(t) for t in r["tools"]):
            prog_removed += 1
            continue
        try:
            public.check_record(r, count)
        except public.Drop:
            continue
        if fresh(r):
            prog.append(r)

    prog_roles = split_roles(prog, prog_want)
    pools = {k: roles[k] + prog_roles[k] for k in roles}

    log("[pool] chat: aya")
    aya = list(public.scan("aya", load("aya"), sizes["en_chat_aya"], stats, fresh, count))
    en_smol = sizes["en_chat_smoltalk"] + max(0, sizes["en_chat_aya"] - len(aya))          # aya has few English rows
    log("[pool] chat: smoltalk")
    smol = list(public.scan("smoltalk", load("smoltalk"), en_smol + sizes["src_twi_chat"] + sizes["src_cs_chat"], stats, fresh, count))
    chat = split_roles(smol, {"en_chat": en_smol, "src_twi_chat": sizes["src_twi_chat"], "src_cs_chat": sizes["src_cs_chat"]})
    pools.update(chat)
    pools["en_chat"] = pools["en_chat"] + aya

    histograms = {k: gold_histogram(v) for k, v in roles.items()}
    schemas = len({tool_keys(t)[:2] for r in roles["en_tool"] for t in r["tools"]})
    failed = [f"gold position {p} of {k} is more than 15% from uniform" for k, h in histograms.items() for p in gold_position_failures(h)]
    if len(pools["en_tool"]) < floors["en_tool"]:
        failed.append(f"EN tool items {len(pools['en_tool'])} < {floors['en_tool']}")
    if schemas < floors["schemas"]:
        failed.append(f"distinct public EN schemas {schemas} < {floors['schemas']}")
    if failed:
        raise RuntimeError("BUILD STOP (RFC-0005 Addendum 1): " + "; ".join(failed) + f"; sources: {stats}; gold: {histograms}")
    by_repo = {public.PINS[s]["repo"]: s for s in CASCADE}
    in_pools: dict = {}
    for name, recs in roles.items():
        for r in recs:
            d = in_pools.setdefault(by_repo[r["provenance"]["source"]], {})
            d[name] = d.get(name, 0) + 1

    files = {}
    for name, recs in {**pools, **{f"dev_{g}": v for g, v in dev.items()}}.items():
        write_jsonl(out / f"{name}.jsonl.gz", recs)
        files[name] = {"n": len(recs), "sha256": file_sha256(out / f"{name}.jsonl.gz"), "behaviour": _hist(recs, "behaviour")}
    report = {"seed": POOL_SEED, "dev_seed": DEV_SEED, "token_counter": counter_name, "dedup": dedup.method, "sources": stats,
              "skipped_sources": skipped, "removed_for_dev_tools": {"public": public_removed, "programmatic": prog_removed},
              "pools": files, "schemas_distinct_public_en": schemas, "public_accepted_in_pools": in_pools,
              "carry_after_glaive": carry, "programmatic_per_role": {k: len(v) for k, v in prog_roles.items()},
              "toucan": {"loaded": False, "note": TOUCAN_NOTE, "sample_seed": "not recorded"},
              "en_chat": {"aya": len(aya), "smoltalk": len(chat["en_chat"])},
              "gold_tool_position": histograms,
              "gold_position_rule": {"slot": "seeded-hash rank % n per role pool", "stop": "abs(observed - expected) > max(0.15 * expected, 4)",
                                     "note": "the rounding allowance of 4 is infra's choice, not part of Addendum 1"},
              "argilla_origins": origins, "code_rule_kept_sample": audit}
    return report


def _hist(recs: list[dict], key: str) -> dict:
    h: dict = {}
    for r in recs:
        h[r[key]] = h.get(r[key], 0) + 1
    return h

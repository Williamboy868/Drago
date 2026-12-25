"""Builds the EN training pools, the disjoint MT source pools and the dev split (RFC 4.1, 4.5, 5.3). CPU only.

Order: public parse -> hold out dev schemas -> dev items -> training items with no tool matching a dev tool -> role split (en / twi / cs),
so an EN item and its Twi or CS derivative are never both in training."""
from __future__ import annotations

import shutil
from pathlib import Path

from . import generator as G
from . import public
from .common import Deduper, ToolIndex, file_sha256, record_text, stable_hash, tool_keys, unit, write_jsonl

POOL_SEED = 1303
DEV_SEED = 1304
TOOL_SOURCES = ["xlam", "argilla", "when2call", "toucan", "toolace", "hermes", "glaive"]        # RFC 4.1 priority order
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
                quota: dict = QUOTA, dev_sizes: dict = DEV_SRC, log=print) -> dict:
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
    carry = 0
    for source in TOOL_SOURCES:
        if source == "xlam" and not use_xlam:
            skipped.append("xlam (USE_XLAM off)")
            carry += want[source]
            continue
        need = want[source] + (carry if source in ("argilla", "toucan", "glaive") else 0)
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
        got = list(public.scan(source, rows, need, stats, fresh, count))
        del rows
        public_recs += got
        if source == "xlam":
            carry += max(0, need - len(got))
        elif source in ("argilla", "toucan"):                 # shortfall moves on: argilla -> toucan -> glaive
            carry = max(0, need - len(got))
        log(f"[pool] {source}: {len(got)} accepted of {stats[source]['tried']} tried")

    dev, dev_tools, dev_ids = build_dev(public_recs, dev_sizes)
    before = len(public_recs)
    public_recs = [r for r in public_recs if r["id"] not in dev_ids and not any(dev_tools.matches(t) for t in r["tools"])]
    public_removed = before - len(public_recs)

    n_prog = sizes["en_tool_prog"] + sizes["src_twi_tool_prog"] + sizes["src_cs_tool_prog"]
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

    roles = split_roles(public_recs, {"en_tool": sizes["en_tool_public"], "src_twi_tool": sizes["src_twi_tool_public"], "src_cs_tool": sizes["src_cs_tool_public"]})
    prog_roles = split_roles(prog, {"en_tool": sizes["en_tool_prog"], "src_twi_tool": sizes["src_twi_tool_prog"], "src_cs_tool": sizes["src_cs_tool_prog"]})
    pools = {k: roles[k] + prog_roles[k] for k in roles}

    log("[pool] chat: aya")
    aya = list(public.scan("aya", load("aya"), sizes["en_chat_aya"], stats, fresh, count))
    en_smol = sizes["en_chat_smoltalk"] + max(0, sizes["en_chat_aya"] - len(aya))          # aya has few English rows
    log("[pool] chat: smoltalk")
    smol = list(public.scan("smoltalk", load("smoltalk"), en_smol + sizes["src_twi_chat"] + sizes["src_cs_chat"], stats, fresh, count))
    chat = split_roles(smol, {"en_chat": en_smol, "src_twi_chat": sizes["src_twi_chat"], "src_cs_chat": sizes["src_cs_chat"]})
    pools.update(chat)
    pools["en_chat"] = pools["en_chat"] + aya

    files = {}
    for name, recs in {**pools, **{f"dev_{g}": v for g, v in dev.items()}}.items():
        write_jsonl(out / f"{name}.jsonl.gz", recs)
        files[name] = {"n": len(recs), "sha256": file_sha256(out / f"{name}.jsonl.gz"), "behaviour": _hist(recs, "behaviour")}
    report = {"seed": POOL_SEED, "dev_seed": DEV_SEED, "token_counter": counter_name, "dedup": dedup.method, "sources": stats,
              "skipped_sources": skipped, "removed_for_dev_tools": {"public": public_removed, "programmatic": prog_removed},
              "pools": files, "schemas_distinct_public_en": len({tool_keys(t)[:2] for r in roles["en_tool"] for t in r["tools"]})}
    return report


def _hist(recs: list[dict], key: str) -> dict:
    h: dict = {}
    for r in recs:
        h[r[key]] = h.get(r[key], 0) + 1
    return h

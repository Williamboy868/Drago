"""RFC-0005 Addendum 5: the assembly rules that follow the argilla `id: null` defect. Counts, ids, tools and hashes only.

Kept outside `data/` on purpose: nothing here is part of the B1a code bundle."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from .data import generator as G
from .data.common import PINS, Deduper, Drop, check_record, file_sha256, record_text, stable_hash, tool_keys
from .data.mt import apply_frame, load_frames
from .data.pool import DEV_SEED, POOL_SEED

AMENDMENT = ("RFC-0005-ADDENDUM-5 (2026-12-25, before assembly, dev scoring, training or any rating): argilla kept out of training (id-null bug; "
             "0 training items, dev only), reported as a deviation, no restore; ids unique across training and dev, no \"-None\" ids, else stop; "
             "final dev capped by seeded hash from dev records only and frozen before the teacher filter; teacher items dropped only if any listed "
             "tool matches the final capped dev set under RFC 3.5, counts reported; EN tool refilled with programmatic items (indices from "
             "3,000,000) to 25,000 if short; schema floors recomputed (>=1,000 public/teacher, >=3,000 programmatic), miss = stop; share misses "
             "use only pre-registered steps, else stop; dev top-up no_call only on existing dev tool lists, originals first then hash order; CS "
             "dev frames re-drawn from repaired ids, rejected frames re-framed; training files and the MT draw list must be byte-identical after "
             "the top-up, else stop; R2(c) 20% tolerance unchanged.")
BASELINE_SHA256 = "0cf700f6aaecf710ef37f87076077cde22abcf7f026088b1af170920b8f62137"
BASELINE_FILE = Path(__file__).with_name("b1a_baseline_manifest.json")
DRAW_LIST = "mt/mt_items.jsonl.gz"
DRAW_LIST_SHA_PREFIX = "a614ef84"
MAY_DIFFER = frozenset({"mt/dev.jsonl.gz", "mt/mt_report.json", "pool/pool_report.json",             # R4 1: dev files and reports
                        "pool/dev_en.jsonl.gz", "pool/dev_twi.jsonl.gz", "pool/dev_cs.jsonl.gz"})
MAY_BE_NEW = frozenset({"mt/chunks/chunk_0085.jsonl.gz", "pool/dev_twi_topup.jsonl.gz", "pool/dev_topup_report.json"})
REFILL_START = 3_000_000
MIN_PROG_SCHEMAS = 3000
SUBRULES = ("i_name", "ii_signature", "iii_description")


class BuildStop(RuntimeError):
    pass


# ---------------------------------------------------------------- R4: the top-up changed nothing but dev
def load_baseline(path: Path = BASELINE_FILE, sha: str = BASELINE_SHA256) -> dict:
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != sha:
        raise BuildStop("the embedded B1a baseline manifest is not 0cf700f6...")
    return json.loads(raw)


def check_identity(b1a: Path, manifest: dict, baseline: dict, draw_sha_prefix: str = DRAW_LIST_SHA_PREFIX) -> dict:
    """Every training pool, MT, chunk (and tokenizer) file of the baseline is byte-identical, on disk and in the new manifest; the
    only new files are the top-up chunk and the top-up files. Any difference stops the build."""
    bad = []
    required = sorted(set(baseline["files"]) - MAY_DIFFER)
    for rel in required:
        want, path = baseline["files"][rel]["sha256"], Path(b1a) / rel
        if not path.is_file():
            bad.append(f"{rel}: missing")
        elif file_sha256(path) != want or manifest["files"].get(rel, {}).get("sha256") != want:
            bad.append(f"{rel}: differs from the baseline")
    bad += [f"{rel}: unexpected new file" for rel in sorted(set(manifest["files"]) - set(baseline["files"]) - MAY_BE_NEW)]
    draw = baseline["files"].get(DRAW_LIST, {}).get("sha256", "")
    if not draw.startswith(draw_sha_prefix):
        bad.append(f"{DRAW_LIST}: baseline draw list is not {draw_sha_prefix}")
    if bad:
        raise BuildStop(f"ADDENDUM-5 R4: the B1a re-run changed more than dev ({len(bad)}): {bad[:8]}")
    return {"baseline_manifest_sha256": BASELINE_SHA256, "files_compared": len(required), "draw_list_sha256": draw,
            "new_files": sorted(set(manifest["files"]) - set(baseline["files"]))}


# ---------------------------------------------------------------- R1 step 5: ids
def id_guard(training: dict[str, list[dict]], dev: list[dict]) -> None:
    ids = Counter(r["id"] for recs in training.values() for r in recs)
    dev_ids = Counter(r["id"] for r in dev)
    bad = {"duplicate training ids": [i for i, n in ids.items() if n > 1], "duplicate dev ids": [i for i, n in dev_ids.items() if n > 1],
           "-None ids": [i for i in list(ids) + list(dev_ids) if i.endswith("-None")], "training id equal to a dev id": sorted(set(ids) & set(dev_ids))}
    bad = {k: v[:5] for k, v in bad.items() if v}
    if bad:
        raise BuildStop(f"ADDENDUM-5 R1 id guard: {bad}")


# ---------------------------------------------------------------- R3: dev order, frames, freeze
def dev_order(rec: dict, topup_ids: frozenset) -> tuple[bool, int]:
    """Deterministic fill order inside a cell: originals by seeded hash, then top-up items by their own seeded hash."""
    top = rec.get("meta", {}).get("en_source_id", rec["id"]) in topup_ids
    return top, stable_hash("dev-topup-fill" if top else "dev-cap", DEV_SEED, rec["id"])


def reframe(rec: dict, sources: list[dict], rejected: set, frames: list[dict] | None = None) -> dict:
    """R3 (b): a CS dev item whose frame was rejected gets an accepted one, user turn only (frame + the English source)."""
    frames = frames or load_frames()
    old = next((f for f in frames if f["id"] == rec["meta"]["frame_id"]), None)
    accepted = [f for f in frames if f["id"] not in rejected]
    if old is None or not accepted:
        raise BuildStop(f"{rec['id']}: cannot re-frame (unknown frame or no accepted frame)")
    user = rec["messages"][0]["content"]
    english = next((s["messages"][0]["content"] for s in sources if apply_frame(s["messages"][0]["content"], old) == user), None)
    if english is None:
        raise BuildStop(f"{rec['id']}: no English source found for the rejected frame {old['id']}")
    new = accepted[stable_hash("frame", rec["meta"].get("en_source_id", rec["id"])) % len(accepted)]
    out = dict(rec, messages=[dict(rec["messages"][0], content=apply_frame(english, new))] + rec["messages"][1:], meta=dict(rec["meta"], frame_id=new["id"]))
    return out


def dev_sha256(dev: list[dict]) -> str:
    """sha256 of the uncompressed dev.jsonl lines."""
    return hashlib.sha256("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- R2: teacher filter report and refill
def subrules(tools: list[dict], index) -> set[str]:
    """Which parts of the RFC 3.5 identity rule tie any listed tool to the index."""
    hit = set()
    for t in tools:
        name, sig, grams = tool_keys(t)
        if name in index.names:
            hit.add("i_name")
        if sig in index.sigs:
            hit.add("ii_signature")
        if grams and len(grams & index.grams) / len(grams) >= 0.5:
            hit.add("iii_description")
    return hit


def teacher_report(items: list[dict], dev_index, held, source_index, removed: Counter, kept: list[dict]) -> dict:
    """`held` is the filter actually applied (final dev + exemplar tools); `source_index` also covers the dev spares."""
    hits = [subrules(r["tools"], dev_index) for r in items]
    dev_hit = sum(bool(h) for h in hits)
    held_hit = sum(any(held.matches(t) for t in r["tools"]) for r in items)
    on_sources = [r for r in items if any(source_index.matches(t) for t in r["tools"])]
    other = {k: v for k, v in removed.items() if k != "dev_or_exemplar_tool" and not k.startswith("decontam:")}
    return {"teacher_items_in": len(items),
            "removed_dev_tool": {"total": dev_hit, "by_sub_rule_items_may_match_several": {s: sum(s in h for h in hits) for s in SUBRULES}},
            "removed_exemplar_tool_only": held_hit - dev_hit,
            "removed_4_9": sum(v for k, v in removed.items() if k.startswith("decontam:")),
            "removed_other": other, "kept": len(kept), "kept_by_behaviour": dict(Counter(r["behaviour"] for r in kept)),
            "matching_dev_sources": len(on_sources),
            "survive_because_they_match_only_spares": sum(not any(held.matches(t) for t in r["tools"]) for r in on_sources)}


def seeded_dedup(existing: list[dict]) -> Deduper:
    """The 13-gram MinHash dedup over the EN tool items already in the pool."""
    dedup = Deduper()
    if not dedup.method.startswith("minhash"):
        raise BuildStop("the EN tool refill needs datasketch (13-gram MinHash dedup)")
    for r in existing:
        dedup.add(record_text(r))
    return dedup


def refill_en_tool(need: int, existing: list[dict], usable, count, start: int = REFILL_START, dedup: Deduper | None = None,
                   keep=None) -> tuple[list[dict], dict]:
    """R2 step 4: fresh programmatic EN tool items (POOL_SEED, training mix, indices from 3,000,000). `usable(rec)` applies the dev-tool,
    decontamination and length filters; `check_record` and the 13-gram dedup are applied here. `keep(rec)` (Addendum 6 R1: call items
    only, from index 4,000,000) skips other generated items."""
    dedup = dedup if dedup is not None else seeded_dedup(existing)
    out: list[dict] = []
    drops: Counter = Counter()
    i, limit = start, start + 40 * need + 1000
    while len(out) < need and i < limit:
        rec = G.item(i, POOL_SEED)
        i += 1
        if keep and not keep(rec):
            drops["skipped_behaviour"] += 1
            continue
        try:
            check_record(rec, count)
        except Drop as e:
            drops[str(e)] += 1
            continue
        why = usable(rec)
        if why:
            drops[why] += 1
        elif not dedup.add(record_text(rec)):
            drops["duplicate"] += 1
        else:
            out.append(rec)
    if len(out) < need:
        raise BuildStop(f"EN tool refill: only {len(out)} of {need} items found from index {start}")
    return out, {"added": len(out), "indices": [start, i], "generated": i - start, "seed": POOL_SEED, "dropped": dict(drops)}


# ---------------------------------------------------------------- R1 step 4: argilla
def argilla_report(mix: dict[str, list[dict]], dev: list[dict], dev_sources: list[dict], accepted_at_scan: int | None) -> dict:
    repo = PINS["argilla"]["repo"]
    is_argilla = lambda r: (r.get("provenance") or {}).get("source") == repo
    training = sum(is_argilla(r) for v in mix.values() for r in v)
    in_dev = sum(map(is_argilla, dev))
    scanned = "not available" if accepted_at_scan is None else f"{accepted_at_scan:,}"
    return {"accepted_at_scan": accepted_at_scan, "training_items": training, "dev_items": in_dev, "dev_source_items": sum(map(is_argilla, dev_sources)),
            "near_duplicate_rows_removed_from_later_sources": "not measured",
            "statement": f"loaded and scanned ({scanned} accepted at scan); {training} training items; dev only (n = {in_dev})",
            "send_line_correction": f"argilla {scanned} accepted at scan, {training} in training pools"}

"""RFC-0006 section 2.1: the English-reply chat mixture mix_r6, derived from frozen hub files only. CPU, no text is generated.

    python -m drago_r6.mix_r6 --a9 <mix_a9> --mix31 <mix 31e4a4e5> --b1a <b1a> --rated rated_items.json \
        --blocklists <rfc0005 lists> [--blocklists <rfc0006 overlay>] --tokenizer tokenizer.json --work <tmp> --out <folder>

en_chat: every item of mix_a9, turns byte-identical. twi_chat / cs_chat: the first user turn of mix 31e4a4e5, byte-identical, followed by
the first reply of its EN original in B1a 4a4a5a55 (drop rules (a)-(d), decontamination, unique targets). Every system text becomes S6.
Replay: 12% of each epoch's tokens from mix_a9's replay list, 50/50 EN / gold Akan, per group nearest to quota.

The manifest holds no time, host or bundle field: "files" lists sha256 of file bytes, "content" the sha256 of the uncompressed lines and
of the replay arrays, so every machine gets the same manifest sha256 from the same inputs.

P6 "EN targets unique": `unique_scope` "all" (the RFC as written: every assistant string of 5 tokens or more is unique across items) is the
default. mix_a9's en_chat already repeats replies, so that reading FAILS on the real inputs while no EN item may be removed. "derived"
(only the new Twi/CS targets must be unique against every other item) is used only with a dated director note."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from drago_sft import mix_c5 as C5
from drago_sft.addendum5 import BuildStop
from drago_sft.assemble import (A9_CAP, EPOCHS, MIX_SEED, TOKENIZER_PATH, TOKENIZER_SHA256, eval_only_texts, load_rated, load_tokenizer,
                                render_len, replay_share_check, reply_tokens, view_key)
from drago_sft.data.common import file_sha256, read_jsonl, stable_hash
from drago_sft.decontam import EXISTING_LISTS, SftDecontam

S6 = "You are Drago, a helpful assistant. You understand English and Twi, and you always reply in English."
CONFIG = Path(__file__).resolve().parents[2] / "configs/train/sft_r6.yaml"
MIX_R6_PATH = "mix_r6"
HUB_DIR = "sft/rfc0006"                                  # <HUB_DIR>/mix_r6/ is write-once; <HUB_DIR>/inputs/ holds seal and new lists
MIX31_MANIFEST_SHA = "31e4a4e52f5843dab8a6066de25c5c2476477c819c967958b3a9c49b36222409"
B1A_MANIFEST_SHA = "4a4a5a556f558df94e5b0aab510b8c40bc741de106f9bd17fb27630b9c7b427e"
PINS = {"a9": C5.MIX_A9_MANIFEST_SHA, "mix31": MIX31_MANIFEST_SHA, "b1a": B1A_MANIFEST_SHA}
A9_READ = ("build_report.json", "mixture.jsonl.gz", "replay.npz", "dev_chat.jsonl.gz")
MIX31_READ = ("mixture.jsonl.gz",)
EN_POOLS = ("pool/en_chat.jsonl.gz", "pool/src_twi_chat.jsonl.gz", "pool/src_cs_chat.jsonl.gz")        # where B1a keeps EN originals
B1A_READ = EN_POOLS + ("mt/mt_items.jsonl.gz",)
CHAT_STRATA = ("en_chat", "twi_chat", "cs_chat")
TWI_CS = ("twi_chat", "cs_chat")
REPLY_CAP = A9_CAP                                       # 230 ids after <|assistant|> through <|end_turn|>
LANGUAGE_FORM = re.compile(r"\b(translat\w*|grammar|spell\w*|rhym\w*|synonym\w*|antonym\w*|pronounc\w*|alphabet|letters? in|proofread\w*|"
                           r"haiku|acrostic|alliterat\w*|in (english|french|spanish|german|twi|akan))\b")
MAX_FILTERED = 0.25                                      # 2.1 rule 3: more of the Twi+CS pool removed by 2(c) -> stop
TWI_CS_FLOOR = 0.20                                      # Twi+CS share of conversation ITEMS
REPLAY_SHARE, REPLAY_BAND = 0.12, (0.108, 0.132)
UNIQUE_MIN_TOKENS = 5
UNIQUE_SCOPES = ("all", "derived")
RATED = 200
PROBE_LIST = "sft_probe_r6"                              # RFC-0006 3.3: the probe is blocklisted before the build


def cut_replay(data: dict, a9_replay: dict, conv_tokens: int, share: float = REPLAY_SHARE,
               band: tuple[float, float] = REPLAY_BAND) -> tuple[dict, dict]:
    """`drago_sft.mix_c5.cut_replay` (the NOTE-1 rule) with the share and band of RFC-0006 2.1 rule 5. mix_a9's replay is stored group by group (English strata in sorted order, then Akan), epoch by epoch inside a group;
    the stratum boundaries are recovered from mix_a9's per-epoch token table (an exact match is required). Each group of each epoch
    keeps its leading documents up to the one nearest to its quota (ADDENDUM-10-NOTE-1). BuildStop if an epoch's replay share leaves
    the band, or an English stratum with a quota of 2,048 tokens or more misses twice the ADDENDUM-3 tolerance in an epoch."""
    lens, akan, epoch = data["lens"], data["akan"], data["epoch"]
    by_epoch = a9_replay["en_strata_by_epoch"]
    per_epoch = round(conv_tokens * share / (1 - share))
    keep = np.zeros(len(lens), bool)
    out_epochs, en_tokens, by_epoch_check, failures = {}, Counter(), {}, []
    plan = {s: v["plan_share"] for s, v in by_epoch["0"].items()}
    for e in range(EPOCHS):
        idx = np.flatnonzero(epoch == e)
        pos, groups = 0, []
        for s in sorted(plan):
            want, got, a = by_epoch[str(e)][s]["replay_tokens"], 0, pos
            while got < want and pos < len(idx) and not akan[idx[pos]]:
                got += int(lens[idx[pos]])
                pos += 1
            if got != want:
                raise BuildStop(f"replay epoch {e}: the documents of {s} do not add up to mix_a9's {want} tokens")
            groups.append((s, idx[a:pos], per_epoch / 2 * plan[s] / sum(plan.values())))
        if not akan[idx[pos:]].all():
            raise BuildStop(f"replay epoch {e}: English documents after the last stratum")
        groups.append(("akan", idx[pos:], per_epoch / 2))
        tot, mine, quotas = Counter(), Counter(), {}
        for name, docs, quota in groups:
            taken, got = C5.nearest_prefix(docs, lens, quota)
            keep[taken] = True
            tot["akan" if name == "akan" else "en"] += got
            if name != "akan":
                en_tokens[name] += got
                mine[name], quotas[name] = got, quota
        table, _ = replay_share_check(mine, plan, factor=2.0)
        for s, row in table.items():
            row.update(quota_tokens=round(quotas[s], 1), gated=quotas[s] >= C5.GATE_MIN_QUOTA)
            if row["gated"] and not row["ok"]:
                failures.append(f"epoch {e}: {s} replay share {row['replay_share']:.4f} vs plan {row['plan_share']:.4f} (over 2x tolerance)")
        by_epoch_check[str(e)] = table
        n = tot["en"] + tot["akan"]
        if not band[0] <= n / (n + conv_tokens) <= band[1]:
            failures.append(f"epoch {e}: replay share {n / (n + conv_tokens):.4f} outside {band[0]}-{band[1]}")
        out_epochs[str(e)] = {"tokens": n, "en_tokens": tot["en"], "akan_tokens": tot["akan"], "docs": int(keep[idx].sum()),
                              "share_of_epoch_tokens": round(n / (n + conv_tokens), 6), "akan_token_share": round(tot["akan"] / n, 6)}
    if failures:
        raise BuildStop("ADDENDUM-10-NOTE-1 replay STOP: " + "; ".join(failures))
    at = np.cumsum(lens) - lens
    cut = {"tokens": np.concatenate([data["tokens"][at[i]:at[i] + lens[i]] for i in np.flatnonzero(keep)]),
           **{k: data[k][keep] for k in ("lens", "tagged", "akan", "epoch")}}
    table, bad = replay_share_check(en_tokens, plan)
    return cut, {"target_tokens_per_epoch": per_epoch, "share": share, "docs": int(keep.sum()), "epochs": out_epochs,
                 "longest_document_tokens": int(cut["lens"].max()), "en_strata_check": table, "en_strata_misses": bad,
                 "en_strata_by_epoch": by_epoch_check, "epoch_share_band": list(band),
                 "rule": "per epoch and group, leading documents of mix_a9's draw order to the one nearest the quota; each document once"}


def check_inputs(root: Path, pin: str, names, label: str) -> None:
    if file_sha256(root / "manifest.json") != pin:
        raise BuildStop(f"{label}: the manifest is not the pinned {pin[:12]}")
    files = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["files"]
    for name in names:
        if not (root / name).is_file() or file_sha256(root / name) != files[name]["sha256"]:
            raise BuildStop(f"{label}/{name}: missing or its sha256 differs from its manifest")


def with_s6(rec: dict) -> dict:
    """The record with its system turn replaced by S6; a record without one stays without."""
    return dict(rec, system=S6 if rec.get("system") else None)


def first(rec: dict, role: str) -> dict | None:
    return next((m for m in rec["messages"] if m["role"] == role), None)


def language_form(text: str) -> bool:
    return bool(LANGUAGE_FORM.search(text.casefold()))


def target_keys(rec: dict, tk) -> list[str]:
    return [view_key(m["content"]) for m in rec["messages"] if m["role"] == "assistant" and "content" in m
            and len(tk.encode(m["content"], add_special_tokens=False).ids) >= UNIQUE_MIN_TOKENS]


def duplicate_targets(records: list[dict], tk, scope: str = "all") -> int:
    """P6: items that repeat an assistant string. "all": any item that shares a string with an earlier one (or repeats one itself).
    "derived": only Twi/CS items are counted, against every other item."""
    if scope not in UNIQUE_SCOPES:
        raise ValueError(f"unique_scope must be one of {UNIQUE_SCOPES}")
    seen: set[str] = set()
    bad = 0
    ordered = sorted(records, key=lambda r: r["stratum"] in TWI_CS)          # stable: en_chat first
    for r in ordered:
        keys = target_keys(r, tk)
        if (len(set(keys)) != len(keys) or any(k in seen for k in keys)) and (scope == "all" or r["stratum"] in TWI_CS):
            bad += 1
        seen.update(keys)
    return bad


def build_items(en_items: list[dict], twi_items: list[dict], originals: list[dict], tk, dec: SftDecontam, *,
                rated_ids: set, dev_ids: set, dev_sources: set) -> tuple[list[dict], dict]:
    """(records in order en_chat, twi_chat, cs_chat; counts). Pure: the drop rules and stops of 2.1 rules 1, 2, 4.
    originals: every B1a EN chat record (ids may repeat: a double match drops the item)."""
    en = [with_s6(r) for r in en_items]
    by_id: dict[str, list] = {}
    for r in originals:
        by_id.setdefault(r["id"], []).append(r)
    en_hits = Counter(h for h in (dec.record_hit(r) for r in en) if h)
    drops: Counter = Counter()
    filtered = 0
    cand: list[dict] = []
    for item in twi_items:
        src = (item.get("meta") or {}).get("en_source_id")
        found = by_id.get(src, [])
        orig = found[0] if len(found) == 1 else None
        user = first(orig, "user") if orig else None
        reply = first(orig, "assistant") if orig else None
        is_form = bool(user) and language_form(user["content"])
        filtered += is_form                                  # counted over the whole pool, whatever else drops the item
        if item["id"] in rated_ids:
            drops["rated_item"] += 1
        elif item["id"] in dev_ids or src in dev_sources:
            drops["dev_chat_source"] += 1
        elif not orig or user is None or reply is None or "content" not in reply:
            drops["a_missing_original" if not found else "a_double_match" if len(found) > 1 else "a_original_without_reply"] += 1
        else:
            prov = dict(item["provenance"], target_source=orig["provenance"]["source"], target_licence=orig["provenance"]["licence"])
            rec = {"id": item["id"], "kind": "chat", "lang": item.get("lang", "twi"), "behaviour": item.get("behaviour", "chat"),
                   "split": "train", "stratum": item["stratum"], "system": S6 if item.get("system") else None, "tools": [],
                   "messages": [dict(first(item, "user")), dict(reply)], "provenance": prov,
                   "meta": {"en_source_id": src, "target_from": "b1a-4a4a5a55 first reply of the EN original"}}
            if reply_tokens(rec, tk)[0] > REPLY_CAP:
                drops["b_reply_over_230"] += 1
            elif is_form:
                drops["c_language_form"] += 1
            else:
                source_hit = dec.record_hit({"messages": [dict(user)]})      # statistician ruling: 4.9 also on the EN source turn
                hit = None if source_hit else dec.record_hit(rec)
                if source_hit:
                    drops[f"decontam_source_turn:{source_hit}"] += 1
                    continue
                if hit:
                    drops[f"decontam:{hit}"] += 1
                else:
                    cand.append(rec)
    # (d) one derivative per EN source (Twi beats CS, then the lower hash), then unique targets against en_chat and each other
    used_sources = {r["id"] for r in en}
    used_targets = {k for r in en for k in target_keys(r, tk)}
    kept: set[str] = set()
    for rec in sorted(cand, key=lambda r: (TWI_CS.index(r["stratum"]), stable_hash("r6-src", MIX_SEED, r["id"]))):
        src, keys = rec["meta"]["en_source_id"], target_keys(rec, tk)
        if src in used_sources:
            drops["d_source_reused"] += 1
        elif any(k in used_targets for k in keys):
            drops["duplicate_target"] += 1
        else:
            used_sources.add(src)
            used_targets.update(keys)
            kept.add(rec["id"])
    tail = [r for s in TWI_CS for r in cand if r["stratum"] == s and r["id"] in kept]
    records = [dict(r, stratum="en_chat") for r in en] + tail
    pool = len(twi_items)
    counts = {"twi_cs_pool": pool, "drops": dict(sorted(drops.items())), "filter_matches_in_pool": filtered,
              "filter_share_of_pool": round(filtered / max(1, pool), 6),
              "en_chat_items": len(en), "en_chat_decontam_hits": dict(en_hits),
              "twi_cs_item_share": round(len(tail) / max(1, len(records)), 6),
              "source_turn_decontam_drops": sum(v for k, v in drops.items() if k.startswith("decontam_source_turn:")),
              "target_decontam_drops": sum(v for k, v in drops.items() if k.startswith("decontam:"))}
    return records, counts


def stops(counts: dict) -> list[str]:
    bad = []
    if counts["filter_share_of_pool"] > MAX_FILTERED:
        bad.append(f"2.1: the language-form filter matches {counts['filter_share_of_pool']:.1%} of the Twi+CS pool (over 25%)")
    if counts["twi_cs_item_share"] < TWI_CS_FLOOR:
        bad.append(f"2.1: Twi+CS item share {counts['twi_cs_item_share']:.4f} is under {TWI_CS_FLOOR}")
    if counts["en_chat_decontam_hits"]:
        bad.append(f"en_chat items hit a blocklist ({counts['en_chat_decontam_hits']}); they may not be removed or kept silently")
    return bad


def digest(values) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, values))).encode("utf-8")).hexdigest()


def list_digests(dec: SftDecontam) -> dict:
    """What the blocklists contain (not the bytes of their files), so that the build is bound to the lists used."""
    out = {f"13gram:{n}": digest(v) for n, v in dec.lists.items()}
    out.update({f"exact:{n}": digest(v) for n, v in dec.exact.items()})
    out.update({f"tools:{k}": digest(v) for k, v in (("names", dec.names), ("signatures", dec.sigs), ("desc8grams", dec.grams))})
    return dict(sorted(out.items()))


def replay_hits(replay: dict, tk, dec: SftDecontam) -> dict:
    at = np.cumsum(replay["lens"]) - replay["lens"]
    hits: Counter = Counter()
    for a, n in zip(at, replay["lens"]):
        h = dec.text_hit(tk.decode([int(x) for x in replay["tokens"][a:a + n] if x >= 512], skip_special_tokens=False))
        if h:
            hits[h] += 1
    return dict(hits)


def quarter(records: list[dict], replay: dict, tk, seed: int = MIX_SEED) -> dict:
    """P5 and the step count on the trainer's own schedule (block r6 of the config)."""
    from drago_sft import packing as P
    from drago_sft.train import build_schedule, load_config, steps_of
    cfg = load_config(CONFIG)
    block = cfg["blocks"]["r6"]
    step_windows, cfg = block["step_windows"], dict(cfg, interleave=block["interleave"])
    segs, epochs = build_schedule(records, replay, tk, seed, cfg)
    windows = [w for s in steps_of(epochs, step_windows) for w in s]
    ok, table = P.quarter_check(windows, segs, step_windows)
    views = P.view_counts([w for e in epochs for w in e], segs)
    return {"interleave": cfg["interleave"], "ok": ok, "strata": table, "steps": len(windows) // step_windows,
            "windows_per_epoch": [len(e) for e in epochs], "max_views": max(views.values())}


def derive(a9_dir, mix31_dir, b1a_dir, rated_path, dec: SftDecontam, tk, out, *, unique_scope: str = "all", pins: dict = PINS,
           n_rated: int = RATED) -> dict:
    """Writes the mix_r6 folder; returns the build report. BuildStop (with .report where available) on any failed check."""
    a9_dir, mix31_dir, b1a_dir, out = Path(a9_dir), Path(mix31_dir), Path(b1a_dir), Path(out)
    check_inputs(a9_dir, pins["a9"], A9_READ, "mix_a9")
    check_inputs(mix31_dir, pins["mix31"], MIX31_READ, "mix")
    check_inputs(b1a_dir, pins["b1a"], B1A_READ, "b1a")
    a9 = json.loads((a9_dir / "build_report.json").read_text(encoding="utf-8"))
    en_items = [r for r in read_jsonl(a9_dir / "mixture.jsonl.gz") if r["stratum"] == "en_chat"]
    twi_items = [r for r in read_jsonl(mix31_dir / "mixture.jsonl.gz") if r["stratum"] in TWI_CS]
    originals = [r for name in EN_POOLS for r in read_jsonl(b1a_dir / name)]
    dev_chat = read_jsonl(a9_dir / "dev_chat.jsonl.gz")
    mt = {r["mt_id"]: r["item_id"] for r in read_jsonl(b1a_dir / "mt/mt_items.jsonl.gz")}
    rated = load_rated(rated_path)
    rated_ids = {mt[i] for i in rated if i in mt}
    if len(rated_ids) != n_rated or any(i not in mt for i in rated):
        raise BuildStop(f"rated MT items: {len(rated_ids)} matched of {len(rated)} listed (need {n_rated})")
    dev_ids = {d["source_id"] for d in dev_chat if d.get("source_id")}
    dev_sources = {d["source_en"] for d in dev_chat if d.get("source_en")} | dev_ids

    records, counts = build_items(en_items, twi_items, originals, tk, dec, rated_ids=rated_ids, dev_ids=dev_ids, dev_sources=dev_sources)
    ids = [r["id"] for r in records]
    lengths = {r["id"]: render_len(r, tk) for r in records}
    items = {s: sum(r["stratum"] == s for r in records) for s in CHAT_STRATA}
    tokens = {s: sum(lengths[r["id"]] for r in records if r["stratum"] == s) for s in CHAT_STRATA}
    conv = sum(tokens.values())
    with np.load(a9_dir / "replay.npz") as z:
        replay, rrep = cut_replay({k: z[k] for k in C5.REPLAY_KEYS}, a9["replay"], conv, share=REPLAY_SHARE, band=REPLAY_BAND)

    failures = stops(counts)
    if len(set(ids)) != len(ids):
        failures.append("duplicate item ids")
    if set(ids) & (rated_ids | dev_ids) or any(r["id"] in dev_sources for r in records):
        failures.append("a rated item or a dev chat source is in the mixture")
    replies = {s: sorted(n for r in records if r["stratum"] == s for n in reply_tokens(r, tk)) for s in CHAT_STRATA}
    if any(v and v[-1] > REPLY_CAP for v in replies.values()):
        failures.append(f"a reply is over the {REPLY_CAP}-token cap")
    if any(r.get("tools") or any("tool_call" in m or m["role"] == "tool" for m in r["messages"]) for r in records):
        failures.append("tool content in a chat item")
    if any(r.get("system") not in (None, S6) for r in records):
        failures.append("a system text other than S6")
    if max(lengths.values()) > 2048:
        failures.append("an item is over 2,048 tokens")
    if any(not (r.get("provenance") or {}).get("licence") or not r["provenance"].get("source") for r in records):
        failures.append("an item has no provenance record")
    residual = sum(dec.record_hit(r) is not None for r in records)
    rhits = replay_hits(replay, tk, dec)
    if residual or rhits:
        failures.append(f"P7: {residual} residual hits in items, replay hits {rhits}")
    if a9["residual_hits"] != 0 or a9["failures"]:
        failures.append("mix_a9 has residual hits or failures: they cannot be inherited")
    dup_all, dup_derived = duplicate_targets(records, tk, "all"), duplicate_targets(records, tk, "derived")
    dup = dup_all if unique_scope == "all" else duplicate_targets(records, tk, unique_scope)
    if dup:
        failures.append(f"P6: {dup} items repeat an EN target string (scope {unique_scope})")

    prov: dict[str, dict] = {}
    for r in records:
        p = r["provenance"]
        d = prov.setdefault(p["source"], {"revision": p.get("revision"), "licence": p["licence"], "items": 0, "mt_nllb_items": 0})
        d["items"] += 1
        d["mt_nllb_items"] += bool(p.get("mt_nllb"))
    per_epoch = {e: conv + v["tokens"] for e, v in rrep["epochs"].items()}
    report = {"rfc": "RFC-0006", "seed": MIX_SEED, "system_text": S6, "mt_mode": a9["mt_mode"], "rated_excluded": len(rated_ids),
              "residual_hits": residual, "replay_hits": rhits, "sft_lists": dec.sft_lists, "decontam_gaps": [],
              "blocklist_digests": list_digests(dec), "provenance": prov, "failures": failures, "tokenizer_sha256": TOKENIZER_SHA256,
              "source_manifest_sha256": dict(pins), "counts": counts, "unique_scope": unique_scope,
              "duplicate_target_items": {"all": dup_all, "derived": dup_derived},
              "items": dict(items, p1_replay_docs=rrep["docs"]), "tokens_per_epoch": dict(tokens, p1_replay={e: v["tokens"] for e, v in rrep["epochs"].items()}),
              "conversation_tokens_per_epoch": conv, "total_tokens_per_epoch": per_epoch,
              "reply_tokens": {s: {"replies": len(v), "max": v[-1], "p95": v[-(-95 * len(v) // 100) - 1]} for s, v in replies.items() if v},
              "steps_full_packing": sum(math.ceil(n / (16 * 2048)) for n in per_epoch.values()), "replay": rrep}
    if failures:
        stop = BuildStop("RFC-0006 BUILD STOP: " + "; ".join(failures))
        stop.report, stop.records, stop.replay = report, records, replay
        raise stop

    out.mkdir(parents=True, exist_ok=True)
    blob = b"".join((json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8") for r in records)
    dev_blob = b"".join((json.dumps(with_s6(p), ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8") for p in dev_chat)
    for name, data in (("mixture.jsonl.gz", blob), ("dev_chat.jsonl.gz", dev_blob)):
        with open(out / name, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            f.write(data)
    np.savez(out / "replay.npz", **replay)
    C5._write_json(out / "build_report.json", report)
    manifest = {"block": MIX_R6_PATH, "rfc": "RFC-0006", "status": "frozen", "source_manifest_sha256": dict(pins),
                "files": {"build_report.json": {"sha256": file_sha256(out / "build_report.json")}},
                "content": {"mixture.jsonl.gz": hashlib.sha256(blob).hexdigest(), "dev_chat.jsonl.gz": hashlib.sha256(dev_blob).hexdigest(),
                            "replay.npz": C5.array_digest(replay)}}
    C5._write_json(out / "manifest.json", manifest)
    C5._write_json(out / "quarter.json", quarter(records, replay, tk))                  # reported, not part of the manifest
    return report


def assemble_lists(dirs: list, dest: Path) -> Path:
    """The blocklist folder of the build: the RFC-0005 lists, then the RFC-0006 files over them."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for d in dirs:
        for p in sorted(Path(d).iterdir()):
            if p.is_file():
                shutil.copyfile(p, dest / p.name)
    return dest


def decontaminator(dirs: list, work: Path, tk=None) -> SftDecontam:
    """4.9: the lists of `dirs` plus the public evaluation-only texts (BFCL, When2Call test, FLORES-200). A missing source stops."""
    dec = SftDecontam(assemble_lists(dirs, Path(work) / "lists"), EXISTING_LISTS)
    if PROBE_LIST not in dec.sft_lists:
        raise BuildStop(f"the probe blocklist {PROBE_LIST} is missing from {[str(d) for d in dirs]}")
    public = eval_only_texts(Path(work) / "eval_only", print)
    gaps = sorted({"bfcl", "when2call_test", "flores200_eng_twi"} - set(public))
    if gaps:
        raise BuildStop(f"public evaluation-only texts unavailable: {gaps}")
    for name, texts in public.items():
        dec.add_texts(name, texts)
    return dec


def publish(out: Path, expected: str, hub) -> str:
    there = hub.files()
    if f"{hub.prefix}/manifest.json" in there:
        got = file_sha256(Path(hub.downloader(f"{hub.prefix}/manifest.json", str(out.parent / "_published"))))
        if got != expected:
            raise BuildStop(f"{hub.prefix}/ on the hub holds another mixture ({got[:12]}); it is never overwritten")
        return "already on the hub"
    if there:
        raise BuildStop(f"{hub.prefix}/ on the hub holds files without a manifest; nothing is written")
    hub.push(out, "rfc0006 frozen mixture mix_r6")
    return "uploaded"


def r6_hub(repo: str, sub: str):
    from drago_sft.data.session import Hub
    hub = Hub(repo, sub)
    hub.prefix = f"{HUB_DIR}/{sub}"
    return hub


def build_and_publish(repo: str, expected: str, work: Path, unique_scope: str = "all", hub=None) -> str:
    """The notebook step: download the inputs, derive, require the expected manifest sha256, publish to sft/rfc0006/mix_r6/."""
    from drago_sft.data.session import HUB_PREFIX, Hub
    if len(expected or "") != 64:
        raise BuildStop("the expected mix_r6 manifest sha256 (64 hex characters) is missing")
    work = Path(work)
    dirs = {}
    for label, folder, names in (("a9", "mix_a9", A9_READ), ("mix31", "mix", MIX31_READ), ("b1a", "b1a", B1A_READ)):
        for name in ("manifest.json",) + names:
            C5._download(repo, f"{HUB_PREFIX}/{folder}/{name}", work / f"{label}_dl")
        dirs[label] = work / f"{label}_dl" / HUB_PREFIX / folder
    tk = load_tokenizer(C5._download(repo, TOKENIZER_PATH, work / "tok"))
    rated = C5._download(repo, f"{HUB_PREFIX}/inputs/rated_items.json", work / "inputs_dl")
    Hub(repo, "inputs").pull(work / "lists_base", "blocklists/")
    over = r6_hub(repo, "inputs")
    over.pull(work / "lists_r6", "blocklists/")
    lists = [d for d in (work / "lists_base" / "blocklists", work / "lists_r6" / "blocklists") if d.is_dir()]
    out = work / "mix_r6_build"
    report = derive(dirs["a9"], dirs["mix31"], dirs["b1a"], rated, decontaminator(lists, work), tk, out, unique_scope=unique_scope)
    sha = file_sha256(out / "manifest.json")
    print(f"[mix_r6] {json.dumps({k: report[k] for k in ('counts', 'items', 'tokens_per_epoch', 'duplicate_target_items', 'unique_scope')})}", flush=True)
    print(f"[mix_r6] quarter check {(out / 'quarter.json').read_text(encoding='utf-8')}", flush=True)
    print(f"[mix_r6] manifest sha256 {sha}", flush=True)
    if sha != expected:
        raise BuildStop(f"mix_r6 manifest sha256 {sha} is not the expected {expected}: nothing is uploaded or trained")
    print(f"[mix_r6] {publish(out, expected, hub or r6_hub(repo, MIX_R6_PATH))}", flush=True)
    return sha


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for name in ("--a9", "--mix31", "--b1a", "--rated", "--tokenizer", "--work", "--out"):
        ap.add_argument(name, required=True)
    ap.add_argument("--blocklists", action="append", required=True, help="repeat: later folders are laid over earlier ones")
    ap.add_argument("--unique-scope", choices=UNIQUE_SCOPES, default="all")
    a = ap.parse_args(argv)
    tk = load_tokenizer(a.tokenizer)
    try:
        report = derive(a.a9, a.mix31, a.b1a, a.rated, decontaminator(a.blocklists, a.work), tk, a.out, unique_scope=a.unique_scope)
    except BuildStop as e:
        if hasattr(e, "report"):
            print(json.dumps({k: v for k, v in e.report.items() if k != "blocklist_digests"}, indent=1, ensure_ascii=False))
            print("quarter", json.dumps(quarter(e.records, e.replay, tk)))
        print(e)
        return 3
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print((Path(a.out) / "quarter.json").read_text(encoding="utf-8"))
    print("manifest sha256", file_sha256(Path(a.out) / "manifest.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

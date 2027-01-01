"""RFC-0005 ADDENDUM-10 R1: the chat-only mixture mix_c5, derived from the frozen mix_a9 files alone. CPU only.

    python -m drago_sft.mix_c5 --src <mix_a9 folder> --tokenizer tokenizer.json --out <folder>          # local dry run
    (the B3 chat notebook calls build_and_publish through drago_sft.run_block --block b3chat)

en_chat, twi_chat, cs_chat lines are copied byte for byte; the tool strata are dropped; whole EN chat items go in the ADDENDUM-6 R3 step C
hash order until Twi+CS is at least 0.22 of the chat tokens (stop over 25%); P1 replay is, per epoch and per replay group (English
stratum, Akan), the leading documents of mix_a9's draw order up to 8.0% of that epoch's tokens. The dev files are copied unchanged.

The manifest holds no time, host or bundle field, so every machine gets the same manifest sha256 from the same inputs: "files" lists
sha256 of file bytes, "content" the sha256 of the uncompressed mixture lines and of the replay arrays (compressor-independent)."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .addendum5 import BuildStop
from .assemble import (A6_SALT_C, CHAT_SHORT_SHARE, CHAT_SHORT_TOKENS, A9_CAP, MIX_SEED, P1_SHARE, TOKENIZER_PATH, TOKENIZER_SHA256,
                       load_tokenizer, render_len, reply_tokens, replay_share_check, unique_twi_targets)
from .data.common import file_sha256, stable_hash

MIX_A9_MANIFEST_SHA = "1e3692c38d63553457933a96972be9f338e37a54c91d153785d2f5b606dab46f"
MIX_C5_PATH = "mix_c5"
CHAT_STRATA = ("en_chat", "twi_chat", "cs_chat")
TWI_CS = ("twi_chat", "cs_chat")
COPIED = ("dev.jsonl.gz", "dev_chat.jsonl.gz", "dev_frozen.json")
READ = ("build_report.json", "mixture.jsonl.gz", "replay.npz") + COPIED
TWI_FLOOR, TWI_CEILING, EN_MAX_REMOVED, EPOCHS = 0.22, 0.35, 0.25, 2
REPLAY_KEYS = ("tokens", "lens", "tagged", "akan", "epoch")
STEP_TOKENS = 32 * 2048
UNDER_12K_REASON = "ADDENDUM-10 R1 chat-only Twi+CS floor"
TOOL_NA = "N/A (no tool items)"
AMENDMENT = ("RFC-0005-ADDENDUM-10 (2026-12-29, after B2 repeat FAIL B2-c 44/50, before any chat-only build, B3 or acceptance generation): "
             "cut 5 as written; mix_c5 = en_chat/twi_chat/cs_chat of mix_a9 byte-identical + P1 replay 8% (prefix of mix_a9 replay order), "
             "all tool strata dropped, no new data, no reuse; Twi+CS 0.22-0.35 applied literally over chat-only conversation tokens, met only "
             "by removing whole EN chat items in A6 R3 stable_hash order (stop if > 25% removed -> cut 6); cap 230, 2 epochs; dev 600 "
             "unscored; ids 9-12 re-init, 13-16 bit-identical to base; batch 65,536 tokens; LR 3e-5/1e-4/2e-4 seed 1301; baseline, B4 and "
             "further B2 dropped; B3 dev rule = val rise <= 3% and B2-c bar >= 48/50 end-of-turn, pick max, ties lower LR, none eligible -> "
             "no model of record -> cut 6; runs: A B3 (launch by 30 Dec 18:00, MoR by 30 Dec 23:59), B B5 S1-S5 + B7; name Drago-138M-chat; "
             "T1-T4 not tested; label working chat model only; no threshold, seal or set changed.")
NOTE1 = "RFC-0005-ADDENDUM-10-NOTE-1 (2026-12-29, after the mix_c5 CPU dry run P5 FAIL (replay q2 -11.5%), before Run A): interleave by cumulative tokens accepted as the RFC 4.8 reading for chat-only B3 only (P5 and ±10% unchanged); replay per group in its own draw order (confirmed); replay overshoot 8.30/9.16% rejected, rebuild with a per-group nearest-to-quota stop, each epoch's replay share 7.2-8.8% else stop, new expected sha recorded before Run A, fallback to 1fdc0ec3 with the overshoot reported if not recorded by 2026-12-30 12:00; EN replay strata reported under the ADDENDUM-3 2x stop, sub-document quotas not gated; ids 13-16 frozen against gradient AND weight decay, rows byte-identical at the end or the run is not eligible; dev chat seeds as in B2; no threshold changed."
REPLAY_BAND = (0.072, 0.088)          # NOTE-1 N2.2: each epoch's replay share of the epoch's tokens, else stop
GATE_MIN_QUOTA = 2048                 # NOTE-1 N2.3: an English stratum with a smaller per-epoch quota is reported, not gated


def nearest_prefix(docs, lens, quota: float) -> tuple[list[int], int]:
    """NOTE-1 N2.2: documents in draw order while the total stays at or under the quota, then the next one only if that brings the
    total strictly closer to the quota; never the one after it."""
    taken, got = [], 0
    for i in docs:
        n = int(lens[i])
        if got + n > quota:
            if got + n - quota < quota - got:
                taken.append(i)
                got += n
            break
        taken.append(i)
        got += n
    return taken, got


def array_digest(arrays) -> str:
    """sha256 over name, dtype, shape and bytes of the replay arrays."""
    h = hashlib.sha256()
    for k in REPLAY_KEYS:
        a = np.ascontiguousarray(arrays[k])
        h.update(f"{k}:{a.dtype.str}:{a.shape};".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def content_sha(path: Path) -> str:
    """The "content" sha256 of a manifest entry: uncompressed bytes of a .gz file, the arrays of a .npz file."""
    path = Path(path)
    if path.name.endswith(".npz"):
        with np.load(path) as z:
            return array_digest(z)
    with gzip.open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_source(src: Path, pin: str) -> dict:
    if file_sha256(src / "manifest.json") != pin:
        raise BuildStop(f"{src}: the manifest is not the frozen mix_a9 ({pin[:12]})")
    files = json.loads((src / "manifest.json").read_text(encoding="utf-8"))["files"]
    for name in READ:
        if not (src / name).is_file() or file_sha256(src / name) != files[name]["sha256"]:
            raise BuildStop(f"mix_a9/{name}: missing or its sha256 differs from the mix_a9 manifest")
    return files


def trim_en(records: list[dict], lengths: dict[str, int], floor: float = TWI_FLOOR, max_removed: float = EN_MAX_REMOVED) -> set[str]:
    """R1 rule 2: ids of the EN chat items removed, in descending stable_hash("a6-en-chat-c") order, stopping at the first item that
    brings the Twi+CS share of the chat tokens to the floor. BuildStop if that takes more than `max_removed` of the EN chat items."""
    twi = sum(lengths[r["id"]] for r in records if r["stratum"] in TWI_CS)
    total = sum(lengths[r["id"]] for r in records)
    en = sorted((r for r in records if r["stratum"] == "en_chat"), key=lambda r: stable_hash(A6_SALT_C, MIX_SEED, r["id"]), reverse=True)
    limit = max_removed * len(en)
    gone: set[str] = set()
    for r in en:
        if twi / total >= floor:
            break
        if len(gone) + 1 > limit:
            raise BuildStop(f"ADDENDUM-10 R1 STOP: Twi+CS share {twi / total:.4f} would need more than {max_removed:.0%} of the {len(en)} "
                            "EN chat items removed: no B3, cut 6")
        gone.add(r["id"])
        total -= lengths[r["id"]]
    if twi / total < floor:
        raise BuildStop(f"ADDENDUM-10 R1 STOP: Twi+CS share {twi / total:.4f} is under {floor}")
    return gone


def cut_replay(data: dict, a9_replay: dict, conv_tokens: int) -> tuple[dict, dict]:
    """R1 rule 4. mix_a9's replay is stored group by group (English strata in sorted order, then Akan), epoch by epoch inside a group;
    the stratum boundaries are recovered from mix_a9's per-epoch token table (an exact match is required). Each group of each epoch
    keeps its leading documents up to the one nearest to its quota (ADDENDUM-10-NOTE-1). BuildStop if an epoch's replay share leaves
    7.2-8.8%, or an English stratum with a quota of 2,048 tokens or more misses twice the ADDENDUM-3 tolerance in an epoch."""
    lens, akan, epoch = data["lens"], data["akan"], data["epoch"]
    by_epoch = a9_replay["en_strata_by_epoch"]
    per_epoch = round(conv_tokens * P1_SHARE / (1 - P1_SHARE))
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
            taken, got = nearest_prefix(docs, lens, quota)
            keep[taken] = True
            tot["akan" if name == "akan" else "en"] += got
            if name != "akan":
                en_tokens[name] += got
                mine[name], quotas[name] = got, quota
        table, _ = replay_share_check(mine, plan, factor=2.0)
        for s, row in table.items():
            row.update(quota_tokens=round(quotas[s], 1), gated=quotas[s] >= GATE_MIN_QUOTA)
            if row["gated"] and not row["ok"]:
                failures.append(f"epoch {e}: {s} replay share {row['replay_share']:.4f} vs plan {row['plan_share']:.4f} (over 2x tolerance)")
        by_epoch_check[str(e)] = table
        n = tot["en"] + tot["akan"]
        if not REPLAY_BAND[0] <= n / (n + conv_tokens) <= REPLAY_BAND[1]:
            failures.append(f"epoch {e}: replay share {n / (n + conv_tokens):.4f} outside {REPLAY_BAND[0]}-{REPLAY_BAND[1]}")
        out_epochs[str(e)] = {"tokens": n, "en_tokens": tot["en"], "akan_tokens": tot["akan"], "docs": int(keep[idx].sum()),
                              "share_of_epoch_tokens": round(n / (n + conv_tokens), 6), "akan_token_share": round(tot["akan"] / n, 6)}
    if failures:
        raise BuildStop("ADDENDUM-10-NOTE-1 replay STOP: " + "; ".join(failures))
    at = np.cumsum(lens) - lens
    cut = {"tokens": np.concatenate([data["tokens"][at[i]:at[i] + lens[i]] for i in np.flatnonzero(keep)]),
           **{k: data[k][keep] for k in ("lens", "tagged", "akan", "epoch")}}
    table, bad = replay_share_check(en_tokens, plan)
    return cut, {"target_tokens_per_epoch": per_epoch, "share": P1_SHARE, "docs": int(keep.sum()), "epochs": out_epochs,
                 "longest_document_tokens": int(cut["lens"].max()), "en_strata_check": table, "en_strata_misses": bad,
                 "en_strata_by_epoch": by_epoch_check, "epoch_share_band": list(REPLAY_BAND),
                 "rule": "per epoch and group, leading documents of mix_a9's draw order to the one nearest the quota; each document once"}


def _write_json(path: Path, obj) -> None:
    path.write_bytes((json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))


def derive(src: str | Path, out: str | Path, tk, pin: str = MIX_A9_MANIFEST_SHA) -> dict:
    """mix_a9 folder -> mix_c5 folder. Returns the build report; raises BuildStop (nothing usable is written) on any failed check."""
    src, out = Path(src), Path(out)
    src_files = check_source(src, pin)
    a9 = json.loads((src / "build_report.json").read_text(encoding="utf-8"))
    with gzip.open(src / "mixture.jsonl.gz", "rb") as f:
        lines = [x for x in f.read().split(b"\n") if x.strip()]
    pairs = [(x, r) for x, r in ((x, json.loads(x)) for x in lines) if r["stratum"] in CHAT_STRATA]
    records = [r for _, r in pairs]
    lengths = {r["id"]: render_len(r, tk) for r in records}
    if len(lengths) != len(records):
        raise BuildStop("duplicate item ids")

    def stats(recs):
        items = {s: sum(r["stratum"] == s for r in recs) for s in CHAT_STRATA}
        tokens = {s: sum(lengths[r["id"]] for r in recs if r["stratum"] == s) for s in CHAT_STRATA}
        return items, tokens, (tokens["twi_chat"] + tokens["cs_chat"]) / sum(tokens.values())

    items0, tokens0, share0 = stats(records)
    gone = trim_en(records, lengths)
    pairs = [(x, r) for x, r in pairs if r["id"] not in gone]
    records = [r for _, r in pairs]
    items, tokens, share = stats(records)
    conv = sum(tokens.values())
    with np.load(src / "replay.npz") as z:
        replay, rrep = cut_replay({k: z[k] for k in REPLAY_KEYS}, a9["replay"], conv)

    content_replies = [len(tk.encode(m["content"], add_special_tokens=False).ids) for r in records for m in r["messages"]
                       if m["role"] == "assistant" and "content" in m]
    short = sum(n <= CHAT_SHORT_TOKENS for n in content_replies) / len(content_replies)
    reply = {s: sorted(n for r in records if r["stratum"] == s for n in reply_tokens(r, tk)) for s in CHAT_STRATA}
    reply_stats = {s: {"replies": len(v), "max": v[-1], "p95": v[-(-95 * len(v) // 100) - 1]} for s, v in reply.items()}
    dup = unique_twi_targets({s: [r for r in records if r["stratum"] == s] for s in TWI_CS}, tk)
    failures = []
    if not TWI_FLOOR <= share <= TWI_CEILING:
        failures.append(f"Twi+CS token share {share:.4f} outside {TWI_FLOOR}-{TWI_CEILING}")
    if short < CHAT_SHORT_SHARE:
        failures.append(f"chat replies <= 300 tokens {short:.3f} < {CHAT_SHORT_SHARE}")
    if max(v["max"] for v in reply_stats.values()) > A9_CAP:
        failures.append(f"a reply is over the {A9_CAP}-token cap")
    if dup:
        failures.append(f"{dup} repeated Twi/CS targets")
    if any(r.get("tools") or any("tool_call" in m or m["role"] == "tool" for m in r["messages"]) for r in records):
        failures.append("tool content in a chat item")
    if a9["residual_hits"] != 0 or a9["failures"]:
        failures.append("mix_a9 has residual hits or failures: they cannot be inherited")
    if any(not (r.get("provenance") or {}).get("licence") or not r["provenance"].get("source") for r in records):
        failures.append("an item has no provenance record")
    if failures:
        raise BuildStop("ADDENDUM-10 BUILD STOP: " + "; ".join(failures))

    prov: dict[str, dict] = {}
    for r in records:
        p = r["provenance"]
        d = prov.setdefault(p["source"], {"revision": p.get("revision"), "licence": p["licence"], "items": 0, "mt_nllb_items": 0})
        d["items"] += 1
        d["mt_nllb_items"] += bool(p.get("mt_nllb"))
    n_replay = {e: v["tokens"] for e, v in rrep["epochs"].items()}
    per_epoch = {e: conv + n for e, n in n_replay.items()}
    under = items["en_chat"] < 12_000
    a10 = {"amendment": AMENDMENT,
           "items": dict(items, p1_replay_docs=rrep["docs"]),
           "tokens_per_epoch": dict(tokens, p1_replay=n_replay),
           "en_chat_items_before": items0["en_chat"], "en_chat_items_removed": len(gone),
           "en_chat_removed_fraction": round(len(gone) / items0["en_chat"], 6), "en_chat_removed_fraction_limit": EN_MAX_REMOVED,
           "en_chat_tokens_removed": tokens0["en_chat"] - tokens["en_chat"],
           "en_chat_under_rfc10_12k": under, "en_chat_under_rfc10_12k_reason": UNDER_12K_REASON if under else None,
           "conversation_tokens_per_epoch": conv, "twi_cs_token_share_before": share0, "twi_cs_token_share": share,
           "chat_replies_le_300_share": short, "reply_tokens": reply_stats,
           "view_counts": {"chat_items": EPOCHS, "replay_documents": 1},
           "tool_share_checks": {k: TOOL_NA for k in ("nocall_share_en", "nocall_share_twi_cs", "multi_turn_share", "sequential_share",
                                                       "error_share_of_call_items", "schema_count")},
           "residual_decontamination": "inherited: every item is byte-identical to an item of mix_a9, whose residual hits are 0",
           "step_projection": {"tokens_per_step": STEP_TOKENS, "tokens_per_epoch": per_epoch,
                               "steps_full_packing": sum(math.ceil(n / STEP_TOKENS) for n in per_epoch.values())},
           "dev": "the 600-item dev set is frozen, copied unchanged and not scored"}
    report = {"addendum10_note1": NOTE1, "seed": MIX_SEED, "mt_mode": a9["mt_mode"], "rated_excluded": a9["rated_excluded"], "residual_hits": 0,
              "sft_lists": a9["sft_lists"], "decontam_gaps": a9.get("decontam_gaps"), "blocklists": a9["blocklists"],
              "provenance": prov, "failures": [], "shares": {"items": items, "tokens": tokens, "twi_cs_token_share": share},
              "replay": rrep, "tokenizer_sha256": TOKENIZER_SHA256, "source_manifest_sha256": pin,
              "dev_frozen": a9["dev_frozen"], "addendum10": a10}

    out.mkdir(parents=True, exist_ok=True)
    blob = b"".join(x + b"\n" for x, _ in pairs)
    with open(out / "mixture.jsonl.gz", "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
        f.write(blob)
    np.savez(out / "replay.npz", **replay)
    for name in COPIED:
        (out / name).write_bytes((src / name).read_bytes())
    _write_json(out / "build_report.json", report)
    manifest = {"block": MIX_C5_PATH, "rfc": "RFC-0005", "amendment": "RFC-0005-ADDENDUM-10 + NOTE-1", "status": "frozen",
                "source_manifest_sha256": pin,
                "files": {n: {"sha256": file_sha256(out / n)} for n in COPIED + ("build_report.json",)},
                "content": {"mixture.jsonl.gz": hashlib.sha256(blob).hexdigest(), "replay.npz": array_digest(replay)}}
    if any(manifest["files"][n]["sha256"] != src_files[n]["sha256"] for n in COPIED):
        raise BuildStop("a dev file changed while it was copied")
    _write_json(out / "manifest.json", manifest)
    _write_json(out / "addendum10_quarter.json", quarter(records, replay, tk))        # reported, not part of the manifest
    return report


def quarter(records: list[dict], replay: dict, tk, seed: int = MIX_SEED) -> dict:
    """RFC 4.8 quarter check on the trainer's own schedule (seed 1301, 32 windows per step); printed again by the trainer as P5."""
    from . import packing as P
    from .train import build_schedule, load_config, steps_of
    cfg = load_config()
    block = cfg["blocks"]["b3chat"]
    step_windows, cfg = block["step_windows"], dict(cfg, interleave=block["interleave"])
    segs, epochs = build_schedule(records, replay, tk, seed, cfg)
    windows = [w for s in steps_of(epochs, step_windows) for w in s]
    ok, table = P.quarter_check(windows, segs, step_windows)
    views = P.view_counts([w for e in epochs for w in e], segs)
    return {"interleave": cfg["interleave"], "ok": ok, "strata": table, "steps": len(windows) // step_windows, "windows_per_epoch": [len(e) for e in epochs],
            "fill_ratio": [round(P.fill_ratio(e, segs, cfg["seq_len"]), 4) for e in epochs], "max_views": max(views.values())}


def _download(repo: str, path: str, dest: Path, tries: int = 10) -> Path:
    from huggingface_hub import hf_hub_download
    for k in range(tries):
        try:
            return Path(hf_hub_download(repo, path, repo_type="dataset", local_dir=str(dest)))
        except Exception as e:  # noqa: BLE001  (partial downloads resume)
            if k == tries - 1:
                raise
            print(f"[mix_c5] download of {path} failed ({type(e).__name__}), retry", flush=True)
            time.sleep(10)


def publish(out: Path, expected: str, hub) -> str:
    """Write-once upload of the derived folder. A frozen mix_c5 with the expected manifest is left as it is (a re-run)."""
    there = hub.files()
    if f"{hub.prefix}/manifest.json" in there:
        got = file_sha256(Path(hub.downloader(f"{hub.prefix}/manifest.json", str(out.parent / "_published"))))
        if got != expected:
            raise BuildStop(f"{hub.prefix}/ on the hub holds another mixture ({got[:12]}); it is never overwritten")
        return "already on the hub"
    if there:
        raise BuildStop(f"{hub.prefix}/ on the hub holds files without a manifest; nothing is written")
    hub.push(out, "rfc0005 frozen chat-only mixture mix_c5")
    return "uploaded"


def build_and_publish(repo: str, expected: str, work: Path, hub=None) -> str:
    """The notebook step: download mix_a9, derive, require the expected manifest sha256, publish to sft/rfc0005/v2/mix_c5/."""
    from .data.session import HUB_PREFIX, Hub
    if len(expected or "") != 64:
        raise BuildStop("the expected mix_c5 manifest sha256 (64 hex characters) is missing")
    work = Path(work)
    for name in ("manifest.json",) + READ:
        got = _download(repo, f"{HUB_PREFIX}/mix_a9/{name}", work / "a9_dl")
    src = got.parent
    tk = load_tokenizer(_download(repo, TOKENIZER_PATH, work / "tok"))
    out = work / "mix_c5_build"
    report = derive(src, out, tk)
    sha = file_sha256(out / "manifest.json")
    print(f"[mix_c5] {json.dumps({k: v for k, v in report['addendum10'].items() if k != 'amendment'})}", flush=True)
    print(f"[mix_c5] quarter check {json.dumps(json.loads((out / 'addendum10_quarter.json').read_text(encoding='utf-8')))}", flush=True)
    print(f"[mix_c5] manifest sha256 {sha}", flush=True)
    if sha != expected:
        raise BuildStop(f"mix_c5 manifest sha256 {sha} is not the expected {expected}: nothing is uploaded or trained")
    print(f"[mix_c5] {publish(out, expected, hub or Hub(repo, MIX_C5_PATH))}", flush=True)
    return sha


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="local mix_a9 folder")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    report = derive(a.src, a.out, load_tokenizer(a.tokenizer))
    print(json.dumps(report["addendum10"], indent=1, ensure_ascii=False))
    print(json.dumps(report["replay"], indent=1))
    print((Path(a.out) / "addendum10_quarter.json").read_text(encoding="utf-8"))
    print("manifest sha256", file_sha256(Path(a.out) / "manifest.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

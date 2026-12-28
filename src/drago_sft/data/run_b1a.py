"""B1a on Kaggle (run as `python -m drago_sft.data.run_b1a`): pool build (CPU: public sets + generator + dev split), then NLLB
en -> twi_Latn on every GPU. Self-stops, resumes from the hub, writes the MT item list for the statistician's 200-item draw."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .common import (PINS, Drop, check_record, file_sha256, load_counter, read_jsonl, write_jsonl)
from .devfix import repair_dev, stratum_of, topup_twi_no
from .mt import derive
from .pool import build_pools, mix_class
from .session import HUB_PREFIX, Deadline, Hub, send_block, write_manifest

CHUNK = 256
BATCH_TOKENS = 3500
TOKENIZER_PATH = "tokenizer/v0/vocab=40960/tokenizer.json"
GROUPS = {"dev_src_twi": "dev_twi", "dev_src_cs": "dev_cs"}
SOURCES = {"dev_twi": "dev_twi", "dev_cs": "dev_cs", "src_twi_tool": "twi_tool", "src_cs_tool": "cs_tool", "src_twi_chat": "twi_chat", "src_cs_chat": "cs_chat"}
TOPUP_FILE = "dev_twi_topup.jsonl.gz"
DEV_NEED = {"twi": {"call": 97, "no": 30, "clarify": 23}, "cs": {"call": 98, "no": 30, "clarify": 22}}


def work_list(pool_dir: Path) -> list[tuple[str, dict]]:
    """Dev sources first, then the four training strata interleaved by fraction, so a time stop leaves proportional coverage."""
    dev, rest = [], []
    for fname, stratum in SOURCES.items():
        recs = read_jsonl(pool_dir / f"{fname}.jsonl.gz")
        for i, r in enumerate(recs):
            (dev if stratum.startswith("dev") else rest).append(((i + 0.5) / len(recs), stratum, r))
    return [(s, r) for part in (dev, rest) for _, s, r in sorted(part, key=lambda x: (x[0], x[1]))]


def work_chunks(pool_dir: Path) -> list[list[tuple[str, dict]]]:
    """The original chunks, unchanged, then the dev top-up (if built) as further chunk numbers."""
    work = work_list(pool_dir)
    chunks = [work[a: a + CHUNK] for a in range(0, len(work), CHUNK)]
    if (pool_dir / TOPUP_FILE).exists():
        top = [("dev_twi", r) for r in read_jsonl(pool_dir / TOPUP_FILE)]
        chunks += [top[a: a + CHUNK] for a in range(0, len(top), CHUNK)]
    return chunks


def build_topup(out: Path, n: int, count) -> dict:
    """Writes pool/dev_twi_topup.jsonl.gz (dev only; it reuses existing dev tool lists, so no training item can be affected)."""
    pool = out / "pool"
    sources = [r for name in ("dev_en", "dev_twi", "dev_cs") for r in read_jsonl(pool / f"{name}.jsonl.gz")]
    recs, report = topup_twi_no(n, sources, count)
    write_jsonl(pool / TOPUP_FILE, recs)
    (pool / "dev_topup_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def process_chunk(items: list[tuple[str, dict]], translate, normalise, seg_count, count) -> dict:
    mapped = [(("cs_dev" if s == "dev_cs" else s), r) for s, r in items]
    recs, rows, drops = derive(mapped, translate, normalise, seg_count)
    keep, ids = [], set()
    for rec in recs:
        stratum = stratum_of(rec)
        try:
            if rec["kind"] == "chat" and any(count(m["content"]) > 600 for m in rec["messages"] if m["role"] == "assistant"):
                raise Drop("reply_over_600")
            check_record(rec, count)
        except Drop as e:
            d = drops.setdefault(stratum, {})
            d[str(e)] = d.get(str(e), 0) + 1
            continue
        rec["meta"]["stratum"] = stratum
        keep.append(rec)
        ids.add(rec["id"])
    by_id = {r["id"]: r["meta"]["stratum"] for r in keep}
    rows = [dict(r, stratum=by_id[r["item_id"]]) for r in rows if r["item_id"] in ids]
    tried: dict = {}
    for s, _ in items:
        tried[s] = tried.get(s, 0) + 1
    return {"records": keep, "items": rows, "drops": drops, "tried": tried}


def nllb_translator(num_beams: int):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    pin = PINS["nllb"]
    tok = AutoTokenizer.from_pretrained(pin["repo"], revision=pin["revision"], src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(pin["repo"], revision=pin["revision"], torch_dtype=torch.float16).cuda().eval()
    bos = tok.convert_tokens_to_ids("twi_Latn")
    if bos is None or bos == tok.unk_token_id:
        raise RuntimeError("twi_Latn is not a language token of this tokenizer")
    count = lambda s: len(tok.encode(s, add_special_tokens=False))

    def translate(texts: list[str]) -> list[str]:
        out, a = [], 0
        while a < len(texts):
            lens, b = [], a
            while b < len(texts) and b - a < 64:
                lens.append(count(texts[b]) + 2)
                if b > a and max(lens) * len(lens) > BATCH_TOKENS:
                    lens.pop()
                    break
                b += 1
            enc = tok(texts[a:b], return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
            with torch.inference_mode():
                y = model.generate(**enc, forced_bos_token_id=bos, num_beams=num_beams, max_new_tokens=min(400, 2 * enc["input_ids"].shape[1] + 20))
            out += tok.batch_decode(y, skip_special_tokens=True)
            a = b
        return out
    return translate, count


def worker(a) -> int:
    from drago_data.normalize import Normalizer
    out = Path(a.out)
    deadline = Deadline(a.start, a.max_hours)
    norm = Normalizer()
    normalise = lambda s: norm.normalize_text(s, True)
    count, _ = load_counter(out / "tokenizer.json" if (out / "tokenizer.json").exists() else None)
    translate, seg_count = nllb_translator(a.beams)
    work = work_chunks(out / "pool")
    longest = 0.0
    for k in range(a.rank, len(work), a.nworkers):
        path = out / "mt" / "chunks" / f"chunk_{k:04d}.jsonl.gz"
        if path.exists():
            continue
        if deadline.left() < 240 + 1.3 * longest:
            print(f"[mt {a.rank}] self-stop before chunk {k}", flush=True)
            break
        t = time.time()
        res = process_chunk(work[k], translate, normalise, seg_count, count)
        write_jsonl(path, [res])
        longest = max(longest, time.time() - t)
        print(f"[mt {a.rank}] chunk {k}: {len(res['records'])}/{sum(res['tried'].values())} kept, {time.time() - t:.0f} s, drops {res['drops']}", flush=True)
        if k == a.rank:
            for row in res["items"][:3]:
                print(json.dumps(row, ensure_ascii=False)[:600], flush=True)
    return 0


def assemble(out: Path) -> dict:
    records: dict[str, list] = {}
    items, drops, tried, unchanged = [], {}, {}, {}
    for p in sorted((out / "mt" / "chunks").glob("chunk_*.jsonl.gz")):
        res = read_jsonl(p)[0]
        for r in res["records"]:
            r["meta"]["stratum"] = stratum_of(r)          # the stored label of a dev record can be wrong (duplicate ids)
            records.setdefault(r["meta"]["stratum"], []).append(r)
            if r["meta"].get("free_unchanged"):
                unchanged[r["meta"]["stratum"]] = unchanged.get(r["meta"]["stratum"], 0) + r["meta"]["free_unchanged"]
        items += res["items"]
        for s, d in res["drops"].items():
            s = "dev_cs" if s == "cs_dev" else s
            for k, v in d.items():
                drops.setdefault(s, {})[k] = drops.get(s, {}).get(k, 0) + v
        for s, v in res["tried"].items():
            tried[s] = tried.get(s, 0) + v
    mt_dir = out / "mt"
    for s in ("twi_tool", "cs_tool", "twi_chat", "cs_chat"):
        write_jsonl(mt_dir / f"{s}.jsonl.gz", records.get(s, []))
    write_jsonl(mt_dir / "mt_items.jsonl.gz", [r for r in items if r["split"] == "train"])
    # every translated dev record is written (spares included): the assembly caps at DEV_NEED after its own removals
    dev = read_jsonl(out / "pool" / "dev_en.jsonl.gz") + records.get("dev_twi", []) + records.get("dev_cs", [])
    cs_sources = read_jsonl(out / "pool" / "dev_cs.jsonl.gz") if records.get("dev_cs") else []
    dev, repaired = repair_dev(dev, cs_sources)
    short, available, capped = {}, {}, sum(r["lang"] == "en" for r in dev)
    for group, need in DEV_NEED.items():
        have = {"call": 0, "no": 0, "clarify": 0}
        for r in dev:
            if r["lang"] == group:
                have[mix_class(r)] += 1
        available[group] = have
        capped += sum(min(have[k], need[k]) for k in need)
        short[group] = {k: need[k] - have[k] for k in need if have[k] < need[k]}
    write_jsonl(mt_dir / "dev.jsonl.gz", dev)
    yields = {s: round(len(records.get(s, [])) / tried[s], 3) for s in tried}
    report = {"accepted": {s: len(v) for s, v in records.items()}, "tried": tried, "yield": yields, "drops": drops,
              "free_text_values_unchanged": unchanged,
              "mt_train_items": sum(r["split"] == "train" for r in items), "dev_total": capped, "dev_available": available,
              "dev_shortfall": short, "dev_repair": repaired}
    (mt_dir / "mt_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hub-repo")
    ap.add_argument("--raw", default="/kaggle/tmp/raw")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--max-hours", type=float, default=3.0)
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--no-xlam", action="store_true")
    ap.add_argument("--dev-topup-twi-no", type=int, default=0, help="add this many fresh Twi no-call dev sources (0 = off)")
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--bundle-sha", default="")
    a = ap.parse_args(argv)
    a.start = a.start or time.time()
    if a.rank is not None:
        return worker(a)

    deadline = Deadline(a.start, a.max_hours)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hub = Hub(a.hub_repo, "b1a")
    print("resumed from hub:", hub.pull(out, "pool/"), "pool files,", hub.pull(out, "mt/chunks/"), "MT chunks", flush=True)
    if not (out / "pool" / "pool_report.json").exists():
        from huggingface_hub import hf_hub_download
        try:
            tk = Path(hf_hub_download(repo_id=a.hub_repo, repo_type="dataset", filename=TOKENIZER_PATH, token=os.environ.get("HF_TOKEN")))
            (out / "tokenizer.json").write_bytes(tk.read_bytes())
        except Exception as e:
            print("Drago tokenizer not available, using the byte estimate:", type(e).__name__)
        count, name = load_counter(out / "tokenizer.json" if (out / "tokenizer.json").exists() else None)
        report = build_pools(out / "pool", Path(a.raw), count, name, use_xlam=not a.no_xlam)
        (out / "pool" / "pool_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        write_manifest(out, "b1a", {"status": "pool built", "bundle_sha256": a.bundle_sha, "gpu_hours": deadline.hours_used()})
        hub.push(out, "b1a EN pools and dev sources")
    elif not (out / "tokenizer.json").exists():
        hub.pull(out, "tokenizer.json")
    pool_report = json.loads((out / "pool" / "pool_report.json").read_text(encoding="utf-8"))
    if a.dev_topup_twi_no and not (out / "pool" / TOPUP_FILE).exists():
        count, _ = load_counter(out / "tokenizer.json" if (out / "tokenizer.json").exists() else None)
        print("dev top-up:", build_topup(out, a.dev_topup_twi_no, count), flush=True)
        hub.push(out, "b1a Twi no-call dev top-up sources")

    try:
        import torch
        ngpu = torch.cuda.device_count()
    except ImportError:
        ngpu = 0
    status, report, codes = "pool only (no GPU): run again with GPU T4 x2 for the translation", {}, []
    if ngpu:
        args = [sys.executable, "-m", "drago_sft.data.run_b1a", "--out", str(out), "--start", str(a.start), "--max-hours", str(a.max_hours),
                "--beams", str(a.beams), "--nworkers", str(ngpu)]
        procs = [subprocess.Popen(args + ["--rank", str(r)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(r))) for r in range(ngpu)]
        last = time.time()
        while any(p.poll() is None for p in procs):
            time.sleep(20)
            if deadline.left() < -600:                 # hard stop for a hung worker
                for p in procs:
                    p.kill()
            if time.time() - last > 900:
                hub.push(out, "b1a MT chunks (in progress)")
                last = time.time()
        codes = [p.wait() for p in procs]
    done = len(list((out / "mt" / "chunks").glob("chunk_*.jsonl.gz")))
    if ngpu or done:                                   # a CPU session re-assembles finished chunks without translating
        report = assemble(out)
        total = len(work_chunks(out / "pool"))
        status = "complete" if done == total else f"partial: {done}/{total} chunks (worker exit codes {codes}); run again to continue"
    man = write_manifest(out, "b1a", {"status": status, "bundle_sha256": a.bundle_sha, "gpu_hours": deadline.hours_used(), "num_beams": a.beams,
                                      "nllb": {k: PINS["nllb"][k] for k in ("repo", "revision", "licence")},
                                      "cs_frames_sha256": file_sha256(Path(__file__).with_name("cs_frames.json")), "cs_frames_status": "unchecked draft"})
    hub.push(out, "b1a manifest and outputs")
    lines = [f"skipped sources: {pool_report['skipped_sources']}",
             f"toucan: not loaded ({pool_report['toucan']['note']}); programmatic per role: {pool_report['programmatic_per_role']}",
             f"EN chat: {pool_report['en_chat']}; distinct public EN schemas: {pool_report['schemas_distinct_public_en']}",
             "public tool accepted: " + ", ".join(f"{k} {v['accepted']}" for k, v in pool_report["sources"].items()),
             f"MT accepted: {report.get('accepted')}", f"MT yield: {report.get('yield')}", f"dev total: {report.get('dev_total')} shortfall: {report.get('dev_shortfall')}",
             f"dev available: {report.get('dev_available')}; repair: {report.get('dev_repair')}",
             f"statistician draw list: {HUB_PREFIX}/b1a/mt/mt_items.jsonl.gz ({report.get('mt_train_items', 0)} items)"]
    send_block(man, out, a.hub_repo, lines)
    return 0


if __name__ == "__main__":
    sys.exit(main())

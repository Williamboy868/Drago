"""The shard session: phases A (carve-out), B (held-out blocklists), C (training shards), D (manifests + report), resumable and multi-worker.

Hub layout (everything the step writes is under shards/<set>/, _state/shard_markers/<set>/ and new _blocklists/holdout_*.txt):
  shards/<set>/plan.json                         plan header (fingerprints); every session compares it with its own plan and refuses on a mismatch
  shards/<set>/heldout/<split>/<source>/<file>.u16 + .docs.jsonl   held-out token shards (untagged, val and test in separate files) + per-document metadata
  shards/<set>/blocklists_ready.json             the blocklist set (names + sha256) that EVERY training shard was filtered with
  shards/<set>/train/<stratum>-<batch>-<k>.u16 + .docs   training shards per stratum; train/manifest.json (loader format) is built at the end
  shards/<set>/reports/aggregates.json           aggregates only
  _state/shard_markers/<set>/carve/<file>.done.json    phase A, one per final file (held-out file list, 13-gram hashes, counts)
  _state/shard_markers/<set>/train/<batch>.done.json   phase C, one per batch: lists the shards of the batch; committed in the SAME commit as them
A shard is listed in the manifest only through its batch marker; the marker and its shards land in one hub commit, so a crash never leaves a listed half shard.
Passes over the data: see DESIGN.md (English pool: every file once in A; the sharded subset once more in C).
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np

from drago_data.config import CONFIG_DIR, load_yaml
from drago_data.decontam import HEADER_PREFIX, NORMALISER_VERSION, blocklist_name, load_blocklist
from drago_data.group_c import check_worker, commit_budget
from drago_data.tok import build
from drago_train.shards import write_docs_index, write_shard, sha256_file

from drago_train import heldout as ho_read

from . import heldout_audit, plan as planmod, report
from .config import fingerprint, output_fingerprint, print_fractions
from .work import Ctx, ctx_key, init_worker, process_file

EXIT_OK, EXIT_WAIT, EXIT_FAIL = 0, 3, 4


def _j(o: Any) -> bytes:
    return json.dumps(o, indent=1, sort_keys=True, ensure_ascii=False).encode("utf-8")


class Pacer:
    def __init__(self, min_gap_s: float, clock=time.time, sleep=time.sleep):
        self.gap, self.clock, self.sleep, self.last = min_gap_s, clock, sleep, None

    def wait(self) -> None:
        if self.last is not None:
            d = self.gap - (self.clock() - self.last)
            if d > 0:
                self.sleep(d)
        self.last = self.clock()


class Refuse(RuntimeError):
    """A condition under which the step must not write anything (wrong tokenizer, plan mismatch, blocklist set changed, hub nearly full)."""


class Session:
    def __init__(self, cfg: dict, hub: Any, work: str | Path, wid: int, n_workers: int, root: str | Path, max_hours: float = 11.0, procs: int | None = None,
                 log: Callable[[str], None] = print, clock=time.time, sleep=time.sleep, scan_only_local: str | Path | None = None, mp_context: Any = None):
        check_worker(n_workers, wid)
        self.cfg, self.hub, self.work, self.wid, self.n, self.root = cfg, hub, Path(work), wid, n_workers, Path(root)
        self.set = cfg["shard_set"]
        self.log, self.clock = log, clock
        self.t0 = clock()
        self.max_s = max_hours * 3600
        self.procs = int(procs or cfg["shards"]["procs"])
        self.out = self.work / "out"
        self.out.mkdir(parents=True, exist_ok=True)
        self.dcfg = load_yaml(self.root / "configs" / "data" / cfg["decontam"]["config"])
        self.pacer = Pacer(float(cfg["workers"]["commit_min_gap_s"]), clock, sleep)
        self.scan_only_local = scan_only_local or cfg["decontam"].get("scan_only_local")
        self.pool_ex: ProcessPoolExecutor | None = None
        self.pool_key: str | None = None
        self.mp_context = mp_context                  # None = platform default (fork on Linux, spawn on Windows/macOS); tests pass "spawn" too
        self.pools_built = 0
        self.exit = EXIT_OK
        self.remaining_work: list[str] = []
        self.fp = output_fingerprint(cfg, self.dcfg)

    # ---------------------------------------------------------------------------------------------------- small helpers
    def left_s(self) -> float:
        return self.max_s - (self.clock() - self.t0)

    def mk(self, kind: str) -> str:
        return f"_state/shard_markers/{self.set}/{kind}/"

    def listing(self, prefix: str) -> set[str]:
        return set(self.hub.list_files(prefix, refresh=True))

    def commit(self, rels: list[str]) -> None:
        self.pacer.wait()
        self.hub.push(self.out, rels, delete_local=False)

    def marker_rel(self, kind: str, name: str) -> str:
        return f"shard_markers/{self.set}/{kind}/{name}.done.json"

    def markers(self, kind: str, names: list[str] | None = None) -> list[dict]:
        out = []
        have = sorted(f for f in self.hub.list_files(self.mk(kind), refresh=True) if f.endswith(".done.json"))
        dl = self.work / "markers"
        todo = [f for f in have if not (dl / f).exists()]
        if todo:
            with ThreadPoolExecutor(max_workers=4) as ex:
                list(ex.map(lambda f: self.hub.download(f, dl / f), todo))
        for f in have:
            out.append(json.loads((dl / f).read_text(encoding="utf-8")))
        return out

    # ---------------------------------------------------------------------------------------------------- checks
    def check_tokenizer(self) -> Path:
        t = self.cfg["tokenizer"]
        p = self.hub.download(t["path"], self.work / "tokenizer.json")
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(p))
        sha = build.vocab_sha256(tk)
        if sha != t["vocab_sha256"]:
            raise Refuse(f"tokenizer vocab sha256 {sha} differs from the configured {t['vocab_sha256']}: refusing to shard")
        if tk.get_vocab_size() != int(t["vocab_size"]):
            raise Refuse(f"tokenizer has {tk.get_vocab_size()} entries, configured {t['vocab_size']}")
        self.log(f"[shard] tokenizer ok: vocab {tk.get_vocab_size()}, sha256 {sha[:16]}..., file sha256 {sha256_file(p)[:16]}...")
        return p

    def check_plan(self, plan: dict) -> None:
        hdr = planmod.plan_header(plan)
        hdr["output_fingerprint"] = self.fp
        rel = f"shards/{self.set}/plan.json"
        old = self.hub.read_bytes(rel, refresh=True)
        if old is None:
            (self.out / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.out / rel).write_bytes(_j(hdr))
            self.commit([rel])
            self.log("[shard] plan.json written")
            return
        o = json.loads(old.decode("utf-8"))
        bad = []
        if o.get("output_fingerprint") != self.fp:
            bad.append("settings that change the output (tokenizer, sources, held-out rules, selection, batch sizes, decontam policy)")
        if o.get("n_workers") != self.n:
            bad.append(f"NUM_WORKERS {o.get('n_workers')} on the hub vs {self.n} here")
        old_t, new_t = o["tranches"], hdr["tranches"]
        if [t["id"] for t in old_t] != [t["id"] for t in new_t][:len(old_t)] or any(a_["total_tokens"] != b_["total_tokens"] for a_, b_ in zip(old_t, new_t)):
            bad.append("earlier tranches differ (only appending a tranche is allowed)")
        elif any(o["tranche_selection"].get(t["id"]) != hdr["tranche_selection"].get(t["id"]) for t in old_t):
            bad.append("the index or the selection of an existing tranche changed")
        if o["akan_files_sha256"] != hdr["akan_files_sha256"]:
            bad.append("the Akan index changed")
        if bad:
            raise Refuse("plan.json on the hub does not match this session: " + "; ".join(bad) + ". Existing shards stay valid only for the same plan. "
                         "To shard more, APPEND a tranche; do not change anything else.")
        if len(hdr["tranches"]) > len(o["tranches"]):
            (self.out / rel).write_bytes(_j(hdr))
            self.commit([rel])
            self.log(f"[shard] plan.json extended with tranche(s) {[t['id'] for t in hdr['tranches'][len(o['tranches']):]]}")

    def hub_usage_check(self, plan: dict) -> dict:
        add = sum(plan["selected_est_tokens"].values()) * 2.0 + 2.0e8
        used = None
        try:
            api = getattr(self.hub, "api", None)
            if api is not None:
                used = sum(int(getattr(e, "size", 0) or 0) for e in api.list_repo_tree(self.hub.repo_id, repo_type="dataset", recursive=True))
        except Exception as e:  # noqa: BLE001
            self.log(f"[shard] could not read the repo size ({type(e).__name__}); skipping the storage check")
        lim = float(self.cfg["limits"]["hub_total_bytes"]) * float(self.cfg["limits"]["hub_safety_share"])
        self.log(f"[shard] storage: shards add about {add / 1e9:.1f} GB (2 bytes per token + held-out + indexes, ESTIMATE); repo now "
                 + (f"{used / 1e9:.1f} GB" if used is not None else "unknown") + f"; limit {lim / 1e9:.0f} GB")
        if used is not None and used + add > lim:
            raise Refuse(f"the repo holds {used / 1e9:.1f} GB and the shards add about {add / 1e9:.1f} GB: over {lim / 1e9:.0f} GB. Free space or shard less.")
        return {"used": used, "add": add}

    # ---------------------------------------------------------------------------------------------------- pool
    def run_jobs(self, tok: Path, jobs: list[dict], applied, scan_only, kind: str) -> list[dict]:
        """Download each job's file, process it (worker process), delete it. Results in the order of `jobs`."""
        args = (self.cfg, str(tok), self.dcfg, applied, scan_only)
        key = ctx_key(args)
        if self.procs <= 1:
            init_worker(args)
            runner = lambda j: process_file(j)  # noqa: E731
        else:
            if self.pool_ex is not None and self.pool_key != key:     # phase change, other blocklists / scan-only lists / tokenizer / config: new workers
                self._shutdown_pool()
            if self.pool_ex is None:
                self.pool_ex = ProcessPoolExecutor(max_workers=self.procs, mp_context=self.mp_context, initializer=init_worker, initargs=(args,))
                self.pool_key = key
                self.pools_built += 1
            ex = self.pool_ex
            runner = lambda j: ex.submit(process_file, j).result()  # noqa: E731

        def one(job: dict) -> dict:
            local = self.hub.download(job["path"], self.work / "dl" / (job["id"] + ".parquet"))
            try:
                return runner(dict(job, ctx_key=key, local=str(local), phase=kind, staging=(job["kind"] == "staging")))
            finally:
                Path(local).unlink(missing_ok=True)
        with ThreadPoolExecutor(max_workers=max(1, self.procs)) as tp:
            return list(tp.map(one, jobs))

    def close(self) -> None:
        self._shutdown_pool()

    def _shutdown_pool(self) -> None:
        if self.pool_ex is not None:
            self.pool_ex.shutdown(wait=True)
            self.pool_ex, self.pool_key = None, None

    # ---------------------------------------------------------------------------------------------------- phase A
    def carve_phase(self, plan: dict, tok: Path) -> None:
        done = {Path(f).name.removesuffix(".done.json") for f in self.listing(self.mk("carve"))}
        mine = [f for f in plan["files"] if f["owner"] == self.wid and f["id"] not in done]
        tot_mine = sum(1 for f in plan["files"] if f["owner"] == self.wid)
        self.log(f"[A carve-out] worker {self.wid + 1}/{self.n}: {tot_mine - len(mine)} of {tot_mine} own files done, {len(mine)} to do "
                 f"(every final file of the pool is read once here)")
        group = int(self.cfg["shards"].get("carve_group_files", 24))
        t_last = 0.0
        for i in range(0, len(mine), group):
            if self.left_s() < max(600.0, 1.5 * t_last):
                self.log("[A] TIME BUDGET: stopping before the next group; rerun in a new session")
                self.exit = EXIT_WAIT
                return
            t1 = self.clock()
            chunk = mine[i:i + group]
            res = self.run_jobs(tok, chunk, None, None, "carve")
            rels = []
            for job, r in zip(chunk, res):
                held_files = []
                for key, h in r["held"].items():
                    split, src = key.split("|", 1)
                    base = f"shards/{self.set}/heldout/{split}/{src}/{job['id']}"
                    sha, nt = write_shard(self.out / (base + ".u16"), h["tokens"])
                    (self.out / (base + ".docs.jsonl")).write_text("\n".join(json.dumps(m, ensure_ascii=False, sort_keys=True) for m in h["docs"]) + "\n", encoding="utf-8")
                    held_files += [{"file": base + ".u16", "sha256": sha, "n_tokens": nt, "n_docs": len(h["docs"]), "split": split, "source": src,
                                    "docs_file": base + ".docs.jsonl", "docs_sha256": sha256_file(self.out / (base + ".docs.jsonl"))}]
                    rels += [base + ".u16", base + ".docs.jsonl"]
                marker = {"file": job["id"], "path": job["path"], "source": job["source"], "fingerprint": self.fp, "held_files": held_files, "hashes": r["hashes"],
                          "n_hashes": {s: len(h) for s, h in r["hashes"].items()}, "strata": r["strata"], "table": r["table"], "counts": r["counts"], "book_cases": r["book_cases"]}
                mr = self.marker_rel("carve", job["id"])
                (self.out / mr).parent.mkdir(parents=True, exist_ok=True)
                (self.out / mr).write_bytes(_j(marker))
                rels.append(mr)
            self.commit(rels)
            for r_ in rels:
                if not r_.startswith("shard_markers/"):
                    (self.out / r_).unlink(missing_ok=True)
            t_last = self.clock() - t1
            self.log(f"[A] {min(i + group, len(mine))}/{len(mine)} files carved ({t_last:.0f}s for {len(chunk)} files)")

    # ---------------------------------------------------------------------------------------------------- phase B
    def blocklist_dir(self) -> Path:
        return self.work / "blocklists"

    def fetch_blocklists(self) -> dict[str, Path]:
        d = self.blocklist_dir()
        out = {}
        for f in self.hub.list_files(self.cfg["decontam"]["blocklist_prefix"], refresh=True):
            if f.endswith(".txt"):
                out[blocklist_name(f)] = self.hub.download(f, d / Path(f).name)
        return out

    def finalise_blocklists(self, plan: dict) -> dict | None:
        rel = f"shards/{self.set}/blocklists_ready.json"
        old = self.hub.read_bytes(rel, refresh=True)
        if old is not None:
            return json.loads(old.decode("utf-8"))
        carve = self.markers("carve")
        need = {f["id"] for f in plan["files"]}
        have = {m["file"] for m in carve}
        if need - have:
            by_w: dict[int, int] = {}
            for f in plan["files"]:
                if f["id"] not in have:
                    by_w[f["owner"]] = by_w.get(f["owner"], 0) + 1
            self.remaining_work.append(f"phase A not finished: {len(need - have)} files without a carve-out marker (per worker index: {dict(sorted(by_w.items()))}); "
                                       f"run the notebook on those workers, then rerun")
            return None
        per: dict[str, set] = {}
        for m in carve:
            for s, hs in m["hashes"].items():
                per.setdefault(s, set()).update(hs)
        ng = int(self.dcfg.get("ngram", 13))
        d = self.blocklist_dir()
        d.mkdir(parents=True, exist_ok=True)
        built, adds = [], {}
        existing = {f for f in self.hub.list_files(self.cfg["decontam"]["blocklist_prefix"], refresh=True)}
        for s, hs in sorted(per.items()):
            if s in set(self.cfg["heldout"]["staging_sources"]) or not hs:
                continue
            name = f"holdout_{s}"
            p = d / f"{name}.txt"
            body = f"{HEADER_PREFIX} ngram={ng} hash=blake2b-8 normaliser={NORMALISER_VERSION}\n" + "".join(f"{int(h):016x}\n" for h in sorted(hs))
            p.write_bytes(body.encode("utf-8"))                      # LF, sorted: byte-identical whoever writes it
            bl = load_blocklist(p)                                    # the same validation the reduce applies
            rp = f"{self.cfg['decontam']['blocklist_prefix']}{name}.txt"
            built.append({"name": name, "source": s, "n_hashes": len(bl.hashes), "sha256": bl.sha256})
            if rp in existing:
                old_b = self.hub.read_bytes(rp)
                if old_b is not None and hashlib.sha256(old_b).hexdigest() == bl.sha256:
                    continue
                raise Refuse(f"{rp} already exists on the hub with different content; refusing to replace a blocklist")
            adds[rp] = p.read_bytes()
        if adds:
            self.pacer.wait()
            self.hub.commit_ops(adds=adds, message=f"drago_shard holdout blocklists ({len(adds)} files)")
            self.log(f"[B] uploaded {len(adds)} new holdout blocklists: {sorted(adds)}")
        lists = self.fetch_blocklists()
        rec = {"lists": [{"name": n, "sha256": load_blocklist(p).sha256, "n_hashes": len(load_blocklist(p).hashes)} for n, p in sorted(lists.items())],
               "holdout_built": built, "ngram": ng, "output_fingerprint": self.fp}
        (self.out / rel).parent.mkdir(parents=True, exist_ok=True)
        (self.out / rel).write_bytes(_j(rec))
        self.commit([rel])
        self.log(f"[B] blocklists_ready.json: {len(rec['lists'])} lists will be applied: {[x['name'] for x in rec['lists']]}")
        return rec

    def scan_only_paths(self) -> tuple[list[Path], list[str]]:
        notes, paths = [], []
        pre = self.cfg["decontam"].get("scan_only_prefix")
        found = [f for f in self.hub.list_files(pre, refresh=True) if f.endswith(".txt")] if pre else []
        for f in found:
            paths.append(self.hub.download(f, self.work / "scan_only" / Path(f).name))
        if self.scan_only_local and Path(self.scan_only_local).is_dir():
            paths += sorted(Path(self.scan_only_local).glob("*.txt"))
        if not paths:
            notes.append(f"scan-only lists: none found under hub prefix {pre!r}"
                         + (f" or {self.scan_only_local}" if self.scan_only_local else "") + " -> that part of the verification scan is SKIPPED")
        return paths, notes

    # ---------------------------------------------------------------------------------------------------- phase C
    def train_phase(self, plan: dict, tok: Path, rec: dict) -> None:
        lists = self.fetch_blocklists()
        want = {x["name"]: x["sha256"] for x in rec["lists"]}
        got = {n: load_blocklist(p).sha256 for n, p in lists.items()}
        if want != got:
            diff = sorted(set(want) ^ set(got)) + sorted(n for n in want if n in got and want[n] != got[n])
            raise Refuse(f"the blocklist set under _blocklists/ changed since blocklists_ready.json was written ({diff}). Shards already written used the old set; "
                         f"decide with the lab whether to redo them (new shard_set) before continuing.")
        scan_paths, notes = self.scan_only_paths()
        for nline in notes:
            self.log("[C] NOTE: " + nline)
        applied = [lists[n] for n in sorted(lists)]
        done = {Path(f).name.removesuffix(".done.json") for f in self.listing(self.mk("train"))}
        mine = [b for b in planmod.train_batches(plan, self.cfg, self.wid) if b["id"] not in done]
        self.log(f"[C train] worker {self.wid + 1}/{self.n}: {len(mine)} batches to do ({len(done)} batches done by all workers)")
        t_last = 0.0
        for b in mine:
            if self.left_s() < max(900.0, 1.6 * t_last):
                self.log("[C] TIME BUDGET: stopping before the next batch; everything committed so far is on the hub")
                self.exit = EXIT_WAIT
                return
            self.check_disk()
            t1 = self.clock()
            res = self.run_jobs(tok, b["files"], applied, scan_paths, "train")
            self.write_batch(b, res, rec, scan_paths)
            t_last = self.clock() - t1
            self.log(f"[C] batch {b['id']}: {len(b['files'])} files in {t_last:.0f}s")

    def check_disk(self) -> None:
        free = shutil.disk_usage(self.work).free
        if free < float(self.cfg["limits"]["min_free_disk_bytes"]):
            raise Refuse(f"only {free / 1e9:.1f} GB free on the working disk")

    def write_batch(self, b: dict, res: list[dict], rec: dict, scan_paths: list[Path]) -> None:
        shard_cap = int(float(self.cfg["shards"]["shard_tokens"]))
        by: dict[str, dict] = {}
        for r in res:                                                # res is in the order of b["files"]: deterministic
            for lab, v in r["strata"].items():
                s = by.setdefault(lab, {"attrs": v["attrs"], "tok": [], "lens": [], "keys": [], "bytes": 0})
                s["tok"].append(v["tokens"])
                s["lens"] += v["lens"]
                s["keys"] += v["keys"]
                s["bytes"] += v["bytes"]
        shards, rels, strata = [], [], {}
        for lab, s in sorted(by.items()):
            tok = np.concatenate(s["tok"]) if s["tok"] else np.zeros(0, dtype=np.uint16)
            lens = np.asarray(s["lens"], dtype=np.int64)
            ends = np.cumsum(lens)
            lo_d, k = 0, 0
            while lo_d < len(lens):
                base_tok = int(ends[lo_d - 1]) if lo_d else 0
                hi_d = int(np.searchsorted(ends, base_tok + shard_cap, side="right"))
                hi_d = max(hi_d, lo_d + 1)
                a, z = base_tok, int(ends[hi_d - 1])
                name = f"{lab}-{b['id']}-{k:03d}"
                rel = f"shards/{self.set}/train/{name}.u16"
                sha, nt = write_shard(self.out / rel, tok[a:z])
                drel = rel.removesuffix(".u16") + ".docs"
                dsha, nd = write_docs_index(self.out / drel, lens[lo_d:hi_d], s["keys"][lo_d:hi_d])
                shards.append({"file": rel, "sha256": sha, "n_tokens": nt, "n_docs": nd, "stratum": lab, "split": "train", "docs_file": drel, "docs_sha256": dsha})
                rels += [rel, drel]
                lo_d, k = hi_d, k + 1
            strata[lab] = {"attrs": s["attrs"], "docs": int(len(lens)), "bytes": int(s["bytes"]), "tokens": int(lens.sum())}
        agg: dict[str, Any] = {"counts": {}, "scan": {}, "blocklist_drops": {}, "variety": {}}
        for r in res:
            for fld in ("counts", "scan", "blocklist_drops"):
                for kk, v in r[fld].items():
                    agg[fld][kk] = agg[fld].get(kk, 0) + v
            for s_, vv in r["variety"].items():
                for var, c in vv.items():
                    x = agg["variety"].setdefault(s_, {}).setdefault(var, {"docs": 0, "tokens": 0})
                    x["docs"] += c["docs"]
                    x["tokens"] += c["tokens"]
        marker = {"batch": b["id"], "tranche": b["tranche"], "worker": self.wid, "files": [{"id": f["id"], "path": f["path"], "source": f["source"]} for f in b["files"]],
                  "shards": shards, "strata": strata, "fingerprint": self.fp, "blocklists": [x["name"] for x in rec["lists"]],
                  "scan_only_lists": [p.name for p in scan_paths], **agg}
        mr = self.marker_rel("train", b["id"])
        (self.out / mr).parent.mkdir(parents=True, exist_ok=True)
        (self.out / mr).write_bytes(_j(marker))
        self.commit(rels + [mr])                                     # shards + docs tables + marker: ONE commit
        for r_ in rels:
            (self.out / r_).unlink(missing_ok=True)

    # ---------------------------------------------------------------------------------------------------- held-out de-duplication (read time)
    def heldout_dedupe(self, files: list) -> dict:
        """Exact duplicates among the held-out documents are dropped from the REPORT numbers (nothing on the hub is changed or re-sharded).
        Reads the small `.docs.jsonl` sidecars (one per held-out file); a sidecar that cannot be read degrades that file to file-level (sha256) matching."""
        dl = self.work / "heldout_meta"
        todo = [f for f in files if f.meta_file and not (dl / f.meta_file).is_file()]

        def get(f):
            try:
                self.hub.download(f.meta_file, dl / f.meta_file)
            except Exception as e:  # noqa: BLE001
                self.log(f"[D] sidecar {f.meta_file} not readable ({type(e).__name__}); file-level de-duplication only for it")
        if todo:
            with ThreadPoolExecutor(max_workers=4) as ex:
                list(ex.map(get, todo))
        return heldout_audit.compute(files, ho_read.dir_meta_reader(dl), self.log)

    # ---------------------------------------------------------------------------------------------------- phase D
    def finish(self, plan: dict, rec: dict | None, scan_notes: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {"complete": False}
        if rec is None:
            return out
        carve = self.markers("carve")
        train = self.markers("train")
        want = [b["id"] for w in range(self.n) for b in planmod.train_batches(plan, self.cfg, w)]
        have = {m["batch"] for m in train}
        missing = [x for x in want if x not in have]
        if missing:
            import re
            ws = sorted({int(re.search(r"w(\d+)b", m).group(1)) + 1 for m in missing})
            self.remaining_work.append(f"phase C not finished: {len(missing)} of {len(want)} batches have no marker (e.g. {missing[:3]}); "
                                       f"run the notebook on worker(s) {ws} (WORKER_ID = number - 1)")
            return out
        tree = self.listing(f"shards/{self.set}/")
        lost = [s["file"] for m in train for s in m["shards"] if s["file"] not in tree or s["docs_file"] not in tree]
        lost += [h["file"] for m in carve for h in m["held_files"] if h["file"] not in tree]
        if lost:
            self.remaining_work.append(f"{len(lost)} files named by markers are missing on the hub (e.g. {lost[:2]}): a marker without its shard; investigate")
            return out
        sc = Scanner_info(self, rec)
        if sc["scan_only_unreadable"]:
            self.remaining_work.append(f"scan-only list(s) present but unreadable by load_blocklist (format unknown to this code; NOT skipped): {sc['scan_only_unreadable']}")
        files = ho_read.files_from_markers([h for m in carve for h in m["held_files"]])
        dd = self.heldout_dedupe(files)
        rep = report.aggregate(self.cfg, planmod.plan_header(plan), carve, train, rec, sc, dd)
        strata = {k: v for k, v in rep["train_strata"].items()}
        rdir = self.root / "configs" / "train" / "recipes"
        avail = report.availability(strata, rdir, [p.stem for p in sorted(rdir.glob("*.yaml")) if p.stem in ("c1", "e1", "sv")]) if rdir.is_dir() else {}
        rep["availability"] = avail
        shards = sorted((s for m in train for s in m["shards"]), key=lambda s: (s["stratum"], s["file"]))
        man_strata = {k: {kk: vv for kk, vv in v.items() if kk not in ("docs", "bytes", "tokens")} for k, v in rep["train_strata"].items()}
        tdir = f"shards/{self.set}/train/"
        tm = {"format_version": 1, "dtype": "uint16", "vocab_size": int(self.cfg["tokenizer"]["vocab_size"]), "tokenizer_sha256": self.cfg["tokenizer"]["vocab_sha256"],
              "special_ids": {"pad": 0, "bos": 1, "eos": 2}, "strata": man_strata,
              "shards": [dict(s, file=s["file"].removeprefix(tdir), docs_file=s["docs_file"].removeprefix(tdir)) for s in shards],
              "provenance": {"shard_set": self.set, "plan": planmod.plan_header(plan), "blocklists": rec["lists"], "output_fingerprint": self.fp}}
        held = sorted((h for m in carve for h in m["held_files"]), key=lambda h: h["file"])
        hdir = f"shards/{self.set}/heldout/"
        hm = {"format_version": 1, "dtype": "uint16", "vocab_size": tm["vocab_size"], "tokenizer_sha256": tm["tokenizer_sha256"], "special_ids": tm["special_ids"],
              "shards": [{"file": h["file"].removeprefix(hdir), "sha256": h["sha256"], "n_tokens": h["n_tokens"], "n_docs": h["n_docs"],
                          "stratum": f"heldout.{h['source']}", "split": h["split"], "meta_file": h["docs_file"].removeprefix(hdir),
                          "meta_sha256": h["docs_sha256"]} for h in held], "note": "held-out evaluation shards: untagged; never read by the training loader (split != train)"}
        rels = []
        for rel, obj in ((f"{tdir}manifest.json", tm), (f"{hdir}manifest.json", hm), (f"shards/{self.set}/reports/aggregates.json", rep)):
            (self.out / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.out / rel).write_bytes(_j(obj))
            rels.append(rel)
        self.commit(rels)
        out.update(report=rep, availability=avail, complete=True, train_manifest_sha256=hashlib.sha256(_j(tm)).hexdigest(),
                   heldout_manifest_sha256=hashlib.sha256(_j(hm)).hexdigest())
        return out


def Scanner_info(sess: Session, rec: dict) -> dict:
    paths, notes = sess.scan_only_paths()
    info = {"applied_lists": [x["name"] for x in rec["lists"]], "scan_only_lists": [p.name for p in paths], "notes": notes, "scan_only_unreadable": {}}
    for p in paths:
        try:
            load_blocklist(p)
        except Exception as e:  # noqa: BLE001
            info["scan_only_unreadable"][p.name] = f"{type(e).__name__}: {e}"
    return info


def run_session(sess: Session) -> dict[str, Any]:
    """All phases for this worker. Returns {"code", "complete", "remaining", "report"...}."""
    cfg = sess.cfg
    sess.log("=" * 78)
    sess.log(f"[shard] set {sess.set} | worker {sess.wid + 1} of {sess.n} | budget {sess.max_s / 3600:g} h | procs {sess.procs}")
    print_fractions(cfg, sess.log)
    result: dict[str, Any] = {"complete": False}
    try:
        tok = sess.check_tokenizer()
        plan = planmod.build_plan(sess.hub, cfg, sess.n)
        for n_ in plan["notes"]:
            sess.log("[shard] NOTE: " + n_)
        sess.log(f"[shard] plan: {len(plan['files'])} files ({sum(1 for f in plan['files'] if f['kind'] == 'english')} English, "
                 f"{sum(1 for f in plan['files'] if f['kind'] == 'akan')} Akan, {sum(1 for f in plan['files'] if f['kind'] == 'staging')} staging); "
                 f"{plan['n_selected_files']} selected for training; selection sha256 {plan['selection_sha256'][:16]}...; pool basis: {plan['pool_basis']}")
        for t in plan["tranches"]:
            sess.log(f"[shard] tranche {t['id']}: target {t['total_tokens'] / 1e9:.2f}B English+maths tokens; cumulative file fractions "
                     + ", ".join(f"{s}={p:.3f}" for s, p in sorted(t["p"].items())))
        cb = commit_budget(sess.n, float(cfg["workers"]["commit_interval_s"]), float(cfg["workers"]["commit_min_gap_s"]), float(cfg["workers"]["other_commits_per_hour"]))
        sess.log(f"[shard] commit budget: expected {cb['expected_per_hour']:.0f}/h, worst case {cb['worst_per_hour']:.0f}/h of {cb['limit_per_hour']} (gap {cb['min_gap_s']:.0f}s)")
        sess.pacer.gap = cb["min_gap_s"]
        sess.check_plan(plan)
        sess.hub_usage_check(plan)
        sess.carve_phase(plan, tok)
        rec = sess.finalise_blocklists(plan)
        if rec is not None and sess.exit == EXIT_OK:
            sess.train_phase(plan, tok, rec)
        if rec is not None:
            result = sess.finish(plan, rec, [])
    except Refuse as e:
        sess.remaining_work.append("REFUSED: " + str(e))
        sess.exit = EXIT_FAIL
    finally:
        sess.close()
    if sess.exit == EXIT_WAIT and not sess.remaining_work:
        sess.remaining_work.append("time budget reached before this worker finished its files: start a new session of the same worker")
    complete = bool(result.get("complete")) and not sess.remaining_work and sess.exit == EXIT_OK
    result.update(complete=complete, code=sess.exit, remaining=list(sess.remaining_work))
    return result


def verdict_lines(result: dict, strict_kd6: bool = False) -> list[str]:
    out = []
    if result.get("report"):
        out += report.lines(result["report"], result.get("availability"))
        s = result["report"]["scan"]
        info = result["report"].get("scan_info") or {}
        out.append(f"scan-only lists: {info.get('scan_only_lists') or 'NONE'}" + (f"; notes: {info.get('notes')}" if info.get("notes") else ""))
        if info.get("scan_only_unreadable"):
            out.append(f"UNREADABLE scan-only lists (not skipped silently): {info['scan_only_unreadable']}")
    if result.get("complete"):
        extra = ""
        rep = result.get("report") or {}
        if rep and not rep["kd6"]["all_ok"]:
            extra = " (KD6 is NOT met for " + ", ".join(v for v in ("asante", "akuapem", "fante") if not rep["kd6"]["rows"][v]["ok"]) + ": a finding for the statistician, not a failure of the step)"
        if (rep.get("scan_info") or {}).get("scan_only_unreadable"):
            out.append("SHARDING: NOT COMPLETE (a scan-only list is unreadable: see above)")
        else:
            out.append("SHARDING: COMPLETE" + extra)
    else:
        out.append("SHARDING: NOT COMPLETE. Remaining: " + " | ".join(result.get("remaining") or ["unknown"]))
    return out

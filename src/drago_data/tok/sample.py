"""Tokenizer training sample: streams final/ parquet, applies the exclusions, temperature-samples Twi, writes a small parquet sample.

Memory: Akan docs (about 0.1 to 0.3 GB of text) are held in RAM; English is streamed shard by shard into the sample writer (one parquet
in RAM at a time). Everything is a deterministic function of (data, settings, seed): no `random`, only hashes.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterator

from ..config import CONFIG_DIR, load_yaml
from ..decontam import Decontaminator, paragraphs
from . import heldout as ho
from .sources import DataSource, INDEX_AKAN, INDEX_EN, STATS_EN, iter_parquet

VARIETIES = ("asante", "akuapem", "fante")


class MissingBlocklists(RuntimeError):
    pass


def check_blocklists(have: dict[str, Path], required: list[str]) -> None:
    missing = [n for n in required if n not in have]
    if missing:
        raise MissingBlocklists(
            "Refusing to build the tokenizer sample: these eval blocklists are not under _blocklists/ on the hub: " + ", ".join(missing)
            + ".\nUpload them first, from the repo root, with:\n  uv run python -m drago_data push-blocklist --hub-repo <HUB_REPO> "
            + " ".join(f"--blocklist state/handoff/blocklist_{n}.txt" for n in missing if n != "bece_asante")
            + "\n(HF_TOKEN in the environment). Without them the tokenizer sample could contain benchmark text.")


def group_of(lang: str, variety: str, level: str) -> str:
    if lang != "akan":
        return "en"
    if level == "language":
        return "akan"
    return "akan:" + (variety if variety in VARIETIES else "unknown")


def _u(seed: str, tag: str, key: str) -> float:
    return ho.u_value(f"{seed}|{tag}", key)


def compute_repeats(natural_tokens: dict[str, float], avail_bytes: dict[str, float], english_bytes: float, tau: float,
                    max_repeat: float) -> dict[str, Any]:
    """Temperature sampling over groups: target share s_g = n_g^(1/tau) / sum n^(1/tau); English is fixed at `english_bytes`, so the
    total is english_bytes / s_en and every Akan group gets target_g = total * s_g bytes. repeat_g = target_g / available_g, capped at
    max_repeat (a repeat below 1 sub-samples the group). Returns per-group table + the repeat factors."""
    if tau <= 0:
        raise ValueError("temperature must be > 0")
    w = {g: max(n, 1.0) ** (1.0 / tau) for g, n in natural_tokens.items()}
    sw = sum(w.values())
    share = {g: v / sw for g, v in w.items()}
    total = english_bytes / share["en"] if "en" in share and english_bytes > 0 else 0.0
    rep, rows = {}, {}
    for g in natural_tokens:
        if g == "en":
            rep[g] = 1.0
        else:
            tgt = total * share[g]
            rep[g] = min(max_repeat, tgt / avail_bytes[g]) if avail_bytes.get(g, 0) > 0 else 0.0
        eff = avail_bytes.get(g, 0.0) * rep[g]
        rows[g] = {"natural_tokens": natural_tokens[g], "target_share": share[g], "available_bytes": avail_bytes.get(g, 0.0),
                   "repeat": rep[g], "effective_bytes": eff, "capped": bool(g != "en" and rep[g] >= max_repeat)}
    tot_eff = sum(r["effective_bytes"] for r in rows.values()) or 1.0
    for r in rows.values():
        r["effective_share"] = r["effective_bytes"] / tot_eff
    return {"rows": rows, "repeat": rep, "tau": tau}


def repeat_count(seed: str, text_hash: str, r: float) -> int:
    k = int(r)
    return k + (1 if r - k > 0 and _u(seed, "rep", text_hash) < r - k else 0)


class SampleWriter:
    """Buffered parquet writer: `train-NNNNN.parquet` / `eval-NNNNN.parquet`, ~`shard_bytes` of text each."""

    FIELDS = ["text", "group", "source", "variety", "register", "bible", "text_hash", "est_tokens"]

    def __init__(self, out: Path, shard_bytes: int = 64_000_000):
        self.out, self.shard_bytes = Path(out), shard_bytes
        self.out.mkdir(parents=True, exist_ok=True)
        self.buf = {"train": [], "eval": []}
        self.size = {"train": 0, "eval": 0}
        self.n = {"train": 0, "eval": 0}
        self.files: dict[str, list[str]] = {"train": [], "eval": []}
        self.manifest = hashlib.sha256()

    def add(self, split: str, rec: dict[str, Any]) -> None:
        self.buf[split].append(rec)
        self.size[split] += len(rec["text"].encode("utf-8"))
        self.manifest.update(f"{split}|{rec['group']}|{rec['source']}|{rec['text_hash']}\n".encode())
        if self.size[split] >= self.shard_bytes:
            self.flush(split)

    def flush(self, split: str) -> None:
        if not self.buf[split]:
            return
        import pyarrow as pa
        import pyarrow.parquet as pq
        name = f"{split}-{self.n[split]:05d}.parquet"
        cols = {k: [r[k] for r in self.buf[split]] for k in self.FIELDS}
        pq.write_table(pa.table(cols), self.out / name, compression="zstd")
        self.files[split].append(name)
        self.n[split] += 1
        self.buf[split], self.size[split] = [], 0

    def close(self) -> str:
        self.flush("train")
        self.flush("eval")
        return self.manifest.hexdigest()


def iter_sample_texts(sample_dir: Path, split: str, seed: str = "", repeats: dict[str, float] | None = None) -> Iterator[str]:
    """Documents of a written sample. For `train`, each doc is yielded repeat_count(...) times (temperature up-sampling)."""
    for f in sorted(Path(sample_dir).glob(f"{split}-*.parquet")):
        for r in iter_parquet(f, ["text", "group", "text_hash"]):
            k = 1 if not repeats else repeat_count(seed, r["text_hash"], repeats.get(r["group"], 1.0))
            for _ in range(k):
                yield r["text"]


def iter_sample_records(sample_dir: Path, split: str) -> Iterator[dict[str, Any]]:
    for f in sorted(Path(sample_dir).glob(f"{split}-*.parquet")):
        yield from iter_parquet(f, SampleWriter.FIELDS)


class Builder:
    def __init__(self, src: DataSource, tok_cfg: dict[str, Any], out_dir: str | Path, settings: dict[str, Any] | None = None,
                 log: Callable[[str], None] = print, blocklists: dict[str, Path] | None = None, require_blocklists: bool = True):
        self.src, self.cfg, self.out = src, tok_cfg, Path(out_dir)
        self.s = dict(tok_cfg["sample"], **(settings or {}))
        self.log = log
        self.seed = self.s["seed"]
        have = blocklists if blocklists is not None else src.blocklist_files()
        if require_blocklists:
            check_blocklists(have, tok_cfg["decontam"]["required_blocklists"])
        self.blocklist_names = sorted(have)
        dcfg = load_yaml(CONFIG_DIR / "decontam.yaml")
        self.dc = Decontaminator(dcfg, [have[n] for n in sorted(have)]) if have else None
        self.removed: Counter = Counter()           # rule -> docs
        self.removed_by_list: Counter = Counter()   # blocklist name -> docs
        self.removed_bytes: Counter = Counter()
        self.char_counts: dict[str, Counter] = {"en": Counter(), "akan": Counter()}
        self.notes: list[str] = []
        self.books_multi_doc: set[str] = set()

    # ------------------------------------------------------------------ exclusions
    def _bible(self, r: dict[str, Any]) -> bool:
        return r.get("provenance_tag") in set(self.s["bible_provenance"]) or r.get("domain") in set(self.s["bible_domains"])

    def _exclude(self, r: dict[str, Any], lang: str) -> str | None:
        """Returns a rule name if the doc must not enter the sample. May rewrite r['text'] (book blocks removed)."""
        h = r["text_hash"]
        if ho.doc_excluded_reason(r["source"], h, r.get("register") or ""):
            self.removed["heldout_doc"] += 1
            self.removed_bytes["heldout_doc"] += len(r["text"].encode("utf-8"))
            return "heldout_doc"
        if r["source"] == ho.BOOK_SOURCE and r.get("register") != "bilingual_reference" and r.get("work_id"):
            paras, sep = paragraphs(r["text"])
            _, drop = ho.book_removed_paragraphs(r["work_id"], len(paras))
            if drop:
                keep = [p for i, p in enumerate(paras) if i not in drop]
                self.removed["book_block_paragraphs"] += len(drop)
                self.removed["book_block_docs_touched"] += 1
                r["text"] = sep.join(keep)
                if not r["text"].strip():
                    return "book_block_empty"
        if self.dc is not None and self.dc.active:
            hit = self.dc.hit_names(r["text"])
            if sum(hit.values()) >= self.dc.min_hits:
                self.removed["blocklist_hit"] += 1
                self.removed_bytes["blocklist_hit"] += len(r["text"].encode("utf-8"))
                self.removed_by_list[hit.most_common(1)[0][0]] += 1
                return "blocklist_hit"
        return None

    # ------------------------------------------------------------------ Akan (in memory)
    def _akan_docs(self) -> list[dict[str, Any]]:
        gold, silver = set(self.cfg["sources"]["akan_gold"]), set(self.cfg["sources"]["akan_silver"])
        use = gold | (silver if self.s["include_silver"] else set())
        regs = set(self.s["include_registers"])
        rows = [r for r in self.src.index_rows(INDEX_AKAN) if r.get("source") in use]
        unknown = sorted({r.get("source") for r in self.src.index_rows(INDEX_AKAN)} - gold - silver)
        if unknown:
            self.notes.append(f"Akan sources in final/ not named in tokenizer.yaml (NOT used): {unknown}")
        docs: list[dict[str, Any]] = []
        works: dict[str, set] = defaultdict(set)
        for row in sorted(rows, key=lambda r: r["path"]):
            p = self.src.fetch(row["path"])
            try:
                for r in iter_parquet(p):
                    if (r.get("register") or "") not in regs:
                        self.removed["register_not_included"] += 1
                        continue
                    r["lang"] = "akan"
                    works[r.get("work_id", "")].add(r["text_hash"]) if r["source"] == ho.BOOK_SOURCE else None
                    if self._exclude(r, "akan"):
                        continue
                    r["tier"] = "gold" if r["source"] in gold else "silver"
                    docs.append(r)
            finally:
                self.src.release(p)
        self.books_multi_doc = {w for w, hs in works.items() if w and len(hs) > 1}
        if self.books_multi_doc:
            self.notes.append(f"book-block rule applied per document with paragraph offset 0: {len(self.books_multi_doc)} ia_akan work_id(s) span "
                              f"several final/ documents, so their block ids can differ from a work-global numbering (field missing: {ho.BOOK_FIELDS_NOTE})")
        self.notes.append("Bible-chapter held-out rule NOT applied: final/ documents carry no " + " or ".join(ho.BIBLE_FIELDS_MISSING))
        return docs

    def _cap_silver(self, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cap = int(self.s.get("silver_max_bytes") or 0)
        if not cap:
            return docs
        sil = sorted((d for d in docs if d["tier"] == "silver"), key=lambda d: _u(self.seed, "silver", d["text_hash"]))
        keep, tot = set(), 0
        for d in sil:
            b = len(d["text"].encode("utf-8"))
            if tot + b > cap:
                continue
            keep.add(id(d))
            tot += b
        out = [d for d in docs if d["tier"] == "gold" or id(d) in keep]
        self.removed["silver_over_cap"] += len(docs) - len(out)
        return out

    # ------------------------------------------------------------------ English (streamed)
    def _english_shares(self, rows: list[dict[str, Any]]) -> tuple[dict[str, float], str]:
        srcs = list(self.cfg["sources"]["english"])
        st = self.src.json_file(STATS_EN)
        tok = {s: float((((st or {}).get("per_source", {}).get(s, {}) or {}).get("kept", {}) or {}).get("est_tokens", 0) or 0) for s in srcs}
        how = "reports/stats_light.json kept.est_tokens"
        if not all(tok.values()):
            tok = {s: float(sum(r.get("n_docs") or 0 for r in rows if r.get("source") == s)) for s in srcs}
            how = "index n_docs (reports/stats_light.json missing or incomplete)"
        return tok, how

    def _english(self, w: SampleWriter, rows: list[dict[str, Any]], tokens: dict[str, float]) -> dict[str, Any]:
        E = float(self.s["english_bytes"])
        tot = sum(tokens.values()) or 1.0
        spread = float(self.s["english_file_spread"])
        report: dict[str, Any] = {}
        for s, t in tokens.items():
            target = E * t / tot
            files = sorted((r for r in rows if r.get("source") == s), key=lambda r: hashlib.sha256(f"{self.seed}|{r['path']}".encode()).hexdigest())
            n_docs_total = sum(r.get("n_docs") or 0 for r in files)
            got = 0
            p = None
            nfiles = 0
            for row in files:
                if got >= target:
                    break
                path = self.src.fetch(row["path"])
                nfiles += 1
                try:
                    docs = list(iter_parquet(path))
                finally:
                    self.src.release(path)
                if p is None:
                    mean = sum(len(d["text"].encode("utf-8")) for d in docs) / max(len(docs), 1)
                    p = min(1.0, spread * target / max(mean * n_docs_total, 1.0))
                for r in docs:
                    if got >= target:
                        break
                    if _u(self.seed, "en", r["text_hash"]) >= p:
                        continue
                    r["lang"] = "en"
                    if self._exclude(r, "en"):
                        continue
                    b = len(r["text"].encode("utf-8"))
                    got += b
                    self._add(w, r, "en", "en")
            report[s] = {"target_bytes": target, "got_bytes": got, "files_read": nfiles, "files_total": len(files), "p_doc": p}
            self.log(f"[sample] {s}: {got / 1e6:.1f} MB of target {target / 1e6:.1f} MB from {nfiles}/{len(files)} shards")
        return report

    # ------------------------------------------------------------------ common
    def _add(self, w: SampleWriter, r: dict[str, Any], group: str, lang: str) -> None:
        frac = float(self.s["eval_fraction_akan"] if lang == "akan" else self.s["eval_fraction"])
        split = "eval" if _u(self.seed, "eval", r["text_hash"]) < frac else "train"
        self.char_counts["akan" if lang == "akan" else "en"].update(r["text"])
        w.add(split, {"text": r["text"], "group": group, "source": r["source"], "variety": r.get("variety") or "unknown",
                      "register": r.get("register") or "na", "bible": self._bible(r), "text_hash": r["text_hash"],
                      "est_tokens": int(r.get("est_tokens") or 0)})

    def build(self) -> dict[str, Any]:
        level = self.s["temperature_level"]
        w = SampleWriter(self.out)
        akan = self._cap_silver(self._akan_docs())
        nat: dict[str, float] = defaultdict(float)
        for d in akan:
            nat[group_of("akan", d.get("variety") or "", level)] += int(d.get("est_tokens") or 0)
        en_rows = self.src.index_rows(INDEX_EN)
        en_tokens, how = self._english_shares(en_rows)
        self.log(f"[sample] English shares from {how}: " + ", ".join(f"{s}={t / sum(en_tokens.values()):.3f}" for s, t in en_tokens.items()))
        en_report = self._english(w, en_rows, en_tokens)
        nat["en"] = float(sum(en_tokens.values()))
        for d in akan:
            self._add(w, d, group_of("akan", d.get("variety") or "", level), "akan")
        sha = w.close()
        # train bytes per group, from what was written
        avail: dict[str, float] = defaultdict(float)
        for r in iter_sample_records(self.out, "train"):
            avail[r["group"]] += len(r["text"].encode("utf-8"))
        rep = compute_repeats({g: v for g, v in nat.items() if g in avail}, dict(avail), avail.get("en", 0.0), float(self.s["temperature"]),
                              float(self.s["max_repeat"]))
        manifest = {"sample_manifest_sha256": sha, "settings": self.s, "seed": self.seed, "temperature": rep, "english": en_report,
                    "english_share_basis": how, "removed": dict(self.removed), "removed_bytes": dict(self.removed_bytes),
                    "removed_by_blocklist": dict(self.removed_by_list), "blocklists_applied": self.blocklist_names, "notes": self.notes,
                    "files": w.files, "n_docs": w.n, "heldout_spec": "state/handoff/heldout_loss_spec.md v1.0.0 (document + book-block rules)"}
        (self.out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
        return manifest


def foreign_char_table(counts: dict[str, Counter], table: dict[str, str], limit: int = 300) -> list[dict[str, Any]]:
    """Characters that are neither Latin-script letters, digits, punctuation, symbols, space nor combining marks: i.e. letters of other
    scripts (Greek, Cyrillic, ...). Each row: code point, name, counts in Akan / English text, and the mapping that applies (if any)."""
    tot: Counter = Counter()
    for c in counts.values():
        tot.update(c)
    rows = []
    for ch, n in tot.items():
        cat = unicodedata.category(ch)
        if not cat.startswith("L"):
            continue
        name = unicodedata.name(ch, "")
        if name.startswith("LATIN") or ch in table:
            if not ch in table:
                continue
        rows.append({"char": ch, "codepoint": f"U+{ord(ch):04X}", "name": name, "akan": counts["akan"][ch], "en": counts["en"][ch],
                     "mapped_to": table.get(ch, "")})
    rows.sort(key=lambda r: -(r["akan"] * 1000 + r["en"]))
    return rows[:limit]

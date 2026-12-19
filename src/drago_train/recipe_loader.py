"""Recipe loader: reads per-stratum shards (shards.py) and applies the data recipe at load time, deterministically from the run seed.

What it does (all driven by the recipe config; nothing arm-specific is hard-coded):
- Phase tables from `recipe.plan_run`: per-phase sampling weights per stratum (mixture, Akan repetition up to the epoch cap, silver ceiling and
  pure-first rule, gold-only decay phase, decay placement, maths ramp). The phase of sample n is decided by the tokens consumed before it (n x seq_len).
- Akan proxy subsample (row 19): a fixed, seed-independent (`subsample_seed`) subset of each Akan stratum's windows; the pool shrinks, the epoch cap does not.
- Register tags: the tag is inserted after `<|bos|>` of every tag-eligible document, except the 15% whose key (stored per document in the shard's
  `.docs` table) falls under the dropout. Tagging is a fixed property of the document, identical in every epoch and after every resume. The tagged
  stream of a stratum is `raw stream + one token per tagged document`; windows are cut from the TAGGED stream, so no token is lost to insertion.
- Loss mask: `take_masked` returns, with every window, a boolean mask over the L targets that is False exactly where the target is a register tag
  (RFC-0002 row 29: tag positions are masked from the loss). `take` returns the tokens only (the trainer's current call).
Exact resume: state = (sample counter n, per-stratum draw counts); order is a pure function of (seed, recipe, manifest, total_tokens, n).
"""
from __future__ import annotations

import bisect
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .loader import BLOCK, hash_str
from .recipe import plan_run, strata_table
from .shards import DTYPE, TAG_IDS, read_docs_index, verify_manifest
from .skiplist import doc_spans, load_skip_list, manifest_sha256


class RecipeLoader:
    def __init__(self, root: str | Path, seq_len: int, seed: int, recipe: dict, total_tokens: int, verify: bool = False,
                 pool_ratio: float | None = None, start_counts: dict | None = None, skip_list: str | Path | None = None, skip_pins: bool = True,
                 s1a_root: str | Path | None = None, s1a_manifest_sha256: str | None = None, s1a_wikipedia_class: str | None = None,
                 skip_expect_sha: str | None = None, religious_list: str | Path | None = None, s1a_report: str | Path | None = None):
        """`start_counts`: per-stratum draw counts to START from (continuation after P1: pass P1's final `state_dict()["counts"]` with the SAME seed,
        manifest and recipe family, so English windows are drawn on from where P1 stopped = unseen English). Not part of the resume state.
        `skip_list`: path of a training skip list (skiplist.py). Its documents are DROPPED from the stratum stream, tag included, and the stream is re-packed:
        windows are cut from the stream without them. `skip_pins=False` (tests with synthetic shards only) skips the pinned-sha and pinned-manifest checks.
        `s1a_root`: the s1a Akan increment (same shard format, its own manifest, fetched next to s1). Its strata JOIN the plan as ordinary gold Akan strata (every s1a
        source is its own stratum), its shards are read from `s1a_root`, the skip list (s1 documents only) never touches them, and the data-order fingerprint becomes
        version 2 (adds the s1a manifest sha, sources, per-stratum weights, skip list "none"). `s1a_manifest_sha256`: the expected sha of the s1a manifest (refuses on a mismatch).
        Without `s1a_root` nothing changes: the fingerprint, the order and the state are byte-identical to the s1-only loader."""
        self.root, self.L, self.seed = Path(root), int(seq_len), int(seed)
        self.recipe, self.total_tokens = recipe, int(total_tokens)
        m = verify_manifest(root, check_hashes=verify)
        pins = {} if skip_pins else {"expect_sha": None, "expect_manifest_sha": None}
        if skip_pins and skip_expect_sha:                        # the main run's OWN skip list: pinned by the sha given explicitly (the train manifest sha stays pinned)
            pins = {"expect_sha": skip_expect_sha}
        self.skip = load_skip_list(skip_list, root, m, **pins) if skip_list else None
        self.skip_sha = self.skip["sha256"] if self.skip else None
        self.skipped_tokens: dict[str, int] = {}
        self.s1a_root = Path(s1a_root) if s1a_root else None
        self.s1a_sha: str | None = None
        self.s1a_strata: list[str] = []
        self.s1a_sources: list[str] = []
        self.s1a_class: dict[str, str] = {}                      # s1a stratum -> "curated" | "web"
        self.s1a_excluded: dict[str, dict] = {}                  # excluded s1a source -> {"strata": [...], "tokens": n}  (recipe akan.s1a_exclude_sources)
        self.s1a_info: dict = {}
        self._tag_stats: dict[str, tuple[int, int]] = {}         # tag-eligible stratum -> (documents, documents that keep the tag)
        if self.s1a_root:
            m = self._merge_s1a(m, verify, s1a_manifest_sha256, s1a_wikipedia_class)
        self._rm: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.vocab_size = m["vocab_size"]
        self._attrs = m.get("strata") or {}
        by: dict[str, list[dict]] = {}
        for s in m["shards"]:
            if s["split"] == "train":
                by.setdefault(s["stratum"], []).append(s)
        self._removed = {st: self._removals(st, sh) for st, sh in by.items()}     # skip-listed tokens per stratum (sets the kept->raw map)
        table = strata_table(m)
        self._tp_pre: dict[str, np.ndarray] = {}
        tg = recipe["tags"]
        self.dropout = float(tg.get("dropout", 0.15))
        self._tagmap = tg.get("map", {}) if tg.get("enabled", True) else {}
        if recipe["akan"].get("plan_from_windows"):             # statistician 2026-12-19 (R7): every pool is min(available tokens, kept windows x L), the loader's own window count after skips and tags
            ratio_eff = self._pool_ratio(recipe, total_tokens, pool_ratio)
            for st, sh in by.items():
                if st not in table:
                    continue
                tot = sum(int(s["n_tokens"]) for s in sh)
                tp = self._tag_positions(st, sh) if self._tag_id(st) is not None else np.zeros(0, dtype=np.int64)
                self._tp_pre[st] = tp
                avail = tot - self._removed[st] + len(tp)
                w = max(0, (avail - 1) // self.L)
                if w <= 0:                                      # too small for one window: stays in the plan with its raw tokens and is EXCLUDED below, weight renormalised (R10 reports it)
                    continue
                if table[st].get("group") == "akan" and ratio_eff < 1.0:
                    k = max(1, int(np.ceil(ratio_eff * w))) if w > 0 else 0
                    table[st]["tokens"] = min(ratio_eff * avail, k * self.L) / ratio_eff
                else:
                    table[st]["tokens"] = min(avail, w * self.L)
        elif recipe["akan"].get("plan_after_skip"):                # main run: epoch caps and token plans from the pool LEFT after the skip list (and exclude_sources, already out of the manifest)
            for st, n in self._removed.items():
                if st in table:
                    table[st]["tokens"] = max(0, int(table[st]["tokens"]) - int(n))
        self.plan = plan_run(recipe, table, self.total_tokens, pool_ratio)
        self.ratio = self.plan.ratio
        held_only = sorted({s["stratum"] for s in m["shards"] if s["split"] != "train"} - set(by))
        if held_only:                                            # a stratum whose every shard is held out would silently vanish from the plan
            raise ValueError(f"strata with shards but no train split (all held out): {held_only}")
        used = sorted({k for p in self.plan.phases for k, w in p["weights"].items() if w > 0})
        missing = [k for k in used if k not in by]
        if missing:
            raise ValueError(f"recipe needs strata that have no train shards: {missing}")
        self.strata = used
        self._ends = [p["end"] for p in self.plan.phases]
        self._shards, self._cum, self._tp, self.windows, self.active = {}, {}, {}, {}, {}
        self._maps: dict[tuple[str, int], np.ndarray] = {}
        sub_seed = int(recipe["akan"].get("subsample_seed", 0))
        self.excluded_strata: list[dict] = []
        for st in self.strata:
            sh = by[st]
            cum, tot = [], 0
            for s in sh:
                tot += s["n_tokens"]
                cum.append(tot)
            self._shards[st], self._cum[st] = sh, cum
            removed = self._removed[st]
            tp = self._tp_pre[st] if st in self._tp_pre else (self._tag_positions(st, sh) if self._tag_id(st) is not None else np.zeros(0, dtype=np.int64))
            self._tp[st] = tp
            w = (tot - removed + len(tp) - 1) // self.L
            if w <= 0:                                           # too small to hold one window: excluded (a pure function of the manifest), see `excluded_strata`
                self.excluded_strata.append({"stratum": st, "tokens": int(tot), "docs": sum(int(x.get("n_docs", 0)) for x in sh), "windows": 0,
                                             "plan_weight": {ph["name"]: float(ph["weights"].get(st, 0.0)) for ph in self.plan.phases}})
                continue
            self.windows[st] = w
            a = self._attrs.get(st, {})
            if a.get("group") == "akan" and self.ratio < 1.0:
                k = max(1, int(np.ceil(self.ratio * w)))
                perm = np.random.default_rng([sub_seed, 0x5B5B, hash_str(st) & 0xFFFFFFFF]).permutation(w)
                self.active[st] = np.sort(perm[:k])
            else:
                self.active[st] = np.arange(w)
        ex = {e["stratum"] for e in self.excluded_strata}
        self.strata = [st for st in used if st not in ex]
        if not self.strata:
            raise ValueError("no stratum holds a complete window")
        self._edges = []
        self.excluded_weight = {}
        for p in self.plan.phases:
            full = sum(float(v) for v in p["weights"].values())
            gone = sum(float(p["weights"].get(k, 0.0)) for k in ex)
            self.excluded_weight[p["name"]] = gone / full if full else 0.0
            w = np.array([p["weights"].get(k, 0.0) for k in self.strata])
            self._edges.append(np.cumsum(w / w.sum()))             # HANDLING OF THE EXCLUDED WEIGHT: the remaining strata are renormalised, i.e. each rate is scaled by 1 / (1 - excluded_weight), pro rata
        for e in self.excluded_strata:
            e["weight_redistributed_pro_rata_over_remaining_strata"] = self.excluded_weight
        self.n = 0
        self.counts = {st: int((start_counts or {}).get(st, 0)) for st in self.strata}
        self._u_block, self._u = -1, None
        self._perm_key, self._perm = {}, {}
        self.recipe_hash = hashlib.sha256(json.dumps(recipe, sort_keys=True, default=str).encode()).hexdigest()
        self.kd5_list = self._read_religious_list(religious_list, by) if religious_list else None
        self.flores = self._flores_check(s1a_report) if self.s1a_root else None

    @staticmethod
    def _pool_ratio(recipe: dict, total_tokens: int, pool_ratio: float | None) -> float:
        """The Akan pool ratio exactly as recipe.plan_run derives it."""
        if pool_ratio is not None:
            return float(pool_ratio)
        r = recipe["akan"].get("pool_ratio", "auto")
        return min(1.0, float(total_tokens) / float(recipe["akan"].get("pool_ratio_reference_tokens", 3.0e9))) if r in (None, "auto") else float(r)

    def _read_religious_list(self, path, by: dict) -> dict:
        """KD5 input: documents that are religious although the build did not tag them, listed by ADDRESS (the union of addresses and marker hits resolved to addresses).
        Lines: `<shard file>\t<doc index>\t<kind>[\t<origin>]`, kind `religious` or `jw_org` (jw.org text is also religious), origin `s1` (default) or `s1a`; `#` lines ignored.
        Documents the skip list removes, and documents of strata that are not loaded (excluded sources), are not counted. Used for the audit printout / R5 / R13 only: it does not change the data order."""
        path = Path(path)
        raw = path.read_bytes()
        files = {}
        for st, sh in by.items():
            for s in sh:
                files[("s1a" if "_root" in s else "s1", s["file"])] = s
        seen, per, n_in, outside = set(), {}, 0, 0
        dl: dict[str, np.ndarray] = {}
        for ln in raw.decode("utf-8").splitlines():
            if not ln.strip() or ln.startswith("#"):
                continue
            c = ln.split("\t")
            if len(c) < 3 or c[2] not in ("religious", "jw_org"):
                raise ValueError(f"religious list: bad line {ln[:80]!r} (need file, doc index, kind religious|jw_org)")
            origin = c[3] if len(c) > 3 else "s1"
            s = files.get((origin, c[0]))
            i = int(c[1])
            if (origin, c[0], i) in seen:
                raise ValueError(f"religious list: duplicate entry {c[0]} {i}")
            seen.add((origin, c[0], i))
            n_in += 1
            if s is None or s["stratum"] not in self.windows:
                outside += 1
                continue
            if not (0 <= i < int(s["n_docs"])):
                raise ValueError(f"religious list: document index out of range in {c[0]} ({i}, n_docs {s['n_docs']})")
            sk = self._skip_idx(s)
            if sk and i in set(sk):
                outside += 1
                continue
            key = f"{origin}:{c[0]}"
            if key not in dl:
                dl[key] = read_docs_index(self._rp(s) / s["docs_file"])["n"].astype(np.int64)
            ln_tok = int(dl[key][i]) + (1 if self._tag_id(s["stratum"]) is not None else 0)
            r = per.setdefault(s["stratum"], {"docs": 0, "tokens": 0, "jw_docs": 0, "jw_tokens": 0})
            r["docs"] += 1
            r["tokens"] += ln_tok
            if c[2] == "jw_org":
                r["jw_docs"] += 1
                r["jw_tokens"] += ln_tok
        return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "entries": n_in, "outside_loaded_pool_or_skipped": outside, "by_stratum": per}

    def _flores_check(self, report) -> dict:
        """FLORES rows in the LOADED pool, from the s1a build report (aggregates.json, S1.forbidden_rows.hits = {`source:origin`: rows}): hits of excluded sources do not load."""
        if not report or not Path(report).is_file():
            return {"verified": False, "why": "no s1a build report supplied (--s1a-report)"}
        hits = ((json.loads(Path(report).read_text(encoding="utf-8")).get("S1") or {}).get("forbidden_rows") or {}).get("hits") or {}
        loaded = set(self.s1a_sources)
        mine = {k: int(v) for k, v in hits.items() if k.split(":")[0] in loaded}
        gone_src = set(self.recipe["akan"].get("s1a_exclude_sources") or [])
        gone = {k: int(v) for k, v in hits.items() if k.split(":")[0] in gone_src}
        other = {k: int(v) for k, v in hits.items() if k not in mine and k not in gone}            # hits of sources that are neither loaded nor excluded here: not in the pool, listed for information
        return {"verified": not mine, "loaded_rows": sum(mine.values()), "loaded_hits": mine, "excluded_hits": gone, "unaccounted_hits": other,
                "report_sha256": hashlib.sha256(Path(report).read_bytes()).hexdigest()}

    def kd5_audit(self) -> dict | None:
        """KD5 on the PLANNED (realised, after skipping and exclusions) shares per phase: religious = strata tagged religious + listed addresses (+ markers, resolved to addresses);
        jw.org share of religious. None when no address list was supplied (the audit is then incomplete)."""
        if self.kd5_list is None:
            return None
        L = self.kd5_list["by_stratum"]
        akan = [k for k in self.strata if self._attrs[k].get("group") == "akan"]
        base = {k: max(1, self._cum[k][-1] - self._removed.get(k, 0)) for k in akan}
        out = {}
        for i, p in enumerate(self.plan.phases):
            w = self.realised_weights(i)
            a = sum(w[k] for k in akan)
            tag = sum(w[k] for k in akan if self._attrs[k].get("domain") == "religious")
            adr = sum(w[k] * min(1.0, L[k]["tokens"] / base[k]) for k in akan if k in L and self._attrs[k].get("domain") != "religious")
            jw = sum(w[k] * min(1.0, L[k]["jw_tokens"] / base[k]) for k in akan if k in L)
            rel = tag + adr
            out[p["name"]] = {"religious_share": rel / a if a else 0.0, "tagged_part": tag / a if a else 0.0, "address_part": adr / a if a else 0.0,
                              "jw_of_religious": jw / rel if rel else 0.0, "jw_share_of_akan": jw / a if a else 0.0}
        return out

    def _template_share(self, strata: list[str], m2: dict, k: int, min_articles: int) -> dict:
        """Stub filter (statistician ruling 2): fraction of articles whose first k-gram is shared by >= min_articles articles. Computed on the token ids of the shards (first k tokens after
        <|bos|>): a PROXY for the first 8 words, so it is at least as strict (a token prefix collides more often than a word prefix)."""
        from collections import Counter
        keys = []
        tag_ids = set(TAG_IDS.values())
        for sh in m2["shards"]:
            if sh["stratum"] not in strata:
                continue
            n = read_docs_index(self.s1a_root / sh["docs_file"])["n"].astype(np.int64)
            t = np.memmap(self.s1a_root / sh["file"], dtype=DTYPE, mode="r")
            st = np.cumsum(n) - n
            for a, ln in zip(st.tolist(), n.tolist()):
                body = [int(x) for x in t[a + 1:a + 1 + k + 4]]                       # register-tag ids never count as article words
                body = [x for x in body if x not in tag_ids][:k]
                keys.append(tuple(body) if ln >= k + 1 and len(body) == k else None)
        c = Counter(x for x in keys if x is not None)
        hit = sum(1 for x in keys if x is not None and c[x] >= min_articles)
        return {"articles": len(keys), "template_articles": hit, "template_share": hit / len(keys) if keys else 0.0, "k_tokens": k, "min_articles": min_articles,
                "method": "first k token ids after bos (proxy for the first 8 words)"}

    def _merge_s1a(self, m: dict, verify: bool, expect_sha: str | None, wiki_class: str | None = None) -> dict:
        """s1 manifest + s1a manifest as one manifest; every s1a shard dict carries `_root`. Refuses anything that is not a complete, Akan-only, same-tokenizer increment."""
        r = self.s1a_root
        m2 = verify_manifest(r, check_hashes=verify)
        self.s1a_sha = manifest_sha256(r)
        if expect_sha and self.s1a_sha != expect_sha:
            raise ValueError(f"s1a manifest sha256 {self.s1a_sha} != expected {expect_sha}: refusing to train")
        if m2.get("subset"):
            raise ValueError("s1a manifest is a subset fetch: the main run needs ALL s1a shards (the data order is a function of the manifest)")
        if m2["vocab_size"] != m["vocab_size"] or m2.get("tokenizer_sha256") != m.get("tokenizer_sha256"):
            raise ValueError("s1a manifest has another vocabulary / tokenizer than s1")
        st2 = m2.get("strata") or {}
        st2 = {k: (dict(v["attrs"]) if "attrs" in v and "group" not in v else v) for k, v in st2.items()}     # the s1a build wrote {"attrs": {...}} per stratum (s1 writes the attrs flat): accept both
        clash = sorted(set(st2) & set(m.get("strata") or {}))
        if clash:
            raise ValueError(f"s1a strata share labels with s1: {clash[:5]}")
        bad = sorted(k for k, a in st2.items() if a.get("group") != "akan")
        if bad:
            raise ValueError(f"s1a must be Akan-only, but strata {bad[:5]} are not group akan")
        if any(s["split"] != "train" for s in m2["shards"]) or any(s["stratum"] not in st2 for s in m2["shards"]):
            raise ValueError("s1a manifest holds a non-train shard or a shard of an unlisted stratum")
        cl = self.recipe["akan"].get("s1a_classes")
        if not cl:
            raise ValueError("this recipe has no akan.s1a_classes: an s1a run needs recipe c1_s1a (epoch classes of the s1a sources)")
        gone = set(self.recipe["akan"].get("s1a_exclude_sources") or [])
        if gone:                                                 # human decision: these sources are not trained on; their strata and shards leave the manifest (weight 0, no windows)
            tok = defaultdict(int)
            for sh in m2["shards"]:
                if st2[sh["stratum"]].get("source") in gone:
                    tok[st2[sh["stratum"]]["source"]] += int(sh["n_tokens"])
            for src in sorted(gone & {a.get("source") for a in st2.values()}):
                self.s1a_excluded[src] = {"strata": sorted(k for k, a in st2.items() if a.get("source") == src), "tokens": int(tok[src])}
            st2 = {k: a for k, a in st2.items() if a.get("source") not in gone}
            m2 = dict(m2, shards=[sh for sh in m2["shards"] if sh["stratum"] in st2])
            if not st2:
                raise ValueError("every s1a stratum is excluded by akan.s1a_exclude_sources")
        self.s1a_strata = sorted(st2)
        self.s1a_sources = sorted({a.get("source", "?") for a in st2.values()})
        by_src = {src: name for name, c in cl.items() if isinstance(c, dict) and "sources" in c for src in c["sources"]}
        w = cl.get("wikipedia") or {}
        if w.get("source"):
            by_src[w["source"]] = "wikipedia"
        unknown = sorted(set(self.s1a_sources) - set(by_src))                          # neither classed nor excluded: refuse
        if unknown:
            raise ValueError(f"s1a sources in no epoch class (a ruling is needed before they are trained on): {unknown}")
        wiki_strata = [k for k, a in st2.items() if a.get("source") == w.get("source")]
        if wiki_strata:
            if wiki_class in ("curated", "web"):
                wc, self.s1a_info["wikipedia"] = wiki_class, {"class": wiki_class, "decided_by": "explicit setting"}
            else:
                ts = self._template_share(wiki_strata, m2, int(w.get("template_ngram_tokens", 8)), int(w.get("template_min_articles", 20)))
                wc = w["pass_class"] if ts["template_share"] <= float(w.get("max_template_share", 0.30)) else w["fail_class"]
                self.s1a_info["wikipedia"] = dict(ts, **{"class": wc, "max_template_share": float(w.get("max_template_share", 0.30)), "decided_by": "template share"})
        force = set(cl.get("force_religious_sources") or [])
        st3 = {}
        for k, a in st2.items():
            src = a.get("source")
            c = by_src[src]
            c = wc if c == "wikipedia" else c
            self.s1a_class[k] = c
            st3[k] = dict(a, s1a_class=c, **({"domain": "religious"} if src in force else {}))
        self.s1a_info["force_religious_sources"] = sorted(force)
        return dict(m, strata={**(m.get("strata") or {}), **st3}, shards=list(m["shards"]) + [dict(s, _root=str(r)) for s in m2["shards"]])

    def _rp(self, s: dict) -> Path:
        return Path(s["_root"]) if "_root" in s else self.root

    def _skip_idx(self, s: dict):
        """Skip-list document indices of a shard: s1 shards only (the list names s1 files; an s1a shard with the same file name is not touched)."""
        return None if (not self.skip or "_root" in s) else self.skip["by_shard"].get(s["file"])

    # ---- tags -----------------------------------------------------------------------------------------------------------
    def _tag_id(self, st: str) -> int | None:
        a = self._attrs.get(st, {})
        e = self._tagmap.get(a.get("register"))
        if not e or ("tiers" in e and a.get("tier") not in e["tiers"]):
            return None
        return TAG_IDS[e["tag"]]

    def _removals(self, st: str, shards: list[dict]) -> int:
        """Skip-listed spans of this stratum in raw coordinates; sets the kept->raw map. Returns the number of tokens removed."""
        if not self.skip:
            return 0
        spans, base = [], 0
        for s in shards:
            idx = self._skip_idx(s)
            if idx:
                spans += [(base + a, n) for a, n in doc_spans(self.root, s, idx)]
            base += s["n_tokens"]
        if not spans:
            return 0
        spans.sort()
        ln = np.array([n for _, n in spans], dtype=np.int64)
        pre = np.concatenate([[0], np.cumsum(ln)])
        kstart = np.array([a for a, _ in spans], dtype=np.int64) - pre[:-1]
        self._rm[st] = (kstart, pre)
        self.skipped_tokens[st] = int(pre[-1])
        return int(pre[-1])

    def _to_raw(self, st: str, q: np.ndarray) -> np.ndarray:
        rm = self._rm.get(st)
        if rm is None:
            return q
        return q + rm[1][np.searchsorted(rm[0], q, side="right")]

    def _tag_positions(self, st: str, shards: list[dict]) -> np.ndarray:
        """Tagged-stream positions of the tag tokens of this stratum (sorted)."""
        starts, base = [], 0
        for s in shards:
            if not s.get("docs_file"):
                raise ValueError(f"stratum {st} is tag-eligible but shard {s['file']} has no docs table")
            d = read_docs_index(self._rp(s) / s["docs_file"])
            n = d["n"].astype(np.int64)
            if n.sum() != s["n_tokens"]:
                raise ValueError(f"{s['file']}: docs table lengths do not add up to n_tokens")
            keep = (d["key"].astype(np.float64) / 2.0 ** 64) >= self.dropout
            e0, k0 = self._tag_stats.get(st, (0, 0))
            self._tag_stats[st] = (e0 + len(keep), k0 + int(keep.sum()))
            sk = self._skip_idx(s)
            if sk:                                               # a skipped document has no tokens and no tag in the stream
                n = n.copy()
                n[sk] = 0
                keep = keep.copy()
                keep[sk] = False
            st_ = base + np.cumsum(n) - n
            starts.append(st_[keep])
            base += int(n.sum())
        s_all = np.concatenate(starts) if starts else np.zeros(0, dtype=np.int64)
        return s_all + 1 + np.arange(len(s_all), dtype=np.int64)

    # ---- pure helpers ---------------------------------------------------------------------------------------------------
    def _uniform(self, n: int) -> float:
        b = n // BLOCK
        if b != self._u_block:
            self._u = np.random.default_rng([self.seed, 0x5A17, b]).random(BLOCK)
            self._u_block = b
        return float(self._u[n % BLOCK])

    def _window_index(self, st: str, c: int) -> int:
        act = self.active[st]
        e, j = divmod(c, len(act))
        if self._perm_key.get(st) != e:
            self._perm[st] = np.random.default_rng([self.seed, 0xE90C, hash_str(st) & 0xFFFFFFFF, e]).permutation(len(act))
            self._perm_key[st] = e
        return int(act[self._perm[st][j]])

    def _raw(self, st: str, lo: int, hi: int) -> np.ndarray:
        """Raw stream tokens [lo, hi) of a stratum (crossing shard boundaries)."""
        out, cum = [], self._cum[st]
        k = bisect.bisect_right(cum, lo)
        while lo < hi:
            base = cum[k - 1] if k else 0
            key = (st, k)
            if key not in self._maps:
                self._maps[key] = np.memmap(self._rp(self._shards[st][k]) / self._shards[st][k]["file"], dtype=DTYPE, mode="r")
            end = min(hi, cum[k])
            out.append(np.asarray(self._maps[key][lo - base:end - base], dtype=np.int64))
            lo, k = end, k + 1
        return np.concatenate(out)

    def _window(self, st: str, w: int) -> tuple[np.ndarray, np.ndarray]:
        a = w * self.L
        tp = self._tp[st]
        if len(tp) == 0:
            if st in self._rm:
                raw = self._to_raw(st, np.arange(a, a + self.L + 1, dtype=np.int64))
                lo = int(raw[0])
                return self._raw(st, lo, int(raw[-1]) + 1)[raw - lo], np.ones(self.L, dtype=bool)
            t = self._raw(st, a, a + self.L + 1)
            return t, np.ones(self.L, dtype=bool)
        idx = np.arange(a, a + self.L + 1, dtype=np.int64)
        i = np.searchsorted(tp, idx, side="right")
        is_tag = (i > 0) & (tp[np.maximum(i - 1, 0)] == idx)
        raw = self._to_raw(st, idx - i)
        lo, hi = int(raw.min()), int(raw.max()) + 1
        seg = self._raw(st, lo, hi)
        t = seg[raw - lo]
        t[is_tag] = self._tag_id(st)
        return t, ~is_tag[1:]

    # ---- API ------------------------------------------------------------------------------------------------------------
    def take_masked(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        toks = np.empty((count, self.L + 1), dtype=np.int64)
        mask = np.empty((count, self.L), dtype=bool)
        for i in range(count):
            p = min(bisect.bisect_right(self._ends, self.n * self.L), len(self._ends) - 1)
            si = min(int(np.searchsorted(self._edges[p], self._uniform(self.n), side="right")), len(self.strata) - 1)
            st = self.strata[si]
            toks[i], mask[i] = self._window(st, self._window_index(st, self.counts[st]))
            self.counts[st] += 1
            self.n += 1
        return toks, mask

    def consumed_index(self, n_samples: int) -> dict:
        """The windows the first `n_samples` samples of THIS run draw, computed by replaying the selection of `take_masked` (phase, stratum, per-stratum draw counter, epoch permutation)
        WITHOUT reading tokens: a pure function of (seed, recipe, manifest + docs tables, skip list, total_tokens, pool ratio). Needs the manifest and the .docs tables (tag positions),
        not the token shards' contents. Per stratum: `draw_order_windows` (window ids in draw order) and `raw_ranges` (merged [lo, hi) token ranges of the raw stream the windows read,
        shard coordinates via `shards`). Used for the contamination positive control (documents consumed by a finished run). Call on a fresh loader (counters at 0)."""
        if self.n or any(self.counts.values()):
            raise ValueError("consumed_index needs a fresh loader")
        draws: dict[str, list[int]] = {st: [] for st in self.strata}
        counts = {st: 0 for st in self.strata}
        for n in range(int(n_samples)):
            p = min(bisect.bisect_right(self._ends, n * self.L), len(self._ends) - 1)
            si = min(int(np.searchsorted(self._edges[p], self._uniform(n), side="right")), len(self.strata) - 1)
            st = self.strata[si]
            draws[st].append(self._window_index(st, counts[st]))
            counts[st] += 1
        out = {"version": 1, "n_samples": int(n_samples), "seq_len": self.L, "fingerprint_sha256": self.data_order_fingerprint()["sha256"], "windows": {}, "shards": {}}
        for st, ws in draws.items():
            if not ws:
                continue
            ranges = []
            for w in sorted(set(ws)):
                a = w * self.L
                idx = np.arange(a, a + self.L + 1, dtype=np.int64)
                tp = self._tp[st]
                if len(tp):
                    i = np.searchsorted(tp, idx, side="right")
                    raw = self._to_raw(st, idx - i)
                else:
                    raw = self._to_raw(st, idx)
                ranges.append((int(raw.min()), int(raw.max()) + 1))
            merged = [list(ranges[0])]
            for lo, hi in ranges[1:]:
                if lo <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], hi)
                else:
                    merged.append([lo, hi])
            out["windows"][st] = {"draw_order_windows": ws, "raw_ranges": merged}
            base, rows = 0, []
            for s_ in self._shards[st]:
                rows.append({"file": s_["file"], "start": base, "n_tokens": int(s_["n_tokens"])})
                base += int(s_["n_tokens"])
            out["shards"][st] = rows
        return out

    def take(self, count: int) -> np.ndarray:
        return self.take_masked(count)[0]

    def close(self) -> None:
        for m in self._maps.values():
            try:
                m._mmap.close()
            except Exception:  # noqa: BLE001
                pass
        self._maps.clear()

    def epoch_table(self) -> dict[str, dict]:
        """PLANNED epochs per kept stratum for this run: windows in the manifest, windows kept by the proxy subsample, windows the plan draws, epochs = draws / kept.
        A pure function of (manifest, skip list, recipe, run size, pool ratio): independent of model, batch size and world size."""
        out = {}
        for st in self.strata:
            k = len(self.active[st])
            d = self.plan.seen.get(st, 0.0) / self.L
            out[st] = {"windows": int(self.windows[st]), "kept_windows": int(k), "planned_draws": round(d, 3), "planned_epochs": round(d / k, 6)}
        return out

    def data_order_fingerprint(self) -> dict:
        """Everything that fixes the data order and the repetition: compared across arms, it must be identical for every arm compared with D-P."""
        fp = {"seed": self.seed, "total_tokens": self.total_tokens, "seq_len": self.L, "recipe_hash": self.recipe_hash, "pool_ratio": self.ratio,
              "skip_list_sha256": self.skip_sha, "strata": list(self.strata), "excluded_strata": [{"stratum": e["stratum"], "tokens": e["tokens"]} for e in self.excluded_strata],
              "epoch_table": self.epoch_table()}
        if self.s1a_root:                                      # VERSION 2 (main run on s1 + s1a): only then do these fields exist; the s1-only fingerprint is unchanged
            fp["version"] = 2
            fp["s1a"] = {"excluded_sources": {k: v["tokens"] for k, v in sorted(self.s1a_excluded.items())}, "classes": dict(sorted(self.s1a_class.items())), "wikipedia": self.s1a_info.get("wikipedia"), "force_religious_sources": self.s1a_info.get("force_religious_sources"),
                         "manifest_sha256": self.s1a_sha, "sources": list(self.s1a_sources), "strata": list(self.s1a_strata), "skip_list_sha256": "none",
                         "stratum_weights": {st: {p["name"]: self.realised_weights(i).get(st, 0.0) for i, p in enumerate(self.plan.phases)} for st in self.s1a_strata if st in self.windows}}
        fp["sha256"] = hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()
        return fp

    def realised_weights(self, phase: int) -> dict[str, float]:
        """Sampling probability of every kept stratum in a phase after the excluded strata's weight was renormalised away (what the sampler really uses)."""
        e = self._edges[phase]
        return {st: float(e[i] - (e[i - 1] if i else 0.0)) for i, st in enumerate(self.strata)}

    def realised_table(self) -> dict:
        """What the run really draws: per stratum windows, kept windows, tokens and epochs (after the renormalisation of excluded strata), the Akan share per phase and over the run."""
        rows = {st: {"group": self._attrs.get(st, {}).get("group"), "source": self._attrs.get(st, {}).get("source"), "domain": self._attrs.get(st, {}).get("domain"),
                     "s1a": bool(st in self.s1a_strata), "class": ("s1a_" + self.s1a_class[st]) if st in self.s1a_class else ("s1_gold" if self._attrs.get(st, {}).get("group") == "akan" else "english"),
                     "windows": int(self.windows[st]), "kept_windows": len(self.active[st]), "tokens": 0.0} for st in self.strata}
        akan_ph = {}
        for i, p in enumerate(self.plan.phases):
            w = self.realised_weights(i)
            akan_ph[p["name"]] = sum(v for st, v in w.items() if rows[st]["group"] == "akan")
            for st, v in w.items():
                rows[st]["tokens"] += v * p["tokens"]
        for st, r in rows.items():
            r["epochs"] = r["tokens"] / (r["kept_windows"] * self.L) if r["kept_windows"] else 0.0
        akan_tok = sum(r["tokens"] for r in rows.values() if r["group"] == "akan")
        s1a_tok = sum(r["tokens"] for r in rows.values() if r["s1a"])
        cls = {c: sum(r["tokens"] for r in rows.values() if r["class"] == c) for c in ("s1_gold", "s1a_curated", "s1a_web")}
        return {"strata": rows, "akan_share_by_phase": akan_ph, "akan_share_run": akan_tok / self.total_tokens, "s1a_share_run": s1a_tok / self.total_tokens,
                "akan_tokens_run": akan_tok, "akan_tokens_by_class": cls}

    def epoch_cap_of(self, st: str) -> float:
        """Epoch cap of a kept Akan stratum: recipe cap (16), 8 when religious, the s1a class cap (curated 16 / web 4) when lower."""
        A = self.recipe["akan"]
        cap = float(A["epoch_cap"])
        if self._attrs.get(st, {}).get("domain") == "religious":
            cap = min(cap, float(A.get("religious_epoch_cap", cap)))
        if st in self.s1a_class:
            cap = min(cap, float(A["s1a_classes"][self.s1a_class[st]]["epoch_cap"]))
            sc = (A.get("s1a_source_epoch_cap") or {}).get(self._attrs.get(st, {}).get("source"))
            if sc is not None:
                cap = min(cap, float(sc))
        return cap

    def data_plan_lines(self, epoch_cap: float | None = None) -> list[str]:
        """Human-readable data plan printed before training: realised Akan share, per-stratum epochs, excluded strata. `epoch_cap` flags strata above it."""
        t = self.realised_table()
        L = [f"DATA PLAN: {self.total_tokens:,} tokens, {len(self.strata)} strata kept, skip list {self.skip_sha[:8] if self.skip_sha else 'none'}"
             + (f", s1a manifest {self.s1a_sha[:8]} ({len(self.s1a_strata)} strata, sources {self.s1a_sources}), s1a skip list none" if self.s1a_root else ", no s1a"),
             f"REALISED AKAN SHARE of the run: {t['akan_share_run']:.4%} (by phase: " + ", ".join(f"{k} {v:.4%}" for k, v in t["akan_share_by_phase"].items()) + f"); of which s1a: {t['s1a_share_run']:.4%}"]
        c = t["akan_tokens_by_class"]
        L.append("REALISED AKAN TOKENS by class (s1a-web is NOT human-written text and is never counted in the human-written total): "
                 + ", ".join(f"{k} {v:,.0f} ({v / max(1.0, t['akan_tokens_run']):.1%} of Akan)" for k, v in c.items()))
        if self.s1a_root:
            L.append("EXCLUDED s1a sources (human decision, recipe akan.s1a_exclude_sources; weight 0, no windows): "
                     + (", ".join(f"{k} {v['tokens']:,} tokens ({len(v['strata'])} strata)" for k, v in sorted(self.s1a_excluded.items())) or "none"))
            ld_src: dict[str, list] = {}
            for st in self.s1a_strata:
                if st in self.windows:
                    r = ld_src.setdefault(self._attrs[st].get("source", "?"), [0, 0])
                    r[0] += self._cum[st][-1]
                    r[1] += sum(int(s.get("n_docs", 0)) for s in self._shards[st])
            L.append("LOADED s1a sources (tokens in the manifest, documents): " + ", ".join(f"{k} {v[0]:,} tokens / {v[1]:,} docs" for k, v in sorted(ld_src.items()))
                     + f"; total {sum(v[0] for v in ld_src.values()):,}")
            f = self.flores
            L.append("FLORES rows in the loaded pool: " + (f"0 (build report: the excluded sources hold {f['excluded_hits'] or 'none'}; other hits not loaded {f['unaccounted_hits'] or 'none'})" if f and f["verified"] else f"NOT VERIFIED ({(f or {}).get('why', 'the report lists FLORES rows in LOADED sources: ' + str((f or {}).get('loaded_hits')))})"))
        if self.s1a_info.get("wikipedia"):
            w = self.s1a_info["wikipedia"]
            L.append(f"Twi Wikipedia stub filter: {w.get('class')} (decided by {w.get('decided_by')}); template share {w.get('template_share', 'n/a')}"
                     + (f" ({w['template_articles']}/{w['articles']} articles share a first-{w['k_tokens']}-token prefix with >= {w['min_articles']} articles; limit {w['max_template_share']})" if "articles" in w else ""))
        if self.kd5_list is not None:
            k = self.kd5_list
            n_rel = sum(v["docs"] for s_, v in k["by_stratum"].items() if self._attrs[s_].get("domain") != "religious")
            tagged = sum(sum(int(s.get("n_docs", 0)) for s in self._shards[s_]) for s_ in self.strata if self._attrs[s_].get("domain") == "religious")
            L.append(f"RELIGIOUS documents: {tagged:,} tagged by the build (religious strata); {n_rel:,} listed by address / marker in non-religious strata "
                     f"({sum(v['tokens'] for s_, v in k['by_stratum'].items() if self._attrs[s_].get('domain') != 'religious'):,} tokens); {sum(v['jw_docs'] for v in k['by_stratum'].values()):,} of the listed are jw.org; list {k['sha256'][:8]}, "
                     f"{k['entries']:,} entries, {k['outside_loaded_pool_or_skipped']:,} outside the loaded pool or skipped")
        else:
            L.append("RELIGIOUS documents by address: NO LIST SUPPLIED (the KD5 audit is incomplete)")
        for e in self.excluded_strata:
            L.append(f"EXCLUDED stratum {e['stratum']}: {e['tokens']} tokens (too small for one window); its weight is renormalised over the other strata")
        L.append(f"{'stratum':<56}{'class':>12}{'tokens':>15}{'kept win':>10}{'epochs':>9}")
        for st, r in sorted(t["strata"].items(), key=lambda kv: (kv[1]["group"] != "akan", kv[0])):
            if r["group"] != "akan":
                continue
            c = self.epoch_cap_of(st)
            flag = "  ABOVE CAP" if r["epochs"] > c * 1.01 else ""       # 1% tolerance: windows are floored, the plan counts tokens
            L.append(f"{st[:55]:<56}{r['class']:>12}{r['tokens']:>15,.0f}{r['kept_windows']:>10,}{r['epochs']:>9.2f}{flag}")
        return L

    def epochs(self) -> dict[str, float]:
        return {st: self.counts[st] / len(self.active[st]) for st in self.strata}

    def state_dict(self) -> dict:
        return {"n": self.n, "counts": dict(self.counts), "seq_len": self.L, "seed": self.seed, "strata": list(self.strata),
                "recipe_hash": self.recipe_hash, "total_tokens": self.total_tokens, "ratio": self.ratio,
                "skip_list_sha256": self.skip_sha, **({"s1a_manifest_sha256": self.s1a_sha} if self.s1a_root else {})}

    def load_state_dict(self, s: dict) -> None:
        if (s["seq_len"], s["seed"], s["strata"], s["recipe_hash"], s["total_tokens"]) != (self.L, self.seed, self.strata, self.recipe_hash, self.total_tokens):
            raise ValueError("loader state does not match this loader (seq_len, seed, strata, recipe or run size differ)")
        if s.get("skip_list_sha256") != self.skip_sha:
            raise ValueError("loader state does not match this loader (skip list differs)")
        if s.get("s1a_manifest_sha256") != self.s1a_sha:
            raise ValueError("loader state does not match this loader (s1a manifest differs)")
        self.n, self.counts = int(s["n"]), {k: int(v) for k, v in s["counts"].items()}

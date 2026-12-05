"""Stage j: deterministic holdout routing for the MoE curriculum (one learner section per year x variety)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

from .schema import Doc

_YEAR_PATTERNS = [r"[Yy]ear[-_ ]?(\d)", r"[-_]Y(\d)[-_]", r"[-_]Y(\d)\b"]
_SECTION = re.compile(r"section[-_ ]?(\d+)", re.I)
_BOOK = re.compile(r"book[-_ ]?(\d)", re.I)


def parse_moe_url(url: str) -> dict[str, Any]:
    """Derive year / section / version from a MoE file name. Heuristic; inferred values are flagged."""
    name = url.rsplit("/", 1)[-1]
    year, inferred = None, False
    for p in _YEAR_PATTERNS:
        m = re.search(p, name)
        if m:
            year = m.group(1)
            break
    sec = _SECTION.search(name)
    section = sec.group(1) if sec else None
    if year is None and section is not None:
        year, inferred = "1", True            # 'section-N' files carry no year: assumed Year 1 (open question for the human)
    if year is None:
        b = _BOOK.search(name)
        if b:
            year, inferred = b.group(1), True
    if section is None:
        section = "all"
    version = "unknown"
    if re.search(r"(?i)(T[-_ ]?Version|[-_]TV\b|[-_]TV[-_.])", name):
        version = "T"
    elif re.search(r"(?i)(L[-_ ]?Version|[-_]LV\b|[-_]LV[-_.])", name):
        version = "L"
    return {"year": year or "unknown", "year_inferred": inferred or year is None, "section": section, "version": version}


def moe_work_id(variety: str, year: str, section: str) -> str:
    return f"moe:{variety}:y{year}:s{section}"


def select_holdout(entries: Iterable[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """entries: dicts with variety, year, section, work_id, doc_type. Returns the selection record."""
    seed = str(cfg.get("seed", "drago-holdout-v1"))
    groups: dict[tuple[str, str], set[str]] = {}
    sec_of: dict[str, str] = {}
    for e in entries:
        if e.get("doc_type") != cfg.get("doc_type", "learner_material"):
            continue
        groups.setdefault((e["year"], e["variety"]), set()).add(e["work_id"])
        sec_of[e["work_id"]] = e["section"]
    selected, skipped = {}, {}
    for (year, variety), works in sorted(groups.items()):
        key = f"{year}/{variety}"
        if len(works) < 2 and cfg.get("single_section_policy", "skip") == "skip":
            skipped[key] = {"reason": "single_section", "works": sorted(works)}
            continue
        pick = min(sorted(works), key=lambda w: hashlib.sha256(f"{seed}|{year}|{variety}|{w}".encode()).hexdigest())
        selected[key] = {"work_id": pick, "section": sec_of[pick], "candidates": sorted(works)}
    return {"seed": seed, "selected": selected, "skipped": skipped,
            "holdout_work_ids": sorted(v["work_id"] for v in selected.values())}


class HoldoutRouter:
    def __init__(self, cfg: dict[str, Any], selection: dict[str, Any] | None):
        self.cfg = cfg or {}
        self.on = bool(self.cfg.get("enabled", True)) and selection is not None
        self.ids = set(selection["holdout_work_ids"]) if selection else set()

    def route(self, doc: Doc) -> None:
        if self.on and doc.provenance_tag == self.cfg.get("provenance_tag", "moe_curriculum") and doc.work_id in self.ids:
            doc.split = "holdout_staging"
            doc.add_tag("holdout")


def save_selection(sel: dict[str, Any], out_dir: str | Path) -> Path:
    p = Path(out_dir) / "holdout_selection.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


FRAGMENT_WORDS = 300       # a learner section shorter than this is almost certainly a contents-page / heading fragment


def section_word_counts(adapter: Any) -> dict[str, int]:
    """work_id -> words of the (already split, TOC-stripped) section text, for a MoE adapter. Reuses the adapter's section cache."""
    out: dict[str, int] = {}
    for e in adapter.expanded_entries():
        if e.get("doc_type") != "learner_material":
            continue
        texts = [t for sec, t in adapter._sections(e) if sec == e["section"]] or [t for _, t in adapter._sections(e)]
        out[e["work_id"]] = out.get(e["work_id"], 0) + sum(len(t.split()) for t in texts)
    return out


def attach_word_counts(sel: dict[str, Any], words: dict[str, int]) -> dict[str, Any]:
    for v in sel["selected"].values():
        v["words"] = words.get(v["work_id"])
        v["candidate_words"] = {w: words.get(w) for w in v["candidates"]}
    return sel


def format_selection(sel: dict[str, Any], fragment_words: int = FRAGMENT_WORDS) -> list[str]:
    """Human-readable lines: per (year/variety) the chosen work_id and section with word counts (and every candidate's count)."""
    lines = [f"holdout selection (seed {sel.get('seed')!r}): per year/variety the held-out learner section"]
    for key, v in sorted(sel["selected"].items()):
        w = v.get("words")
        cand = ", ".join(f"s{c.rsplit(':s', 1)[-1]}={n if n is not None else '?'}" for c, n in sorted(v.get("candidate_words", {}).items()))
        flag = "  <-- LOOKS LIKE A FRAGMENT" if isinstance(w, int) and w < fragment_words else ""
        lines.append(f"  {key:<14} {v['work_id']:<28} section={v['section']:<6} words={w if w is not None else '?':>7}   [candidates: {cand}]{flag}")
    for key, v in sorted(sel.get("skipped", {}).items()):
        lines.append(f"  {key:<14} SKIPPED ({v['reason']}): {v['works']}")
    return lines

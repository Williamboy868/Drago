"""Score the filled native-speaker sheet(s) for the silver speech gate (RFC-0002 §3.4, row 23).

Reads scoring_sheet .xlsx / .csv file(s) (one combined file, or one copy per rater: rows are merged by clip_id + rater) and writes
`silver_score.json`: transcript error rate (WER-like: words_wrong / reference words) overall and per source with a seeded clip-level
bootstrap 95% CI, usable share, intra-rater consistency (the same person's two passes W and Y on the overlap clips), per-register error rates, and a PASS/FAIL against the RFC thresholds.
It never writes to eval_vault/; the evaluation-statistician signs the gate from this file.

Conventions (fixed here, before any data): the denominator is the word count of `corrected_transcript` when the rater typed one,
else of the machine transcript (reference length is unknown otherwise); a clip rated by two raters contributes the mean of
their words_wrong and denominators; every rated clip counts, including music/noise/other-language clips (raters count all
words wrong there), so the number is the error rate of the text that would enter training. A usable-only rate is reported too.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

POOLED_MAX = 0.20          # RFC-0002 row 23: silver tier not run if pooled error > 20%
SOURCE_MAX = 0.30          # RFC-0002 row 23: a source with error > 30% is dropped
MIN_PER_SOURCE = 40        # RFC-0002 row 23: >= 40 clips per source
_LANG = {"twi": "twi", "akan": "twi", "english": "english", "en": "english", "mixed": "mixed", "other": "other",
         "music-noise": "music-noise", "music/noise": "music-noise", "music": "music-noise", "noise": "music-noise"}
_YN = {"yes": "yes", "y": "yes", "no": "no", "n": "no"}


def _norm_header(h: Any) -> str:
    return str(h or "").strip().lower().replace(" ", "_")


def read_sheets(paths: list[str | Path]) -> list[dict[str, Any]]:
    """All data rows of all files/sheets as dicts keyed by normalised header (values str or None)."""
    from .xlsx_lite import read_xlsx
    rows: list[dict[str, Any]] = []
    for p in map(Path, paths):
        if p.suffix.lower() == ".csv":
            with open(p, newline="", encoding="utf-8-sig") as fh:
                for r in csv.DictReader(fh):
                    rows.append({_norm_header(k): (v if v not in ("", None) else None) for k, v in r.items() if k})
            continue
        for _name, grid in read_xlsx(p).items():
            hi = next((i for i, r in enumerate(grid) if "clip_id" in [_norm_header(c) for c in r]), None)
            if hi is None:
                continue
            head = [_norm_header(c) for c in grid[hi]]
            for r in grid[hi + 1:]:
                d = {h: (str(r[j]).strip() if j < len(r) and r[j] not in (None, "") else None) for j, h in enumerate(head) if h}
                if d.get("clip_id"):
                    rows.append(d)
    return rows


def _int(v: Any, where: str, problems: list[str]) -> int | None:
    if v in (None, ""):
        return None
    try:
        f = float(str(v).strip())
        if f != int(f) or f < 0:
            raise ValueError
        return int(f)
    except ValueError:
        problems.append(f"{where}: words_wrong {v!r} is not a whole number >= 0")
        return None


def merge_ratings(rows: list[dict[str, Any]]) -> tuple[dict[tuple[str, str], dict[str, Any]], list[str]]:
    """One entry per (clip_id, rater). A filled entry beats a blank copy; two different filled entries are an error."""
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    problems: list[str] = []
    for r in rows:
        rater = (r.get("rater") or "").strip().upper()
        k = (r["clip_id"].strip(), rater)
        ww = _int(r.get("words_wrong"), f"{k[0]}/{rater}", problems)
        rec = {"source": r.get("source"), "wrong": ww, "words": _int(r.get("transcript_word_count"), f"{k[0]} word count", problems),
               "language": _LANG.get(str(r.get("language") or "").strip().lower()), "usable": _YN.get(str(r.get("usable") or "").strip().lower()),
               "variety": (str(r.get("variety_guess") or "").strip().lower() or None),
               "corrected": r.get("corrected_transcript"), "machine": r.get("machine_transcript"), "band": r.get("filter_band"), "register": r.get("register"), "double": str(r.get("double_rated") or "").lower() == "yes"}
        if k not in merged or (merged[k]["wrong"] is None and ww is not None):
            merged[k] = rec
        elif ww is not None and merged[k]["wrong"] is not None and (ww, rec["usable"]) != (merged[k]["wrong"], merged[k]["usable"]):
            problems.append(f"{k[0]}/{rater}: two different filled entries in the files given")
    return merged, problems


def _toks(t: str) -> list[str]:
    import re
    return re.sub(r"[\W_]+", " ", str(t).lower()).split()


def _word_edit(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def kappa(pairs: list[tuple[Any, Any]]) -> float | None:
    """Cohen's kappa for two raters on categorical labels (None when undefined)."""
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    cats = {c for p in pairs for c in p}
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return None if pe >= 1 else round((po - pe) / (1 - pe), 4)


def _ratio_ci(w: np.ndarray, d: np.ndarray, boot: int, rng: np.random.Generator) -> tuple[float, list[float]]:
    est = float(w.sum() / d.sum())
    idx = rng.integers(0, len(w), size=(boot, len(w)))
    r = w[idx].sum(1) / d[idx].sum(1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return est, [round(float(lo), 4), round(float(hi), 4)]


def _pooled_ci(groups: list[tuple[np.ndarray, np.ndarray]], boot: int, rng: np.random.Generator) -> tuple[float, list[float]]:
    """Stratified bootstrap (resample clips inside each source) of the pooled micro error rate."""
    tw = np.zeros(boot)
    td = np.zeros(boot)
    for w, d in groups:
        idx = rng.integers(0, len(w), size=(boot, len(w)))
        tw += w[idx].sum(1)
        td += d[idx].sum(1)
    est = float(sum(w.sum() for w, _ in groups) / sum(d.sum() for _, d in groups))
    lo, hi = np.percentile(tw / td, [2.5, 97.5])
    return est, [round(float(lo), 4), round(float(hi), 4)]


def score(paths: list[str | Path], boot: int = 10000, seed: int = 20261204, pooled_max: float = POOLED_MAX,
          source_max: float = SOURCE_MAX, min_per_source: int = MIN_PER_SOURCE, allow_incomplete: bool = False) -> dict[str, Any]:
    rows = read_sheets(paths)
    merged, problems = merge_ratings(rows)
    if problems:
        raise ValueError("sheet problems, fix and rerun:\n- " + "\n- ".join(problems))
    warnings: list[str] = []
    assigned = len(merged)
    rated = {k: v for k, v in merged.items() if v["wrong"] is not None}
    unrated = sorted(f"{c}/{r}" for (c, r), v in merged.items() if v["wrong"] is None)
    for (c, r), v in rated.items():
        if v["language"] is None or v["usable"] is None:
            warnings.append(f"{c}/{r}: language or usable missing/unrecognised")
    # ---- per clip (mean over raters)
    clips: dict[str, dict[str, Any]] = {}
    mismatch = []
    for (c, r), v in sorted(rated.items()):
        corr = v["corrected"]
        den = len(str(corr).split()) if corr else (v["words"] or 0)
        den = max(den, 1)
        ent = clips.setdefault(c, {"source": v["source"], "register": v.get("register"), "wrong": [], "den": [], "usable": [], "ratings": {}})
        ent["wrong"].append(v["wrong"])
        ent["den"].append(den)
        ent["usable"].append(1.0 if v["usable"] == "yes" else 0.0)
        ent["ratings"][r] = v
    by_src: dict[str, list[str]] = defaultdict(list)
    for c, e in clips.items():
        by_src[e["source"] or "?"].append(c)
    rng = np.random.default_rng(seed)

    def arrays(cs: list[str]):
        return (np.array([np.mean(clips[c]["wrong"]) for c in cs], float), np.array([np.mean(clips[c]["den"]) for c in cs], float))

    per_source: dict[str, Any] = {}
    groups = {}
    for s, cs in sorted(by_src.items()):
        w, d = arrays(cs)
        groups[s] = (w, d)
        est, ci = _ratio_ci(w, d, boot, rng)
        u = np.array([np.mean(clips[c]["usable"]) for c in cs])
        ur, ud = (w[u >= 0.5], d[u >= 0.5])
        per_source[s] = {
            "n_clips": len(cs), "words_wrong": float(w.sum()), "reference_words": float(d.sum()), "error_rate": round(est, 4),
            "ci95": ci, "usable_share": round(float(u.mean()), 4), "error_rate_usable_only": round(float(ur.sum() / ud.sum()), 4) if len(ur) else None,
            "meets_pooled_threshold": est <= pooled_max, "within_source_limit": est <= source_max,
            "source_verdict": "PASS" if est <= source_max else "FAIL (drop source)",
            "ci_straddles_source_limit": ci[0] <= source_max < ci[1] or ci[0] < source_max <= ci[1],
            "ci_straddles_pooled_threshold": ci[0] <= pooled_max < ci[1],
            "below_min_clips": len(cs) < min_per_source}
        if len(cs) < min_per_source:
            warnings.append(f"{s}: only {len(cs)} scored clips (< {min_per_source} required by RFC-0002 row 23)")
    if not groups:
        raise ValueError("no scored clips found: words_wrong is empty in every row")
    per_register: dict[str, Any] = {}
    for s_, cs_ in sorted(by_src.items()):
        for g_ in sorted({str(clips[c].get("register") or "unknown") for c in cs_}):
            sub = [c for c in cs_ if str(clips[c].get("register") or "unknown") == g_]
            w_, d_ = arrays(sub)
            per_register.setdefault(s_, {})[g_] = {"n_clips": len(sub), "error_rate": round(float(w_.sum() / d_.sum()), 4)}
    allw = list(groups.values())
    est_all, ci_all = _pooled_ci(allw, boot, rng)
    keep = [s for s, v in per_source.items() if v["within_source_limit"]]
    if keep:
        est_keep, ci_keep = _pooled_ci([groups[s] for s in keep], boot, rng)
    else:
        est_keep, ci_keep = None, None
    cs_all = list(clips)
    u_all = float(np.mean([np.mean(clips[c]["usable"]) for c in cs_all]))
    complete = not unrated
    if not complete:
        warnings.append(f"{len(unrated)} assigned (clip, rater) rows have no words_wrong: " + ", ".join(unrated[:10]) + (" ..." if len(unrated) > 10 else ""))
    # ---- agreement on double-rated clips
    two = [c for c, e in clips.items() if len(e["ratings"]) >= 2]
    ag: dict[str, Any] = {"metric": "intra-rater consistency",
                          "note": "Raters W and Y are two scoring passes by the SAME person (Y a day after W); the overlap clips "
                                  "measure that person's consistency with themselves, not agreement between two people.",
                          "n_double_rated_scored": len(two)}
    if two:
        a = [(clips[c]["ratings"][sorted(clips[c]["ratings"])[0]], clips[c]["ratings"][sorted(clips[c]["ratings"])[1]]) for c in two]
        wa = np.array([x["wrong"] for x, _ in a], float)
        wb = np.array([y["wrong"] for _, y in a], float)
        da = np.array([max(x["words"] or 1, 1) for x, _ in a], float)
        tol = np.abs(wa - wb) <= np.maximum(1.0, 0.1 * da)
        ag.update({
            "passes": sorted({r for c in two for r in clips[c]["ratings"]}),
            "raters": sorted({r for c in two for r in clips[c]["ratings"]}),
            "pearson_words_wrong": round(float(np.corrcoef(wa, wb)[0, 1]), 4) if wa.std() > 0 and wb.std() > 0 else None,
            "mean_abs_diff_words_wrong": round(float(np.abs(wa - wb).mean()), 3),
            "share_within_1_word_or_10pct": round(float(tol.mean()), 4),
            "error_rate_rater_a": round(float(wa.sum() / da.sum()), 4), "error_rate_rater_b": round(float(wb.sum() / da.sum()), 4),
            "kappa_usable": kappa([(x["usable"], y["usable"]) for x, y in a if x["usable"] and y["usable"]]),
            "kappa_language": kappa([(x["language"], y["language"]) for x, y in a if x["language"] and y["language"]]),
            "kappa_variety": kappa([(x["variety"], y["variety"]) for x, y in a if x["variety"] and y["variety"]])})
    # ---- typed corrections vs counted words_wrong (sanity check on the raters' counting)
    for c, e in clips.items():
        for r, v in e["ratings"].items():
            if v["corrected"] and v["machine"]:
                ed = _word_edit(_toks(v["machine"]), _toks(v["corrected"]))
                if abs(ed - v["wrong"]) > max(2, 0.25 * ed):
                    mismatch.append(f"{c}/{r} (typed correction implies {ed}, counted {v['wrong']})")
    if mismatch:
        warnings.append(f"{len(mismatch)} rows where words_wrong disagrees with the typed correction (check): " + "; ".join(mismatch[:10]))
    # ---- gate
    if not complete and not allow_incomplete:
        verdict, why = "INCOMPLETE", "some assigned rows are unscored (rerun with --allow-incomplete to score what exists)"
    elif not keep:
        verdict, why = "FAIL", f"every source exceeds the per-source limit {source_max:.0%}"
    elif est_keep > pooled_max:
        verdict, why = "FAIL", f"pooled error over surviving sources {est_keep:.1%} > {pooled_max:.0%}"
    else:
        verdict, why = "PASS", f"pooled error over surviving sources {est_keep:.1%} <= {pooled_max:.0%}"
    return {
        "schema": "silver_score/v1", "rfc": "RFC-0002 §3.4 / row 23", "thresholds": {"pooled_max": pooled_max, "source_max": source_max,
                                                                                    "min_clips_per_source": min_per_source},
        "bootstrap": {"resamples": boot, "seed": seed, "unit": "clip (stratified by source for pooled)", "ci": "95% percentile"},
        "inputs": [str(p) for p in paths], "status": "COMPLETE" if complete else "INCOMPLETE",
        "n_clips_scored": len(clips), "n_ratings_scored": len(rated), "n_ratings_assigned": assigned, "unscored": unrated,
        "overall_all_sources": {"error_rate": round(est_all, 4), "ci95": ci_all, "usable_share": round(u_all, 4),
                                "macro_mean_over_sources": round(float(np.mean([v["error_rate"] for v in per_source.values()])), 4)},
        "per_source": per_source, "per_register_descriptive": per_register, "surviving_sources": keep, "dropped_sources": [s for s in per_source if s not in keep],
        "pooled_over_surviving_sources": None if est_keep is None else {"error_rate": round(est_keep, 4), "ci95": ci_keep,
                                                                         "meets_threshold": est_keep <= pooled_max},
        "agreement": ag, "gate": {"verdict": verdict, "reason": why,
                                  "rule": "per source: error > source_max -> dropped alone; then pooled error over survivors must be <= pooled_max",
                                  "note": "10M-token minimum pool condition (RFC §3.4) is not assessed here. Unsigned: the "
                                          "evaluation-statistician signs the gate."},
        "warnings": warnings}


def write_score(result: dict[str, Any], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "silver_score.json"
    p.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return p

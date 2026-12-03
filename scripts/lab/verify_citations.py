#!/usr/bin/env python3
"""Live citation verification cascade: Crossref -> Semantic Scholar -> OpenAlex -> arXiv.

Usage:
  python scripts/lab/verify_citations.py literature/raw_refs.bib --report-only
  python scripts/lab/verify_citations.py literature/raw_refs.bib --out literature/verified_refs.bib
Optional env: LAB_CONTACT_EMAIL (Crossref/OpenAlex polite pool), SEMANTIC_SCHOLAR_API_KEY, OPENALEX_API_KEY.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

UA = "drago-lab-citation-verifier/0.1"
if os.environ.get("LAB_CONTACT_EMAIL"):
    UA += f" (mailto:{os.environ['LAB_CONTACT_EMAIL']})"


def http_json(url: str, headers: dict | None = None, retries: int = 3):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read()
                return json.loads(body) if body.strip().startswith((b"{", b"[")) else body
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 ** i * (3 if e.code == 429 else 1))
        except Exception:
            time.sleep(2 ** i)
    raise ConnectionError(url)


def parse_bib(text: str) -> list[dict]:
    entries = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        start, depth, i = m.end(), 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        body = text[start:i - 1]
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*", body):
            j = fm.end()
            if j < len(body) and body[j] == "{":
                d, k = 1, j + 1
                while k < len(body) and d:
                    d += {"{": 1, "}": -1}.get(body[k], 0)
                    k += 1
                val = body[j + 1:k - 1]
            elif j < len(body) and body[j] == '"':
                k = body.find('"', j + 1)
                val = body[j + 1:k]
            else:
                val = re.match(r"[^,\n]*", body[j:]).group(0)
            fields.setdefault(fm.group(1).lower(), val.strip())
        entries.append({"type": m.group(1).lower(), "key": m.group(2), "fields": fields,
                        "raw": text[m.start():i]})
    return entries


def strip_latex(s: str) -> str:
    s = re.sub(r"\\[a-zA-Z]+\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\[\"'`^~=.uvHc]\s*\{?([a-zA-Z])\}?", r"\1", s)
    s = re.sub(r"\$[^$]*\$", " ", s)
    s = re.sub(r"[{}\\]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", strip_latex(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def first_surname(authors: str) -> str:
    a = strip_latex(authors).split(" and ")[0].strip()
    return norm(a.split(",")[0] if "," in a else (a.split()[-1] if a.split() else ""))


def score(entry: dict, title: str, surnames: list[str], year) -> dict:
    f = entry["fields"]
    t_sim = difflib.SequenceMatcher(None, norm(f.get("title", "")), norm(title or "")).ratio()
    fa = first_surname(f.get("author", ""))
    a_ok = bool(fa) and any(fa == norm(s) or fa in norm(s) for s in surnames[:3])
    try:
        y_ok = abs(int(re.sub(r"\D", "", f.get("year", "0"))[:4]) - int(year)) <= 1
    except Exception:
        y_ok = False
    return {"title_sim": round(t_sim, 3), "author_ok": a_ok, "year_ok": y_ok,
            "found_title": title, "found_year": year}


def crossref(entry):
    f = entry["fields"]
    if f.get("doi"):
        d = http_json("https://api.crossref.org/works/" + urllib.parse.quote(f["doi"]))
        items = [d["message"]] if isinstance(d, dict) else []
    else:
        q = urllib.parse.urlencode({"query.bibliographic": strip_latex(f.get("title", "")), "rows": 3})
        d = http_json("https://api.crossref.org/works?" + q)
        items = d["message"]["items"] if isinstance(d, dict) else []
    for it in items:
        yr = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
        yield (it.get("title") or [""])[0], [a.get("family", "") for a in it.get("author", [])], yr, \
            {"doi": it.get("DOI")}


def semantic_scholar(entry):
    f = entry["fields"]
    h = {"x-api-key": os.environ["SEMANTIC_SCHOLAR_API_KEY"]} if os.environ.get("SEMANTIC_SCHOLAR_API_KEY") else {}
    q = urllib.parse.urlencode({"query": strip_latex(f.get("title", "")), "limit": 3,
                                "fields": "title,year,authors,externalIds"})
    d = http_json("https://api.semanticscholar.org/graph/v1/paper/search?" + q, h)
    for it in (d or {}).get("data", []) if isinstance(d, dict) else []:
        yield it.get("title"), [a["name"].split()[-1] for a in it.get("authors", []) if a.get("name")], \
            it.get("year"), it.get("externalIds") or {}


def openalex(entry):
    f = entry["fields"]
    params = {"search": strip_latex(f.get("title", "")), "per-page": 3}
    if os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    d = http_json("https://api.openalex.org/works?" + urllib.parse.urlencode(params))
    for it in (d or {}).get("results", []) if isinstance(d, dict) else []:
        names = [a["author"]["display_name"].split()[-1] for a in it.get("authorships", [])
                 if a.get("author", {}).get("display_name")]
        yield it.get("title"), names, it.get("publication_year"), {"openalex": it.get("id"), "doi": it.get("doi")}


def arxiv(entry):
    f = entry["fields"]
    aid = f.get("eprint") or (re.search(r"arxiv[.:/ ]*(?:abs/)?(\d{4}\.\d{4,5})", " ".join(f.values()), re.I) or [None, None])[1]
    if aid:
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({"id_list": aid})
    else:
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": f'ti:"{strip_latex(f.get("title", ""))}"', "max_results": 3})
    body = http_json(url)
    if not isinstance(body, (bytes, bytearray)):
        return
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for e in ET.fromstring(body).findall("a:entry", ns):
        title = (e.findtext("a:title", "", ns) or "").replace("\n", " ")
        names = [(n.findtext("a:name", "", ns) or "").split()[-1] for n in e.findall("a:author", ns)
                 if n.findtext("a:name", "", ns)]
        yr = (e.findtext("a:published", "", ns) or "")[:4]
        yield title, names, yr, {"arxiv": (e.findtext("a:id", "", ns) or "").rsplit("/", 1)[-1]}


CASCADE = [("crossref", crossref), ("semantic_scholar", semantic_scholar),
           ("openalex", openalex), ("arxiv", arxiv)]


def verify(entry: dict) -> dict:
    best, errors = None, []
    for name, fn in CASCADE:
        try:
            for title, names, yr, ids in fn(entry):
                s = score(entry, title, names, yr)
                s.update(source=name, ids=ids)
                if best is None or s["title_sim"] > best["title_sim"]:
                    best = s
                if s["title_sim"] >= 0.90 and s["author_ok"] and s["year_ok"]:
                    return {"key": entry["key"], "status": "VERIFIED", **s}
        except ConnectionError as e:
            errors.append(f"{name}: network failure {e}")
        time.sleep(0.5)
    if best and best["title_sim"] >= 0.90:
        return {"key": entry["key"], "status": "MISMATCH", **best, "errors": errors}
    return {"key": entry["key"], "status": "NOT_FOUND", "best": best, "errors": errors}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bib")
    ap.add_argument("--out")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    entries = parse_bib(open(a.bib, encoding="utf-8").read())
    results = [verify(e) for e in entries]
    verified = [r for r in results if r["status"] == "VERIFIED"]
    summary = {"total": len(results), "verified": len(verified),
               "failed_keys": [r["key"] for r in results if r["status"] != "VERIFIED"]}
    report_path = (a.out or a.bib) + ".report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results,
                   "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=2)
    if a.out and not a.report_only:
        ok = {r["key"] for r in verified}
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("\n\n".join(e["raw"] for e in entries if e["key"] in ok) + "\n")
    print(json.dumps(summary))
    return 0 if not summary["failed_keys"] else 1


if __name__ == "__main__":
    sys.exit(main())

---
name: citation-cascade
description: Live bibliographic verification SOP - LaTeX stripping then Crossref, Semantic Scholar, OpenAlex, arXiv lookup with title/author/year match scoring. Use for every .bib entry before it can be cited.
user-invocable: false
---

# Citation Verification Cascade SOP

Run: `uv run python scripts/lab/verify_citations.py literature/raw_refs.bib --out literature/verified_refs.bib`
(only blind-peer-reviewer may write `--out literature/verified_refs.bib`; others use `--report-only`).

## What the script does
1. Parse each entry; strip LaTeX (`{\"o}` → ö, braces, commands, math).
2. Look up by identifier first (DOI → Crossref; arXiv ID → arXiv API; OpenAlex ID), else by title
   search in order: Crossref → Semantic Scholar → OpenAlex → arXiv.
3. Score: normalised title similarity (>= 0.90 required), first-author surname match, year within ±1.
4. Status per key: `VERIFIED`, `MISMATCH` (found but metadata disagrees: possible fabricated
   co-author or wrong year), `NOT_FOUND`.
5. Write a JSON report next to the output: `<out>.report.json`.

## Gate
`stage_9_citations_100pct_live` passes only when every key is `VERIFIED`. MISMATCH entries are fixed
from the retrieved metadata, never from memory. Network failures are retried, not counted as verified.

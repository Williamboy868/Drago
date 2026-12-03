#!/usr/bin/env python3
"""Lint the manuscript for hard-coded experimental numbers, then compile with latexmk if available.

A number is allowed only via \\Macro from paper/metrics.tex, inside layout/citation commands, or on
a line ending with `% lint-ok: <reason>`.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAFE_CMDS = r"\\(cite[a-z]*|ref|eqref|label|usepackage|documentclass|includegraphics|vspace|hspace|" \
            r"setlength|addtolength|section|subsection|input|include|bibliography|bibliographystyle|" \
            r"begin|end|caption\*?|url|href|footnotesize|resizebox|scalebox|multicolumn|multirow|cline|" \
            r"arraystretch|setcounter|newcommand|renewcommand)\s*(\[[^\]]*\])?\{[^}]*\}"
NUMBER = re.compile(r"(?<![\\\w.])(\d+\.\d+|\d+(\.\d+)?\s*\\?%|\d{2,}(?:,\d{3})*)(?![\w])")
UNITS = re.compile(r"^\s*(pt|cm|mm|in|em|ex|\\textwidth|\\linewidth|\\columnwidth)")


def lint_file(path: Path) -> list[str]:
    errs = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if "% lint-ok" in line:
            continue
        code = re.sub(r"(?<!\\)%.*$", "", line)
        code = re.sub(SAFE_CMDS, " ", code)
        code = re.sub(r"\$[^$]*\$", lambda m: m.group(0) if NUMBER.search(m.group(0)) else " ", code)
        for m in NUMBER.finditer(code):
            if UNITS.match(code[m.end():]):
                continue
            if re.fullmatch(r"(19|20)\d\d", m.group(1).strip()):  # years
                continue
            errs.append(f"{path.as_posix()}:{i}: hard-coded number '{m.group(1).strip()}' "
                        f"(use a macro from paper/metrics.tex or mark '% lint-ok: reason')")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manuscript", default=str(ROOT / "paper/manuscript"))
    ap.add_argument("--lint-only", action="store_true")
    a = ap.parse_args()
    mdir = Path(a.manuscript)
    texs = [p for p in mdir.rglob("*.tex") if p.name not in ("metrics.tex", "checklist.tex")]
    if not texs:
        print(f"no .tex files under {mdir}")
        return 0
    errs = [e for p in texs for e in lint_file(p)]
    for e in errs:
        print(e)
    if errs:
        print(f"LINT FAILED: {len(errs)} hard-coded number(s)")
        return 1
    print(f"lint OK ({len(texs)} files)")
    if a.lint_only:
        return 0
    main_tex = mdir / "main.tex"
    if not main_tex.exists():
        print("no main.tex; skipping compile")
        return 0
    if not shutil.which("latexmk"):
        print("latexmk not installed; skipping compile")
        return 0
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                       cwd=mdir, timeout=600)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())

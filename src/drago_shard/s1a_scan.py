"""Hook for the s1a acceptance scans (statistician ruling S6, S7, S8). Runs the statistician's tools UNCHANGED (eval_vault/tools/verify_scan.py v1.1.0 and
heldout_neardup_scan.py, shipped in dist/drago_scan_tools.zip) on the s1a shards, exactly as they were run for s1:

- S7 / S8  `verify_scan.py --shards <combo> ...`: every shard of `train/manifest.json` by sha256, frozen blocklist set (the s1 lists, copied into the s1a manifest) by sha256,
           13-gram lists must give 0 positions, 8-gram / number-masked scan-only lists are REPORTED (identifiers only) for the statistician.
- S6       `heldout_neardup_scan.py --shards <combo> ...`: the s1 HELD-OUT set (frozen, read from shards/s1/heldout/) against the s1a Akan training shards; the built-in
           exact-pairs control (4) must reproduce.

<combo> is a directory with `train/` = shards/<s1a>/train and `heldout/` = shards/s1/heldout (symlinks or copies of the downloaded files). This repo never imports the tools
(they live in eval_vault/, which this role may not read); this module only assembles the directory and runs them as subprocesses.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable


def locate_tools(input_dir: str | Path = "/kaggle/input", extract_to: str | Path = "/tmp/scan_tools") -> Path:
    hits = glob.glob(str(Path(input_dir) / "**" / "verify_scan.py"), recursive=True)
    if not hits:
        zips = glob.glob(str(Path(input_dir) / "**" / "drago_scan_tools*.zip"), recursive=True)
        if not zips:
            raise RuntimeError("attach the drago_scan_tools dataset (dist/drago_scan_tools.zip) to this notebook (Add Input)")
        zipfile.ZipFile(zips[0]).extractall(extract_to)
        hits = [str(Path(extract_to) / "verify_scan.py")]
    tools = Path(hits[0]).parent
    for need in ("heldout_neardup_scan.py", "scan_only"):
        if not (tools / need).exists():
            raise RuntimeError(f"{need} missing next to verify_scan.py in {tools}")
    return tools


def _link(src: Path, dst: Path) -> None:
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def assemble(dl: str | Path, shard_set: str, base: str = "s1", source: str | None = None) -> Path:
    """<dl>/combo with train/ (s1a) and heldout/ (s1, frozen). Symlinks when possible, else copies.
    `source`: <dl>/combo_<source> whose train/ holds ONLY the shards of that s1a source (manifest.json filtered to them, everything else of the manifest kept, shard files linked), so the
    statistician's tools run unchanged and report that source alone."""
    dl = Path(dl)
    combo = dl / ("combo" if not source else f"combo_{source}")
    combo.mkdir(parents=True, exist_ok=True)
    if source:
        import json
        full = dl / "shards" / shard_set / "train"
        man = json.loads((full / "manifest.json").read_text(encoding="utf-8"))
        strata = {k: (v.get("attrs") if isinstance(v, dict) and "attrs" in v and "group" not in v else v) for k, v in (man.get("strata") or {}).items()}
        keep = {k for k, a in strata.items() if (a or {}).get("source") == source}
        if not keep:
            raise RuntimeError(f"s1a source {source!r} has no stratum in {full / 'manifest.json'}")
        tdir = combo / "train"
        if not tdir.exists():
            tdir.mkdir()
            sh = [s for s in man["shards"] if s["stratum"] in keep]
            for s in sh:
                for f in (s["file"], s.get("docs_file")):
                    if f:
                        _link(full / f, tdir / f)
            man = dict(man, shards=sh, strata={k: v for k, v in (man.get("strata") or {}).items() if k in keep})
            (tdir / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
        hd = combo / "heldout"
        if not hd.exists() and not hd.is_symlink():
            try:
                os.symlink(dl / "shards" / base / "heldout", hd, target_is_directory=True)
            except OSError:
                shutil.copytree(dl / "shards" / base / "heldout", hd)
        return combo
    for name, src in (("train", dl / "shards" / shard_set / "train"), ("heldout", dl / "shards" / base / "heldout")):
        if not src.is_dir():
            raise RuntimeError(f"{src} is missing: the download did not bring it")
        dst = combo / name
        if dst.exists() or dst.is_symlink():
            continue
        try:
            os.symlink(src, dst, target_is_directory=True)
        except OSError:
            shutil.copytree(src, dst)
    return combo


def commands(tools: Path, combo: Path, tok: Path, lists: Path, out: Path, procs: int) -> dict[str, list[str]]:
    py = sys.executable
    return {
        "S7_S8_verify_scan": [py, "-I", str(tools / "verify_scan.py"), "--shards", str(combo), "--tokenizer", str(tok), "--lists", str(lists), str(tools / "scan_only"),
                              "--out", str(out / "verify_s1a"), "--procs", str(procs)],
        "S6_heldout_neardup_scan": [py, "-I", str(tools / "heldout_neardup_scan.py"), "--shards", str(combo), "--tokenizer", str(tok), "--out", str(out / "neardup_s1a"),
                                    "--procs", str(procs)],
    }


REPORTS = {"S7_S8_verify_scan": ("verify_s1a", "verify_scan_report.json", "verdict_13gram", {"PASS", "FAIL"}),
           "S6_heldout_neardup_scan": ("neardup_s1a", "heldout_neardup_report.json", "verdict", {"CLEAN", "NEAR_DUPLICATES_FOUND"})}


def step_status(name: str, out: Path, returncode: int) -> dict[str, Any]:
    """The tools exit 1 BOTH for 'verdict not PASS' and when they crash (an uncaught exception or SystemExit). They write their report only after a complete run, so: a readable report with a
    verdict of the finished kind (PASS / FAIL, CLEAN / NEAR_DUPLICATES_FOUND) = the step RAN (the verdict may be a finding); no report, an unreadable report, or INCOMPLETE = the step FAILED."""
    sub, fname, key, finished = REPORTS[name]
    p = out / sub / fname
    try:
        verdict = json.loads(p.read_text(encoding="utf-8")).get(key)
    except (OSError, ValueError):
        return {"ran": False, "verdict": None, "returncode": returncode, "why": f"no readable report {p} (the tool crashed or was killed; exit code {returncode})"}
    if verdict not in finished:
        return {"ran": False, "verdict": verdict, "returncode": returncode, "why": f"verdict {verdict!r} is not a finished one (INCOMPLETE: a shard, list or document was not scanned)"}
    return {"ran": True, "verdict": verdict, "returncode": returncode, "why": ""}


def tool_shas(tools: Path) -> dict[str, str]:
    return {n: hashlib.sha256((tools / n).read_bytes()).hexdigest() for n in ("verify_scan.py", "heldout_neardup_scan.py")}


def download(hub_repo: str, shard_set: str, dl: str | Path, base: str = "s1") -> None:
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().repo_info(hub_repo, repo_type="dataset")
    assert info.private, "refusing: hub repo is not private"
    import time
    for a in range(1, 7):                                       # 429 / transient Hub errors: wait longer each time, then fail loudly
        try:
            snapshot_download(hub_repo, repo_type="dataset", local_dir=str(dl), max_workers=8,
                              allow_patterns=[f"shards/{shard_set}/train/*", f"shards/{base}/heldout/*", "_blocklists/*.txt", "tokenizer/v0/vocab=40960/tokenizer.json"])
            return
        except Exception as e:  # noqa: BLE001
            if a == 6:
                raise
            print(f"[download] attempt {a}/6 failed ({type(e).__name__}: {str(e)[:160]}); waiting {30 * a} s")
            time.sleep(30 * a)


def _finish(statuses: dict[str, dict], log: Callable[[str], None]) -> None:
    log("SCAN STEP SUMMARY: " + "; ".join(f"{k}: {'verdict ' + str(v['verdict']) if v['ran'] else 'FAILED'}" for k, v in statuses.items()))
    bad = {k: v["why"] for k, v in statuses.items() if not v["ran"]}
    if bad:
        raise RuntimeError("scan step(s) FAILED (not a verdict, a crash or an incomplete scan): " + " | ".join(f"{k}: {w}" for k, w in bad.items()))


def run_scans(hub_repo: str, shard_set: str, root: str | Path, procs: int = 4, base: str = "s1", dl: str | Path = "/tmp/s1a_dl", out: str | Path = "/kaggle/working/s1a_scans",
              log: Callable[[str], None] = print, runner: Callable[..., Any] = subprocess.run, tools: Path | None = None, do_download: bool = True,
              sources: list[str] | None = None) -> dict[str, int]:
    tools = tools or locate_tools()
    dl, out = Path(dl), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if do_download:
        download(hub_repo, shard_set, dl, base)
    if sources:                                                                         # one run of the unchanged tools per kept source: the report is per source
        codes: dict[str, int] = {}
        statuses: dict[str, dict] = {}
        tok = dl / "tokenizer" / "v0" / "vocab=40960" / "tokenizer.json"
        lists = dl / "_blocklists"
        log(f"scan tools: {tools} sha256 {tool_shas(tools)}")
        for src in sources:
            combo = assemble(dl, shard_set, base, source=src)
            log(f"######## SOURCE {src}: train shards {len(list((combo / 'train').glob('*.u16')))} | held-out files {len(list((combo / 'heldout').rglob('*.u16')))} | blocklists {len(list(lists.glob('*.txt')))}")
            for name, cmd in commands(tools, combo, tok, lists, out / src, procs).items():
                log(f"==== {src} / {name}: {' '.join(cmd)}")
                for stale in (out / src / REPORTS[name][0] / REPORTS[name][1],):
                    stale.unlink(missing_ok=True)
                r = runner(cmd)
                codes[f"{src}:{name}"] = int(getattr(r, "returncode", 0))
                st = step_status(name, out / src, codes[f"{src}:{name}"])
                statuses[f"{src}:{name}"] = st
                log(f"==== {src} / {name}: exit code {codes[f'{src}:{name}']}; " + (f"STEP RAN, verdict {st['verdict']} (a non-PASS verdict is a finding: copy the block the tool printed above)" if st["ran"] else f"STEP FAILED: {st['why']}"))
        log(f"Attach /kaggle/working/s1a_scans/<source>/verify_s1a/verify_scan_report.json and neardup_s1a/* for each of {sources} (Output tab).")
        _finish(statuses, log)
        return codes
    combo = assemble(dl, shard_set, base)
    tok = dl / "tokenizer" / "v0" / "vocab=40960" / "tokenizer.json"
    lists = dl / "_blocklists"
    log(f"scan tools: {tools} sha256 {tool_shas(tools)}")
    log(f"train shards: {len(list((combo / 'train').glob('*.u16')))} | held-out files: {len(list((combo / 'heldout').rglob('*.u16')))} | blocklists: {len(list(lists.glob('*.txt')))}")
    codes: dict[str, int] = {}
    statuses = {}
    for name, cmd in commands(tools, combo, tok, lists, out, procs).items():
        log(f"==== {name}: {' '.join(cmd)}")
        (out / REPORTS[name][0] / REPORTS[name][1]).unlink(missing_ok=True)
        r = runner(cmd)
        codes[name] = int(getattr(r, "returncode", 0))
        st = statuses[name] = step_status(name, out, codes[name])
        log(f"==== {name}: exit code {codes[name]}; " + (f"STEP RAN, verdict {st['verdict']} (a non-PASS verdict is a finding: copy the block the tool printed above)" if st["ran"] else f"STEP FAILED: {st['why']}"))
    log("Attach verify_s1a/verify_scan_report.json and neardup_s1a/* from /kaggle/working/s1a_scans (Output tab). S8: the 8-gram / masked part of the verify report goes to the statistician.")
    _finish(statuses, log)
    return codes

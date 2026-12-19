"""Find and verify the two code bundles of the chain on Kaggle, as a ZIP or as the folder Kaggle extracts from an uploaded zip. Standard library only (the chain notebook loads
this file BEFORE any bundle code is trusted; the same source is embedded in the notebook and checked by sha256 there).

A bundle is identified by CONTENT, never by folder name or order: every folder that holds src/drago_train/__init__.py is a candidate for BOTH roles ("frozen" 48M, "main"), and it is
accepted for a role only if its BUNDLE_MANIFEST.json has the sha256 pinned for that role AND every file listed in that manifest is present with the listed sha256 AND there is no
.py file the manifest does not list. Anything else that Kaggle drops or adds (a metadata json, the outer folder's own manifest, non-.py extras) is ignored; a bundle zip is accepted only with
the pinned sha256 of the zip. The accepted bundle is then COPIED to the work directory (the Kaggle input directory is read-only) with only its listed files, and the copy is verified again.
The bundle id recorded in run manifests is the sha256 of the zip (pinned), the same for both routes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

FROZEN_ZIP = "drago_train_bundle.zip"
FROZEN_ZIP_SHA256 = "55c0cef8769864ad97a02797f9e321628389341f41591a9e6b0093a6176e6589"
FROZEN_MANIFEST_SHA256 = "c6eb179962e654cbf00461880360ad1e2981f54601fdd48cc46addf80a35c8f9"
MAIN_ZIP = "drago_train_bundle_main138.zip"
MANIFEST = "BUNDLE_MANIFEST.json"


class BundleError(RuntimeError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_path(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def check_tree(root: Path, manifest_sha256: str) -> list[str]:
    """Problems of the folder `root` against the pinned manifest hash ([] = verified)."""
    mp = root / MANIFEST
    if not mp.is_file():
        return [f"{MANIFEST} is missing"]
    got = sha256_path(mp)
    if got != manifest_sha256:
        return [f"{MANIFEST} sha256 {got[:12]} is not the pinned {manifest_sha256[:12]} (a different bundle, or an edited list)"]
    files = json.loads(mp.read_text(encoding="utf-8"))["files"]
    out = []
    for rel, want in sorted(files.items()):
        p = root / rel
        if not p.is_file():
            out.append(f"missing file {rel}")
        elif sha256_path(p) != want:
            out.append(f"{rel}: sha256 differs from the manifest (edited file)")
    listed = set(files)
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in fn:
            rel = (Path(dp) / f).relative_to(root).as_posix()
            if f.endswith(".py") and rel not in listed:
                out.append(f"unexpected python file {rel}")
    return out


def _candidates(inp: Path) -> tuple[list[Path], list[Path]]:
    zips = sorted(p for p in inp.rglob("*.zip") if p.name in (FROZEN_ZIP, MAIN_ZIP)) if inp.exists() else []
    dirs = sorted({p.parents[2] for p in inp.rglob("__init__.py") if p.parent.name == "drago_train" and p.parent.parent.name == "src"}) if inp.exists() else []
    return zips, dirs


def materialise(role: str, inp: Path, dest: Path, pin: dict) -> dict:
    """pin: zip_name, zip_sha256, manifest_sha256. Returns {"root", "route", "source", "zip_sha256"} with `root` = verified copy under `dest`."""
    zips, dirs = _candidates(inp)
    tried = []
    for z in [z for z in zips if z.name == pin["zip_name"]]:
        got = sha256_path(z)
        if got != pin["zip_sha256"]:
            tried.append(f"{z}: zip sha256 {got}, expected {pin['zip_sha256']}")
            continue
        tmp = dest.with_name(dest.name + ".extract")
        shutil.rmtree(tmp, ignore_errors=True)
        zipfile.ZipFile(z).extractall(tmp)
        prob = check_tree(tmp, pin["manifest_sha256"])
        if prob:
            raise BundleError(f"{role}: the verified zip {z} does not extract to its own manifest: {prob[:3]}")
        return _install(role, tmp, dest, pin, "zip", z)
    for d in dirs:
        prob = check_tree(d, pin["manifest_sha256"])
        if not prob:
            return _install(role, d, dest, pin, "folder", d)
        tried.append(f"{d}: {'; '.join(prob[:4])}{' ...' if len(prob) > 4 else ''}")
    raise BundleError(f"{role} bundle ({pin['zip_name']}) not found under {inp}: add its Kaggle dataset as an input (the zip, or the folder Kaggle extracts from it). Checked: "
                      + (" | ".join(tried) if tried else "no zip and no folder with src/drago_train/__init__.py"))


def _install(role: str, src: Path, dest: Path, pin: dict, route: str, source: Path) -> dict:
    if dest.exists():
        prob = check_tree(dest, pin["manifest_sha256"])
        if prob:
            raise BundleError(f"{role}: leftover {dest} does not match the pinned bundle ({prob[:3]}); remove it and run again")
    else:
        files = json.loads((src / MANIFEST).read_text(encoding="utf-8"))["files"]
        tmp = dest.with_name(dest.name + ".copy")
        shutil.rmtree(tmp, ignore_errors=True)
        for rel in [*files, MANIFEST]:
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / rel, tmp / rel)
        prob = check_tree(tmp, pin["manifest_sha256"])
        if prob:
            raise BundleError(f"{role}: the copy in {tmp} failed verification ({prob[:3]})")
        os.replace(tmp, dest)
    if route == "zip" and src != dest:
        shutil.rmtree(src, ignore_errors=True)
    return {"root": dest, "route": route, "source": str(source), "zip_sha256": pin["zip_sha256"]}


def resolve(inp: str | Path, work: str | Path, main_zip_sha256: str, main_manifest_sha256: str) -> dict[str, dict]:
    """Both bundles; frozen and main never mix (each is accepted only by its own pinned manifest hash, so one folder cannot serve both roles)."""
    inp, work = Path(inp), Path(work)
    pins = {"frozen": {"zip_name": FROZEN_ZIP, "zip_sha256": FROZEN_ZIP_SHA256, "manifest_sha256": FROZEN_MANIFEST_SHA256},
            "main": {"zip_name": MAIN_ZIP, "zip_sha256": main_zip_sha256, "manifest_sha256": main_manifest_sha256}}
    out = {n: materialise(n, inp, work / f"bundle_{n}", p) for n, p in pins.items()}
    if out["frozen"]["root"] == out["main"]["root"]:
        raise BundleError("frozen and main resolved to the same directory")
    return out

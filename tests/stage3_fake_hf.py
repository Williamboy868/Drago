"""Offline stand-in for the `huggingface_hub` package, copied into the REHEARSAL copy of the code bundle as src/huggingface_hub/__init__.py (it never enters dist/).
Only the calls drago_train makes exist, with the real library's signatures (tests/test_stage3_rehearsal.py binds them against the installed one).
The repo is the directory $DRAGO_FAKE_HUB; every call is appended to $DRAGO_FAKE_HUB_LOG. No network. Small text files are not LFS, as on the real hub."""
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

__version__ = "0.0.0+drago-rehearsal"
LFS_SUFFIXES = (".safetensors", ".pt", ".u16", ".docs", ".zip")


class EntryNotFoundError(Exception):
    pass


def _root() -> Path:
    return Path(os.environ["DRAGO_FAKE_HUB"])


def _log(op: str, path: str) -> None:
    with open(os.environ["DRAGO_FAKE_HUB_LOG"], "a", encoding="utf-8") as f:
        f.write(json.dumps({"op": op, "path": path}) + "\n")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hf_hub_download(repo_id, filename, *, repo_type=None, local_dir=None):
    assert repo_type == "dataset"
    _log("download", filename)
    src = _root() / filename
    if not src.is_file():
        raise EntryNotFoundError(f"404 Client Error. Entry Not Found: {filename}")
    dst = (Path(local_dir) if local_dir else Path(os.environ["DRAGO_FAKE_HUB_LOG"]).parent / "hf-cache") / filename
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return str(dst)


class HfApi:
    def repo_info(self, repo_id, *, repo_type=None):
        return SimpleNamespace(id=repo_id, private=True)

    def list_repo_tree(self, repo_id, path_in_repo=None, *, recursive=False, repo_type=None):
        _log("list", path_in_repo)
        base = _root() / path_in_repo
        if not base.is_dir():
            raise EntryNotFoundError(f"404 Client Error. {path_in_repo} does not exist on main")
        for p in sorted(base.rglob("*") if recursive else base.iterdir()):
            rel = p.relative_to(_root()).as_posix()
            yield SimpleNamespace(path=rel, size=p.stat().st_size) if p.is_file() else SimpleNamespace(path=rel, tree_id="t")

    def get_paths_info(self, repo_id, paths, *, repo_type=None):
        out = []
        for q in paths:
            p = _root() / q
            if p.is_file():
                out.append(SimpleNamespace(path=q, size=p.stat().st_size, lfs=SimpleNamespace(sha256=_sha(p)) if p.suffix in LFS_SUFFIXES else None))
        return out

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type=None):
        _log("upload", path_in_repo)
        dst = _root() / path_in_repo
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + f".up{time.time_ns()}")
        shutil.copyfile(path_or_fileobj, tmp)
        os.replace(tmp, dst)
        return SimpleNamespace(commit_url="fake")

"""Offline stand-in for huggingface_hub used by tests/test_kaggle_notebooks.py: the 'hub' is the directory in $FAKE_HUB_DIR (laid out like the dataset repo)."""
import fnmatch
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

from . import utils


def _hub() -> Path:
    return Path(os.environ["FAKE_HUB_DIR"])


class HfApi:
    def __init__(self, *a, **k):
        pass

    def repo_info(self, repo_id, repo_type=None, **k):
        return SimpleNamespace(private=True)

    def list_repo_files(self, repo_id, repo_type=None, **k):
        h = _hub()
        return sorted(p.relative_to(h).as_posix() for p in h.rglob("*") if p.is_file())

    def list_repo_tree(self, repo_id, path_in_repo="", recursive=False, repo_type=None, **k):
        d = _hub() / path_in_repo
        if not d.is_dir():                                    # like the real hub: a folder that does not exist is a 404, not an empty list
            raise utils.EntryNotFoundError(f"404 Entry Not Found: {path_in_repo}")
        h = _hub()
        return [SimpleNamespace(path=p.relative_to(h).as_posix(), size=p.stat().st_size) for p in sorted(d.rglob("*")) if p.is_file()]

    def get_paths_info(self, repo_id, paths, repo_type=None, **k):
        h = _hub()
        return [SimpleNamespace(path=p, size=(h / p).stat().st_size) for p in paths if (h / p).is_file()]

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type=None, commit_message=None, **k):
        dst = _hub() / path_in_repo
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(path_or_fileobj if isinstance(path_or_fileobj, bytes) else Path(path_or_fileobj).read_bytes())


def hf_hub_download(repo_id=None, filename=None, repo_type=None, local_dir=None, force_download=False, **k):
    src = _hub() / filename
    if not src.is_file():
        raise utils.EntryNotFoundError(filename)
    dst = Path(local_dir) / filename
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return str(dst)


def snapshot_download(repo_id=None, repo_type=None, local_dir=None, allow_patterns=None, max_workers=None, **k):
    h = _hub()
    pats = [allow_patterns] if isinstance(allow_patterns, str) else list(allow_patterns or ["*"])
    for p in sorted(x for x in h.rglob("*") if x.is_file()):
        rel = p.relative_to(h).as_posix()
        if any(fnmatch.fnmatch(rel, q) for q in pats):
            d = Path(local_dir) / rel
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, d)
    return str(local_dir)

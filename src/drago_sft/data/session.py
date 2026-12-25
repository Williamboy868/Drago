"""Kaggle session plumbing for B1a/B1b: deadline, private-hub upload and resume, manifest with content hashes, SEND block."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from .common import file_sha256

HUB_PREFIX = "sft/rfc0005/v2"          # v2: RFC-0005 Addendum 1 build; output of the cancelled v1 runs is never read or written


class Hub:
    """Private dataset repo, restricted to one sft/rfc0005/v2/<block>/ prefix. Never deletes. `api` is injectable for tests."""

    def __init__(self, repo_id: str, block: str, api=None, downloader=None):
        if api is None:
            from huggingface_hub import HfApi, hf_hub_download
            api = HfApi(token=os.environ.get("HF_TOKEN"))
            downloader = lambda path, dest: hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=path, local_dir=dest, token=os.environ.get("HF_TOKEN"))
        self.repo_id, self.api, self.downloader = repo_id, api, downloader
        self.prefix = f"{HUB_PREFIX}/{block}"
        info = api.repo_info(repo_id, repo_type="dataset")
        if not info.private:
            raise RuntimeError(f"{repo_id} is not private; refusing to use it")

    def files(self) -> list[str]:
        return [f for f in self.api.list_repo_files(self.repo_id, repo_type="dataset") if f.startswith(self.prefix + "/")]

    def pull(self, local_root: Path, sub: str = "") -> int:
        """Download <prefix>/<sub>... into local_root/<sub>... (files already present are kept)."""
        n = 0
        for f in self.files():
            rel = f[len(self.prefix) + 1:]
            if not rel.startswith(sub) or (local_root / rel).exists():
                continue
            cache = local_root.parent / "_hub"
            got = Path(self.downloader(f, str(cache)))
            (local_root / rel).parent.mkdir(parents=True, exist_ok=True)
            (local_root / rel).write_bytes(got.read_bytes())
            n += 1
        return n

    def push(self, local_root: Path, message: str, tries: int = 5) -> None:
        for k in range(tries):
            try:
                self.api.upload_folder(repo_id=self.repo_id, repo_type="dataset", folder_path=str(local_root), path_in_repo=self.prefix,
                                       commit_message=message, ignore_patterns=["*.tmp", "_hub/**"])
                return
            except Exception as e:          # rate limits / transient network errors
                if k == tries - 1:
                    raise
                print(f"upload failed ({type(e).__name__}), retry in {30 * (k + 1)} s", flush=True)
                time.sleep(30 * (k + 1))


class Deadline:
    def __init__(self, start: float, max_hours: float):
        self.start, self.end = start, start + max_hours * 3600

    def left(self) -> float:
        return self.end - time.time()

    def hours_used(self) -> float:
        return (time.time() - self.start) / 3600


def gpu_info() -> list[str]:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
    except (OSError, subprocess.TimeoutExpired):
        return []


def write_manifest(out: Path, block: str, data: dict) -> dict:
    files = {p.relative_to(out).as_posix(): {"sha256": file_sha256(p), "bytes": p.stat().st_size}
             for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.json" and not p.name.endswith(".tmp")}
    man = {"block": block, "rfc": "RFC-0005", "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gpus": gpu_info(), **data, "files": files}
    (out / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    return man


def send_block(man: dict, out: Path, repo_id: str, lines: list[str]) -> str:
    body = ["=================== SEND THIS BLOCK BACK ===================",
            f"block: {man['block']}   status: {man.get('status')}   session GPU-h (wall): {man.get('gpu_hours', 0):.2f}",
            f"hub: {repo_id}  (private dataset)  path: {HUB_PREFIX}/{man['block']}/",
            f"manifest sha256: {file_sha256(out / 'manifest.json')}",
            f"code bundle sha256: {man.get('bundle_sha256')}",
            *lines,
            "============================================================="]
    text = "\n".join(body)
    print(text, flush=True)
    return text

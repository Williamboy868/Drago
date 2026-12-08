"""Checkpointing: atomic local writes, safetensors weights, rolling retention, optional non-blocking hub upload under its own prefix.

Layout: <root>/ckpt-<step:08d>/{model.safetensors (fp32), train_state.pt, meta.json}; <root>/milestones/step-<step:08d>.safetensors (fp16).
A checkpoint exists only if meta.json (written last, with the sha256 of the other files) is present: the directory is built under a
`.tmp-` name, fsynced, then renamed (atomic on one filesystem), so a kill during a save leaves the previous checkpoint intact.
train_state.pt is our own pickle (RNG tuples etc.); it is loaded with weights_only=False and must only ever be read from our own runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Callable, Protocol

import torch
from safetensors.torch import load_file, save_file

from .shards import sha256_file

CKPT_RE = re.compile(r"^ckpt-(\d{8})$")
PREFIX_RE = re.compile(r"^train/[A-Za-z0-9._-]+/$")
FORBIDDEN_PARTS = ("eval_vault", "audits", ".claude")


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class CheckpointManager:
    def __init__(self, root: str | Path, keep: int = 2, uploader: "BackgroundUploader | None" = None, log: Callable[[dict], None] | None = None):
        self.root, self.keep, self.uploader = Path(root), max(1, keep), uploader
        self.log = log or (lambda e: None)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "milestones").mkdir(exist_ok=True)
        for p in self.root.glob(".tmp-*"):          # leftovers of a killed save
            shutil.rmtree(p, ignore_errors=True)

    # ---- save ---------------------------------------------------------------------------------------------------------------
    def save(self, step: int, weights: dict[str, torch.Tensor], train_state: dict, meta: dict | None = None) -> Path:
        t0 = time.time()
        final = self.root / f"ckpt-{step:08d}"
        tmp = self.root / f".tmp-ckpt-{step:08d}-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        save_file({k: v.detach().to("cpu").float().contiguous() for k, v in weights.items()}, str(tmp / "model.safetensors"))
        torch.save(train_state, tmp / "train_state.pt")
        files = {n: sha256_file(tmp / n) for n in ("model.safetensors", "train_state.pt")}
        for n in files:
            _fsync(tmp / n)
        (tmp / "meta.json").write_text(json.dumps({"step": step, "files": files, **(meta or {})}, indent=1), encoding="utf-8")
        _fsync(tmp / "meta.json")
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
        self.log({"event": "checkpoint_saved", "step": step, "seconds": round(time.time() - t0, 2), "path": final.name})
        if self.uploader is not None:
            self.uploader.submit(final, [final / "model.safetensors", final / "train_state.pt", final / "meta.json"], f"ckpt-{step:08d}")
        self._retire()
        return final

    def save_milestone(self, step: int, weights: dict[str, torch.Tensor], info: dict) -> Path:
        p = self.root / "milestones" / f"step-{step:08d}.safetensors"
        tmp = p.with_suffix(".tmp")
        save_file({k: v.detach().to("cpu").half().contiguous() for k, v in weights.items()}, str(tmp))
        os.replace(tmp, p)
        (p.with_suffix(".json")).write_text(json.dumps({"step": step, "sha256": sha256_file(p), **info}), encoding="utf-8")
        self.log({"event": "milestone_saved", "step": step, "path": p.name})
        if self.uploader is not None:
            self.uploader.submit(None, [p, p.with_suffix(".json")], "milestones")
        return p

    def _retire(self) -> None:
        cks = self.list()
        pinned = self.uploader.pinned() if self.uploader else set()
        removed = []
        for step, p in cks[:-self.keep]:
            if p in pinned:
                continue
            shutil.rmtree(p, ignore_errors=True)
            removed.append(p.name)
        if removed:
            self.log({"event": "retention", "removed": removed, "kept": [p.name for _, p in self.list()]})

    # ---- load ---------------------------------------------------------------------------------------------------------------
    def list(self) -> list[tuple[int, Path]]:
        out = []
        for p in self.root.iterdir():
            m = CKPT_RE.match(p.name)
            if m and (p / "meta.json").is_file():
                out.append((int(m.group(1)), p))
        return sorted(out)

    @staticmethod
    def verify(path: Path) -> dict:
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        for n, h in meta["files"].items():
            if sha256_file(path / n) != h:
                raise ValueError(f"{path.name}/{n}: sha256 mismatch")
        return meta

    def load_latest(self) -> tuple[dict, dict, dict] | None:
        """(weights, train_state, meta) of the newest checkpoint that verifies; older ones are tried if it is corrupt."""
        for step, p in reversed(self.list()):
            try:
                meta = self.verify(p)
                return load_file(str(p / "model.safetensors")), torch.load(p / "train_state.pt", weights_only=False), meta
            except Exception as e:  # noqa: BLE001
                self.log({"event": "checkpoint_corrupt", "path": p.name, "error": str(e)})
        return None


# ---- hub upload -------------------------------------------------------------------------------------------------------------
class HubBackend(Protocol):
    def put_file(self, local: Path, path_in_repo: str) -> None: ...
    def remote_sha256(self, path_in_repo: str) -> str | None: ...


def check_repo_path(path: str, prefix: str) -> str:
    path = path.replace("\\", "/")
    parts = path.split("/")
    if (not path.startswith(prefix) or path.startswith("/") or ".." in parts or "" in parts[:-1]
            or any(p in FORBIDDEN_PARTS for p in parts)):
        raise ValueError(f"refusing to write outside the run prefix {prefix!r}: {path}")
    return path


class BackgroundUploader:
    """Uploads on a daemon thread. submit() never blocks and never raises into training: if a job is still running, the new one waits
    in a queue of length 1 (newer replaces older); failures are logged. After each file the remote sha256 is compared; mismatches are
    retried (3 attempts) and reported as `upload_failed`."""

    def __init__(self, backend: HubBackend, prefix: str, log: Callable[[dict], None] | None = None, retries: int = 3, backoff_s: float = 2.0):
        if not PREFIX_RE.match(prefix):
            raise ValueError(f"upload prefix must look like 'train/<run>/' (own prefix only), got {prefix!r}")
        self.backend, self.prefix, self.retries, self.backoff = backend, prefix, retries, backoff_s
        self.log = log or (lambda e: None)
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._pins: set[Path] = set()
        self._lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        threading.Thread(target=self._run, daemon=True).start()

    def pinned(self) -> set[Path]:
        with self._lock:
            return set(self._pins)

    def submit(self, pin: Path | None, files: list[Path], subdir: str) -> None:
        job = (pin, files, subdir)
        with self._lock:
            if pin is not None:
                self._pins.add(pin)
            self._idle.clear()
        try:
            self._q.put_nowait(job)
        except queue.Full:
            try:
                old = self._q.get_nowait()                    # drop the older waiting job, keep the newer
                self._unpin(old[0])
                self.log({"event": "upload_skipped", "reason": "superseded", "subdir": old[2]})
            except queue.Empty:
                pass
            self._q.put_nowait(job)

    def _unpin(self, p):
        with self._lock:
            self._pins.discard(p)

    def _run(self) -> None:
        while True:
            pin, files, subdir = self._q.get()
            try:
                for f in files:
                    self._upload_one(Path(f), f"{self.prefix}{subdir}/{Path(f).name}")
            except Exception as e:  # noqa: BLE001
                self.log({"event": "upload_failed", "subdir": subdir, "error": f"{type(e).__name__}: {e}"})
            finally:
                self._unpin(pin)
                if self._q.empty():
                    self._idle.set()

    def _upload_one(self, local: Path, repo_path: str) -> None:
        repo_path = check_repo_path(repo_path, self.prefix)
        want = sha256_file(local)
        last = None
        for attempt in range(1, self.retries + 1):
            try:
                self.backend.put_file(local, repo_path)
                got = self.backend.remote_sha256(repo_path)
                if got == want:
                    self.log({"event": "upload_ok", "path": repo_path, "sha256": want})
                    return
                last = f"hash mismatch (local {want[:12]}, remote {str(got)[:12]})"
            except Exception as e:  # noqa: BLE001
                last = f"{type(e).__name__}: {e}"
            time.sleep(self.backoff * attempt)
        raise RuntimeError(f"{repo_path}: {last} after {self.retries} attempts")

    def drain(self, timeout_s: float = 300.0) -> bool:
        return self._idle.wait(timeout_s)


class HfHubBackend:
    """Real backend (huggingface_hub). Token only from the environment. UNTESTED against the real hub in this repo (no token here)."""

    def __init__(self, repo_id: str, repo_type: str = "dataset"):
        from huggingface_hub import HfApi
        self.api, self.repo_id, self.repo_type = HfApi(), repo_id, repo_type
        info = self.api.repo_info(repo_id, repo_type=repo_type)
        if getattr(info, "private", None) is not True:
            raise RuntimeError(f"{repo_id} is not private; refusing to upload checkpoints")

    def put_file(self, local: Path, path_in_repo: str) -> None:
        self.api.upload_file(path_or_fileobj=str(local), path_in_repo=path_in_repo, repo_id=self.repo_id, repo_type=self.repo_type)

    def remote_sha256(self, path_in_repo: str) -> str | None:
        info = self.api.get_paths_info(self.repo_id, [path_in_repo], repo_type=self.repo_type)
        if not info:
            return None
        lfs = getattr(info[0], "lfs", None)
        sha = getattr(lfs, "sha256", None) if lfs is not None else None
        if sha:
            return sha
        from huggingface_hub import hf_hub_download     # small non-LFS file: download and hash
        return sha256_file(hf_hub_download(self.repo_id, path_in_repo, repo_type=self.repo_type))

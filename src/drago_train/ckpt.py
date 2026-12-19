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

from .hubretry import HubDeadline, HubPermanentError, is_permanent, is_temporary, wait_for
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
    def save(self, step: int, weights: dict[str, torch.Tensor], train_state: dict, meta: dict | None = None, upload: bool = True) -> Path:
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
        if self.uploader is not None and upload:
            self.uploader.submit(final, [final / "model.safetensors", final / "train_state.pt", final / "meta.json"], f"ckpt-{step:08d}")
        self._retire()
        return final

    def save_milestone(self, step: int, weights: dict[str, torch.Tensor], info: dict, dtype: str = "fp16") -> Path:
        """Weights-only checkpoint kept for the whole run (never retired). dtype "fp16" (legacy) or "fp32" (full-precision weights)."""
        p = self.root / "milestones" / f"step-{step:08d}.safetensors"
        tmp = p.with_suffix(".tmp")
        cast = (lambda v: v.float()) if dtype == "fp32" else (lambda v: v.half())
        save_file({k: cast(v.detach().to("cpu")).contiguous() for k, v in weights.items()}, str(tmp))
        os.replace(tmp, p)
        (p.with_suffix(".json")).write_text(json.dumps({"step": step, "sha256": sha256_file(p), "dtype": dtype, **info}), encoding="utf-8")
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
    retried (3 attempts) and reported as `upload_failed`.
    Rate limits and network drops (429, 5xx, connection, timeout: `hubretry`) are retried up to `retries` times with waits growing from `backoff_s` to 16 x `backoff_s`
    (the server's Retry-After is honoured); a 401 / 403 / 404 fails at once. No wait runs past `deadline` (epoch s, the session's MAX_HOURS). A job that still failed is
    KEPT (its local checkpoint stays pinned, so retention cannot delete it) and is retried at the next submit() and by retry_failed() at session end."""

    def __init__(self, backend: HubBackend, prefix: str, log: Callable[[dict], None] | None = None, retries: int = 8, backoff_s: float = 15.0,
                 deadline: float | None = None, sleep: Callable[[float], None] = time.sleep):
        if not PREFIX_RE.match(prefix):
            raise ValueError(f"upload prefix must look like 'train/<run>/' (own prefix only), got {prefix!r}")
        self.backend, self.prefix, self.retries, self.backoff = backend, prefix, retries, backoff_s
        self.deadline, self._sleep = deadline, sleep
        self._failed: list[tuple] = []
        self.log = log or (lambda e: None)
        self._q: queue.Queue = queue.Queue()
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
        self._requeue_failed(superseding_resume=pin is not None)
        with self._lock:
            if pin is not None:
                self._pins.add(pin)
            self._idle.clear()
        if pin is not None:                                   # a newer resume checkpoint supersedes an OLDER WAITING one; milestones and manifests (pin None) are never dropped
            with self._q.mutex:
                old = [j for j in self._q.queue if j[0] is not None]
                for j in old:
                    self._q.queue.remove(j)
            for j in old:
                self._unpin(j[0])
                self.log({"event": "upload_skipped", "reason": "superseded", "subdir": j[2]})
        self._q.put(job)

    def _unpin(self, p):
        with self._lock:
            self._pins.discard(p)

    def _remember_failed(self, job: tuple) -> None:
        pin, files, subdir = job
        with self._lock:
            keep = []
            for j in self._failed:
                if j[2] == subdir and [Path(x).name for x in j[1]] == [Path(x).name for x in files] or (pin is not None and j[0] is not None):
                    if j[0] is not None and j[0] != pin:
                        self._pins.discard(j[0])                    # an older failed resume checkpoint is covered by the newer one
                else:
                    keep.append(j)
            self._failed = keep + [job]

    def failed_jobs(self) -> int:
        with self._lock:
            return len(self._failed)

    def _requeue_failed(self, superseding_resume: bool = False) -> int:
        """Put failed jobs back in the queue. A failed resume checkpoint is dropped (unpinned) when a newer resume checkpoint is being submitted."""
        with self._lock:
            jobs, self._failed = self._failed, []
        n = 0
        for j in jobs:
            if j[0] is not None and superseding_resume:
                self._unpin(j[0])
                self.log({"event": "upload_skipped", "reason": "superseded", "subdir": j[2]})
                continue
            with self._lock:
                self._idle.clear()
            self._q.put(j)
            n += 1
            self.log({"event": "upload_requeued", "subdir": j[2]})
        return n

    def retry_failed(self) -> int:
        """Session end: queue every failed upload again (call drain() afterwards)."""
        return self._requeue_failed(False)

    def _run(self) -> None:
        while True:
            job = self._q.get()
            pin, files, subdir = job
            ok, perm = True, False
            try:
                for f in files:
                    self._upload_one(Path(f), f"{self.prefix}{subdir}/{Path(f).name}" if subdir else f"{self.prefix}{Path(f).name}")
            except Exception as e:  # noqa: BLE001
                ok, perm = False, isinstance(e, HubPermanentError)
                self.log({"event": "upload_failed", "subdir": subdir, "error": f"{type(e).__name__}: {e}", "kept_for_retry": not isinstance(e, HubPermanentError)})
            finally:
                if ok or perm:
                    self._unpin(pin)
                else:
                    self._remember_failed(job)
                if self._q.empty():
                    self._idle.set()

    def _upload_one(self, local: Path, repo_path: str) -> None:
        repo_path = check_repo_path(repo_path, self.prefix)
        want = sha256_file(local)
        last, soft, attempt = None, 0, 0
        soft_max = min(3, self.retries)
        while attempt < self.retries:
            attempt += 1
            exc: Exception | None = None
            try:
                self.backend.put_file(local, repo_path)
                got = self.backend.remote_sha256(repo_path)
                if got == want:
                    self.log({"event": "upload_ok", "path": repo_path, "sha256": want})
                    return
                last = f"hash mismatch (local {want[:12]}, remote {str(got)[:12]})"
            except Exception as e:  # noqa: BLE001
                exc, last = e, f"{type(e).__name__}: {e}"
                if is_permanent(e):
                    raise HubPermanentError(f"{repo_path}: permanent Hub error, not retried: {last[:300]}") from e
            if exc is not None and is_temporary(exc):
                w = wait_for(attempt, exc, self.backoff, self.backoff * 16)
            else:                                           # hash mismatch or an unclassified error: a few quick retries
                soft += 1
                if soft >= soft_max:
                    break
                w = self.backoff * soft
            if attempt >= self.retries:
                break
            if self.deadline is not None and time.time() + w > self.deadline:
                raise HubDeadline(f"{repo_path}: {last[:200]}; the {w:.0f} s wait would pass the session deadline (kept for retry)")
            self.log({"event": "upload_retry", "path": repo_path, "attempt": attempt, "wait_s": round(w, 1), "error": last[:200]})
            self._sleep(w)
        raise RuntimeError(f"{repo_path}: {last} after {attempt} attempts")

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

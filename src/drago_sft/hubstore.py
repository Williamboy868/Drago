"""RFC-0005 Addendum 2 R4: hub storage and resume-state retention of the SFT runs.

Resume states live under train/sft-rfc0005-<run>/checkpoints/ckpt-<step>/. Every deletion goes through `prune_resume`, which refuses any
path outside that folder and any prefix that is not an SFT run, so pretraining checkpoints, the base model, final weights and data cannot
be reached. Deletion is OFF unless the caller passes the explicit flag (the human approved it on 2026-12-25; the notebooks pass it)."""
from __future__ import annotations

import re
from pathlib import Path

from drago_train.ckpt import BackgroundUploader, HfHubBackend

FREE_FLOOR_GB = 10.0
SFT_PREFIX_RE = re.compile(r"^train/sft-rfc0005-[A-Za-z0-9._-]+/$")
RESUME_DIR = "checkpoints/"
STATE_RE = re.compile(r"^(ckpt-\d{8})/(model\.safetensors|train_state\.pt|meta\.json)$")
BYTES_FINAL, BYTES_STATE = 4, 12                  # per parameter: fp32 weights; weights + AdamW moments


def guard_resume_path(path: str, prefix: str) -> str:
    """The path, if it lies under this SFT run's checkpoints/ folder; else ValueError."""
    if not SFT_PREFIX_RE.match(prefix):
        raise ValueError(f"not an SFT run prefix, nothing may be deleted there: {prefix!r}")
    parts = path.split("/")
    if "\\" in path or ".." in parts or "" in parts or not path.startswith(prefix + RESUME_DIR):
        raise ValueError(f"refusing to delete outside {prefix + RESUME_DIR!r}: {path}")
    return path


def prune_resume(backend, prefix: str, keep: int = 0, log=None) -> list[str]:
    """Delete the resume states of one SFT run, keeping the `keep` newest complete ones (those with a meta.json). Returns the paths."""
    if not SFT_PREFIX_RE.match(prefix):
        raise ValueError(f"not an SFT run prefix, nothing may be deleted there: {prefix!r}")
    base = prefix + RESUME_DIR
    states: dict[str, list[str]] = {}
    for f in backend.list_files(base):
        guard_resume_path(f, prefix)
        m = STATE_RE.match(f[len(base):])
        if m:
            states.setdefault(m.group(1), []).append(f)
    complete = sorted(s for s, v in states.items() if any(f.endswith("/meta.json") for f in v))
    kept = set(complete[-keep:]) if keep > 0 else set()
    doomed = sorted(f for s, v in states.items() if s not in kept for f in v)
    if doomed:
        backend.delete_files([guard_resume_path(f, prefix) for f in doomed])
        if log:
            log({"event": "resume_pruned", "files": doomed, "kept": sorted(kept)})
    return doomed


class SftUploader(BackgroundUploader):
    """BackgroundUploader whose resume states go to <prefix>checkpoints/. With delete_resume, `remote_keep` states stay on the hub: the
    older ones are deleted only after the new one is uploaded and every file's remote sha256 verified (meta.json goes last)."""

    def __init__(self, backend, prefix: str, log=None, *, delete_resume: bool = False, remote_keep: int = 1, resume_uploads: bool = True, **kw):
        super().__init__(backend, prefix, log, **kw)
        self.delete_resume, self.remote_keep, self.resume_uploads = delete_resume, max(1, remote_keep), resume_uploads

    def submit(self, pin, files, subdir) -> None:
        if pin is not None:                           # a resume state (milestones and manifests have no pin)
            if not self.resume_uploads:
                self.log({"event": "upload_skipped", "reason": "resume uploads off", "subdir": subdir})
                return
            subdir = RESUME_DIR + subdir
        super().submit(pin, files, subdir)

    def _upload_one(self, local: Path, repo_path: str) -> None:
        super()._upload_one(local, repo_path)
        if self.delete_resume and Path(local).name == "meta.json" and repo_path.startswith(self.prefix + RESUME_DIR):
            try:
                prune_resume(self.backend, self.prefix, self.remote_keep, self.log)
            except Exception as e:  # noqa: BLE001  (a failed deletion never fails a verified upload)
                self.log({"event": "resume_prune_failed", "error": f"{type(e).__name__}: {e}"})


class SftBackend(HfHubBackend):
    def list_files(self, prefix: str) -> list[str]:
        from huggingface_hub.utils import EntryNotFoundError
        try:
            tree = self.api.list_repo_tree(self.repo_id, path_in_repo=prefix.rstrip("/"), recursive=True, repo_type=self.repo_type)
            return sorted(e.path for e in tree if getattr(e, "size", None) is not None)
        except EntryNotFoundError:
            return []

    def delete_files(self, paths: list[str]) -> None:
        from huggingface_hub import CommitOperationDelete
        self.api.create_commit(self.repo_id, [CommitOperationDelete(path_in_repo=p) for p in paths], repo_type=self.repo_type,
                               commit_message="rfc0005: delete superseded SFT resume states")

    def used_storage(self) -> int | None:
        """Bytes the repo occupies as the hub counts them (history included); None if the hub does not say."""
        try:
            return self.api.repo_info(self.repo_id, repo_type=self.repo_type, expand=["usedStorage"]).used_storage
        except Exception:  # noqa: BLE001
            return None


class ResumeReader:
    """A hubio reader that shows <prefix>checkpoints/... as <prefix>..., so restore_latest_checkpoint works unchanged."""

    def __init__(self, reader, prefix: str):
        self.reader, self.prefix = reader, prefix

    def list_files(self, prefix: str) -> list[str]:
        base = self.prefix + RESUME_DIR
        return [self.prefix + f[len(base):] for f in self.reader.list_files(base)]

    def download(self, repo_path: str, local: Path) -> Path:
        if repo_path.startswith(self.prefix):
            repo_path = self.prefix + RESUME_DIR + repo_path[len(self.prefix):]
        return self.reader.download(repo_path, local)


def projected_peak_gb(params: int, run_hours: float, interval_s: float, n_runs: int, delete_resume: bool, resume_uploads: bool = True) -> float:
    """Peak bytes the block adds to the hub, in GB: every run's final weights, plus the resume states (all of them while deletion is
    off; at most two of the running run while it is on)."""
    saves = int(run_hours * 3600 // interval_s) if resume_uploads else 0
    states = min(saves, 2) if delete_resume else saves * n_runs
    return params * (n_runs * BYTES_FINAL + states * BYTES_STATE) / 1e9


def storage_check(free_gb: float, peak_gb: float) -> bool:
    return peak_gb + FREE_FLOOR_GB <= free_gb


def namespace_private_gb(api, namespace: str) -> float:
    """Cross-check for the human's free-storage figure: file sizes at the head of every private repo of the namespace (history not
    counted, so this is a lower bound of what the settings page shows)."""
    total = 0
    for kind, listing in (("model", api.list_models), ("dataset", api.list_datasets), ("space", api.list_spaces)):
        for r in listing(author=namespace):
            if getattr(r, "private", False):
                total += sum(getattr(e, "size", 0) or 0 for e in api.list_repo_tree(r.id, recursive=True, repo_type=kind))
    return total / 1e9

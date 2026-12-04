"""Private Hugging Face dataset repo access. Token comes ONLY from the environment (HF_TOKEN) / platform secrets.

`HubState` is the durable store for resumable runs on ephemeral machines (Kaggle): shard parquet files live at their
natural paths; done markers, dedup state and other resume metadata live under `_state/`. Every writer first checks
that the repo is PRIVATE and refuses otherwise.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Callable

FORBIDDEN_PARTS = ("eval_vault", "audits", ".claude")
STATE_PREFIX = "_state/"
HOLDOUT_README = ("# holdout_staging: NOT FOR TRAINING\n\nHeld-out evaluation material routed away from training. "
                  "Private path only; the evaluation-statistician moves it into the evaluation vault. Never read this folder from a training job.\n")


class PublicRepoError(RuntimeError):
    """Raised when a target repo is (or may be) public. Nothing is uploaded."""


def _api():
    from huggingface_hub import HfApi
    # token=None -> huggingface_hub reads HF_TOKEN / cached login itself. We never read, print or store it.
    return HfApi()


def have_token() -> bool:
    return bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))


def kaggle_secret_to_env(name: str = "HF_TOKEN") -> bool:
    """On Kaggle, copy the secret into the environment (not printed). Returns True if available."""
    if os.environ.get(name):
        return True
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
        os.environ[name] = UserSecretsClient().get_secret(name)
        return True
    except Exception:  # noqa: BLE001
        return False


def ensure_private(api: Any, repo_id: str) -> None:
    """Create the dataset repo as private if missing; refuse if it exists and is not private."""
    exists = True
    try:
        info = api.repo_info(repo_id, repo_type="dataset")
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ in ("RepositoryNotFoundError", "EntryNotFoundError") or "404" in str(e):
            exists = False
        else:
            raise
    if not exists:
        api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=False)
        info = api.repo_info(repo_id, repo_type="dataset")
    if getattr(info, "private", None) is not True:
        raise PublicRepoError(f"{repo_id} is not private; refusing to upload (data stays private until the Stage 10 release gate)")


def ensure_private_repo(repo_id: str) -> None:
    ensure_private(_api(), repo_id)


def _check_path(rel: str) -> str:
    rel = rel.replace("\\", "/")
    if any(part in FORBIDDEN_PARTS for part in rel.split("/")) or rel.startswith("/") or ".." in rel.split("/"):
        raise ValueError(f"refusing to upload forbidden path: {rel}")
    return rel


def to_repo_path(rel: str) -> str:
    """Local out-dir relative path -> repo path. Resume metadata goes under _state/, data at its natural path."""
    rel = _check_path(rel)
    if (rel.endswith((".done.json", ".failed.json")) or rel in ("holdout_selection.json", "state/dedup_state.pkl")
            or rel.startswith(("native_review/", "state/bible_ngrams/"))):
        return STATE_PREFIX + rel
    return rel


def from_repo_path(path: str) -> str:
    return path[len(STATE_PREFIX):] if path.startswith(STATE_PREFIX) else path


def push_folder(local_dir: str | Path, repo_id: str) -> None:
    """Resumable bulk upload (chunked, hash-checked by huggingface_hub)."""
    api = _api()
    ensure_private(api, repo_id)
    if hasattr(api, "upload_large_folder"):          # huggingface_hub >= 0.25; Kaggle may ship an older 0.x
        api.upload_large_folder(repo_id=repo_id, folder_path=str(local_dir), repo_type="dataset")
    else:
        api.upload_folder(repo_id=repo_id, folder_path=str(local_dir), repo_type="dataset")


def push_files(local_dir: str | Path, rel_paths: list[str], repo_id: str) -> None:
    HubState(repo_id).push(local_dir, rel_paths, delete_local=False)


def pull_folder(local_dir: str | Path, repo_id: str) -> None:
    HubState(repo_id).pull_state(local_dir)


class HubState:
    """Durable store on a private HF dataset repo. `api` and `downloader` are injectable for tests."""

    def __init__(self, repo_id: str, api: Any = None, downloader: Callable[..., str] | None = None):
        self.repo_id = repo_id
        self.api = api or _api()
        self._downloader = downloader
        self._checked = False

    def _private(self) -> None:
        if not self._checked:
            ensure_private(self.api, self.repo_id)
            self._checked = True

    def list_files(self, prefix: str = "") -> list[str]:
        return sorted(f for f in self.api.list_repo_files(self.repo_id, repo_type="dataset") if f.startswith(prefix))

    def download(self, repo_path: str, local_path: str | Path) -> Path:
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if self._downloader:
            self._downloader(self.repo_id, repo_path, local_path)
        else:
            from huggingface_hub import hf_hub_download
            tmp = hf_hub_download(repo_id=self.repo_id, repo_type="dataset", filename=repo_path)
            shutil.copyfile(tmp, local_path)
            try:
                os.remove(Path(tmp).resolve())            # do not keep a second copy in the HF cache (20 GB disk)
            except OSError:
                pass
        return local_path

    def pull_state(self, out_dir: str | Path) -> int:
        """Download everything under _state/ (done markers, dedup state, holdout selection, native-review samples)."""
        out = Path(out_dir)
        n = 0
        for f in self.list_files(STATE_PREFIX):
            self.download(f, out / from_repo_path(f))
            n += 1
        return n

    def pull_file(self, rel: str, out_dir: str | Path) -> Path:
        """Fetch one data file (e.g. a stage1 shard for the global reduce) to out_dir/rel."""
        return self.download(to_repo_path(rel), Path(out_dir) / rel)

    def sha_map(self, prefix: str) -> dict[str, str]:
        """repo path -> sha256 (LFS) for files under prefix; empty if the API cannot provide it."""
        out = {}
        try:
            for e in self.api.list_repo_tree(self.repo_id, repo_type="dataset", recursive=True):
                lfs = getattr(e, "lfs", None)
                if e.path.startswith(prefix) and lfs is not None:
                    out[e.path] = lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]
        except Exception:  # noqa: BLE001
            pass
        return out

    def push(self, out_dir: str | Path, rel_paths: list[str], delete_local: bool = True) -> None:
        """One commit with all given files (so a shard's parquet and its done marker land together), then free local disk.

        Deletes local *.parquet only after a successful commit; markers, state and small reports stay local."""
        from huggingface_hub import CommitOperationAdd
        self._private()
        out = Path(out_dir)
        rels = [r for r in dict.fromkeys(x.replace("\\", "/") for x in rel_paths) if (out / r).exists()]
        if not rels:
            return
        ops = [CommitOperationAdd(path_in_repo=to_repo_path(r), path_or_fileobj=str(out / r)) for r in rels]
        if any(r.startswith("holdout_staging/") for r in rels):
            ops.append(CommitOperationAdd(path_in_repo="holdout_staging/README.md", path_or_fileobj=HOLDOUT_README.encode("utf-8")))
        self.api.create_commit(repo_id=self.repo_id, repo_type="dataset", operations=ops, commit_message="drago_data shard artifacts")
        if delete_local:
            for r in rels:
                if r.endswith(".parquet"):
                    try:
                        os.remove(out / r)
                    except OSError:
                        pass

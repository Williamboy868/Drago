"""Private Hugging Face dataset repo access. Token comes ONLY from the environment (HF_TOKEN) / platform secrets.

`HubState` is the durable store for resumable runs on ephemeral machines (Kaggle): shard parquet files live at their
natural paths; done markers, dedup state and other resume metadata live under `_state/`. Every writer first checks
that the repo is PRIVATE and refuses otherwise.
"""
from __future__ import annotations

import atexit
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable

FORBIDDEN_PARTS = ("eval_vault", "audits", ".claude")
STATE_PREFIX = "_state/"
HOLDOUT_README = ("# holdout_staging: NOT FOR TRAINING\n\nHeld-out evaluation material routed away from training. "
                  "Private path only; the evaluation-statistician moves it into the evaluation vault. Never read this folder from a training job.\n")


class PublicRepoError(RuntimeError):
    """Raised when a target repo is (or may be) public. Nothing is uploaded."""


class HubRetryBudgetExhausted(RuntimeError):
    """A rate-limited hub write could not be completed within the remaining wall-clock budget. Callers exit cleanly (code 3):
    nothing is lost, because anything not yet committed has no done marker on the hub and is re-processed next session."""


def is_rate_limit(e: BaseException) -> bool:
    resp = getattr(e, "response", None)
    if getattr(resp, "status_code", None) == 429:
        return True
    m = str(e).lower()
    return "429" in m and ("rate limit" in m or "too many requests" in m) or "exceeded the rate limit" in m


_UNIT_S = {"s": 1, "m": 60, "h": 3600}


def retry_hint_seconds(e: BaseException) -> float | None:
    """Seconds the server asks us to wait: Retry-After header, else 'retry/try again in N second|minute|hour' in the message."""
    headers = getattr(getattr(e, "response", None), "headers", None) or {}
    try:
        v = headers.get("Retry-After") or headers.get("retry-after")
        if v is not None:
            return float(v)
    except (TypeError, ValueError, AttributeError):
        pass
    m = re.search(r"(?:retry|try again)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*(h|m|s)[a-z]*", str(e), re.I)
    return float(m.group(1)) * _UNIT_S[m.group(2).lower()] if m else None


def call_with_rate_limit_retry(fn: Callable[[], Any], remaining_s: Callable[[], float] | None = None, what: str = "hub write",
                               base_wait: float = 60.0, max_wait: float = 900.0, sleep: Callable[[float], None] = time.sleep,
                               log: Callable[[str], None] = print) -> Any:
    """Run fn(); on HTTP 429 wait (server hint, else base_wait * 2**n capped at max_wait) and retry. Total waiting never exceeds
    the remaining budget: if the next wait would not fit, raise HubRetryBudgetExhausted. Other errors propagate unchanged."""
    waited, n = 0.0, 0
    while True:
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if not is_rate_limit(e):
                raise
            hint = retry_hint_seconds(e)
            wait = min(max_wait, (hint + 5.0) if hint is not None else base_wait * 2 ** n)   # small margin after a server hint
            left = remaining_s() if remaining_s else float("inf")
            if hint is not None and hint + 5.0 > max_wait:
                wait = hint + 5.0                                   # an explicit server hint is honoured even above the cap
            if waited + wait > left:
                raise HubRetryBudgetExhausted(f"{what}: HTTP 429 and the next wait ({wait:.0f}s) exceeds the remaining budget "
                                              f"({max(0.0, left - waited):.0f}s)") from e
            log(f"[hub] {what}: rate limited (429); waiting {wait:.0f}s before retry {n + 1}")
            sleep(wait)
            waited += wait
            n += 1


# Process-wide 429 budget for reads done OUTSIDE HubState (HF adapters, HfFileSystem opens). build_pipeline points it at the run clock.
_BUDGET: dict[str, Callable[[], float] | None] = {"remaining_s": None}


def set_rate_limit_budget(remaining_s: Callable[[], float] | None) -> None:
    _BUDGET["remaining_s"] = remaining_s


def retry_429(fn: Callable[[], Any], what: str, **kw: Any) -> Any:
    """Run a hub READ (listing, footer, HEAD/GET) with 429 back-off honouring Retry-After, inside the process-wide budget."""
    return call_with_rate_limit_retry(fn, kw.pop("remaining_s", None) or _BUDGET["remaining_s"], what, **kw)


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
    if (rel.endswith((".done.json", ".failed.json")) or rel in ("holdout_selection.json", "state/dedup_state.pkl", "state/decontam_state.json", "state/stage2_rules.json", "state/light_state.pkl")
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

    def __init__(self, repo_id: str, api: Any = None, downloader: Callable[..., str] | None = None,
                 remaining_s: Callable[[], float] | None = None, sleep: Callable[[float], None] = time.sleep):
        self.repo_id = repo_id
        self.api = api or _api()
        self._downloader = downloader
        self._checked = False
        self._tree: set[str] | None = None
        self._tree_t = 0.0
        self.n_listings = 0
        self.remaining_s = remaining_s            # wall-clock budget for 429 back-off (None = unbounded)
        self._sleep = sleep

    def _retry(self, fn: Callable[[], Any], what: str) -> Any:
        return call_with_rate_limit_retry(fn, self.remaining_s, what, sleep=self._sleep)

    def _private(self) -> None:
        if not self._checked:
            self._retry(lambda: ensure_private(self.api, self.repo_id), 'repo check')
            self._checked = True

    # ---- ONE repo listing per session: every existence / prefix question is answered from this cache ----
    TREE_TTL_S = 900.0

    def _tree_files(self, refresh: bool = False) -> list[str]:
        now = time.monotonic()
        if refresh or self._tree is None or now - self._tree_t > self.TREE_TTL_S:
            self._tree = set(self._retry(lambda: self.api.list_repo_files(self.repo_id, repo_type="dataset"), "list files"))
            self._tree_t = now
            self.n_listings += 1
        return self._tree  # type: ignore[return-value]

    def list_files(self, prefix: str = "", refresh: bool = False) -> list[str]:
        """Files under `prefix`. Served from a per-session cache (refreshed on `refresh=True`, after TTL_S, and kept exact for our own
        commits), so loops never cost one hub call per query. Writers OTHER than this process show up after a refresh."""
        return sorted(f for f in self._tree_files(refresh) if f.startswith(prefix))

    def exists(self, repo_path: str) -> bool:
        return repo_path in self._tree_files()

    def _tree_update(self, adds: list[str], deletes: list[str] = ()) -> None:
        if self._tree is not None:
            self._tree.difference_update(deletes)
            self._tree.update(adds)

    def _http_get(self, repo_path: str, dest: Path) -> None:
        """Plain GET of one file (no preceding HEAD: hf_hub_download costs two requests per file). Atomic via .part."""
        from huggingface_hub import hf_hub_url
        from huggingface_hub.utils import build_hf_headers, get_session, hf_raise_for_status
        url = hf_hub_url(self.repo_id, repo_path, repo_type="dataset")
        part = dest.with_name(dest.name + ".part")
        with get_session().get(url, headers=build_hf_headers(), stream=True, timeout=60) as r:
            hf_raise_for_status(r)
            with open(part, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        os.replace(part, dest)

    def _hub_download_legacy(self, repo_path: str, dest: Path) -> None:
        from huggingface_hub import hf_hub_download
        tmp = hf_hub_download(repo_id=self.repo_id, repo_type="dataset", filename=repo_path)
        shutil.copyfile(tmp, dest)
        try:
            os.remove(Path(tmp).resolve())            # do not keep a second copy in the HF cache (20 GB disk)
        except OSError:
            pass

    def _fetch(self, repo_path: str, dest: Path) -> None:
        try:
            self._http_get(repo_path, dest)
        except Exception as e:  # noqa: BLE001
            if is_rate_limit(e):
                raise                                  # handled by the retry wrapper (Retry-After)
            self._hub_download_legacy(repo_path, dest)  # unknown transport problem / 404: the library path decides (and raises properly)

    def download(self, repo_path: str, local_path: str | Path) -> Path:
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if self._downloader:
            self._retry(lambda: self._downloader(self.repo_id, repo_path, local_path), f"download {repo_path}")
        else:
            self._retry(lambda: self._fetch(repo_path, local_path), f"download {repo_path}")
        return local_path

    # resume markers: content never changes once written, so a local copy is final (everything else under _state/ is always refreshed)
    _KEEP_IF_LOCAL = (".done.json", ".failed.json")

    def pull_state(self, out_dir: str | Path, refresh: bool = True, exclude: tuple[str, ...] = ()) -> int:
        """Download everything under _state/ (done markers, dedup state, holdout selection, native-review samples). One tree listing; markers
        already present locally are not fetched again. `exclude` = repo paths not to download (the other reduce's state pickle).
        Returns the number of files actually downloaded."""
        out = Path(out_dir)
        n = 0
        for f in self.list_files(STATE_PREFIX, refresh=refresh):
            dest = out / from_repo_path(f)
            if f in exclude or (f.endswith(self._KEEP_IF_LOCAL) and dest.exists()):
                continue
            self.download(f, dest)
            n += 1
        return n

    def pull_file(self, rel: str, out_dir: str | Path) -> Path:
        """Fetch one data file (e.g. a stage1 shard for the global reduce) to out_dir/rel."""
        return self.download(to_repo_path(rel), Path(out_dir) / rel)

    def sha_map(self, prefix: str) -> dict[str, str]:
        """repo path -> sha256 (LFS) for files under prefix; empty if the API cannot provide it."""
        out = {}

        def walk() -> None:
            for e in self.api.list_repo_tree(self.repo_id, repo_type="dataset", recursive=True):
                lfs = getattr(e, "lfs", None)
                if e.path.startswith(prefix) and lfs is not None:
                    out[e.path] = lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]
        try:
            self._retry(walk, "list tree")
        except HubRetryBudgetExhausted:
            raise
        except Exception:  # noqa: BLE001
            pass
        return out

    def push(self, out_dir: str | Path, rel_paths: list[str], delete_local: bool = True) -> None:
        """One commit with all given files (so a shard's parquet and its done marker land together), then free local disk.
        429s are retried with back-off inside the remaining time budget (HubRetryBudgetExhausted if it runs out).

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
        self._retry(lambda: self.api.create_commit(repo_id=self.repo_id, repo_type="dataset", operations=ops,
                                                   commit_message=f"drago_data artifacts ({len(rels)} files)"), "commit")
        self._tree_update([o.path_in_repo for o in ops])
        if delete_local:
            for r in rels:
                if r.endswith(".parquet"):
                    try:
                        os.remove(out / r)
                    except OSError:
                        pass


    def commit_ops(self, adds: dict[str, bytes] | None = None, deletes: list[str] | None = None, message: str = "drago_data update",
                   batch: int = 400) -> int:
        """Small-bytes adds and path deletes as few commits as possible (HF allows ~128 commits/hour/repo): deletes are chunked by
        `batch` ops; the adds ride in the LAST commit. Deletes are listed explicitly (never folder deletes), so a prefix typo cannot
        take out a sibling. Returns the number of commits. 429s are retried inside the remaining budget."""
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        self._private()
        dels = [_check_path(p) for p in dict.fromkeys(deletes or [])]
        chunks = [dels[i:i + batch] for i in range(0, len(dels), batch)] or [[]]
        n = 0
        for i, chunk in enumerate(chunks):
            ops: list[Any] = [CommitOperationDelete(path_in_repo=p) for p in chunk]
            if i == len(chunks) - 1:
                ops += [CommitOperationAdd(path_in_repo=_check_path(p), path_or_fileobj=b) for p, b in (adds or {}).items()]
            if not ops:
                continue
            self._retry(lambda ops=ops: self.api.create_commit(repo_id=self.repo_id, repo_type="dataset", operations=ops,
                                                               commit_message=f"{message} ({len(ops)} ops)"), "commit")
            self._tree_update([o.path_in_repo for o in ops if isinstance(o, CommitOperationAdd)],
                              [o.path_in_repo for o in ops if isinstance(o, CommitOperationDelete)])
            n += 1
        return n

    def read_bytes(self, repo_path: str, refresh: bool = False) -> bytes | None:
        """Content of one small repo file, or None if it does not exist."""
        import tempfile
        if repo_path not in self._tree_files(refresh):          # cached listing: no per-call hub request for the existence check
            return None
        with tempfile.TemporaryDirectory() as td:
            return self.download(repo_path, Path(td) / "f").read_bytes()


class BatchedPusher:
    """Buffers shard artifacts and commits them together, to stay far below the Hub's 128 commits/hour/repo limit.

    Use as the pipeline's `on_artifacts`. Files stay on local disk until a commit succeeds (parquet is deleted only then). A shard's
    parquet and its done marker are always added in ONE call and committed in ONE commit, so a marker is on the hub only together
    with its data; shards still buffered when a session dies have no marker on the hub and are re-processed next session (artifact
    paths are deterministic, so the repeat overwrites instead of duplicating).

    A commit is made when `interval_s` has passed since the last one, or the buffer holds >= `max_files` files / `max_bytes` bytes
    (but never sooner than `min_gap_s` after the previous commit, so size triggers cannot exceed 3600/min_gap_s commits/hour).
    `flush()` is forced (stage ends, TimeBudgetReached, finally, atexit)."""

    def __init__(self, hub: HubState, out_dir: str | Path, interval_s: float = 300.0, max_files: int = 400,
                 max_bytes: int = 2_000_000_000, min_gap_s: float = 180.0, clock: Callable[[], float] = time.monotonic,
                 log: Callable[[str], None] = print):
        self.hub, self.out = hub, Path(out_dir)
        self.interval_s, self.max_files, self.max_bytes, self.min_gap_s = interval_s, max_files, max_bytes, min_gap_s
        self._clock, self.log = clock, log
        self._buf: dict[str, None] = {}
        self._last = clock()
        self.n_commits = 0
        atexit.register(self._atexit)

    def __call__(self, rels: list[str]) -> None:
        self.add(rels)
        self.maybe_flush()

    def add(self, rels: list[str]) -> None:
        for r in rels:
            self._buf[r.replace("\\", "/")] = None

    def pending(self) -> list[str]:
        return [r for r in self._buf if (self.out / r).exists()]

    def _size(self) -> int:
        n = 0
        for r in self.pending():
            try:
                n += (self.out / r).stat().st_size
            except OSError:
                pass
        return n

    def maybe_flush(self) -> bool:
        if not self._buf:
            return False
        age = self._clock() - self._last
        if age >= self.interval_s or (age >= self.min_gap_s and (len(self._buf) >= self.max_files or self._size() >= self.max_bytes)):
            self.flush()
            return True
        return False

    def flush(self) -> None:
        """Commit everything buffered (may raise HubRetryBudgetExhausted; the buffer is then kept intact)."""
        rels = self.pending()
        if rels:
            self.hub.push(self.out, rels, delete_local=True)          # deletes local parquet only after the commit succeeded
            self.n_commits += 1
        self._buf.clear()
        self._last = self._clock()

    def _atexit(self) -> None:
        try:
            if self._buf:
                self.flush()
        except BaseException as e:  # noqa: BLE001 - never raise at interpreter exit; unflushed shards are simply redone
            try:
                self.log(f"[hub] atexit flush failed ({type(e).__name__}: {e}); unflushed shards will be re-processed next session")
            except Exception:  # noqa: BLE001
                pass

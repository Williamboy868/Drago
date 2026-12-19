"""Hub READ paths of the training stack: fetch the training shards a run needs and restore the newest checkpoint of an earlier session.

Both take a small reader object (`list_files(prefix)`, `download(repo_path, local)`), so everything is tested offline against a directory; `HfReader`
is the real one (huggingface_hub, token only from the environment) and is UNTESTED against the real hub here (no token on this machine). Nothing in
this module writes to the hub; checkpoint upload is `ckpt.BackgroundUploader`.

Shards. `shards/<set>/train/manifest.json` (written by drago_shard) lists every training shard with its sha256. `fetch_train_shards` downloads the
manifest and the chosen shards (+ `.docs` tables) into a local directory in the same layout and writes a local manifest that lists only what was
fetched (field `subset` says so). A smoke run does not need 10 GB: `limits` caps the number of shards per stratum per group ("en", "akan"; None =
all). The recipe plan then sees the SUBSET as the pool (an English subset smaller than the run needs is repeated and flagged `over_cap` in the plan; an
Akan subset also changes the Akan pool ratio, so cap English only for a smoke). A subset run is a smoke test, not a data-recipe result.
Resume across sessions. Kaggle's working directory is gone after a session; the next session calls `restore_latest_checkpoint`, which downloads
the newest `train/<run>/ckpt-<step>/` whose files verify against meta.json (sha256), falling back to the previous one.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Protocol

from .hubretry import HubDeadline, HubPermanentError, HubRetryExhausted, call_with_retry, is_not_found  # noqa: F401
from .shards import sha256_file


class VerifiedCache:
    """`<dest>/.verified.json`: name -> [size, mtime_ns, sha256] of files whose sha256 was checked in this or an earlier call. A file that is unchanged (same size and
    mtime) is not re-hashed and of course not re-downloaded, so a resume in the same session costs the manifest request only."""
    def __init__(self, dest: Path):
        self.path, self.d = Path(dest) / ".verified.json", {}
        try:
            self.d = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            self.d = {}

    def ok(self, p: Path, want: str | None) -> bool:
        if not (p.is_file() and want):
            return False
        st = p.stat()
        e = self.d.get(p.name)
        if e and e[0] == st.st_size and e[1] == st.st_mtime_ns and e[2] == want:
            return True
        if sha256_file(p) == want:
            self.d[p.name] = [st.st_size, st.st_mtime_ns, want]
            return True
        return False

    def add(self, p: Path, want: str) -> None:
        st = p.stat()
        self.d[p.name] = [st.st_size, st.st_mtime_ns, want]

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d), encoding="utf-8")
        os.replace(tmp, self.path)


class HubReader(Protocol):
    def list_files(self, prefix: str) -> list[str]: ...
    def download(self, repo_path: str, local: Path) -> Path: ...


class DirReader:
    """A directory laid out like the hub repo (tests, local mirrors)."""
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def list_files(self, prefix: str) -> list[str]:
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file() and p.relative_to(self.root).as_posix().startswith(prefix))

    def download(self, repo_path: str, local: Path) -> Path:
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / repo_path, local)
        return local


class HfReader:
    """Private dataset repo through huggingface_hub (HF_TOKEN from the environment). Refuses a public repo. Every call goes through `hubretry.call_with_retry`:
    8 attempts with waits 15..240 s (server Retry-After honoured, jitter), only for 429 / 5xx / connection / timeout errors; 401 / 403 / 404 fail at once.
    The waits stop at the session deadline (`deadline`, epoch seconds; default from the environment variable DRAGO_HUB_DEADLINE set by the chain)."""
    def __init__(self, repo_id: str, retries: int = 8, backoff_s: float = 15.0, deadline: float | None = None, sleep: Callable[[float], None] = time.sleep):
        from huggingface_hub import HfApi
        self.api, self.repo_id, self.retries, self.backoff, self.sleep = HfApi(), repo_id, retries, backoff_s, sleep
        env = os.environ.get("DRAGO_HUB_DEADLINE")
        self.deadline = deadline if deadline is not None else (float(env) if env else None)
        self.n_requests = 0                             # Hub calls made through this reader (each download is one resolve + one transfer on the Hub side)
        info = self._call(lambda: self.api.repo_info(repo_id, repo_type="dataset"), "repo_info")
        if getattr(info, "private", None) is not True:
            raise RuntimeError(f"{repo_id} is not private; refusing to read training data from it")

    def _call(self, fn, what: str):
        self.n_requests += 1
        return call_with_retry(fn, f"{self.repo_id}: {what}", attempts=self.retries, base_s=self.backoff, deadline=self.deadline, sleep=self.sleep)

    def list_files(self, prefix: str) -> list[str]:
        folder = prefix.rstrip("/")
        try:
            out = self._call(lambda: [e.path for e in self.api.list_repo_tree(self.repo_id, path_in_repo=folder, recursive=True, repo_type="dataset") if getattr(e, "size", None) is not None],
                             f"list {folder}")
        except HubPermanentError as e:
            if is_not_found(e.__cause__ or e):          # a folder that does not exist yet (a new run, no held-out files): an empty listing, as before
                return []
            raise
        return sorted(p for p in out if p.startswith(prefix))

    def download(self, repo_path: str, local: Path) -> Path:
        from huggingface_hub import hf_hub_download
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        stage = local.parent / ".hf-stage"
        p = self._call(lambda: hf_hub_download(repo_id=self.repo_id, filename=repo_path, repo_type="dataset", local_dir=str(stage)), f"download {repo_path}")
        os.replace(p, local)
        shutil.rmtree(stage, ignore_errors=True)
        return local


# ---------------------------------------------------------------------------------------------------------------- training shards
def select_shards(manifest: dict, limits: dict[str, int | None] | None) -> list[dict]:
    """Train shards, in manifest order, at most `limits[group]` per stratum (group from the stratum attrs; key "*" is the default; None = all)."""
    limits = limits or {}
    attrs = manifest.get("strata") or {}
    seen: dict[str, int] = {}
    out = []
    for s in manifest["shards"]:
        if s["split"] != "train":
            continue
        lim = limits.get(attrs.get(s["stratum"], {}).get("group", "*"), limits.get("*"))
        if lim is not None and seen.get(s["stratum"], 0) >= lim:
            continue
        seen[s["stratum"]] = seen.get(s["stratum"], 0) + 1
        out.append(s)
    return out


def fetch_train_shards(reader: HubReader, shard_set: str, dest: str | Path, limits: dict[str, int | None] | None = None,
                       log: Callable[[str], None] = print, verify: bool = True) -> dict:
    """Download the manifest and the selected training shards of `shards/<set>/train/` into `dest`. Idempotent: a file that is already there with
    the right sha256 is not downloaded again. Raises on a sha256 mismatch (the bad file is removed). Returns the local manifest."""
    base = f"shards/{shard_set}/train/"
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    mp = reader.download(base + "manifest.json", dest / "manifest.full.json")
    man = json.loads(Path(mp).read_text(encoding="utf-8"))
    if man.get("format_version") != 1 or man.get("dtype") != "uint16":
        raise ValueError(f"unsupported shard manifest: {man.get('format_version')} {man.get('dtype')}")
    chosen = select_shards(man, limits)
    if not chosen:
        raise ValueError(f"{base}manifest.json lists no train shards")
    n_dl, n_skip, nbytes = 0, 0, 0
    vc = VerifiedCache(dest)
    try:
        for s in chosen:
            for name, want in ((s["file"], s["sha256"]), (s.get("docs_file"), s.get("docs_sha256"))):
                if not name:
                    continue
                p = dest / name
                if vc.ok(p, want):
                    n_skip += 1
                    continue
                reader.download(base + name, p)
                if verify and want and sha256_file(p) != want:
                    p.unlink(missing_ok=True)
                    raise ValueError(f"{name}: sha256 differs from the manifest after download (corrupt transfer or edited shard)")
                if want:
                    vc.add(p, want)
                n_dl += 1
                nbytes += p.stat().st_size
    finally:
        vc.save()                                         # an interrupted fetch keeps what it verified
    sub = dict(man, shards=chosen)
    total = sum(1 for s in man["shards"] if s["split"] == "train")
    if len(chosen) < total:
        sub["subset"] = {"shards_used": len(chosen), "shards_in_manifest": total, "limits": limits,
                         "tokens_used": sum(s["n_tokens"] for s in chosen), "tokens_in_manifest": sum(s["n_tokens"] for s in man["shards"] if s["split"] == "train"),
                         "note": "the recipe plan sees this subset as the pool; a subset run is a smoke test, not a data-recipe result"}
    (dest / "manifest.json").write_text(json.dumps(sub, indent=1), encoding="utf-8")
    log(f"[fetch-shards] {len(chosen)} of {total} train shards -> {dest} ({n_dl} files downloaded, {n_skip} already present, {nbytes / 1e6:,.0f} MB)"
        + (f"; SUBSET {sub['subset']['tokens_used'] / 1e6:,.0f}M of {sub['subset']['tokens_in_manifest'] / 1e6:,.0f}M tokens" if "subset" in sub else ""))
    return sub


# ---------------------------------------------------------------------------------------------------------------- held-out VAL files only
def fetch_heldout_val(reader: HubReader, shard_set: str, dest: str | Path, log: Callable[[str], None] = print) -> dict:
    """Download `shards/<set>/heldout/manifest.json` (a listing; kept byte-exact so its sha256 is the hub's) and ONLY the files and sidecars whose split is
    "val". No test file or test sidecar is requested, ever (the split is checked on the manifest entry before any download)."""
    base = f"shards/{shard_set}/heldout/"
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    mp = reader.download(base + "manifest.json", dest / "manifest.json")
    man = json.loads(Path(mp).read_text(encoding="utf-8"))
    if man.get("format_version") != 1 or man.get("dtype") != "uint16":
        raise ValueError(f"unsupported held-out manifest: {man.get('format_version')} {man.get('dtype')}")
    n = nb = 0
    vc = VerifiedCache(dest)
    try:
        for s in man["shards"]:
            if s["split"] != "val":
                continue
            for name, want in ((s["file"], s["sha256"]), (s.get("meta_file"), s.get("meta_sha256"))):
                if not name:
                    continue
                p = dest / name
                if not vc.ok(p, want):
                    reader.download(base + name, p)
                    if want and sha256_file(p) != want:
                        p.unlink(missing_ok=True)
                        raise ValueError(f"{name}: sha256 differs from the held-out manifest after download")
                    if want:
                        vc.add(p, want)
                    n += 1
                    nb += p.stat().st_size
    finally:
        vc.save()
    log(f"[fetch-heldout-val] {n} val files downloaded ({nb / 1e6:,.1f} MB) into {dest}; no test file requested")
    return man


# ---------------------------------------------------------------------------------------------------------------- run status
def read_run_manifest(reader: HubReader, prefix: str, dest: str | Path) -> dict | None:
    """`train/<run>/run_manifest.json` (written at the end of every session) saved to `dest`; None if the run has none yet."""
    rel = f"{prefix}run_manifest.json"
    if rel not in set(reader.list_files(prefix)):
        return None
    return json.loads(Path(reader.download(rel, Path(dest))).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------------------------- checkpoint restore
def restore_latest_checkpoint(reader: HubReader, prefix: str, ckpt_root: str | Path, log: Callable[[str], None] = print, manifest_dest: str | Path | None = None) -> int | None:
    """Download the newest verified checkpoint under `prefix` (train/<run>/) into `ckpt_root` (the run's `checkpoints` directory) and return its step,
    or None. Skips the download when a local checkpoint at least as new exists. A checkpoint whose files fail the meta.json sha256 check is skipped
    for the previous one (an upload cut off by the end of a session leaves exactly that)."""
    from .ckpt import CKPT_RE, PREFIX_RE, CheckpointManager         # imported here: fetch_train_shards needs neither torch nor safetensors
    if not PREFIX_RE.match(prefix):
        raise ValueError(f"prefix must look like 'train/<run>/', got {prefix!r}")
    root = Path(ckpt_root)
    root.mkdir(parents=True, exist_ok=True)
    if manifest_dest is not None:                       # earlier sessions' record, merged into the next hub manifest
        read_run_manifest(reader, prefix, manifest_dest)
    local = CheckpointManager(root, keep=10**6).list()
    names = {"model.safetensors", "train_state.pt", "meta.json"}
    steps: dict[int, set[str]] = {}
    for f in reader.list_files(prefix):
        parts = f[len(prefix):].split("/")
        m = CKPT_RE.match(parts[0]) if len(parts) == 2 else None
        if m and parts[1] in names:
            steps.setdefault(int(m.group(1)), set()).add(parts[1])
    complete = sorted((st for st, fs in steps.items() if fs == names), reverse=True)
    if not complete:
        log(f"[restore] no complete checkpoint under {prefix}: starting fresh")
        return None
    for st in complete:
        if local and local[-1][0] >= st:
            log(f"[restore] local checkpoint step {local[-1][0]} is at least as new as the hub's step {st}: nothing to download")
            return local[-1][0]
        tmp = root / f".tmp-restore-{st:08d}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        try:
            for n in ("model.safetensors", "train_state.pt", "meta.json"):
                reader.download(f"{prefix}ckpt-{st:08d}/{n}", tmp / n)
            CheckpointManager.verify(tmp)
        except (HubPermanentError, HubDeadline, HubRetryExhausted):
            shutil.rmtree(tmp, ignore_errors=True)
            raise                                         # a Hub problem is not a corrupt checkpoint: never fall back to an older step or start fresh because of it
        except Exception as e:  # noqa: BLE001
            log(f"[restore] checkpoint step {st} unusable ({type(e).__name__}: {e}); trying the previous one")
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        final = root / f"ckpt-{st:08d}"
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
        log(f"[restore] checkpoint step {st} restored from {prefix} into {root}")
        return st
    log(f"[restore] every checkpoint under {prefix} failed verification: starting fresh")
    return None

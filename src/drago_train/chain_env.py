"""Kaggle-side `Env` of the training chain (see chain.py): hub reads/writes under train/ only, data fetch, training processes run from EACH phase's own bundle (own PYTHONPATH, own
process), local logs, environment fingerprint. Not importable without the code bundles on disk; the unit tests exercise the pure helpers (`bundle_args`, `parse_rows`, `train_cmd`)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path

from .chain import Halt

from . import bundle_verify
from .bundle_verify import FROZEN_ZIP, MAIN_ZIP  # noqa: F401

FROZEN_SHA256 = bundle_verify.FROZEN_ZIP_SHA256        # 55c0cef8...

_ARGS_SCRIPT = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1] + "/src")
from drago_train import campaign
import inspect
req = json.loads(sys.stdin.read())
kw = {k: v for k, v in req["kw"].items() if k in inspect.signature(campaign.train_args).parameters}
print(json.dumps(campaign.train_args(req["cfg"], req["spec"], req["shard_root"], req["run_dir"], req["hub_repo"], req["heldout_root"], req["max_wall_s"], **kw)))
'''


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse_status(txt: str | None, run: str, prefix: str):
    """Reply of `run-status`: the literal `null` = no manifest on the hub (the run has not started); a JSON object with status / final_step / total_steps = a run. ANYTHING else (no file, empty file,
    invalid JSON, another type, a manifest without those keys) stops the chain: guessing here would restart or skip a run wrongly."""
    if txt is None or not txt.strip():
        raise Halt(f"hub status of {run} ({prefix}): run-status wrote no reply. Nothing was decided; run the notebook again", "fail")
    try:
        m = json.loads(txt)
    except ValueError:
        raise Halt(f"hub status of {run} ({prefix}): the reply is not JSON ({txt[:80]!r}). Nothing was decided", "fail")
    if m is None:
        return None
    if not isinstance(m, dict) or not {"status", "final_step", "total_steps"} <= set(m):
        raise Halt(f"hub status of {run} ({prefix}): unexpected reply {str(m)[:120]!r} (need null or an object with status, final_step, total_steps). Nothing was decided", "fail")
    return m


def bundle_args(root: str | Path, cfg: dict, spec: dict, shard_root, run_dir, hub_repo, heldout_root, max_wall_s: float, **kw) -> list[str]:
    """`campaign.train_args` of THAT bundle, evaluated in a subprocess with that bundle's PYTHONPATH (keyword arguments the bundle's function does not know are dropped)."""
    req = {"cfg": cfg, "spec": spec, "shard_root": str(shard_root), "run_dir": str(run_dir), "hub_repo": hub_repo, "heldout_root": str(heldout_root), "max_wall_s": max_wall_s,
           "kw": {k: (str(v) if isinstance(v, Path) else v) for k, v in kw.items() if v is not None}}
    r = subprocess.run([sys.executable, "-I", "-c", _ARGS_SCRIPT, str(root)], input=json.dumps(req), capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(Path(root) / "src")}, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def parse_rows(text: str) -> list[dict]:
    """R1..R12 lines printed by prelaunch.lines."""
    rows = []
    for m in re.finditer(r"^\s{2}(R\d+)\s+(PASS|FAIL)(?: \(OVERRIDDEN by the human\))?\s+(.*)$", text, re.M):
        rows.append({"id": m.group(1), "status": m.group(2), "name": m.group(3).split(":")[0], "detail": m.group(3)})
    return rows


def train_cmd(nproc: int, args: list[str]) -> list[str]:
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(nproc), "-m", "drago_train", *map(str, args)]


GB = 1e9
WORK_LIMIT_BYTES = 20 * GB                 # Kaggle limit of /kaggle/working (also saved as the version output)
GATE_NAME = "stage_3_contamination_clear.json"


def link_dir(link: Path, target: Path) -> None:
    """`link` -> `target` (a directory symlink; a junction on Windows when symlinks are not allowed). A real directory at `link` is left alone."""
    link, target = Path(link), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)


def dir_bytes(p: Path) -> int:
    t = 0
    for dp, _dn, fn in os.walk(p):
        for f in fn:
            try:
                t += (Path(dp) / f).stat().st_size
            except OSError:
                pass
    return t


def find_gate_record(inp: str | Path, pin_sha256: str) -> tuple[str | None, str]:
    """GATE_RECORD = "auto": the file stage_3_contamination_clear.json anywhere under the input directory. None found -> (None, note): the chain pauses as before. More than one DISTINCT content, or
    a content whose sha256 is not the pinned one -> Halt (a different or edited gate record is never used)."""
    inp = Path(inp)
    hits = sorted(inp.rglob(GATE_NAME)) if inp.exists() else []
    if not hits:
        return None, f"GATE_RECORD auto: no {GATE_NAME} under {inp}; the chain will pause before the main run (add the gate record dataset)"
    shas = {h: sha256_file(h) for h in hits}
    if len(set(shas.values())) != 1:
        raise Halt(f"GATE_RECORD auto: {len(set(shas.values()))} different {GATE_NAME} files under {inp} ({', '.join(f'{h}: {s[:12]}' for h, s in shas.items())}): need exactly one distinct content", "fail")
    got = next(iter(shas.values()))
    if got != pin_sha256:
        raise Halt(f"GATE_RECORD auto: {hits[0]} has sha256 {got}, the notebook pins {pin_sha256}: not using it", "fail")
    return str(hits[0]), f"GATE_RECORD auto: {hits[0]} (sha256 {got[:12]} = the pinned one)"


def data_bytes(man: dict | None, split: str = "train") -> int:
    """Bytes of the shard files of one manifest: 2 bytes per token + a docs table of at most 16 bytes per document."""
    if not man:
        return 0
    return sum(int(s.get("n_tokens", 0)) * 2 + int(s.get("n_docs", 0)) * 16 for s in man.get("shards", []) if s.get("split", "train") == split)


def ckpt_bytes(params: int) -> dict:
    """138M: fp32 weights + AdamW m, v = 12 bytes per parameter per resume checkpoint; milestones fp16 (2 B) or fp32 (4 B) per parameter."""
    return {"resume": 12 * params, "fp16": 2 * params, "fp32": 4 * params}


def disk_need(s1: dict | None, s1a: dict | None, heldout: dict | None, params: int, present: int = 0, margin: float = 2 * GB, stage: str = "start") -> dict:
    """What the chain writes to the scratch disk. LR138 runs are deleted from the disk after they are verified on the hub, so only one LR138 run is counted (2 resume checkpoints + the fp32 final);
    the main run peak = 2 kept + 1 pinned while uploading + nine fp16 milestones and the fp32 final one."""
    c = ckpt_bytes(params)
    data = data_bytes(s1) + data_bytes(s1a) + data_bytes(heldout, "val")
    lr = 2 * c["resume"] + c["fp32"]
    main = 3 * c["resume"] + 9 * c["fp16"] + c["fp32"]
    parts = {"data (s1 + s1a + held-out val, minus what is already on the disk)": max(0, data - present), "one LR138 run (deleted after it is verified)": 0 if stage == "main" else lr,
             "main-run peak (3 resume checkpoints + milestones)": main, "margin": margin}
    return {"parts": parts, "total": sum(parts.values()), "data_total": data}


def hub_write_estimate(params: int, upload_every: int, ckpt_interval_s: float, session_hours: float, train_hours: float, sessions: int) -> dict:
    """Resume uploads to the hub (never pruned): every `upload_every`-th interval checkpoint + the checkpoint at the end of each session."""
    c = ckpt_bytes(params)
    per_session = int(session_hours * 3600 // ckpt_interval_s) // upload_every + 1
    run = int(train_hours * 3600 // ckpt_interval_s) // upload_every + sessions
    ms = 9 * c["fp16"] + c["fp32"]
    return {"uploads_per_session": per_session, "gb_per_session": per_session * c["resume"] / GB, "uploads_main_run": run, "gb_main_run": (run * c["resume"] + ms) / GB, "milestone_gb": ms / GB}


class UploadWatch:
    """Fed with the events of a run's log.jsonl while it trains. Stops the session early and loudly when the hub no longer takes resume checkpoints: a PERMANENT upload failure of a checkpoint
    (4xx, e.g. the storage limit) or no checkpoint verified on the hub (all three files uploaded and hash-checked) for more than `n_intervals` upload intervals."""
    def __init__(self, interval_s: float, t0: float, n_intervals: int = 2):
        self.limit, self.t_ok, self.parts, self.perm, self.last = n_intervals * interval_s, t0, {}, None, None

    def feed(self, e: dict) -> None:
        ev = e.get("event")
        if ev == "upload_ok":
            m = re.search(r"/(ckpt-\d{8})/(model\.safetensors|train_state\.pt|meta\.json)$", str(e.get("path", "")))
            if m:
                s = self.parts.setdefault(m.group(1), set())
                s.add(m.group(2))
                if len(s) == 3:
                    self.t_ok, self.last = float(e.get("t", self.t_ok)), m.group(1)
        elif ev == "upload_failed" and str(e.get("subdir", "")).startswith("ckpt-") and e.get("kept_for_retry") is False:
            self.perm = e

    def check(self, now: float) -> str | None:
        if self.perm:
            return f"the hub refused a resume-checkpoint upload for good ({self.perm.get('subdir')}: {str(self.perm.get('error'))[:200]}); most likely the private storage limit is full"
        if now - self.t_ok > self.limit:
            return f"no resume checkpoint has been verified on the hub for {(now - self.t_ok) / 3600:.1f} h (limit {self.limit / 3600:.1f} h = 2 upload intervals); last verified: {self.last or 'none this session'}"
        return None


class KaggleEnv:
    def __init__(self, hub_repo: str, work: str | Path, input_dir: str | Path, deadline: float, nproc: int, cfg48: dict, cfgmain: dict, main_sha_expected: str | None = None,
                 print_fn=print, main_manifest_sha256: str | None = None, bundles: dict | None = None, scratch: str | Path | None = None, poll_s: float = 30.0):
        self.hub, self.work, self.deadline, self.nproc = hub_repo, Path(work), deadline, nproc
        self.cfg48, self.cfgm, self.pf = cfg48, cfgmain, print_fn
        self.scratch = Path(scratch) if scratch else self.work          # big files (bundles, shards, held-out, checkpoints); /kaggle/working keeps logs, status and manifests only
        self.poll_s = poll_s
        self.runs_dir = self.work / "runs"
        if bundles is None:
            bundles = self.resolve_bundles(Path(input_dir), self.scratch, main_sha_expected, main_manifest_sha256)
        self.bundles = bundles
        self.root = {n: Path(b["root"]) for n, b in bundles.items()}
        self.sha = {n: b["zip_sha256"] for n, b in bundles.items()}                  # the bundle id recorded in run manifests: the zip's sha256, whichever route delivered it
        self._ready: set[str] = set()

    @staticmethod
    def resolve_bundles(inp: Path, work: Path, main_sha: str | None, main_manifest_sha: str | None) -> dict:
        """Both bundles, each as its zip OR the folder Kaggle extracted from it, verified by content (bundle_verify) and copied to `work`."""
        try:
            if main_sha is None:                                        # unpinned (development): take the pins from the main zip itself
                zs = sorted(inp.rglob(MAIN_ZIP)) if inp.exists() else []
                if not zs:
                    raise bundle_verify.BundleError(f"{MAIN_ZIP} not found under {inp}: add BOTH Kaggle datasets (48M frozen bundle and the main-run bundle) as inputs")
                main_sha = sha256_file(zs[0])
                try:
                    main_manifest_sha = bundle_verify.sha256_bytes(zipfile.ZipFile(zs[0]).read(bundle_verify.MANIFEST))
                except (zipfile.BadZipFile, KeyError):
                    main_manifest_sha = "0" * 64                         # not a bundle: reported by resolve() after the frozen bundle was checked
            elif not main_manifest_sha:
                raise bundle_verify.BundleError("the main bundle's manifest sha256 is not pinned: rebuild the notebook")
            return bundle_verify.resolve(inp, work, main_sha, main_manifest_sha)
        except (bundle_verify.BundleError, zipfile.BadZipFile, KeyError) as e:
            raise Halt(str(e), "fail")

    # --- Env API
    def print(self, *a):
        self.pf(*a)

    def remaining_s(self) -> float:
        return self.deadline - time.time()

    def bundle_sha(self, name: str) -> str:
        return self.sha[name]

    def _drago(self, bundle: str, *args, check=True, capture=False):
        env = {**os.environ, "PYTHONPATH": str(self.root[bundle] / "src"), "DRAGO_HUB_DEADLINE": str(self.deadline)}      # hub retry waits stop at the session deadline (MAX_HOURS)
        return subprocess.run([sys.executable, "-m", "drago_train", *map(str, args)], env=env, cwd=str(self.root[bundle]),
                              check=check, capture_output=capture, text=True)

    def status(self, run: str, prefix: str):
        out = self.work / "status" / f"{run}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.is_file():
            out.unlink()
        try:
            self._drago("main", "run-status", "--hub-repo", self.hub, "--upload-prefix", prefix, "--out", out)
        except subprocess.CalledProcessError as e:
            raise Halt(f"hub status of {run} ({prefix}) could not be read (run-status exited {e.returncode}): the hub is unreachable or the token has no read access. Nothing was decided; run the notebook again", "fail")
        return parse_status(out.read_text(encoding="utf-8") if out.is_file() else None, run, prefix)

    def json_get(self, path: str):
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
        try:
            p = hf_hub_download(self.hub, path, repo_type="dataset", local_dir=str(self.work / "hubjson"), force_download=True)
        except EntryNotFoundError:
            return None
        return json.loads(Path(p).read_text(encoding="utf-8"))

    def json_put(self, path: str, obj) -> None:
        if not path.startswith("train/"):
            raise Halt(f"refusing to write {path}: the chain writes only under train/", "fail")
        from huggingface_hub import HfApi
        HfApi().upload_file(path_or_fileobj=json.dumps(obj, indent=1, default=str).encode("utf-8"), path_in_repo=path, repo_id=self.hub, repo_type="dataset",
                            commit_message=f"chain: {path}")

    def local_log(self, run: str):
        p = self.runs_dir / run / "log.jsonl"
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else None

    def current_env(self) -> dict:
        r = self._drago("frozen", "fingerprint", capture=True)
        fp = json.loads(r.stdout)
        lock = self.root["frozen"] / "uv.lock"
        return {"torch": fp.get("torch"), "torch_cuda": fp.get("torch_cuda"), "gpus": sorted(g["name"] for g in fp.get("gpus", [])), "world": self.nproc,
                "uv_lock_sha256": sha256_file(lock) if lock.is_file() else None}

    # --- data and training
    def ensure_data(self, bundle: str, with_s1a: bool) -> None:
        key = f"{bundle}:{with_s1a}"
        if key in self._ready:
            return
        sh, ho = self.scratch / "shards", self.scratch / "heldout" / "s1"
        self._drago(bundle, "fetch-shards", "--hub-repo", self.hub, "--shard-set", "s1", "--dest", sh / "s1")
        if with_s1a:
            self._drago(bundle, "fetch-shards", "--hub-repo", self.hub, "--shard-set", "s1a", "--dest", sh / "s1a")
            got = sha256_file(sh / "s1a" / "manifest.full.json")
            if got != self.cfgm["s1a"]["manifest_sha256"]:
                raise Halt(f"s1a manifest sha256 {got} != the accepted {self.cfgm['s1a']['manifest_sha256']}", "fail")
        self._drago(bundle, "fetch-heldout-val", "--hub-repo", self.hub, "--shard-set", "s1", "--dest", ho)
        if with_s1a and not self.cfgm["s1a"].get("report_path"):                 # the s1a build report: only for the FLORES line of the data plan (best effort, not a gate)
            try:
                from huggingface_hub import hf_hub_download
                self.cfgm["s1a"]["report_path"] = hf_hub_download(self.hub, "shards/s1a/reports/aggregates.json", repo_type="dataset", local_dir=str(self.work / "s1a_report"))
            except Exception as e:  # noqa: BLE001
                self.pf(f"[note] s1a build report not downloaded ({type(e).__name__}); the data plan then prints 'FLORES: NOT VERIFIED'")
        self._ready.add(key)

    def _args(self, bundle: str, spec: dict, ctx: dict) -> list[str]:
        cfg = self.cfgm if bundle == "main" else self.cfg48
        rp = self.cfgm["s1a"].get("report_path")
        if bundle == "main" and isinstance(spec.get("s1a"), dict) and rp and not spec["s1a"].get("report_path"):
            spec = {**spec, "s1a": {**spec["s1a"], "report_path": rp}}
        return bundle_args(self.root[bundle], cfg, spec, self.scratch / "shards" / "s1", self.runs_dir / spec["run"], self.hub, self.scratch / "heldout" / "s1", max(60.0, self.remaining_s()),
                           exec_mode_required=ctx.get("exec_mode_required"), s1a_root=(self.scratch / "shards" / "s1a") if bundle == "main" and isinstance(spec.get("s1a"), dict) else None,
                           gate_record=ctx.get("gate_record"), prelaunch_override=ctx.get("prelaunch_override") or None)

    # --- disk
    def disk_free(self, path: Path) -> int:
        free = shutil.disk_usage(path).free
        try:                                                             # a scratch directory inside the working directory is limited to what is left of the 20 GB
            if Path(path).resolve().is_relative_to(self.work.resolve()):
                free = min(free, int(WORK_LIMIT_BYTES - dir_bytes(self.work)))
        except (OSError, ValueError):
            pass
        return free

    def _hub_manifest(self, path: str):
        try:
            return self.json_get(path)
        except Exception as e:  # noqa: BLE001
            self.pf(f"[disk] manifest {path} not readable ({type(e).__name__}); its size is not counted")
            return None

    def check_disk(self, stage: str = "start") -> None:
        """Free space of the scratch disk against the computed need, printed, BEFORE any GPU work. stage "start": data + one LR138 run + the main-run peak + margin; "main": data still missing +
        the main-run peak + margin. Halt (fail) when it does not fit."""
        self.scratch.mkdir(parents=True, exist_ok=True)
        params = int((self.cfgm.get("disk") or {}).get("params", 138_443_264))
        s1, s1a, ho = (self._hub_manifest(f"shards/{x}/manifest.json") for x in ("s1/train", "s1a/train", "s1/heldout"))
        present = dir_bytes(self.scratch / "shards") + dir_bytes(self.scratch / "heldout")
        need = disk_need(s1, s1a, ho, params, present=present, stage=stage)
        free = self.disk_free(self.scratch)
        self.pf(f"[disk:{stage}] scratch {self.scratch}: free {free / GB:.1f} GB; need {need['total'] / GB:.1f} GB = " + " + ".join(f"{k} {v / GB:.1f}" for k, v in need["parts"].items()))
        u = self.cfgm.get("upload_every", 4)
        est = hub_write_estimate(params, int(u), float(self.cfgm.get("ckpt_interval_s", 1500)), float(self.cfgm.get("session_hours", 11.0)), float((self.cfgm.get("disk") or {}).get("train_hours", 35.3)),
                                 int((self.cfgm.get("disk") or {}).get("sessions", 5)))
        self.pf(f"[hub] resume uploads at upload_every {u}: about {est['uploads_per_session']} per 11 h session = {est['gb_per_session']:.1f} GB; the whole main run about {est['uploads_main_run']} uploads"
                f" + milestones {est['milestone_gb']:.1f} GB = {est['gb_main_run']:.0f} GB on the hub (the hub is never pruned)")
        if free < need["total"]:
            raise Halt(f"not enough free disk before any GPU work: {free / GB:.1f} GB free on {self.scratch}, {need['total'] / GB:.1f} GB needed ("
                       + ", ".join(f"{k}: {v / GB:.1f} GB" for k, v in need["parts"].items()) + "). Use a notebook session with more scratch space or free the disk", "fail")

    def _link_ckpt(self, run: str) -> None:
        if self.scratch != self.work:
            link_dir(self.runs_dir / run / "checkpoints", self.scratch / "ckpt" / run / "checkpoints")

    def cleanup_run(self, run: str, prefix: str, st: dict) -> bool:
        """After a finished run is verified on the hub (its final resume checkpoint is hub-confirmed in the run manifest): delete its local checkpoints and milestones, keep log.jsonl."""
        final = f"{prefix}ckpt-{int(st.get('final_step', -1)):08d}/model.safetensors"
        if final not in (st.get("uploaded_files") or {}):
            self.pf(f"[disk] {run}: the final checkpoint is not confirmed on the hub ({final}); its local files are kept")
            return False
        d = self.runs_dir / run / "checkpoints"
        n = 0
        if d.exists():
            for c in list(d.iterdir()):
                n += dir_bytes(c) if c.is_dir() else c.stat().st_size
                shutil.rmtree(c, ignore_errors=True) if c.is_dir() else c.unlink()
        self.pf(f"[disk] {run}: verified on the hub; {n / GB:.2f} GB of local checkpoints deleted, log.jsonl kept")
        return True

    # --- logs and the upload watch
    def _tail(self, path: Path, pos: int, watch: UploadWatch) -> int:
        if not path.is_file():
            return pos
        with open(path, "rb") as f:
            f.seek(pos)
            data = f.read()
        end = data.rfind(b"\n") + 1                                      # only complete lines
        for ln in data[:end].splitlines():
            try:
                watch.feed(json.loads(ln))
            except ValueError:
                pass
        return pos + end

    def _ship_log(self, spec: dict, start: int, t_start: float) -> None:
        """This session's part of log.jsonl: saved under the working directory and uploaded to train/<run>/logs/<session id>.jsonl. Best effort: never raises, never overwrites."""
        try:
            p = self.runs_dir / spec["run"] / "log.jsonl"
            if not p.is_file():
                return
            raw = p.read_bytes()[start:]
            if not raw:
                return
            sid = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(t_start)) + "-" + uuid.uuid4().hex[:6]
            keep = self.work / "session_logs" / spec["run"]
            keep.mkdir(parents=True, exist_ok=True)
            (keep / f"{sid}.jsonl").write_bytes(raw)
            from huggingface_hub import HfApi
            from .hubretry import call_with_retry
            path = f"{spec['prefix']}logs/{sid}.jsonl"
            if not path.startswith("train/"):
                return
            api = HfApi()
            call_with_retry(lambda: api.upload_file(path_or_fileobj=raw, path_in_repo=path, repo_id=self.hub, repo_type="dataset", commit_message=f"chain: session log {spec['run']}"),
                            f"upload {path}", attempts=4, deadline=time.time() + 600, log=self.pf)
            self.pf(f"[log] session log of {spec['run']} ({len(raw) / 1e6:.1f} MB) saved in {keep / (sid + '.jsonl')} and uploaded to {path}")
        except Exception as e:  # noqa: BLE001  never blocks or fails training
            self.pf(f"[log] session log of {spec['run']} NOT uploaded ({type(e).__name__}: {str(e)[:200]}); the copy under {self.work / 'session_logs'} stays")

    def _launch(self, cmd: list[str], bundle: str):
        return subprocess.Popen(cmd, env={**os.environ, "PYTHONPATH": str(self.root[bundle] / "src")}, cwd=str(self.root[bundle]))

    def _rescue(self, run: str) -> None:
        """Newest local resume checkpoint -> the working directory (scratch is lost with the session; the working directory is kept as the notebook output)."""
        d = self.runs_dir / run / "checkpoints"
        cks = sorted(p for p in d.glob("ckpt-*") if p.is_dir()) if d.exists() else []
        if cks:
            dst = self.work / "rescue" / run / cks[-1].name
            shutil.copytree(cks[-1], dst, dirs_exist_ok=True)
            self.pf(f"[STOP] newest local checkpoint {cks[-1].name} saved to {dst} (notebook output)")

    def run_train(self, bundle: str, spec: dict, ctx: dict) -> None:
        self.ensure_data(bundle, bundle == "main" and isinstance(spec.get("s1a"), dict))
        run_dir = self.runs_dir / spec["run"]
        self._link_ckpt(spec["run"])
        stop_file = run_dir / "STOP"
        stop_file.unlink(missing_ok=True)
        self._drago(bundle, "restore", "--hub-repo", self.hub, "--upload-prefix", spec["prefix"], "--run-dir", run_dir)
        args = self._args(bundle, spec, ctx)
        cmd = train_cmd(self.nproc, args)
        self.pf(" ".join(cmd))
        c = {**self.cfgm, **((self.cfgm.get("lr138") or {}).get("overrides") or {})} if spec.get("phase") == "LR138" else self.cfgm
        interval = float(c.get("upload_every", 1)) * float(c.get("ckpt_interval_s", 1500.0))
        logp = run_dir / "log.jsonl"
        start = logp.stat().st_size if logp.is_file() else 0
        t0 = time.time()
        watch, pos, reason = UploadWatch(interval, t0), start, None
        proc = self._launch(cmd, bundle)
        try:
            while True:
                try:
                    rc = proc.wait(timeout=self.poll_s)
                    break
                except subprocess.TimeoutExpired:
                    pos = self._tail(logp, pos, watch)
                    r = watch.check(time.time())
                    if r and reason is None:
                        reason = r
                        stop_file.write_text(r, encoding="utf-8")        # the trainer checks run_dir/STOP: it saves a checkpoint and ends the session cleanly
                        self.pf(f"[STOP] {spec['run']}: {r}. Asking the trainer to save and stop.")
            self._tail(logp, pos, watch)
            if reason is None and watch.perm:
                reason = watch.check(time.time())
        finally:
            self._ship_log(spec, start, t0)
        if reason:
            self._rescue(spec["run"])
            raise Halt(f"{spec['run']} stopped early because the hub no longer takes resume checkpoints: {reason}. Training continued without a resume point is pointless; free hub space, then run the notebook again to resume", "fail")
        if rc != 0:
            raise Halt(f"the training process for {spec['run']} ({bundle} bundle) exited with code {rc}: read the first traceback of rank 0 above; run the notebook again to resume from the hub", "fail")

    def plan_rows(self, spec: dict, ctx: dict) -> list[dict]:
        self.ensure_data("main", True)
        args = self._args("main", spec, ctx) + ["--plan-only", "--cpu"]
        r = subprocess.run([sys.executable, "-m", "drago_train", *args], env={**os.environ, "PYTHONPATH": str(self.root["main"] / "src")}, cwd=str(self.root["main"]), capture_output=True, text=True)
        self.pf(r.stdout)
        if r.returncode != 0:
            raise Halt("the main-run dry run failed:\n" + r.stderr[-1500:], "fail")
        return parse_rows(r.stdout)

    def consumed_index(self, spec: dict) -> dict:
        """Documents consumed by a finished 48M run: replayed offline by the main bundle's loader (golden-identical to the frozen one for s1-only runs), uploaded under the run's prefix."""
        self.ensure_data("frozen", False)
        args = self._args("frozen", spec, {})
        args[0] = "consumed-index"
        out = self.work / "consumed_index.json"
        subprocess.run([sys.executable, "-m", "drago_train", *args, "--out", str(out)], env={**os.environ, "PYTHONPATH": str(self.root["main"] / "src")}, cwd=str(self.root["main"]), check=True)
        raw = out.read_bytes()
        from huggingface_hub import HfApi
        HfApi().upload_file(path_or_fileobj=raw, path_in_repo=f"{spec['prefix']}consumed_index.json", repo_id=self.hub, repo_type="dataset", commit_message="chain: consumed-document index")
        return {"sha256": hashlib.sha256(raw).hexdigest(), "n_samples": json.loads(raw)["n_samples"], "path": f"{spec['prefix']}consumed_index.json"}

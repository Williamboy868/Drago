"""Kaggle-side `Env` of the training chain (see chain.py): hub reads/writes under train/ only, data fetch, training processes run from EACH phase's own bundle (own PYTHONPATH, own
process), local logs, environment fingerprint. Not importable without the code bundles on disk; the unit tests exercise the pure helpers (`bundle_args`, `parse_rows`, `train_cmd`)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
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


class KaggleEnv:
    def __init__(self, hub_repo: str, work: str | Path, input_dir: str | Path, deadline: float, nproc: int, cfg48: dict, cfgmain: dict, main_sha_expected: str | None = None,
                 print_fn=print, main_manifest_sha256: str | None = None, bundles: dict | None = None):
        self.hub, self.work, self.deadline, self.nproc = hub_repo, Path(work), deadline, nproc
        self.cfg48, self.cfgm, self.pf = cfg48, cfgmain, print_fn
        self.runs_dir = self.work / "runs"
        if bundles is None:
            bundles = self.resolve_bundles(Path(input_dir), self.work, main_sha_expected, main_manifest_sha256)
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
        sh, ho = self.work / "shards", self.work / "heldout" / "s1"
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
        return bundle_args(self.root[bundle], cfg, spec, self.work / "shards" / "s1", self.runs_dir / spec["run"], self.hub, self.work / "heldout" / "s1", max(60.0, self.remaining_s()),
                           exec_mode_required=ctx.get("exec_mode_required"), s1a_root=(self.work / "shards" / "s1a") if bundle == "main" and isinstance(spec.get("s1a"), dict) else None,
                           gate_record=ctx.get("gate_record"), prelaunch_override=ctx.get("prelaunch_override") or None)

    def run_train(self, bundle: str, spec: dict, ctx: dict) -> None:
        self.ensure_data(bundle, bundle == "main" and isinstance(spec.get("s1a"), dict))
        self._drago(bundle, "restore", "--hub-repo", self.hub, "--upload-prefix", spec["prefix"], "--run-dir", self.runs_dir / spec["run"])
        args = self._args(bundle, spec, ctx)
        cmd = train_cmd(self.nproc, args)
        self.pf(" ".join(cmd))
        rc = subprocess.run(cmd, env={**os.environ, "PYTHONPATH": str(self.root[bundle] / "src")}, cwd=str(self.root[bundle])).returncode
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

"""Modal runner for the data cleaning run: map (many CPU containers, one shard each) -> reduce (single global dedup).

Everything except `build_app()` is plain Python and works without the `modal` package or credentials (cost estimate,
spend guard, planning), so it is unit-tested offline. `modal` is imported lazily (extra: `pip install .[modal]`).

Usage (from the repo root, after `modal token set`):
    modal run src/drago_data/modal_app.py --hub-repo USER/drago-p1-data --dry-run          # estimate only
    modal run src/drago_data/modal_app.py --hub-repo USER/drago-p1-data [--max-spend 10]   # launch
The Kaggle/Colab CLI (`python -m drago_data`) keeps working and is independent of this module.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from drago_data.config import load_pipeline_config, load_yaml  # noqa: E402


class SpendGuardError(RuntimeError):
    """Raised (before anything is launched) when the estimated cost exceeds the per-run cap."""


# ------------------------------------------------------------------------------------------ cost model
def estimate_cost(shards_by_source: dict[str, int], mcfg: dict[str, Any], map_cfg: dict | None = None) -> dict[str, Any]:
    """Dry-run estimate: containers x CPU-seconds x per-second rates (rates come from config; verify at modal.com/pricing)."""
    pr, sp = mcfg["pricing"], mcfg["spend"]
    m = map_cfg or mcfg["containers"]["map"]
    red = mcfg["containers"]["reduce"]
    per = mcfg["est_seconds_per_shard"]
    n_shards = sum(shards_by_source.values())
    work_s = sum(n * float(per.get(src, per["default"])) for src, n in shards_by_source.items())
    containers = min(n_shards, int(m["max_containers"])) if n_shards else 0
    startup_s = containers * float(mcfg["containers"]["startup_s"])
    map_container_s = work_s + startup_s
    gib = m["memory_mb"] / 1024
    map_usd = map_container_s * (m["cpu"] * pr["cpu_core_per_s"] + gib * pr["mem_gib_per_s"])
    red_s = float(mcfg["est_reduce_seconds"])
    red_usd = red_s * (red["cpu"] * pr["cpu_core_per_s"] + red["memory_mb"] / 1024 * pr["mem_gib_per_s"])
    total = (map_usd + red_usd) * float(sp["safety_factor"])
    return {"shards": n_shards, "containers": containers, "map_container_seconds": map_container_s,
            "map_cpu_seconds": map_container_s * m["cpu"], "reduce_seconds": red_s,
            "map_usd": round(map_usd, 4), "reduce_usd": round(red_usd, 4), "safety_factor": sp["safety_factor"],
            "estimated_usd": round(total, 2), "rates_note": "rates are config assumptions: verify at modal.com/pricing"}


def check_spend(est: dict[str, Any], mcfg: dict[str, Any], max_spend: float | None = None) -> None:
    cap = float(max_spend if max_spend is not None else mcfg["spend"]["max_spend_usd"])
    if est["estimated_usd"] > cap:
        raise SpendGuardError(f"estimated ${est['estimated_usd']:.2f} exceeds the per-run cap ${cap:.2f}; "
                              f"refusing to launch (raise --max-spend deliberately, or restrict --sources / --max-docs)")
    credit = float(mcfg["spend"].get("monthly_credit_usd", 0) or 0)
    if credit and est["estimated_usd"] > 0.5 * credit:
        print(f"WARNING: this run is estimated at {est['estimated_usd'] / credit:.0%} of the monthly credit (${credit:.0f}).")


def plan_pending(cfg: dict[str, Any], out_dir: str | Path, repo_root: str | Path = REPO_ROOT, fetcher=None) -> list[tuple[str, str]]:
    """Shard list minus shards whose done-marker already exists under out_dir (resumable re-launch)."""
    from drago_data.pipeline import Pipeline
    pl = Pipeline(cfg, out_dir, repo_root=repo_root, fetcher=fetcher, lid=_NoLID())
    return [(n, s) for n, s in pl.shard_plan() if not pl.is_done(n, s)]


class _NoLID:  # planning never classifies text; avoids loading GlotLID in the planner
    def predict(self, text: str):
        return "other", 0.0


def apply_overrides(cfg: dict[str, Any], sources: str = "", max_docs: int = 0) -> dict[str, Any]:
    if sources:
        keep = set(sources.split(","))
        for k, v in cfg["sources_config"]["sources"].items():
            if k not in keep:
                v["enabled"] = False
    if max_docs:
        for v in cfg["sources_config"]["sources"].values():
            v["max_docs"] = v["max_docs_per_shard"] = max_docs
    return cfg


def count_by_source(plan: list[tuple[str, str]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for n, _ in plan:
        out[n] = out.get(n, 0) + 1
    return out


# ------------------------------------------------------------------------------------------ Modal app
# Defined at module level (Modal requires globally scoped functions). Only when `modal` is importable; the helpers above
# never need it. Importing this module never contacts Modal and needs no credentials.
try:
    import modal
    _HAVE_MODAL = True
except ImportError:  # pragma: no cover
    _HAVE_MODAL = False

mcfg = load_yaml("modal.yaml")

if _HAVE_MODAL:
    vol_cfg, mp, rd = mcfg["volume"], mcfg["containers"]["map"], mcfg["containers"]["reduce"]
    app = modal.App("drago-data")
    vol = modal.Volume.from_name(vol_cfg["name"], create_if_missing=True)
    secret = modal.Secret.from_name(mcfg["secret_name"])        # provides HF_TOKEN; never printed
    image = (modal.Image.debian_slim(python_version=mcfg["python_version"])
             .pip_install(*mcfg["image_pip"])
             .env({"PYTHONPATH": "/app/src", "HF_HOME": vol_cfg["hf_cache"]})
             .add_local_dir(str(REPO_ROOT / "src" / "drago_data"), "/app/src/drago_data")
             .add_local_dir(str(REPO_ROOT / "configs" / "data"), "/app/configs/data")
             .add_local_dir(str(REPO_ROOT / "state" / "data_sources"), "/app/state/data_sources"))
    common = dict(image=image, secrets=[secret], volumes={vol_cfg["mount"]: vol})

    def _pipeline(run_cfg: dict[str, Any], max_hours: float | None = None):
        from drago_data.pipeline import Pipeline
        cfg = apply_overrides(load_pipeline_config("/app/configs/data/pipeline.yaml"), run_cfg.get("sources", ""),
                              int(run_cfg.get("max_docs", 0)))
        return Pipeline(cfg, vol_cfg["out_dir"], repo_root="/app", blocklist=run_cfg.get("blocklist") or None,
                        max_hours=max_hours)

    @app.function(cpu=mp["cpu"], memory=mp["memory_mb"], timeout=mp["timeout_s"], **common)
    def prepare(run_cfg: dict[str, Any]) -> list[list[str]]:
        """Single container: fixes the holdout selection (never re-rolled), then lists the pending shards."""
        vol.reload()
        pl = _pipeline(run_cfg)
        pl.prepare_holdout()
        plan = [[n, s] for n, s in pl.shard_plan() if not pl.is_done(n, s)]
        vol.commit()
        return plan

    @app.function(cpu=mp["cpu"], memory=mp["memory_mb"], timeout=mp["timeout_s"], retries=mp["retries"], **common)
    def map_shard(task: dict[str, Any]) -> dict[str, Any]:
        """MAP: one shard per call, idempotent (marker-skipped), unique output paths so containers never collide."""
        vol.reload()
        pl = _pipeline(task["run_cfg"])
        res = pl.process_shard(task["source"], task["shard"])
        vol.commit()
        return {k: res[k] for k in ("source", "shard", "skipped", "seconds") if k in res}

    @app.function(cpu=rd["cpu"], memory=rd["memory_mb"], timeout=rd["timeout_s"], **common)
    def reduce_and_push(run_cfg: dict[str, Any], hub_repo: str) -> dict[str, Any]:
        """REDUCE: the single global step (exact + MinHash dedup need all shards), then report and push to the private HF repo."""
        from drago_data import hub
        vol.reload()
        pl = _pipeline(run_cfg, max_hours=rd["timeout_s"] / 3600 * 0.9)
        try:
            pl.run_stage2()
            done = True
        except Exception as e:  # TimeBudgetReached etc.: state is saved, rerun resumes
            print(f"reduce stopped early: {type(e).__name__}")
            done = False
        report = pl.write_report()
        vol.commit()
        hub.push_folder(vol_cfg["out_dir"], hub_repo)           # durable output; token from the Modal Secret only
        return {"complete": done, "decontamination": report["decontamination"]}

    @app.local_entrypoint()
    def main(hub_repo: str, dry_run: bool = False, max_spend: float = 0.0, sources: str = "", max_docs: int = 0,
             blocklist: str = ""):
        run_cfg = {"sources": sources, "max_docs": max_docs, "blocklist": blocklist}
        cfg = apply_overrides(load_pipeline_config(REPO_ROOT / "configs" / "data" / "pipeline.yaml"), sources, max_docs)
        plan = plan_pending(cfg, REPO_ROOT / ".modal_plan_unused")   # upper bound: ignores markers already on the Volume
        est = estimate_cost(count_by_source(plan), mcfg)
        print(json.dumps(est, indent=1))
        if dry_run:
            return
        check_spend(est, mcfg, max_spend or None)
        remote_plan = prepare.remote(run_cfg)
        tasks = [{"source": n, "shard": s, "run_cfg": run_cfg} for n, s in remote_plan]
        print(f"map: {len(tasks)} pending shards")
        done = sum(1 for r in map_shard.map(tasks, order_outputs=False, return_exceptions=True) if isinstance(r, dict))
        print(f"map finished: {done}/{len(tasks)} ok (failed shards are retried by rerunning this command)")
        print(reduce_and_push.remote(run_cfg, hub_repo))



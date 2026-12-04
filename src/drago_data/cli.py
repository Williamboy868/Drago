"""CLI: `python -m drago_data <run|stage1|stage2|report|push|pull> ...`  (see DESIGN.md)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_pipeline_config
from .pipeline import Pipeline, TimeBudgetReached

EXIT_TIME_BUDGET = 3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="drago_data")
    ap.add_argument("cmd", choices=["run", "stage1", "stage2", "report", "push", "pull", "bundle", "push-recipe", "push-bundle"])
    ap.add_argument("--config", default="configs/data/pipeline.yaml")
    ap.add_argument("--out", default=None, help="output dir (e.g. /kaggle/working/drago_data); bundle: dist dir")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--hub-repo", default=None, help="private HF dataset repo id; token from env HF_TOKEN only")
    ap.add_argument("--blocklist", default=None, help="n-gram hash blocklist from evaluation-statistician")
    ap.add_argument("--max-hours", type=float, default=None, help="wall-clock budget for this invocation")
    ap.add_argument("--sources", default=None, help="comma list restricting sources")
    ap.add_argument("--max-docs", type=int, default=None, help="smoke test: cap docs per shard (HF/local)")
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args(argv)

    from . import hub
    if a.cmd == "bundle":
        from .bundle import build_bundle
        p = build_bundle(a.repo_root, a.out)
        print(f"wrote {p} ({p.stat().st_size // 1024} KiB). Upload it as a PRIVATE Kaggle Dataset (see DESIGN.md, Running on Kaggle).")
        return 0
    if a.cmd in ("push-recipe", "push-bundle"):
        if not a.hub_repo:
            print("ERROR: --hub-repo required", file=sys.stderr)
            return 2
        hub.kaggle_secret_to_env()
        if not hub.have_token():
            print("ERROR: HF_TOKEN not in environment", file=sys.stderr)
            return 2
        from . import recipe
        try:
            if a.cmd == "push-recipe":
                paths = recipe.push_recipe(a.hub_repo, a.repo_root)
                print(f"pushed {len(paths)} recipe files to private repo {a.hub_repo}")
            else:
                from .bundle import build_bundle
                print("pushed", recipe.push_bundle(a.hub_repo, build_bundle(a.repo_root, a.out)))
        except hub.PublicRepoError as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 4
        return 0
    if not a.out:
        print("ERROR: --out required", file=sys.stderr)
        return 2
    if a.hub_repo:
        hub.kaggle_secret_to_env()
        if not hub.have_token():
            print("ERROR: --hub-repo given but HF_TOKEN not in environment / Kaggle secrets", file=sys.stderr)
            return 2
    if a.cmd == "pull":
        hub.pull_folder(a.out, a.hub_repo)
        return 0
    if a.cmd == "push":
        hub.push_folder(a.out, a.hub_repo)
        return 0

    cfg = load_pipeline_config(Path(a.repo_root) / a.config if not Path(a.config).is_absolute() else a.config)
    if a.sources:
        keep = set(a.sources.split(","))
        for k in list(cfg["sources_config"]["sources"]):
            if k not in keep:
                cfg["sources_config"]["sources"][k]["enabled"] = False
    if a.max_docs:
        for v in cfg["sources_config"]["sources"].values():
            v["max_docs"] = v["max_docs_per_shard"] = a.max_docs
    out = Path(a.out)
    on_art = None
    if a.hub_repo and not a.no_push:
        on_art = lambda rels: hub.push_files(out, rels, a.hub_repo)  # noqa: E731
    pl = Pipeline(cfg, out, repo_root=a.repo_root, blocklist=a.blocklist, max_hours=a.max_hours, on_artifacts=on_art)
    if not pl.decontam.active:
        print("WARNING: no eval blocklist supplied; output is UNDECONTAMINATED and must not be used for training claims.")
    try:
        if a.cmd in ("run", "stage1"):
            pl.run_stage1()
        if a.cmd in ("run", "stage2"):
            pl.run_stage2()
        pl.write_report()
    except TimeBudgetReached as e:
        print(f"TIME BUDGET: {e}. Progress is saved; rerun the same command to resume.")
        pl.write_report()
        if a.hub_repo and not a.no_push:
            hub.push_folder(out, a.hub_repo)
        return EXIT_TIME_BUDGET
    if a.hub_repo and not a.no_push:
        hub.push_folder(out, a.hub_repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""CLI: `python -m drago_data <run|stage1|stage2|report|push|pull|push-blocklist|silver-review|silver-score> ...`  (see DESIGN.md)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_pipeline_config
from .pipeline import Pipeline, TimeBudgetReached

EXIT_TIME_BUDGET = 3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="drago_data")
    ap.add_argument("cmd", choices=["run", "stage1", "stage2", "report", "push", "pull", "bundle", "push-recipe", "push-bundle", "push-blocklist",
                                    "silver-review", "silver-score"])
    ap.add_argument("--config", default="configs/data/pipeline.yaml")
    ap.add_argument("--out", default=None, help="output dir (e.g. /kaggle/working/drago_data); bundle: dist dir")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--hub-repo", default=None, help="private HF dataset repo id; token from env HF_TOKEN only")
    ap.add_argument("--blocklist", action="append", default=None,
                    help="n-gram hash blocklist from evaluation-statistician; repeat for several (merged; headers must agree). "
                         "push-blocklist: the file(s) to upload to <hub-repo>/_blocklists/")
    ap.add_argument("--max-hours", type=float, default=None, help="wall-clock budget for this invocation")
    ap.add_argument("--sources", default=None, help="comma list restricting sources")
    ap.add_argument("--max-docs", type=int, default=None, help="smoke test: cap docs per shard (HF/local)")
    ap.add_argument("--no-push", action="store_true")
    r = ap.add_argument_group("redo (stage1 only; needs --hub-repo)")
    r.add_argument("--redo", default=None, help="comma list of sources whose hub artifacts are deleted before stage 1 (see redo.py); "
                                                  "stage 1 then processes only those. Invalidates stage 2: the reduce step restarts it")
    r.add_argument("--redo-tag", default=None, help="label of this redo; a tag already completed on the hub is never executed twice")
    r.add_argument("--confirm-redo", action="store_true", help="without it --redo only prints what would be deleted and exits 2")
    g = ap.add_argument_group("silver-review / silver-score")
    g.add_argument("--review-dir", default=None, help="silver-review: where silver_review.zip + manifest.json go (default: <out>/../silver_review)")
    g.add_argument("--n-clips", type=int, default=200)
    g.add_argument("--min-per-source", type=int, default=40, help="RFC-0002 row 23: >= 40 clips per source")
    g.add_argument("--overlap", type=float, default=0.2, help="share of clips rated by both W and Y")
    g.add_argument("--review-seed", default=None)
    g.add_argument("--sheet", nargs="+", default=None, help="silver-score: filled scoring_sheet .xlsx/.csv file(s)")
    g.add_argument("--score-out", default=None, help="silver-score: directory for silver_score.json (default: next to the first sheet)")
    g.add_argument("--boot", type=int, default=10000)
    g.add_argument("--allow-incomplete", action="store_true")
    a = ap.parse_args(argv)

    from . import hub
    if a.cmd == "bundle":
        from .bundle import build_bundle
        p = build_bundle(a.repo_root, a.out)
        print(f"wrote {p} ({p.stat().st_size // 1024} KiB). Upload it as a PRIVATE Kaggle Dataset (see DESIGN.md, Running on Kaggle).")
        return 0
    if a.cmd == "push-blocklist":
        if not a.hub_repo or not a.blocklist:
            print("ERROR: --hub-repo and at least one --blocklist FILE required", file=sys.stderr)
            return 2
        hub.kaggle_secret_to_env()
        if not hub.have_token():
            print("ERROR: HF_TOKEN not in environment", file=sys.stderr)
            return 2
        from . import recipe
        try:
            print("pushed", recipe.push_blocklists(a.hub_repo, a.blocklist), "to private repo", a.hub_repo)
        except hub.PublicRepoError as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 4
        except ValueError as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 2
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
    if a.cmd == "silver-score":
        import json
        from . import silver_score
        if not a.sheet:
            print("ERROR: --sheet required (filled scoring_sheet .xlsx or .csv)", file=sys.stderr)
            return 2
        res = silver_score.score(a.sheet, boot=a.boot, allow_incomplete=a.allow_incomplete)
        p = silver_score.write_score(res, a.score_out or Path(a.sheet[0]).resolve().parent)
        print(json.dumps({"gate": res["gate"]["verdict"], "reason": res["gate"]["reason"], "written": str(p)}, indent=1))
        return 0 if res["gate"]["verdict"] in ("PASS", "FAIL") else 5
    if not a.out:
        print("ERROR: --out required", file=sys.stderr)
        return 2
    if a.cmd == "silver-review":
        from .kaggle_runner import build_silver_review_kit
        hubstate = None
        if a.hub_repo:
            hub.kaggle_secret_to_env()
            if not hub.have_token():
                print("ERROR: --hub-repo given but HF_TOKEN not in environment / Kaggle secrets", file=sys.stderr)
                return 2
            hubstate = hub.HubState(a.hub_repo)
        rdir = a.review_dir or str(Path(a.out).resolve().parent / "silver_review")
        m = build_silver_review_kit(a.repo_root, a.out, rdir, hub=hubstate, sources=a.sources.split(",") if a.sources else None,
                                    n=a.n_clips, min_per_source=a.min_per_source, seed=a.review_seed, overlap=a.overlap)
        print(f"wrote {m['zip']}: {m['n_clips']} clips ({m['n_double_rated']} double-rated), skipped {m['skipped']}")
        return 0 if not m["shortfall"] else 6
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
    if a.redo:
        from . import redo as redo_mod
        if a.cmd != "stage1" or not a.hub_repo or a.no_push or not a.redo_tag:
            print("ERROR: --redo needs: command stage1, --hub-repo, a push-enabled run and --redo-tag", file=sys.stderr)
            return 2
        types = {k: v.get("type") for k, v in cfg["sources_config"]["sources"].items()}
        try:
            redone = redo_mod.run_redo(hub.HubState(a.hub_repo), a.redo.split(","), a.redo_tag, a.confirm_redo, types, out_dir=a.out)
        except redo_mod.RedoError as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 2
        a.sources = ",".join(redone)
    elif a.cmd in ("run", "stage1") and a.hub_repo and not a.no_push:
        from . import redo as redo_mod
        try:
            redo_mod.assert_no_pending(hub.HubState(a.hub_repo))
        except redo_mod.RedoError as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 2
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
    if pl.decontam.active:
        print("Decontamination: ACTIVE (" + pl.decontam.describe() + ")")
    else:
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

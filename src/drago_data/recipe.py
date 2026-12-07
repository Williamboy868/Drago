"""push-recipe: upload the dataset recipe (RFC-0002, source manifests, configs, generated dataset card) to a PRIVATE HF repo."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import load_yaml
from .hub import HOLDOUT_README, _check_path, ensure_private

PRIVATE_NOTE = ("**This dataset is private until the Stage 10 release gate.** Source licences are recorded, not enforced "
                "(standing human decision); every document carries a provenance_tag so sources can be removed before any public release.")


def build_card(sources_cfg: dict[str, Any]) -> str:
    rows = ["| source | type | provenance_tag | licence (recorded) | variety | use | enabled |", "|---|---|---|---|---|---|---|"]
    for name, s in sources_cfg["sources"].items():
        eval_only = bool(s.get("eval_only"))
        use = "eval-only (holdout_staging)" if eval_only else ("train; official test/val splits -> holdout_staging" if s.get("eval_splits") else
              ("train; MoE: one learner section per year x variety -> holdout_staging" if s.get("provenance_tag") == "moe_curriculum" else "train"))
        rows.append(f"| {name} | {s.get('type')} | {s.get('provenance_tag', 'per-row')} | {s.get('licence', 'unrecorded')} | "
                    f"{s.get('variety', 'per-row / unknown')} | {use} | {'yes' if s.get('enabled', True) else 'no (stub)'} |")
    ev = ["", "## Eval-only datasets (never training; hold-out register)", "", "| dataset | note |", "|---|---|"]
    for e in sources_cfg.get("eval_only_registry", []):
        ev.append(f"| {e['name']} | {e.get('note', '')} |")
    return "\n".join([
        "---", "license: other", "private: true", "---", "", "# Drago P1 pretraining data (recipe + shards)", "", PRIVATE_NOTE, "",
        "## Layout", "",
        "- `recipe/` : RFC-0002, source manifests, pipeline configs (this card is generated from `configs/data/sources.yaml`)",
        "- `final/source=*/lang=*/variety=*/tag=*/register=*/` : cleaned, deduplicated training shards (register = akan_pure | akan_light_mix | akan_mixed | en_dominant | bilingual_reference | na, from the word-level English share; bilingual_reference = dictionaries / bilingual editions); `final/_index.jsonl` has sha256 + counts",
        "- `pairs/` : EN-Akan parallel pairs (separate from monolingual shards)",
        "- `stage1/` : per-shard intermediate output (input of the global dedup)",
        "- `holdout_staging/` : **NOT FOR TRAINING**. Held-out evaluation material, private path only",
        "- `_state/` : resume markers, dedup state, native-review samples", "",
        "## Sources", "", *rows, *ev, ""])


def collect_recipe_files(root: Path, include_rfc: bool = True) -> dict[str, Path]:
    files: dict[str, Path] = {}
    rfc = root / "rfcs" / "RFC-0002.md"
    if include_rfc:
        if not rfc.exists():
            raise FileNotFoundError(f"{rfc} not found")
        files["recipe/RFC-0002.md"] = rfc
    for p in sorted((root / "state" / "data_sources").glob("*.tsv")):
        files[f"recipe/data_sources/{p.name}"] = p
    for p in sorted((root / "configs" / "data").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            files[f"recipe/configs/data/{p.relative_to(root / 'configs' / 'data').as_posix()}"] = p
    return files


def push_recipe(repo_id: str, root: str | Path, api: Any = None, include_rfc: bool = True) -> list[str]:
    """Create/verify the private dataset repo and upload the recipe in one commit. Returns the uploaded repo paths."""
    from huggingface_hub import CommitOperationAdd
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    root = Path(root)
    ensure_private(api, repo_id)                                  # raises PublicRepoError, before anything is read or sent
    files = collect_recipe_files(root, include_rfc)
    card = build_card(load_yaml(root / "configs" / "data" / "sources.yaml"))
    ops = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode("utf-8")),
           CommitOperationAdd(path_in_repo="holdout_staging/README.md", path_or_fileobj=HOLDOUT_README.encode("utf-8"))]
    ops += [CommitOperationAdd(path_in_repo=_check_path(rp), path_or_fileobj=str(lp)) for rp, lp in files.items()]
    api.create_commit(repo_id=repo_id, repo_type="dataset", operations=ops, commit_message="Dataset recipe and card")
    return [o.path_in_repo for o in ops]


def push_blocklists(repo_id: str, paths: list[str | Path], api: Any = None) -> list[str]:
    """Upload eval blocklists (hashes only) to `_blocklists/<file name>` of a PRIVATE hub repo, one commit. Refuses a public repo
    (PublicRepoError) BEFORE reading anything, and validates every header (ValueError) before sending. Returns the repo paths."""
    from huggingface_hub import CommitOperationAdd
    from .decontam import load_blocklist
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    ensure_private(api, repo_id)
    ops = []
    for p in paths:
        b = load_blocklist(p)                                   # raises on a bad header
        ops.append(CommitOperationAdd(path_in_repo=f"_blocklists/{Path(p).name}", path_or_fileobj=str(p)))
        print(f"{b.name}: {len(b.hashes)} hashes sha256 {b.sha256}")
    if len({o.path_in_repo for o in ops}) != len(ops):
        raise ValueError("two blocklists share a file name")
    api.create_commit(repo_id=repo_id, repo_type="dataset", operations=ops, commit_message=f"blocklists ({len(ops)})")
    return [o.path_in_repo for o in ops]


def push_bundle(repo_id: str, bundle_path: str | Path, api: Any = None) -> str:
    from huggingface_hub import CommitOperationAdd
    from .bundle import HUB_CODE_PATH
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    ensure_private(api, repo_id)
    api.create_commit(repo_id=repo_id, repo_type="dataset", commit_message="code bundle",
                      operations=[CommitOperationAdd(path_in_repo=HUB_CODE_PATH, path_or_fileobj=str(bundle_path))])
    return HUB_CODE_PATH

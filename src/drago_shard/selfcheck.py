"""Offline self-check of an extracted shard bundle: configs parse, library pin matches, the whole step runs on the built-in fixture (SMOKE) and the
recipe loader reads what the sharder wrote. No network, no hub, no token. Raises RuntimeError listing every problem."""
from __future__ import annotations

import tempfile
from pathlib import Path


def run(root: str | Path, log=print) -> None:
    root = Path(root)
    problems: list[str] = []
    try:
        import yaml
        from .config import load_config
        cfg = load_config(root)
        for need in ("configs/data/decontam.yaml", "configs/data/tokenizer.yaml", "configs/shard/shard.yaml", "configs/train/recipes/c1.yaml"):
            if not (root / need).is_file():
                problems.append(f"missing {need}")
        pin = yaml.safe_load((root / "configs/data/tokenizer.yaml").read_text(encoding="utf-8"))["library"]["pin"]
        import tokenizers
        if tokenizers.__version__ != pin:
            problems.append(f"tokenizers {tokenizers.__version__} installed, pinned {pin}")
        if not problems:
            from drago_train.recipe import load_recipe
            for p in sorted((root / "configs/train/recipes").glob("*.yaml")):
                load_recipe(p)
            from . import run as runmod
            with tempfile.TemporaryDirectory() as td:
                res, hub, scfg = runmod.run_smoke(root, td, procs=2, log=lambda s: None)
                if not res.get("complete"):
                    problems.append(f"SMOKE run not complete: {res.get('remaining')}")
                else:
                    from drago_train.recipe import load_recipe as lr
                    from drago_train.recipe_loader import RecipeLoader
                    ld = RecipeLoader(hub.root / f"shards/{scfg['shard_set']}/train", 64, 0, lr(root / "configs/train/recipes/c1.yaml"), 20000, verify=True)
                    x = ld.take(4)
                    ld.close()
                    if x.shape != (4, 65):
                        problems.append(f"recipe loader returned {x.shape}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"{type(e).__name__}: {e}")
    if problems:
        raise RuntimeError("shard self-check FAILED (nothing was written to the hub):\n- " + "\n- ".join(problems))
    log("shard self-check ok: configs parse, tokenizers pin matches, SMOKE run complete (procs=2, real process pool), recipe loader reads the shards")

"""Bundle self-check for the tokenizer notebook: every file the tokenizer needs is present, parses, and the library matches the pin."""
from __future__ import annotations

from pathlib import Path


def run(root: str | Path, log=print) -> None:
    from ..config import load_yaml
    root = Path(root)
    cdir = root / "configs" / "data"
    problems: list[str] = []
    need = ["tokenizer.yaml", "tokenizer_lookalikes_extra.yaml", "akan_normalisation.yaml", "decontam.yaml"]
    for n in need:
        if not (cdir / n).is_file():
            problems.append(f"missing configs/data/{n}")
    for n in ["build.py", "heldout.py", "sample.py", "evaluate.py", "store.py", "run.py", "normalise.py", "specials.py", "sources.py", "smoke.py"]:
        if not (root / "src" / "drago_data" / "tok" / n).is_file():
            problems.append(f"missing src/drago_data/tok/{n}")
    if not problems:
        try:
            from . import build, run as _run
            from .config import load_tok_config
            from .normalise import build_normalizer, merged_normalisation_cfg
            cfg = load_tok_config(cdir / "tokenizer.yaml")
            _run.check_library(cfg)
            n = build_normalizer(merged_normalisation_cfg(cfg, cdir))
            if n.normalize_str("mεfrε") != "mɛfrɛ" or n.normalize_str("mԑfrԑ") != "mɛfrɛ":
                problems.append("normaliser self-test failed")
            tk = build.train(["mɛfrɛ sɛ the of and " * 30, "ɔbarima ɛyɛ in is that " * 30], 800, strict=False)
            ids = tk.encode("<|twi|> x", add_special_tokens=False).ids
            if min(ids) < 512 or tk.token_to_id("<|bos|>") != 1:
                problems.append("special-token self-test failed")
        except Exception as e:  # noqa: BLE001
            problems.append(f"{type(e).__name__}: {e}")
    if problems:
        raise RuntimeError("tokenizer self-check FAILED (nothing was written to the hub):\n- " + "\n- ".join(problems))
    log("tokenizer self-check ok: configs parse, library matches the pin, specials and normaliser behave")

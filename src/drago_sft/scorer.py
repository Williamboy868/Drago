"""The statistician's sealed scorer (RFC-0005 5.3, Addendum 2 R3 d/e): dev metrics call it, never a copy of its rules.

The file is read from state/handoff/sft_scorer/ (the notebooks bundle it byte for byte at the same path). Only bytes with the pinned
sha256 are executed."""
from __future__ import annotations

import hashlib
import types
from functools import lru_cache
from pathlib import Path

SCORER_REL = "state/handoff/sft_scorer/sft_accept.py"
SCORER_SHA256 = "30381bbc6b5b1d72af313045eec9f90f522b4676d47f16cc3852dd6af24a0490"
SCORER_PATH = Path(__file__).resolve().parents[2] / SCORER_REL


@lru_cache(maxsize=1)
def load_scorer(path: Path = SCORER_PATH) -> types.ModuleType:
    data = Path(path).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != SCORER_SHA256:
        raise RuntimeError(f"{path}: sha256 {got} is not the sealed scorer {SCORER_SHA256}")
    module = types.ModuleType("sft_accept")
    module.__file__ = str(path)
    exec(compile(data, str(path), "exec"), module.__dict__)          # exactly the verified bytes
    return module

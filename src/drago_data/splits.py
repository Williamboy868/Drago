"""Split detection from FILE PATHS. The path is authoritative: a file whose name contains test/val/valid/validation/dev/eval
goes 100% to holdout, whatever its rows' own `split` column says (mirrors ship mixed-label files; seen 2026-12-04)."""
from __future__ import annotations

import re

_TOKEN = r"(test|validation|valid|val|dev|evaluation|eval|train)"
_SPLIT_RE = re.compile(r"(?i)(?:^|[/_.\-])" + _TOKEN + r"(?=[/_.\-]|$)")
_NORM = {"valid": "validation", "val": "validation", "dev": "validation", "eval": "test", "evaluation": "test"}
EVAL_WORDS = {"test", "validation", "valid", "val", "dev", "eval", "evaluation"}


class LeakError(RuntimeError):
    """A held-out (test/val/dev/eval) document was about to be written into a training output."""


def detect_split(path_or_value: str, default: str = "train") -> str:
    m = _SPLIT_RE.search((path_or_value or "").split("#", 1)[0])
    if not m:
        return default
    s = m.group(1).lower()
    return _NORM.get(s, s)


def path_is_eval(path: str) -> bool:
    """True if ANY split token in the file path (not the row-range suffix) is a test/val/dev/eval word."""
    p = (path or "").split("#", 1)[0]
    return any(m.group(1).lower() in EVAL_WORDS for m in _SPLIT_RE.finditer(p))

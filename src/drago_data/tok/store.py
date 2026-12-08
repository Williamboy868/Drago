"""Versioned tokenizer upload. Writes ONLY under the tokenizer/ prefix (enforced here, not by the caller), in ONE commit, and refuses to
overwrite an existing version unless confirmed."""
from __future__ import annotations

from typing import Any

PREFIX = "tokenizer/"


class StoreError(RuntimeError):
    pass


def _path(prefix: str, version: str, vocab: int, name: str) -> str:
    for part in (version, name):
        if not part or "/" in part or "\\" in part or part in (".", "..") or ".." in part:
            raise StoreError(f"illegal path component {part!r}")
    p = f"{prefix}{version}/vocab={int(vocab)}/{name}"
    if not p.startswith(prefix):
        raise StoreError(f"{p} is outside {prefix}")
    return p


class TokenizerStore:
    def __init__(self, hub: Any, prefix: str = PREFIX):
        if prefix != PREFIX:
            raise StoreError(f"the only allowed prefix is {PREFIX!r}")
        self.hub, self.prefix = hub, prefix

    def existing(self, version: str, vocab: int) -> list[str]:
        return self.hub.list_files(f"{self.prefix}{version}/vocab={int(vocab)}/", refresh=True)

    def upload(self, version: str, by_vocab: dict[int, dict[str, bytes]], confirm_overwrite: bool = False) -> list[str]:
        """by_vocab: vocab size -> {file name: bytes}. All-or-nothing: one commit with every file of every vocab size."""
        adds: dict[str, bytes] = {}
        for vocab, files in by_vocab.items():
            clash = self.existing(version, vocab)
            if clash and not confirm_overwrite:
                raise StoreError(f"{self.prefix}{version}/vocab={vocab}/ already exists on the hub ({len(clash)} files). Pick a new TOKENIZER_VERSION, "
                                 f"or set CONFIRM_OVERWRITE = True to replace it.")
            for name, b in files.items():
                adds[_path(self.prefix, version, vocab, name)] = b
        if not adds or any(not p.startswith(self.prefix) for p in adds):
            raise StoreError("nothing to upload or a path escapes the tokenizer/ prefix")
        self.hub.commit_ops(adds=adds, message=f"tokenizer {version}")
        return sorted(adds)

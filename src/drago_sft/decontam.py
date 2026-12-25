"""RFC-0005 4.9 decontamination of SFT training and dev items. Hashes only: no eval text is ever read here.

The blocklist directory (an input) holds:
  *.txt                          13-gram lists in the lab format (`drago_data.decontam`, header `# drago-ngram-blocklist ngram=13 ...`):
                                 the ten existing benchmark lists (EXISTING_LISTS) plus the statistician's SFT lists (any other name)
  <name>.exact.sha256            for every SFT list <name>: sha256 of ' '.join(tokens(unit)) of its short units (4-12 tokens have no
                                 13-gram). An item is removed if a user turn, assistant target or tool result has such a hash.
  set_t_tool_identities.json     hashed set-T tool identities (RFC 3.5):
                                 {"format": "drago-tool-identity", "version": 1, "hash": "blake2b-8", "names": [16 hex],
                                  "signatures": [16 hex], "desc8grams": [16 hex]}
                                 `tool_identity()` below produces it from specs, with `data.common.tool_keys` as the string forms.

Public benchmarks that may not be trained on (BFCL, When2Call test, FLORES) are hashed in memory by `add_texts`.
Anything missing raises: a build never runs with fewer lists than asked for.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from drago_data.decontam import hash_ngram, load_blocklist, ngram_hashes, tokens

from .data.common import DEFAULT_SYSTEM, SYSTEM_PARAPHRASES, tool_keys
from .template import TOOLS_HEADER, canonical_json

EXISTING_LISTS = ("afrimgsm_twi", "afrimmlu_twi", "afrisenti_twi", "arc_easy", "asantetwisenti", "bece_asante", "blimp", "gsm8k",
                  "mafand_en_twi", "reasoning_primitives")
IDENTITY_FILE = "set_t_tool_identities.json"
N = 13
# Addendum 2 R3 (a): the only system text that is not scanned (the lab's own frozen strings, shared with set T by design).
EXEMPT_SYSTEM_STRINGS = tuple(sorted((DEFAULT_SYSTEM, *SYSTEM_PARAPHRASES), key=len, reverse=True))


def scannable_system(text: str) -> str:
    """A system text without the exact default text, the 20 frozen paraphrases and the literal "# Tools" line."""
    for s in EXEMPT_SYSTEM_STRINGS:
        text = text.replace(s, " ")
    return "\n".join(ln for ln in text.split("\n") if ln != TOOLS_HEADER).strip()


def _h(s: str) -> str:
    return f"{hash_ngram([s]):016x}"


def exact_hash(text: str) -> str | None:
    t = tokens(text)
    return hashlib.sha256(" ".join(t).encode("utf-8")).hexdigest() if t else None


def message_units(rec: dict) -> list[str]:
    """User turns, assistant targets and tool results, one string each (calls and results in the template's canonical JSON)."""
    out = []
    for m in rec["messages"]:
        c = m.get("tool_call", m.get("content"))
        out.append(c if isinstance(c, str) else canonical_json(c))
    return out


def tool_identity(specs: Iterable[dict]) -> dict:
    """The identity file content for a set of specs (for the owner of set T; only hashes leave it)."""
    names, sigs, grams = set(), set(), set()
    for s in specs:
        n, sig, g = tool_keys(s)
        names.add(_h(n))
        sigs.add(_h(sig))
        grams |= {_h(x) for x in g}
    return {"format": "drago-tool-identity", "version": 1, "hash": "blake2b-8", "names": sorted(names), "signatures": sorted(sigs),
            "desc8grams": sorted(grams)}


class SftDecontam:
    def __init__(self, blocklist_dir: str | Path, existing: Iterable[str] = EXISTING_LISTS, require_sft: bool = True):
        d = Path(blocklist_dir)
        self.lists: dict[str, set[int]] = {}
        self.sha: dict[str, str] = {}
        for p in sorted(d.glob("*.txt")):
            b = load_blocklist(p)
            if b.ngram != N:
                raise ValueError(f"{p.name}: {b.ngram}-gram list; only {N}-gram lists are used here")
            if b.name in self.lists:
                raise ValueError(f"two blocklists named {b.name!r}")
            self.lists[b.name] = b.hashes
            self.sha[b.name] = b.sha256
        missing = [n for n in existing if n not in self.lists]
        if missing:
            raise FileNotFoundError(f"blocklists missing from {d}: {missing}")
        self.sft_lists = sorted(set(self.lists) - set(existing))
        self.exact: dict[str, set[str]] = {}
        for p in sorted(d.glob("*.exact.sha256")):
            name = p.name[:-len(".exact.sha256")]
            rows = {ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
            if any(len(h) != 64 or any(c not in "0123456789abcdef" for c in h) for h in rows):
                raise ValueError(f"{p.name}: not a list of sha256 hashes")
            self.exact[name] = rows
            self.sha[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        no_exact = [n for n in self.sft_lists if n not in self.exact]
        if require_sft and no_exact:
            raise FileNotFoundError(f"{d}: exact-hash files missing for {no_exact}")
        ident = d / IDENTITY_FILE
        if require_sft and (not self.sft_lists or not ident.is_file()):
            raise FileNotFoundError(f"{d}: the statistician's SFT inputs are missing (at least one SFT 13-gram list and {IDENTITY_FILE})")
        self.names, self.sigs, self.grams = set(), set(), set()
        if ident.is_file():
            o = json.loads(ident.read_text(encoding="utf-8"))
            if (o.get("format"), o.get("version"), o.get("hash")) != ("drago-tool-identity", 1, "blake2b-8"):
                raise ValueError(f"{IDENTITY_FILE}: unknown format")
            self.names, self.sigs, self.grams = set(o["names"]), set(o["signatures"]), set(o["desc8grams"])
            if not self.names or not self.sigs:
                raise ValueError(f"{IDENTITY_FILE}: empty")
            self.sha[IDENTITY_FILE] = hashlib.sha256(ident.read_bytes()).hexdigest()
        self._union: set[int] | None = None

    def add_texts(self, name: str, texts: Iterable[str]) -> int:
        if name in self.lists:
            raise ValueError(f"list {name!r} already loaded")
        self.lists[name] = {h for t in texts for h in ngram_hashes(t, N)}
        self._union = None
        return len(self.lists[name])

    def text_hit(self, text: str) -> str | None:
        """Name of the first list (by name) sharing a 13-gram with the text, else None."""
        if self._union is None:
            self._union = set().union(*self.lists.values()) if self.lists else set()
        for h in ngram_hashes(text, N):
            if h in self._union:
                return next(n for n in sorted(self.lists) if h in self.lists[n])
        return None

    def tool_hit(self, spec: dict) -> bool:
        n, sig, g = tool_keys(spec)
        if _h(n) in self.names or _h(sig) in self.sigs:
            return True
        return bool(g) and sum(_h(x) in self.grams for x in g) / len(g) >= 0.5

    def record_hit(self, rec: dict) -> str | None:
        """'set_t_tool' or a list name. Scanned: every message (calls and results serialised), every tool and argument description, and
        the system text minus the exact frozen strings of `scannable_system`."""
        tools = rec.get("tools") or []
        if any(self.tool_hit(t) for t in tools):
            return "set_t_tool"
        if self.exact:
            units = {exact_hash(u) for u in message_units(rec)}
            for name in sorted(self.exact):
                if units & self.exact[name]:
                    return f"{name}:exact"
        texts = [record_messages_text(rec), scannable_system(rec.get("system") or "")]
        for t in tools:
            texts.append(t.get("description", ""))
            texts += [p.get("description", "") for p in t.get("parameters", {}).get("properties", {}).values()]
        for x in texts:
            hit = self.text_hit(x)
            if hit:
                return hit
        return None


def record_messages_text(rec: dict) -> str:
    parts = []
    for m in rec["messages"]:
        c = m.get("tool_call", m.get("content"))
        parts.append(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))
    return "\n".join(parts)

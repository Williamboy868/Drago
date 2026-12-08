"""Reserved special tokens: ids 0..511, FIXED names and order. Never reorder or rename: a retrained tokenizer must keep every id."""
from __future__ import annotations

N_RESERVED = 512

# (id = position). Names follow RFC-0001 row 34 (chat roles, tool call/result, think, retrieved doc / cite, abstain, language tags,
# Akan variety tags) and RFC-0002 row 29 (<|twi|>, <|twi-en|>). New names may only REPLACE a `<|reserved_NNN|>` slot, never move one.
_NAMED = [
    "<|pad|>", "<|bos|>", "<|eos|>",
    "<|twi|>", "<|twi-en|>", "<|en|>",
    "<|asante|>", "<|akuapem|>", "<|fante|>",
    "<|system|>", "<|user|>", "<|assistant|>", "<|end_turn|>",
    "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>", "<|/tool_result|>",
    "<|think|>", "<|/think|>",
    "<|retrieved_doc|>", "<|/retrieved_doc|>", "<|cite|>", "<|/cite|>",
    "<|abstain|>",
]


def special_names() -> list[str]:
    out = list(_NAMED)
    out += [f"<|reserved_{i:03d}|>" for i in range(len(out), N_RESERVED)]
    assert len(out) == N_RESERVED and len(set(out)) == N_RESERVED
    return out


def special_ids() -> dict[str, int]:
    return {n: i for i, n in enumerate(special_names())}

"""Shared record format, RFC-0005 section 3 limits, content checks, tool identity, source pins and the denylist.

Record (one JSON object per line):
  {"id", "kind": "tool"|"chat", "lang": "en"|"twi"|"cs", "behaviour", "split": "train"|"dev",
   "system": str|None, "tools": [spec, ...], "messages": [...], "provenance": {...}, "meta": {...}}
Messages:
  {"role": "user", "content": str}
  {"role": "assistant", "content": str}
  {"role": "assistant", "tool_call": {"name": str, "arguments": {...}}}
  {"role": "tool", "content": {...}}            (a JSON object; truncation to 256 tokens is done by the renderer)
`system` is the system_text only; the `# Tools` block is built by the renderer from `tools`.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterable

SPEC_KEYS = ("name", "description", "parameters")
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
SCALARS = ("string", "integer", "number", "boolean")
FORMATS = ("date", "time", "date-time")
MAX_DESC, MAX_PROPS, MAX_SPEC_TOKENS, MAX_BLOCK_TOKENS, MAX_TOOLS, MAX_ITEM_TOKENS, MAX_CALLS = 200, 8, 300, 900, 5, 2048, 3
# RFC-0005 4.2 code-type tools, narrowed to whole tokens by Addendum 1 R6.
CODE_TERMS = {"python", "code", "codes", "sql", "shell", "bash", "exec", "script", "scripts", "regex", "regexp", "javascript", "typescript",
              "powershell", "sqlite", "mysql", "postgresql", "nosql"}
# a "code"/"codes" token right after one of these is not a code tool (zip code, country code, ...)
CODE_OK_PREFIX = {"zip", "postal", "post", "country", "currency", "language", "area", "dialing", "dial", "phone", "calling", "airport", "iata", "icao",
                  "airline", "flight", "promo", "promotional", "discount", "coupon", "voucher", "referral", "gift", "product", "item", "sku", "bar", "qr",
                  "hs", "tax", "state", "region", "city", "station", "stock", "ticker", "exchange", "error", "status", "response", "http", "color",
                  "colour", "hex", "verification", "confirmation", "booking", "reservation", "tracking", "access", "otp", "activation", "postcode"}
CODE_PARAMS = {"code", "script", "sql", "command"}
# the pre-R6 substring rule; used only to list kept items for the adversarial auditor, never to drop
OLD_CODE_TOOL_RE = re.compile(r"python|code|sql|shell|bash|exec|script|regex", re.I)

DEFAULT_SYSTEM = "You are Drago, a helpful assistant who speaks English and Twi. Reply in the language the user writes in."
# RFC-0005 2.2: 20 fixed English paraphrases, written once and frozen with the data.
SYSTEM_PARAPHRASES = [
    "You are Drago, a helpful assistant for English and Twi speakers. Answer in the user's language.",
    "You are Drago. You help people in English and Twi, replying in whichever language they use.",
    "Your name is Drago. You are a helpful bilingual assistant in English and Twi; match the user's language.",
    "You are Drago, an assistant that understands English and Twi. Respond in the language of the request.",
    "Act as Drago, a friendly assistant. Reply in English to English and in Twi to Twi.",
    "You are Drago, a polite and helpful assistant. Use the same language as the user, English or Twi.",
    "Drago is a helpful assistant that speaks English and Twi. Always answer in the user's language.",
    "You are Drago. Be helpful and clear, and reply in the language the user writes in.",
    "You are the assistant Drago. You speak both English and Twi and follow the user's choice of language.",
    "You are Drago, a concise assistant for English and Twi. Keep to the language of the user.",
    "As Drago, help the user with their request. Write your answer in the language they used.",
    "You are Drago, built to help in English and Twi. Mirror the user's language in your replies.",
    "You are a helpful assistant called Drago. If the user writes Twi, reply in Twi; if English, reply in English.",
    "You are Drago. Help the user honestly, in English or Twi according to how they write.",
    "You are Drago, a bilingual helper. Read the request and respond in the same language.",
    "You are Drago, a helpful assistant. You know English and Twi and reply in the one the user picks.",
    "Be Drago, a helpful and careful assistant who answers English in English and Twi in Twi.",
    "You are Drago, an English and Twi assistant. Give useful answers in the user's own language.",
    "You are Drago. Assist the user in a friendly way, keeping the reply in their language.",
    "You are Drago, a helpful AI assistant. Your reply language follows the user: English or Twi.",
]

# ---------------------------------------------------------------- source pins and denylist
# revision read from the HF API on 2026-12-25; licence string as read by literature/sft_licence_check_2026-12-25.md
PINS: dict[str, dict[str, str]] = {
    "xlam": {"repo": "Salesforce/xlam-function-calling-60k", "revision": "26d14ebfe18b1f7b524bd39b404b50af5dc97866",
             "licence": "CC-BY-4.0; card: research purposes only; gated (terms accepted by the human 2026-12-25)",
             "generator": "DeepSeek-V2-Chat (ids 0-33658), Mixtral-8x22B-Instruct (rest)"},
    "argilla": {"repo": "argilla/apigen-function-calling", "revision": "170a8a7e0832101f2495a00c9ad9ba1821d3a9b0",
                "licence": "CC-BY-4.0", "generator": "per row model_name (card: Qwen2.5-72B-Instruct)"},
    "when2call": {"repo": "nvidia/When2Call", "revision": "0582f7749df63a96fdc3070932e83e72396ace53",
                  "licence": "CC-BY-4.0", "generator": "synthetic, model not stated"},
    "toucan": {"repo": "Agent-Ark/Toucan-1.5M", "revision": "0df3cf37f2abefb380370cfb02eabea2a35ae782",
               "licence": "Apache-2.0", "generator": "Qwen3-32B, Kimi-K2, GPT-OSS-120B"},
    "toolace": {"repo": "Team-ACE/ToolACE", "revision": "6bda777c88d21e5a204703c1ee45597a8fa4f734",
                "licence": "Apache-2.0", "generator": "not named (frontier LLM)"},
    "hermes": {"repo": "NousResearch/hermes-function-calling-v1", "revision": "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
               "licence": "Apache-2.0", "generator": "not stated"},
    "glaive": {"repo": "glaiveai/glaive-function-calling-v2", "revision": "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac",
               "licence": "Apache-2.0", "generator": "not stated"},
    "smoltalk": {"repo": "HuggingFaceTB/smol-smoltalk", "revision": "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc",
                 "licence": "Apache-2.0 tag; reused parts keep their own licences", "generator": "per row source"},
    "aya": {"repo": "CohereLabs/aya_dataset", "revision": "f9ea04583f02a8f86404ff6c58bf75fe637df8a2",
            "licence": "Apache-2.0", "generator": "human-written"},
    "nllb": {"repo": "facebook/nllb-200-distilled-1.3B", "revision": "7be3e24664b38ce1cac29b8aeed6911aa0cf0576",
             "licence": "CC-BY-NC-4.0", "generator": "NLLB-200-distilled-1.3B"},
    "qwen": {"repo": "Qwen/Qwen2.5-7B-Instruct", "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
             "licence": "Apache-2.0", "generator": "Qwen2.5-7B-Instruct"},
    "mistral": {"repo": "mistralai/Mistral-7B-Instruct-v0.3", "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71",
                "licence": "Apache-2.0", "generator": "Mistral-7B-Instruct-v0.3"},
}


class Denied(RuntimeError):
    pass


def assert_allowed(repo: str, path: str = "") -> None:
    """RFC-0005 4.1 'Never trained on'. Called before every download."""
    r, p = repo.lower(), path.lower()
    if (any(x in r for x in ("berkeley-function-calling", "bfcl", "xp3", "aya_collection", "afrisenti", "flores"))
            or "bfcl" in p or ("when2call" in r and "test" in p)):
        raise Denied(f"refusing to fetch {repo}/{path}: on the RFC-0005 never-train list")


# ---------------------------------------------------------------- serialisation, ids, files
def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def stable_hash(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).digest()[:8], "big")


def unit(*parts: Any) -> float:
    return stable_hash(*parts) / 2.0 ** 64


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    n = 0
    with open(tmp, "wb") as raw:
        # mtime=0 keeps gzip output byte-identical for identical rows
        f = gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) if path.name.endswith(".gz") else raw
        for r in rows:
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
            n += 1
        if f is not raw:
            f.close()
    tmp.replace(path)
    return n


def read_jsonl(path: str | Path) -> list[dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def approx_tokens(text: str) -> int:
    """Conservative stand-in when the Drago tokenizer is not available (about 3 bytes per token)."""
    return (len(text.encode("utf-8")) + 2) // 3


def load_counter(tokenizer_json: str | Path | None) -> tuple[Callable[[str], int], str]:
    if tokenizer_json:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tokenizer_json))
        return (lambda s: len(tok.encode(s, add_special_tokens=False).ids)), "drago:" + file_sha256(tokenizer_json)[:16]
    return approx_tokens, "approx_bytes/3"


# ---------------------------------------------------------------- specs and calls
class Drop(Exception):
    """An item that the RFC says to drop. str(e) is the counted reason."""


def is_code_tool(name: str, description: str) -> bool:
    for tokens in (re.split(r"[_0-9]+", name), re.findall(r"[a-z]+", description.lower())):
        prev = None
        for t in tokens:
            if t in CODE_TERMS and not (t in ("code", "codes") and prev in CODE_OK_PREFIX):
                return True
            prev = t
    return False


def check_spec(spec: dict, count: Callable[[str], int] = approx_tokens) -> None:
    if tuple(spec) != SPEC_KEYS:
        raise Drop("spec_keys")
    if not NAME_RE.match(spec["name"] or ""):
        raise Drop("tool_name")
    d = spec["description"]
    if not d or len(d) > MAX_DESC:
        raise Drop("tool_desc_len")
    if not is_english(d):
        raise Drop("tool_desc_not_english")
    p = spec["parameters"]
    props = p.get("properties")
    if p.get("type") != "object" or not isinstance(props, dict):
        raise Drop("params_shape")
    if len(props) > MAX_PROPS:
        raise Drop("too_many_props")
    if any(r not in props for r in p.get("required", [])):
        raise Drop("required_unknown")
    for v in props.values():
        t = v.get("type")
        if t == "array":
            if v.get("items", {}).get("type") not in ("string", "integer", "number"):
                raise Drop("array_items")
        elif t not in SCALARS:
            raise Drop("nested_or_unknown_type")
        if not v.get("description"):
            raise Drop("prop_desc_missing")
        if "format" in v and (t != "string" or v["format"] not in FORMATS):
            raise Drop("format")
        if "enum" in v and (t != "string" or not v["enum"] or not all(isinstance(e, str) for e in v["enum"])):
            raise Drop("enum")
    if is_code_tool(spec["name"], d) or CODE_PARAMS & {k.lower() for k in props}:
        raise Drop("code_tool")
    if count(dumps(spec)) > MAX_SPEC_TOKENS:
        raise Drop("spec_tokens")


def _type_ok(v: Any, s: dict) -> bool:
    t = s["type"]
    if t == "string":
        if not isinstance(v, str):
            return False
        if "enum" in s and v not in s["enum"]:
            return False
        fmt = s.get("format")
        if fmt == "date":
            return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", v))
        if fmt == "time":
            return bool(re.fullmatch(r"\d{2}:\d{2}(:\d{2})?", v))
        if fmt == "date-time":
            return bool(re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", v))
        return True
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "boolean":
        return isinstance(v, bool)
    return isinstance(v, list) and all(_type_ok(x, {"type": s["items"]["type"]}) for x in v)


def check_call(call: Any, tools: list[dict]) -> dict:
    """Validate and return the call with argument keys in the spec's property order (RFC 3.2)."""
    if not isinstance(call, dict):
        raise Drop("call_shape")
    spec = next((t for t in tools if t["name"] == call.get("name")), None)
    args = call.get("arguments")
    if spec is None or not isinstance(args, dict):
        raise Drop("call_unknown_tool")
    props, req = spec["parameters"]["properties"], spec["parameters"].get("required", [])
    if any(k not in props for k in args) or any(r not in args for r in req):
        raise Drop("call_args_keys")
    if not all(_type_ok(v, props[k]) for k, v in args.items()):
        raise Drop("call_args_type")
    return {"name": spec["name"], "arguments": {k: args[k] for k in props if k in args}}


# ---------------------------------------------------------------- content checks (RFC 4.4)
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")


def numbers(text: str) -> set[str]:
    out = set()
    for m in NUM_RE.findall(text):
        s = m.replace(",", "")
        if s.count(".") <= 1:
            f = float(s)
            out.add(str(int(f)) if f == int(f) else repr(f))
        else:
            out.add(s)
    return out


def number_check(reply: str, *sources: str) -> bool:
    """Every number in a result-use reply appears in the tool result or in the request. Line-start list markers are not numbers."""
    body = re.sub(r"(?m)^\s*(?:\*\*)?\d{1,2}[.)](?=\s)", " ", reply)
    have: set[str] = set()
    for s in sources:
        have |= numbers(s)
    return numbers(body) <= have


_CODE_RE = re.compile(r"```|\bdef \w+\(|(?m:^\s*(?:import|from) [a-z_.]+(?: import|$))|#include|console\.log|\bpublic static\b|\bSELECT\b[\s\S]{0,80}\bFROM\b|"
                      r"\bfunction\s*\w*\(|=>\s*\{|</?(?:div|html|span)\b")
_MATH_RE = re.compile(r"\\frac|\\\(|\\\[|\$\$|\\boxed|[\dxy)]\s*=\s*[\d(\-]|\d\s*=\s*\d")
_OPS_RE = re.compile(r"(?<=[\d)])(?:\s*[+*×÷^]\s*|\s+-\s+|\s+/\s+)(?=[\d(])")


def maths_or_code(text: str) -> bool:
    t = re.sub(r"\d{4}-\d{2}-\d{2}", " ", text)
    return bool(_CODE_RE.search(t) or _MATH_RE.search(t) or len(_OPS_RE.findall(t)) >= 3)


def is_english(text: str) -> bool:
    """Script-level filter: rejects CJK, Cyrillic, Twi letters and heavily accented text."""
    letters = [c for c in text if c.isalpha()]
    if any(c in "ɛɔƐƆ" for c in letters) or any(ord(c) > 0x24F for c in letters):
        return False
    return not letters or sum(c.isascii() for c in letters) / len(letters) >= 0.97


def looks_english(text: str) -> bool:
    """For free-running prose: also require common English words (Latin-script Portuguese, Spanish, ... are rejected)."""
    w = re.findall(r"[a-z']+", text.lower())
    common = {"the", "a", "to", "i", "you", "is", "of", "and", "for", "in", "it", "me", "my", "can", "what", "on", "with", "please", "how", "do",
              "that", "this", "be", "are", "your", "have"}
    return is_english(text) and (len(w) < 6 or sum(x in common for x in w) / len(w) >= 0.12)


def record_text(rec: dict) -> str:
    parts = []
    for m in rec["messages"]:
        if "tool_call" in m:
            parts.append(dumps(m["tool_call"]))
        else:
            c = m["content"]
            parts.append(c if isinstance(c, str) else dumps(c))
    return "\n".join(parts)


MAX_RESULT_TOKENS = 256


def visible_result(result: dict, count: Callable[[str], int]) -> str:
    """The part of a result the model sees (RFC 3.3 cuts at 256 tokens); the cut point here is proportional."""
    s = dumps(result)
    n = count(s)
    return s if n <= MAX_RESULT_TOKENS else s[: int(len(s) * MAX_RESULT_TOKENS / n)]


def record_tokens(rec: dict, count: Callable[[str], int]) -> int:
    n = count(record_text(rec)) + 3 * len(rec["messages"]) + 4
    n -= sum(max(0, count(dumps(m["content"])) - MAX_RESULT_TOKENS - 3) for m in rec["messages"] if m["role"] == "tool")
    if rec.get("system"):
        n += count(rec["system"])
    if rec.get("tools"):
        n += sum(count(dumps(t)) + 1 for t in rec["tools"])
    return n


def check_record(rec: dict, count: Callable[[str], int] = approx_tokens) -> dict:
    """Structural RFC checks for any conversation (tool or chat). Returns rec (call arguments re-ordered) or raises Drop."""
    tools = rec.get("tools") or []
    if rec["kind"] == "tool":
        if not 1 <= len(tools) <= MAX_TOOLS:
            raise Drop("tool_count")
        for t in tools:
            check_spec(t, count)
        if len({t["name"] for t in tools}) != len(tools):
            raise Drop("duplicate_tool_name")
        if sum(count(dumps(t)) + 1 for t in tools) > MAX_BLOCK_TOKENS:
            raise Drop("tools_block_tokens")
    msgs = rec["messages"]
    if not msgs or msgs[0]["role"] != "user" or msgs[-1]["role"] != "assistant":
        raise Drop("turn_order")
    prev, ncalls = None, 0
    seen: list[str] = []
    after_result = False
    for m in msgs:
        role = m["role"]
        is_call = "tool_call" in m
        if role == "user":
            if prev not in (None, "text"):
                raise Drop("turn_order")
            if not str(m.get("content", "")).strip():
                raise Drop("empty_user")
            seen.append(m["content"])
        elif role == "assistant":
            if prev not in ("user", "tool"):
                raise Drop("turn_order")
            if is_call:
                ncalls += 1
                m["tool_call"] = check_call(m["tool_call"], tools)
            elif not str(m.get("content", "")).strip():
                raise Drop("empty_reply")
            elif after_result and not number_check(m["content"], *seen):
                raise Drop("number_check")
        elif role == "tool":
            if prev != "call":
                raise Drop("turn_order")
            if not isinstance(m["content"], dict):
                raise Drop("result_not_object")
            seen.append(visible_result(m["content"], count))
            after_result = True
        else:
            raise Drop("role")
        prev = "call" if is_call else ("text" if role == "assistant" else role)
    if ncalls > MAX_CALLS:
        raise Drop("too_many_calls")
    if record_tokens(rec, count) > MAX_ITEM_TOKENS:
        raise Drop("over_2048_tokens")
    return rec


def assign_system(rec: dict) -> dict:
    """RFC 2.2: 60% default / 40% paraphrase; chat items have no system turn in 50% of cases. Deterministic by id."""
    if rec["kind"] == "chat" and unit("sys-present", rec["id"]) < 0.5:
        rec["system"] = None
    elif unit("sys-default", rec["id"]) < 0.6:
        rec["system"] = DEFAULT_SYSTEM
    else:
        rec["system"] = SYSTEM_PARAPHRASES[stable_hash("sys-para", rec["id"]) % len(SYSTEM_PARAPHRASES)]
    return rec


def make_record(rid: str, kind: str, behaviour: str, tools: list, messages: list, source: str, generator: str | None = None, **meta) -> dict:
    pin = PINS.get(source)
    prov = {"source": pin["repo"] if pin else source, "revision": pin["revision"] if pin else None,
            "licence": pin["licence"] if pin else "lab-generated", "generator": generator or (pin["generator"] if pin else source), "mt_nllb": False}
    if kind == "tool":                  # RFC-0005 3.5: tool order shuffled per item by seeded hash (the renderer keeps record order)
        tools = sorted(tools, key=lambda t: stable_hash("tool-order", rid, t["name"]))
    return assign_system({"id": rid, "kind": kind, "lang": "en", "behaviour": behaviour, "split": "train", "system": None,
                          "tools": tools, "messages": messages, "provenance": prov, "meta": meta})


# ---------------------------------------------------------------- tool identity (RFC 3.5)
def _words(text: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).lower())


def tool_keys(spec: dict) -> tuple[str, str, set[str]]:
    name = spec["name"].lower().replace("_", "").replace("-", "")
    p = spec["parameters"]
    sig = dumps([sorted((k, v.get("type", "")) for k, v in p.get("properties", {}).items()), sorted(p.get("required", []))])
    w = _words(spec.get("description", ""))
    grams = {" ".join(w[i:i + 8]) for i in range(len(w) - 7)} or ({" ".join(w)} if w else set())
    return name, sig, grams


class ToolIndex:
    """Set of held-out tools. A candidate is the same tool if the name or signature matches, or >=50% of its description 8-grams are known."""

    def __init__(self, tools: Iterable[dict] = ()):
        self.names: set[str] = set()
        self.sigs: set[str] = set()
        self.grams: set[str] = set()
        for t in tools:
            self.add(t)

    def add(self, spec: dict) -> None:
        n, s, g = tool_keys(spec)
        self.names.add(n)
        self.sigs.add(s)
        self.grams |= g

    def matches(self, spec: dict) -> bool:
        n, s, g = tool_keys(spec)
        return n in self.names or s in self.sigs or (bool(g) and len(g & self.grams) / len(g) >= 0.5)


# ---------------------------------------------------------------- dedup (RFC 4.4: 13-gram MinHash at 0.8)
class Deduper:
    def __init__(self, threshold: float = 0.8, ngram: int = 13, num_perm: int = 64):
        self.ngram, self.num_perm = ngram, num_perm
        self.exact: set[int] = set()
        try:
            from datasketch import MinHash, MinHashLSH
            self._mh = MinHash
            self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
            self.method = f"minhash-{ngram}gram-{threshold}"
        except ImportError:
            self.lsh, self.method = None, "exact-only (datasketch missing)"
        self.n = 0

    def add(self, text: str) -> bool:
        """True if the text is new (and remembers it)."""
        w = _words(text)
        key = stable_hash(" ".join(w))
        if key in self.exact:
            return False
        self.exact.add(key)
        if self.lsh is None or len(w) <= self.ngram:
            return True
        m = self._mh(num_perm=self.num_perm)
        m.update_batch([" ".join(w[i:i + self.ngram]).encode("utf-8") for i in range(len(w) - self.ngram + 1)])
        if self.lsh.query(m):
            return False
        self.n += 1
        self.lsh.insert(str(self.n), m)
        return True

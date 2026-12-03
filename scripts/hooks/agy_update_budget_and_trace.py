#!/usr/bin/env python3
"""Stop hook for Google Antigravity: aggregate token telemetry from transcript.jsonl into state/telemetry.json."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HOOKS_DIR = Path(__file__).resolve().parent
if str(HOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(HOOKS_DIR))

import agy_common  # noqa: E402
import update_budget_and_trace  # noqa: E402


def sum_antigravity_usage(transcript: Path) -> dict:
    tot: dict = {}
    if not transcript or not transcript.exists():
        return tot
    with transcript.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            if not any(k in rec for k in ("input_tokens", "output_tokens", "cache_read_tokens")):
                continue
            model = rec.get("model") or "unknown"
            m = tot.setdefault(model, {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0})
            m["input"] += int(rec.get("input_tokens") or 0)
            m["output"] += int(rec.get("output_tokens") or 0)
            m["cache_read"] += int(rec.get("cache_read_tokens") or 0)
    return tot


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        print("{}")
        return
    root = agy_common.ROOT
    tpath = payload.get("transcriptPath") or ""
    usage = sum_antigravity_usage(Path(tpath)) if tpath else {}
    pricing = {}
    pp = root / "state/pricing.json"
    if pp.exists():
        try:
            pricing = json.loads(pp.read_text(encoding="utf-8"))
        except Exception:
            pricing = {}
    out = root / "state/telemetry.json"
    try:
        tel = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    except Exception:
        tel = {}
    cid = payload.get("conversationId") or "unknown"
    role = agy_common.resolve_role(payload) or "main"
    tel.setdefault("entries", {})[f"agy:{cid}"] = {
        "event": payload.get("hookEventName") or "Stop",
        "agent": role,
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "usage": usage,
        "usd_estimate": update_budget_and_trace.usd(usage, pricing),
    }
    ents = tel["entries"].values()
    tel["totals"] = {
        "tokens": sum(sum(m.values()) for e in ents for m in e["usage"].values()),
        "usd_estimate": (round(sum(e["usd_estimate"] for e in ents), 4)
                         if all(e["usd_estimate"] is not None for e in ents) else None),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tel, indent=2), encoding="utf-8")
    print("{}")


if __name__ == "__main__":
    main()

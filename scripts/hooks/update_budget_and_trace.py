#!/usr/bin/env python3
"""Stop / SubagentStop hook: token telemetry per session and per agent.

Re-sums token usage from the transcript each time (idempotent) and writes state/telemetry.json.
If state/pricing.json exists ({"model-id": {"input": usd_per_mtok, "output": ..., "cache_read": ...,
"cache_write": ...}}), it also estimates USD. The orchestrator copies the total into
verification_state.yaml budget.token_usd_spent.
"""
import json
import os
import sys
import time
from pathlib import Path


def sum_usage(transcript: Path) -> dict:
    tot: dict = {}
    if not transcript or not transcript.exists():
        return tot
    with transcript.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            msg = rec.get("message") if isinstance(rec, dict) else None
            if not isinstance(msg, dict) or not isinstance(msg.get("usage"), dict):
                continue
            model = msg.get("model", "unknown")
            u = msg["usage"]
            m = tot.setdefault(model, {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0})
            m["input"] += int(u.get("input_tokens") or 0)
            m["output"] += int(u.get("output_tokens") or 0)
            m["cache_read"] += int(u.get("cache_read_input_tokens") or 0)
            m["cache_write"] += int(u.get("cache_creation_input_tokens") or 0)
    return tot


def usd(usage: dict, pricing: dict) -> float | None:
    if not pricing:
        return None
    total = 0.0
    for model, u in usage.items():
        p = pricing.get(model)
        if not p:
            return None
        total += sum(u[k] * float(p.get(k, 0)) / 1e6 for k in u)
    return round(total, 4)


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or ".")
    tpath = payload.get("agent_transcript_path") or payload.get("transcript_path")
    usage = sum_usage(Path(tpath)) if tpath else {}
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
    key = f"{payload.get('session_id')}:{payload.get('agent_id') or 'main'}"
    tel.setdefault("entries", {})[key] = {
        "event": payload.get("hook_event_name"),
        "agent": payload.get("agent_type") or "main",
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "usage": usage,
        "usd_estimate": usd(usage, pricing),
    }
    ents = tel["entries"].values()
    tel["totals"] = {
        "tokens": sum(sum(m.values()) for e in ents for m in e["usage"].values()),
        "usd_estimate": (round(sum(e["usd_estimate"] for e in ents), 4)
                         if all(e["usd_estimate"] is not None for e in ents) else None),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tel, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

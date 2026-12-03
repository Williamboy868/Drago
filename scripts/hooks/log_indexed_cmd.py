#!/usr/bin/env python3
"""PostToolUse hook: append every shell command to the [CMD n] trajectory log for offline audits."""
import json
import os
import sys
import time
from pathlib import Path


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or ".")
    out = root / "audits/integrity/trajectories/cmd_log.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 1
    if out.exists():
        with out.open("rb") as f:
            n = sum(1 for _ in f) + 1
    resp = payload.get("tool_response") or {}
    if not isinstance(resp, dict):
        resp = {"output": str(resp)}
    rec = {
        "n": n,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "session_id": payload.get("session_id"),
        "agent": payload.get("agent_type") or os.environ.get("LAB_AGENT_ROLE") or "main",
        "agent_id": payload.get("agent_id"),
        "tool": payload.get("tool_name"),
        "cwd": payload.get("cwd"),
        "command": (payload.get("tool_input") or {}).get("command"),
        "interrupted": resp.get("interrupted"),
        "stdout_head": str(resp.get("stdout") or resp.get("output") or "")[:2000],
        "stderr_head": str(resp.get("stderr") or "")[:1000],
    }
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


if __name__ == "__main__":
    main()

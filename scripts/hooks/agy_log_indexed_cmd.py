#!/usr/bin/env python3
"""PostToolUse hook for Google Antigravity: append every run_command step to [CMD n] trajectory log."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HOOKS_DIR = Path(__file__).resolve().parent
if str(HOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(HOOKS_DIR))

import agy_common  # noqa: E402


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        print("{}")
        return
    tool_name, args = agy_common.get_tool_call(payload)
    if tool_name != "run_command":
        print("{}")
        return
    out = agy_common.ROOT / "audits/integrity/trajectories/cmd_log.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 1
    if out.exists():
        with out.open("rb") as f:
            n = sum(1 for _ in f) + 1
    role = agy_common.resolve_role(payload) or "main"
    rec = {
        "n": n,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "session_id": payload.get("conversationId"),
        "agent": role,
        "step_idx": payload.get("stepIdx"),
        "tool": tool_name,
        "cwd": payload.get("cwd"),
        "command": args.get("CommandLine") or args.get("command"),
        "error": payload.get("error"),
    }
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print("{}")


if __name__ == "__main__":
    main()

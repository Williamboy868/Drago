#!/usr/bin/env python3
"""Deterministic PreToolUse split-privilege gate for the Drago research lab (Google Antigravity).

Translates Antigravity's PreToolUse stdin payload (`toolCall: {name, args}`, `cwd`, `transcriptPath`)
into the normalized contract consumed by `policy_gate.decide()`, then emits Antigravity's JSON
output (`{"decision": "allow"|"deny"|"ask", "reason": "..."}`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HOOKS_DIR = Path(__file__).resolve().parent
if str(HOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(HOOKS_DIR))

import agy_common  # noqa: E402
import policy_gate  # noqa: E402

TOOL_MAP = {
    "write_file": "Write",
    "write_to_file": "Write",
    "edit_file": "Edit",
    "replace_file_content": "Edit",
    "multi_replace_file_content": "MultiEdit",
    "read_file": "Read",
    "view_file": "Read",
    "grep_search": "Grep",
    "find_by_name": "Glob",
    "run_command": "Bash",
}


def to_normalized(payload: dict) -> dict:
    """Convert an Antigravity PreToolUse payload to the shared policy_gate payload shape."""
    tool_name, args = agy_common.get_tool_call(payload)
    norm_tool = TOOL_MAP.get(tool_name, tool_name)
    norm_input: dict = {}
    if norm_tool in ("Write", "Edit", "MultiEdit", "Read"):
        norm_input["file_path"] = (
            args.get("Path")
            or args.get("TargetFile")
            or args.get("path")
            or args.get("file_path")
            or ""
        )
    elif norm_tool in ("Grep", "Glob"):
        norm_input["path"] = args.get("SearchPath") or args.get("path") or ""
    elif norm_tool == "Bash":
        norm_input["command"] = args.get("CommandLine") or args.get("command") or ""

    role = agy_common.resolve_role(payload)
    norm = {
        "tool_name": norm_tool,
        "tool_input": norm_input,
        "cwd": payload.get("cwd") or str(agy_common.ROOT),
        "session_id": payload.get("conversationId"),
    }
    if role and role not in policy_gate.MAIN_ROLES:
        norm["agent_type"] = role
    return norm


def decide_antigravity(payload: dict) -> tuple[str | None, str, dict]:
    norm = to_normalized(payload)
    decision, reason = policy_gate.decide(norm)
    return decision, reason, norm


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        print("{}")
        return
    decision, reason, norm = decide_antigravity(payload)
    if decision:
        policy_gate.log_denial(norm, decision, reason)
        print(json.dumps({
            "decision": decision,
            "reason": f"[lab policy] {reason}",
        }))
    else:
        print("{}")


if __name__ == "__main__":
    main()

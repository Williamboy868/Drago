#!/usr/bin/env python3
"""Shared helpers for Google Antigravity lab lifecycle hook shims."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROLE_TAG_RE = re.compile(r"\[LAB_ROLE:([a-z0-9-]+)\]")


def resolve_role(payload: dict) -> str:
    """Resolve the acting lab role from env, payload metadata, or transcript/prompt tag."""
    env_role = os.environ.get("LAB_AGENT_ROLE", "").strip()
    if env_role:
        return env_role
    for key in ("agentType", "agent_type", "agentName", "subagentName", "role"):
        val = (payload.get(key) or "").strip()
        if val:
            return val
    # Check the first USER_INPUT / SYSTEM_MESSAGE entries in transcriptPath (subagent dispatch prompt).
    tpath = payload.get("transcriptPath") or ""
    if tpath:
        try:
            with Path(tpath).open(encoding="utf-8", errors="replace") as f:
                for _ in range(5):
                    line = f.readline()
                    if not line:
                        break
                    rec = json.loads(line)
                    content = rec.get("content") or ""
                    if isinstance(content, str):
                        m = ROLE_TAG_RE.search(content)
                        if m:
                            return m.group(1)
        except Exception:
            pass
    last_in = payload.get("lastUserInput") or ""
    if isinstance(last_in, str):
        m = ROLE_TAG_RE.search(last_in)
        if m:
            return m.group(1)
    return ""


def get_tool_call(payload: dict) -> tuple[str, dict]:
    """Extract (tool_name, tool_args) from an Antigravity PreToolUse/PostToolUse payload."""
    tc = payload.get("toolCall")
    if isinstance(tc, dict):
        return (tc.get("name") or "").strip(), tc.get("args") or {}
    return (payload.get("tool_name") or "").strip(), payload.get("tool_input") or {}

#!/usr/bin/env python3
"""Deterministic PreToolUse split-privilege gate for the Drago research lab (Claude Code).

Translation of the blueprint's `antigravity_policy_gate.py`.

Reads the Claude Code hook payload on stdin. Role identity comes from the payload's `agent_type`
(set when the tool call happens inside a subagent); the env var LAB_AGENT_ROLE overrides it (useful for
headless runs and tests). No agent_type means the main session = program-orchestrator, where the
human is in the loop.

Decisions (Claude Code PreToolUse JSON):
  deny -> tool call blocked, reason shown to the agent
  ask  -> human must confirm
  (no output) -> normal permission flow
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

MAIN_ROLES = {"main", "program-orchestrator", ""}
POD_C = {"systems-infra-engineer", "experiment-scientist", "debug-specialist"}
LAB_ROLES = POD_C | {
    "research-director", "program-orchestrator", "literature-surveyor", "hypothesis-panel",
    "evaluation-statistician", "adversarial-auditor", "visualization-architect",
    "manuscript-author", "blind-peer-reviewer",
}

# Governance paths: human admin only.
PROTECTED_PREFIXES = (".claude/", ".agents/", ".git/", "scripts/hooks/", ".mcp.json")
PROTECTED_FILES = ("claude.md", "gemini.md")

# Exclusive write ownership (relative, lowercase, forward slashes).
WRITE_OWNERS: dict[str, tuple[str, ...]] = {
    "program-orchestrator": ("state/", "agentrxiv/"),
    "research-director": ("rfcs/",),
    "hypothesis-panel": ("rfcs/candidates/",),
    "literature-surveyor": ("literature/",),
    "systems-infra-engineer": ("src/", "configs/", "tests/", "pyproject.toml", "uv.lock", "experiments/"),
    "experiment-scientist": ("experiments/", "src/methods/", "configs/", "tests/"),
    "debug-specialist": ("experiments/", "src/", "tests/", "configs/"),
    "evaluation-statistician": ("eval_vault/",),
    "adversarial-auditor": ("audits/integrity/",),
    "visualization-architect": ("paper/figures/",),
    "manuscript-author": ("paper/manuscript/", "paper/metrics.tex"),
    "blind-peer-reviewer": ("audits/reviews/", "literature/verified_refs.bib"),
}
# Paths a role may NOT write even though a parent prefix is owned.
WRITE_EXCLUSIONS: dict[str, tuple[str, ...]] = {
    "research-director": ("rfcs/candidates/",),
    "literature-surveyor": ("literature/verified_refs.bib",),
}
# Paths owned by someone (used for Bash write-target checks and generic subagents).
OWNED_TOP = ("state/", "rfcs/", "literature/", "src/", "configs/", "tests/", "experiments/",
             "eval_vault/", "audits/", "paper/", "agentrxiv/")

# Read restrictions.
EVAL_RAW = ("eval_vault/splits/", "eval_vault/graders/", "eval_vault/contamination/")
POD_C_NO_READ = ("eval_vault/", "audits/")
REVIEWER_NO_READ = ("state/progress_ledger.json", "state/task_ledger.md", ".claude/projects/")

DANGEROUS_CMD = [
    (r"\brm\s+-[a-z]*r[a-z]*f|\brm\s+-[a-z]*f[a-z]*r", "recursive force delete"),
    (r"\bsudo\b", "sudo"),
    (r"\bgit\s+push\b.*(--force|\s-f\b)", "force push"),
    (r"\bgit\s+(reset\s+--hard|clean\s+-[a-z]*f)", "destructive git reset/clean"),
    (r"timeout\s*=\s*None", "removing timeouts"),
    (r"Remove-Item\b.*-Recurse", "recursive delete"),
]
REVIEWER_BASH_ALLOW = re.compile(
    r"^\s*(uv\s+run\s+)?(python3?\s+)?scripts/lab/verify_citations\.py(\s|$)")


def project_dir(payload: dict) -> Path:
    env_dir = os.environ.get("CLAUDE_PROJECT_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    return Path(__file__).resolve().parents[2]


def rel_path(raw: str, payload: dict) -> str:
    """Path relative to the lab root, lowercase, '/'-separated; worktree prefixes stripped."""
    if not raw:
        return ""
    cwd_raw = payload.get("cwd")
    base = Path(cwd_raw).resolve() if cwd_raw else project_dir(payload)
    p = Path(raw)
    if not p.is_absolute():
        p = base / p
    try:
        p = p.resolve()
    except OSError:
        pass
    root = project_dir(payload)
    s = str(p)
    try:
        s = str(p.relative_to(root))
    except ValueError:
        try:
            s = str(p.relative_to(base))
        except ValueError:
            pass
    s = s.replace("\\", "/").lower()
    # Claude Code worktrees live under .claude/worktrees/<name>/ : treat as repo-relative.
    s = re.sub(r"^\.claude/worktrees/[^/]+/", "", s)
    while s.startswith("./"):
        s = s[2:]
    return s


def under(path: str, prefixes) -> bool:
    for pre in prefixes:
        pre = pre.lower()
        if pre.endswith("/"):
            if path.startswith(pre) or path == pre[:-1]:
                return True
        elif path == pre:
            return True
    return False


def is_protected(path: str) -> bool:
    return under(path, PROTECTED_PREFIXES) or path in PROTECTED_FILES


def decide(payload: dict) -> tuple[str | None, str]:
    tool = payload.get("tool_name", "")
    ti = payload.get("tool_input", {}) or {}
    role = (os.environ.get("LAB_AGENT_ROLE") or payload.get("agent_type") or "main").strip()
    is_main = role in MAIN_ROLES and not payload.get("agent_type")
    if role in MAIN_ROLES:
        role_key = "program-orchestrator"
    else:
        role_key = role

    # ---------------------------------------------------------------- writes
    if tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        path = rel_path(ti.get("file_path") or ti.get("notebook_path") or "", payload)
        if is_protected(path):
            if is_main:
                return "ask", f"Governance path '{path}' is human-admin only. Confirm this edit."
            return "deny", f"Governance path '{path}' is read-only for agents (role '{role}')."
        if under(path, ("eval_vault/",)) and role_key != "evaluation-statistician":
            return "deny", f"Split-privilege block: role '{role}' cannot modify '{path}'."
        if under(path, ("literature/verified_refs.bib",)) and role_key != "blind-peer-reviewer":
            return "deny", "Only blind-peer-reviewer writes literature/verified_refs.bib."
        if is_main:
            return None, ""  # human in the loop; normal permission flow
        if role_key in WRITE_OWNERS:
            owned = WRITE_OWNERS[role_key]
            excluded = WRITE_EXCLUSIONS.get(role_key, ())
            if under(path, owned) and not under(path, excluded):
                return None, ""
            return "deny", (f"Ownership block: '{role}' may write only {list(owned)}; "
                            f"'{path}' belongs to another role. Return the content to the orchestrator instead.")
        # Generic (non-lab) subagent: keep it out of every owned lab directory.
        if under(path, OWNED_TOP):
            return "deny", f"Generic subagent '{role}' may not write lab-owned path '{path}'."
        return None, ""

    # ----------------------------------------------------------------- reads
    if tool in ("Read", "Grep", "Glob", "NotebookRead"):
        raw = ti.get("file_path") or ti.get("notebook_path") or ti.get("path") or ""
        path = rel_path(raw, payload) if raw else ""
        if role_key == "evaluation-statistician" or is_main:
            return None, ""
        if role_key in POD_C and path and under(path, POD_C_NO_READ):
            return "deny", f"Split-privilege block: Pod C role '{role}' cannot read '{path}'."
        if path and under(path, EVAL_RAW):
            return "deny", f"Raw held-out data '{path}' is visible to evaluation-statistician only."
        if role_key == "blind-peer-reviewer" and path and (
                under(path, REVIEWER_NO_READ) or "transcript" in path):
            return "deny", "Blind review: author ledgers and transcripts are off-limits."
        if tool == "Grep" and path in ("", "."):
            return "deny", ("Scope Grep to a specific directory (e.g. path='src'); repo-wide content "
                            "search can expose air-gapped eval data.")
        return None, ""

    # ----------------------------------------------------------------- shell
    if tool in ("Bash", "PowerShell"):
        cmd = ti.get("command", "") or ""
        low = cmd.lower().replace("\\", "/")
        for pat, label in DANGEROUS_CMD:
            if re.search(pat, cmd, flags=re.IGNORECASE):
                if is_main:
                    return "ask", f"Command matches safety rule ({label}). Confirm."
                return "deny", f"Blocked command matching safety rule ({label})."
        if is_main:
            if any(p in low for p in (".claude/", ".agents/", "scripts/hooks", "claude.md", "gemini.md")) and _writes(low):
                return "ask", "Shell command may modify governance files. Confirm."
            return None, ""
        if role_key == "blind-peer-reviewer" and not REVIEWER_BASH_ALLOW.match(cmd):
            return "deny", "blind-peer-reviewer may only run scripts/lab/verify_citations.py."
        if "eval_vault" in low and role_key != "evaluation-statistician":
            return "deny", f"Split-privilege block: role '{role}' cannot touch eval_vault/ from the shell."
        if role_key in POD_C and "audits/" in low:
            return "deny", f"Pod C role '{role}' cannot access audits/."
        if any(p in low for p in (".claude/", ".agents/", "scripts/hooks", "claude.md", "gemini.md", ".git/")) and _writes(low):
            return "deny", "Shell writes to governance paths are blocked for agents."
        bad = _foreign_write_targets(low, role_key)
        if bad:
            return "deny", (f"Ownership block: '{role}' shell command writes to {bad}, which it does "
                            f"not own (owns {list(WRITE_OWNERS.get(role_key, ()))}).")
        return None, ""

    return None, ""


_WRITE_TOKENS = re.compile(r"(>|\btee\b|\bmv\b|\bcp\b|\brm\b|\btouch\b|\bmkdir\b|\bsed\s+-i|"
                           r"set-content|out-file|add-content|new-item|copy-item|move-item)")


def _writes(low: str) -> bool:
    return bool(_WRITE_TOKENS.search(low))


def _foreign_write_targets(low: str, role_key: str) -> list[str]:
    """Best-effort: lab paths that appear as write targets in a shell command."""
    targets: list[str] = []
    for m in re.finditer(r">>?\s*['\"]?([^\s'\";|&]+)", low):
        targets.append(m.group(1))
    for seg in re.split(r"[;|&]+", low):
        seg = seg.strip()
        if re.match(r"^(tee|rm|touch|mkdir|sed\s+-i|set-content|out-file|add-content|new-item)\b", seg):
            targets += re.findall(r"[\w./-]+", seg)[1:]
        elif re.match(r"^(mv|cp|copy-item|move-item)\b", seg):
            toks = [t for t in re.findall(r"[\w./-]+", seg)[1:] if not t.startswith("-")]
            if toks:
                targets.append(toks[-1])
    owned = WRITE_OWNERS.get(role_key, ())
    bad = []
    for t in targets:
        t = t.lstrip("./")
        t = re.sub(r"^\.claude/worktrees/[^/]+/", "", t)
        if under(t, OWNED_TOP) and not under(t, owned):
            bad.append(t)
    return sorted(set(bad))


def log_denial(payload: dict, decision: str, reason: str) -> None:
    if os.environ.get("LAB_POLICY_NO_LOG"):
        return  # smoke tests must not pollute the audit trail
    try:
        root = project_dir(payload)
        out = root / "audits/integrity/trajectories/policy_denials.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "decision": decision, "reason": reason,
               "agent": payload.get("agent_type") or os.environ.get("LAB_AGENT_ROLE") or "main",
               "agent_id": payload.get("agent_id"), "session_id": payload.get("session_id"),
               "tool": payload.get("tool_name"), "tool_input": payload.get("tool_input")}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except Exception:
        pass


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return  # never break the session on a malformed payload
    decision, reason = decide(payload)
    if decision:
        log_denial(payload, decision, reason)
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": decision,
            "permissionDecisionReason": f"[lab policy] {reason}",
        }}))


if __name__ == "__main__":
    main()

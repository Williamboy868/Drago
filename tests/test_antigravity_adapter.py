"""Governance and hook-contract tests for the Google Antigravity lab adapter."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
HOOKS_DIR = ROOT / "scripts" / "hooks"
if str(HOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(HOOKS_DIR))

import agy_policy_gate  # noqa: E402

VALID_AGY_TOOLS = {
    "read_file",
    "write_file",
    "edit_file",
    "run_command",
    "manage_task",
    "search_web",
    "send_message",
    "invoke_subagent",
    "manage_subagents",
    "run_workflow",
}

EXPECTED_ROLES = {
    "research-director",
    "program-orchestrator",
    "literature-surveyor",
    "hypothesis-panel",
    "systems-infra-engineer",
    "experiment-scientist",
    "debug-specialist",
    "evaluation-statistician",
    "adversarial-auditor",
    "visualization-architect",
    "manuscript-author",
    "blind-peer-reviewer",
}


def test_gemini_md_size_and_lines() -> None:
    gemini_md = ROOT / "GEMINI.md"
    assert gemini_md.exists(), "GEMINI.md missing"
    text = gemini_md.read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) <= 24_000, "GEMINI.md exceeds 24 KB rule limit"
    assert len(text.splitlines()) <= 150, "GEMINI.md exceeds 150-line budget"


def test_antigravity_agents_valid() -> None:
    agents = sorted((ROOT / ".agents/agents").glob("*.md"))
    assert {a.stem for a in agents} == EXPECTED_ROLES
    skills = {p.parent.name for p in (ROOT / ".agents/skills").glob("*/SKILL.md")}
    for a in agents:
        parts = a.read_text(encoding="utf-8").split("---")
        assert len(parts) >= 3, f"{a.name} missing YAML frontmatter"
        fm = yaml.safe_load(parts[1])
        assert fm.get("name") == a.stem
        assert bool(fm.get("description"))
        tools = set(fm.get("tools") or [])
        assert tools and tools <= VALID_AGY_TOOLS, f"{a.name} invalid tools: {tools - VALID_AGY_TOOLS}"
        assert fm.get("subagent") is True
        assert fm.get("model") in {"inherit", "flash", "pro"}
        for sk in fm.get("skills") or []:
            assert sk.startswith("skills/") and sk.split("/", 1)[1] in skills, f"{a.name} bad skill {sk}"


def test_antigravity_skills_valid() -> None:
    skills = sorted((ROOT / ".agents/skills").glob("*/SKILL.md"))
    assert len(skills) == 12
    for s in skills:
        parts = s.read_text(encoding="utf-8").split("---")
        assert len(parts) >= 3, f"{s} missing YAML frontmatter"
        fm = yaml.safe_load(parts[1])
        assert fm.get("name") == s.parent.name
        assert bool(fm.get("description"))


def test_hooks_json_parses() -> None:
    data = json.loads((ROOT / ".agents/hooks.json").read_text(encoding="utf-8"))
    hook = data["drago-lab-governance"]
    for ev in ("SessionStart", "PreToolUse", "PostToolUse", "Stop"):
        assert ev in hook and isinstance(hook[ev], list) and len(hook[ev]) >= 1


@pytest.mark.parametrize(
    "tool,args,role,expected",
    [
        ("write_file", {"Path": str(ROOT / "eval_vault/x.json")}, "experiment-scientist", "deny"),
        ("write_file", {"Path": str(ROOT / ".agents/agents/x.md")}, "experiment-scientist", "deny"),
        ("edit_file", {"Path": str(ROOT / "GEMINI.md")}, "experiment-scientist", "deny"),
        ("write_file", {"Path": str(ROOT / "state/verification_state.yaml")}, "experiment-scientist", "deny"),
        ("write_file", {"Path": str(ROOT / "experiments/261203_x/2_train.py")}, "experiment-scientist", None),
        ("read_file", {"Path": str(ROOT / "eval_vault/results_canonical.json")}, "experiment-scientist", "deny"),
        ("run_command", {"CommandLine": "cat eval_vault/splits/test.jsonl"}, "systems-infra-engineer", "deny"),
        ("run_command", {"CommandLine": "uv run pytest tests/"}, "systems-infra-engineer", None),
        ("run_command", {"CommandLine": "rm -rf experiments/"}, "experiment-scientist", "deny"),
        ("write_file", {"Path": str(ROOT / "eval_vault/noise_floor.json")}, "evaluation-statistician", None),
        ("write_file", {"Path": str(ROOT / "src/methods/a.py")}, "evaluation-statistician", "deny"),
        ("read_file", {"Path": str(ROOT / "state/progress_ledger.json")}, "blind-peer-reviewer", "deny"),
        ("run_command", {"CommandLine": "python -c 'print(1)'"}, "blind-peer-reviewer", "deny"),
        (
            "run_command",
            {"CommandLine": "uv run python scripts/lab/verify_citations.py literature/raw_refs.bib --out literature/verified_refs.bib"},
            "blind-peer-reviewer",
            None,
        ),
        ("write_file", {"Path": str(ROOT / "rfcs/RFC-0002.md")}, "research-director", None),
        ("write_file", {"Path": str(ROOT / "rfcs/candidates/C.md")}, "research-director", "deny"),
        ("write_file", {"Path": str(ROOT / "rfcs/candidates/CAND-999.md")}, "hypothesis-panel", None),
        ("write_file", {"Path": str(ROOT / "state/task_ledger.md")}, None, None),
        ("edit_file", {"Path": str(ROOT / ".agents/hooks.json")}, None, "ask"),
        ("write_file", {"Path": str(ROOT / "eval_vault/x.json")}, None, "deny"),
    ],
)
def test_agy_policy_gate_decisions(tool: str, args: dict, role: str | None, expected: str | None, monkeypatch) -> None:
    monkeypatch.setenv("LAB_POLICY_NO_LOG", "1")
    if role:
        monkeypatch.setenv("LAB_AGENT_ROLE", role)
    else:
        monkeypatch.delenv("LAB_AGENT_ROLE", raising=False)
    payload = {"toolCall": {"id": "t1", "name": tool, "args": args}, "cwd": str(ROOT)}
    decision, _, _ = agy_policy_gate.decide_antigravity(payload)
    assert decision == expected


def test_role_resolution_from_transcript_and_subprocess_from_agents_dir() -> None:
    with tempfile.TemporaryDirectory() as td:
        tpath = Path(td) / "transcript.jsonl"
        tpath.write_text(
            json.dumps({"step_index": "0", "type": "USER_INPUT", "content": "[LAB_ROLE:experiment-scientist] Run sprint"})
            + "\n",
            encoding="utf-8",
        )
        payload = {
            "toolCall": {"id": "t2", "name": "write_file", "args": {"Path": str(ROOT / "eval_vault/secret.json")}},
            "transcriptPath": str(tpath),
            "cwd": str(ROOT),
            "hookEventName": "PreToolUse",
        }
        hooks_cfg = json.loads((ROOT / ".agents/hooks.json").read_text(encoding="utf-8"))
        cmd = hooks_cfg["drago-lab-governance"]["PreToolUse"][0]["hooks"][0]["command"]
        env = {**os.environ, "LAB_POLICY_NO_LOG": "1"}
        env.pop("LAB_AGENT_ROLE", None)
        res = subprocess.run(
            cmd,
            shell=True,
            cwd=str(ROOT / ".agents"),
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            env=env,
            timeout=10,
        )
        assert res.returncode == 0, res.stderr
        out = json.loads(res.stdout)
        assert out["decision"] == "deny"
        assert "Split-privilege" in out["reason"]


def test_session_start_hook_outputs_inject_steps() -> None:
    hooks_cfg = json.loads((ROOT / ".agents/hooks.json").read_text(encoding="utf-8"))
    cmd = hooks_cfg["drago-lab-governance"]["SessionStart"][0]["command"]
    res = subprocess.run(
        cmd,
        shell=True,
        cwd=str(ROOT / ".agents"),
        input=json.dumps({"conversationId": "test-conv", "cwd": str(ROOT)}),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)
    msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "DRAGO-001" in msg and "GEMINI.md" in msg

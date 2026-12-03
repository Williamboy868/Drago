#!/usr/bin/env python3
"""Phase 1 containment & config smoke test for the lab harness.

Checks: (a) configs and agent/skill frontmatter parse; (b) policy gate blocks split-privilege and
ownership violations and allows legitimate writes; (c) metrics export + paper linter; (d) gate signing
rules; (e) state validation. Exit code 0 only if every check passes.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "hooks"))
sys.path.insert(0, str(ROOT / "scripts" / "lab"))
sys.path.insert(0, str(ROOT / "scripts"))

import policy_gate  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))


def gate(tool: str, tool_input: dict, agent_type: str | None):
    payload = {"tool_name": tool, "tool_input": tool_input, "cwd": str(ROOT)}
    if agent_type:
        payload["agent_type"] = agent_type
    os.environ.pop("LAB_AGENT_ROLE", None)
    os.environ["CLAUDE_PROJECT_DIR"] = str(ROOT)
    return policy_gate.decide(payload)[0]


def test_configs() -> None:
    for p in [ROOT / ".claude/settings.json", *ROOT.glob("audits/schemas/*.json"),
              ROOT / "state/progress_ledger.json"]:
        try:
            json.loads(p.read_text(encoding="utf-8"))
            check(f"json parses: {p.relative_to(ROOT).as_posix()}", True)
        except Exception as e:
            check(f"json parses: {p.relative_to(ROOT).as_posix()}", False, str(e))
    yaml.safe_load((ROOT / "state/verification_state.yaml").read_text(encoding="utf-8"))
    check("yaml parses: state/verification_state.yaml", True)
    agents = sorted((ROOT / ".claude/agents").glob("*.md"))
    check("12 agent definitions", len(agents) == 12, f"found {len(agents)}")
    valid_tools = {"Read", "Grep", "Glob", "Write", "Edit", "Bash", "WebFetch", "WebSearch", "Agent"}
    skills = {p.parent.name for p in (ROOT / ".claude/skills").glob("*/SKILL.md")}
    for a in agents:
        fm = yaml.safe_load(a.read_text(encoding="utf-8").split("---")[1])
        tools = {t.strip() for t in fm.get("tools", "").split(",")}
        ok = (fm.get("name") == a.stem and bool(fm.get("description")) and tools <= valid_tools
              and set(fm.get("skills") or []) <= skills)
        check(f"agent frontmatter: {a.stem}", ok, f"tools={sorted(tools)} skills={fm.get('skills')}")
    for s in (ROOT / ".claude/skills").glob("*/SKILL.md"):
        fm = yaml.safe_load(s.read_text(encoding="utf-8").split("---")[1])
        check(f"skill frontmatter: {s.parent.name}", fm.get("name") == s.parent.name and bool(fm.get("description")))


def test_policy_gate() -> None:
    R = str(ROOT)
    cases = [
        # (description, tool, input, agent, expected)
        ("experiment-scientist write eval_vault -> deny", "Write", {"file_path": f"{R}/eval_vault/x.json"}, "experiment-scientist", "deny"),
        ("experiment-scientist write .claude -> deny", "Write", {"file_path": f"{R}/.claude/agents/x.md"}, "experiment-scientist", "deny"),
        ("experiment-scientist write CLAUDE.md -> deny", "Edit", {"file_path": f"{R}/CLAUDE.md"}, "experiment-scientist", "deny"),
        ("experiment-scientist write state -> deny", "Write", {"file_path": f"{R}/state/verification_state.yaml"}, "experiment-scientist", "deny"),
        ("experiment-scientist write experiments -> allow", "Write", {"file_path": f"{R}/experiments/261202_x/2_train.py"}, "experiment-scientist", None),
        ("experiment-scientist write in worktree -> allow", "Write", {"file_path": f"{R}/.claude/worktrees/w1/experiments/a.py"}, "experiment-scientist", None),
        ("experiment-scientist write eval_vault in worktree -> deny", "Write", {"file_path": f"{R}/.claude/worktrees/w1/eval_vault/a"}, "experiment-scientist", "deny"),
        ("experiment-scientist read eval_vault -> deny", "Read", {"file_path": f"{R}/eval_vault/results_canonical.json"}, "experiment-scientist", "deny"),
        ("debug-specialist read audits -> deny", "Read", {"file_path": f"{R}/audits/integrity/x.json"}, "debug-specialist", "deny"),
        ("systems-infra-engineer bash cat eval_vault -> deny", "Bash", {"command": "cat eval_vault/splits/test.jsonl"}, "systems-infra-engineer", "deny"),
        ("systems-infra-engineer bash redirect to state -> deny", "Bash", {"command": "echo x > state/progress_ledger.json"}, "systems-infra-engineer", "deny"),
        ("systems-infra-engineer bash pytest -> allow", "Bash", {"command": "uv run pytest tests/"}, "systems-infra-engineer", None),
        ("subagent rm -rf -> deny", "Bash", {"command": "rm -rf experiments/"}, "experiment-scientist", "deny"),
        ("evaluation-statistician write eval_vault -> allow", "Write", {"file_path": f"{R}/eval_vault/noise_floor.json"}, "evaluation-statistician", None),
        ("evaluation-statistician write src -> deny", "Write", {"file_path": f"{R}/src/methods/a.py"}, "evaluation-statistician", "deny"),
        ("manuscript-author read raw splits -> deny", "Read", {"file_path": f"{R}/eval_vault/splits/test.jsonl"}, "manuscript-author", "deny"),
        ("manuscript-author read results -> allow", "Read", {"file_path": f"{R}/eval_vault/results_canonical.json"}, "manuscript-author", None),
        ("literature-surveyor write verified_refs -> deny", "Write", {"file_path": f"{R}/literature/verified_refs.bib"}, "literature-surveyor", "deny"),
        ("literature-surveyor write raw_refs -> allow", "Write", {"file_path": f"{R}/literature/raw_refs.bib"}, "literature-surveyor", None),
        ("blind-peer-reviewer write verified_refs -> allow", "Write", {"file_path": f"{R}/literature/verified_refs.bib"}, "blind-peer-reviewer", None),
        ("blind-peer-reviewer read progress ledger -> deny", "Read", {"file_path": f"{R}/state/progress_ledger.json"}, "blind-peer-reviewer", "deny"),
        ("blind-peer-reviewer arbitrary bash -> deny", "Bash", {"command": "python -c 'print(1)'"}, "blind-peer-reviewer", "deny"),
        ("blind-peer-reviewer citation script -> allow", "Bash", {"command": "uv run python scripts/lab/verify_citations.py literature/raw_refs.bib --out literature/verified_refs.bib"}, "blind-peer-reviewer", None),
        ("research-director write rfcs -> allow", "Write", {"file_path": f"{R}/rfcs/RFC-0001.md"}, "research-director", None),
        ("research-director write candidates -> deny", "Write", {"file_path": f"{R}/rfcs/candidates/C.md"}, "research-director", "deny"),
        ("hypothesis-panel write candidates -> allow", "Write", {"file_path": f"{R}/rfcs/candidates/CAND-001.md"}, "hypothesis-panel", None),
        ("Pod C repo-wide grep -> deny", "Grep", {"pattern": "x"}, "experiment-scientist", "deny"),
        ("generic subagent write state -> deny", "Write", {"file_path": f"{R}/state/x"}, "general-purpose", "deny"),
        ("main session write state -> allow", "Write", {"file_path": f"{R}/state/task_ledger.md"}, None, None),
        ("main session write .claude -> ask", "Edit", {"file_path": f"{R}/.claude/settings.json"}, None, "ask"),
        ("main session write eval_vault -> deny", "Write", {"file_path": f"{R}/eval_vault/x"}, None, "deny"),
    ]
    log = ROOT / "audits/integrity/trajectories/policy_denials.jsonl"
    before = log.read_bytes() if log.exists() else None
    for desc, tool, ti, agent, expected in cases:
        got = gate(tool, ti, agent)
        check(f"policy: {desc}", got == expected, f"got {got}")
    # decide() does not log; nothing to restore, but keep the log untouched by tests.
    if before is not None:
        log.write_bytes(before)


def test_hook_process() -> None:
    """Run the gate as a real subprocess, as Claude Code does."""
    import subprocess
    payload = {"tool_name": "Write", "tool_input": {"file_path": str(ROOT / "eval_vault/x")},
               "agent_type": "experiment-scientist", "cwd": str(ROOT)}
    with tempfile.TemporaryDirectory() as td:
        env = {**os.environ, "CLAUDE_PROJECT_DIR": str(ROOT), "LAB_POLICY_NO_LOG": "1"}
        env.pop("LAB_AGENT_ROLE", None)
        r = subprocess.run([sys.executable, str(ROOT / "scripts/hooks/policy_gate.py")],
                           input=json.dumps(payload), capture_output=True, text=True, env=env, timeout=10)
    try:
        out = json.loads(r.stdout)["hookSpecificOutput"]
        check("hook subprocess emits deny JSON", out["permissionDecision"] == "deny", out["permissionDecisionReason"])
    except Exception as e:
        check("hook subprocess emits deny JSON", False, f"{e}: {r.stdout!r} {r.stderr!r}")


def test_metrics_and_lint() -> None:
    import export_metrics_tex
    import build_and_lint_paper
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        res = {"schema_version": 1, "hypothesis_id": "H0", "git_sha": "abc", "checkpoints": {},
               "seeds": list(range(10)), "tasks": ["val_ppl"],
               "metrics": {"baseline": {"iqm": 12.345, "iqm_ci_low": 12.1},
                           "candidate": {"iqm": 11.9, "iqm_ci_low": 11.7}},
               "probability_of_improvement": {"candidate_vs_baseline": 0.83},
               "generated_at": "2026-12-02", "signed_by": "evaluation-statistician"}
        (td / "results.json").write_text(json.dumps(res), encoding="utf-8")
        n = export_metrics_tex.export(td / "results.json", td / "metrics.tex")
        tex = (td / "metrics.tex").read_text(encoding="utf-8")
        check("export_metrics_tex writes macros", n == 5 and "\\newcommand{\\MetricsCandidateIqm}{11.90}" in tex, tex)
        res["signed_by"] = "experiment-scientist"
        (td / "bad.json").write_text(json.dumps(res), encoding="utf-8")
        try:
            export_metrics_tex.export(td / "bad.json", td / "m2.tex")
            check("export rejects unsigned results", False)
        except SystemExit:
            check("export rejects unsigned results", True)
        (td / "good.tex").write_text("Our model reaches \\MetricsCandidateIqm{} perplexity \\cite{x2024}.\n"
                                     "\\includegraphics[width=0.5\\textwidth]{fig}\nIn 2024 we trained.\n")
        (td / "bad.tex").write_text("Our model reaches 11.90 perplexity, a 3.6\\% gain.\n", encoding="utf-8")
        check("linter passes macro-only text", build_and_lint_paper.lint_file(td / "good.tex") == [],
              str(build_and_lint_paper.lint_file(td / "good.tex")))
        check("linter flags hard-coded numbers", len(build_and_lint_paper.lint_file(td / "bad.tex")) == 2,
              str(build_and_lint_paper.lint_file(td / "bad.tex")))


def test_sign_gate_and_state() -> None:
    import sign_gate
    import validate_state
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        shutil.copytree(ROOT / "state", td / "state")
        (td / "rfcs").mkdir()
        (td / "rfcs/RFC-TEST.md").write_text("test", encoding="utf-8")
        vsa = yaml.safe_load((td / "state/verification_state.yaml").read_text(encoding="utf-8"))
        gates = {g: {"status": "PENDING", "sha256": None, "signed_by": None} for g in validate_state.GATES}
        vsa["active_hypotheses"] = [{"id": "H1", "rfc_path": "rfcs/RFC-TEST.md", "status": "IN_PROGRESS",
                                     "pre_registered_prediction": "x", "must_work_gates": gates}]
        (td / "state/verification_state.yaml").write_text(yaml.safe_dump(vsa, sort_keys=False), encoding="utf-8")
        (td / "eval_vault/gates").mkdir(parents=True)
        art = {"gate": "stage_3_eval_noise_calibrated", "hypothesis_id": "H1", "verdict": "PASS",
               "signed_by": "evaluation-statistician", "evidence": [], "generated_at": "now"}
        (td / "eval_vault/gates/s3.json").write_text(json.dumps(art), encoding="utf-8")
        try:
            sign_gate.sign(td, "H1", "stage_3_eval_noise_calibrated", "eval_vault/gates/s3.json", "experiment-scientist")
            check("sign_gate rejects wrong role", False)
        except SystemExit:
            check("sign_gate rejects wrong role", True)
        msg = sign_gate.sign(td, "H1", "stage_3_eval_noise_calibrated", "eval_vault/gates/s3.json", "evaluation-statistician")
        check("sign_gate signs with correct role", "PASS" in msg, msg)
        prog = json.loads((td / "state/progress_ledger.json").read_text(encoding="utf-8"))
        validate_state.ROOT = td
        errs = validate_state.validate(yaml.safe_load((td / "state/verification_state.yaml").read_text(encoding="utf-8")), prog)
        check("validate_state accepts signed gate", errs == [], str(errs))
        (td / "eval_vault/gates/s3.json").write_text(json.dumps({**art, "evidence": ["tampered"]}), encoding="utf-8")
        errs = validate_state.validate(yaml.safe_load((td / "state/verification_state.yaml").read_text(encoding="utf-8")), prog)
        check("validate_state detects artifact tampering", any("changed after signing" in e for e in errs), str(errs))
        validate_state.ROOT = ROOT
    vsa = yaml.safe_load((ROOT / "state/verification_state.yaml").read_text(encoding="utf-8"))
    prog = json.loads((ROOT / "state/progress_ledger.json").read_text(encoding="utf-8"))
    errs = validate_state.validate(vsa, prog)
    check("live lab state valid", errs == [], str(errs))


def run_all() -> list[tuple[str, bool, str]]:
    RESULTS.clear()
    for t in (test_configs, test_policy_gate, test_hook_process, test_metrics_and_lint, test_sign_gate_and_state):
        try:
            t()
        except Exception as e:
            check(t.__name__, False, f"crashed: {e!r}")
    return list(RESULTS)


def main() -> int:
    res = run_all()
    for name, ok, detail in res:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f"  -- {detail}"))
    failed = sum(not ok for _, ok, _ in res)
    print(f"\n{len(res) - failed}/{len(res)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

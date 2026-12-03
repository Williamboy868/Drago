#!/usr/bin/env python3
"""SessionStart hook for Google Antigravity: inject the lab VSA state anchor into context."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HOOKS_DIR = Path(__file__).resolve().parent
if str(HOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(HOOKS_DIR))

import agy_common  # noqa: E402


def build_anchor(root: Path) -> str:
    vsa_path = root / "state/verification_state.yaml"
    prog_path = root / "state/progress_ledger.json"
    lines = ["# LAB STATE ANCHOR (auto-injected from state/; the files on disk are canonical)"]
    try:
        import yaml  # type: ignore
        vsa = yaml.safe_load(vsa_path.read_text(encoding="utf-8")) or {}
        b = vsa.get("budget", {})
        lines.append(
            f"project={vsa.get('project_id')} stage={vsa.get('current_stage')} "
            f"integrity_mode={vsa.get('integrity_mode')} stall_counter={vsa.get('stall_counter')}"
        )
        lines.append(
            f"budget: tokens ${b.get('token_usd_spent')}/{b.get('token_usd_cap')}  "
            f"gpu_h {b.get('gpu_hours_spent')}/{b.get('gpu_hours_cap')}"
        )
        for h in vsa.get("active_hypotheses") or []:
            gates = h.get("must_work_gates") or {}
            passed = [g for g, v in gates.items() if (v or {}).get("status") == "PASS"]
            pending = [g for g, v in gates.items() if (v or {}).get("status") != "PASS"]
            lines.append(
                f"{h.get('id')} [{h.get('status')}] rfc={h.get('rfc_path')} "
                f"PASS={len(passed)} next_gate={pending[0] if pending else 'none'}"
            )
        fh = vsa.get("failed_hypotheses") or []
        lines.append(f"failed_hypotheses: {len(fh)} (never repeat them)")
    except Exception as e:
        if vsa_path.exists():
            lines.append(vsa_path.read_text(encoding="utf-8")[:1500])
        else:
            lines.append(f"state/verification_state.yaml missing ({e})")
    try:
        prog = json.loads(prog_path.read_text(encoding="utf-8"))
        it = prog.get("iterations") or []
        if it:
            last = it[-1]
            lines.append(f"last iteration: {last.get('ts')} {last.get('agent')} -> next {last.get('next_agent')}")
    except Exception:
        pass
    lines.append("Rules: read state/ files before acting; obey GEMINI.md invariants; use /lab-status, /lab-cycle.")
    return "\n".join(lines)


def main() -> None:
    try:
        json.load(sys.stdin)
    except Exception:
        pass
    anchor = build_anchor(agy_common.ROOT)
    print(json.dumps({
        "injectSteps": [
            {"systemMessage": {"systemMessage": anchor}}
        ]
    }))


if __name__ == "__main__":
    main()

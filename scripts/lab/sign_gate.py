#!/usr/bin/env python3
"""Record a MUST_WORK gate as PASS/FAIL with the SHA-256 of a Pod D-owned verdict artifact.

The artifact must be JSON with `"verdict": "PASS"|"FAIL"` and `"signed_by": <role>`, live in a
directory owned by that role, and the role must be the designated signer for that gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

SIGNERS = {
    "stage_3_eval_noise_calibrated": "evaluation-statistician",
    "stage_3_contamination_clear": "evaluation-statistician",
    "stage_4_derisk_signal": "evaluation-statistician",
    "stage_5_ablations_and_stress": "adversarial-auditor",
    "stage_6_rliable_10seed_iqm": "evaluation-statistician",
    "stage_7_hackbench_audit_clean": "adversarial-auditor",
    "stage_9_citations_100pct_live": "blind-peer-reviewer",
    "stage_9_cross_model_review": "blind-peer-reviewer",
    "stage_10_safety_release_gate": "adversarial-auditor",
}
ROLE_DIRS = {
    "evaluation-statistician": ("eval_vault/",),
    "adversarial-auditor": ("audits/integrity/",),
    "blind-peer-reviewer": ("audits/reviews/",),
}


def sign(root: Path, hyp: str, gate: str, artifact: str, role: str) -> str:
    if gate not in SIGNERS:
        raise SystemExit(f"unknown gate {gate}")
    if SIGNERS[gate] != role:
        raise SystemExit(f"gate {gate} must be signed by {SIGNERS[gate]}, not {role}")
    art_rel = artifact.replace("\\", "/").lstrip("./")
    if not any(art_rel.startswith(d) for d in ROLE_DIRS[role]):
        raise SystemExit(f"artifact {art_rel} is not in {role}'s directory {ROLE_DIRS[role]}")
    art = root / art_rel
    if not art.exists():
        raise SystemExit(f"artifact {art_rel} not found")
    data = json.loads(art.read_text(encoding="utf-8"))
    if data.get("signed_by") != role:
        raise SystemExit(f"artifact signed_by={data.get('signed_by')!r} != {role!r}")
    verdict = data.get("verdict")
    if verdict not in ("PASS", "FAIL"):
        raise SystemExit("artifact must contain verdict PASS or FAIL")
    sha = hashlib.sha256(art.read_bytes()).hexdigest()

    vpath = root / "state/verification_state.yaml"
    vsa = yaml.safe_load(vpath.read_text(encoding="utf-8"))
    for h in vsa.get("active_hypotheses") or []:
        if h.get("id") == hyp:
            gates = h.setdefault("must_work_gates", {})
            gates[gate] = {"status": verdict, "sha256": sha, "signed_by": role,
                           "artifact": art_rel, "signed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            break
    else:
        raise SystemExit(f"hypothesis {hyp} not in active_hypotheses")
    vsa.setdefault("audit_log", []).append(
        {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": "gate_signed", "hypothesis": hyp,
         "gate": gate, "verdict": verdict, "sha256": sha, "signed_by": role})
    vpath.write_text(yaml.safe_dump(vsa, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return f"{hyp}.{gate} = {verdict} (sha256 {sha[:12]}…, signed_by {role})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hypothesis", required=True)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--role", required=True)
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args()
    print(sign(Path(a.root), a.hypothesis, a.gate, a.artifact, a.role))
    return 0


if __name__ == "__main__":
    sys.exit(main())

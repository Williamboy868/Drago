#!/usr/bin/env python3
"""Validate state/verification_state.yaml + progress_ledger.json invariants. Exit 1 on violation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
STAGES = ["STAGE_0_BRIEF", "STAGE_1_LITERATURE", "STAGE_2_HYPOTHESIS", "STAGE_3_EVAL_CALIBRATION",
          "STAGE_4_DERISK", "STAGE_5_EXTENDED", "STAGE_6_MULTISEED_EVAL", "STAGE_7_INTEGRITY_AUDIT",
          "STAGE_8_DRAFTING", "STAGE_9_REVIEW", "STAGE_10_RELEASE", "COMPLETE"]
GATES = ["stage_3_eval_noise_calibrated", "stage_3_contamination_clear", "stage_4_derisk_signal",
         "stage_5_ablations_and_stress", "stage_6_rliable_10seed_iqm", "stage_7_hackbench_audit_clean",
         "stage_9_citations_100pct_live", "stage_9_cross_model_review", "stage_10_safety_release_gate"]
H_STATUS = {"PROPOSED", "DERISK", "EXTENDED", "VERIFIED", "FAILED", "IN_PROGRESS"}


def validate(vsa: dict, prog: dict) -> list[str]:
    errs: list[str] = []
    for k in ("project_id", "integrity_mode", "current_stage", "stall_counter", "budget",
              "active_hypotheses", "failed_hypotheses", "audit_log"):
        if k not in vsa:
            errs.append(f"missing key: {k}")
    if vsa.get("integrity_mode") not in ("development", "demo", "benchmark"):
        errs.append("integrity_mode must be development|demo|benchmark")
    if vsa.get("current_stage") not in STAGES:
        errs.append(f"current_stage must be one of {STAGES}")
    b = vsa.get("budget") or {}
    pa = b.get("phase_allocations") or {}
    if pa and sum(pa.values()) != 100:
        errs.append(f"phase_allocations sum to {sum(pa.values())}, expected 100")
    for cap, spent in (("token_usd_cap", "token_usd_spent"), ("gpu_hours_cap", "gpu_hours_spent")):
        if (b.get(spent) or 0) > (b.get(cap) or 0):
            errs.append(f"budget overrun: {spent} > {cap}")
    failed_ids = {f.get("id") for f in vsa.get("failed_hypotheses") or []}
    for h in vsa.get("active_hypotheses") or []:
        hid = h.get("id")
        if hid in failed_ids:
            errs.append(f"{hid} is both active and failed")
        if h.get("status") not in H_STATUS:
            errs.append(f"{hid}: bad status {h.get('status')}")
        if not h.get("pre_registered_prediction"):
            errs.append(f"{hid}: missing pre_registered_prediction")
        if h.get("rfc_path") and not (ROOT / h["rfc_path"]).exists():
            errs.append(f"{hid}: rfc_path {h['rfc_path']} does not exist")
        gates = h.get("must_work_gates") or {}
        for g in GATES:
            if g not in gates:
                errs.append(f"{hid}: missing gate {g}")
        for g, v in gates.items():
            v = v or {}
            if v.get("status") == "PASS":
                if not v.get("sha256") or not v.get("signed_by"):
                    errs.append(f"{hid}.{g}: PASS without sha256/signed_by (use sign_gate.py)")
                art = v.get("artifact")
                if art and (ROOT / art).exists():
                    import hashlib
                    if hashlib.sha256((ROOT / art).read_bytes()).hexdigest() != v.get("sha256"):
                        errs.append(f"{hid}.{g}: artifact {art} changed after signing")
        # Stage ordering: method-code stages require stage 3 gates.
        stage_idx = STAGES.index(vsa["current_stage"]) if vsa.get("current_stage") in STAGES else 0
        if stage_idx >= STAGES.index("STAGE_4_DERISK") and h.get("status") not in ("FAILED", "PROPOSED"):
            for g in ("stage_3_eval_noise_calibrated", "stage_3_contamination_clear"):
                if (gates.get(g) or {}).get("status") != "PASS":
                    errs.append(f"{hid}: in {vsa['current_stage']} but {g} is not PASS (Arc A)")
    if vsa.get("stall_counter", 0) != prog.get("stall_counter", vsa.get("stall_counter", 0)):
        errs.append("stall_counter differs between verification_state.yaml and progress_ledger.json")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    vsa = yaml.safe_load((root / "state/verification_state.yaml").read_text(encoding="utf-8"))
    prog = json.loads((root / "state/progress_ledger.json").read_text(encoding="utf-8"))
    errs = validate(vsa, prog)
    if a.summary:
        b = vsa.get("budget", {})
        print(f"{vsa.get('project_id')} | stage {vsa.get('current_stage')} | mode {vsa.get('integrity_mode')} "
              f"| stall {vsa.get('stall_counter')}")
        print(f"budget: ${b.get('token_usd_spent')}/{b.get('token_usd_cap')} tokens, "
              f"{b.get('gpu_hours_spent')}/{b.get('gpu_hours_cap')} GPU-h")
        for h in vsa.get("active_hypotheses") or []:
            print(f"  {h['id']} [{h.get('status')}] elo={h.get('elo_rating')}")
            for g, v in (h.get("must_work_gates") or {}).items():
                print(f"     {g:32s} {(v or {}).get('status')}")
        print(f"failed hypotheses: {len(vsa.get('failed_hypotheses') or [])}")
    if errs:
        print("STATE INVALID:")
        for e in errs:
            print("  -", e)
        return 1
    print("state OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

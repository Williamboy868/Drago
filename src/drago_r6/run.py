"""RFC-0006 Run 1: one Kaggle session. Builds mix_r6 on the CPU (refusing any manifest but the expected one), launches one torchrun per
arm (an arm with a result on the hub is skipped, an unfinished one resumes), stops by itself at --max-hours, applies the 2.3 dev rule and
prints the SEND block.

    python -m drago_r6.run --hub-repo REPO --mix-sha SHA --seal-sha SHA --free-gb N"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from drago_sft.assemble import TOKENIZER_PATH, load_tokenizer
from drago_sft.data.common import file_sha256
from drago_sft.hubstore import namespace_private_gb
from drago_sft.run_block import HARD_GRACE_S, check_free_storage, find_by_sha, send, storage_args
from drago_sft.train import load_config

from . import mix_r6 as M
from .dev import LID_ENV, fetch_lid_model, select_r6

MIN_ARM_SECONDS = 900


def fetch(a, cfg: dict, work: Path) -> dict:
    """The pinned inputs: mix_r6 (by manifest sha256), tokenizer, base model (by sha256), seal record, held-out VAL."""
    from huggingface_hub import HfApi, hf_hub_download

    from drago_train.hubio import HfReader, fetch_heldout_val
    token = os.environ.get("HF_TOKEN")
    mix = work / "mix"
    M.r6_hub(a.hub_repo, M.MIX_R6_PATH).pull(mix)
    if file_sha256(mix / "manifest.json") != a.mix_sha:
        raise SystemExit(f"the mixture at {M.HUB_DIR}/{M.MIX_R6_PATH}/ does not have the manifest sha256 named in the settings")
    tkp = Path(hf_hub_download(a.hub_repo, TOKENIZER_PATH, repo_type="dataset", local_dir=str(work / "tok"), token=token))
    load_tokenizer(tkp)
    base = cfg["base"]["twin138_dense"]
    path = find_by_sha(HfApi(token=token), a.hub_repo, base["prefix"], base["sha256"])
    bp = Path(hf_hub_download(a.hub_repo, path, repo_type="dataset", local_dir=str(work / "base"), token=token))
    M.r6_hub(a.hub_repo, "inputs").pull(work / "inputs", "sft_seal.json")
    fetch_heldout_val(HfReader(a.hub_repo), "s1", work / "s1" / "heldout")
    return {"mix": mix, "tokenizer": tkp, "base": bp, "seal": work / "inputs" / "sft_seal.json", "heldout": work / "s1" / "heldout"}


def run_train(a, f: dict, name: str, lr: float, seed: int, deadline: float) -> tuple[int, dict | None]:
    from huggingface_hub import hf_hub_download
    out = Path(a.out) / name
    try:
        done = json.loads(Path(hf_hub_download(a.hub_repo, f"train/sft-rfc0005-{name}/result.json", repo_type="dataset",
                                               local_dir=str(Path(a.work) / "done"), token=os.environ.get("HF_TOKEN"))).read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        if "EntryNotFound" not in type(e).__name__ and "404" not in str(e):
            raise
    else:
        if (done["mix_manifest_sha256"], done["lr"], done["seed"]) != (a.mix_sha, lr, seed):
            raise SystemExit(f"{name}: the hub holds a result of other settings; it is not overwritten")
        print(f"[r6] {name}: already complete on the hub")
        return 0, done
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(a.gpus), "-m", "drago_r6.train",
           "--run", name, "--lr", str(lr), "--seed", str(seed), "--mix", str(f["mix"]), "--mix-sha", a.mix_sha,
           "--base", str(f["base"]), "--tokenizer", str(f["tokenizer"]), "--heldout", str(f["heldout"]), "--seal", str(f["seal"]),
           "--seal-sha", a.seal_sha, "--out", str(out), "--hub-repo", a.hub_repo, "--deadline", str(deadline),
           "--bundle-sha", a.bundle_sha, *storage_args(a)]
    print("$", " ".join(cmd), flush=True)
    try:
        rc = subprocess.run(cmd, timeout=max(60.0, deadline - time.time()) + HARD_GRACE_S).returncode
    except subprocess.TimeoutExpired:
        print("HARD TIMEOUT: training process killed")
        rc = 124
    res = json.loads((out / "result.json").read_text(encoding="utf-8")) if rc == 0 and (out / "result.json").is_file() else None
    return rc, res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub-repo", required=True)
    ap.add_argument("--mix-sha", required=True)
    ap.add_argument("--seal-sha", required=True)
    ap.add_argument("--unique-note-sha", default="", help="sha256 of the dated RFC-0006 note that scopes P6 to the new targets")
    ap.add_argument("--out", default="/kaggle/working/sft")
    ap.add_argument("--work", default="/kaggle/tmp/sft")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--bundle-sha", default="")
    ap.add_argument("--free-gb", type=float, default=None, help="free private hub storage, from the human's settings page")
    ap.add_argument("--delete-resume-states", action="store_true", help="only once the human approved hub deletion")
    ap.add_argument("--no-resume-upload", action="store_true")
    a = ap.parse_args(argv)
    if a.unique_note_sha and len(a.unique_note_sha) != 64:
        raise SystemExit("--unique-note-sha is the sha256 (64 hex characters) of the dated note")
    cfg = load_config(M.CONFIG)
    block = cfg["blocks"]["r6"]
    start = a.start or time.time()
    deadline = start + min(a.max_hours or block["max_hours"], block["max_hours"]) * 3600       # the RFC limit can only be lowered
    check_free_storage(a.free_gb)
    try:
        from huggingface_hub import HfApi
        used = namespace_private_gb(HfApi(token=os.environ.get("HF_TOKEN")), a.hub_repo.split("/")[0])
        print(f"[storage] private repos of the namespace hold {used:.2f} GB at their head (cross-check of the {a.free_gb} GB free figure)")
    except Exception as e:  # noqa: BLE001  (a cross-check only)
        print(f"[storage] cross-check unavailable: {type(e).__name__}: {str(e)[:200]}")
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    print(f"[r6] P6 scope note sha256: {a.unique_note_sha or '(none: the RFC as written)'}", flush=True)
    os.environ[LID_ENV] = fetch_lid_model()                       # before any GPU time is spent
    M.build_and_publish(a.hub_repo, a.mix_sha, work / "r6", "derived" if a.unique_note_sha else "all")
    f = fetch(a, cfg, work)

    runs, results, status, stopped = block["runs"], [], "complete", None
    for r in runs:
        if deadline - time.time() < MIN_ARM_SECONDS:
            status = "partial: self-stop (time); run again to continue"
            break
        rc, res = run_train(a, f, r["name"], float(r["lr"]), int(r["seed"]), deadline)
        if res is None:
            why = {3: "pre-launch FAIL (no override)", 4: "health stop: call debug-specialist", 5: "session time stop: run again to resume",
                   6: "run over 1.0 h"}.get(rc, "crash")
            status, stopped = f"{r['name']} stopped: {why} (exit {rc})", rc
            break
        results.append(res)

    lines = []
    for r in results:
        lines.append(json.dumps({k: r.get(k) for k in ("run", "lr", "seed", "final_sha256", "steps", "skipped_steps", "tokens_per_s",
                                                       "train_hours", "compiled", "base_val", "val_rise", "p_end_turn_en_val")}))
        lines.append(f"  dev {json.dumps(r['end_of_turn'])}")
        lines.append(f"  reserved rows 13-16 bit-identical: {r.get('reserved_rows_bit_identical')}; steps of {r.get('step_windows')} windows")
        lines.append(f"  losses at 25/50/75/100% {json.dumps(r['history'])}")
    if len(results) == len(runs):
        sel = select_r6(results)
        lines.append("==== RFC-0006 2.3 dev rule ====")
        lines += [json.dumps(t) for t in sel["table"]]
        if sel["pick"]:
            lines.append(f"MODEL OF RECORD (Drago-138M-chat-en): {sel['pick']['run']}  lr {sel['pick']['lr']}  sha256 {sel['pick']['final_sha256']}  ({sel['reason']})")
        else:
            lines.append(f"NO MODEL OF RECORD: KILL (RFC0006-EN-REPLY-CHAT-138M): {sel['reason']}")
        from huggingface_hub import HfApi
        p = Path(a.out) / "selection.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(sel, indent=2), encoding="utf-8")
        HfApi(token=os.environ.get("HF_TOKEN")).upload_file(path_or_fileobj=str(p), path_in_repo=f"{M.HUB_DIR}/r6/selection.json",
                                                            repo_id=a.hub_repo, repo_type="dataset")
    send("r6", status, (time.time() - start) / 3600, a.bundle_sha, lines)
    return 0 if stopped in (None, 5) else 1


if __name__ == "__main__":
    sys.exit(main())

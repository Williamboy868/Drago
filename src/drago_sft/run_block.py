"""RFC-0005 task 11: one Kaggle session of B2 (rehearsal), B3 (LR sweep), B4 (optional seeds) or the section 6 baseline.

    python -m drago_sft.run_block --block b3 --hub-repo REPO --mix-sha SHA --seal-sha SHA

Fetches the pinned inputs, launches one torchrun per run (a run with a result on the hub is skipped, an unfinished one resumes), stops
by itself at --max-hours, applies the block's rule (7, 5.4) and prints the SEND block."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .assemble import MIX_PATH, TOKENIZER_PATH, load_tokenizer
from .data.common import file_sha256, read_jsonl
from .hubstore import FREE_FLOOR_GB, namespace_private_gb
from .mix_c5 import MIX_C5_PATH, build_and_publish
from .train import load_config

HARD_GRACE_S = 900


def find_by_sha(api, repo: str, prefix: str, sha: str) -> str:
    """Path of the file under `prefix` whose stored content sha256 is `sha` (large files keep it on the hub)."""
    for e in api.list_repo_tree(repo, path_in_repo=prefix.rstrip("/"), recursive=True, repo_type="dataset"):
        lfs = getattr(e, "lfs", None)
        if lfs is not None and getattr(lfs, "sha256", None) == sha:
            return e.path
    raise FileNotFoundError(f"no file with sha256 {sha[:12]} under {prefix}")


def select_model(results: list[dict], min_accuracy: float = 0.20, max_rise: float = 0.03, tie_items: int = 3) -> dict:
    """RFC 5.4. results: result.json of the sweep runs. Returns the printout table and the pick (None = kill rule)."""
    table = []
    for r in results:
        rise = r.get("val_rise", {})
        pooled = r["dev"]["pooled"]
        eligible = {"EN", "T_clean"} <= set(rise) and all(rise[k] <= max_rise for k in ("EN", "T_clean"))
        table.append({"run": r["run"], "lr": r["lr"], "EN_rise": rise.get("EN"), "T_clean_rise": rise.get("T_clean"), "eligible": eligible,
                      "correct": pooled["exact_match_n"], "call_items": pooled["call_items"], "accuracy": pooled["exact_match"],
                      "final_sha256": r["final_sha256"]})
    ok = [t for t in table if t["eligible"]]
    if not ok:
        return {"table": table, "pick": None, "reason": "no run is eligible (val loss rise over 3%)"}
    best = max(t["correct"] for t in ok)
    best_row = next(t for t in ok if t["correct"] == best)
    if (best_row["accuracy"] or 0) < min_accuracy:
        return {"table": table, "pick": None, "reason": f"best pooled dev tool+argument accuracy {best_row['accuracy']} is under {min_accuracy}"}
    pick = min((t for t in ok if best - t["correct"] < tie_items), key=lambda t: t["lr"])
    return {"table": table, "pick": pick, "reason": f"highest pooled dev exact match; ties (< {tie_items} items) to the lower LR"}


def select_chat(results: list[dict], need: int = 48, n: int = 50, max_rise: float = 0.03) -> dict:
    """ADDENDUM-10 R3 and NOTE-1 N2.4. Eligible: rows 13-16 byte-identical to base, EN and T_clean val rise <= 3% and an end-of-turn within 256 on >= 48/50 dev chat prompts. Pick the
    highest count, ties to the lower LR; no eligible run: no model of record (cut 6)."""
    table = []
    for r in results:
        rise, eot = r.get("val_rise", {}), r.get("end_of_turn") or {}
        eligible = ({"EN", "T_clean"} <= set(rise) and all(rise[k] <= max_rise for k in ("EN", "T_clean"))
                    and eot.get("n") == n and eot.get("ended", 0) >= need and r.get("reserved_rows_bit_identical") is True)
        table.append({"run": r["run"], "lr": r["lr"], "EN_rise": rise.get("EN"), "T_clean_rise": rise.get("T_clean"),
                      "end_of_turn": eot.get("ended"), "prompts": eot.get("n"), "rows_13_16_identical": r.get("reserved_rows_bit_identical"), "eligible": eligible, "final_sha256": r["final_sha256"]})
    ok = [t for t in table if t["eligible"]]
    if not ok:
        return {"table": table, "pick": None, "reason": f"no run has rows 13-16 identical, both val rises <= 3% and end-of-turn on >= {need}/{n}"}
    pick = min(ok, key=lambda t: (-t["end_of_turn"], t["lr"]))
    return {"table": table, "pick": pick, "reason": "highest end-of-turn count among eligible runs; ties to the lower LR"}


def send(block: str, status: str, hours: float, bundle: str, lines: list[str]) -> str:
    text = "\n".join(["=================== SEND THIS BLOCK BACK ===================",
                      f"block: {block}   status: {status}   session GPU-h (wall): {hours:.2f}", f"code bundle sha256: {bundle}", *lines,
                      "============================================================="])
    print(text, flush=True)
    return text


def fetch(a, cfg: dict, model_key: str, work: Path, need_seal: bool = True) -> dict:
    from huggingface_hub import HfApi, hf_hub_download

    from drago_train.hubio import HfReader, fetch_heldout_val

    from .data.session import Hub
    token = os.environ.get("HF_TOKEN")
    mix = work / "mix"
    Hub(a.hub_repo, a.mix_path).pull(mix)
    if file_sha256(mix / "manifest.json") != a.mix_sha:
        raise SystemExit(f"the mixture at sft/rfc0005/v2/{a.mix_path}/ does not have the manifest sha256 named in the settings")
    tkp = Path(hf_hub_download(a.hub_repo, TOKENIZER_PATH, repo_type="dataset", local_dir=str(work / "tok"), token=token))
    load_tokenizer(tkp)                                  # stops on another vocabulary
    base = cfg["base"][model_key]
    api = HfApi(token=token)
    path = find_by_sha(api, a.hub_repo, base["prefix"], base["sha256"])
    bp = Path(hf_hub_download(a.hub_repo, path, repo_type="dataset", local_dir=str(work / "base"), token=token))
    seal = None
    if need_seal:
        Hub(a.hub_repo, "inputs").pull(work / "inputs", "sft_seal.json")
        seal = work / "inputs" / "sft_seal.json"
    fetch_heldout_val(HfReader(a.hub_repo), "s1", work / "s1" / "heldout")
    return {"mix": mix, "tokenizer": tkp, "base": bp, "seal": seal, "heldout": work / "s1" / "heldout"}


def run_train(a, f: dict, block: str, name: str, lr: float, seed: int, deadline: float, extra: list[str]) -> tuple[int, dict | None]:
    from huggingface_hub import hf_hub_download
    out = Path(a.out) / name
    try:
        done = json.loads(Path(hf_hub_download(a.hub_repo, f"train/sft-rfc0005-{name}/result.json", repo_type="dataset",
                                               local_dir=str(Path(a.work) / "done"), token=os.environ.get("HF_TOKEN"))).read_text(encoding="utf-8"))
        same = done["mix_manifest_sha256"] == a.mix_sha and done["lr"] == lr and done["seed"] == seed
        if same:                                      # also for the B2 repeat: there is no third run
            print(f"[block] {name}: already complete on the hub")
            return 0, done
        if not same:
            raise SystemExit(f"{name}: the hub holds a result of other settings; it is not overwritten")
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        if "EntryNotFound" not in type(e).__name__ and "404" not in str(e):
            raise
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(a.gpus), "-m", "drago_sft.train",
           "--block", block, "--run", name, "--lr", str(lr), "--seed", str(seed), "--mix", str(f["mix"]), "--mix-sha", a.mix_sha,
           "--base", str(f["base"]), "--tokenizer", str(f["tokenizer"]), "--heldout", str(f["heldout"]), "--seal", str(f["seal"]),
           "--seal-sha", a.seal_sha, "--out", str(out), "--hub-repo", a.hub_repo, "--deadline", str(deadline),
           "--bundle-sha", a.bundle_sha, *storage_args(a), *extra]
    print("$", " ".join(cmd), flush=True)
    try:
        rc = subprocess.run(cmd, timeout=max(60.0, deadline - time.time()) + HARD_GRACE_S).returncode
    except subprocess.TimeoutExpired:
        print("HARD TIMEOUT: training process killed")
        rc = 124
    res = json.loads((out / "result.json").read_text(encoding="utf-8")) if rc == 0 and (out / "result.json").is_file() else None
    return rc, res


def storage_args(a) -> list[str]:
    out = ["--free-gb", str(a.free_gb)] if a.free_gb is not None else []
    out += ["--delete-resume-states"] if a.delete_resume_states else []
    return out + (["--no-resume-upload"] if a.no_resume_upload else [])


def check_free_storage(free_gb: float | None) -> None:
    """Addendum 2 R4.1: nothing launches without the human's free-storage figure, or with less than the floor left."""
    if free_gb is None:
        raise SystemExit("--free-gb is missing: read the free private storage on the Hugging Face settings page")
    if free_gb < FREE_FLOOR_GB:
        raise SystemExit(f"free private storage {free_gb} GB is under the {FREE_FLOOR_GB:.0f} GB floor: nothing is launched")


def baseline(a, cfg: dict, f: dict, deadline: float) -> list[str]:
    """RFC section 6: four arms on the dev split with the base model, one process per GPU and arm."""
    from huggingface_hub import HfApi
    out = Path(a.out) / "baseline"
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    procs = {}
    from .evaluate import ARMS
    results = {}
    common = ["--base-path", str(f["base"]), "--tokenizer-path", str(f["tokenizer"]), "--mix-dir", str(f["mix"]), "--out", str(out)]
    subprocess.run([sys.executable, "-m", "drago_sft.run_block", "--probe", "--gpus", str(a.gpus), *common], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"), timeout=max(60.0, deadline - time.time()))
    projected = json.loads((out / "probe.json").read_text(encoding="utf-8"))["projected_gpu_h"]
    plan = tie_plan(projected, cfg["baseline_budget_h"])
    print(f"[baseline] {json.dumps(plan)}", flush=True)
    for i in range(0, len(ARMS), max(1, a.gpus)):
        for g, (fmt, k) in enumerate(ARMS[i:i + max(1, a.gpus)]):
            arm_name = f"{fmt}-k{k}"
            cmd = [sys.executable, "-m", "drago_sft.run_block", "--arm", arm_name, *common]
            cmd += [] if arm_name in plan["tie_test_arms"] else ["--skip-tie-test"]
            procs[f"{fmt}-k{k}"] = subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)))
        for arm, p in list(procs.items()):
            try:
                rc = p.wait(timeout=max(60.0, deadline - time.time()))
            except subprocess.TimeoutExpired:
                for q in procs.values():
                    q.kill()
                raise SystemExit("SELF-STOP: baseline over its time limit")
            if rc:
                raise SystemExit(f"baseline arm {arm} failed with exit code {rc}")
            results[arm] = json.loads((out / f"{arm}.json").read_text(encoding="utf-8"))
            api.upload_file(path_or_fileobj=str(out / f"{arm}.json"), path_in_repo=f"sft/rfc0005/v2/baseline/{arm}.json",
                            repo_id=a.hub_repo, repo_type="dataset")
        procs.clear()
    from .evaluate import choose_arm
    chosen = choose_arm({k: v["metrics"] for k, v in results.items()})
    lines = [f"{k}: {json.dumps(v['metrics']['pooled'])} exemplars dropped on {v['prompts_with_dropped_exemplars']}" for k, v in results.items()]
    lines += [f"{k} decoder tie test: {json.dumps(v['decoder_tie_test'])}" for k, v in results.items()]
    lines.append(f"tie-test plan: {json.dumps(plan)}")
    lines.append(f"CHOSEN ARM (frozen before B5): {chosen}")
    (out / "choice.json").write_text(json.dumps({"chosen": chosen, "arms": results, "tie_test_plan": plan, "mix_manifest_sha256": a.mix_sha}, indent=2), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(out / "choice.json"), path_in_repo="sft/rfc0005/v2/baseline/choice.json", repo_id=a.hub_repo, repo_type="dataset")
    return lines


def tie_plan(projected_h: float, budget_h: float) -> dict:
    """Addendum 3 item 7: over the section 6 budget, only the k = 3 arm of each format runs the tie test (recorded)."""
    from .evaluate import ARMS
    over = projected_h > budget_h
    return {"projected_gpu_h": round(projected_h, 3), "budget_gpu_h": budget_h, "over_budget": over,
            "tie_test_arms": [f"{fmt}-k{k}" for fmt, k in ARMS if not over or k == 3]}


def run_probe(a) -> int:
    """Time the base model on the longest baseline prompts and project the four arms."""
    from tokenizers import Tokenizer

    from drago_model.generate import load_milestone

    from . import evaluate as E
    cfg = load_config()
    tk = Tokenizer.from_file(a.tokenizer_path)
    t0 = time.time()
    model = load_milestone(a.base_path, cfg["base"]["twin138_dense"]["sha256"], "twin138_dense", device="cuda")
    load_s = time.time() - t0
    hours = E.project_baseline_hours(model, tk, read_jsonl(Path(a.mix_dir) / "dev.jsonl.gz"), a.gpus, load_s)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "probe.json").write_text(json.dumps({"projected_gpu_h": hours}), encoding="utf-8")
    return 0


def run_arm(a) -> int:
    from tokenizers import Tokenizer

    from drago_model.generate import load_milestone

    from . import evaluate as E
    cfg = load_config()
    E.load_scorer()
    tk = Tokenizer.from_file(a.tokenizer_path)
    model = load_milestone(a.base_path, cfg["base"]["twin138_dense"]["sha256"], "twin138_dense", device="cuda")
    dev = read_jsonl(Path(a.mix_dir) / "dev.jsonl.gz")
    fmt, k = a.arm.split("-k")
    dropped = sum(E.fewshot_prompt(E.prompt_messages(r), tk, fmt, int(k))[1] < int(k) for r in dev)
    from drago_model.generate import CHAT_STOP_IDS, CHAT_SUPPRESSED_IDS, PLAIN_STOP_IDS, PLAIN_SUPPRESSED_IDS
    stop, sup = (CHAT_STOP_IDS, CHAT_SUPPRESSED_IDS) if fmt == "F1" else (PLAIN_STOP_IDS, PLAIN_SUPPRESSED_IDS)
    if a.skip_tie_test:
        tie = {"skipped": "baseline budget projected over: tie test on the k=3 arm of each format only (Addendum 3 item 7)"}
    else:
        tie = E.tie_test(model, E.tie_prompts(dev, tk, fmt, int(k)), stop, sup)      # Addendum 2 R3 (j), before the arm is run
    print(f"[decoder tie test {a.arm}] {json.dumps(tie)}", flush=True)
    if not tie.get("ok", True):
        print("STOP: batched_greedy differs from generate_chat with a logit gap over the limit: a bug, not a tie", flush=True)
        return 4
    rows = E.run_dev(model, tk, dev, fmt, int(k))
    (Path(a.out) / f"{a.arm}.json").write_text(json.dumps({"arm": a.arm, "metrics": E.metrics(rows), "rows": rows, "decoder_tie_test": tie,
                                                           "prompts_with_dropped_exemplars": dropped, "harness_sha256": E.harness_shas()}), encoding="utf-8")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", choices=("b2", "b3", "b4", "baseline", "b3chat"))
    ap.add_argument("--hub-repo")
    ap.add_argument("--mix-sha")
    ap.add_argument("--seal-sha")
    ap.add_argument("--out", default="/kaggle/working/sft")
    ap.add_argument("--work", default="/kaggle/tmp/sft")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--chosen-lr", type=float, default=None, help="B4 only")
    ap.add_argument("--repeat", action="store_true", help="B2 only: run the one allowed repeat (give a new --suffix)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--bundle-sha", default="")
    ap.add_argument("--free-gb", type=float, default=None, help="free private hub storage, from the human's settings page")
    ap.add_argument("--delete-resume-states", action="store_true", help="only once the human approved hub deletion")
    ap.add_argument("--no-resume-upload", action="store_true")
    ap.add_argument("--arm")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--skip-tie-test", action="store_true")
    ap.add_argument("--base-path")
    ap.add_argument("--tokenizer-path")
    ap.add_argument("--mix-dir")
    ap.add_argument("--mix-path", default=MIX_PATH, help="folder under sft/rfc0005/v2/ of the frozen mixture")
    a = ap.parse_args(argv)
    if a.repeat and (a.block != "b2" or not a.suffix):
        raise SystemExit("--repeat is the one repeat of B2 and needs a new --suffix")
    if a.probe:
        return run_probe(a)
    if a.arm:
        return run_arm(a)
    cfg = load_config()
    start = a.start or time.time()
    block = cfg["blocks"].get(a.block, {"max_hours": 1.0})
    max_h = min(a.max_hours or block["max_hours"], cfg["max_block_hours"])          # the RFC limit can only be lowered
    deadline = start + max_h * 3600
    if a.block != "baseline":
        check_free_storage(a.free_gb)
        try:
            from huggingface_hub import HfApi
            used = namespace_private_gb(HfApi(token=os.environ.get("HF_TOKEN")), a.hub_repo.split("/")[0])
            print(f"[storage] private repos of the namespace hold {used:.2f} GB at their head (cross-check of the {a.free_gb} GB free figure)")
        except Exception as e:  # noqa: BLE001  (a cross-check only)
            print(f"[storage] cross-check unavailable: {type(e).__name__}: {str(e)[:200]}")
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    if a.block == "b3chat":                       # ADDENDUM-10 R1/R4: derive mix_c5 here, refuse anything but the expected manifest
        if a.mix_path != MIX_C5_PATH:
            raise SystemExit(f"b3chat trains on sft/rfc0005/v2/{MIX_C5_PATH}/ only")
        build_and_publish(a.hub_repo, a.mix_sha, work / "c5")
    f = fetch(a, cfg, block.get("model", "twin138_dense"), work, need_seal=a.block != "baseline")
    hours = lambda: (time.time() - start) / 3600

    if a.block == "baseline":
        send("baseline", "complete", hours(), a.bundle_sha, baseline(a, cfg, f, deadline))
        return 0

    if a.block == "b4":
        if a.chosen_lr is None:
            raise SystemExit("B4 needs --chosen-lr (the LR of the model of record)")
        runs = [{"name": f"b4-seed{s}", "lr": a.chosen_lr, "seed": s} for s in block["seeds"]]
    else:
        runs = [dict(r, name=r["name"] + a.suffix) for r in block["runs"]]
    results, status, stopped = [], "complete", None
    for r in runs:
        if deadline - time.time() < 900:
            status = "partial: self-stop (time); run again to continue"
            break
        extra = ["--bench-model", "twin138_dense"] if a.block == "b2" else []
        rc, res = run_train(a, f, a.block, r["name"], float(r["lr"]), int(r["seed"]), deadline, extra)
        if res is None:
            why = {3: "pre-launch FAIL (no override)", 4: "health stop: call debug-specialist", 5: "session time stop: run again to resume",
                   6: "run over 2.0 h"}.get(rc, "crash")
            status, stopped = f"{r['name']} stopped: {why} (exit {rc})", rc
            break
        results.append(res)

    lines = []
    for r in runs:
        rep = Path(a.out) / r["name"] / "storage.json"
        if rep.is_file():
            lines.append(f"storage {r['name']}: {json.dumps(json.loads(rep.read_text(encoding='utf-8')))}")
    for r in results:
        lines.append(json.dumps({k: r.get(k) for k in ("run", "lr", "seed", "final_sha256", "steps", "skipped_steps", "tokens_per_s",
                                                       "train_hours", "compiled", "base_val", "val_rise")}))
        lines.append(f"  dev {json.dumps(r['dev'])}")
        if a.block == "b3chat":
            lines.append(f"  reserved rows 13-16 bit-identical: {r.get('reserved_rows_bit_identical')}; steps of {r.get('step_windows')} windows")
        lines.append(f"  losses at 25/50/75/100% {json.dumps(r['history'])}")
    if a.block == "b2" and results:
        r = results[0]
        lines += [f"  {p[0]} {'PASS' if p[1] else 'FAIL'} {p[2]}" for p in r.get("rehearsal", [])]
        fail = "FAIL (this was the one repeat: the tool part stops, RFC 9.3 cut 5)" if a.repeat else "FAIL (one repeat allowed; a second FAIL stops the tool part)"
        lines += [f"REHEARSAL: {'PASS' if r.get('rehearsal_pass') else fail}",
                  f"B3 projection: {r.get('projection_138m')}",
                  f"decoder tie test: {json.dumps(r.get('decoder_tie_test'))}"]
    if a.block == "b3" and len(results) == len(runs):
        sel = select_model(results)
        lines.append("==== RFC-0005 5.4 selection ====")
        lines += [json.dumps(t) for t in sel["table"]]
        if sel["pick"]:
            lines.append(f"MODEL OF RECORD: {sel['pick']['run']}  lr {sel['pick']['lr']}  sha256 {sel['pick']['final_sha256']}  ({sel['reason']})")
        else:
            lines.append(f"KILL RULE: no model of record. SFT attempted, no model met the dev rule: {sel['reason']}")
        from huggingface_hub import HfApi
        p = Path(a.out) / "selection.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(sel, indent=2), encoding="utf-8")
        HfApi(token=os.environ.get("HF_TOKEN")).upload_file(path_or_fileobj=str(p), path_in_repo="sft/rfc0005/v2/b3/selection.json",
                                                            repo_id=a.hub_repo, repo_type="dataset")
    if a.block == "b3chat" and len(results) == len(runs):
        sel = select_chat(results)
        lines.append("==== RFC-0005 ADDENDUM-10 R3 dev rule ====")
        lines += [json.dumps(t) for t in sel["table"]]
        if sel["pick"]:
            lines.append(f"MODEL OF RECORD (Drago-138M-chat): {sel['pick']['run']}  lr {sel['pick']['lr']}  sha256 {sel['pick']['final_sha256']}  ({sel['reason']})")
        else:
            lines.append(f"NO MODEL OF RECORD (cut 6). SFT attempted, no model met the dev rule: {sel['reason']}")
        from huggingface_hub import HfApi
        p = Path(a.out) / "selection.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(sel, indent=2), encoding="utf-8")
        HfApi(token=os.environ.get("HF_TOKEN")).upload_file(path_or_fileobj=str(p), path_in_repo="sft/rfc0005/v2/b3_chat/selection.json",
                                                            repo_id=a.hub_repo, repo_type="dataset")
    send(a.block, status, hours(), a.bundle_sha, lines)
    return 0 if stopped in (None, 5) else 1


if __name__ == "__main__":
    sys.exit(main())

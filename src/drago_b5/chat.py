"""RFC-0005 B5, chat-only (ADDENDUM-10 R4 Run B): S1 losses, the S2 GPU half and the set C generations of the model of record.

    python -m drago_b5.chat --hub-repo REPO --mor-sha SHA --mix-sha SHA --seal-sha SHA --seeds-sha SHA --bundle-sha SHA
                            (--s2-payload PATH --s2-sha SHA | --s2-later)

Generation only: nothing here scores an item, and no item or reply text is printed. Set C and the per-item seeds are the statistician's
files under sft/rfc0005/v2/inputs/; set C must have the sha256 the seal record names, the decoder files and the tokenizer the sealed
ones. S2 (paired with the base on the test splits) is the statistician's own GPU script, fetched by sha256 and run as given:
s2_gpu.py --sft-weights F --base-weights F --tokenizer F --hub-repo R --out s2.json.

Outputs go to sft/rfc0005/v2/b5_chat/<model sha 12>/, write-once per file: a part that is already there is not run again (set C is
never re-sampled). T1-T4 are not tested (RFC-0005 9.3 cut 5); set T is not opened."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import torch

from drago_model.generate import CHAT_MAX_NEW_TOKENS, generate_chat, load_milestone
from drago_sft import evaluate as E
from drago_sft import packing as P
from drago_sft import template as T
from drago_sft.data.common import file_sha256, read_jsonl, stable_hash
from drago_sft.mix_c5 import content_sha
from drago_sft.run_block import find_by_sha, send
from drago_sft.train import load_config

ROOT = Path(__file__).resolve().parents[2]
INPUTS = "sft/rfc0005/v2/inputs"
SELECTION = "sft/rfc0005/v2/b3_chat/selection.json"
MIX = "sft/rfc0005/v2/mix_c5"
OUT_PREFIX = "sft/rfc0005/v2/b5_chat"
NOT_TESTED = "not tested (RFC-0005 9.3 cut 5)"
S1_N = 20
SEEDS_NAME = "set_C_seeds.json"


class Stop(SystemExit):
    pass


class HubRepo:
    """The private dataset repo: download, existence and upload of single files."""

    def __init__(self, repo: str, work: Path):
        from huggingface_hub import HfApi
        self.repo, self.work, self.api = repo, work, HfApi(token=os.environ.get("HF_TOKEN"))
        if self.api.repo_info(repo, repo_type="dataset").private is not True:
            raise Stop(f"{repo} is not private: nothing is read or run")

    def exists(self, path: str) -> bool:
        return self.api.file_exists(self.repo, path, repo_type="dataset")

    def get(self, path: str) -> Path:
        from huggingface_hub import hf_hub_download
        if not self.exists(path):
            raise Stop(f"missing on the hub: {path}")
        for k in range(8):
            try:
                return Path(hf_hub_download(self.repo, path, repo_type="dataset", local_dir=str(self.work / "dl")))
            except Exception as e:  # noqa: BLE001  (a partial download resumes)
                if k == 7:
                    raise
                print(f"[b5] download of {path} failed ({type(e).__name__}), retry", flush=True)
                time.sleep(10)

    def put(self, local: Path, path: str) -> None:
        if self.exists(path):
            raise Stop(f"{path} is already on the hub; it is not overwritten")
        self.api.upload_file(path_or_fileobj=str(local), path_in_repo=path, repo_id=self.repo, repo_type="dataset")

    def find_by_sha(self, prefix: str, sha: str) -> str:
        return find_by_sha(self.api, self.repo, prefix, sha)


def is_sha(s: str) -> bool:
    return len(s or "") == 64 and all(c in "0123456789abcdef" for c in s)


def pinned(path: Path, sha: str, what: str) -> Path:
    got = file_sha256(path)
    if got != sha:
        raise Stop(f"{what}: sha256 {got} is not {sha}")
    return path


def check_model_of_record(hub, mor: str, mix_sha: str) -> str:
    """Run A must have picked exactly this model, trained on this mixture. Returns its run name."""
    sel = json.loads(hub.get(SELECTION).read_text(encoding="utf-8"))
    pick = sel.get("pick")
    if not pick:
        raise Stop("Run A named no model of record (cut 6): nothing is generated")
    if pick["final_sha256"] != mor:
        raise Stop(f"MODEL_OF_RECORD_SHA256 {mor[:12]} is not Run A's model of record {pick['final_sha256'][:12]}")
    res = json.loads(hub.get(f"train/sft-rfc0005-{pick['run']}/result.json").read_text(encoding="utf-8"))
    if res["final_sha256"] != mor or res["mix_manifest_sha256"] != mix_sha:
        raise Stop(f"the result of {pick['run']} does not match this model and mixture")
    return pick["run"]


def check_seal(hub, seal_sha: str, tokenizer: Path, root: Path = ROOT) -> dict:
    """The sealed record itself (as P12 does), then the decoder files and the tokenizer it pins."""
    seal = json.loads(pinned(hub.get(f"{INPUTS}/sft_seal.json"), seal_sha, "seal record").read_text(encoding="utf-8"))
    for rel, sha in seal["harness_sha256_lf"].items():
        got = hashlib.sha256((root / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if got != sha:
            raise Stop(f"{rel} differs from the sealed decoding code")
    if file_sha256(tokenizer) != seal["tokenizer_sha256"]:
        raise Stop("the tokenizer file is not the sealed one")
    return seal


def load_set_c(hub, seal: dict, seeds_sha: str) -> tuple[list[dict], dict[str, int]]:
    spec = seal["sets"]["set_C.jsonl"]
    items = read_jsonl(pinned(hub.get(f"{INPUTS}/set_C.jsonl"), spec["sha256"], "set C"))
    seeds = json.loads(pinned(hub.get(f"{INPUTS}/{SEEDS_NAME}"), seeds_sha, "set C seeds").read_text(encoding="utf-8"))
    ids = [it["item_id"] for it in items]
    if len(items) != spec["n"] or len(set(ids)) != len(ids):
        raise Stop(f"set C: {len(items)} rows, the seal names {spec['n']} distinct items")
    if set(seeds) != set(ids) or len({int(v) % 2 ** 32 for v in seeds.values()}) != len(ids):
        raise Stop("set C seeds: one seed per item, all distinct mod 2^32")
    if any(it.get("tools") or [m.get("role") for m in it["messages"]] != ["user"] for it in items):
        raise Stop("set C: an item is not a single user turn")
    return items, {k: int(v) % 2 ** 32 for k, v in seeds.items()}


def generate_set_c(model, tk, items: list[dict], seeds: dict[str, int], deadline: float) -> list[dict]:
    """Sealed chat decoding (8.4): generate_chat sampled at its pinned defaults, batch 1, one seed per item, no system turn."""
    rows = []
    for n, it in enumerate(items):
        if time.time() > deadline:
            raise Stop(f"SELF-STOP after {n} of {len(items)} items: nothing is uploaded; run again")
        ids = T.render(it["messages"], tk, add_generation_prompt=True).ids
        if len(ids) + CHAT_MAX_NEW_TOKENS > model.cfg.max_seq_len:
            raise Stop(f"{it['item_id']}: the prompt leaves no room for {CHAT_MAX_NEW_TOKENS} tokens (prompts are never truncated)")
        out = generate_chat(model, ids, seeds[it["item_id"]], mode="sampled")
        rows.append({"item_id": it["item_id"], "phase": "chat", "ids": out.ids, "stop_id": out.stop_id, "seed": seeds[it["item_id"]]})
        if (n + 1) % 20 == 0 or n + 1 == len(items):
            print(f"[b5] set C: {n + 1}/{len(items)} generated", flush=True)
    return rows


def s1_losses(model, tk, records: list[dict], device) -> dict:
    """S1: mean target loss of the same 20 training conversations (the B2-e pick) on the GPU and on the CPU. The verdict is the grader's."""
    conv = sorted((r for r in records), key=lambda r: stable_hash("s1-loss", r["id"]))[:S1_N]
    segs = [P.conversation_segment(r, tk) for r in conv]
    gpu, n = E.masked_nll(model, segs, device, 1)
    cpu, _ = E.masked_nll(copy.deepcopy(model).to("cpu"), segs, torch.device("cpu"), 1)
    return {"conversation_ids": [r["id"] for r in conv], "targets": n, "gpu_mean_loss": gpu / n, "cpu_mean_loss": cpu / n,
            "device": str(device)}


def run_s2(hub, a, sft: Path, tokenizer: Path, work: Path, deadline: float) -> Path:
    payload = pinned(hub.get(a.s2_payload), a.s2_sha, "S2 payload")
    d = work / "s2"
    with tarfile.open(payload, "r:*") as t:
        t.extractall(d, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    base = load_config()["base"]["twin138_dense"]
    base_sha = a.base_sha or base["sha256"]
    weights = pinned(hub.get(hub.find_by_sha(base["prefix"], base_sha)), base_sha, "base weights")
    out = d / "s2.json"
    cmd = [sys.executable, str(d / "s2_gpu.py"), "--sft-weights", str(sft), "--base-weights", str(weights), "--tokenizer", str(tokenizer),
           "--hub-repo", a.hub_repo, "--out", str(out)]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(d)]))
    if subprocess.run(cmd, env=env, timeout=max(60.0, deadline - time.time())).returncode != 0 or not out.is_file():
        raise Stop("the S2 script failed: send the log back")
    json.loads(out.read_text(encoding="utf-8"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub-repo", required=True)
    for n in ("mor-sha", "mix-sha", "seal-sha", "seeds-sha"):
        ap.add_argument(f"--{n}", required=True)
    ap.add_argument("--s2-payload", default="")
    ap.add_argument("--s2-sha", default="")
    ap.add_argument("--s2-later", action="store_true")
    ap.add_argument("--bundle-sha", default="")
    ap.add_argument("--work", default="/kaggle/tmp/b5")
    ap.add_argument("--out", default="/kaggle/working/b5")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--max-hours", type=float, default=2.5)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--model", default=None, help="tests only: override the model config")
    ap.add_argument("--base-sha", default=None, help="tests only: override the pinned base sha256")
    a = ap.parse_args(argv)
    start = a.start or time.time()
    deadline = start + min(a.max_hours, 4.0) * 3600
    for name in ("mor_sha", "mix_sha", "seal_sha", "seeds_sha"):
        if not is_sha(getattr(a, name)):
            raise Stop(f"--{name.replace('_', '-')}: 64 hex characters are required")
    if a.s2_later == bool(a.s2_payload) or (a.s2_payload and not is_sha(a.s2_sha)):
        raise Stop("give either the S2 payload with its sha256, or --s2-later (not both)")

    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    hub = HubRepo(a.hub_repo, work)
    prefix = f"{OUT_PREFIX}/{a.mor_sha[:12]}"
    todo = {"set_c": not hub.exists(f"{prefix}/gens_set_C.jsonl"), "s1": not hub.exists(f"{prefix}/s1.json"),
            "s2": not a.s2_later and not hub.exists(f"{prefix}/s2.json")}
    print(f"[b5] to run: {todo}", flush=True)

    # every check comes before any output
    run = check_model_of_record(hub, a.mor_sha, a.mix_sha)
    from tokenizers import Tokenizer

    from drago_sft.assemble import TOKENIZER_PATH
    tkp = hub.get(TOKENIZER_PATH)
    seal = check_seal(hub, a.seal_sha, tkp)
    tk = Tokenizer.from_file(str(tkp))
    T.check_tokenizer(tk)
    items = seeds = records = None
    if todo["set_c"]:
        items, seeds = load_set_c(hub, seal, a.seeds_sha)
    if todo["s1"]:
        man = json.loads(pinned(hub.get(f"{MIX}/manifest.json"), a.mix_sha, "mix_c5 manifest").read_text(encoding="utf-8"))
        mixture = hub.get(f"{MIX}/mixture.jsonl.gz")
        if content_sha(mixture) != man["content"]["mixture.jsonl.gz"]:
            raise Stop("mix_c5 mixture content differs from its manifest")
        records = read_jsonl(mixture)
    weights = pinned(hub.get(f"train/sft-rfc0005-{run}/final/model.safetensors"), a.mor_sha, "model of record")

    lines = [f"model of record: {run}  sha256 {a.mor_sha}", f"seal {a.seal_sha}", f"hub path: {prefix}/"]

    def save(name: str, text: str) -> None:
        (out / name).write_bytes(text.encode("utf-8"))
        hub.put(out / name, f"{prefix}/{name}")
        lines.append(f"{name} sha256 {file_sha256(out / name)}")

    if todo["set_c"] or todo["s1"]:
        device = torch.device(a.device)
        name = a.model or "twin138_dense"
        model = load_milestone(weights, a.mor_sha, name, device=device)
        if todo["s1"]:                             # S1 first: it also shows that the model loads, takes the template and runs
            res = s1_losses(model, tk, records, device)
            save("s1.json", json.dumps(res, indent=1) + "\n")
            lines.append(f"S1 losses (verdict by the statistician): gpu {res['gpu_mean_loss']:.6f} cpu {res['cpu_mean_loss']:.6f}")
        if todo["set_c"]:
            rows = generate_set_c(model, tk, items, seeds, deadline)
            save("gens_set_C.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if todo["s2"]:
        save("s2.json", run_s2(hub, a, weights, tkp, work, deadline).read_text(encoding="utf-8"))
    if a.s2_later:
        lines.append("S2 NOT RUN in this session (S2_LATER): run again with the statistician's payload")

    record = {"rfc": "RFC-0005 ADDENDUM-10 B5 chat-only", "model_of_record_sha256": a.mor_sha, "run": run, "seal_sha256": a.seal_sha,
              "mix_manifest_sha256": a.mix_sha, "set_C_sha256": seal["sets"]["set_C.jsonl"]["sha256"], "seeds_sha256": a.seeds_sha,
              "bundle_sha256": a.bundle_sha, "s2_payload_sha256": a.s2_sha or None, "ran": todo, "torch": torch.__version__,
              "device": torch.cuda.get_device_name(0) if a.device == "cuda" else "cpu",
              "decoder": seal["decoder"]["chat"], "T1": NOT_TESTED, "T2": NOT_TESTED, "T3": NOT_TESTED, "T4": NOT_TESTED}
    if any(todo.values()):
        save(f"run_{int(start)}.json", json.dumps(record, indent=1) + "\n")
    lines.append(f"T1-T4: {NOT_TESTED}")
    complete = all(hub.exists(f"{prefix}/{n}") for n in ("gens_set_C.jsonl", "s1.json", "s2.json"))
    send("b5_chat", "complete" if complete else "partial", (time.time() - start) / 3600, a.bundle_sha, lines)
    return 0


if __name__ == "__main__":
    sys.exit(main())

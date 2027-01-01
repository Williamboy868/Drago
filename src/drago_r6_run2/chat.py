"""RFC-0006 Run 2: S1 losses, set C and Twi-request probe generations, and the S2 GPU half of the model of record.

    python -m drago_r6_run2.chat --hub-repo REPO --mor-sha SHA --mix-sha SHA --seal-sha SHA --bundle-sha SHA
                                 (--s2-payload PATH | --s2-later)

Generation only: nothing here scores an item, and no item or reply text is printed. The seal record names the sha256 of every input
(set C, the probe, both seed files, the S2 payload, the decoder files, the tokenizer), so the only values typed by hand are the model
of record, the mixture and the seal. Outputs go to sft/rfc0006/run2/<model sha 12>/, write-once per file: a part that is already there
is not run again (nothing is re-sampled). The sealed decoder, S1 and the S2 call are the RFC-0005 runner's (drago_b5.chat)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

from drago_b5.chat import HubRepo, Stop, is_sha, pinned, run_s2, s1_losses
from drago_model.generate import CHAT_MAX_NEW_TOKENS, generate_chat, load_milestone
from drago_sft import template as T
from drago_sft.data.common import file_sha256, read_jsonl
from drago_sft.mix_c5 import content_sha
from drago_sft.run_block import send
from drago_sft.train import load_config

ROOT = Path(__file__).resolve().parents[2]
HUB_DIR = "sft/rfc0006"
INPUTS = f"{HUB_DIR}/inputs"
SELECTION = f"{HUB_DIR}/r6/selection.json"
MIX = f"{HUB_DIR}/mix_r6"
OUT_PREFIX = f"{HUB_DIR}/run2"
S2_PAYLOAD = "sft/rfc0005/v2/inputs/s2_payload.tar"
# output file -> (set file, seeds file, label)
SETS = {"gens_set_C.jsonl": ("set_C.jsonl", "set_C_seeds.json", "set C"),
        "gens_probe_r6.jsonl": ("probe_r6.jsonl", "probe_r6_seeds.json", "probe")}
OUTPUTS = ("s1.json", *SETS, "s2.json")


def seeds_pin(seal: dict, name: str) -> str:
    spec = seal["sets"].get(name)
    return spec["sha256"] if spec else seal["reused_inputs"][name]


def check_model_of_record(hub, mor: str, mix_sha: str) -> str:
    """Run 1 must have picked exactly this model, trained on this mixture. Returns its run name."""
    sel = json.loads(hub.get(SELECTION).read_text(encoding="utf-8"))
    pick = sel.get("pick")
    if not pick:
        raise Stop("Run 1 named no model of record (RFC-0006 2.3 KILL): nothing is generated")
    if pick["final_sha256"] != mor:
        raise Stop(f"MODEL_OF_RECORD_SHA256 {mor[:12]} is not Run 1's model of record {pick['final_sha256'][:12]}")
    res = json.loads(hub.get(f"train/sft-rfc0005-{pick['run']}/result.json").read_text(encoding="utf-8"))
    if res["final_sha256"] != mor or res["mix_manifest_sha256"] != mix_sha:
        raise Stop(f"the result of {pick['run']} does not match this model and mixture")
    return pick["run"]


def check_seal(hub, seal_sha: str, tokenizer: Path, root: Path = ROOT) -> dict:
    seal = json.loads(pinned(hub.get(f"{INPUTS}/sft_seal.json"), seal_sha, "seal record").read_text(encoding="utf-8"))
    if seal.get("rfc") != "RFC-0006":
        raise Stop("the seal record is not the RFC-0006 one")
    for rel, sha in seal["harness_sha256_lf"].items():
        got = hashlib.sha256((root / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if got != sha:
            raise Stop(f"{rel} differs from the sealed decoding code")
    if file_sha256(tokenizer) != seal["tokenizer_sha256"]:
        raise Stop("the tokenizer file is not the sealed one")
    return seal


def load_set(hub, seal: dict, set_name: str, seeds_name: str) -> tuple[list[dict], dict[str, int]]:
    """(items, seed per item), both files pinned by the seal. Items are used as stored: no system turn is added."""
    spec = seal["sets"][set_name]
    items = read_jsonl(pinned(hub.get(f"{INPUTS}/{set_name}"), spec["sha256"], set_name))
    seeds = json.loads(pinned(hub.get(f"{INPUTS}/{seeds_name}"), seeds_pin(seal, seeds_name), seeds_name).read_text(encoding="utf-8"))
    ids = [it["item_id"] for it in items]
    if len(items) != spec["n"] or len(set(ids)) != len(ids):
        raise Stop(f"{set_name}: {len(items)} rows, the seal names {spec['n']} distinct items")
    if set(seeds) != set(ids) or len({int(v) % 2 ** 32 for v in seeds.values()}) != len(ids):
        raise Stop(f"{seeds_name}: one seed per item, all distinct mod 2^32")
    if any(it.get("tools") or [m.get("role") for m in it["messages"]] not in (["user"], ["system", "user"]) for it in items):
        raise Stop(f"{set_name}: an item is not a single user turn")
    return items, {k: int(v) % 2 ** 32 for k, v in seeds.items()}


def check_room(tk, items: list[dict], max_len: int) -> None:
    for it in items:
        if len(T.render(it["messages"], tk, add_generation_prompt=True).ids) + CHAT_MAX_NEW_TOKENS > max_len:
            raise Stop(f"{it['item_id']}: the prompt leaves no room for {CHAT_MAX_NEW_TOKENS} tokens (prompts are never truncated)")


def generate(model, tk, items: list[dict], seeds: dict[str, int], deadline: float, label: str) -> list[dict]:
    """Sealed chat decoding: generate_chat sampled at its pinned defaults, batch 1, one seed per item."""
    rows = []
    for n, it in enumerate(items):
        if time.time() > deadline:
            raise Stop(f"SELF-STOP after {n} of {len(items)} {label} items: this file is not uploaded; run again")
        ids = T.render(it["messages"], tk, add_generation_prompt=True).ids
        out = generate_chat(model, ids, seeds[it["item_id"]], mode="sampled")
        rows.append({"item_id": it["item_id"], "phase": "chat", "ids": out.ids, "stop_id": out.stop_id, "seed": seeds[it["item_id"]]})
        if (n + 1) % 20 == 0 or n + 1 == len(items):
            print(f"[r6-run2] {label}: {n + 1}/{len(items)} generated", flush=True)
    return rows


def mixture_records(hub, mix_sha: str) -> list[dict]:
    """The mix_r6 conversations (every record is a chat conversation), checked against the manifest."""
    man = json.loads(pinned(hub.get(f"{MIX}/manifest.json"), mix_sha, "mix_r6 manifest").read_text(encoding="utf-8"))
    mixture = hub.get(f"{MIX}/mixture.jsonl.gz")
    if content_sha(mixture) != man["content"]["mixture.jsonl.gz"]:
        raise Stop("mix_r6 mixture content differs from its manifest")
    return read_jsonl(mixture)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub-repo", required=True)
    for n in ("mor-sha", "mix-sha", "seal-sha"):
        ap.add_argument(f"--{n}", required=True)
    ap.add_argument("--s2-payload", default="")
    ap.add_argument("--s2-later", action="store_true")
    ap.add_argument("--bundle-sha", default="")
    ap.add_argument("--work", default="/kaggle/tmp/r6run2")
    ap.add_argument("--out", default="/kaggle/working/r6run2")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--max-hours", type=float, default=2.5)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--model", default=None, help="tests only: override the model config")
    ap.add_argument("--base-sha", default=None, help="tests only: override the pinned base sha256")
    a = ap.parse_args(argv)
    start = a.start or time.time()
    deadline = start + min(a.max_hours, 4.0) * 3600
    for name in ("mor_sha", "mix_sha", "seal_sha"):
        if not is_sha(getattr(a, name)):
            raise Stop(f"--{name.replace('_', '-')}: 64 hex characters are required")
    if a.s2_later == bool(a.s2_payload):
        raise Stop("give either the S2 payload path or --s2-later (not both)")

    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    hub = HubRepo(a.hub_repo, work)
    prefix = f"{OUT_PREFIX}/{a.mor_sha[:12]}"
    todo = {n: not hub.exists(f"{prefix}/{n}") for n in OUTPUTS}
    if a.s2_later:
        todo["s2.json"] = False
    print(f"[r6-run2] to run: {todo}", flush=True)

    # every check comes before any output
    run = check_model_of_record(hub, a.mor_sha, a.mix_sha)
    from tokenizers import Tokenizer

    from drago_sft.assemble import TOKENIZER_PATH
    tkp = hub.get(TOKENIZER_PATH)
    seal = check_seal(hub, a.seal_sha, tkp)
    tk = Tokenizer.from_file(str(tkp))
    T.check_tokenizer(tk)
    sets = {n: load_set(hub, seal, s, q) for n, (s, q, _) in SETS.items() if todo[n]}
    records = mixture_records(hub, a.mix_sha) if todo["s1.json"] else None
    s2_sha = seal["reused_inputs"]["s2_payload.tar"]
    if todo["s2.json"]:
        pinned(hub.get(a.s2_payload), s2_sha, "S2 payload")
    weights = pinned(hub.get(f"train/sft-rfc0005-{run}/final/model.safetensors"), a.mor_sha, "model of record")

    lines = [f"model of record: {run}  sha256 {a.mor_sha}", f"seal {a.seal_sha}", f"hub path: {prefix}/"]

    def save(name: str, text: str) -> None:
        (out / name).write_bytes(text.encode("utf-8"))
        hub.put(out / name, f"{prefix}/{name}")
        lines.append(f"{name} sha256 {file_sha256(out / name)}")

    if todo["s1.json"] or sets:
        device = torch.device(a.device)
        model = load_milestone(weights, a.mor_sha, a.model or "twin138_dense", device=device)
        for items, _ in sets.values():
            check_room(tk, items, model.cfg.max_seq_len)
        if todo["s1.json"]:                        # S1 first: it also shows that the model loads, takes the template and runs
            res = s1_losses(model, tk, records, device)
            save("s1.json", json.dumps(res, indent=1) + "\n")
            lines.append(f"S1 losses (verdict by the statistician): gpu {res['gpu_mean_loss']:.6f} cpu {res['cpu_mean_loss']:.6f}")
        for name, (items, seeds) in sets.items():
            rows = generate(model, tk, items, seeds, deadline, SETS[name][2])
            save(name, "".join(json.dumps(r) + "\n" for r in rows))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if todo["s2.json"]:
        a.s2_sha = s2_sha
        save("s2.json", run_s2(hub, a, weights, tkp, work, deadline).read_text(encoding="utf-8"))
    if a.s2_later:
        lines.append("S2 NOT RUN in this session (S2_LATER): run again with S2_LATER = False")

    record = {"rfc": "RFC-0006 Run 2", "model_of_record_sha256": a.mor_sha, "run": run, "seal_sha256": a.seal_sha,
              "mix_manifest_sha256": a.mix_sha, "set_sha256": {n: s["sha256"] for n, s in seal["sets"].items()},
              "bundle_sha256": a.bundle_sha, "s2_payload_sha256": s2_sha if a.s2_payload else None, "ran": todo,
              "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if a.device == "cuda" else "cpu",
              "decoder": seal["decoder"]["chat"]}
    if any(todo.values()):
        save(f"run_{int(start)}.json", json.dumps(record, indent=1) + "\n")
    complete = all(hub.exists(f"{prefix}/{n}") for n in OUTPUTS)
    send("r6-run2", "complete" if complete else "partial", (time.time() - start) / 3600, a.bundle_sha, lines)
    return 0


if __name__ == "__main__":
    sys.exit(main())

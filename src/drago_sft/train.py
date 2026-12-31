"""RFC-0005 task 10: the SFT trainer. One process per GPU under torchrun (or one process on CPU for tests).

    torchrun --standalone --nproc_per_node 2 -m drago_sft.train --block b3 --run b3-lr1e-4 --lr 1e-4 --seed 1301 --mix DIR ...

Order: load base (P1) -> base val losses -> re-initialise ids 9-16 (P11) -> schedule of both epochs -> printouts P1-P12 (any FAIL: exit 3,
no override) -> train with resume -> val / dev losses at 25/50/75/100% -> final fp32 weights with sha -> dev metrics (and, for the
rehearsal, the section 7 pass conditions) -> result.json.
Exit codes: 0 done, 3 pre-launch FAIL, 4 health stop, 5 session time stop (run again to resume), 6 run over its 2.0 h limit."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from drago_data.tok.specials import N_RESERVED, special_names
from drago_model import build_model
from drago_model.config import load_model_config
from drago_model.generate import CHAT_STOP_IDS, CHAT_SUPPRESSED_IDS, load_milestone
from drago_train.optim import build_optimizer, lr_at

from . import evaluate as E
from . import packing as P
from . import template as T
from .assemble import TWI_STRATA, to_messages, unique_twi_targets
from .data.common import file_sha256, read_jsonl, stable_hash
from .mix_c5 import content_sha
from .hubstore import FREE_FLOOR_GB, ResumeReader, SftBackend, SftUploader, projected_peak_gb, prune_resume, purge_ledger, purge_proven, storage_check
from .reinit import embedding_matrices, reinit_special_rows

ROOT = Path(__file__).resolve().parents[2]
EXIT_PRELAUNCH, EXIT_HEALTH, EXIT_SESSION, EXIT_RUN_LIMIT = 3, 4, 5, 6
LOG_FRACS = (0.25, 0.5, 0.75, 1.0)
CHAT_STAGE = "chat_sweep"                       # ADDENDUM-10: B3 chat-only
RESERVED_TOOL_IDS = (13, 14, 15, 16)            # chat-only: untrained, bit-identical to the base model
P4_TOLERANCE = 1e-3


def load_config(path: str | Path | None = None) -> dict:
    return yaml.safe_load(Path(path or ROOT / "configs/train/sft_rfc0005.yaml").read_text(encoding="utf-8"))


class Ranks:
    def __init__(self, device: str):
        if device == "cpu":
            from drago_train.trainer import DistCtx
            self.ctx = DistCtx()
        else:
            from drago_train.trainer import init_dist
            self.ctx = init_dist()
        self.rank, self.world, self.device, self.main = self.ctx.rank, self.ctx.world, self.ctx.device, self.ctx.main

    def sum(self, *values: float) -> list[float]:
        t = torch.tensor(values, dtype=torch.float64, device=self.device)
        if self.world > 1:
            dist.all_reduce(t)
        return t.tolist()

    def gather(self, obj: list) -> list:
        if self.world == 1:
            return obj
        out: list = [None] * self.world
        dist.all_gather_object(out, obj)
        return [x for part in out for x in part]


# ------------------------------------------------------------------------------------------------------------- data
def build_schedule(records: list[dict], replay_npz, tk, seed: int, cfg: dict):
    """(segments of all epochs, windows of each epoch). Conversations are rendered once; each epoch has its own replay and order."""
    conv = [P.conversation_segment(r, tk) for r in records]
    segs: list[P.Segment] = list(conv)
    epochs = []
    for e in range(cfg["epochs"]):
        replay = P.load_replay(replay_npz, e, cfg["seq_len"]) if replay_npz is not None else []
        index = list(range(len(conv))) + list(range(len(segs), len(segs) + len(replay)))
        segs += replay
        local = [segs[i] for i in index]
        order = [index[i] for i in P.epoch_order(local, seed, e, cfg.get("interleave", "items"))]
        epochs.append(P.pack(order, segs, cfg["seq_len"]))
    return segs, epochs


def steps_of(epochs: list[list[list[int]]], step_windows: int) -> list[list[list[int]]]:
    """One list of `step_windows` windows per optimiser step; the last step of an epoch is filled with empty windows."""
    steps = []
    for windows in epochs:
        for a in range(0, len(windows), step_windows):
            s = windows[a:a + step_windows]
            steps.append(s + [[] for _ in range(step_windows - len(s))])
    return steps


def drawn_pieces(segs: list[P.Segment], seed: int = 1301, n: int = 200) -> dict[str, list[P.Segment]]:
    """RFC 5.5: fixed by seeded hash before launch."""
    pick = lambda cand: sorted(cand, key=lambda s: stable_hash("drawn", seed, s.item_id))[:n]
    return {"twi_cs_train": pick([s for s in segs if s.stratum in TWI_STRATA]),
            "p1_akan": pick([s for s in segs if s.stratum == "p1" and s.lang == "akan"])}


def frozen_rows(model) -> list[torch.Tensor]:
    """The reserved tool rows of the embedding (and of an untied head), as a CPU copy."""
    inp, out, _ = embedding_matrices(model)
    return [w.detach()[list(RESERVED_TOOL_IDS)].cpu().clone() for w in (inp, out) if w is not None]


@torch.no_grad()
def restore_reserved_rows(model, base_rows: list[torch.Tensor]) -> None:
    """ADDENDUM-10-NOTE-1 N2.4: copy the base bytes of rows 13-16 back after every optimiser step (weight decay or any other update)."""
    inp, out, _ = embedding_matrices(model)
    for w, rows in zip([x for x in (inp, out) if x is not None], base_rows):
        w[list(RESERVED_TOOL_IDS)] = rows.to(w.device, w.dtype)


def reserved_rows_identical(final_path, base_rows: list[torch.Tensor], model) -> bool:
    """P11 on the final checkpoint: rows 13-16 of the saved file, byte for byte against the base model's."""
    from safetensors import safe_open
    inp, out, _ = embedding_matrices(model)
    names = {id(p): n for n, p in model.named_parameters()}
    with safe_open(str(final_path), framework="pt") as f:
        saved = [f.get_tensor(names[id(w)])[list(RESERVED_TOOL_IDS)] for w in (inp, out) if w is not None]
    return all(a.dtype == b.dtype and a.numpy().tobytes() == b.numpy().tobytes() for a, b in zip(saved, base_rows))


def zero_reserved_grads(model) -> None:
    """ADDENDUM-10 R2: with tied embeddings the output softmax would still move rows 13-16, so their gradient is dropped. The
    embedding has no weight decay and the optimiser is fresh, so a zero gradient leaves the rows exactly as they are."""
    inp, out, _ = embedding_matrices(model)
    for w in (inp, out):
        if w is not None and w.grad is not None:
            w.grad[list(RESERVED_TOOL_IDS)] = 0


# ------------------------------------------------------------------------------------------------------------- printouts
def template_checks(records: list[dict], tk, n: int = 100) -> tuple[bool, str]:
    """P2: round trip on sampled records; every role token string typed into user, result and system text stays text."""
    bad = 0
    for r in sorted(records, key=lambda r: stable_hash("p2", r["id"]))[:n]:
        a = T.render(to_messages(r), tk)
        bad += T.render(T.parse(a.ids, tk), tk).ids != a.ids
    names = special_names()[:19]
    text = " ".join(names)
    spec = {"name": "echo_text", "description": "Echo.", "parameters": {"type": "object", "properties": {}, "required": []}}
    r = T.render([{"role": "system", "content": text, "tools": [spec]}, {"role": "user", "content": text},
                  {"role": "assistant", "tool_call": {"name": "echo_text", "arguments": {}}},
                  {"role": "tool", "content": {"t": text}}, {"role": "assistant", "content": "ok"}], tk)
    special = [i for i in r.ids if i < N_RESERVED]
    expected = [1, 9, 12, 10, 12, 11, 13, 14, 12, 15, 16, 11, 12]
    return bad == 0 and special == expected, f"{bad} round-trip differences; injection control ids {'as expected' if special == expected else special}"


@torch.no_grad()
def packed_check(model, segs: list[P.Segment], device, n: int = 20, max_len: int = 2048) -> float:
    """P4: largest logit difference between packed and unpacked evaluation of n conversations (fp32)."""
    conv = sorted([s for s in segs if s.stratum != "p1"], key=lambda s: stable_hash("p4", s.item_id))[:n]
    was = model.training
    model.eval()
    worst, a = 0.0, 0
    for window in P.pack(list(range(len(conv))), conv, max_len):
        x, _, _, pos, mask = P.batch([window], conv, device, max_len)
        packed, _, _ = model(x, positions=pos, mask=mask)
        start = 0
        for i in window:
            ids = torch.from_numpy(conv[i].ids.astype(np.int64))[None].to(device)
            alone, _, _ = model(ids)
            worst = max(worst, float((packed[0, start:start + ids.shape[1]] - alone[0]).abs().max()))
            start += ids.shape[1]
    model.train(was)
    return worst


def time_micro(model, micro: int, seq_len: int, device, fp16: bool, n: int = 4) -> float:
    """Seconds per forward+backward micro-batch with the document mask (the first one, which compiles, is not timed)."""
    g = torch.Generator().manual_seed(7)
    seg = torch.arange(seq_len)[None].repeat(micro, 1).div(400, rounding_mode="floor").to(device)
    mask = P.block_mask(seg)
    pos = (torch.arange(seq_len) % 400)[None].repeat(micro, 1).to(device)
    ids = torch.randint(N_RESERVED, model.cfg.vocab_size, (micro, seq_len), generator=g).to(device)
    m = torch.ones_like(ids, dtype=torch.bool)
    t0 = 0.0
    for k in range(n + 1):
        with torch.autocast(device.type, dtype=torch.float16, enabled=fp16):
            loss = model(ids, ids, positions=pos, mask=mask, loss_mask=m)[0]
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if k == 0:
            t0 = time.time()
    model.zero_grad(set_to_none=True)
    return (time.time() - t0) / n


def printout(rows: list[tuple[str, bool, str]], out=print) -> bool:
    for pid, ok, detail in rows:
        out(f"  {pid:4s} {'PASS' if ok else 'FAIL'}  {detail}")
    return all(ok for _, ok, _ in rows)


def retire_resume_states(backend, prefix: str, out: Path, delete: bool, uploads_done: bool, log) -> dict:
    """After a finished run (Addendum 2 R4.3): delete and purge all its resume states, only with the explicit flag, only when no upload is
    still in flight and result.json is verified on the hub (the final weights were verified before). Writes storage.json with the
    purged count and bytes of the whole process (R4.7) and the hub's used-storage figure before and after."""
    rep: dict = {"delete_resume_states": delete, "used_bytes_before": backend.used_storage(), "used_bytes_after": None, "deleted": 0}
    if not delete:
        rep["note"] = "deletion not enabled: nothing deleted or purged"
    elif not uploads_done or backend.remote_sha256(prefix + "result.json") != file_sha256(out / "result.json"):
        rep["note"] = "uploads not finished or result.json not verified on the hub: nothing deleted"
    else:
        try:
            rep["deleted"] = len(prune_resume(backend, prefix, 0, log))
            rep["used_bytes_after"] = backend.used_storage()
        except Exception as e:  # noqa: BLE001  (the run itself is complete)
            rep["note"] = f"deletion failed: {type(e).__name__}: {str(e)[:200]}"
    rep.update(purge_ledger(backend).report())
    (out / "storage.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    log({"event": "storage", **rep})
    return rep


# ------------------------------------------------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True, choices=("b2", "b3", "b4", "b3chat"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--mix", required=True, help="directory of the frozen mixture")
    ap.add_argument("--mix-sha", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--heldout", default=None, help="held-out VAL directory (EN and T_clean val loss)")
    ap.add_argument("--seal", default=None)
    ap.add_argument("--seal-sha", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hub-repo", default=None)
    ap.add_argument("--free-gb", type=float, default=None, help="free private hub storage from the human's settings page (required with --hub-repo)")
    ap.add_argument("--delete-resume-states", action="store_true", help="hub deletion of resume states (Addendum 2 R4); only once the human approved it")
    ap.add_argument("--no-resume-upload", action="store_true", help="upload final weights only; a crash loses the run")
    ap.add_argument("--deadline", type=float, default=None, help="epoch seconds at which this session must have stopped")
    ap.add_argument("--bundle-sha", default="")
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None, help="tests only: override the model config of the block")
    ap.add_argument("--base-sha", default=None, help="tests only: override the pinned base sha256")
    ap.add_argument("--bench-model", default=None, help="also time this model (rehearsal: the B3 projection)")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu"))
    return ap.parse_args(argv)


def main(argv=None) -> int:
    from tokenizers import Tokenizer

    t_proc = time.time()
    a = parse_args(argv)
    cfg = load_config(a.config)
    block = cfg["blocks"][a.block]
    stage = block["stage"]
    chat = stage == CHAT_STAGE
    if chat:
        cfg = dict(cfg, step_windows=block.get("step_windows", cfg["step_windows"]), interleave=block.get("interleave", "items"))
    block_hours = block["max_hours"] if chat else cfg["max_block_hours"]
    mname = a.model or block["model"]
    base_sha = a.base_sha or cfg["base"][block["model"]]["sha256"]
    E.load_scorer()                            # sha256 checked before anything runs: dev metrics come from the sealed scorer
    R = Ranks(a.device)
    say = print if R.main else (lambda *x, **k: None)
    cuda = R.device.type == "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def log(rec: dict):
        if R.main:
            with open(out / "log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(rec, t=round(time.time(), 1))) + "\n")

    mix = Path(a.mix)
    man = json.loads((mix / "manifest.json").read_text(encoding="utf-8"))
    if file_sha256(mix / "manifest.json") != a.mix_sha or any(file_sha256(mix / f) != v["sha256"] for f, v in man["files"].items() if (mix / f).is_file()):
        say("STOP: the mixture on disk is not the frozen one named in the settings")
        return EXIT_PRELAUNCH
    if chat and (man.get("block") != "mix_c5" or set(man.get("content", {})) != {"mixture.jsonl.gz", "replay.npz"}):
        say("STOP: the chat-only block trains on mix_c5 only")
        return EXIT_PRELAUNCH
    if any(content_sha(mix / f) != v for f, v in man.get("content", {}).items()):
        say("STOP: the content of the mixture files differs from the manifest")
        return EXIT_PRELAUNCH
    report = json.loads((mix / "build_report.json").read_text(encoding="utf-8"))
    records = read_jsonl(mix / "mixture.jsonl.gz")
    dev = read_jsonl(mix / "dev.jsonl.gz")
    dev_chat = read_jsonl(mix / "dev_chat.jsonl.gz")
    replay = np.load(mix / "replay.npz")
    tk = Tokenizer.from_file(a.tokenizer)
    T.check_tokenizer(tk)

    model = load_milestone(a.base, base_sha, mname if "." not in mname else load_model_config(mname), device=R.device)     # P1
    mcfg = model.cfg
    base_rows = frozen_rows(model) if chat else None
    val = None
    if a.heldout:
        from drago_train.val_eval import ValEvaluator
        main_cfg = yaml.safe_load((ROOT / "configs/train/main_d138.yaml").read_text(encoding="utf-8"))["heldout_exclude_sites"]
        excl = ROOT / main_cfg["path"]
        if hashlib.sha256(excl.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != main_cfg["sha256"]:
            say("STOP: the religious-site list differs from the pinned one")
            return EXIT_PRELAUNCH
        val = ValEvaluator(a.heldout, window=cfg["seq_len"], exclude_sites=excl)
    ac = torch.float16 if cuda else None

    def val_losses() -> dict:
        if val is None:
            return {}
        v = val(model.eval(), R.device, R.rank, R.world, ac)
        model.train()
        return {k: v[k] for k in ("EN", "T_clean", "F")}

    prefix = f"train/sft-rfc0005-{a.run}/"
    backend = None
    if a.hub_repo and R.main:
        backend = SftBackend(a.hub_repo)
    from drago_train.ckpt import CheckpointManager
    resume_uploads = not a.no_resume_upload
    uploader = SftUploader(backend, prefix, log, delete_resume=a.delete_resume_states, resume_uploads=resume_uploads,
                           deadline=a.deadline) if backend else None
    ckpt = CheckpointManager(out / "checkpoints", 2, uploader, log) if R.main else None
    if a.hub_repo and R.main:
        from drago_train.hubio import HfReader, restore_latest_checkpoint
        restore_latest_checkpoint(ResumeReader(HfReader(a.hub_repo), prefix), prefix, out / "checkpoints")
    if R.world > 1:
        dist.barrier()                           # rank 0 has fetched the checkpoint; every rank of this machine reads it from disk
    reader = ckpt or (CheckpointManager(out / "checkpoints", 2) if (out / "checkpoints").is_dir() else None)
    found = reader.load_latest() if reader else None
    state = found[1] if found else None
    if state:
        if state["identity"] != [a.run, a.lr, a.seed, a.mix_sha, base_sha]:
            say("STOP: the checkpoint belongs to other settings (run, lr, seed, mixture or base)")
            return EXIT_PRELAUNCH
        base_val, reinit = state["base_val"], state["reinit"]
        model.load_state_dict(found[0])
    else:
        base_val = val_losses()
        reinit = reinit_special_rows(model, a.seed, ids=block["reinit_ids"]) if chat else reinit_special_rows(model, a.seed)
    model.train()

    t_data = time.time()
    segs, epochs = build_schedule(records, replay, tk, a.seed, cfg)
    step_windows = cfg["step_windows"]
    micro = cfg["micro_windows"]
    if step_windows % (micro * R.world):
        raise ValueError("step_windows must be divisible by micro_windows x world")
    steps = steps_of(epochs, step_windows)
    total = len(steps)
    all_windows = [w for s in steps for w in s]
    n_windows = [len(e) for e in epochs]
    fill = [round(P.fill_ratio(e, segs, cfg["seq_len"]), 4) for e in epochs]
    say(f"[data] {len(records)} conversations, {sum(s.stratum == 'p1' for s in segs)} replay pieces, {total} steps ({time.time() - t_data:.0f} s); "
        f"windows per epoch {n_windows}, fill ratio {fill}")

    p4 = packed_check(model, segs, R.device, max_len=cfg["seq_len"])        # before compile: it uses many sequence lengths

    # execution mode
    compiled = False
    probe_s = None
    if cuda and cfg["compile"]:
        try:
            model.compile(backend="inductor")
            probe_s = time_micro(model, micro, cfg["seq_len"], R.device, True)
            compiled = True
        except Exception as e:  # noqa: BLE001
            model._compiled_call_impl = None
            model.zero_grad(set_to_none=True)
            say(f"[train] compile failed, running eager: {type(e).__name__}: {str(e)[:200]}")
    if probe_s is None:
        probe_s = time_micro(model, micro, cfg["seq_len"], R.device, cuda, n=4 if cuda else 1)

    # ---- printouts -------------------------------------------------------------------------------------------------------
    elapsed = state["elapsed"] if state else 0.0
    accum = step_windows // (micro * R.world)
    projected = total * accum * probe_s / 3600 * 1.08 + 0.25            # +8% optimiser and 0.25 h evaluation
    n_runs = len(block.get("runs", block.get("seeds", [])))
    bench = None
    if a.bench_model and R.main:
        big = build_model(load_model_config(a.bench_model), 0).to(R.device).train()
        t138 = time_micro(big, micro, cfg["seq_len"], R.device, cuda)
        run_h = total * accum * t138 / 3600 * 1.08 + 0.25
        bench = {"model": a.bench_model, "tokens_per_s": round(step_windows * cfg["seq_len"] / (accum * t138)), "run_h": round(run_h, 3),
                 "b3_block_h": round(3 * run_h + 0.2, 3), "mode": "eager"}
        del big
    quarter_ok, quarters = P.quarter_check(all_windows, segs, step_windows)
    views = P.view_counts([w for e in epochs for w in e], segs)
    conv_ids = [r["id"] for r in records if r["stratum"] in TWI_STRATA]
    dup_left = unique_twi_targets({s: [r for r in records if r["stratum"] == s] for s in TWI_STRATA}, tk)
    p2_ok, p2 = template_checks(records, tk)
    p3 = P.role_target_check(segs)
    p11_ok, p11 = True, f"ids {reinit['ids']} re-initialised, seed {reinit['seed']}, tied={reinit['tied']}"
    if chat:
        same = all(torch.equal(a_, b_) for a_, b_ in zip(frozen_rows(model), base_rows))
        p11_ok = same and reinit["ids"] == [9, 10, 11, 12]
        p11 += f"; ids {list(RESERVED_TOOL_IDS)} bit-identical to base and untrained: {same}"
    storage_ok, storage = True, "hub storage not used"
    if a.hub_repo or a.free_gb is not None:
        if a.free_gb is None:
            storage_ok, storage = False, "no free-storage figure (--free-gb)"
        else:
            params = sum(p.numel() for p in model.parameters())
            freed = False                                   # deleted states count as freed only once a purge has worked (R4.7)
            if a.delete_resume_states and backend:
                from drago_train.hubio import HfReader
                freed = purge_proven(backend, HfReader(a.hub_repo), out / "prior_storage")
            freed = bool(R.sum(float(freed))[0] > 0)        # rank 0 reads the hub; every rank must decide alike
            peak = lambda up: projected_peak_gb(params, projected, cfg["ckpt_interval_s"], n_runs, freed, up)
            if a.block == "b4" and resume_uploads and not storage_check(a.free_gb, peak(True)):
                resume_uploads = False                  # Addendum 2 R4.8: B4 runs with resume uploads off rather than break the floor
                if uploader:
                    uploader.resume_uploads = False
            storage_ok = storage_check(a.free_gb, peak(resume_uploads))
            storage = (f"block uploads peak {peak(resume_uploads):.1f} GB + {FREE_FLOOR_GB:.0f} GB floor vs {a.free_gb:.1f} GB free; "
                       f"resume uploads {'on' if resume_uploads else 'OFF'}, resume deletion {'on' if a.delete_resume_states else 'OFF'}, "
                       f"deleted states counted as {'freed (earlier purge worked)' if freed else 'kept (no successful purge on record)'}")
    seal_ok = bool(a.seal and a.seal_sha and Path(a.seal).is_file() and file_sha256(a.seal) == a.seal_sha)
    rows = [("P1", True, f"base sha256 {base_sha}; pretraining z-loss coefficient {mcfg.z_loss} on target tokens (reported losses are cross-entropy only)"),
            ("P2", p2_ok, f"{p2}; code bundle {a.bundle_sha or '(not from a notebook)'}"),
            ("P3", p3["ok"], f"targets by role {p3['targets_by_role']} of tokens {p3['tokens_by_role']} ({p3['sampled']} conversations)"),
            ("P4", p4 <= P4_TOLERANCE, f"packed vs unpacked max logit difference {p4:.2e}"),
            ("P5", quarter_ok and not report["failures"], f"shares {({s: v['share'] for s, v in quarters.items()})}; quarter check {'ok' if quarter_ok else quarters}"),
            ("P6", all(views[i] <= 2 for i in conv_ids) and max(views.values()) <= 2 and dup_left == 0, f"max views {max(views.values())}; repeated Twi/CS targets {dup_left}"),
            ("P7", report["residual_hits"] == 0 and bool(report["sft_lists"]), f"residual hits {report['residual_hits']}; SFT lists {report['sft_lists']}; gaps {report.get('decontam_gaps')}"),
            ("P8", report["mt_mode"] in ("FULL", "USER_ONLY") and report["rated_excluded"] == 200, f"MT mode {report['mt_mode']}; rated items excluded {report['rated_excluded']}"),
            ("P9", all(r.get("provenance", {}).get("licence") for r in records), f"sources {sorted(report['provenance'])}"),
            ("P10", projected < cfg["max_run_hours"] and n_runs * projected < block_hours and storage_ok,
             f"projected {projected:.2f} h per run, {n_runs * projected:.2f} h for the block ({'compiled' if compiled else 'eager'}), "
             f"{sum(n_windows)} packed windows; {storage}"),
            ("P11", p11_ok, p11),
            ("P12", seal_ok, f"seal record {'matches ' + a.seal_sha[:12] if seal_ok else 'missing or different'}")]
    say("==== RFC-0005 pre-launch ====")
    ok = printout(rows, say)
    ok = bool(R.sum(float(ok))[0] == R.world)
    log({"event": "prelaunch", "rows": rows})
    if not ok:
        say("A pre-launch check FAILED: the run does not start. There is no override.")
        return EXIT_PRELAUNCH

    drawn = drawn_pieces(segs)                  # the same pieces for every run
    dev_segs = {} if chat else {g: [P.conversation_segment(r, tk) for r in dev if r.get("lang", "en") == g]     # ADDENDUM-10: unscored
                                for g in ("en", "twi", "cs")}

    def checkpoint_losses() -> dict:
        v = val_losses()
        for name, part in [(f"dev_{g}", s) for g, s in dev_segs.items()] + list(drawn.items()):
            nll, n = E.masked_nll(model, part[R.rank::R.world], R.device, micro, cfg["seq_len"]) if part[R.rank::R.world] else (0.0, 0)
            nll, n = R.sum(nll, n)
            v[name] = round(nll / max(1.0, n), 5)
        return v

    ddp = model
    if R.world > 1:
        ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[R.ctx.local_rank])
    opt = build_optimizer(model, a.lr, cfg["betas"], cfg["eps"], cfg["weight_decay"], fused=cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    start, skipped, history, losses = 0, 0, {}, []
    if state:
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start, skipped, history, losses = state["step"], state["skipped"], state["history"], state["losses"]
        say(f"[train] resumed at step {start}/{total}")
    seen = P.view_counts([w for s in steps[:start] for w in s], segs)
    marks = {max(1, math.ceil(f * total)): f for f in LOG_FRACS}
    t_train, last_ckpt, step_s, n_tok = time.time(), time.time(), 0.0, 0

    def save(step: int, upload: bool = True):
        if R.main:
            ckpt.save(step, model.state_dict(), {"identity": [a.run, a.lr, a.seed, a.mix_sha, base_sha], "optimizer": opt.state_dict(),
                                                 "scaler": scaler.state_dict(), "step": step, "skipped": skipped, "history": history,
                                                 "losses": losses, "base_val": base_val, "reinit": reinit,
                                                 "elapsed": elapsed + time.time() - t_proc}, {"run": a.run}, upload=upload)

    def finish_uploads() -> bool:
        if not uploader:
            return True
        uploader.retry_failed()
        return uploader.drain(600)

    for step in range(start, total):
        t0 = time.time()
        # both ranks must take the same decision
        over_run = R.sum(float(elapsed + t0 - t_proc + step_s > cfg["max_run_hours"] * 3600))[0] > 0
        over_session = R.sum(float(bool(a.deadline) and t0 + step_s + 420 > a.deadline))[0] > 0
        if over_run or over_session:
            say(f"SELF-STOP at step {step}/{total}: {'run over its time limit' if over_run else 'session deadline'}")
            save(step)
            finish_uploads()
            return EXIT_RUN_LIMIT if over_run else EXIT_SESSION
        windows = steps[step]
        seen.update(segs[i].item_id for w in windows for i in w)
        if any(seen[segs[i].item_id] > 2 for w in windows for i in w):
            say("STOP: an item would be seen more than 2 times")
            return EXIT_HEALTH
        n_step = sum(int(segs[i].mask[1:].sum()) for w in windows for i in w)
        lr = lr_at(step, total, a.lr, cfg["warmup_frac"], cfg["warmup_frac"], cfg["final_lr_frac"])
        for g in opt.param_groups:
            g["lr"] = lr
        mine = windows[R.rank::R.world]
        part = 0.0
        for k in range(0, len(mine), micro):
            x, y, m, pos, mask = P.batch(mine[k:k + micro], segs, R.device, cfg["seq_len"])
            sync = k + micro >= len(mine) or R.world == 1
            ctx = ddp.no_sync() if not sync else torch.enable_grad()
            with ctx:
                with torch.autocast(R.device.type, dtype=torch.float16, enabled=cuda):
                    loss, ce, _ = ddp(x, y, positions=pos, mask=mask, loss_mask=m)
                n = int(m.sum())
                scaler.scale(loss * (n / max(1, n_step)) * R.world).backward()
            part += float(ce.detach()) * n
        step_loss = R.sum(part)[0] / max(1, n_step)
        if not math.isfinite(step_loss):
            say(f"STOP: non-finite loss at step {step}")
            return EXIT_HEALTH
        scaler.unscale_(opt)
        if chat:
            zero_reserved_grads(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if chat:
            restore_reserved_rows(model, base_rows)
        skipped += int(cuda and scaler.get_scale() < before)
        opt.zero_grad(set_to_none=True)
        losses.append(round(step_loss, 5))
        if skipped > cfg["max_skipped_share"] * total:
            say(f"STOP: {skipped} fp16-skipped steps, over {cfg['max_skipped_share']:.0%} of {total}; call debug-specialist")
            return EXIT_HEALTH
        step_s = time.time() - t0
        n_tok += step_windows * cfg["seq_len"]
        if step % 20 == 0 or step + 1 == total:
            rec = {"step": step + 1, "loss": step_loss, "lr": lr, "skipped": skipped, "tokens_per_s": round(step_windows * cfg["seq_len"] / step_s)}
            say(f"[train] {rec}")
            log(rec)
        if step + 1 in marks:
            history[str(marks[step + 1])] = checkpoint_losses()
            say(f"[losses {int(marks[step + 1] * 100)}%] {history[str(marks[step + 1])]}")
            log({"event": "losses", "frac": marks[step + 1], **history[str(marks[step + 1])]})
        if R.sum(float(time.time() - last_ckpt > cfg["ckpt_interval_s"]))[0] > 0:
            save(step + 1)
            last_ckpt = time.time()

    save(total, upload=False)                 # the final weights are uploaded below
    train_s = time.time() - t_train

    # ---- final weights ---------------------------------------------------------------------------------------------------
    final_sha, rows_same = None, None
    if R.main:
        from safetensors.torch import save_file
        (out / "final").mkdir(exist_ok=True)
        final = out / "final" / "model.safetensors"
        save_file({k: v.detach().cpu().float().contiguous() for k, v in model.state_dict().items()}, str(final))
        final_sha = file_sha256(final)
        if chat:
            rows_same = reserved_rows_identical(final, base_rows, model)
            say(f"  P11 (final checkpoint) {'PASS' if rows_same else 'FAIL: this run is not eligible'}  "
                f"ids {list(RESERVED_TOOL_IDS)} byte-identical to base: {rows_same}")
        if backend:
            backend.put_file(final, f"{prefix}final/model.safetensors")
            if backend.remote_sha256(f"{prefix}final/model.safetensors") != final_sha:
                raise RuntimeError("final upload: remote sha256 differs from the local file")
        say(f"[final] weights sha256 {final_sha}")

    model.eval()
    tie = None
    if stage == "rehearsal":                  # Addendum 2 R3 (j): the batched decoder against the pinned one
        if R.main:
            tie = E.tie_test(model, E.tie_prompts(dev, tk), CHAT_STOP_IDS, CHAT_SUPPRESSED_IDS)
            say(f"[decoder tie test] {json.dumps(tie)}")
            log({"event": "decoder_tie_test", **tie})
        if R.sum(float(bool(tie) and not tie["ok"]))[0] > 0:
            say(f"STOP: batched_greedy differs from generate_chat with a logit gap over {E.TIE_GAP}: a bug, not a tie")
            return EXIT_HEALTH
    if chat:            # ADDENDUM-10 R3: no tool dev scoring; the B2-c check on the 50 dev chat prompts with B2's per-item seeds
        eot = E.chat_end_of_turn(model, tk, dev_chat, block["eot_seed"]) if R.main else None
        if R.main:
            say(f"[dev chat] end-of-turn within 256 on {eot['ended']}/{eot['n']} prompts")
            log({"event": "end_of_turn", **eot})
        dev_rows, dev_metrics = [], {"end_of_turn": eot}
    else:
        dev_rows = R.gather(E.run_dev(model, tk, dev[R.rank::R.world]))
        dev_metrics = E.metrics(dev_rows)
    result = {"run": a.run, "block": a.block, "lr": a.lr, "seed": a.seed, "model": mname, "base_sha256": base_sha, "final_sha256": final_sha,
              "mix_manifest_sha256": a.mix_sha, "bundle_sha256": a.bundle_sha, "steps": total, "skipped_steps": skipped,
              "compiled": compiled, "train_hours": round((elapsed + time.time() - t_proc) / 3600, 3),
              "tokens_per_s": round(n_tok / max(1.0, train_s)), "base_val": base_val, "history": history, "dev": dev_metrics,
              "reinit": reinit, "harness_sha256": E.harness_shas(), "projection_138m": bench,
              "z_loss": mcfg.z_loss, "reported_loss": "cross-entropy only", "windows_per_epoch": n_windows, "fill_ratio": fill,
              "decoder_tie_test": tie, "resume_uploads": resume_uploads, "delete_resume_states": a.delete_resume_states,
              "prelaunch": [list(r) for r in rows]}
    final_val = history.get("1.0", {})
    result["val_rise"] = {k: round(final_val[k] / base_val[k] - 1, 5) for k in ("EN", "T_clean") if k in base_val and k in final_val}
    if chat:
        result.update(end_of_turn=dev_metrics["end_of_turn"], reserved_rows_bit_identical=rows_same, step_windows=step_windows)

    if stage == "rehearsal" and R.main:
        eot = E.chat_end_of_turn(model, tk, dev_chat, a.seed)
        conv = sorted([s for s in segs if s.stratum != "p1"], key=lambda s: stable_hash("s1-loss", s.item_id))[:20]
        gpu_nll, n = E.masked_nll(model, conv, R.device, 1, cfg["seq_len"])
        model._compiled_call_impl = None          # training is over; a compiled wrapper does not copy
        cpu_model = copy.deepcopy(model)
        cpu_nll, _ = E.masked_nll(cpu_model.to("cpu"), conv, torch.device("cpu"), 1, cfg["seq_len"])
        diff = abs(cpu_nll - gpu_nll) / max(1e-9, gpu_nll)
        tenth = max(1, total // 10)
        falling = float(np.mean(losses[-tenth:])) < float(np.mean(losses[:tenth]))
        b3_h = bench["b3_block_h"] if bench else None
        passes = [("B2-a", all(r[1] for r in rows if r[0] != "P12"), "printouts P1-P11"),
                  ("B2-b", all(map(math.isfinite, losses)) and skipped < cfg["max_skipped_share"] * total and falling,
                   f"finite loss, {skipped} skipped of {total}, assistant loss {np.mean(losses[:tenth]):.3f} -> {np.mean(losses[-tenth:]):.3f}"),
                  ("B2-c", eot["rate"] >= 0.95 and eot["n"] == 50, f"end-of-turn on {eot['ended']}/{eot['n']} dev chat prompts"),
                  ("B2-d", (dev_metrics["pooled"]["valid_call_rate"] or 0) >= 0.5, f"dev valid-call rate {dev_metrics['pooled']['valid_call_rate']}"),
                  ("B2-e", diff <= 0.01, f"CPU vs GPU loss on {len(conv)} conversations: relative difference {diff:.2e}"),
                  ("B2-f", b3_h is not None and b3_h < cfg["max_block_hours"], f"B3 projection {b3_h} h at {bench['tokens_per_s'] if bench else None} tok/s")]
        say("==== RFC-0005 section 7 pass conditions ====")
        result["rehearsal_pass"] = printout(passes, say)
        result["rehearsal"] = [list(p) for p in passes]
        result["end_of_turn"], result["cpu_gpu_rel_diff"] = eot, diff

    if R.main:
        (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (out / "dev_rows.json").write_text(json.dumps(dev_rows), encoding="utf-8")
        say(f"[dev] {json.dumps(dev_metrics)}")
        drained = finish_uploads()
        if backend:
            for f in ("log.jsonl", "dev_rows.json", "result.json"):
                backend.put_file(out / f, prefix + f)
            storage = retire_resume_states(backend, prefix, out, a.delete_resume_states, drained and final_sha is not None, log)
            say(f"[storage] {json.dumps(storage)}")
            backend.put_file(out / "storage.json", prefix + "storage.json")
    if R.world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())

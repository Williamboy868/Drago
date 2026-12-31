"""RFC-0006 2.2: the trainer of the English-reply chat block, one process per GPU under torchrun. It is `drago_sft.train.main` reduced to the
chat-only path (that file is in the RFC-0005 code bundle and is not edited), plus the language-ID row, the 2.3 dev generations and the
descriptive lines. Every helper (schedule, packing, frozen rows, printouts, upload) is the RFC-0005 code.

Exit codes: 0 done, 3 pre-launch FAIL, 4 health stop, 5 session time stop (run again to resume), 6 run over its time limit."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from drago_model.generate import load_milestone
from drago_model.config import load_model_config
from drago_train.optim import build_optimizer, lr_at

from drago_sft import evaluate as E
from drago_sft import packing as P
from drago_sft import template as T
from drago_sft.assemble import TWI_STRATA
from drago_sft.data.common import file_sha256, read_jsonl
from drago_sft.hubstore import FREE_FLOOR_GB, ResumeReader, SftBackend, SftUploader, projected_peak_gb, purge_proven, storage_check
from drago_sft.mix_c5 import content_sha
from drago_sft.reinit import reinit_special_rows
from drago_sft.train import (EXIT_HEALTH, EXIT_PRELAUNCH, EXIT_RUN_LIMIT, EXIT_SESSION, LOG_FRACS, RESERVED_TOOL_IDS, ROOT, P4_TOLERANCE,
                             Ranks, build_schedule, drawn_pieces, frozen_rows, load_config, packed_check, printout, reserved_rows_identical,
                             restore_reserved_rows, retire_resume_states, steps_of, template_checks, time_micro,
                             zero_reserved_grads)

from . import dev as D
from .mix_r6 import CONFIG, duplicate_targets


# ------------------------------------------------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", default="r6", choices=("r6",))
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
    ap.add_argument("--device", default="auto", choices=("auto", "cpu"))
    return ap.parse_args(argv)


def main(argv=None) -> int:
    from tokenizers import Tokenizer

    t_proc = time.time()
    a = parse_args(argv)
    cfg = load_config(a.config or CONFIG)
    block = cfg["blocks"][a.block]
    cfg = dict(cfg, step_windows=block["step_windows"], interleave=block["interleave"], max_run_hours=block["max_run_hours"])
    block_hours = block["max_hours"]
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
    if man.get("block") != "mix_r6" or set(man.get("content", {})) != {"mixture.jsonl.gz", "replay.npz", "dev_chat.jsonl.gz"}:
        say("STOP: this block trains on mix_r6 only")
        return EXIT_PRELAUNCH
    if any(content_sha(mix / f) != v for f, v in man.get("content", {}).items()):
        say("STOP: the content of the mixture files differs from the manifest")
        return EXIT_PRELAUNCH
    report = json.loads((mix / "build_report.json").read_text(encoding="utf-8"))
    records = read_jsonl(mix / "mixture.jsonl.gz")
    dev_chat = read_jsonl(mix / "dev_chat.jsonl.gz")
    replay = np.load(mix / "replay.npz")
    tk = Tokenizer.from_file(a.tokenizer)
    T.check_tokenizer(tk)

    model = load_milestone(a.base, base_sha, mname if "." not in mname else load_model_config(mname), device=R.device)     # P1
    mcfg = model.cfg
    base_rows = frozen_rows(model)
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
        reinit = reinit_special_rows(model, a.seed, ids=block["reinit_ids"])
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
    n_runs = len(block["runs"])
    quarter_ok, quarters = P.quarter_check(all_windows, segs, step_windows)
    views = P.view_counts([w for e in epochs for w in e], segs)
    conv_ids = [r["id"] for r in records if r["stratum"] in TWI_STRATA]
    dup_left = duplicate_targets(records, tk, report["unique_scope"])        # RFC-0006: the targets are English
    p2_ok, p2 = template_checks(records, tk)
    p3 = P.role_target_check(segs)
    p11_ok, p11 = True, f"ids {reinit['ids']} re-initialised, seed {reinit['seed']}, tied={reinit['tied']}"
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
            ("P6", all(views[i] <= 2 for i in conv_ids) and max(views.values()) <= 2 and dup_left == 0, f"max views {max(views.values())}; repeated EN targets {dup_left} (scope {report['unique_scope']})"),
            ("P7", report["residual_hits"] == 0 and bool(report["sft_lists"]), f"residual hits {report['residual_hits']}; SFT lists {report['sft_lists']}; gaps {report.get('decontam_gaps')}"),
            ("P8", report["mt_mode"] in ("FULL", "USER_ONLY") and report["rated_excluded"] == 200, f"MT mode {report['mt_mode']}; rated items excluded {report['rated_excluded']}"),
            ("P9", all(r.get("provenance", {}).get("licence") for r in records), f"sources {sorted(report['provenance'])}"),
            ("P10", projected < cfg["max_run_hours"] and n_runs * projected < block_hours and storage_ok,
             f"projected {projected:.2f} h per run, {n_runs * projected:.2f} h for the block ({'compiled' if compiled else 'eager'}), "
             f"{sum(n_windows)} packed windows; {storage}"),
            ("P11", p11_ok, p11),
            ("P12", seal_ok, f"seal record {'matches ' + a.seal_sha[:12] if seal_ok else 'missing or different'}")]
    lang, lid_ok, lid_note = None, True, "checked on rank 0"      # the dev rule needs it: it must work before anything is trained
    if R.main:
        lang = D.ReplyLanguage()
        lid_ok, lid_note = lang.self_test()
    rows.append(("LID", lid_ok, f"reply language-ID {lid_note}"))
    say("==== RFC-0006 pre-launch ====")
    ok = printout(rows, say)
    ok = bool(R.sum(float(ok))[0] == R.world)
    log({"event": "prelaunch", "rows": rows})
    if not ok:
        say("A pre-launch check FAILED: the run does not start. There is no override.")
        return EXIT_PRELAUNCH

    drawn = drawn_pieces(segs)                  # the same pieces for every run
    def checkpoint_losses() -> dict:
        v = val_losses()
        for name, part in drawn.items():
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
        zero_reserved_grads(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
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
        rows_same = reserved_rows_identical(final, base_rows, model)
        say(f"  P11 (final checkpoint) {'PASS' if rows_same else 'FAIL: this run is not eligible'}  "
            f"ids {list(RESERVED_TOOL_IDS)} byte-identical to base: {rows_same}")
        if backend:
            backend.put_file(final, f"{prefix}final/model.safetensors")
            if backend.remote_sha256(f"{prefix}final/model.safetensors") != final_sha:
                raise RuntimeError("final upload: remote sha256 differs from the local file")
        say(f"[final] weights sha256 {final_sha}")

    model.eval()
    p_end = None
    if R.main:
        eot, chat_rows = D.chat_dev(model, tk, dev_chat, block["eot_seed"], lang)
        (out / "dev_chat_rows.json").write_text(json.dumps(chat_rows, ensure_ascii=False), encoding="utf-8")
        say(f"[dev chat] end-of-turn within 256 on {eot['ended']}/{eot['n']} prompts, by prompt language {eot['by_prompt_lang']}")
        say(f"[dev chat] Twi-prompt replies classed English {eot['twi_replies_english']}/{eot['twi_prompts']}: {eot['twi_reply_langs']}")
        say(f"[dev chat] language-ID settings {json.dumps(eot['lid_settings'])}")
        if val is not None:
            p_end = D.mean_end_turn_prob(model, val.groups["en_s3"], R.device, cfg["seq_len"], autocast_dtype=ac)
            say(f"[descriptive] mean p(<|end_turn|>) on EN validation text {p_end}")
        log({"event": "end_of_turn", **eot, "p_end_turn_en_val": p_end})
    else:
        eot = None
    dev_metrics = {"end_of_turn": eot}
    result = {"run": a.run, "block": a.block, "lr": a.lr, "seed": a.seed, "model": mname, "base_sha256": base_sha, "final_sha256": final_sha,
              "mix_manifest_sha256": a.mix_sha, "bundle_sha256": a.bundle_sha, "steps": total, "skipped_steps": skipped,
              "compiled": compiled, "train_hours": round((elapsed + time.time() - t_proc) / 3600, 3),
              "tokens_per_s": round(n_tok / max(1.0, train_s)), "base_val": base_val, "history": history, "dev": dev_metrics,
              "reinit": reinit, "harness_sha256": E.harness_shas(),
              "z_loss": mcfg.z_loss, "reported_loss": "cross-entropy only", "windows_per_epoch": n_windows, "fill_ratio": fill,
              "resume_uploads": resume_uploads, "delete_resume_states": a.delete_resume_states,
              "prelaunch": [list(r) for r in rows]}
    final_val = history.get("1.0", {})
    result["val_rise"] = {k: round(final_val[k] / base_val[k] - 1, 5) for k in ("EN", "T_clean") if k in base_val and k in final_val}
    result.update(end_of_turn=dev_metrics["end_of_turn"], reserved_rows_bit_identical=rows_same, step_windows=step_windows,
                  p_end_turn_en_val=p_end)

    if R.main:
        (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        say(f"[dev] {json.dumps(dev_metrics)}")
        drained = finish_uploads()
        if backend:
            for f in ("log.jsonl", "dev_chat_rows.json", "result.json"):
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

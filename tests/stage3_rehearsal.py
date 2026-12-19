"""Offline rehearsal of the Kaggle Stage 3 notebook. RUN THIS BEFORE EVERY KAGGLE ATTEMPT:

    uv run --no-sync python tests/stage3_rehearsal.py                                              # synthetic corpus, about 5 min
    uv run --no-sync python tests/stage3_rehearsal.py --real D:/drago_work/s1dl/shards/s1          # real Akan shards + real val files, tokenizer v0 vocabulary
    uv run --no-sync python tests/stage3_rehearsal.py --phase LR                                   # one S3-LR run on ALL shards (strict path) after the smoke
    uv run --no-sync python tests/stage3_rehearsal.py --bundle dist/drago_train_bundle.zip         # the zip that will be uploaded, instead of a fresh build

What it does. It executes the code cells of notebooks/kaggle_stage3.ipynb, unchanged except for the settings a user edits and the /kaggle/input path, in a
separate process (the "kernel"), against a code bundle and a directory that plays the private hub. Corpus: the 253 real s1 training shard names, stratum names and
attributes (tests/fixtures/s1_train_shards.json); strata under 5,000 tokens keep their real sizes, the others are scaled down. Skip list: the 87 pinned entries,
same shards, document indices remapped into the scaled shards.
What differs from Kaggle (all in the REHEARSAL copy of the bundle, never in dist/):
  - configs/model/rehearsal.yaml (1 layer, d32) replaces p48 in stage3_dp.yaml; s3_lr.tokens is the rehearsal size; nothing else in that file changes;
  - the skip list, its two pinned sha256 constants and (synthetic mode) the near-duplicate list are those of the scaled corpus;
  - src/huggingface_hub is tests/stage3_fake_hf.py, so HfReader and HfHubBackend run as they are, up to the library call;
  - `torch.distributed.run` cannot start on this Windows wheel (no libuv): the harness starts the worker processes itself with the environment torchrun sets
    (RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT), gloo backend; elsewhere the real launcher runs.
NOT covered, see NOT_COVERED. The test suite runs the synthetic mode (tests/test_stage3_rehearsal.py)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "fixtures" / "s1_train_shards.json"
GLOBAL_BATCH = 131_072
NOT_COVERED = ["fp16 autocast, GradScaler, loss-scale skips (CPU runs fp32)", "CUDA memory at the real micro-batch with p48, in training and in the val evaluation",
               "NCCL, the fused AdamW, sm75 kernels", "the Kaggle image's own torch / numpy / huggingface_hub versions and Linux",
               "torch.distributed.run itself (the Windows wheel has no libuv; workers are started with the same environment)",
               "the real hub: token, permissions, rate limits, latency, commit conflicts, LFS", "p48 size, real English shards, real step count, throughput, disk use, session limits"]


# ---------------------------------------------------------------------------------------------------------------- preparation (its own process)
def _lens(n_tok: int, n_docs: int) -> list[int]:
    ln = [max(3, n_tok // n_docs)] * n_docs
    ln[-1] = n_tok - sum(ln[:-1])
    return ln


def build_train(dst: Path, real: Path | None, vocab: int, cap_en: int, cap_akan: int) -> dict:
    import numpy as np
    import s1_counts
    from drago_train import shards
    dst.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = json.loads(FIXTURE.read_text(encoding="utf-8"))["shards"]
    total: dict[str, int] = {}
    for _, st, n, _, _ in rows:
        total[st] = total.get(st, 0) + n
    real_man = {s["file"]: s for s in json.loads((real / "train" / "manifest.json").read_text(encoding="utf-8"))["shards"]} if real else {}
    out, strata = [], {}
    for f, st, n_tok, n_docs, df in rows:
        strata[st] = s1_counts.attrs_of(st)
        if real and st.startswith("akan."):
            shutil.copyfile(real / "train" / f, dst / f), shutil.copyfile(real / "train" / df, dst / df)
            out.append(real_man[f])
            continue
        n = n_tok if total[st] < 5000 else min(n_tok, cap_en if st.startswith("en.") else cap_akan)
        nd = max(1, min(n_docs, n // 100 if n >= 5000 else n_docs, n // 3))
        lens = _lens(n, nd)
        arr = rng.integers(512, vocab, n).astype(np.int64)
        ends = np.cumsum(lens)
        arr[ends - 1], arr[ends - np.array(lens)] = 2, 1
        sha, nt = shards.write_shard(dst / f, arr)
        dsha, ndw = shards.write_docs_index(dst / df, lens, [shards.doc_key(f"{f}-{i}") for i in range(nd)])
        out.append({"docs_file": df, "docs_sha256": dsha, "file": f, "n_docs": ndw, "n_tokens": nt, "sha256": sha, "split": "train", "stratum": st})
    return shards.write_manifest(dst, out, vocab, tokenizer_sha256="rehearsal", strata=strata)


def build_heldout(dst: Path, real: Path | None) -> dict | None:
    """Val files only: the manifest lists test files, the fake hub does not have them, so any request for one fails. Returns the near-duplicate list (synthetic mode)."""
    if real:
        dst.mkdir(parents=True)
        shutil.copyfile(real / "heldout" / "manifest.json", dst / "manifest.json")
        shutil.copytree(real / "heldout" / "val", dst / "val")
        return None
    from test_heldout_dedupe import write_heldout
    from test_stage3_campaign import tok_doc
    files = {}
    for sp, base in (("val", 100), ("test", 900)):
        en = dict(tier="na", register="na", variety="unknown")
        files[f"{sp}/c_fineweb_edu_s3/a.u16"] = [tok_doc(base + i, n, source="c_fineweb_edu_s3", **en) for i, n in enumerate((5000, 800, 300))]
        files[f"{sp}/c_fineweb_edu_s2/a.u16"] = [tok_doc(base + 10 + i, 700, source="c_fineweb_edu_s2", **en) for i in range(3)]
        files[f"{sp}/fineweb2_twi/a.u16"] = [tok_doc(base + 20 + i, 600) for i in range(3)] + [tok_doc(base + 30, 500, domain="religious")]
        files[f"{sp}/fineweb2_fat/a.u16"] = [tok_doc(base + 40 + i, 900, source="fineweb2_fat", variety="fante") for i in range(2)]
    write_heldout(dst, files)
    shutil.rmtree(dst / "test")
    return {"note": "rehearsal", "manifest_sha256": hashlib.sha256((dst / "manifest.json").read_bytes()).hexdigest(),
            "drops": [{"id": "R1", "locator": "val/fineweb2_twi/a.u16@600", "n_tokens": 600}, {"id": "R2", "locator": "test/fineweb2_twi/a.u16@0", "n_tokens": 600}]}


def remap_skip_list(src: Path, man: dict, manifest_sha: str) -> bytes:
    """The real list's 87 entries on the same shards; indices outside a scaled shard are folded into it (distinct)."""
    nd = {s["file"]: s["n_docs"] for s in man["shards"]}
    used: dict[str, set[int]] = {}
    lines = []
    for ln in src.read_text(encoding="utf-8").splitlines()[1:]:
        f, _, i = ln.partition("\t")
        j = int(i) % nd[f]
        while j in used.setdefault(f, set()):
            j = (j + 1) % nd[f]
        used[f].add(j)
        lines.append(f"{f}\t{j}")
    return (f"# drago-train-skip-list v1 shard_set=s1 train_manifest_sha256={manifest_sha} n={len(lines)}\n" + "\n".join(lines) + "\n").encode()


def _sub1(text: str, pat: str, new: str) -> str:
    text, n = re.subn(pat, new, text, flags=re.M)
    if n != 1:
        raise RuntimeError(f"rehearsal: expected exactly one match of {pat!r}, got {n}")
    return text


def rehearsal_bundle(zip_in: Path, zip_out: Path, tmp: Path, man: dict, manifest_sha: str, neardup: dict | None, tokens: int) -> None:
    with zipfile.ZipFile(zip_in) as z:
        z.extractall(tmp)
    sk = tmp / "configs/train/skip_list_s1.tsv"
    raw = remap_skip_list(sk, man, manifest_sha)
    sk.write_bytes(raw)
    py = tmp / "src/drago_train/skiplist.py"
    t = py.read_text(encoding="utf-8")
    t = _sub1(t, r'^PINNED_SKIP_SHA256 = "\w{64}"', f'PINNED_SKIP_SHA256 = "{hashlib.sha256(raw).hexdigest()}"')
    t = _sub1(t, r'^PINNED_TRAIN_MANIFEST_SHA256 = "\w{64}"', f'PINNED_TRAIN_MANIFEST_SHA256 = "{manifest_sha}"')
    py.write_text(t, encoding="utf-8")
    if neardup:
        (tmp / "configs/heldout/s1_neardup_drops.json").write_text(json.dumps(neardup), encoding="utf-8")
    (tmp / "configs/model/rehearsal.yaml").write_text(
        f"name: rehearsal\nd_model: 32\nn_layers: 1\nn_heads: 2\nn_kv_heads: 1\nhead_dim: 16\nffn_hidden: 64\nvocab_size: {man['vocab_size']}\nmax_seq_len: 2048\n", encoding="utf-8")
    y = tmp / "configs/train/stage3_dp.yaml"
    t = _sub1(y.read_text(encoding="utf-8"), r"^model: p48\b", "model: rehearsal")
    y.write_text(_sub1(t, r"^  tokens: 100000000\b", f"  tokens: {tokens}"), encoding="utf-8")
    (tmp / "src/huggingface_hub").mkdir()
    shutil.copyfile(HERE / "stage3_fake_hf.py", tmp / "src/huggingface_hub/__init__.py")
    zip_out.parent.mkdir(parents=True)
    with zipfile.ZipFile(zip_out, "w") as z:
        for p in sorted(tmp.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(tmp).as_posix())


def prepare(work: Path, real: Path | None, steps: int, bundle: Path | None) -> dict:
    sys.path[:0] = [str(REPO / "src"), str(HERE)]
    from drago_train.bundle import build_bundle
    vocab = 40_960 if real else 1024
    man = build_train(work / "hub/shards/s1/train", real, vocab, 16_000, 16_000)
    msha = hashlib.sha256((work / "hub/shards/s1/train/manifest.json").read_bytes()).hexdigest()
    neardup = build_heldout(work / "hub/shards/s1/heldout", real)
    tokens = steps * GLOBAL_BATCH + 22_016                       # like 40,000,000: not a multiple of the global batch
    rehearsal_bundle(bundle or build_bundle(REPO, work / "dist"), work / "input/drago/drago_train_bundle.zip", work / "bundle-edit", man, msha, neardup, tokens)
    cfg = {"tokens": tokens, "real": bool(real), "manifest_sha256": msha}
    (work / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
    return cfg


# ---------------------------------------------------------------------------------------------------------------- the "kernel" process
def _spawn_workers(cmd: list[str], env: dict, cwd: str) -> subprocess.CompletedProcess:
    """`python -m torch.distributed.run --standalone --nproc_per_node N -m drago_train ...` -> N workers with torchrun's environment (one worker's failure ends the others)."""
    i = cmd.index("--nproc_per_node")
    n, worker = int(cmd[i + 1]), [cmd[0], *cmd[i + 2:]]
    assert cmd[1:4] == ["-m", "torch.distributed.run", "--standalone"] and worker[1:3] == ["-m", "drago_train"]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = dict(env, WORLD_SIZE=str(n), LOCAL_WORLD_SIZE=str(n), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), OMP_NUM_THREADS=str(max(1, (os.cpu_count() or 2) // n)), USE_LIBUV="0")
    ps = [subprocess.Popen(worker, env=dict(base, RANK=str(r), LOCAL_RANK=str(r)), cwd=cwd) for r in range(n)]
    while any(p.poll() is None for p in ps) and not any(p.poll() for p in ps):
        time.sleep(0.2)
    rc = next((p.returncode for p in ps if p.returncode), 0)
    for p in ps:
        if p.poll() is None:
            p.terminate()
        p.wait()
    return subprocess.CompletedProcess(cmd, rc)


def kernel(work: Path, phase: str) -> int:
    cfg = json.loads((work / "cfg.json").read_text(encoding="utf-8"))
    nb = json.loads((REPO / "src/drago_train/notebooks/kaggle_stage3.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    real_run, real_which = subprocess.run, shutil.which

    def run(cmd, *a, **k):
        if cmd[0] == "nvidia-smi":
            return subprocess.CompletedProcess(cmd, 0, stdout="GPU 0: Tesla T4 (rehearsal)\nGPU 1: Tesla T4 (rehearsal)\n", stderr="")
        sys.stdout.flush()
        if "torch.distributed.run" in cmd and os.name == "nt":
            return _spawn_workers([str(x) for x in cmd], k["env"], k["cwd"])
        return real_run(cmd, *a, **k)
    subprocess.run, shutil.which = run, lambda n, *a, **k: "nvidia-smi" if n == "nvidia-smi" else real_which(n, *a, **k)
    socket.gethostbyname = lambda h: "127.0.0.1"
    os.environ.update(HF_TOKEN="rehearsal-not-a-token", DRAGO_FAKE_HUB=str(work / "hub"), DRAGO_FAKE_HUB_LOG=str(work / "hub_calls.jsonl"), CUDA_VISIBLE_DEVICES="")
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        os.environ.pop(k, None)
    ns: dict = {"__name__": "__main__"}
    exec(compile(code[0], "cell-0", "exec"), ns)
    assert ns["PHASE"] == "SMOKE" and ns["LIMIT_EN_SHARDS"] == 2, "the notebook must ship as a SMOKE with the English limit"
    extra = ["throughput_warmup_steps=2", "log_every=1", "compile_backend=aot_eager",       # the shipped config has compile on; aot_eager stands in for inductor on a CPU laptop
              *(["loss_chunk=1024", "eval_batch=1"] if cfg["real"] else [])]         # real vocabulary: 2 workers must fit in a laptop's RAM
    ns.update(HUB_REPO="rehearsal/private", SMOKE_TAG="rehearsal", SMOKE_TOKENS=cfg["tokens"], EXTRA_SET=extra, WORK=str(work / f"kaggle-{phase}"), PHASE=phase, RUN_QUEUE=["lr0"],
              MICRO_BATCH=1 if cfg["real"] else None)
    Path(ns["WORK"]).mkdir()
    for i, c in enumerate(code[1:], 1):
        print(f"======== cell {i} ========", flush=True)
        exec(compile(c.replace("/kaggle/input", (work / "input").as_posix()), f"cell-{i}", "exec"), ns)
        sys.stdout.flush()
    assert "torch" not in sys.modules, "the notebook process must never import torch"
    assert Path(sys.modules["drago_train"].__file__).is_relative_to(Path(ns["WORK"])), "drago_train was not imported from the bundle"
    (work / f"result-{phase}.json").write_text(json.dumps({"smoke": ns["SMOKE_RESULT"], "stop_reason": ns["STOP_REASON"]}, default=str), encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------------------------------------------- driver and checks
def run_phase(work: Path, phase: str, timeout: float, echo: bool = False) -> str:
    """Runs the notebook cells in a fresh process; returns its output. Raises with the tail of the output on failure."""
    log = work / f"kernel-{phase}.log"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "HF_TOKEN")}
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--kernel", str(work), "--phase", phase], stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                           env=dict(env, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"))
    out = log.read_text(encoding="utf-8", errors="replace")
    if echo:
        print(out)
    if r.returncode:
        raise RuntimeError(f"rehearsal of phase {phase} failed (exit {r.returncode}), log {log}\n" + out[-6000:])
    return out


def check(work: Path, phase: str, out: str) -> dict:
    """Raises AssertionError unless the phase did what the Kaggle session must do. Returns the facts."""
    cfg = json.loads((work / "cfg.json").read_text(encoding="utf-8"))
    run = "dp-smoke-rehearsal" if phase == "SMOKE" else "dp-s3lr-lr0"
    steps = cfg["tokens"] // GLOBAL_BATCH
    hub = work / "hub/train" / run
    man = json.loads((hub / "run_manifest.json").read_text(encoding="utf-8"))
    calls = [json.loads(x) for x in (work / "hub_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    ev = [json.loads(x) for x in (work / f"kaggle-{phase}/runs" / run / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert man["status"] == "complete" and man["final_step"] == steps and man["sessions"][-1]["world"] == 2
    assert man["exec_mode"] == "compiled" and man["exec"]["compile_fell_back"] is False and all(x["exec_mode"] == "compiled" for x in man["sessions"])       # the shipped config compiles; the mode is in the record
    assert man["meta"]["shard_manifest_sha256"] == cfg["manifest_sha256"]                                # the hub's manifest, also on a subset
    assert all(m["uploaded"] and (hub / m["file"]).is_file() and hashlib.sha256((hub / m["file"]).read_bytes()).hexdigest() == m["sha256"] for m in man["milestones"])
    assert not [e for e in ev if e["event"] in ("upload_failed", "checkpoint_corrupt")]
    assert not [c for c in calls if "/heldout/test/" in c["path"]] and any("/heldout/val/" in c["path"] for c in calls)
    assert all(c["path"].startswith("train/") for c in calls if c["op"] == "upload")
    val = [e for e in ev if e["event"] == "heldout_val"]
    assert val and all(0 < e[k] < 50 for e in val for k in ("EN", "T", "F", "A", "E1"))
    d = man["meta"]["data"]
    sk = d["skip_list"]
    assert d["excluded_strata"] and d["skipped_documents"] == sk["entries_active"] and sum(d["skipped_tokens_by_stratum"].values()) > 0
    facts = {"phase": phase, "run": run, "steps": steps, "skip_list": {k: v for k, v in sk.items() if k != "inactive_shards"}, "val_E1": [round(e["E1"], 4) for e in val],
             "eval_seconds": [e["eval_seconds"] for e in val], "excluded_strata": len(d["excluded_strata"]), "subset": d["manifest_provenance"][1],
             "milestones": [m["fraction"] for m in man["milestones"]], "sessions": [(s["start_step"], s["end_step"], s["stop_reason"]) for s in man["sessions"]]}
    if phase == "SMOKE":
        r = json.loads((work / "result-SMOKE.json").read_text(encoding="utf-8"))["smoke"]
        assert r["PASS"] is True and "SMOKE PASS" in out and r["resumed_at_step"] == steps // 2 and "measured" in out
        assert facts["sessions"] == [(0, steps // 2, "token_budget"), (steps // 2, steps, "complete")]
        assert (sk["entries_total"], sk["entries_active"], sk["entries_inactive"], sk["subset"]) == (87, 15, 72, True) and facts["subset"]["shards_used"] == 129     # measured on the real manifest
    else:
        assert (sk["entries_active"], sk["entries_inactive"], sk["subset"]) == (87, 0, False) and facts["subset"] is None
        assert facts["milestones"] == [0.5, 0.6, 0.7, 0.8, 0.9, 1.0] and "local checkpoints deleted" in out
    return facts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", type=Path, default=None, help="local copy of shards/s1 with train/ (manifest + Akan shards) and heldout/val; read only")
    ap.add_argument("--phase", choices=["SMOKE", "LR"], default="SMOKE", help="LR: the smoke, then one S3-LR run on all shards")
    ap.add_argument("--steps", type=int, default=13, help="optimiser steps of 131,072 tokens (odd, as in the real smoke)")
    ap.add_argument("--bundle", type=Path, default=None, help="rehearse this zip instead of a fresh build of the working tree")
    ap.add_argument("--work", type=Path, default=None, help="new directory to work in (kept); default: a temporary one, deleted on success")
    ap.add_argument("--timeout", type=float, default=7200)
    ap.add_argument("--kernel", type=Path, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.kernel:
        return kernel(a.kernel, a.phase)
    work = (a.work or Path(tempfile.mkdtemp(prefix="drago-rehearsal-"))).resolve()
    work.mkdir(parents=True, exist_ok=True)
    print("rehearsal directory:", work, flush=True)
    t0 = time.time()
    prepare(work, a.real.resolve() if a.real else None, a.steps, a.bundle)
    for ph in (["SMOKE"] if a.phase == "SMOKE" else ["SMOKE", "LR"]):
        print(json.dumps(check(work, ph, run_phase(work, ph, a.timeout, echo=True)), indent=1, default=str))
    print(f"REHEARSAL PASS in {(time.time() - t0) / 60:.1f} min. NOT covered:", *NOT_COVERED, sep="\n  - ")
    if a.work is None:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

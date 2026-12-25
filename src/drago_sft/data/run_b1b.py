"""B1b: teacher gap-fill on Kaggle 2xT4 (run as `python -m drago_sft.data.run_b1b`). Self-stops at --max-hours, resumes from the hub.

Engine "vllm": tensor parallel 2, fp16 (run with the isolated vLLM venv). Engine "hf": transformers, fp16, layers split over both cards.
Exit code 3 = the engine or model could not be loaded (the notebook then tries the next engine/model)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .common import PINS, read_jsonl, write_jsonl
from .session import Deadline, Hub, send_block, write_manifest
from .teacher import TEACHER_SEED, job, run_jobs

LOAD_FAILED = 3


def vllm_engine(repo, revision, max_new):
    from vllm import LLM, SamplingParams
    llm = LLM(model=repo, revision=revision, tensor_parallel_size=2, dtype="float16", max_model_len=2048, gpu_memory_utilization=0.9,
              enforce_eager=True, seed=TEACHER_SEED)
    tok = llm.get_tokenizer()
    params = SamplingParams(temperature=0.8, top_p=0.9, max_tokens=max_new)

    def gen(chats):
        prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
        return [o.outputs[0].text for o in llm.generate(prompts, params, use_tqdm=False)]
    return gen


def hf_engine(repo, revision, max_new, batch=24):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    n = torch.cuda.device_count()
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, torch_dtype=torch.float16, device_map="auto" if n != 2 else "balanced",
                                                 attn_implementation="sdpa")
    model.eval()
    torch.manual_seed(TEACHER_SEED)

    def gen(chats):
        out = []
        for a in range(0, len(chats), batch):
            prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats[a:a + batch]]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                y = model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.9, max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
            out += tok.batch_decode(y[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return out
    return gen


def chunk_files(out: Path) -> list[Path]:
    return sorted((out / "chunks").glob("chunk_*.jsonl.gz"))


def run(out: Path, hub: Hub | None, gen, teacher: str, deadline: Deadline, target: int, chunk: int, max_jobs: int, margin_s: float = 420,
        upload_every_s: float = 900) -> dict:
    """The generation loop. Chunk ids are deterministic job ranges, so a later session skips what the hub already holds."""
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    accepted = sum(len(read_jsonl(p)) for p in chunk_files(out))
    last_up, longest, status, k = time.time(), 0.0, "complete", 0
    while accepted < target and k * chunk < max_jobs:
        path = out / "chunks" / f"chunk_{k:04d}.jsonl.gz"
        k += 1
        if path.exists():
            continue
        if deadline.left() < margin_s + 1.3 * longest:
            status = "partial: self-stop (time)"
            break
        t = time.time()
        recs = run_jobs([job(i) for i in range((k - 1) * chunk, k * chunk)], gen, teacher, stats)
        write_jsonl(path, recs)
        accepted += len(recs)
        longest = max(longest, time.time() - t)
        print(f"chunk {k - 1}: +{len(recs)} accepted, total {accepted}/{target}, {time.time() - t:.0f} s, {deadline.left() / 60:.0f} min left", flush=True)
        if k == 1:
            print("drop reasons so far:", {a: b for a, b in stats.items() if a not in ("accepted", "jobs")})
            for r in recs[:3]:
                print(json.dumps(r["messages"], ensure_ascii=False)[:700])
            if len(recs) < 0.1 * chunk:
                status = "failed: acceptance under 10% in the first chunk"
                break
        if hub and time.time() - last_up > upload_every_s:
            hub.push(out, f"b1b chunks up to {k - 1}")
            last_up = time.time()
    if status == "complete" and accepted < target:
        status = "partial: job cap reached"
    return {"status": status, "accepted": accepted, "stats": stats}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hub-repo", required=True)
    ap.add_argument("--engine", choices=("vllm", "hf"), default="vllm")
    ap.add_argument("--model", choices=("qwen", "mistral"), default="qwen")
    ap.add_argument("--start", type=float, default=None, help="notebook start time (epoch seconds)")
    ap.add_argument("--max-hours", type=float, default=3.0)
    ap.add_argument("--target", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=192)
    ap.add_argument("--max-jobs", type=int, default=12000)
    ap.add_argument("--bundle-sha", default="")
    a = ap.parse_args(argv)
    deadline = Deadline(a.start or time.time(), a.max_hours)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hub = Hub(a.hub_repo, "b1b")
    print("resumed files from hub:", hub.pull(out, "chunks/"))
    have = {r["provenance"]["source"] for p in chunk_files(out) for r in read_jsonl(p)[:1]}
    pin = PINS[a.model]
    if have and have != {pin["repo"]}:
        print("the hub already holds chunks from another teacher:", have)
        return 2
    try:
        gen = (vllm_engine if a.engine == "vllm" else hf_engine)(pin["repo"], pin["revision"], 160)
        gen([[{"role": "user", "content": "Say OK."}]])
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"ENGINE LOAD FAILED ({a.engine}, {a.model}): {type(e).__name__}", flush=True)
        return LOAD_FAILED
    print(f"model loaded after {deadline.hours_used() * 60:.1f} min")
    res = run(out, hub, gen, a.model, deadline, a.target, a.chunk, a.max_jobs)
    man = write_manifest(out, "b1b", {"status": res["status"], "accepted": res["accepted"], "stats_this_session": res["stats"], "engine": a.engine,
                                      "teacher": {k: pin[k] for k in ("repo", "revision", "licence")}, "dtype": "float16", "seed": TEACHER_SEED,
                                      "sampling": {"temperature": 0.8, "top_p": 0.9, "max_new_tokens": 160}, "gpu_hours": deadline.hours_used(),
                                      "bundle_sha256": a.bundle_sha})
    hub.push(out, "b1b manifest")
    send_block(man, out, a.hub_repo, [f"teacher: {pin['repo']}@{pin['revision']}  engine: {a.engine}",
                                      f"accepted: {res['accepted']} / {a.target}", f"drops: {res['stats']}"])
    return 4 if res["status"].startswith("failed") else 0      # 4: validators reject almost everything; no engine fallback


if __name__ == "__main__":
    sys.exit(main())

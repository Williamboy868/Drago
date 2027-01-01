"""RFC-0005 ADDENDUM-10 Run B (B5 chat-only): refusals, the sealed decoding, write-once outputs, a CPU dry run with a tiny model and
toy data, and the notebook with its own bundle."""
import ast
import hashlib
import importlib.util
import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest
import yaml
from safetensors.torch import save_file
from test_sft_assemble import chat, tk  # noqa: F401  (tk is a fixture)

from drago_b5 import chat as B
from drago_model import build_model
from drago_model.config import ModelConfig
from drago_model.generate import generate_chat, load_milestone
from drago_sft import template as T
from drago_sft.assemble import TOKENIZER_PATH
from drago_sft.data.common import file_sha256, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
MODEL = dict(name="sfttiny", d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, ffn_hidden=48, head_dim=16, vocab_size=1500, max_seq_len=2048)
SECRET = "SECRETPROMPT"
S2_SCRIPT = """import argparse, json
ap = argparse.ArgumentParser()
for n in ("sft-weights", "base-weights", "tokenizer", "hub-repo", "out"):
    ap.add_argument("--" + n, required=True)
a = ap.parse_args()
json.dump({"blimp_sft": 0.5}, open(a.out, "w"))
"""


class Hub:
    def __init__(self, root):
        self.root = Path(root)

    def exists(self, path):
        return (self.root / path).is_file()

    def get(self, path):
        if not self.exists(path):
            raise B.Stop(f"missing on the hub: {path}")
        return self.root / path

    def put(self, local, path):
        assert not self.exists(path), "write-once"
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(local, self.root / path)

    def find_by_sha(self, prefix, sha):
        return next(p.relative_to(self.root).as_posix() for p in (self.root / prefix).rglob("*") if p.is_file() and file_sha256(p) == sha)


def make_hub(tmp_path, tk):
    h = tmp_path / "hub"
    put = lambda rel: (h / rel).parent.mkdir(parents=True, exist_ok=True) or h / rel
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(MODEL))
    for name, seed in (("train/sft-rfc0005-b3chat-lr1e-4/final/model.safetensors", 7), ("train/d138-main-a/base.safetensors", 5)):
        save_file({k: v.contiguous() for k, v in build_model(ModelConfig(**MODEL), seed).state_dict().items()}, str(put(name)))
    mor = file_sha256(h / "train/sft-rfc0005-b3chat-lr1e-4/final/model.safetensors")
    base = file_sha256(h / "train/d138-main-a/base.safetensors")
    put(TOKENIZER_PATH).write_text(tk.to_str(), encoding="utf-8")

    write_jsonl(put(f"{B.MIX}/mixture.jsonl.gz"), [dict(chat(i), stratum="en_chat") for i in range(30)])
    put(f"{B.MIX}/manifest.json").write_text(json.dumps({"content": {"mixture.jsonl.gz": B.content_sha(h / B.MIX / "mixture.jsonl.gz")}}))
    mix = file_sha256(h / B.MIX / "manifest.json")
    put(B.SELECTION).write_text(json.dumps({"pick": {"run": "b3chat-lr1e-4", "final_sha256": mor}}))
    put("train/sft-rfc0005-b3chat-lr1e-4/result.json").write_text(json.dumps({"final_sha256": mor, "mix_manifest_sha256": mix}))

    items = [{"item_id": f"C-EN-{i:03d}", "group": "EN", "messages": [{"role": "user", "content": f"{SECRET} {i}?"}]} for i in range(3)]
    put(f"{B.INPUTS}/set_C.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    put(f"{B.INPUTS}/{B.SEEDS_NAME}").write_text(json.dumps({it["item_id"]: 2 ** 32 + 11 + n for n, it in enumerate(items)}))
    seal = {"harness_sha256_lf": {f: hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                                  for f in ("src/drago_model/generate.py", "src/drago_sft/template.py")},
            "tokenizer_sha256": file_sha256(h / TOKENIZER_PATH), "decoder": {"chat": "sampled"},
            "sets": {"set_C.jsonl": {"n": 3, "sha256": file_sha256(h / B.INPUTS / "set_C.jsonl")}}}
    put(f"{B.INPUTS}/sft_seal.json").write_text(json.dumps(seal))
    with tarfile.open(put("eval_private/s2/payload.tar"), "w") as t:
        info = tarfile.TarInfo("s2_gpu.py")
        info.size = len(S2_SCRIPT)
        t.addfile(info, io.BytesIO(S2_SCRIPT.encode()))
    return h, {"mor": mor, "base": base, "mix": mix, "seal": file_sha256(h / B.INPUTS / "sft_seal.json"),
               "seeds": file_sha256(h / B.INPUTS / B.SEEDS_NAME), "s2": file_sha256(h / "eval_private/s2/payload.tar")}


def argv(tmp_path, s, *extra, **over):
    s = dict(s, **over)
    return ["--hub-repo", "u/r", "--mor-sha", s["mor"], "--mix-sha", s["mix"], "--seal-sha", s["seal"], "--seeds-sha", s["seeds"],
            "--base-sha", s["base"], "--model", str(tmp_path / "model.yaml"), "--device", "cpu", "--work", str(tmp_path / "work"),
            "--out", str(tmp_path / "out"), *extra]


def test_dry_run_s2_later_then_s2_and_no_resampling(tmp_path, tk, monkeypatch, capsys):
    root, s = make_hub(tmp_path, tk)
    monkeypatch.setattr(B, "HubRepo", lambda repo, work: Hub(root))
    assert B.main(argv(tmp_path, s, "--s2-later")) == 0
    text = capsys.readouterr().out
    assert "status: partial" in text and "S2 NOT RUN" in text and SECRET not in text and "T1-T4: not tested" in text
    d = root / B.OUT_PREFIX / s["mor"][:12]
    rows = [json.loads(x) for x in (d / "gens_set_C.jsonl").read_text().splitlines()]
    assert [r["item_id"] for r in rows] == ["C-EN-000", "C-EN-001", "C-EN-002"] and [r["seed"] for r in rows] == [11, 12, 13]
    model = load_milestone(root / "train/sft-rfc0005-b3chat-lr1e-4/final/model.safetensors", s["mor"], ModelConfig(**MODEL))
    for r, i in zip(rows, range(3)):                                   # the sealed decoder, nothing else
        ids = T.render([{"role": "user", "content": f"{SECRET} {i}?"}], tk, add_generation_prompt=True).ids
        want = generate_chat(model, ids, r["seed"], mode="sampled")
        assert r["phase"] == "chat" and r["ids"] == want.ids and r["stop_id"] == want.stop_id
    s1 = json.loads((d / "s1.json").read_text())
    assert len(s1["conversation_ids"]) == 20 and s1["gpu_mean_loss"] == pytest.approx(s1["cpu_mean_loss"], rel=1e-6)

    before = (d / "gens_set_C.jsonl").read_bytes()
    monkeypatch.setattr(B, "generate_chat", lambda *a, **k: pytest.fail("set C was re-sampled"))
    assert B.main(argv(tmp_path, s, "--s2-payload", "eval_private/s2/payload.tar", "--s2-sha", s["s2"], "--start", "2000000000")) == 0
    assert "status: complete" in capsys.readouterr().out and (d / "gens_set_C.jsonl").read_bytes() == before
    assert json.loads((d / "s2.json").read_text()) == {"blimp_sft": 0.5}


@pytest.mark.parametrize("case", ["mor", "no_pick", "mix", "seal", "seeds", "set_c", "tokenizer", "weights", "s2_missing"])
def test_refusals_upload_nothing(case, tmp_path, tk, monkeypatch):
    root, s = make_hub(tmp_path, tk)
    monkeypatch.setattr(B, "HubRepo", lambda repo, work: Hub(root))
    over, extra = {}, ["--s2-later"]
    if case in ("mor", "mix", "seal", "seeds"):
        over[case] = "0" * 64
    elif case == "no_pick":
        (root / B.SELECTION).write_text(json.dumps({"pick": None}))
    elif case == "set_c":
        with open(root / B.INPUTS / "set_C.jsonl", "a", encoding="utf-8") as f:
            f.write("\n")
    elif case == "tokenizer":
        with open(root / TOKENIZER_PATH, "a", encoding="utf-8") as f:
            f.write("\n")
    elif case == "weights":
        (root / "train/sft-rfc0005-b3chat-lr1e-4/final/model.safetensors").write_bytes(b"x")
    else:
        extra = []
    with pytest.raises(B.Stop):
        B.main(argv(tmp_path, s, *extra, **over))
    assert not (root / B.OUT_PREFIX).exists()


def test_b5_notebook_has_its_own_bundle_and_leaves_run_a_alone(tmp_path):
    def load(name):
        spec = importlib.util.spec_from_file_location(name, ROOT / "src/drago_sft/notebooks" / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    N, S = load("_build_b5_notebook"), load("_build_sft_notebooks")
    info = N.build(tmp_path, bundle_dir=tmp_path / "bundle")
    committed = (ROOT / "src/drago_sft/notebooks" / N.NAME).read_bytes()
    assert hashlib.sha256(committed).hexdigest() == info["notebook_sha256"], "rebuild the B5 notebook"
    cells = ["".join(c["source"]) for c in json.loads(committed)["cells"] if c["cell_type"] == "code"]
    for c in cells:
        ast.parse(c)
    assert info["bundle_sha256"] in cells[1] and "drago_b5.chat" in cells[-1]
    assert not any("drago_b5" in f for f in S.bundle_files())                 # the Run A bundle does not see the new package
    raw = (tmp_path / "bundle" / info["bundle"]).read_bytes()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as t:
        names = set(t.getnames())
        t.extractall(tmp_path / "code", filter="data")
    assert set(S.bundle_files()) < names and {"src/drago_b5/chat.py", "src/drago_b5/__init__.py"} <= names
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-c", "import drago_b5.chat"], env=dict(__import__("os").environ, PYTHONPATH=str(tmp_path / "code/src")),
                       cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr

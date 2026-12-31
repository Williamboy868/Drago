"""RFC-0006 Run 2: refusals, the sealed decoding, write-once outputs, a CPU dry run with a tiny model and toy data, and the notebook
with its own bundle."""
import ast
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
from safetensors.torch import save_file
from test_sft_assemble import chat, tk  # noqa: F401  (tk is a fixture)
from test_sft_b5_chat import MODEL, S2_SCRIPT, SECRET, Hub

from drago_model import build_model
from drago_model.config import ModelConfig
from drago_model.generate import generate_chat, load_milestone
from drago_r6_run2 import chat as R
from drago_sft import template as T
from drago_sft.assemble import TOKENIZER_PATH
from drago_sft.data.common import file_sha256, stable_hash, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = "train/sft-rfc0005-r6-lr1e-4/final/model.safetensors"


def make_hub(tmp_path, tk):
    import yaml
    h = tmp_path / "hub"
    put = lambda rel: (h / rel).parent.mkdir(parents=True, exist_ok=True) or h / rel
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(MODEL))
    for name, seed in ((WEIGHTS, 7), ("train/d138-main-a/base.safetensors", 5)):
        save_file({k: v.contiguous() for k, v in build_model(ModelConfig(**MODEL), seed).state_dict().items()}, str(put(name)))
    mor, base = file_sha256(h / WEIGHTS), file_sha256(h / "train/d138-main-a/base.safetensors")
    put(TOKENIZER_PATH).write_text(tk.to_str(), encoding="utf-8")
    write_jsonl(put(f"{R.MIX}/mixture.jsonl.gz"), [dict(chat(i), stratum="en_chat") for i in range(30)])
    put(f"{R.MIX}/manifest.json").write_text(json.dumps({"content": {"mixture.jsonl.gz": R.content_sha(h / R.MIX / "mixture.jsonl.gz")}}))
    mix = file_sha256(h / R.MIX / "manifest.json")
    put(R.SELECTION).write_text(json.dumps({"pick": {"run": "r6-lr1e-4", "final_sha256": mor}}))
    put("train/sft-rfc0005-r6-lr1e-4/result.json").write_text(json.dumps({"final_sha256": mor, "mix_manifest_sha256": mix}))
    sets = {}
    for set_name, seeds_name, n in (("set_C.jsonl", "set_C_seeds.json", 3), ("probe_r6.jsonl", "probe_r6_seeds.json", 2)):
        items = [{"item_id": f"{set_name[:3]}-{i}", "messages": [{"role": "user", "content": f"{SECRET} {i}?"}]} for i in range(n)]
        put(f"{R.INPUTS}/{set_name}").write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
        put(f"{R.INPUTS}/{seeds_name}").write_text(json.dumps({it["item_id"]: 2 ** 32 + 11 + k for k, it in enumerate(items)}))
        sets[set_name] = {"n": n, "sha256": file_sha256(h / R.INPUTS / set_name)}
    sets["probe_r6_seeds.json"] = {"n": 2, "sha256": file_sha256(h / R.INPUTS / "probe_r6_seeds.json")}
    with tarfile.open(put(R.S2_PAYLOAD), "w") as t:
        info = tarfile.TarInfo("s2_gpu.py")
        info.size = len(S2_SCRIPT)
        t.addfile(info, io.BytesIO(S2_SCRIPT.encode()))
    seal = {"rfc": "RFC-0006", "tokenizer_sha256": file_sha256(h / TOKENIZER_PATH), "decoder": {"chat": "sampled"}, "sets": sets,
            "harness_sha256_lf": {f: hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                                  for f in ("src/drago_model/generate.py", "src/drago_sft/template.py")},
            "reused_inputs": {"set_C_seeds.json": file_sha256(h / R.INPUTS / "set_C_seeds.json"),
                              "s2_payload.tar": file_sha256(h / R.S2_PAYLOAD)}}
    put(f"{R.INPUTS}/sft_seal.json").write_text(json.dumps(seal))
    return h, {"mor": mor, "base": base, "mix": mix, "seal": file_sha256(h / R.INPUTS / "sft_seal.json")}


def argv(tmp_path, s, *extra, **over):
    s = dict(s, **over)
    return ["--hub-repo", "u/r", "--mor-sha", s["mor"], "--mix-sha", s["mix"], "--seal-sha", s["seal"], "--base-sha", s["base"],
            "--model", str(tmp_path / "model.yaml"), "--device", "cpu", "--work", str(tmp_path / "work"), "--out", str(tmp_path / "out"),
            *extra]


def test_dry_run_s2_later_then_s2_and_no_resampling(tmp_path, tk, monkeypatch, capsys):
    root, s = make_hub(tmp_path, tk)
    monkeypatch.setattr(R, "HubRepo", lambda repo, work: Hub(root))
    assert R.main(argv(tmp_path, s, "--s2-later")) == 0
    text = capsys.readouterr().out
    assert "status: partial" in text and "S2 NOT RUN" in text and SECRET not in text
    d = root / R.OUT_PREFIX / s["mor"][:12]
    model = load_milestone(root / WEIGHTS, s["mor"], ModelConfig(**MODEL))
    for name, n in (("gens_set_C.jsonl", 3), ("gens_probe_r6.jsonl", 2)):
        rows = [json.loads(x) for x in (d / name).read_text().splitlines()]
        assert [r["seed"] for r in rows] == [11 + i for i in range(n)]
        for i, r in enumerate(rows):                                   # the sealed decoder, no system turn added
            ids = T.render([{"role": "user", "content": f"{SECRET} {i}?"}], tk, add_generation_prompt=True).ids
            want = generate_chat(model, ids, r["seed"], mode="sampled")
            assert r["phase"] == "chat" and r["ids"] == want.ids and r["stop_id"] == want.stop_id
    s1 = json.loads((d / "s1.json").read_text())
    want_ids = sorted((chat(i)["id"] for i in range(30)), key=lambda x: stable_hash("s1-loss", x))[:20]
    assert s1["conversation_ids"] == want_ids and s1["gpu_mean_loss"] == pytest.approx(s1["cpu_mean_loss"], rel=1e-6)

    before = (d / "gens_set_C.jsonl").read_bytes()
    monkeypatch.setattr(R, "generate_chat", lambda *a, **k: pytest.fail("a set was re-sampled"))
    assert R.main(argv(tmp_path, s, "--s2-payload", R.S2_PAYLOAD, "--start", "2000000000")) == 0
    assert "status: complete" in capsys.readouterr().out and (d / "gens_set_C.jsonl").read_bytes() == before
    assert json.loads((d / "s2.json").read_text()) == {"blimp_sft": 0.5}


@pytest.mark.parametrize("case", ["mor", "no_pick", "mix", "seal", "set_c", "set_c_missing", "probe", "seeds", "tokenizer", "weights",
                                  "s2_changed", "no_s2_choice"])
def test_refusals_upload_nothing(case, tmp_path, tk, monkeypatch):
    root, s = make_hub(tmp_path, tk)
    monkeypatch.setattr(R, "HubRepo", lambda repo, work: Hub(root))
    over, extra = {}, ["--s2-payload", R.S2_PAYLOAD]
    change = {"set_c": f"{R.INPUTS}/set_C.jsonl", "probe": f"{R.INPUTS}/probe_r6.jsonl", "seeds": f"{R.INPUTS}/set_C_seeds.json",
              "tokenizer": TOKENIZER_PATH, "s2_changed": R.S2_PAYLOAD, "weights": WEIGHTS}
    if case in ("mor", "mix", "seal"):
        over[case] = "0" * 64
    elif case == "no_pick":
        (root / R.SELECTION).write_text(json.dumps({"pick": None}))
    elif case == "set_c_missing":
        (root / R.INPUTS / "set_C.jsonl").unlink()
    elif case == "no_s2_choice":
        extra = []
    else:
        with open(root / change[case], "ab") as f:
            f.write(b"\n")
    with pytest.raises(R.Stop):
        R.main(argv(tmp_path, s, *extra, **over))
    assert not (root / R.OUT_PREFIX).exists()


def test_run2_notebook_has_its_own_bundle(tmp_path):
    def load(name):
        spec = importlib.util.spec_from_file_location(name, ROOT / "src/drago_sft/notebooks" / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    N, S = load("_build_r6_run2_notebook"), load("_build_sft_notebooks")
    info = N.build(tmp_path, bundle_dir=tmp_path / "bundle")
    committed = (ROOT / "src/drago_sft/notebooks" / N.NAME).read_bytes()
    assert hashlib.sha256(committed).hexdigest() == info["notebook_sha256"], "rebuild the Run 2 notebook"
    cells = ["".join(c["source"]) for c in json.loads(committed)["cells"] if c["cell_type"] == "code"]
    for c in cells:
        ast.parse(c)
    assert info["bundle_sha256"] in cells[1] and "drago_r6_run2.chat" in cells[-1]
    assert not any("drago_r6_run2" in f for f in S.bundle_files() + load("_build_r6_notebook").S.bundle_files())
    with tarfile.open(tmp_path / "bundle" / info["bundle"], "r:xz") as t:
        t.extractall(tmp_path / "code", filter="data")
    r = subprocess.run([sys.executable, "-c", "import drago_r6_run2.chat"], env=dict(os.environ, PYTHONPATH=str(tmp_path / "code/src")),
                       cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr

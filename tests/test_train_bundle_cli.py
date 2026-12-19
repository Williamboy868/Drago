"""Code bundle, offline self-check on the extracted bundle, CLI smoke (offline, CPU)."""
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from drago_train.bundle import BUNDLE_NAME, build_bundle, selfcheck_zip

REPO = Path(__file__).resolve().parents[1]
ALLOWED_TREES = ("src/drago_model/", "src/drago_train/", "configs/model/", "configs/train/", "configs/heldout/")


def test_bundle_contents_and_selfcheck_on_extracted_copy(tmp_path):
    z = build_bundle(REPO, tmp_path)
    assert z.name == BUNDLE_NAME
    names = zipfile.ZipFile(z).namelist()
    assert "BUNDLE_MANIFEST.json" in names and "configs/model/p48.yaml" in names and "src/drago_train/trainer.py" in names
    # positive allowlist: nothing but the four code/config trees and the two generated files can enter the bundle
    assert all(n.startswith(ALLOWED_TREES) or n in ("BUNDLE_MANIFEST.json", "requirements-kaggle.txt", "uv.lock", "pyproject.toml") for n in names)
    assert not [n for n in names if n.endswith((".pt", ".safetensors", ".u16", ".zip"))]
    assert "self-check ok" in selfcheck_zip(z)
    print(f"bundle size {z.stat().st_size} bytes")


def test_cli_train_requires_peak_lr_and_bench_runs(tmp_path):
    env = {"PYTHONPATH": str(REPO / "src"), "PATH": os.environ["PATH"], "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")}
    r = subprocess.run([sys.executable, "-m", "drago_train", "train", "--model", "tiny", "--run-dir", str(tmp_path / "x"), "--synthetic", "--cpu"],
                       env=env, capture_output=True, text=True, timeout=120, cwd=REPO)
    assert r.returncode == 2 and "peak-lr" in r.stderr
    r = subprocess.run([sys.executable, "-m", "drago_train", "bench", "--model", "tiny", "--run-dir", str(tmp_path / "b"), "--seconds", "3",
                        "--micro-batch", "2", "--seq-len", "64", "--global-batch-tokens", "512", "--cpu"], env=env, capture_output=True, text=True, timeout=300, cwd=REPO)
    assert r.returncode == 0, r.stderr[-2000:]
    man = json.loads((tmp_path / "b" / "run_manifest.json").read_text(encoding="utf-8"))
    s = man["sessions"][-1]["summary"]
    assert s["status"] == "time_budget" and s["steady_tokens_per_s"] > 0 and "summary" in r.stdout

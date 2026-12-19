"""Hub READ paths of the training stack (shard fetch, checkpoint restore across sessions) and the CLI wiring, all offline against a directory / dict."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from test_recipe_loader import SPEC, build_shards, tiny_recipe                      # noqa: E402

from drago_model import load_model_config                                           # noqa: E402
from drago_train import hubio                                                       # noqa: E402
from drago_train.ckpt import CheckpointManager                                      # noqa: E402
from drago_train.config import TrainConfig                                          # noqa: E402
from drago_train.recipe_loader import RecipeLoader                                  # noqa: E402
from drago_train.trainer import Trainer                                             # noqa: E402


@pytest.fixture(scope="module")
def hub_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("hub")
    t = d / "shards" / "s1" / "train"
    t.mkdir(parents=True)
    build_shards(t, SPEC)
    return d


class CountingReader(hubio.DirReader):
    def __init__(self, root, corrupt: str | None = None):
        super().__init__(root)
        self.calls, self.corrupt = [], corrupt

    def download(self, repo_path, local):
        self.calls.append(repo_path)
        p = super().download(repo_path, local)
        if self.corrupt and repo_path.endswith(self.corrupt):
            b = bytearray(p.read_bytes())
            b[10] ^= 0xFF
            p.write_bytes(bytes(b))
        return p


# ---------------------------------------------------------------------------------------------------------------- shards
def test_fetch_subset_writes_local_manifest_and_recipe_loader_reads_it(hub_dir, tmp_path):
    r = CountingReader(hub_dir)
    man = hubio.fetch_train_shards(r, "s1", tmp_path / "sh", {"en": 1, "akan": None, "*": None}, log=lambda s: None)
    full = json.loads((hub_dir / "shards/s1/train/manifest.json").read_text())
    per = {}
    for s in man["shards"]:
        per[s["stratum"]] = per.get(s["stratum"], 0) + 1
    assert per["en_s3"] == 1 and per["en_s2"] == 1 and per["akan_pure"] == 3                      # English capped, Akan complete
    assert man["subset"]["shards_used"] == len(man["shards"]) < len(full["shards"]) and "smoke" in man["subset"]["note"]
    assert len([c for c in r.calls if c.endswith(".u16")]) == len(man["shards"])                  # only the chosen shards were downloaded
    ld = RecipeLoader(tmp_path / "sh", 64, 0, tiny_recipe(), 60_000, pool_ratio=0.05, verify=True)
    assert ld.take(10).shape == (10, 65)
    ld.close()
    r2 = CountingReader(hub_dir)                                                                   # idempotent: nothing downloaded twice
    hubio.fetch_train_shards(r2, "s1", tmp_path / "sh", {"en": 1}, log=lambda s: None)
    assert r2.calls == ["shards/s1/train/manifest.json"]
    full_set = hubio.fetch_train_shards(CountingReader(hub_dir), "s1", tmp_path / "all", None, log=lambda s: None)
    assert "subset" not in full_set and len(full_set["shards"]) == len(full["shards"])


def test_corrupt_download_is_refused_and_removed(hub_dir, tmp_path):
    with pytest.raises(ValueError, match="sha256 differs"):
        hubio.fetch_train_shards(CountingReader(hub_dir, corrupt="akan_pure-000.u16"), "s1", tmp_path / "bad", None, log=lambda s: None)
    assert not (tmp_path / "bad" / "akan_pure-000.u16").exists()


# ---------------------------------------------------------------------------------------------------------------- resume across sessions
class DictHub:
    """put_file/remote_sha256 (uploader side) and list_files/download (restore side) over one dict: a stand-in for the private repo."""
    def __init__(self):
        self.files: dict[str, bytes] = {}

    def put_file(self, local, path):
        self.files[path] = Path(local).read_bytes()

    def remote_sha256(self, path):
        b = self.files.get(path)
        return None if b is None else hashlib.sha256(b).hexdigest()

    def list_files(self, prefix):
        return sorted(p for p in self.files if p.startswith(prefix))

    def download(self, repo_path, local):
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(self.files[repo_path])
        return local


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    from drago_train import shards
    d = tmp_path_factory.mktemp("synth")
    shards.make_synthetic(d, tokens_per_shard=6000, vocab_size=512, seed=0)
    return d


def mk(synth, run_dir, steps, hub=None, **kw):
    mc = load_model_config("tiny").with_overrides(dropout=0.0)
    base = dict(seq_len=32, global_batch_tokens=32 * 8, micro_batch_seqs=2, total_tokens=32 * 8 * steps, peak_lr=3e-3, precision="fp32",
                shard_root=str(synth), seed=11, log_every=1, throughput_warmup_steps=1, milestone_frac=0.5)
    base.update(kw)
    return Trainer(mc, TrainConfig(**base), run_dir, uploader_backend=hub, print_fn=lambda *a, **k: None)


def test_session_two_restores_from_the_hub_and_matches_an_uninterrupted_run(synth, tmp_path):
    """Kaggle: the working directory is gone after a session. Session 1 stops at half the tokens (uploading its last checkpoint), session 2 starts in an
    EMPTY run directory, restores from the hub and finishes: parameters and Adam moments equal an uninterrupted run, bitwise (CPU)."""
    torch.use_deterministic_algorithms(True)
    try:
        N = 10
        straight = mk(synth, tmp_path / "a", N)
        straight.fit()
        hub = DictHub()
        s1 = mk(synth, tmp_path / "s1", N, hub, upload_prefix="train/run1/", upload_every=100, max_session_tokens=32 * 8 * (N // 2))
        assert s1.fit()["status"] == "token_budget"
        assert {p.split("/")[2] for p in hub.files if "/ckpt-" in p} == {f"ckpt-{N // 2:08d}"}                      # upload_every=100, yet the session-end checkpoint IS uploaded
        assert not (tmp_path / "s2").exists()                                                     # fresh machine
        got = hubio.restore_latest_checkpoint(hub, "train/run1/", tmp_path / "s2" / "checkpoints", log=lambda s: None)
        assert got == N // 2
        s2 = mk(synth, tmp_path / "s2", N, hub, upload_prefix="train/run1/")
        sm = s2.fit()
        assert sm["status"] == "complete" and sm["final_step"] == N
        pa, pb = straight.model.state_dict(), s2.model.state_dict()
        assert all(torch.equal(pa[k], pb[k]) for k in pa)
        sa, sb = straight.opt.state_dict()["state"], s2.opt.state_dict()["state"]
        assert all(torch.equal(sa[i]["exp_avg"], sb[i]["exp_avg"]) and torch.equal(sa[i]["exp_avg_sq"], sb[i]["exp_avg_sq"]) for i in sa)
        assert straight.loader.state_dict() == s2.loader.state_dict()
    finally:
        torch.use_deterministic_algorithms(False)


def test_upload_every_thins_interval_uploads_but_not_the_last(synth, tmp_path):
    hub = DictHub()
    t = mk(synth, tmp_path / "u", 9, hub, upload_prefix="train/run1/", upload_every=3, ckpt_interval_s=1e-6, max_session_tokens=32 * 8 * 7)
    t.fit()
    steps = {int(p.split("/")[2].split("-")[1]) for p in hub.files if "/ckpt-" in p}
    assert 7 in steps                                                                              # the stopping checkpoint
    assert not steps & {1, 2, 4, 5}                                                                # saves 1, 2, 4, 5 were not uploaded


def test_restore_skips_incomplete_and_corrupt_and_never_downgrades(synth, tmp_path):
    from drago_train.ckpt import BackgroundUploader
    hub = DictHub()
    up = BackgroundUploader(hub, "train/run1/", backoff_s=0.01)
    ck = CheckpointManager(tmp_path / "src", keep=5, uploader=up)
    w = {"w": torch.arange(4.0)}
    for s in (1, 2, 3):
        ck.save(s, w, {"x": s})
        up.drain(10)
    del hub.files["train/run1/ckpt-00000003/meta.json"]                                            # upload of step 3 was cut off before meta.json
    b = bytearray(hub.files["train/run1/ckpt-00000002/model.safetensors"])
    b[-1] ^= 0xFF
    hub.files["train/run1/ckpt-00000002/model.safetensors"] = bytes(b)                              # step 2 is corrupt
    lines = []
    assert hubio.restore_latest_checkpoint(hub, "train/run1/", tmp_path / "dst" / "checkpoints", lines.append) == 1
    assert any("step 2 unusable" in ln for ln in lines)
    assert CheckpointManager(tmp_path / "dst" / "checkpoints").load_latest()[1]["x"] == 1
    again = []
    assert hubio.restore_latest_checkpoint(hub, "train/run1/", tmp_path / "dst" / "checkpoints", again.append) == 1     # local is newer or equal than any valid hub one
    assert hubio.restore_latest_checkpoint(DictHub(), "train/none/", tmp_path / "empty", lambda s: None) is None
    with pytest.raises(ValueError):
        hubio.restore_latest_checkpoint(hub, "final/", tmp_path / "x")


# ---------------------------------------------------------------------------------------------------------------- CLI
def test_cli_fetch_then_train_with_recipe_on_cpu(hub_dir, tmp_path):
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "OMP_NUM_THREADS": "1"}
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        env.pop(k, None)
    run = lambda *a: subprocess.run([sys.executable, "-m", "drago_train", *a], env=env, capture_output=True, text=True, timeout=600, cwd=REPO)  # noqa: E731
    r = run("fetch-shards", "--local-hub", str(hub_dir), "--shard-set", "s1", "--dest", str(tmp_path / "sh"), "--limit-en", "1")
    assert r.returncode == 0 and "SUBSET" in r.stdout, r.stderr[-1500:]
    assert run("fetch-shards", "--local-hub", str(hub_dir)).returncode == 2                         # --dest missing
    tiny = (REPO / "configs/model/tiny.yaml").read_text(encoding="utf-8").replace("vocab_size: 512", "vocab_size: 700").replace("name: tiny", "name: tiny700")
    (tmp_path / "tiny700.yaml").write_text(tiny, encoding="utf-8")
    r = run("train", "--model", str(tmp_path / "tiny700.yaml"), "--shard-root", str(tmp_path / "sh"), "--recipe", "c1", "--skip-list", "none", "--pool-ratio", "0.05", "--run-dir", str(tmp_path / "run"),
            "--peak-lr", "3e-3", "--seq-len", "64", "--global-batch-tokens", "2048", "--micro-batch", "8", "--total-tokens", "61440", "--cpu",
            "--set", "precision=fp32", "--set", "log_every=1")
    assert r.returncode == 0, r.stderr[-2000:]
    man = json.loads((tmp_path / "run" / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["sessions"][-1]["summary"]["status"] == "complete" and man["sessions"][-1]["summary"]["final_step"] == 30
    d = man["data"]
    assert d["loader"] == "RecipeLoader" and d["loss_mask"] is True and d["recipe_hash"] and d["manifest_provenance"][1]["shards_used"] > 0
    assert d["skip_list_sha256"] is None and d["data_order_fingerprint"]["skip_list_sha256"] is None and len(d["data_order_fingerprint"]["sha256"]) == 64
    assert isinstance(d["excluded_strata"], list)                                                  # recorded in the run manifest (empty here: every synthetic stratum holds a window)
    r2 = run("train", "--model", str(tmp_path / "tiny700.yaml"), "--shard-root", str(tmp_path / "sh"), "--recipe", "c1", "--run-dir", str(tmp_path / "rp"),
             "--peak-lr", "3e-3", "--seq-len", "64", "--total-tokens", "61440", "--cpu")           # default --skip-list pinned on a manifest that is not the pinned one: refuse
    assert r2.returncode == 2 and "skip list" in r2.stderr and "refusing" in r2.stderr, r2.stderr[-800:]
    assert run("train", "--model", str(tmp_path / "tiny700.yaml"), "--recipe", "c1", "--run-dir", str(tmp_path / "r2"), "--peak-lr", "1e-3", "--cpu").returncode == 2    # no --shard-root
    assert run("train", "--model", "tiny", "--synthetic", "--peak-lr", "1e-3", "--upload-prefix", "train/x/", "--run-dir", str(tmp_path / "r3"), "--cpu").returncode == 2  # needs --hub-repo


def test_kaggle_train_notebook_commands_parse_with_the_cli(tmp_path):
    """The notebook builds its fetch / restore / torchrun commands from the settings cell; every flag it passes must be one the CLI accepts."""
    from drago_train.__main__ import build_parser
    nb = json.loads((REPO / "src/drago_train/notebooks/kaggle_train.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 6 and "torch" not in code[0] and all(compile(c, "cell", "exec") for c in code)
    ns = {"Path": Path, "sys": sys, "WORK": str(tmp_path), "NPROC": 2, "ENV": {}, "root": REPO, "subprocess": None}
    exec(code[0], ns)                                                                            # settings
    ns["PEAK_LR"] = 3e-3
    ns["EXTRA_SET"] = ["loss_chunk=1024"]
    calls = []
    ns["drago"] = lambda *a, **k: calls.append([str(x) for x in a])
    exec(code[3], ns)                                                                            # fetch + restore
    train_src = code[4].split("print(")[0]                                                       # cmd construction only, no subprocess
    exec(train_src, ns)
    parser = build_parser()
    for c in calls:
        parser.parse_args(c)
    assert [c[0] for c in calls] == ["fetch-shards", "restore"] and calls[0][calls[0].index("--limit-en") + 1] == "2"
    argv = [str(x) for x in ns["cmd"]]
    assert argv[1:4] == ["-m", "torch.distributed.run", "--standalone"] and "--nproc_per_node" in argv
    a = parser.parse_args(argv[argv.index("drago_train") + 1:])
    assert a.cmd == "train" and a.recipe == "c1" and a.upload_prefix == "train/p48-smoke-seed0/" and a.set == ["upload_every=4", "loss_chunk=1024"]
    assert a.model == "p48" and a.peak_lr == 3e-3 and a.total_tokens == 25_000_000
    from drago_train.bundle import build_bundle
    import zipfile
    assert "src/drago_train/notebooks/kaggle_train.ipynb" in zipfile.ZipFile(build_bundle(REPO, tmp_path)).namelist()

"""Bundle builder, push-recipe (mock HF API incl. public-repo refusal), Kaggle runner helpers, notebook, cross-session resume."""
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from drago_data import cli, kaggle_runner as kr, recipe
from drago_data.bundle import HUB_CODE_PATH, build_bundle, requirements_from_pyproject
from drago_data.config import CONFIG_DIR, REPO_ROOT, load_pipeline_config, load_yaml
from drago_data.hub import HubState, PublicRepoError, ensure_private, to_repo_path
from drago_data.io import read_docs
from drago_data.pipeline import Pipeline

TWI = ("Me pɛ sɛ meka sɛ ɛnnɛ ɛyɛ da pa ma yɛn nyinaa. Yɛn nyinaa kɔ sukuu no mu a, yɛbɛhwɛ nsɛm a ɔkyerɛkyerɛfo no "
       "kyerɛ yɛn. Abofra no wɔ adwuma bi a ɔrekɔ ayɛ wɔ kuro no mu. Ɛyɛ nea ɛsɛ sɛ yɛyɛ no.")


class FakeApi:
    """In-memory stand-in for HfApi (one dataset repo)."""

    def __init__(self, private=True, exists=True):
        self.private, self.exists = private, exists
        self.store: dict[str, bytes] = {}
        self.commits: list[list[str]] = []
        self.created_private = None

    def repo_info(self, repo_id, repo_type="dataset"):
        if not self.exists:
            raise type("RepositoryNotFoundError", (Exception,), {})("404")
        return SimpleNamespace(private=self.private)

    def create_repo(self, repo_id, repo_type="dataset", private=False, exist_ok=False):
        self.exists, self.private, self.created_private = True, private, private

    def create_commit(self, repo_id, repo_type, operations, commit_message=""):
        self.commits.append([o.path_in_repo for o in operations])
        for o in operations:
            src = o.path_or_fileobj
            self.store[o.path_in_repo] = src if isinstance(src, bytes) else Path(src).read_bytes()

    def list_repo_files(self, repo_id, repo_type="dataset"):
        return list(self.store)

    def list_repo_tree(self, repo_id, repo_type="dataset", recursive=True):
        return [SimpleNamespace(path=p, lfs=None) for p in self.store]


def fake_downloader(api):
    def dl(repo_id, repo_path, local_path):
        Path(local_path).write_bytes(api.store[repo_path])
    return dl


# ------------------------------------------------------------------------------------------ bundle
def test_bundle_contains_only_allowed_trees_and_manifest(tmp_path):
    z = build_bundle(REPO_ROOT, tmp_path)
    names = zipfile.ZipFile(z).namelist()
    assert z.name == "drago_data_bundle.zip" and z.stat().st_size < 2_000_000
    allowed = ("src/drago_data/", "configs/data/", "state/data_sources/")
    for n in names:
        assert n.startswith(allowed) or n in ("requirements-kaggle.txt", "BUNDLE_MANIFEST.json"), n
        assert not any(p in n.split("/") for p in ("eval_vault", "audits", ".claude", "__pycache__"))
    assert all(n.endswith(".tsv") for n in names if n.startswith("state/"))
    assert "src/drago_data/notebooks/kaggle_data_pipeline.ipynb" in names and "configs/data/pipeline.yaml" in names
    zf = zipfile.ZipFile(z)
    man = json.loads(zf.read("BUNDLE_MANIFEST.json"))
    assert set(man["files"]) == {n for n in names if n not in ("requirements-kaggle.txt", "BUNDLE_MANIFEST.json")}
    req = zf.read("requirements-kaggle.txt").decode()
    lines = [l for l in req.split() if l]
    assert sorted(l.split("==")[0] for l in lines) == ["datasketch", "fasttext-predict", "pypdf"]
    assert all("==" in l for l in lines)


def test_bundle_cli_writes_to_chosen_dir(tmp_path, capsys):
    assert cli.main(["bundle", "--out", str(tmp_path), "--repo-root", str(REPO_ROOT)]) == 0
    assert (tmp_path / "drago_data_bundle.zip").exists()


def test_find_bundle_root_and_hub_fetch(tmp_path):
    inp = tmp_path / "input" / "drago-bundle"
    zipfile.ZipFile(build_bundle(REPO_ROOT, tmp_path / "d")).extractall(inp)
    assert kr.find_bundle_root(tmp_path / "input") == inp
    assert kr.find_bundle_root(tmp_path / "nothing") is None
    api = FakeApi()
    api.store[HUB_CODE_PATH] = (tmp_path / "d" / "drago_data_bundle.zip").read_bytes()
    root = kr.fetch_bundle_from_hub(HubState("u/r", api=api, downloader=fake_downloader(api)), tmp_path / "w")
    assert (root / "src" / "drago_data" / "__init__.py").exists()


# ------------------------------------------------------------------------------------------ push-recipe
def test_push_recipe_uploads_private_with_card(tmp_path):
    api = FakeApi(exists=False)
    paths = recipe.push_recipe("u/drago", REPO_ROOT, api=api)
    assert api.created_private is True and len(api.commits) == 1
    assert "recipe/RFC-0002.md" in paths and "README.md" in paths and "recipe/configs/data/pipeline.yaml" in paths
    assert any(p.startswith("recipe/data_sources/") and p.endswith(".tsv") for p in paths)
    assert not any(any(b in p.split("/") for b in ("eval_vault", "audits", ".claude")) for p in paths)
    assert not any(p.startswith("holdout_staging/") and not p.endswith("README.md") for p in paths)
    card = api.store["README.md"].decode()
    assert "private until the Stage 10 release gate" in card and "NOT FOR TRAINING" in card
    for name, s in load_yaml("sources.yaml")["sources"].items():
        assert f"| {name} |" in card
    assert "speech_human" in card and "silver_asr" in card and "moe_curriculum" in card and "eval-only" in card.lower()
    assert "NOT FOR TRAINING" in api.store["holdout_staging/README.md"].decode()


def test_push_recipe_refuses_public_repo():
    api = FakeApi(private=False)
    with pytest.raises(PublicRepoError):
        recipe.push_recipe("u/public", REPO_ROOT, api=api)
    assert api.commits == [] and api.store == {}
    with pytest.raises(PublicRepoError):
        HubState("u/public", api=api).push(REPO_ROOT, ["pyproject.toml"])
    assert api.commits == []


def test_cli_push_recipe_refusal_exit_code(monkeypatch):
    import huggingface_hub
    monkeypatch.setenv("HF_TOKEN", "x" * 5)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: FakeApi(private=False))
    assert cli.main(["push-recipe", "--hub-repo", "u/public", "--repo-root", str(REPO_ROOT)]) == 4


def test_forbidden_paths_never_uploaded():
    for bad in ("eval_vault/x.json", "audits/integrity/a.jsonl", ".claude/settings.json", "../etc/passwd"):
        with pytest.raises(ValueError):
            to_repo_path(bad)
    assert to_repo_path("stage1/s/a.done.json") == "_state/stage1/s/a.done.json"
    assert to_repo_path("state/dedup_state.pkl") == "_state/state/dedup_state.pkl"
    assert to_repo_path("holdout_staging/s/a.parquet") == "holdout_staging/s/a.parquet"


# ------------------------------------------------------------------------------------------ environment / notebook
def test_check_environment_fails_clearly_without_leaking_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    def offline(host):
        raise OSError("no net")
    with pytest.raises(RuntimeError) as e:
        kr.check_environment(resolver=offline)
    assert "Internet" in str(e.value) and "HF_TOKEN" in str(e.value)
    monkeypatch.setenv("HF_TOKEN", "hf_SECRETVALUE123")
    kr.check_environment(resolver=lambda h: "1.2.3.4")
    with pytest.raises(RuntimeError) as e2:
        kr.check_environment(resolver=offline)
    assert "hf_SECRETVALUE123" not in str(e2.value)


def test_notebook_structure_and_secret_handling():
    nb = json.loads((REPO_ROOT / "src" / "drago_data" / "notebooks" / "kaggle_data_pipeline.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "cell", "exec")
    assert "MAX_HOURS = 11" in src and "SMOKE = True" in src and "get_secret(\"HF_TOKEN\")" in src
    assert "RUN_GROUP" in src and "SOURCES" in src and "run_reduce" in src and "stats.md" in src and "native_review" in src
    import re
    assert not re.search(r"print\([^)]*(os\.environ|get_secret)", src) and "open(" not in src.replace("zipfile", "")
    assert "environment ok" in src and "Internet is OFF" in src
    names = load_yaml("sources.yaml")["sources"]
    assert all(s in names for g in kr.RUN_GROUPS.values() for s in g)
    assert kr.RUN_GROUPS["a"][:2] == ["moe_curriculum", "ia_akan"] and kr.RUN_GROUPS["c"] == ["fineweb_edu", "finemath_4plus"]


# ------------------------------------------------------------------------------------------ cross-session resume (mock hub)
def _cfg(tmp_path):
    d = tmp_path / "in"
    d.mkdir(exist_ok=True)
    for i in range(3):
        (d / f"{i}.jsonl").write_text(json.dumps({"text": TWI + " " + " ".join(f"nsɛm{i}x{k}ɔ" for k in range(60))}, ensure_ascii=False) + "\n", encoding="utf-8")
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    for v in cfg["sources_config"]["sources"].values():
        v["enabled"] = False
    cfg["sources_config"]["sources"]["loc"] = {"type": "local", "path": str(d / "*.jsonl"), "lang_hint": "akan",
                                               "provenance_tag": "web", "licence": "fx"}
    cfg["source_priority"] = ["loc"]
    return cfg


def test_cross_session_resume_from_hub_state(tmp_path):
    api = FakeApi()
    hub = HubState("u/r", api=api, downloader=fake_downloader(api))
    cfg = _cfg(tmp_path)

    # session 1: processes ONE shard, pushes parquet + marker in one commit, deletes the local parquet, then the session dies
    out1 = tmp_path / "s1"
    pl1 = Pipeline(cfg, out1, on_artifacts=lambda r: hub.push(out1, r, delete_local=True), log=lambda *_: None)
    plan = pl1.shard_plan()
    pl1.prepare_holdout()
    pl1.process_shard(*plan[0])
    shard_commit = next(c for c in api.commits if any(p.endswith(".done.json") for p in c))
    assert any(p.endswith(".parquet") for p in shard_commit) and any(p.startswith("_state/stage1/loc/") for p in shard_commit)
    assert not list(out1.rglob("*.parquet"))                                  # local disk freed

    # session 2: fresh disk, pull state, only the 2 unfinished shards are processed
    out2 = tmp_path / "s2"
    seen = []
    pl2 = Pipeline(cfg, out2, on_artifacts=lambda r: hub.push(out2, r, delete_local=True), log=seen.append)
    assert kr.run_stage1(pl2, hub) == 0
    assert sum(1 for m in seen if m.startswith("[stage1] done")) == 2
    assert len([p for p in api.store if p.startswith("_state/stage1/loc/") and p.endswith(".done.json")]) == 3
    assert len([p for p in api.store if p.startswith("stage1/loc/") and p.endswith(".parquet")]) == 3
    assert not list(out2.rglob("*.parquet"))

    # session 3: global reduce purely from hub state; shards pulled one by one and removed
    out3 = tmp_path / "s3"
    log3 = []
    pl3 = Pipeline(cfg, out3, on_artifacts=lambda r: hub.push(out3, r, delete_local=True), log=log3.append)
    assert kr.run_reduce(pl3, hub, state_push_every=2) == 0
    assert sum(1 for m in log3 if m.startswith("[stage2]")) == 3
    finals = [p for p in api.store if p.startswith("final/") and p.endswith(".parquet")]
    assert len(finals) == 3 and "_state/state/dedup_state.pkl" in api.store and "reports/stats.md" in api.store
    idx = [json.loads(l) for l in api.store["final/_index.jsonl"].decode().splitlines()]
    assert len(idx) == 3 and all(r["n_docs"] == 1 and r["source"] == "loc" for r in idx)
    assert not list((out3 / "final").rglob("*.parquet")) and not list((out3 / "stage1").rglob("*.parquet"))

    # session 4: reduce again -> nothing reprocessed (dedup state restored from _state/)
    out4 = tmp_path / "s4"
    log4 = []
    pl4 = Pipeline(cfg, out4, on_artifacts=lambda r: hub.push(out4, r, delete_local=True), log=log4.append)
    assert kr.run_reduce(pl4, hub) == 0
    assert not [m for m in log4 if m.startswith("[stage2]")]
    # holdout_staging never carries training data to a public location: only a README exists here (no holdout in this fixture)
    assert not [p for p in api.store if p.startswith("holdout_staging/") and not p.endswith("README.md")]


def test_time_budget_exit_code_and_state_saved(tmp_path):
    api = FakeApi()
    hub = HubState("u/r", api=api, downloader=fake_downloader(api))
    cfg = _cfg(tmp_path)
    out = tmp_path / "o"
    pl = Pipeline(cfg, out, max_hours=1e-9, on_artifacts=lambda r: hub.push(out, r), log=lambda *_: None)
    assert kr.run_stage1(pl, hub) == kr.EXIT_TIME_BUDGET
    assert not [p for p in api.store if p.endswith(".parquet")]


def test_smoke_mode_is_local_only_and_limits_docs(tmp_path, monkeypatch):
    import drago_data.langid as lg
    monkeypatch.setattr(lg, "make_lid", lambda cfg: lg.HeuristicLID())          # GlotLID needs the model download
    api = FakeApi()
    hub = HubState("u/r", api=api, downloader=fake_downloader(api))
    clock = kr.RunClock(11)
    pl = kr.build_pipeline(REPO_ROOT, tmp_path / "smoke", ["moe_curriculum"], clock, hub, smoke=True, max_docs=7)
    assert pl.cfg["max_shards_per_source"] == 2 and pl.cfg["sources_config"]["sources"]["moe_curriculum"]["max_docs"] == 7
    assert [s for s, v in pl.sources.items()] == ["moe_curriculum"]
    pl.on_artifacts(["x"])                                                   # no hub callback in smoke mode
    assert api.commits == []
    with pytest.raises(ValueError):
        kr.build_pipeline(REPO_ROOT, tmp_path / "x", ["nope"], clock, None)
    assert 10.9 < clock.remaining_hours() <= 11


def _nb_find_cell():
    nb = json.loads((REPO_ROOT / "src" / "drago_data" / "notebooks" / "kaggle_data_pipeline.ipynb").read_text(encoding="utf-8"))
    return next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "BUNDLE_SOURCE ==" in "".join(c["source"]))


@pytest.mark.parametrize("layout", ["nested", "zip_only"])
def test_bundle_discovery_nested_and_zip_only(tmp_path, layout, capsys):
    built = build_bundle(REPO_ROOT, tmp_path / "d")
    inp = tmp_path / "input"
    if layout == "nested":
        deep = inp / "datasets" / "someuser" / "drago-bundle" / "v1"
        zipfile.ZipFile(built).extractall(deep)
        expected = deep
    else:
        (inp / "datasets" / "u" / "slug").mkdir(parents=True)
        (inp / "datasets" / "u" / "slug" / built.name).write_bytes(built.read_bytes())
        expected = tmp_path / "work"
    # runner helper
    got = kr.find_bundle_root(inp, tmp_path / "work")
    assert got == expected and (got / "src" / "drago_data" / "__init__.py").exists()
    # the notebook cell itself (up to the pip install), with the input/working roots redirected
    code = _nb_find_cell().split("# Install ONLY")[0]
    code = code.replace("/kaggle/input", str(inp).replace(chr(92), "/")).replace("/kaggle/working/bundle", str(tmp_path / "work").replace(chr(92), "/"))
    ns = {"BUNDLE_SOURCE": "kaggle_dataset", "HUB_REPO": "u/r"}
    exec(compile(code, "cell", "exec"), ns)
    assert (ns["root"] / "src" / "drago_data" / "__init__.py").exists()


def test_bundle_discovery_failure_prints_listing(tmp_path, capsys):
    (tmp_path / "input" / "a").mkdir(parents=True)
    (tmp_path / "input" / "a" / "x.txt").write_text("x")
    assert kr.find_bundle_root(tmp_path / "input", tmp_path / "w") is None
    assert "x.txt" in capsys.readouterr().out
    code = _nb_find_cell().split("# Install ONLY")[0].replace("/kaggle/input", str(tmp_path / "input").replace(chr(92), "/"))
    with pytest.raises(RuntimeError):
        exec(compile(code, "cell", "exec"), {"BUNDLE_SOURCE": "kaggle_dataset", "HUB_REPO": "u/r"})
    assert "x.txt" in capsys.readouterr().out


def test_kaggle_requirements_do_not_touch_preinstalled_packages(tmp_path):
    from drago_data.bundle import KAGGLE_PREINSTALLED
    req = zipfile.ZipFile(build_bundle(REPO_ROOT, tmp_path)).read("requirements-kaggle.txt").decode().lower()
    for pkg in KAGGLE_PREINSTALLED:
        assert pkg not in req
    for pkg in ("numpy", "pyarrow", "scipy"):
        assert pkg not in req
    assert not [l for l in req.split() if "==" in l and l.split("==")[0] in KAGGLE_PREINSTALLED]
    src = "".join(json.loads((REPO_ROOT / "src/drago_data/notebooks/kaggle_data_pipeline.ipynb").read_text(encoding="utf-8"))["cells"][3]["source"])
    assert "--no-deps" in src and "find_spec" in src and "numpy.__version__" in src and "-r" not in src.replace("--no-deps", "")


def test_push_folder_falls_back_without_upload_large_folder(monkeypatch):
    import drago_data.hub as hubmod

    class OldApi(FakeApi):
        def upload_folder(self, **kw):
            self.uploaded = kw
    api = OldApi()
    monkeypatch.setattr(hubmod, "_api", lambda: api)
    hubmod.push_folder("some/dir", "u/r")
    assert api.uploaded["folder_path"] == "some/dir"


# ------------------------------------------------------------------------------------------ Kaggle extraction robustness
def test_bundle_has_no_compressed_assets(tmp_path):
    names = zipfile.ZipFile(build_bundle(REPO_ROOT, tmp_path)).namelist()
    assert not [n for n in names if n.lower().endswith((".gz", ".bz2", ".xz", ".zst", ".tgz")) or (n.endswith(".zip"))]
    assert "configs/data/en_freq.tsv" in names


def test_load_en_freq_accepts_gz_sibling_and_magic_bytes(tmp_path):
    import gzip
    from drago_data.langid import InfraError
    from drago_data.register import load_en_freq
    (tmp_path / "a.tsv").write_text("the\t10\nof\t5\n", encoding="utf-8")
    assert load_en_freq(tmp_path / "a.tsv.gz") == {"the": 10, "of": 5}           # configured .gz, only plain exists
    (tmp_path / "b.tsv.gz").write_bytes(gzip.compress(b"the\t7\n"))
    assert load_en_freq(tmp_path / "b.tsv") == {"the": 7}                         # configured plain, only .gz exists
    (tmp_path / "c.tsv").write_bytes(gzip.compress(b"x\t1\n"))                    # gzip content under a plain name
    assert load_en_freq(tmp_path / "c.tsv") == {"x": 1}
    with pytest.raises(InfraError, match="Files in"):
        load_en_freq(tmp_path / "missing.tsv")


def test_kaggle_extracted_bundle_constructs_pipeline(tmp_path):
    """Unzip the bundle, gunzip any nested .gz the way Kaggle does, run the self-check and build Pipeline from the extracted copy."""
    import gzip, shutil, subprocess, sys
    root = tmp_path / "input" / "ds"
    zipfile.ZipFile(build_bundle(REPO_ROOT, tmp_path / "d")).extractall(root)
    for gz in list(root.rglob("*.gz")):
        gz.with_suffix("").write_bytes(gzip.decompress(gz.read_bytes())); gz.unlink()
    kr.bundle_selfcheck(root, log=lambda *_: None)
    code = ("import sys; sys.path.insert(0, sys.argv[1] + '/src')\n"
            "from drago_data.config import load_pipeline_config; from drago_data.pipeline import Pipeline\n"
            "import drago_data; assert drago_data.__file__.startswith(sys.argv[1]), drago_data.__file__\n"
            "cfg = load_pipeline_config(sys.argv[1] + '/configs/data/pipeline.yaml'); cfg['lid'] = {'backend': 'heuristic'}\n"
            "Pipeline(cfg, sys.argv[2], log=lambda *_: None); print('OK')")
    r = subprocess.run([sys.executable, "-c", code, str(root), str(tmp_path / "out")], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-2000:]
    (root / "configs" / "data" / "en_freq.tsv").unlink()
    with pytest.raises(RuntimeError, match="bundle self-check FAILED"):
        kr.bundle_selfcheck(root, log=lambda *_: None)

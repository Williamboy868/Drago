"""A4: the pinned training skip list. Offline, synthetic shards plus the real s1 stratum counts."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import s1_counts                                                                      # noqa: E402
from drago_train import campaign, shards, skiplist                                    # noqa: E402
from drago_train.recipe import load_recipe                                            # noqa: E402
from drago_train.recipe_loader import RecipeLoader                                    # noqa: E402

REC = load_recipe(ROOT / "configs/train/recipes/c1.yaml")
LIST = ROOT / "configs/train/skip_list_s1.tsv"
V, L = 1024, 64


def test_pinned_file_is_byte_exact():
    raw = LIST.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == skiplist.PINNED_SKIP_SHA256 == "8bee05bbabbfe5920ff6f536f5542607dec481e07e9f7bb7463eaba48f9ca65e"
    lines = raw.decode().splitlines()
    assert lines[0].endswith("n=87") and len(lines) == 88 and b"\r" not in raw
    assert skiplist.PINNED_TRAIN_MANIFEST_SHA256 in lines[0]


def _docs(label, n_docs, rng):
    return [np.concatenate([[1], rng.integers(512, V, int(rng.integers(20, 150)) - 2), [2]]) for _ in range(n_docs)]


def _write(root: Path, spec: dict, drop: dict | None = None, seed=0):
    """spec: label -> (attrs, [docs per shard]). `drop`: {label: {(shard, doc)}} documents left OUT of the written shards (the reference corpus)."""
    rng = np.random.default_rng(seed)
    out, strata = [], {}
    for label, (attrs, per_shard) in spec.items():
        strata[label] = attrs
        for i, nd in enumerate(per_shard):
            docs = _docs(label, nd, rng)
            keys = [shards.doc_key(f"{label}-{i}-{j}") for j in range(nd)]
            gone = (drop or {}).get(label, set())
            kept = [j for j in range(nd) if (i, j) not in gone]
            arr = np.concatenate([docs[j] for j in kept])
            rel = f"{label}-{i:03d}.u16"
            sha, nt = shards.write_shard(root / rel, arr)
            dsha, ndocs = shards.write_docs_index(root / (rel + ".docs"), [len(docs[j]) for j in kept], [keys[j] for j in kept])
            out.append({"file": rel, "sha256": sha, "n_tokens": nt, "n_docs": ndocs, "stratum": label, "split": "train", "docs_file": rel + ".docs", "docs_sha256": dsha})
    shards.write_manifest(root, out, V, strata=strata)


def _attrs(group, source, register, tier="gold"):
    return {"group": group, "source": source, "register": register, "variety": "asante" if group == "akan" else "unknown", "tier": tier,
            "domain": "non_religious", "flesch_50_80": False, "gh": False}


SPEC = {"akan_pure": (_attrs("akan", "fineweb2_twi", "akan_pure"), [30, 30]), "akan_mixed": (_attrs("akan", "ia_akan", "akan_mixed"), [40]),
        "akan_light": (_attrs("akan", "moe_curriculum", "akan_light_mix"), [40]),
        "en_s3": (_attrs("en", "c_fineweb_edu_s3", "na", "na"), [60, 60, 60]), "en_s2": (_attrs("en", "c_fineweb_edu_s2", "na", "na"), [60, 50]),
        "mfm": (_attrs("en", "c_finemath_4plus", "na", "na"), [60, 60]), "mcs": (_attrs("en", "c_cosmo_openstax", "na", "na"), [60])}
SKIP = {"en_s3": [(0, 3), (0, 4), (1, 10), (2, 59)], "mfm": [(0, 0), (1, 30)], "akan_pure": [(0, 5), (1, 0), (1, 29)], "akan_mixed": [(0, 1)]}


def _tsv(path: Path, root: Path, entries: dict, msha: str | None = None, n: int | None = None):
    rows = [f"{label}-{i:03d}.u16\t{j}" for label, es in entries.items() for i, j in es]
    msha = msha or skiplist.manifest_sha256(root)
    path.write_text(f"# drago-train-skip-list v1 shard_set=s1 train_manifest_sha256={msha} n={len(rows) if n is None else n}\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def corp(tmp_path_factory):
    full, ref = tmp_path_factory.mktemp("full"), tmp_path_factory.mktemp("ref")
    _write(full, SPEC)
    _write(ref, SPEC, drop={k: set(v) for k, v in SKIP.items()})
    return full, ref, _tsv(full / "skip.tsv", full, SKIP)


def test_skipping_equals_a_corpus_without_those_documents(corp):
    """Method: the documents (tag included) are dropped from the stratum stream and the stream is re-packed. Every window equals the window of a corpus
    that never contained them, for tagged and untagged strata and across shard boundaries."""
    full, ref, lst = corp
    a = RecipeLoader(full, L, 5, REC, 400_000, skip_list=lst, skip_pins=False, pool_ratio=0.5)
    b = RecipeLoader(ref, L, 5, REC, 400_000, pool_ratio=0.5)
    assert a.skip_sha == hashlib.sha256(lst.read_bytes()).hexdigest() and b.skip_sha is None
    assert a.windows == b.windows and a.strata == b.strata
    assert sum(a.skipped_tokens.values()) > 0 and set(a.skipped_tokens) == set(SKIP)
    for st in a.strata:
        for w in range(a.windows[st]):
            ta, ma = a._window(st, w)
            tb, mb = b._window(st, w)
            assert np.array_equal(ta, tb) and np.array_equal(ma, mb), (st, w)


def test_order_is_a_function_of_seed_manifest_and_skip_sha(corp):
    full, _, lst = corp
    mk = lambda seed, sk: RecipeLoader(full, L, seed, REC, 400_000, skip_list=sk, skip_pins=False, pool_ratio=0.5)       # noqa: E731
    x = mk(3, lst).take(40)
    assert np.array_equal(x, mk(3, lst).take(40)) and not np.array_equal(x, mk(4, lst).take(40))
    a = mk(3, lst)
    a.take(17)
    st = a.state_dict()
    c = mk(3, lst)
    c.load_state_dict(st)
    assert np.array_equal(c.take(10), a.take(10))
    with pytest.raises(ValueError, match="skip list differs"):
        RecipeLoader(full, L, 3, REC, 400_000, pool_ratio=0.5).load_state_dict(st)           # state saved with the list, resumed without it


def test_refuses_on_any_mismatch(corp, tmp_path):
    full, _, lst = corp
    with pytest.raises(ValueError, match="skip list sha256"):                                  # pins on: this list is not the pinned file
        RecipeLoader(full, L, 1, REC, 400_000, skip_list=lst, pool_ratio=0.5)
    ld = lambda p, **k: skiplist.load_skip_list(p, full, shards.read_manifest(full), expect_sha=None, expect_manifest_sha=None, **k)      # noqa: E731
    with pytest.raises(ValueError, match="different train manifest"):
        ld(_tsv(tmp_path / "a.tsv", full, SKIP, msha="0" * 64))
    with pytest.raises(ValueError, match="entries"):
        ld(_tsv(tmp_path / "b.tsv", full, SKIP, n=3))
    with pytest.raises(FileNotFoundError, match="does not exist"):
        ld(_tsv(tmp_path / "c.tsv", full, {"nope": [(0, 1)]}))
    with pytest.raises(ValueError, match="out of range"):
        ld(_tsv(tmp_path / "d.tsv", full, {"mfm": [(0, 9999)]}))
    with pytest.raises(FileNotFoundError):
        ld(tmp_path / "missing.tsv")
    # the pinned file on a manifest that is not the pinned one: refuse
    with pytest.raises(ValueError, match="train manifest sha256"):
        skiplist.load_skip_list(LIST, full, shards.read_manifest(full))
    # a shard listed in the file but absent on disk
    (full / "mfm-001.u16.docs").rename(full / "x.docs")
    try:
        with pytest.raises(FileNotFoundError):
            ld(lst)
    finally:
        (full / "x.docs").rename(full / "mfm-001.u16.docs")


def test_pinned_list_names_only_english_shards_and_is_applied_to_every_phase():
    ents = [ln.split("\t")[0] for ln in LIST.read_text().splitlines()[1:]]
    assert len(ents) == 87 and all(e.startswith("en.") for e in ents)
    cfg = campaign.load()
    nf = campaign.run_spec(cfg, "nf1101", nf_lr=1e-3)
    assert nf["phase"] == "NF"
    for smoke, spec in ((True, campaign.smoke_spec(cfg, 1_000_000, 1e-3)), (False, campaign.run_spec(cfg, "lr0")), (False, nf)):
        a = campaign.train_args(cfg, spec, "/s", "/r", "u/h", None, 1000, smoke=smoke)
        assert a[a.index("--skip-list") + 1] == "pinned"
        campaign.require_skip_list(spec, a)
        with pytest.raises(RuntimeError, match="STOP"):                                         # S3-NF (and every phase) refuses a command without the list
            campaign.require_skip_list(spec, [x for x in a if x not in ("--skip-list", "pinned")])
        with pytest.raises(RuntimeError, match="STOP"):
            campaign.require_skip_list(spec, [*a[:a.index("--skip-list") + 1], "none"])


def test_mixture_shift_on_real_counts_is_negligible():
    """Removed tokens per English stratum estimated as (listed docs) x (stratum mean doc length) from the real counts; the sampling WEIGHTS are untouched
    (they are plan quantities), so what moves is the number of windows of that stratum, hence its epochs."""
    c = s1_counts.counts()
    per = {}
    for ln in LIST.read_text().splitlines()[1:]:
        f = ln.split("\t")[0]
        label = f.rsplit("-t", 1)[0]
        per[label] = per.get(label, 0) + 1
    assert set(per) <= set(c), set(per) - set(c)
    rel = {k: n * c[k]["n_tokens"] / c[k]["n_docs"] / c[k]["n_tokens"] for k, n in per.items()}      # = n_listed / n_docs of the stratum
    en_total = sum(v["n_tokens"] for k, v in c.items() if k.startswith("en."))
    removed = sum(n * c[k]["n_tokens"] / c[k]["n_docs"] for k, n in per.items())
    assert max(rel.values()) < 5e-3 and removed / en_total < 1e-4, (max(rel.values()), removed / en_total)


def test_data_order_fingerprint_changes_with_the_list(corp):
    full, _, lst = corp
    a = RecipeLoader(full, L, 1, REC, 400_000, skip_list=lst, skip_pins=False, pool_ratio=0.5)
    assert a.state_dict()["skip_list_sha256"] == json.loads(json.dumps(a.skip_sha))


def test_epoch_table_and_fingerprint(corp):
    full, _, lst = corp
    mk = lambda **k: RecipeLoader(full, L, k.pop("seed", 1), REC, k.pop("tokens", 400_000), skip_list=lst, skip_pins=False, pool_ratio=k.pop("ratio", 0.5))      # noqa: E731
    a, b = mk(), mk()
    t = a.epoch_table()
    assert set(t) == set(a.strata) and all(v["planned_epochs"] > 0 and v["kept_windows"] <= v["windows"] for v in t.values())
    fa = a.data_order_fingerprint()
    assert fa == b.data_order_fingerprint() and fa["epoch_table"] == t and "excluded_strata" in fa and fa["skip_list_sha256"] == a.skip_sha
    assert mk(tokens=300_000).data_order_fingerprint()["sha256"] != fa["sha256"] and mk(ratio=0.25).data_order_fingerprint()["sha256"] != fa["sha256"]
    b.epoch_table = lambda: {**t, next(iter(t)): {**t[next(iter(t))], "planned_epochs": t[next(iter(t))]["planned_epochs"] + 0.5}}      # a different epoch table alone
    assert b.data_order_fingerprint()["sha256"] != fa["sha256"]


def test_two_runs_differing_only_in_model_share_the_fingerprint(tmp_path):
    """Trainer writes ld.data_order_fingerprint() into run_manifest data.*: a model change does not enter it (CLI, two model sizes, same shards)."""
    import subprocess, os
    root = tmp_path / "sh"
    root.mkdir()
    _write(root, SPEC)
    repo = ROOT
    env = {**os.environ, "PYTHONPATH": str(repo / "src"), "OMP_NUM_THREADS": "1"}
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        env.pop(k, None)
    fps = []
    for name, layers in (("m1", 2), ("m2", 3)):
        y = (repo / "configs/model/tiny.yaml").read_text(encoding="utf-8").replace("vocab_size: 512", f"vocab_size: {V}").replace("name: tiny", f"name: {name}")
        import re
        y = re.sub(r"n_layers?: \d+", f"n_layers: {layers}", y)
        (tmp_path / f"{name}.yaml").write_text(y, encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "drago_train", "train", "--model", str(tmp_path / f"{name}.yaml"), "--shard-root", str(root), "--recipe", "c1", "--skip-list", "none",
                            "--pool-ratio", "0.5", "--run-dir", str(tmp_path / name), "--peak-lr", "3e-3", "--seq-len", "64", "--global-batch-tokens", "2048", "--micro-batch", "8",
                            "--total-tokens", "400000", "--cpu", "--set", "precision=fp32"], env=env, capture_output=True, text=True, timeout=600, cwd=repo)
        assert r.returncode == 0, r.stderr[-1500:]
        d = json.loads((tmp_path / name / "run_manifest.json").read_text(encoding="utf-8"))["data"]
        assert d["epoch_table"] == d["data_order_fingerprint"]["epoch_table"]
        fps.append(d["data_order_fingerprint"]["sha256"])
    assert fps[0] == fps[1]


# ---------------------------------------------------------------------------------------------------------------- subset fetches (Kaggle SMOKE, attempt b)
@pytest.fixture()
def hub(tmp_path):
    """A fake hub (directory laid out like the repo) with the synthetic corpus and a skip list made for its full manifest."""
    d = tmp_path / "hub" / "shards" / "s1" / "train"
    d.mkdir(parents=True)
    _write(d, SPEC)
    return tmp_path / "hub", d, _tsv(tmp_path / "skip.tsv", d, SKIP)


def _fetch(hub_root, dest, limits):
    from drago_train import hubio
    return hubio.fetch_train_shards(hubio.DirReader(hub_root), "s1", dest, limits, log=lambda s: None)


def test_subset_fetch_keeps_unfetched_entries_inactive(hub, tmp_path):
    """Regression, Kaggle SMOKE attempt b: LIMIT_EN_SHARDS fetches a subset, the pinned list names shards outside it, and the loader refused at init.
    SKIP has 10 entries; with one English shard per stratum the three entries in en_s3-001, en_s3-002 and mfm-001 are not fetched."""
    root, full, lst = hub
    man = _fetch(root, tmp_path / "sub", {"en": 1, "akan": None, "*": None})
    assert "subset" in man and "en_s3-001.u16" not in {s["file"] for s in man["shards"]}
    ld = RecipeLoader(tmp_path / "sub", L, 5, REC, 400_000, skip_list=lst, skip_pins=False, pool_ratio=0.5)
    n = sum(len(v) for v in SKIP.values())
    assert (ld.skip["n"], ld.skip["n_active"], ld.skip["n_inactive"], ld.skip["subset"]) == (n, n - 3, 3, True)
    assert ld.skip["inactive_shards"] == ["en_s3-001.u16", "en_s3-002.u16", "mfm-001.u16"]
    assert set(ld.skip["by_shard"]) <= {s["file"] for s in man["shards"]}
    # what is active is really removed: the stream equals the subset of a corpus that never had those documents
    ref = tmp_path / "refhub" / "shards" / "s1" / "train"
    ref.mkdir(parents=True)
    _write(ref, SPEC, drop={k: set(v) for k, v in SKIP.items()})
    _fetch(tmp_path / "refhub", tmp_path / "refsub", {"en": 1, "akan": None, "*": None})
    rl = RecipeLoader(tmp_path / "refsub", L, 5, REC, 400_000, pool_ratio=0.5)               # window by window, as above: the draw ORDER may differ, the plan reads manifest token counts
    assert ld.windows == rl.windows
    for st in ld.strata:
        for w in range(ld.windows[st]):
            (ta, ma), (tb, mb) = ld._window(st, w), rl._window(st, w)
            assert np.array_equal(ta, tb) and np.array_equal(ma, mb), (st, w)


def test_subset_entries_are_still_validated_against_the_full_manifest(hub, tmp_path):
    root, full, lst = hub
    sub = tmp_path / "sub"
    man = _fetch(root, sub, {"en": 1, "akan": None, "*": None})
    ld = lambda p: skiplist.load_skip_list(p, sub, shards.read_manifest(sub), expect_sha=None, expect_manifest_sha=None)      # noqa: E731
    with pytest.raises(FileNotFoundError, match="does not exist"):                           # in neither manifest: a typo, not an unfetched shard
        ld(_tsv(tmp_path / "a.tsv", full, {"nope": [(0, 1)]}))
    with pytest.raises(ValueError, match="out of range"):                                    # an UNFETCHED shard with an impossible document index
        ld(_tsv(tmp_path / "b.tsv", full, {"mfm": [(1, 9999)]}))
    with pytest.raises(ValueError, match="skip list sha256"):                                # the pins stay on for a subset
        RecipeLoader(sub, L, 1, REC, 400_000, skip_list=lst, pool_ratio=0.5)
    gone = sub / "mfm-000.u16.docs"                                                          # a FETCHED shard whose docs table vanished is an error, never "inactive"
    gone.rename(sub / "x")
    with pytest.raises(FileNotFoundError):
        ld(lst)
    (sub / "x").rename(gone)
    full_copy = (sub / "manifest.full.json").read_bytes()
    (sub / "manifest.full.json").unlink()                                                    # no full manifest: nothing to validate against
    with pytest.raises((FileNotFoundError, ValueError), match="manifest"):
        ld(lst)
    (sub / "manifest.full.json").write_bytes(full_copy)
    bad = dict(man, shards=[dict(s, n_docs=s["n_docs"] + 1) if s["file"] == "mfm-000.u16" else s for s in man["shards"]])
    (sub / "manifest.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="full manifest"):                                   # the subset's entry must be the hub's entry
        ld(lst)


def test_full_fetch_stays_strict(hub, tmp_path):
    root, full, lst = hub
    man = _fetch(root, tmp_path / "all", None)
    assert "subset" not in man
    ld = lambda: skiplist.load_skip_list(lst, tmp_path / "all", shards.read_manifest(tmp_path / "all"), expect_sha=None, expect_manifest_sha=None)      # noqa: E731
    s = ld()
    assert s["n"] == s["n_active"] and s["n_inactive"] == 0 and s["inactive_shards"] == [] and s["subset"] is False
    cut = dict(man, shards=[x for x in man["shards"] if x["file"] != "mfm-001.u16"])         # a shard is missing but the manifest does not say `subset`: refuse
    (tmp_path / "all" / "manifest.json").write_text(json.dumps(cut), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        ld()


REAL = Path("D:/drago_work/s1dl/shards/s1/train/manifest.json")


@pytest.mark.skipif(not REAL.is_file(), reason="the real s1 manifest is not on this machine")
def test_the_pinned_list_on_the_real_manifest_with_the_smoke_limit(tmp_path):
    """The exact Kaggle case: real manifest bytes, real pinned list, pins ON, 2 English shards per stratum (empty placeholder files: only names are read)."""
    from drago_train import hubio
    raw = REAL.read_bytes()
    man = json.loads(raw)
    (tmp_path / "manifest.full.json").write_bytes(raw)
    for lim, want in ((2, 15), (None, 87)):
        sub = dict(man, shards=hubio.select_shards(man, {"en": lim, "akan": None, "*": None}))
        if lim:
            sub["subset"] = {"shards_used": len(sub["shards"])}
        for s in sub["shards"]:
            (tmp_path / s["file"]).touch(), (tmp_path / s["docs_file"]).touch()
        (tmp_path / "manifest.json").write_text(json.dumps(sub), encoding="utf-8")
        s = skiplist.load_skip_list(LIST, tmp_path, sub)
        assert (s["n"], s["n_active"], s["n_inactive"]) == (87, want, 87 - want)


# ---------------------------------------------------------------------------------------------------------------- S3-LR / S3-NF never run on a subset
def test_s3_stages_refuse_a_subset(hub, tmp_path, capsys):
    from drago_train.__main__ import main
    root, _, _ = hub
    _fetch(root, tmp_path / "sub", {"en": 1, "akan": None, "*": None})
    _fetch(root, tmp_path / "all", None)
    cfg = campaign.load()
    specs = [campaign.run_spec(cfg, "lr0"), campaign.run_spec(cfg, "nf1101", nf_lr=1e-3)]
    for sp in specs:
        campaign.require_full_shards(sp["stage"], tmp_path / "all")
        with pytest.raises(RuntimeError, match="ALL training shards"):
            campaign.require_full_shards(sp["stage"], tmp_path / "sub")
        with pytest.raises(RuntimeError, match="ALL training shards"):                       # the hub prefix alone is enough (stage tag lost)
            campaign.require_full_shards(None, tmp_path / "sub", sp["prefix"])
        args = campaign.train_args(cfg, sp, tmp_path / "sub", tmp_path / "run", "u/h", None, 1000)         # the notebook's own arguments, through the real CLI
        assert main(args) == 2 and "ALL training shards" in capsys.readouterr().err and not (tmp_path / "run").exists()
    campaign.require_full_shards("SMOKE", tmp_path / "sub", "train/dp-smoke-a/")
    man = json.loads((tmp_path / "sub" / "manifest.json").read_text())                       # a subset whose `subset` field was lost is still recognised
    del man["subset"]
    (tmp_path / "sub" / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(RuntimeError, match="ALL training shards"):
        campaign.require_full_shards("S3-NF", tmp_path / "sub")

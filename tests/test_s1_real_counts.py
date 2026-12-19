"""The loader and the planner on the REAL s1 train stratum counts (fixture: counts only, no text). Regression for the Kaggle SMOKE crash where a stratum
with fewer tokens than one window (fineweb2_fat.akan_mixed.fante.gold.rel, 1,863 tokens) stopped RecipeLoader at init."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import s1_counts                                                                      # noqa: E402
from drago_train import shards                                                        # noqa: E402
from drago_train.recipe import load_recipe, plan_run                                  # noqa: E402
from drago_train.recipe_loader import RecipeLoader                                    # noqa: E402

REC = load_recipe(ROOT / "configs/train/recipes/c1.yaml")
RUNS = {"smoke": (40_000_000, None), "lr": (100_000_000, None), "nf": (400_000_000, 0.133)}
EXPECTED_EXCLUDED = {
    "akan.fineweb2_fat.akan_mixed.fante.gold.rel": 1863, "akan.fineweb2_fat.en_dominant.fante.gold.nonrel": 388,
    "akan.fineweb2_twi.en_dominant.unknown.gold.nonrel": 940, "akan.ia_akan.bilingual_reference.akuapem.gold.rel": 213,
    "akan.ia_akan.bilingual_reference.asante.gold.rel": 285, "akan.ia_akan.bilingual_reference.fante.gold.rel": 241,
    "akan.kasaspeech.akan_light_mix.unknown.gold.nonrel": 20, "akan.kasaspeech.akan_mixed.unknown.gold.nonrel": 794,
    "akan.kasaspeech.en_dominant.unknown.gold.nonrel": 939, "akan.moe_curriculum.en_dominant.fante.gold.nonrel": 718}


def _scaled_shards(root: Path, cap_akan=120_000, cap_en=60_000, V=1024):
    """One shard per stratum with the real stratum names and attributes. Strata under 5,000 tokens keep their REAL token count; the large ones are scaled down."""
    rng = np.random.default_rng(0)
    out, attrs = [], {}
    for label, c in s1_counts.counts().items():
        a = s1_counts.attrs_of(label)
        attrs[label] = a
        real = c["n_tokens"]
        n_tok = real if real < 5000 else min(real, cap_en if a["group"] == "en" else cap_akan)
        avg = max(3.0, real / max(1, c["n_docs"]))
        n_docs = max(1, round(n_tok / avg))
        lens = [max(3, n_tok // n_docs)] * n_docs
        lens[-1] += n_tok - sum(lens)
        docs = [np.concatenate([[1], rng.integers(512, V, ln - 2), [2]]) for ln in lens]
        rel = f"{label}-000.u16"
        sha, nt = shards.write_shard(root / rel, np.concatenate(docs))
        dsha, nd = shards.write_docs_index(root / (rel + ".docs"), lens, [shards.doc_key(f"{label}-{i}") for i in range(n_docs)])
        out.append({"file": rel, "sha256": sha, "n_tokens": nt, "n_docs": nd, "stratum": label, "split": "train", "docs_file": rel + ".docs", "docs_sha256": dsha})
    shards.write_manifest(root, out, V, strata=attrs)


@pytest.fixture(scope="module")
def real_shapes(tmp_path_factory):
    root = tmp_path_factory.mktemp("s1real")
    _scaled_shards(root)
    return root


@pytest.mark.parametrize("run", sorted(RUNS))
def test_loader_initialises_on_real_stratum_shapes(real_shapes, run):
    total, ratio = RUNS[run]
    ld = RecipeLoader(real_shapes, 2048, 1100, REC, total, pool_ratio=ratio)
    ex = {e["stratum"]: e for e in ld.excluded_strata}
    assert "akan.fineweb2_fat.akan_mixed.fante.gold.rel" in ex                       # the stratum that crashed the Kaggle SMOKE
    assert {k: e["tokens"] for k, e in ex.items()} == {k: v for k, v in EXPECTED_EXCLUDED.items() if k in ex}
    assert all(e["windows"] == 0 for e in ex.values())
    assert set(ld.strata).isdisjoint(ex) and len(ld.strata) > 20                      # every kept stratum holds a window
    for p, x in ld.excluded_weight.items():
        assert 0.0 <= x < 1e-3, (p, x)                                               # the redistributed weight is negligible
    for e in ld.excluded_strata:
        assert e["weight_redistributed_pro_rata_over_remaining_strata"] == ld.excluded_weight
    x = ld.take(4)                                                                    # and it yields batches
    assert x.shape[-1] == 2049


def test_excluded_set_is_deterministic(real_shapes):
    a = RecipeLoader(real_shapes, 2048, 1, REC, 40_000_000)
    b = RecipeLoader(real_shapes, 2048, 2, REC, 40_000_000)
    assert [e["stratum"] for e in a.excluded_strata] == [e["stratum"] for e in b.excluded_strata]


def test_plan_on_real_counts_akan_share_lr_vs_nf():
    st = s1_counts.planner_strata()
    share = {}
    for run, (total, ratio) in RUNS.items():
        p = plan_run(REC, st, total, ratio)
        share[run] = sum(v for k, v in p.seen.items() if st[k]["group"] == "akan") / total
    assert abs(share["lr"] - share["nf"]) / share["nf"] < 0.05                         # statistician bound (5% relative); measured 3.327% vs 3.319%
    assert 0.03 < share["nf"] < 0.04


def test_real_counts_epoch_findings():
    """Reported, not tuned: no stratum is seen more than 17 epochs; every stratum above 4 epochs is gold Akan; English stays below 1 epoch."""
    st = s1_counts.planner_strata()
    for run, (total, ratio) in RUNS.items():
        rows = [r for r in s1_counts.realised_epochs(REC, total, ratio) if r["epochs"] is not None]
        assert max(r["epochs"] for r in rows) < 17.0, run
        assert all(st[r["stratum"]]["group"] == "akan" for r in rows if r["epochs"] > 4), run
        assert all(r["epochs"] < 1.0 for r in rows if st[r["stratum"]]["group"] == "en"), run

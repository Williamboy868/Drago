"""Recipe planner (RFC-0002 section 0 arithmetic) and the recipe loader (tags, dropout, mask, proxy subsample, exact resume). Offline, synthetic shards."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drago_train import shards                                                       # noqa: E402
from drago_train.recipe import load_recipe, plan_run                                 # noqa: E402
from drago_train.recipe_loader import RecipeLoader                                   # noqa: E402

REC = ROOT / "configs/train/recipes"


def S(source, register, tokens, tier="gold", rel=False, group="akan", variety="asante", fl=False, gh=False):
    return {"group": group, "source": source, "register": register, "variety": variety, "tier": tier,
            "domain": "religious" if rel else "non_religious", "flesch_50_80": fl, "gh": gh, "tokens": int(tokens)}


def ledger_strata():
    """Akan pool shaped like the RFC-0002 0.2 ledger (religious split is an assumption, see the report); English/maths pools from the ledger."""
    M = 1e6
    s = {}
    s["a.twi.pure.rel"] = S("fineweb2_twi", "akan_pure", 3.0 * M, rel=True)
    s["a.twi.light.rel"] = S("fineweb2_twi", "akan_light_mix", 2.9 * M, rel=True)
    s["a.twi.pure"] = S("fineweb2_twi", "akan_pure", 1.0 * M)
    s["a.moe.pure"] = S("moe_curriculum", "akan_pure", 1.2 * M)
    s["a.moe.light"] = S("moe_curriculum", "akan_light_mix", 0.0 + 0.01 * M)
    s["a.ia.light"] = S("ia_akan", "akan_light_mix", 1.5 * M)
    s["a.ia.mixed"] = S("ia_akan", "akan_mixed", 1.5 * M)
    s["a.ia.bil"] = S("ia_akan", "bilingual_reference", 2.03 * M)
    s["a.waxal.endom"] = S("waxal_aka", "en_dominant", 0.07 * M)
    s["a.pod.pure"] = S("ghana_podcasts", "akan_pure", 11.0 * M, tier="silver")
    s["a.pod.light"] = S("ghana_podcasts", "akan_light_mix", 14.4 * M, tier="silver")
    s["a.pod.mixed"] = S("ghana_podcasts", "akan_mixed", 5.2 * M, tier="silver")
    s["e.s3"] = S("c_fineweb_edu_s3", "na", 3.6e9, group="en", variety="unknown", tier="na")
    s["e.s3.fl"] = S("c_fineweb_edu_s3", "na", 1.2e9, group="en", variety="unknown", tier="na", fl=True)
    s["e.s2"] = S("c_fineweb_edu_s2", "na", 0.8e9, group="en", variety="unknown", tier="na")
    s["e.s2.gh"] = S("c_fineweb_edu_s2", "na", 0.1e9, group="en", variety="unknown", tier="na", gh=True)
    s["m.fm"] = S("c_finemath_4plus", "na", 0.30e9, group="en", variety="unknown", tier="na")
    s["m.cs"] = S("c_cosmo_openstax", "na", 0.06e9, group="en", variety="unknown", tier="na")
    return s


def tot(plan, pred, st):
    return sum(v for k, v in plan.seen.items() if pred(st[k]))


def test_c1_plan_obeys_caps_at_3b():
    st = ledger_strata()
    p = plan_run(load_recipe(REC / "c1.yaml"), st, 3_000_000_000)
    akan = tot(p, lambda a: a["group"] == "akan", st)
    assert 0.03 < akan / 3e9 < 0.05                                      # gold Akan about 3.7% in the RFC; this synthetic pool gives a similar order
    assert tot(p, lambda a: a["domain"] == "religious", st) <= 0.1 * akan + 1
    mixed = tot(p, lambda a: a["register"] in ("akan_mixed", "en_dominant"), st)
    bil = tot(p, lambda a: a["register"] == "bilingual_reference", st)
    assert mixed <= 0.25 * (akan - bil) + 1
    assert tot(p, lambda a: a["tier"] == "silver", st) == 0
    assert not [o for o in p.over_cap if st[o["stratum"]]["group"] == "akan"]
    for ph in p.phases:
        assert abs(sum(ph["weights"].values()) - 1) < 1e-9
    dec = p.phases[1]
    dk = sum(dec["weights"].get(k, 0) * dec["tokens"] for k in st if st[k]["group"] == "akan")
    dbil = sum(dec["weights"].get(k, 0) * dec["tokens"] for k in st if st[k]["register"] == "bilingual_reference")
    dmix = sum(dec["weights"].get(k, 0) * dec["tokens"] for k in st if st[k]["register"] in ("akan_mixed", "en_dominant"))
    assert dbil <= 0.1 * dk + 1 and dmix <= 0.1 * (dk - dbil) + 1          # row 28 and row 26 in the decay phase
    assert max(p.epochs[k] for k in p.epochs if st[k]["group"] == "akan" and st[k]["domain"] != "religious") <= 16 + 1e-6
    assert max(p.epochs[k] for k in p.epochs if st[k]["domain"] == "religious") <= 8 + 1e-6


def test_sv_silver_dose_pure_first_stable_only():
    st = ledger_strata()
    p = plan_run(load_recipe(REC / "sv.yaml"), st, 3_000_000_000)
    silver = tot(p, lambda a: a["tier"] == "silver", st)
    assert abs(silver - 0.30e9) < 1e3                                      # min(16 x 30.6M, 10% of 3.0B)
    assert abs(p.seen["a.pod.pure"] - 16 * 11.0e6) < 1e3                   # pure first, at the 16-epoch cap
    rest = (p.seen["a.pod.light"] + p.seen["a.pod.mixed"]) / (14.4e6 + 5.2e6)
    assert abs(rest - (0.30e9 - 16 * 11.0e6) / 19.6e6) < 0.01              # the remainder at one common epoch count (6.3)
    dec = p.phases[1]["weights"]
    assert not any(st[k]["tier"] == "silver" for k in dec)                  # gold-only decay phase
    assert p.phases[0]["weights"].get("a.pod.pure", 0) > 0


def test_pool_ratio_proxy_scaling_and_over_cap_flag():
    st = ledger_strata()
    r = load_recipe(REC / "c1.yaml")
    p48 = plan_run(r, st, 400_000_000)
    assert abs(p48.ratio - 0.4 / 3.0) < 1e-9
    assert max(p48.epochs[k] for k in p48.epochs if st[k]["group"] == "akan") <= 16 + 1e-6
    assert abs(p48.akan_share["stable"] - plan_run(r, st, 3_000_000_000).akan_share["stable"]) < 1e-9   # same share: the pool shrinks, the epochs do not
    small = copy.deepcopy(st)
    small["e.s3"]["tokens"] = 0.3e9
    small["e.s3.fl"]["tokens"] = 0.1e9
    p4 = plan_run(r, small, 4_000_000_000)
    assert any(o["stratum"] in ("e.s3", "e.s3.fl") for o in p4.over_cap)    # flagged, not hidden


def test_e1_placement_maths_ramp_and_flesch_band():
    st = ledger_strata()
    p = plan_run(load_recipe(REC / "e1.yaml"), st, 3_000_000_000)
    assert p.akan_share["decay"] > 1.5 * p.akan_share["stable"]
    maths = {n: sum(w for k, w in ph["weights"].items() if k.startswith("m.")) for n, ph in zip(("stable", "decay"), p.phases)}
    assert abs(maths["stable"] - 0.04) < 1e-6 and abs(maths["decay"] - 0.14) < 1e-6
    assert "e.s3" not in p.phases[1]["weights"] and "e.s3.fl" in p.phases[1]["weights"]   # decay English: Flesch band only
    assert "e.s3" in p.phases[0]["weights"]
    r = copy.deepcopy(load_recipe(REC / "e1.yaml"))
    r["akan"]["decay_rebalance"] = False                                  # the row-28 swap moves extra pure tokens into the decay; switch it off to read the placement itself
    q = plan_run(r, st, 3_000_000_000)
    for k in ("a.moe.pure", "a.ia.light"):
        assert abs(q.phases[1]["weights"].get(k, 0) * q.phases[1]["tokens"] / q.seen[k] - 0.6) < 1e-6
    assert abs(q.phases[1]["weights"]["a.twi.pure"] * q.phases[1]["tokens"] / q.seen["a.twi.pure"] - 0.2) < 1e-6   # other sources: uniform in time


def test_gh_multiplier_and_arms_are_configs_only():
    st = ledger_strata()
    p = plan_run(load_recipe(REC / "c1.yaml"), st, 3_000_000_000)
    w = p.phases[0]["weights"]
    ratio = (w["e.s2.gh"] / st["e.s2.gh"]["tokens"]) / (w["e.s2"] / st["e.s2"]["tokens"])
    assert abs(ratio - 2.0) < 1e-9                                         # .gh x2 as a sampling-rate multiplier
    for name in ("c1", "e1", "sv", "nt", "cont_plus1b", "cont_plus0p5b"):
        load_recipe(REC / f"{name}.yaml")
    assert load_recipe(REC / "nt.yaml")["tags"]["enabled"] is False
    c = plan_run(load_recipe(REC / "cont_plus1b.yaml"), st, 1_000_000_000)
    assert 0.01 < c.akan_share["cont"] < 0.04
    assert len([1 for f in (ROOT / "src/drago_train").glob("recipe*.py") if "e1" in f.read_text(encoding="utf-8").lower().replace("level", "")]) == 0   # no arm named in code


# ------------------------------------------------------------------------------------------------ loader on real (synthetic) shards
V = 700


def build_shards(root: Path, spec: dict, seed: int = 0, tokens_per_shard: int = 3000):
    """spec: label -> (attrs, n_shards). Documents `bos body eos`, random ids in [512, V)."""
    rng = np.random.default_rng(seed)
    out, strata = [], {}
    for label, (attrs, n_shards) in spec.items():
        strata[label] = {k: v for k, v in attrs.items() if k != "tokens"}
        for i in range(n_shards):
            docs, lens, keys, n = [], [], [], 0
            while n < tokens_per_shard:
                ln = int(rng.integers(20, 120))
                d = np.concatenate([[1], rng.integers(512, V, ln - 2), [2]])
                docs.append(d)
                lens.append(ln)
                keys.append(shards.doc_key(f"{label}-{i}-{len(docs)}"))
                n += ln
            arr = np.concatenate(docs)
            rel = f"{label}-{i:03d}.u16"
            sha, nt = shards.write_shard(root / rel, arr)
            dsha, nd = shards.write_docs_index(root / (rel + ".docs"), lens, keys)
            out.append({"file": rel, "sha256": sha, "n_tokens": nt, "n_docs": nd, "stratum": label, "split": "train", "docs_file": rel + ".docs", "docs_sha256": dsha})
    shards.write_manifest(root, out, V, strata=strata)
    return out


def tiny_recipe(tags=True, dropout=0.15):
    r = load_recipe(REC / "c1.yaml")
    r = copy.deepcopy(r)
    r["tags"]["enabled"] = tags
    r["tags"]["dropout"] = dropout
    return r


SPEC = {
    "akan_pure": (S("fineweb2_twi", "akan_pure", 0), 3),
    "akan_mixed": (S("ia_akan", "akan_mixed", 0), 1),
    "akan_light": (S("moe_curriculum", "akan_light_mix", 0), 1),
    "en_s3": (S("c_fineweb_edu_s3", "na", 0, group="en", variety="unknown", tier="na"), 4),
    "en_s2": (S("c_fineweb_edu_s2", "na", 0, group="en", variety="unknown", tier="na"), 2),
    "mfm": (S("c_finemath_4plus", "na", 0, group="en", variety="unknown", tier="na"), 2),
    "mcs": (S("c_cosmo_openstax", "na", 0, group="en", variety="unknown", tier="na"), 1),
}


@pytest.fixture()
def shard_dir(tmp_path):
    build_shards(tmp_path, SPEC)
    return tmp_path


def expected_stream(root, loader, st):
    """Brute force: concatenate the stratum's documents, insert the tag after bos of every non-dropped tag-eligible document."""
    toks = []
    tag = loader._tag_id(st)
    for s in loader._shards[st]:
        t = np.frombuffer((root / s["file"]).read_bytes(), dtype="<u2").astype(np.int64)
        d = shards.read_docs_index(root / s["docs_file"])
        off = 0
        for n, key in zip(d["n"], d["key"]):
            doc = t[off:off + int(n)].tolist()
            off += int(n)
            if tag is not None and int(key) / 2.0 ** 64 >= loader.dropout:
                doc = doc[:1] + [tag] + doc[1:]
            toks += doc
    return np.asarray(toks)


def test_windows_equal_brute_force_tagged_stream_and_mask(shard_dir):
    ld = RecipeLoader(shard_dir, 64, 3, tiny_recipe(), 200_000)
    for st in ("akan_pure", "akan_mixed", "akan_light", "en_s3"):
        e = expected_stream(shard_dir, ld, st)
        tag = ld._tag_id(st)
        assert (tag is not None) == (st in ("akan_pure", "akan_mixed"))     # light mix and English are never tagged
        for w in (0, 1, ld.windows[st] // 2, ld.windows[st] - 1):
            t, m = ld._window(st, w)
            assert np.array_equal(t, e[w * 64:w * 64 + 65])
            tgt = e[w * 64 + 1:w * 64 + 65]
            assert np.array_equal(m, tgt != tag) if tag is not None else m.all()
    ld.close()


def test_tag_dropout_fraction_and_tag_follows_bos(shard_dir):
    ld = RecipeLoader(shard_dir, 64, 3, tiny_recipe(), 200_000)
    e = expected_stream(shard_dir, ld, "akan_pure")
    bos = np.where(e == 1)[0]
    tagged = [i for i in bos if i + 1 < len(e) and e[i + 1] == 3]
    assert 0.7 < len(tagged) / len(bos) < 0.97                              # about 85% tagged
    ld0 = RecipeLoader(shard_dir, 64, 3, tiny_recipe(dropout=0.0), 200_000)
    e0 = expected_stream(shard_dir, ld0, "akan_pure")
    assert all(e0[i + 1] == 3 for i in np.where(e0 == 1)[0] if i + 1 < len(e0))
    assert set(np.unique(e)) <= set(range(512, V)) | {1, 2, 3}
    ld.close(), ld0.close()


def test_tags_off_gives_identical_untagged_stream(shard_dir):
    ld = RecipeLoader(shard_dir, 64, 3, tiny_recipe(tags=False), 200_000)
    x, m = ld.take_masked(40)
    assert m.all() and 3 not in x and 4 not in x
    ld.close()


def test_exact_resume_and_seed_determinism(shard_dir):
    r = tiny_recipe()
    a = RecipeLoader(shard_dir, 64, 7, r, 100_000)
    x1 = a.take(25)
    st = a.state_dict()
    rest = a.take(120)
    b = RecipeLoader(shard_dir, 64, 7, r, 100_000)
    assert np.array_equal(b.take(25), x1)
    c = RecipeLoader(shard_dir, 64, 7, r, 100_000)
    c.load_state_dict(st)
    assert np.array_equal(c.take(120), rest) and c.state_dict() == a.state_dict()
    assert not np.array_equal(RecipeLoader(shard_dir, 64, 8, r, 100_000).take(25), x1)
    with pytest.raises(ValueError):
        RecipeLoader(shard_dir, 64, 7, r, 99_999).load_state_dict(st)           # different run size
    other = copy.deepcopy(r)
    other["tags"]["dropout"] = 0.5
    with pytest.raises(ValueError):
        RecipeLoader(shard_dir, 64, 7, other, 100_000).load_state_dict(st)      # different recipe
    for ld in (a, b, c):
        ld.close()


def test_phase_weights_drive_the_draws_and_akan_epochs(shard_dir):
    r = tiny_recipe()
    ld = RecipeLoader(shard_dir, 64, 1, r, 60_000, pool_ratio=0.05)     # explicit pool ratio: the fixture pools are tiny, the default 60k/3B ratio would starve Akan
    n_total = 60_000 // 64
    ld.take(n_total)
    share = {st: ld.counts[st] / ld.n for st in ld.strata}
    assert share["en_s3"] > 0.5 and 0 < share["akan_pure"] < 0.2
    assert ld.counts["akan_pure"] == 0 or ld.epochs()["akan_pure"] > 0
    ld.close()


def test_proxy_subsample_is_fixed_across_seeds_and_shrinks_pool(shard_dir):
    r = tiny_recipe()
    a = RecipeLoader(shard_dir, 64, 1, r, 3_000_000_000 // 30)                  # 0.1B run: ratio 0.033
    b = RecipeLoader(shard_dir, 64, 2, r, 3_000_000_000 // 30)
    assert a.ratio < 0.05 and len(a.active["akan_pure"]) == max(1, int(np.ceil(a.ratio * a.windows["akan_pure"])))
    assert np.array_equal(a.active["akan_pure"], b.active["akan_pure"])         # same pool for every seed (UNSPECIFIED IN RFC-0002; config subsample_seed)
    assert len(a.active["en_s3"]) == a.windows["en_s3"]                         # English is never subsampled
    a.close(), b.close()


def test_continuation_starts_from_p1_counts(shard_dir):
    r = tiny_recipe()
    p1 = RecipeLoader(shard_dir, 64, 5, r, 100_000)
    p1.take(200)
    cont = RecipeLoader(shard_dir, 64, 5, r, 100_000, start_counts=p1.state_dict()["counts"])
    assert cont.counts == p1.counts and cont.n == 0
    cont.take(5)
    p1.close(), cont.close()


def test_held_out_split_is_never_read(tmp_path):
    spec = {"akan_pure": (S("fineweb2_twi", "akan_pure", 0), 2), "en_s3": (S("c_fineweb_edu_s3", "na", 0, group="en", variety="unknown", tier="na"), 2),
            "mfm": (S("c_finemath_4plus", "na", 0, group="en", variety="unknown", tier="na"), 1), "mcs": (S("c_cosmo_openstax", "na", 0, group="en", variety="unknown", tier="na"), 1),
            "en_s2": (S("c_fineweb_edu_s2", "na", 0, group="en", variety="unknown", tier="na"), 1)}
    ms = build_shards(tmp_path, spec)
    import json
    m = json.loads((tmp_path / "manifest.json").read_text())
    for s in m["shards"]:
        if s["stratum"] == "akan_pure":
            s["split"] = "val"
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        RecipeLoader(tmp_path, 64, 0, tiny_recipe(), 60_000, pool_ratio=0.05)                    # its only Akan shards are held out: the loader cannot use them

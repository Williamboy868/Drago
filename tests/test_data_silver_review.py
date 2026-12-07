"""Native-speaker scoring kit for the silver speech gate: sampling, audio fetch (local parquet stand-in), zip/sheet, scoring. No network."""
import csv
import io
import json
import wave
import zipfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from drago_data import cli, silver_review as sr, silver_score as ss
from drago_data.xlsx_lite import read_xlsx, write_xlsx

_REAL = sr.HFAudioFetcher
SRCS = ("ghana_podcasts", "kumawood_stt", "twi_health_google")


def wav_bytes(seconds: float, rate: int = 1000) -> bytes:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1), w.setsampwidth(1), w.setframerate(rate)
        w.writeframes(b"\x80" * int(seconds * rate))
    return b.getvalue()


def make_pool(n_per=120, surv=0.8, only_survivors=False):
    pool = []
    for s in SRCS:
        for i in range(n_per):
            pool.append({"source": s, "audio_id": f"{s}_{i}.wav", "transcript": " ".join(f"nsɛm{k}" for k in range(3 + i % 9)),
                         "alt_transcript": None, "group": f"ep{i // 10}", "start": None, "end": None,
                         "agreement": (0.6 + (i % 40) / 100) if s == "twi_health_google" else None,
                         "drop_reason": None, "in_training_unit": (i % 10) < surv * 10, "sample_key": f"{s}{i:04d}"})
    return [r for r in pool if r["in_training_unit"]] if only_survivors else pool


def write_audio_repo(root: Path, n_per=120, long_every=37):
    """One train parquet per source (10 rows per row group) + a decoy eval file; returns the sources config."""
    cfg = {}
    for s in SRCS:
        d = root / s / "data"
        d.mkdir(parents=True)
        rows = [{"bytes": wav_bytes(31 if i % long_every == 0 and i else 1), "path": f"clips/{s}_{i}.wav"} for i in range(n_per)]
        t = pa.table({"audio": pa.array(rows, type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]))})
        pq.write_table(t, d / "train-00000.parquet", row_group_size=10)
        pq.write_table(pa.table({"audio": pa.array([{"bytes": b"x", "path": f"{s}_1.wav"}], type=t.schema.field("audio").type)}),
                       d / "test-00000.parquet")
        cfg[s] = {"repo": f"o/{s}", "path_prefix": "data"}
    return cfg


def fetcher(root: Path, cfg):
    return _REAL(cfg, lister=lambda repo, prefix: [f"data/{p.name}" for p in sorted((root / repo.split("/")[1] / "data").glob("*.parquet"))],
                             opener=lambda repo, f: open(root / repo.split("/")[1] / f, "rb"), log=lambda *a: None)


# ----------------------------------------------------------------------------------------------- xlsx / sampling
def test_xlsx_roundtrip_with_validation(tmp_path):
    p = tmp_path / "a.xlsx"
    write_xlsx(p, [{"name": "W", "header": ["clip_id", "x", "lang"], "rows": [["C001", 3, "twi"], ["C002", None, "a & <b>\nline2"]],
                    "lists": {2: ["twi", "english"]}, "int_cols": [1]}])
    got = read_xlsx(p)["W"]
    assert got[0] == ["clip_id", "x", "lang"] and got[1] == ["C001", "3", "twi"] and got[2][2] == "a & <b>\nline2" and got[2][1] is None
    xml = zipfile.ZipFile(p).read("xl/worksheets/sheet1.xml").decode()
    assert 'type="list"' in xml and 'type="whole"' in xml


def test_allocate_minimum_caps_and_total():
    a = sr.allocate(200, {"a": 1000, "b": 20, "c": 50}, minimum=40)
    assert a["b"] == 20 and a["c"] >= 40 and sum(a.values()) == 200
    assert sr.allocate(200, {"a": 100, "b": 100, "c": 100}, minimum=40) == {"a": 67, "b": 67, "c": 66} or sum(sr.allocate(200, {"a": 100, "b": 100, "c": 100}, minimum=40).values()) == 200
    assert sum(sr.allocate(10, {"a": 5, "b": 5, "c": 5}, minimum=40).values()) == 10          # minimums that do not fit are shaved


def test_load_pool_keeps_only_filter_survivors(tmp_path):
    pool = make_pool(20)
    d = tmp_path / "native_review" / "kumawood_stt"
    d.mkdir(parents=True)
    (d / "s1.json").write_text(json.dumps([r for r in pool if r["source"] == "kumawood_stt"]), encoding="utf-8")
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "native_review_ghana_podcasts.jsonl").write_text(
        "\n".join(json.dumps(r) for r in pool if r["source"] == "ghana_podcasts") + "\n", encoding="utf-8")
    got = sr.load_pool(tmp_path, SRCS)
    assert {r["source"] for r in got} == {"kumawood_stt", "ghana_podcasts"} and all(r["in_training_unit"] for r in got)
    assert len(got) == 2 * 16


def test_draw_is_reproducible_stratified_and_seed_sensitive():
    banded = sr.assign_bands(make_pool(120, only_survivors=True))
    s1, rep = sr.draw_sample(banded, 200, 40, "seedA")
    s2, _ = sr.draw_sample(banded, 200, 40, "seedA")
    s3, _ = sr.draw_sample(banded, 200, 40, "seedB")
    ids = lambda s: sorted((r["source"], r["audio_id"]) for r in s)  # noqa: E731
    assert ids(s1) == ids(s2) and ids(s1) != ids(s3) and len(s1) == 200
    per = Counter(r["source"] for r in s1)
    assert min(per.values()) >= 40 and max(per.values()) - min(per.values()) <= 1
    for s in SRCS:                                                      # three bands each get a near-equal share
        b = Counter(r["band"] for r in s1 if r["source"] == s)
        assert set(b) == set(sr.BANDS) and max(b.values()) - min(b.values()) <= 1
    assert rep["twi_health_google"]["band_basis"] == "two_asr_agreement" and rep["kumawood_stt"]["band_basis"] == "transcript_length_proxy"
    assert all(r["in_training_unit"] for r in s1)


def test_small_source_gets_all_its_clips_and_exclusion_replaces():
    pool = make_pool(120, only_survivors=True)
    pool = [r for r in pool if r["source"] != "kumawood_stt" or r["audio_id"].endswith(("_0.wav", "_1.wav", "_2.wav"))]
    banded = sr.assign_bands(pool)
    s, rep = sr.draw_sample(banded, 150, 40)
    assert rep["kumawood_stt"]["quota"] == 3 and len(s) == 150 and rep["ghana_podcasts"]["quota"] == 74
    victim = (s[0]["source"], s[0]["audio_id"])
    s2, _ = sr.draw_sample(banded, 150, 40, exclude={victim})
    assert victim not in {(r["source"], r["audio_id"]) for r in s2} and len(s2) == len(s)


# ----------------------------------------------------------------------------------------------- audio fetch + kit
def test_fetcher_reads_only_wanted_rows_and_skips_eval_files(tmp_path):
    cfg = write_audio_repo(tmp_path)
    f = fetcher(tmp_path, cfg)
    got = f.fetch("kumawood_stt", {"kumawood_stt_5.wav", "kumawood_stt_77.wav", "missing.wav", "kumawood_stt_1.wav"})
    assert set(got) == {"kumawood_stt_5.wav", "kumawood_stt_77.wav", "kumawood_stt_1.wav"}   # decoy test-file row never used
    data, ext = got["kumawood_stt_5.wav"]
    assert ext == "wav" and sr.audio_duration(data, ext) == pytest.approx(1.0) and data[:4] == b"RIFF"
    assert got["kumawood_stt_1.wav"][0] != b"x"


def build(tmp_path, **kw):
    cfg = write_audio_repo(tmp_path / "hf")
    return sr.build_review(make_pool(120, only_survivors=True), fetcher(tmp_path / "hf", cfg), tmp_path / "rev", log=lambda *a: None, **kw)


def test_build_review_kit_end_to_end(tmp_path):
    m = build(tmp_path)
    assert m["n_clips"] == 200 and m["shortfall"] == 0 and m["n_double_rated"] == 40
    z = zipfile.ZipFile(tmp_path / "rev" / "silver_review.zip")
    names = set(z.namelist())
    assert {"scoring_sheet.xlsx", "scoring_sheet.csv", "INSTRUCTIONS.md"} <= names
    audio = [n for n in names if n.startswith("audio/")]
    assert len(audio) == 200
    for n in audio:                                                     # nothing over 30 s made it in
        assert sr.audio_duration(z.read(n), "wav") <= 30
    rows = list(csv.DictReader(io.StringIO(z.read("scoring_sheet.csv").decode("utf-8-sig"))))
    assert list(rows[0]) == sr.COLUMNS and len(rows) == 240
    assert {r["audio_file"] for r in rows} == set(audio)
    assert [r["rater"] for r in rows] == ["W"] * 120 + ["Y"] * 120                   # one block per rater
    dbl = [r for r in rows if r["double_rated"] == "yes"]
    assert len(dbl) == 80 and {r["clip_id"] for r in dbl if r["rater"] == "W"} == {r["clip_id"] for r in dbl if r["rater"] == "Y"}
    assert [r["clip_id"] for r in rows if r["rater"] == "W" and r["double_rated"] == "yes"] != \
        [r["clip_id"] for r in rows if r["rater"] == "Y" and r["double_rated"] == "yes"]
    assert all(r["transcript_word_count"] == str(len(r["machine_transcript"].split())) for r in rows)
    assert all(r["words_wrong"] == "" for r in rows)
    x = read_xlsx(io.BytesIO(z.read("scoring_sheet.xlsx")))
    assert set(x) == {"W", "Y"} and len(x["W"]) == 121 and x["W"][0] == sr.COLUMNS
    text = z.read("INSTRUCTIONS.md").decode()
    assert "words_wrong" in text and len(text.splitlines()) < 60
    man = json.loads((tmp_path / "rev" / "manifest.json").read_text(encoding="utf-8"))
    assert len(man["clips"]) == 200 and all(v["source"] in SRCS for v in man["clips"].values())
    per = Counter(v["source"] for v in man["clips"].values())
    assert min(per.values()) >= 40
    assert not (tmp_path / "rev" / "silver_review").exists()                          # staging dir cleaned up


def test_long_clips_skipped_and_replaced_from_same_stratum(tmp_path):
    m = build(tmp_path)
    assert m["skipped"]["longer_than_30s_no_word_timestamps"] >= 1                    # ids %37==0 are 31 s in the fixture
    assert m["n_clips"] == 200


def test_kit_is_reproducible(tmp_path):
    a = build(tmp_path / "a")
    b = build(tmp_path / "b")
    assert {(v["source"], v["audio_id"]) for v in a["clips"].values()} == {(v["source"], v["audio_id"]) for v in b["clips"].values()}
    assert {k: v["raters"] for k, v in a["clips"].items()} == {k: v["raters"] for k, v in b["clips"].items()}


# ----------------------------------------------------------------------------------------------- scoring
def fill(path_csv: Path, out_csv: Path, wrong_by_source: dict[str, float], noise=0, usable="yes"):
    """Simulate raters: words_wrong = round(rate * words) (+noise for rater Y)."""
    rows = list(csv.DictReader(open(path_csv, encoding="utf-8-sig")))
    for r in rows:
        w = int(r["transcript_word_count"])
        r["words_wrong"] = str(max(0, round(wrong_by_source[r["source"]] * w) + (noise if r["rater"] == "Y" else 0)))
        r["language"], r["usable"], r["variety_guess"] = "twi", usable, "asante"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return rows


@pytest.fixture()
def kit(tmp_path):
    build(tmp_path)
    zipfile.ZipFile(tmp_path / "rev" / "silver_review.zip").extract("scoring_sheet.csv", tmp_path / "x")
    return tmp_path / "x" / "scoring_sheet.csv"


def test_score_pass_per_source_and_pooled(kit, tmp_path):
    fill(kit, tmp_path / "f.csv", {s: 0.10 for s in SRCS})
    r = ss.score([tmp_path / "f.csv"], boot=500)
    assert r["status"] == "COMPLETE" and r["n_clips_scored"] == 200 and r["gate"]["verdict"] == "PASS"
    assert r["overall_all_sources"]["error_rate"] == pytest.approx(0.10, abs=0.02)
    for s in SRCS:
        v = r["per_source"][s]
        assert v["source_verdict"] == "PASS" and v["ci95"][0] <= v["error_rate"] <= v["ci95"][1] and v["usable_share"] == 1.0
    assert r["agreement"]["n_double_rated_scored"] == 40 and r["agreement"]["share_within_1_word_or_10pct"] == 1.0
    assert r["agreement"]["kappa_usable"] is None or r["agreement"]["kappa_usable"] == 1.0
    p = ss.write_score(r, tmp_path / "out")
    assert json.loads(p.read_text(encoding="utf-8"))["gate"]["verdict"] == "PASS" and p.name == "silver_score.json"


def test_bad_source_dropped_alone_and_pooled_fail(kit, tmp_path):
    fill(kit, tmp_path / "f.csv", {"ghana_podcasts": 0.5, "kumawood_stt": 0.1, "twi_health_google": 0.1})
    r = ss.score([tmp_path / "f.csv"], boot=300)
    assert r["dropped_sources"] == ["ghana_podcasts"] and r["per_source"]["ghana_podcasts"]["source_verdict"].startswith("FAIL")
    assert r["gate"]["verdict"] == "PASS" and set(r["surviving_sources"]) == {"kumawood_stt", "twi_health_google"}   # survivors are fine
    assert r["overall_all_sources"]["error_rate"] > 0.20                                                           # all-source pooled is not
    fill(kit, tmp_path / "g.csv", {"ghana_podcasts": 0.25, "kumawood_stt": 0.25, "twi_health_google": 0.25})
    g = ss.score([tmp_path / "g.csv"], boot=300)
    assert g["gate"]["verdict"] == "FAIL" and not g["dropped_sources"] and "25" in g["gate"]["reason"] or g["gate"]["verdict"] == "FAIL"
    h = ss.score([fill(kit, tmp_path / "h.csv", {s: 0.9 for s in SRCS}) and tmp_path / "h.csv"], boot=200)
    assert h["gate"]["verdict"] == "FAIL" and len(h["dropped_sources"]) == 3


def test_agreement_detects_disagreement_and_unusable_share(kit, tmp_path):
    fill(kit, tmp_path / "f.csv", {s: 0.2 for s in SRCS}, noise=6, usable="no")
    r = ss.score([tmp_path / "f.csv"], boot=200)
    assert r["agreement"]["mean_abs_diff_words_wrong"] == pytest.approx(6, abs=0.01) and r["agreement"]["share_within_1_word_or_10pct"] < 1
    assert r["overall_all_sources"]["usable_share"] == 0.0 and r["per_source"]["kumawood_stt"]["error_rate_usable_only"] is None


def test_incomplete_sheet_gives_no_verdict_unless_allowed(kit, tmp_path):
    rows = fill(kit, tmp_path / "f.csv", {s: 0.1 for s in SRCS})
    for r in rows[:5]:
        r["words_wrong"] = ""
    with open(tmp_path / "f.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    r = ss.score([tmp_path / "f.csv"], boot=100)
    assert r["status"] == "INCOMPLETE" and r["gate"]["verdict"] == "INCOMPLETE" and len(r["unscored"]) == 5
    assert ss.score([tmp_path / "f.csv"], boot=100, allow_incomplete=True)["gate"]["verdict"] == "PASS"


def test_invalid_entry_is_reported_clearly(kit, tmp_path):
    rows = fill(kit, tmp_path / "f.csv", {s: 0.1 for s in SRCS})
    rows[0]["words_wrong"] = "three"
    with open(tmp_path / "f.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with pytest.raises(ValueError, match="not a whole number"):
        ss.score([tmp_path / "f.csv"], boot=50)


def test_xlsx_sheets_from_two_raters_merge(kit, tmp_path):
    """Each rater fills only their own tab of their own copy of the xlsx; the two files merge."""
    z = zipfile.ZipFile(tmp_path / "rev" / "silver_review.zip")
    z.extract("scoring_sheet.xlsx", tmp_path / "x")
    grid = read_xlsx(tmp_path / "x" / "scoring_sheet.xlsx")
    head = grid["W"][0]
    ci = {h: i for i, h in enumerate(head)}
    for who in ("W", "Y"):
        sheets = []
        for tab in ("W", "Y"):
            rows = [list(r) + [None] * (len(head) - len(r)) for r in grid[tab][1:]]
            if tab == who:
                for r in rows:
                    r[ci["words_wrong"]], r[ci["language"]], r[ci["usable"]] = "1", "twi", "yes"
            sheets.append({"name": tab, "header": head, "rows": rows})
        write_xlsx(tmp_path / f"sheet_{who}.xlsx", sheets)
    r = ss.score([tmp_path / "sheet_W.xlsx", tmp_path / "sheet_Y.xlsx"], boot=100)
    assert r["status"] == "COMPLETE" and r["n_ratings_scored"] == 240 and r["agreement"]["mean_abs_diff_words_wrong"] == 0


# ----------------------------------------------------------------------------------------------- CLI + notebook
def test_cli_silver_review_and_score(tmp_path, monkeypatch, capsys):
    out = tmp_path / "drago_data"
    d = out / "native_review"
    for s in SRCS:
        (d / s).mkdir(parents=True)
        (d / s / "shard.json").write_text(json.dumps([r for r in make_pool(120) if r["source"] == s]), encoding="utf-8")
    cfg = write_audio_repo(tmp_path / "hf")
    monkeypatch.setattr(sr, "HFAudioFetcher", lambda c, log=print: fetcher(tmp_path / "hf", cfg))
    rc = cli.main(["silver-review", "--out", str(out), "--repo-root", str(Path(__file__).resolve().parents[1]), "--review-dir", str(tmp_path / "kit")])
    assert rc == 0 and (tmp_path / "kit" / "silver_review.zip").exists()
    zipfile.ZipFile(tmp_path / "kit" / "silver_review.zip").extract("scoring_sheet.csv", tmp_path / "x")
    fill(tmp_path / "x" / "scoring_sheet.csv", tmp_path / "x" / "filled.csv", {s: 0.05 for s in SRCS})
    assert cli.main(["silver-score", "--sheet", str(tmp_path / "x" / "filled.csv"), "--boot", "100", "--score-out", str(tmp_path / "res")]) == 0
    assert json.loads((tmp_path / "res" / "silver_score.json").read_text(encoding="utf-8"))["gate"]["verdict"] == "PASS"


def test_notebook_has_optional_review_cell():
    nb = json.loads((Path(__file__).resolve().parents[1] / "src/drago_data/notebooks/kaggle_data_pipeline.ipynb").read_text(encoding="utf-8"))
    src = "".join(c["source"][i] for c in nb["cells"] if c["cell_type"] == "code" for i in range(len(c["source"])))
    assert "BUILD_REVIEW_KIT = False" in src and "build_silver_review_kit" in src and "/kaggle/working/silver_review" in src


# ----------------------------------------------------------------------------------------------- register stratification / pool / labels
def test_sample_stratified_by_register_from_survivors_only_with_source_minimum():
    pool = make_pool(n_per=300, only_survivors=True)
    for r in pool:                                           # skewed registers: few mixed clips in the pool
        k = int(r["audio_id"].rsplit("_", 1)[1].split(".")[0])
        r["register"] = "akan_mixed" if k % 10 == 7 else ("akan_light_mix" if k % 10 < 3 else "akan_pure")
    banded = sr.assign_bands(pool)
    chosen, rep = sr.draw_sample(banded, 200, 40)
    assert len(chosen) == 200 and all(r["in_training_unit"] for r in chosen)
    for s in SRCS:
        assert sum(r["source"] == s for r in chosen) >= 40
        rq = rep[s]["by_register"]
        assert set(rq) == {"akan_pure", "akan_light_mix", "akan_mixed"} and max(rq.values()) - min(rq.values()) <= 1   # equal split over registers
    kit_rows = sr.make_rows([dict(r, clip_id=f"C{i}", audio_file="a.wav") for i, r in enumerate(chosen[:6])], {f"C{i}": ["W"] for i in range(6)})
    assert all(row["register"] in ("akan_pure", "akan_light_mix", "akan_mixed") for row in kit_rows["W"]) and "register" in sr.COLUMNS


def test_load_pool_keeps_register_and_ignores_non_survivors(tmp_path):
    recs = [{"source": "ghana_podcasts", "audio_id": f"a{i}.wav", "transcript": "nsɛm bi", "in_training_unit": i % 2 == 0, "drop_reason": None,
             "register": "akan_mixed" if i % 4 == 0 else ""} for i in range(8)]
    f = tmp_path / "p.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    pool = sr.load_pool(f)
    assert len(pool) == 4 and {r["register"] for r in pool} == {"akan_mixed", "unknown"}


def test_overlap_is_labelled_intra_rater_consistency(kit, tmp_path):
    fill(kit, tmp_path / "f.csv", {s: 0.10 for s in SRCS})
    r = ss.score([tmp_path / "f.csv"], boot=200)
    assert r["agreement"]["metric"] == "intra-rater consistency" and r["agreement"]["passes"] == ["W", "Y"]
    assert set(r["per_register_descriptive"]) == set(SRCS)
    assert "intra-rater" in sr.INSTRUCTIONS and "ALONE" in sr.INSTRUCTIONS

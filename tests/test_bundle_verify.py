"""Chain bundles as zip OR as the folder Kaggle extracts from an uploaded zip (content-verified, copied to WORK)."""
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
DIST = REPO / "dist"

from drago_train import bundle_verify as bv                                             # noqa: E402
from drago_train import chain, chain_env                                                # noqa: E402

FROZEN, MAIN = DIST / bv.FROZEN_ZIP, DIST / bv.MAIN_ZIP
pytestmark = pytest.mark.skipif(not (FROZEN.is_file() and MAIN.is_file()), reason="dist bundles not built")


def pins():
    return hashlib.sha256(MAIN.read_bytes()).hexdigest(), hashlib.sha256(zipfile.ZipFile(MAIN).read(bv.MANIFEST)).hexdigest()


def put(inp: Path, which: str, route: str, outer: str = "ds") -> Path:
    z = FROZEN if which == "frozen" else MAIN
    d = inp / outer
    d.mkdir(parents=True, exist_ok=True)
    if route == "zip":
        shutil.copyfile(z, d / z.name)
        return d / z.name
    zipfile.ZipFile(z).extractall(d / z.stem / "deep")                                   # Kaggle: a folder at any depth
    (d / "dataset-metadata.json").write_text("{}")
    (d / z.stem / "BUNDLE_MANIFEST.json.outer").write_text("x")                           # outer-folder extras Kaggle may add
    return d / z.stem / "deep"


def resolve(inp, work):
    return bv.resolve(inp, work, *pins())


def test_frozen_pin_matches_the_frozen_zip():
    assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == bv.FROZEN_ZIP_SHA256 == chain_env.FROZEN_SHA256
    assert hashlib.sha256(zipfile.ZipFile(FROZEN).read(bv.MANIFEST)).hexdigest() == bv.FROZEN_MANIFEST_SHA256


@pytest.mark.parametrize("fr,mn", [("zip", "zip"), ("folder", "folder"), ("zip", "folder"), ("folder", "zip")])
def test_zip_extracted_and_mixed_routes(tmp_path, fr, mn):
    put(tmp_path / "in", "frozen", fr, "a")
    put(tmp_path / "in", "main", mn, "b")
    r = resolve(tmp_path / "in", tmp_path / "work")
    assert r["frozen"]["route"] == ("zip" if fr == "zip" else "folder") and r["main"]["route"] == ("zip" if mn == "zip" else "folder")
    assert r["frozen"]["zip_sha256"] == bv.FROZEN_ZIP_SHA256 and r["main"]["zip_sha256"] == pins()[0]          # the same bundle ids as the zip route
    for n in ("frozen", "main"):
        assert (r[n]["root"] / "src" / "drago_train" / "__init__.py").is_file()
        assert not bv.check_tree(Path(r[n]["root"]), bv.FROZEN_MANIFEST_SHA256 if n == "frozen" else pins()[1])
    assert r["frozen"]["root"] != r["main"]["root"]


@pytest.mark.parametrize("order", [("frozen", "main"), ("main", "frozen")])
def test_both_folders_in_either_order_are_told_apart_by_content(tmp_path, order):
    for i, w in enumerate(order):                                       # folder names and creation order must not matter (a name that lies is the worst case)
        put(tmp_path / "in", w, "folder", f"{i}-{'main' if w == 'frozen' else 'frozen'}")
    r = resolve(tmp_path / "in", tmp_path / "work")
    assert (r["main"]["root"] / "src/drago_train/bundle_verify.py").is_file()               # the main bundle has it, the frozen 48M one does not
    assert not (r["frozen"]["root"] / "src/drago_train/bundle_verify.py").is_file()
    assert r["frozen"]["zip_sha256"] == bv.FROZEN_ZIP_SHA256


def test_tampered_file_stops_with_a_clear_message(tmp_path):
    put(tmp_path / "in", "frozen", "zip", "a")
    root = put(tmp_path / "in", "main", "folder", "b")
    f = root / "src" / "drago_train" / "recipe.py"
    f.write_text(f.read_text() + "\n# edited\n")
    with pytest.raises(bv.BundleError, match=r"recipe\.py: sha256 differs"):
        resolve(tmp_path / "in", tmp_path / "work")
    assert not (tmp_path / "work" / "bundle_main").exists()


def test_missing_and_unexpected_files_stop(tmp_path):
    put(tmp_path / "in", "frozen", "zip", "a")
    root = put(tmp_path / "in", "main", "folder", "b")
    (root / "src" / "drago_train" / "recipe.py").unlink()
    with pytest.raises(bv.BundleError, match=r"missing file src/drago_train/recipe\.py"):
        resolve(tmp_path / "in", tmp_path / "work")
    shutil.rmtree(tmp_path / "in" / "b")
    root = put(tmp_path / "in", "main", "folder", "c")
    (root / "src" / "drago_train" / "evil.py").write_text("print(1)")
    with pytest.raises(bv.BundleError, match="unexpected python file src/drago_train/evil.py"):
        resolve(tmp_path / "in", tmp_path / "work2")
    (root / "src" / "drago_train" / "evil.py").unlink()
    (root / "src" / "drago_train" / "notes.txt").write_text("extra non-python files are ignored")
    assert resolve(tmp_path / "in", tmp_path / "work3")["main"]["route"] == "folder"


def test_wrong_bundle_or_absent_bundle_stops(tmp_path):
    put(tmp_path / "in", "frozen", "folder", "a")                            # only the frozen folder: no main bundle at all
    with pytest.raises(bv.BundleError, match="main bundle .* not found"):
        resolve(tmp_path / "in", tmp_path / "work")
    with pytest.raises(bv.BundleError, match="main bundle"):
        bv.resolve(tmp_path / "in", tmp_path / "work2", "0" * 64, "1" * 64)  # wrong pins: nothing matches
    (tmp_path / "in2").mkdir()
    (tmp_path / "in2" / bv.MAIN_ZIP).write_bytes(b"not the bundle")
    put(tmp_path / "in2", "frozen", "zip", "a")
    with pytest.raises(bv.BundleError, match="zip sha256"):
        resolve(tmp_path / "in2", tmp_path / "w3")


def test_a_swapped_manifest_is_caught(tmp_path):
    put(tmp_path / "in", "frozen", "zip", "a")
    root = put(tmp_path / "in", "main", "folder", "b")
    m = root / bv.MANIFEST
    m.write_text(m.read_text().replace("src/drago_train/recipe.py", "src/drago_train/recipe_x.py"))      # hide a file by editing the list
    with pytest.raises(bv.BundleError, match="not the pinned"):
        resolve(tmp_path / "in", tmp_path / "work")


def test_kaggle_env_takes_the_folder_route_and_records_the_zip_ids(tmp_path):
    put(tmp_path / "in", "frozen", "folder", "a")
    put(tmp_path / "in", "main", "folder", "b")
    sha, msha = pins()
    env = chain_env.KaggleEnv("u/r", tmp_path / "w", tmp_path / "in", 0, 2, {}, {}, sha, main_manifest_sha256=msha)
    assert env.sha == {"frozen": bv.FROZEN_ZIP_SHA256, "main": sha}
    with pytest.raises(chain.Halt, match="BundleError|not the pinned|main bundle"):
        chain_env.KaggleEnv("u/r", tmp_path / "w2", tmp_path / "in", 0, 2, {}, {}, "0" * 64, main_manifest_sha256="1" * 64)


def test_embedded_bundle_verify_in_the_notebook_is_the_current_source():
    import json
    nb = json.loads((DIST / "kaggle_drago_chain.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    cur = (REPO / "src/drago_train/bundle_verify.py").read_text(encoding="utf-8")
    assert repr(cur) in src and hashlib.sha256(cur.encode()).hexdigest() in src
    assert pins()[0] in src and pins()[1] in src

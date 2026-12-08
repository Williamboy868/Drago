"""Regenerates kaggle_tokenizer.ipynb (trains the Drago tokenizer v0 on the cleaned data). Run: uv run python src/drago_data/notebooks/_build_tokenizer.py"""
import json
from pathlib import Path

MD = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
CODE = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def cells():
    return [
MD("""
# Drago tokenizer v0 (byte-level BPE)

**What this does.** It reads the cleaned data (`final/`) from your **private** Hugging Face dataset repo, builds a training sample (all gold Akan text, silver Akan under a cap, a fixed-size English sample, Twi up-sampled by temperature sampling), trains a byte-level BPE tokenizer, measures its quality on a held-back slice of that sample and uploads the result to `tokenizer/<version>/vocab=<N>/` in the same repo (one commit). CPU only, Internet on. It never writes anywhere outside `tokenizer/`.

**Before the first real run (once):** upload the nine benchmark blocklists, from your computer in the repo root (the notebook refuses to run without them, and tells you which are missing):

```
HF_TOKEN=<your write token> uv run python -m drago_data push-blocklist --hub-repo <HUB_REPO> \\
  --blocklist state/handoff/blocklist_afrimgsm_twi.txt --blocklist state/handoff/blocklist_afrimmlu_twi.txt \\
  --blocklist state/handoff/blocklist_afrisenti_twi.txt --blocklist state/handoff/blocklist_arc_easy.txt \\
  --blocklist state/handoff/blocklist_asantetwisenti.txt --blocklist state/handoff/blocklist_blimp.txt \\
  --blocklist state/handoff/blocklist_gsm8k.txt --blocklist state/handoff/blocklist_mafand_en_twi.txt \\
  --blocklist state/handoff/blocklist_reasoning_primitives.txt
```

**First run:** leave `SMOKE = True`. It builds a tiny fake dataset inside the notebook, trains a toy tokenizer and uploads nothing. Then set `SMOKE = False`.

**Retraining after the look-alike table review:** edit `configs/data/tokenizer_lookalikes_extra.yaml` (and/or `akan_normalisation.yaml`), rebuild and re-upload the code bundle, then run this notebook once with a new `TOKENIZER_VERSION` (e.g. `v1`). Nothing else changes; special-token ids are fixed.

**Sessions** last at most 12 hours. The run stops starting new vocabulary sizes when the remaining time would not fit another one. Nothing partial is uploaded.
"""),
CODE("""
# ---- SETTINGS: edit this cell only ----------------------------------------------------------------------------------------------
HUB_REPO = "YOUR_HF_USER/drago-p1-data"   # private dataset repo (read final/, write tokenizer/ only); refused if public
SMOKE = True                             # FIRST RUN: tiny fake data, toy vocabulary, nothing uploaded. Then False.
MAX_HOURS = 11                           # wall-clock budget of this session
VOCAB_SIZES = [40960]                    # default; add 32768 and/or 49152 to train alternatives on the SAME sample in this session
TOKENIZER_VERSION = "v0"                 # upload path: tokenizer/<version>/vocab=<N>/
CONFIRM_OVERWRITE = False                # True only to replace an existing version (otherwise the run stops before doing any work)
INCLUDE_SILVER = True                    # silver Akan (machine transcripts) in the sample
SILVER_MAX_BYTES = 100_000_000           # cap on silver bytes (0 = no cap)
ENGLISH_BYTES = 1_500_000_000            # size of the English sample in UTF-8 bytes (about 0.35 B tokens)
TEMPERATURE = 3.3                        # Twi up-sampling: group share ~ natural_tokens ** (1 / TEMPERATURE); larger = flatter
TEMPERATURE_LEVEL = "variety"            # "variety" (English + asante/akuapem/fante/unknown) or "language" (English vs Akan)
MAX_REPEAT = 6.0                         # an Akan group is repeated at most this many times
INCLUDE_REGISTERS = ["akan_pure", "akan_light_mix", "akan_mixed", "en_dominant", "bilingual_reference"]
BUNDLE_SOURCE = "kaggle_dataset"         # "kaggle_dataset" or "hub" (HUB_REPO/code/drago_data_bundle.zip)
OUT = "/kaggle/working/tokenizer_out"
"""),
CODE("""
# ---- Environment check (the token is only put into os.environ, never printed) ----
import os, socket, time
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
T0 = time.time()
problems = []
if not SMOKE:
    try:
        socket.gethostbyname("huggingface.co")
    except OSError:
        problems.append("Internet is OFF: sidebar Settings > Internet > On (may need phone verification).")
    if not os.environ.get("HF_TOKEN"):
        try:
            from kaggle_secrets import UserSecretsClient
            os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            problems.append("Secret HF_TOKEN missing: Add-ons > Secrets > add HF_TOKEN (write token) and tick 'Attached' for this notebook.")
if problems:
    raise RuntimeError("Environment check failed:" + chr(10) + chr(10).join("- " + p for p in problems))
print("environment ok" + (" (SMOKE: no hub, no token needed)" if SMOKE else " (internet reachable, HF_TOKEN present)"))
"""),
CODE("""
# ---- Get the code (bundle) and install the pinned tokenizers library ----
import importlib.util, subprocess, sys, zipfile
from pathlib import Path
root = None
if BUNDLE_SOURCE == "kaggle_dataset":
    INPUT = Path("/kaggle/input")
    hits = sorted(INPUT.rglob("src/drago_data/__init__.py")) if INPUT.exists() else []
    if hits:
        root = hits[0].parents[2]
    else:
        zips = sorted(INPUT.rglob("drago_data_bundle*.zip")) if INPUT.exists() else []
        if zips:
            root = Path("/kaggle/working/bundle")
            zipfile.ZipFile(zips[0]).extractall(root)
    if root is None:
        listing = [str(p) for p in sorted(INPUT.rglob("*"))[:50]] if INPUT.exists() else []
        print("/kaggle/input listing (first 50):", *listing, sep=chr(10))
        raise RuntimeError("No bundle under /kaggle/input. Add your private Kaggle Dataset (Add Input) containing drago_data_bundle.zip.")
else:
    from huggingface_hub import hf_hub_download
    zp = hf_hub_download(repo_id=HUB_REPO, repo_type="dataset", filename="code/drago_data_bundle.zip")
    root = Path("/kaggle/working/bundle")
    zipfile.ZipFile(zp).extractall(root)
import yaml
PIN = yaml.safe_load((root / "configs" / "data" / "tokenizer.yaml").read_text(encoding="utf-8"))["library"]["pin"]
from importlib.metadata import version as _v, PackageNotFoundError
try:
    have = _v("tokenizers")
except PackageNotFoundError:
    have = None
if have != PIN:       # exact pin: the vocabulary hash is only reproducible with the same library version. --no-deps: never touches numpy etc.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"tokenizers=={PIN}"], check=True)
for need, mod in {"numpy": "numpy", "pyarrow": "pyarrow", "pyyaml": "yaml", "huggingface_hub": "huggingface_hub"}.items():
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", need], check=True)
sys.path.insert(0, str(root / "src"))
import drago_data, tokenizers, numpy, pyarrow
print("code root:", root, "| tokenizers", tokenizers.__version__, "(pin " + PIN + ")", "| numpy", numpy.__version__, "| pyarrow", pyarrow.__version__)
"""),
CODE("""
# ---- Bundle self-check FIRST (every config parses, the tokenizer files exist, the library matches the pin) ----
from drago_data import kaggle_runner as kr
from drago_data.tok import selfcheck
kr.bundle_selfcheck(root)
selfcheck.run(root)
"""),
CODE("""
# ---- Data source: the private hub (real run) or a tiny fake dataset made right here (SMOKE) ----
from drago_data.tok import run as tok_run, smoke
from drago_data.tok.sources import HubSource, LocalSource
from drago_data.tok.config import load_tok_config
SETTINGS = {"include_silver": INCLUDE_SILVER, "silver_max_bytes": SILVER_MAX_BYTES, "english_bytes": ENGLISH_BYTES, "temperature": TEMPERATURE,
            "temperature_level": TEMPERATURE_LEVEL, "max_repeat": MAX_REPEAT, "include_registers": INCLUDE_REGISTERS}
hub = None
if SMOKE:
    smoke.make_fixture("/kaggle/working/tok_smoke_hub" if Path("/kaggle/working").exists() else "tok_smoke_hub")
    src = LocalSource("/kaggle/working/tok_smoke_hub" if Path("/kaggle/working").exists() else "tok_smoke_hub")
    VOCABS, SETTINGS["english_bytes"], STRICT = [1100], 150_000, False
    print("SMOKE: fake data, toy vocabulary 1100, nothing is uploaded")
else:
    from drago_data.hub import HubState, ensure_private
    hub = HubState(HUB_REPO)
    hub.remaining_s = lambda: max(0.0, MAX_HOURS * 3600 - (time.time() - T0))
    ensure_private(hub.api, HUB_REPO)
    src = HubSource(hub, "/kaggle/working/tok_dl")
    VOCABS, STRICT = list(VOCAB_SIZES), True
    print(f"REAL RUN on {HUB_REPO}; vocab sizes {VOCABS}; will write only under tokenizer/{TOKENIZER_VERSION}/")
print("ESTIMATES (not measured): sample build 1-3 h (dominated by downloading ~4-6 GB of English shards and 13-gram checks), training 0.3-1 h per vocabulary size, peak RAM 8-16 GB of 29 GB.")
"""),
CODE("""
# ---- Build the sample, train, evaluate, upload (one commit). Refuses early if the nine blocklists or the target version are not OK. ----
result = tok_run.run(src, OUT, hub, vocab_sizes=VOCABS, settings=SETTINGS, version=TOKENIZER_VERSION, confirm_overwrite=CONFIRM_OVERWRITE,
                     max_hours=MAX_HOURS, strict=STRICT, require_blocklists=True, t0=T0)
"""),
CODE("""
# ---- Report: send this block back ----
import json as _json
print("==== SEND THIS BACK ====")
for V, r in result["results"].items():
    m = r["meta"]
    print(f"vocab {V}: sha256 {m['vocab_sha256']}")
    print("  bytes/token:", _json.dumps({k: round(v, 3) for k, v in m["report_summary"].items() if v}, ensure_ascii=False))
    rep = r["report"]
    print("  e-open/o-open words split into more than", rep["eps_open_words"]["split_more_than_N"], "pieces:", rep["eps_open_words"]["share_split_more_than_N"])
    print("  tokens never used:", rep["tokens_never_used"])
print("sample manifest sha256:", result["manifest"]["sample_manifest_sha256"])
print("removed by rule:", result["manifest"]["removed"], result["manifest"]["removed_by_blocklist"])
print("uploaded:", result["uploaded"] or "(nothing: SMOKE)")
print("hours used:", round((time.time() - T0) / 3600, 2))
print("==== SEND THIS BACK ====")
print("The full report (markdown + json) is in", result["dir"], "and, in a real run, under tokenizer/" + TOKENIZER_VERSION + "/ on the hub.")
"""),
    ]


def main():
    nb = {"cells": cells(), "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    Path(__file__).with_name("kaggle_tokenizer.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

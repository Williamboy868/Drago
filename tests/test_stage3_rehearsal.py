"""The Stage 3 notebook, end to end and offline (tests/stage3_rehearsal.py, synthetic corpus with the real shard and stratum names): SMOKE, then one S3-LR run.
Regression for two Kaggle crashes at loader init: a stratum under one window (attempt a), a skip list naming unfetched shards (attempt b)."""
import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stage3_fake_hf as fake                                                          # noqa: E402
import stage3_rehearsal as rh                                                          # noqa: E402


def test_notebook_smoke_then_lr_rehearsal(tmp_path):
    rh.prepare(tmp_path, None, steps=13, bundle=None)
    for phase in ("SMOKE", "LR"):
        out = rh.run_phase(tmp_path, phase, timeout=1800)
        print(rh.check(tmp_path, phase, out))


def test_fake_hub_calls_bind_to_the_real_library():
    """The fake accepts no argument the installed huggingface_hub would reject (the Kaggle image's version may still differ)."""
    import huggingface_hub as real
    assert "rehearsal" not in real.__version__
    pairs = [(fake.hf_hub_download, real.hf_hub_download)] + [(getattr(fake.HfApi, n), getattr(real.HfApi, n)) for n in ("repo_info", "list_repo_tree", "get_paths_info", "upload_file")]
    for f, r in pairs:
        rp = inspect.signature(r).parameters
        for name, p in inspect.signature(f).parameters.items():
            assert name in rp, (f.__name__, name)
            assert p.kind == inspect.Parameter.KEYWORD_ONLY or rp[name].kind == p.kind, (f.__name__, name)

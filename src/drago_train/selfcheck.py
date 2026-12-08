"""Offline self-check of an extracted code bundle (or the repo): configs parse, parameter counts equal the RFC-0003 figures, a tiny model
trains one step, a shard/loader/checkpoint round trip works. No GPU, no network, no hub. Raises RuntimeError listing every problem."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path


def run(root: str | Path, log=print) -> None:
    root = Path(root)
    problems: list[str] = []
    sys.path.insert(0, str(root / "src"))
    try:
        import torch
        from drago_model import build_model, count_unique_parameters, load_model_config
        from drago_train import shards
        from drago_train.ckpt import CheckpointManager
        from drago_train.config import load_train_config
        from drago_train.loader import ShardLoader
        for name in ("p48", "s89_dense", "twin138_dense", "tiny"):
            p = root / "configs" / "model" / f"{name}.yaml"
            if not p.is_file():
                problems.append(f"missing configs/model/{name}.yaml")
                continue
            cfg = load_model_config(p)
            n = count_unique_parameters(cfg)
            if cfg.rfc_expected_params is not None and n != cfg.rfc_expected_params:
                problems.append(f"{name}: {n} != RFC figure {cfg.rfc_expected_params}")
        load_train_config(root / "configs" / "train" / "dense_base.yaml")
        with tempfile.TemporaryDirectory() as td:
            tiny = load_model_config(root / "configs" / "model" / "tiny.yaml")
            shards.make_synthetic(td, tokens_per_shard=3000, vocab_size=tiny.vocab_size)
            ld = ShardLoader(td, 32, 0, verify=True)
            b = torch.from_numpy(ld.take(2))
            ld.close()
            m = build_model(tiny, 0)
            loss = m(b[:, :-1], b[:, 1:])[0]
            loss.backward()
            if not torch.isfinite(loss):
                problems.append("tiny model loss is not finite")
            ck = CheckpointManager(Path(td) / "ck")
            ck.save(1, m.state_dict(), {"x": 1})
            got = ck.load_latest()
            if got is None or not torch.equal(got[0]["embed.weight"], m.embed.weight):
                problems.append("checkpoint round trip failed")
    except Exception as e:  # noqa: BLE001
        problems.append(f"{type(e).__name__}: {e}")
    finally:
        if str(root / "src") in sys.path:
            sys.path.remove(str(root / "src"))
    if problems:
        raise RuntimeError("drago_train self-check FAILED:\n- " + "\n- ".join(problems))
    log("drago_train self-check ok: configs parse, parameter counts equal RFC-0003, tiny train step, shard + checkpoint round trip")

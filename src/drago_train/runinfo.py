"""Run manifest pieces: git commit, code-bundle identity, hardware/software fingerprint (for src/infra/ENVIRONMENT.md)."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def git_info() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
    try:
        commit = run("rev-parse", "HEAD")
        if commit:
            return {"commit": commit, "dirty": bool(run("status", "--porcelain", "--", "src", "configs"))}
    except Exception:  # noqa: BLE001
        pass
    bm = ROOT / "BUNDLE_MANIFEST.json"                    # running from the code bundle (no .git)
    if bm.is_file():
        return {"commit": "bundle:" + hashlib.sha256(bm.read_bytes()).hexdigest()[:16], "dirty": False}
    return {"commit": "unknown", "dirty": None}


def fingerprint() -> dict:
    fp = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(), "torch": torch.__version__,
          "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
          "cuda_available": torch.cuda.is_available(), "gpus": []}
    try:
        import safetensors, numpy
        fp["safetensors"], fp["numpy"] = safetensors.__version__, numpy.__version__
    except Exception:  # noqa: BLE001
        pass
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            fp["gpus"].append({"name": p.name, "capability": f"{p.major}.{p.minor}", "memory_gb": round(p.total_memory / 2**30, 2)})
        try:
            fp["nccl"] = ".".join(map(str, torch.cuda.nccl.version()))
        except Exception:  # noqa: BLE001
            fp["nccl"] = None
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
            fp["driver"] = out.stdout.strip().splitlines()[0] if out.stdout.strip() else None
        except Exception:  # noqa: BLE001
            fp["driver"] = None
    else:
        fp["cpu_threads"] = torch.get_num_threads()
    return fp


def dump(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)


def file_sha256(path: Path) -> str | None:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def lock_sha256() -> str | None:
    """sha256 of the lab's uv.lock (shipped in the code bundle next to src/)."""
    return file_sha256(ROOT / "uv.lock")

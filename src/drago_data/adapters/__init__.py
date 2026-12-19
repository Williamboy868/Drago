from .base import Adapter, http_get  # noqa: F401
from .local import LocalAdapter  # noqa: F401
from .manifests import MoEManifestAdapter, IAManifestAdapter  # noqa: F401
from .hf import HFParquetAdapter  # noqa: F401


def build_adapter(name: str, cfg: dict, fetcher=None, repo_root=None, silver_cfg=None):
    t = cfg["type"]
    if t == "moe_manifest":
        return MoEManifestAdapter(name, cfg, fetcher=fetcher, repo_root=repo_root)
    if t == "ia_manifest":
        return IAManifestAdapter(name, cfg, fetcher=fetcher, repo_root=repo_root)
    if t == "local":
        return LocalAdapter(name, cfg)
    if t == "hf_parquet":
        return HFParquetAdapter(name, cfg)
    if t == "hf_files":
        from .hf_files import HFFilesAdapter
        return HFFilesAdapter(name, cfg)
    if t in ("speech_hf", "speech_local"):
        from .speech import SpeechHFAdapter, SpeechLocalAdapter
        return (SpeechHFAdapter if t == "speech_hf" else SpeechLocalAdapter)(name, cfg, silver_cfg=silver_cfg)
    raise ValueError(f"unknown adapter type {t!r} for source {name}")

"""Drago P1 data-preparation pipeline (filtering, normalisation, deduplication).

Data infrastructure only: no model or method code. See DESIGN.md.
"""
__version__ = "0.1.0"

import os as _os

# Large remote parquets time out at huggingface_hub's 10 s default. Must be set before huggingface_hub is first imported
# (the Kaggle notebook also sets it in its first cell); an explicit user value wins.
_os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
_os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

"""Adapter base class and a bounded-timeout HTTP fetcher (never fetches without a timeout)."""
from __future__ import annotations

import time
import urllib.request
from typing import Any, Callable, Iterator

from ..schema import Doc

USER_AGENT = "drago-data-pipeline/0.1 (research; polite)"


def http_get(url: str, timeout: float = 60.0, retries: int = 3, backoff: float = 5.0) -> bytes:
    last: Exception | None = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - https URLs from our manifests only
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(backoff * (i + 1))
    raise RuntimeError(f"fetch failed after {retries} tries: {url}: {last!r}")


class Adapter:
    def __init__(self, name: str, cfg: dict[str, Any]):
        self.name, self.cfg = name, cfg

    def base_doc_kwargs(self) -> dict[str, Any]:
        c = self.cfg
        return dict(source=self.name, licence=c.get("licence", "unknown"), provenance_tag=c.get("provenance_tag", "unknown"),
                    variety=c.get("variety", "unknown"), domain=c.get("domain", "unknown"), lang_hint=c.get("lang_hint", "en"),
                    year=str(c.get("year", "unknown")))

    def shards(self) -> list[str]:
        raise NotImplementedError

    def read(self, shard_id: str) -> Iterator[Doc]:
        raise NotImplementedError

    def entries(self) -> list[dict[str, Any]]:
        """Manifest-level metadata (used for holdout selection BEFORE any fetching). Default: none."""
        return []

"""Fixture helper: a fake fetcher that serves archive.org metadata JSON (spaces/parentheses in names) plus file bodies."""
import json
from urllib.parse import quote


def ia_fetcher(bodies, name_for=lambda ident: f"{ident} (scan)_djvu.txt"):
    """bodies: {identifier: text | callable}. Metadata lists a PDF and the djvu text whose name contains spaces/parentheses."""
    def fetch(url):
        if "/metadata/" in url:
            ident = url.rsplit("/", 1)[-1]
            return json.dumps({"files": [{"name": f"{ident}.pdf", "size": "999"},
                                          {"name": name_for(ident), "size": "100"}]}).encode()
        if url.endswith(".pdf"):
            raise RuntimeError("pdf should not be needed")
        for ident, body in bodies.items():
            if f"/download/{quote(ident)}/" in url:
                assert quote(name_for(ident)) in url
                return (body() if callable(body) else body).encode("utf-8")
        raise RuntimeError(url)
    return fetch

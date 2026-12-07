import pytest


@pytest.fixture(autouse=True)
def _isolated_alt_and_hf_cache(tmp_path, monkeypatch):
    """The alt-transcript table is cached per process AND on disk; keep tests independent of each other and of the machine."""
    import drago_data.adapters.speech as sp
    monkeypatch.setenv("DRAGO_HF_CACHE", str(tmp_path / "_hfcache"))
    sp._ALT_CACHE.clear()
    sp.ALT_LOADS["n"] = 0
    yield
    sp._ALT_CACHE.clear()

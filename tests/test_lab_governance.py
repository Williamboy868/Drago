"""Runs the lab governance smoke test under pytest (regression suite for harness changes)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import smoke_test  # noqa: E402

RESULTS = smoke_test.run_all()


@pytest.mark.parametrize("name,ok,detail", RESULTS, ids=[r[0] for r in RESULTS])
def test_governance(name, ok, detail):
    assert ok, detail

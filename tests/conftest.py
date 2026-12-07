import pytest
from helpers_wf import UNIVERSE_DIR

from mizan.data import universe


@pytest.fixture(autouse=True)
def _test_universe_directory(monkeypatch):
    """Research tests verify their universe file against a temporary directory, never the real list."""
    monkeypatch.setattr(universe, "UNIVERSE_DIR", UNIVERSE_DIR, raising=False)

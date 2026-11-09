from pathlib import Path

import pytest
from fake_dataset import fetch_calls, make_entry, noise

from jepa_mu.data import registry


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    """A throwaway data root: tests never touch the repo's real ``data/``."""
    return tmp_path / "data"


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    """Every test starts with an empty REGISTRY and a fresh fetch-call log."""
    monkeypatch.setattr(registry, "REGISTRY", {})
    fetch_calls.clear()
    noise["on"] = False


@pytest.fixture
def fake_entry():
    entry = make_entry()
    registry.register(entry)
    return entry

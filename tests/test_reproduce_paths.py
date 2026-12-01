"""Location lookup for the reproduction scripts (reproduce/paths.py)."""

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "reproduce/paths.py").is_file(),
    reason="Source archive excludes the optional reproduction suite.",
)


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    for variable in ("CONTRASTED_SAN_PLM", "CONTRASTED_SHM"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("CONTRASTED_ROOT", str(tmp_path))
    return importlib.import_module("reproduce.paths")


def test_environment_overrides_dotenv(paths, tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("# comment\nCONTRASTED_SAN_PLM=/from/dotenv\n")
    assert paths.SAN_PLM == Path("/from/dotenv")
    monkeypatch.setenv("CONTRASTED_SAN_PLM", "/from/env")
    assert paths.SAN_PLM == Path("/from/env")


def test_defaults_and_unset_locations(paths, tmp_path):
    assert paths.ROOT == tmp_path
    assert paths.SHM == Path("/dev/shm")
    with pytest.raises(RuntimeError, match="CONTRASTED_SAN_PLM is not set"):
        _ = paths.SAN_PLM

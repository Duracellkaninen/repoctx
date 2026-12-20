from pathlib import Path

import pytest

from repoctx.config import Config, RepoConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """No test may touch the real ~/.repoctx or pick up a real config.yaml / repos.yaml."""
    for var in ("REPOCTX_CONFIG", "REPOCTX_REPOS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("REPOCTX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def cfg(tmp_path) -> Config:
    return Config(data_dir=tmp_path / "data")


@pytest.fixture
def shareable_repo(tmp_path) -> RepoConfig:
    return RepoConfig(name="pub", path=tmp_path / "pub", privacy="shareable", languages=["go"])


@pytest.fixture
def private_repo(tmp_path) -> RepoConfig:
    return RepoConfig(name="secret", path=tmp_path / "secret", privacy="private")

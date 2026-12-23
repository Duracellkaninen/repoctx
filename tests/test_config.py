from pathlib import Path

import pytest
from pydantic import ValidationError

from repoctx.config import Config, RepoConfig, ReposFile, load_config, load_repos

from .conftest import PROJECT_ROOT


def test_example_files_load():
    cfg = load_config(PROJECT_ROOT / "config.example.yaml")
    assert cfg.budget.max_total_usd == 50
    assert cfg.budget.max_job_usd == 10
    assert cfg.gpu_prices["T4"] == pytest.approx(0.54)
    assert cfg.mcp.expose_private is False
    repos = load_repos(PROJECT_ROOT / "repos.example.yaml")
    assert [r.privacy for r in repos.repos] == ["shareable", "private"]
    assert repos.get("secret-side-project").languages == ["python", "ts"]


def test_example_config_matches_defaults():
    """config.example.yaml documents the defaults; keep them in sync."""
    example = load_config(PROJECT_ROOT / "config.example.yaml")
    defaults = Config()
    assert example.model_dump(exclude={"data_dir"}) == defaults.model_dump(exclude={"data_dir"})


def test_missing_config_means_defaults(tmp_path):
    cfg = load_config()
    assert cfg.search.mode == "auto"
    assert cfg.data_dir == tmp_path / "data"  # REPOCTX_DATA_DIR from conftest


def test_explicit_missing_config_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_missing_repos_file_has_hint():
    with pytest.raises(FileNotFoundError, match="repos.example.yaml"):
        load_repos()


def test_privacy_is_required():
    with pytest.raises(ValidationError):
        RepoConfig(name="x", path=Path("."))  # type: ignore[call-arg]


def test_privacy_value_is_checked():
    with pytest.raises(ValidationError):
        RepoConfig(name="x", path=Path("."), privacy="public")  # type: ignore[arg-type]


def test_unknown_keys_rejected():
    with pytest.raises(ValidationError):
        Config.model_validate({"budget": {"max_totl_usd": 5}})


def test_language_aliases_and_dedup():
    r = RepoConfig(
        name="x", path=Path("."), privacy="shareable", languages=["Py", "typescript", "tsx", "go"]
    )
    assert r.languages == ["python", "ts", "go"]
    with pytest.raises(ValidationError):
        RepoConfig(name="x", path=Path("."), privacy="shareable", languages=["rust"])


def test_bad_repo_name_rejected():
    with pytest.raises(ValidationError):
        RepoConfig(name="../escape", path=Path("."), privacy="shareable")


def test_duplicate_repo_names_rejected():
    with pytest.raises(ValidationError, match="duplicate"):
        ReposFile.model_validate(
            {
                "repos": [
                    {"name": "a", "path": ".", "privacy": "shareable"},
                    {"name": "a", "path": ".", "privacy": "private"},
                ]
            }
        )


def test_default_data_dir_is_expanded(monkeypatch):
    monkeypatch.delenv("REPOCTX_DATA_DIR")
    cfg = load_config()
    assert cfg.data_dir == Path.home() / ".repoctx"
    assert cfg.costs_path == Path.home() / ".repoctx" / "costs.jsonl"
    assert Config().data_dir.is_absolute()


def test_paths_expand_home():
    r = RepoConfig(name="x", path=Path("~/code/x"), privacy="shareable")
    assert r.path == Path.home() / "code" / "x"
    assert Config(data_dir=Path("~/.repoctx")).data_dir == Path.home() / ".repoctx"


def test_gpu_price_lookup(cfg):
    assert cfg.gpu_price_per_hour("L40S") == pytest.approx(1.99)
    with pytest.raises(KeyError, match="gpu_prices"):
        cfg.gpu_price_per_hour("Z9000")

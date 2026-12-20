import asyncio
import inspect
import logging

import pytest

from repoctx import privacy
from repoctx.config import Config, McpConfig, RepoConfig
from repoctx.privacy import (
    AGENTS,
    PrivacyError,
    Profile,
    RepoRegistry,
    assert_shareable,
    guard_repo_arg,
    is_private,
    redact_log_fields,
    repo_data_dir,
)


def test_is_private(shareable_repo, private_repo):
    assert not is_private(shareable_repo)
    assert is_private(private_repo)


def test_is_private_fails_closed(shareable_repo):
    # Bypass validation to simulate a corrupted/unknown value: anything not "shareable" is private.
    weird = RepoConfig.model_construct(**{**shareable_repo.model_dump(), "privacy": "Shareable "})
    assert is_private(weird)


def test_assert_shareable(shareable_repo, private_repo):
    assert assert_shareable(shareable_repo) is shareable_repo
    with pytest.raises(PrivacyError):
        assert_shareable(private_repo)


def test_repo_data_dir_tiers(cfg, shareable_repo, private_repo):
    assert repo_data_dir(shareable_repo, cfg.data_dir) == cfg.data_dir / "shareable" / "pub"
    assert repo_data_dir(private_repo, cfg.data_dir) == cfg.data_dir / "private" / "secret"


def test_agents_profile_never_exposes_private():
    cfg = Config(mcp=McpConfig(expose_private=True))
    assert Profile.from_name("agents", cfg).expose_private is False


def test_local_profile_needs_config_opt_in():
    with pytest.raises(PrivacyError):
        Profile.from_name("local", Config())
    assert Profile.from_name("local", Config(mcp=McpConfig(expose_private=True))).expose_private


def test_unknown_profile():
    with pytest.raises(ValueError):
        Profile.from_name("cursor", Config())


def test_registry_agents_hides_private(shareable_repo, private_repo):
    reg = RepoRegistry([shareable_repo, private_repo], AGENTS)
    assert [r.name for r in reg.visible()] == ["pub"]
    assert reg.get("pub") is shareable_repo
    with pytest.raises(PrivacyError):
        reg.get("secret")


def test_registry_same_error_for_unknown_and_private(shareable_repo, private_repo):
    reg = RepoRegistry([shareable_repo, private_repo], AGENTS)
    with pytest.raises(PrivacyError) as hidden:
        reg.get("secret")
    with pytest.raises(PrivacyError) as unknown:
        reg.get("nope")
    assert str(hidden.value).replace("secret", "X") == str(unknown.value).replace("nope", "X")


def test_registry_local_profile_sees_private(shareable_repo, private_repo):
    reg = RepoRegistry([shareable_repo, private_repo], Profile("local", expose_private=True))
    assert {r.name for r in reg.visible()} == {"pub", "secret"}
    assert reg.get("secret") is private_repo


def test_guard_repo_arg_blocks_private(shareable_repo, private_repo):
    reg = RepoRegistry([shareable_repo, private_repo], AGENTS)
    calls = []

    @guard_repo_arg(reg)
    def search_code(query: str, repo: str | None = None, k: int = 8) -> str:
        calls.append(repo)
        return "ok"

    assert search_code("q", repo="pub") == "ok"
    assert search_code("q", "pub") == "ok"
    assert search_code("q") == "ok"  # None: tool must restrict itself to visible repos
    with pytest.raises(PrivacyError):
        search_code("q", repo="secret")
    with pytest.raises(PrivacyError):
        search_code("q", "secret", 3)
    assert calls == ["pub", "pub", None]


def test_guard_repo_arg_keeps_signature(shareable_repo):
    reg = RepoRegistry([shareable_repo])

    def tool(repo: str, package_path: str) -> str:
        """Docstring kept."""
        return package_path

    guarded = guard_repo_arg(reg)(tool)
    assert inspect.signature(guarded) == inspect.signature(tool)
    assert guarded.__doc__ == "Docstring kept."
    assert guarded.__name__ == "tool"


def test_guard_repo_arg_async(shareable_repo, private_repo):
    reg = RepoRegistry([shareable_repo, private_repo])

    @guard_repo_arg(lambda: reg)
    async def overview(repo: str) -> str:
        return f"overview of {repo}"

    assert inspect.iscoroutinefunction(overview)
    assert asyncio.run(overview("pub")) == "overview of pub"
    with pytest.raises(PrivacyError):
        asyncio.run(overview("secret"))


def test_guard_repo_arg_requires_param(shareable_repo):
    with pytest.raises(TypeError):
        guard_repo_arg(RepoRegistry([shareable_repo]))(lambda query: query)


def test_redact_log_fields_private(private_repo):
    out = redact_log_fields(
        private_repo,
        {
            "chunks": 120,
            "seconds": 1.5,
            "ok": True,
            "status": "done",
            "path": "src/secret_sauce.py",
            "text": "def secret(): ...",
            "query": "secret algorithm",
        },
    )
    assert out == {
        "chunks": 120,
        "seconds": 1.5,
        "ok": True,
        "status": "done",
        "path": privacy.REDACTED,
        "text": privacy.REDACTED,
        "query": privacy.REDACTED,
    }


def test_redact_log_fields_shareable(shareable_repo):
    out = redact_log_fields(shareable_repo, {"path": "main.go", "chunks": 3})
    assert out == {"path": "main.go", "chunks": 3}


def test_repo_log_label(shareable_repo, private_repo):
    assert privacy.repo_log_label(shareable_repo) == "pub"
    assert privacy.repo_log_label(private_repo) == privacy.PRIVATE_REPO_LABEL
    assert privacy.repo_log_label(None) is None


def test_log_event_shareable_keeps_details(shareable_repo, caplog):
    with caplog.at_level(logging.INFO, logger="repoctx"):
        privacy.log_event(shareable_repo, "indexed", chunks=5, path="main.go")
    joined = " ".join(r.getMessage() for r in caplog.records)
    assert '"path": "main.go"' in joined
    assert '"repo": "pub"' in joined


def test_log_event_redacts(private_repo, caplog):
    with caplog.at_level(logging.INFO, logger="repoctx"):
        privacy.log_event(private_repo, "indexed", chunks=5, path="src/hidden.py", text="SECRET")
    joined = " ".join(r.getMessage() for r in caplog.records)
    assert "hidden.py" not in joined
    assert "SECRET" not in joined
    assert "secret" not in joined  # repo name is not logged either
    assert '"chunks": 5' in joined

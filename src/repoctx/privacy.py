"""The single choke point for privacy decisions.

Rules (PLAN.md §2.1):
- A repo is private unless it is explicitly marked `privacy: shareable` (fail closed).
- The `agents` profile (Claude Code, Cursor, Codex) never sees private repos, whatever the
  config says.
- The `local` profile sees private repos only if config.mcp.expose_private is also true (two keys).
- Logs for private repos keep numbers and a few fixed labels; text, paths, symbols and queries are
  redacted.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from repoctx.config import Config, RepoConfig

log = logging.getLogger("repoctx")

REDACTED = "<redacted>"
PRIVATE_REPO_LABEL = "<private>"
# String-valued log fields allowed through for private repos. Everything else is redacted.
PRIVATE_SAFE_STRING_KEYS = frozenset(
    {"event", "status", "gpu", "kind", "language", "tier", "phase", "unit", "profile"}
)


class PrivacyError(PermissionError):
    """Raised when an operation would expose a private repo."""


Tier = Literal["shareable", "private"]


def is_private(repo: RepoConfig) -> bool:
    return repo.privacy != "shareable"


def tier(repo: RepoConfig) -> Tier:
    return "private" if is_private(repo) else "shareable"


def assert_shareable(repo: RepoConfig) -> RepoConfig:
    if is_private(repo):
        raise PrivacyError(f"repo {repo.name!r} is private; this operation is shareable-only")
    return repo


def repo_data_dir(repo: RepoConfig, data_dir: Path) -> Path:
    """~/.repoctx/{shareable,private}/<repo-name>/"""
    return data_dir / tier(repo) / repo.name


@dataclass(frozen=True)
class Profile:
    name: Literal["agents", "local"]
    expose_private: bool

    @classmethod
    def from_name(cls, name: str, config: Config) -> Profile:
        if name == "agents":
            return cls("agents", expose_private=False)
        if name == "local":
            if not config.mcp.expose_private:
                raise PrivacyError(
                    "profile 'local' needs mcp.expose_private: true in config.yaml "
                    "(and must never be registered with Claude Code, Cursor or Codex)"
                )
            return cls("local", expose_private=True)
        raise ValueError(f"unknown profile {name!r} (expected 'agents' or 'local')")


AGENTS = Profile("agents", expose_private=False)


class RepoRegistry:
    """The repos one profile may see. Every repo lookup by name goes through `get`."""

    def __init__(self, repos: Iterable[RepoConfig], profile: Profile = AGENTS):
        self.profile = profile
        self._all = {r.name: r for r in repos}

    def visible(self) -> list[RepoConfig]:
        return [r for r in self._all.values() if self.profile.expose_private or not is_private(r)]

    def get(self, name: str) -> RepoConfig:
        repo = self._all.get(name)
        # Same error for "unknown" and "hidden", so an agent can't probe for private repo names.
        if repo is None or (is_private(repo) and not self.profile.expose_private):
            raise PrivacyError(f"repo {name!r} is not available in profile {self.profile.name!r}")
        return repo


def guard_repo_arg[F: Callable[..., Any]](
    registry: RepoRegistry | Callable[[], RepoRegistry], param: str = "repo"
) -> Callable[[F], F]:
    """Decorator for MCP tools: reject calls whose `param` names a repo the profile can't see.

    A `None` value passes (the tool must then restrict itself to `registry.visible()`).
    The wrapped function keeps its signature, so MCP schema generation still works.
    """

    def get_registry() -> RepoRegistry:
        return registry() if callable(registry) else registry

    def decorator(func: F) -> F:
        sig = inspect.signature(func)
        if param not in sig.parameters:
            raise TypeError(f"{func.__name__} has no parameter {param!r}")

        def check(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            bound = sig.bind_partial(*args, **kwargs)
            value = bound.arguments.get(param)
            if value is None:
                return
            name = value.name if isinstance(value, RepoConfig) else str(value)
            get_registry().get(name)

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                check(args, kwargs)
                return await func(*args, **kwargs)

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            check(args, kwargs)
            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator


def repo_log_label(repo: RepoConfig | None) -> str | None:
    """How a repo appears in logs: its name if shareable, a fixed label if private."""
    if repo is None:
        return None
    return PRIVATE_REPO_LABEL if is_private(repo) else repo.name


def _safe_private_value(key: str, value: Any) -> bool:
    if value is None or isinstance(value, bool | int | float):
        return True
    return isinstance(value, str) and key in PRIVATE_SAFE_STRING_KEYS


def redact_log_fields(repo: RepoConfig | None, fields: Mapping[str, Any]) -> dict[str, Any]:
    """Shareable repos pass through. Private repos keep numbers, booleans and safe labels only."""
    if repo is None or not is_private(repo):
        return dict(fields)
    return {k: (v if _safe_private_value(k, v) else REDACTED) for k, v in fields.items()}


def privacy_safe_log[F: Callable[..., Any]](func: F) -> F:
    """Decorator for log helpers shaped `(repo, event, **fields)`.

    Fields are redacted for private repos before the helper ever sees them.
    """

    @functools.wraps(func)
    def wrapper(repo: RepoConfig | None, event: str, **fields: Any) -> Any:
        return func(repo, event, **redact_log_fields(repo, fields))

    return wrapper  # type: ignore[return-value]


@privacy_safe_log
def log_event(repo: RepoConfig | None, event: str, **fields: Any) -> None:
    record = {"repo": repo_log_label(repo), **fields}
    log.info("%s %s", event, json.dumps(record, default=str, sort_keys=True))

"""Pydantic models and loaders for config.yaml and repos.yaml.

Lookup order for each file: explicit path argument, then an environment variable
(REPOCTX_CONFIG / REPOCTX_REPOS), then ./config.yaml / ./repos.yaml.
config.yaml is optional (defaults apply); repos.yaml is required by commands that use repos.
`repoctx serve` runs in other folders, so it looks for config.yaml next to its repos.yaml.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CONFIG_ENV = "REPOCTX_CONFIG"
REPOS_ENV = "REPOCTX_REPOS"
DATA_DIR_ENV = "REPOCTX_DATA_DIR"

Language = Literal["python", "ts", "js", "go"]
_LANGUAGE_ALIASES = {
    "py": "python",
    "python": "python",
    "ts": "ts",
    "tsx": "ts",
    "typescript": "ts",
    "js": "js",
    "jsx": "js",
    "javascript": "js",
    "go": "go",
    "golang": "go",
}
_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class _Strict(BaseModel):
    # validate_default: defaults go through validators too (e.g. "~" expansion of data_dir).
    model_config = ConfigDict(extra="forbid", validate_default=True)


class BudgetConfig(_Strict):
    max_total_usd: Annotated[float, Field(gt=0)] = 50.0
    max_job_usd: Annotated[float, Field(gt=0)] = 10.0


class ModalConfig(_Strict):
    """Non-GPU resources Modal bills alongside the GPU (preemptible list prices)."""

    cpu_price_per_core_hour: float = 0.0472
    memory_price_per_gib_hour: float = 0.00799


class ThroughputAssumptions(_Strict):
    """Conservative defaults; calibrated in Phase 4."""

    prefill_tokens_per_s: Annotated[float, Field(gt=0)] = 2000.0
    decode_tokens_per_s: Annotated[float, Field(gt=0)] = 300.0
    startup_seconds: Annotated[float, Field(ge=0)] = 300.0


class WikiConfig(_Strict):
    # claude: through your Claude plan, shareable repos only. modal: an open model on a rented GPU.
    writer: Literal["claude", "modal"] = "claude"
    claude_model: str = "claude-sonnet-5-6"
    claude_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    claude_usd_per_mtok_in: Annotated[float, Field(ge=0)] = 2.0  # API prices, for the estimate
    claude_usd_per_mtok_out: Annotated[float, Field(ge=0)] = 10.0
    claude_max_usd: Annotated[float, Field(gt=0)] = 10.0  # a build stops above this
    model_id: str = "Qwen/Qwen3.6-27B-FP8"
    revision: str = "a56219b8202864dc6d3e565be5ff1eea01f54cb4"
    gpu: str = "L40S"
    max_model_len: int = 32768
    temperature: float = 0.2
    max_tokens_per_summary: int = 400
    throughput_assumptions: ThroughputAssumptions = ThroughputAssumptions()

    @property
    def written_by(self) -> str:
        if self.writer == "claude":
            return f"{self.claude_model} ({self.claude_effort})"
        return f"{self.model_id}@{self.revision}"


class EmbedConfig(_Strict):
    model_id: str = "Qwen/Qwen3-Embedding-0.6B"
    revision: str = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"  # pinned, so vectors stay comparable
    where: Literal["local", "modal"] = "local"  # where chunks are embedded
    # Queries are embedded on this computer's CPU, or, for big models, on a rented GPU: by a running
    # `repoctx embed-server` at this address, which must be on this computer.
    query_url: Annotated[str | None, Field(pattern=r"^http://127\.0\.0\.1:\d{4,5}$")] = None
    batch_size: Annotated[int, Field(gt=0)] = 16  # local only
    query_prompt: str = (  # goes in front of each query; the format is on the model's card
        "Instruct: Given a question or a bug report about a codebase, retrieve the source code "
        "that is needed to answer it or fix it\nQuery:"
    )


class SearchWeights(_Strict):
    text: Annotated[float, Field(ge=0)] = 1.0
    terms: Annotated[float, Field(ge=0)] = 1.0
    symbol: Annotated[float, Field(ge=0)] = 3.0
    path: Annotated[float, Field(ge=0)] = 2.0


class SearchConfig(_Strict):
    # auto = hybrid in repos that have embeddings, BM25 in the others
    mode: Literal["auto", "bm25", "dense", "hybrid"] = "auto"
    rrf_k: int = 60
    k_default: Annotated[int, Field(gt=0)] = 10
    # BM25 column weights: the code itself, the words inside its identifiers, the names it
    # defines, and its path.
    weights: SearchWeights = SearchWeights()
    # Scores of test files are multiplied by this: they repeat the names of what they test.
    test_factor: Annotated[float, Field(gt=0, le=1)] = 0.5
    dense_test_factor: Annotated[float, Field(gt=0, le=1)] = 0.8  # the same for vector search
    max_per_file: Annotated[int, Field(gt=0)] = 2  # so one file can't fill the results


class McpConfig(_Strict):
    expose_private: bool = False


_EVAL_ALLOWED_TOOLS = [
    "Read",
    "Edit",
    "Write",
    "Glob",
    "Grep",
    "TodoWrite",
    "Bash(go test:*)",
    "Bash(go build:*)",
    "Bash(go vet:*)",
    "Bash(go run:*)",
    "Bash(gofmt:*)",
    "Bash(uv run:*)",
    "Bash(python -m pytest:*)",
    "Bash(pnpm test:*)",
    "Bash(pnpm exec:*)",
    "Bash(pnpm run:*)",
    "Bash(npx vitest:*)",
    "Bash(npx vp test:*)",
    "Bash(npx tsc:*)",
    "Bash(npx eslint:*)",
    "Bash(npx prettier:*)",
    "Bash(bun run:*)",
    "Bash(bunx vitest:*)",
    "Bash(git diff:*)",
    "Bash(git log:*)",
    "Bash(git show:*)",
    "Bash(git status:*)",
    "Bash(git blame:*)",
    "Bash(git grep:*)",
    "Bash(ls:*)",
    "Bash(cat:*)",
    "Bash(head:*)",
    "Bash(tail:*)",
    "Bash(wc:*)",
    "Bash(find:*)",
    "Bash(grep:*)",
    "Bash(rg:*)",
]
# Anything that could reach the upstream repo (and its later fix commits) is off.
_EVAL_DISALLOWED_TOOLS = [
    "WebFetch",
    "WebSearch",
    "Bash(git fetch:*)",
    "Bash(git pull:*)",
    "Bash(git remote:*)",
    "Bash(git clone:*)",
    "Bash(curl:*)",
    "Bash(wget:*)",
    "Bash(gh:*)",
]


_EFFORT_ENV = {"CLAUDE_EFFORT", "CLAUDE_CODE_EFFORT_LEVEL"}


class EvalConfig(_Strict):
    """Headless Claude Code settings shared by every condition, so comparisons are fair. Only
    `no_search` differs per condition."""

    claude_cmd: list[str] = Field(default_factory=lambda: ["claude"])
    model: str | None = "claude-sonnet-5"  # pinned so later conditions use the same model
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = "medium"  # pinned too
    # Grades the QA answers (`repoctx eval judge`). Pinned: every condition needs the same grader.
    judge_model: str = "claude-opus-5-6"
    judge_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_turns: int = Field(default=50, gt=0)
    # Tell the agent after each round how many of `max_turns` are left. Subagents are off then,
    # because their rounds wouldn't count.
    countdown: bool = False
    # Conditions whose agent can't search with Grep, Glob, or grep, find and the like in the shell.
    no_search: list[str] = Field(default_factory=list)
    timeout_s: int = Field(default=1800, gt=0)
    permission_mode: str = "acceptEdits"
    setting_sources: str | None = "project,local"  # skip user settings for reproducibility
    allowed_tools: list[str] = Field(default_factory=lambda: list(_EVAL_ALLOWED_TOOLS))
    disallowed_tools: list[str] = Field(default_factory=lambda: list(_EVAL_DISALLOWED_TOOLS))
    work_dir: Path | None = None  # checkouts go here; None = <system temp>/repoctx-eval
    # Every run of a repo in the same folder. Go then reuses what it built for earlier runs, which
    # saves minutes per run in a big repo. Only one `eval run` or `preflight` at a time.
    one_run_dir: bool = False
    # Put first on PATH for setup, checks and the agent (e.g. a Node version from fnm),
    # so eval toolchains don't have to replace system-wide ones.
    path_prepend: list[Path] = Field(default_factory=list)

    @field_validator("work_dir")
    @classmethod
    def _expand_work_dir(cls, v: Path | None) -> Path | None:
        return None if v is None else Path(os.path.expandvars(str(v))).expanduser()

    @field_validator("path_prepend")
    @classmethod
    def _expand_path_prepend(cls, v: list[Path]) -> list[Path]:
        return [Path(os.path.expandvars(str(p))).expanduser() for p in v]

    def env(self) -> dict[str, str]:
        """Environment for eval subprocesses: path_prepend goes in front of PATH, and effort
        variables inherited from a parent Claude session are dropped (`effort` decides). Auto
        memory is off, so a retried run can't start with notes from its earlier attempt."""
        env = {k: v for k, v in os.environ.items() if k.upper() not in _EFFORT_ENV}
        env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
        # Copy packages into each checkout instead of hard-linking them to a shared cache. With
        # links, an agent could change another run's packages, and Windows refuses to delete a
        # checkout while another run has the same native library loaded.
        env["UV_LINK_MODE"] = "copy"
        env["PNPM_CONFIG_PACKAGE_IMPORT_METHOD"] = "copy"
        if self.path_prepend:
            dirs = [str(p) for p in self.path_prepend]
            env["PATH"] = os.pathsep.join([*dirs, env.get("PATH", "")])
        return env


class Config(_Strict):
    data_dir: Path = Path("~/.repoctx")
    budget: BudgetConfig = BudgetConfig()
    # USD per hour, billed per second. Source: modal.com/pricing (checked 2026-12-20).
    gpu_prices: dict[str, float] = Field(
        default_factory=lambda: {
            "T4": 0.54,
            "L4": 0.74,
            "A10": 0.99,
            "L40S": 1.99,
            "A100-80GB": 2.69,
            "H100": 4.29,
        }
    )
    modal: ModalConfig = ModalConfig()
    wiki: WikiConfig = WikiConfig()
    embed: EmbedConfig = EmbedConfig()
    search: SearchConfig = SearchConfig()
    mcp: McpConfig = McpConfig()
    eval: EvalConfig = EvalConfig()

    @field_validator("data_dir")
    @classmethod
    def _expand_data_dir(cls, v: Path) -> Path:
        return Path(os.path.expandvars(str(v))).expanduser()

    @property
    def costs_path(self) -> Path:
        return self.data_dir / "costs.jsonl"

    def gpu_price_per_hour(self, gpu: str) -> float:
        try:
            return self.gpu_prices[gpu]
        except KeyError:
            raise KeyError(
                f"No price for GPU {gpu!r} in config.gpu_prices; add it before running jobs"
            ) from None


class SetupStep(_Strict):
    """One way to set up a checkout. The first step whose `when` file exists is used."""

    cmd: str
    when: str | None = None  # path relative to the checkout, e.g. pnpm-lock.yaml; None = always


class RepoConfig(_Strict):
    name: str
    path: Path
    # Required on purpose: a repo without an explicit privacy flag must not load.
    privacy: Literal["shareable", "private"]
    languages: list[Language] = Field(default_factory=list)
    test_cmd: str | None = None
    # Run in each fresh eval checkout before the agent starts (install dependencies).
    # A list of steps picks a command by which files the checkout has (e.g. its lockfile).
    setup_cmd: str | list[SetupStep] | None = None
    eval_cutoff: str | None = None

    @field_validator("name")
    @classmethod
    def _valid_name(cls, v: str) -> str:
        if not _REPO_NAME_RE.match(v):
            raise ValueError(
                f"repo name {v!r} must be letters, digits, '.', '_' or '-' "
                "(it is used as a directory name)"
            )
        return v

    @field_validator("path")
    @classmethod
    def _expand_path(cls, v: Path) -> Path:
        return Path(os.path.expandvars(str(v))).expanduser()

    @field_validator("languages", mode="before")
    @classmethod
    def _normalize_languages(cls, v: Any) -> Any:
        if not isinstance(v, list):
            return v
        out: list[str] = []
        for item in v:
            key = str(item).strip().lower()
            if key not in _LANGUAGE_ALIASES:
                raise ValueError(f"unsupported language {item!r}")
            lang = _LANGUAGE_ALIASES[key]
            if lang not in out:
                out.append(lang)
        return out

    def setup_for(self, checkout: Path) -> str | None:
        """The setup command for this checkout. Raises ValueError if no step matches."""
        if self.setup_cmd is None or isinstance(self.setup_cmd, str):
            return self.setup_cmd
        for step in self.setup_cmd:
            if step.when is None or (checkout / step.when).exists():
                return step.cmd
        wanted = ", ".join(str(step.when) for step in self.setup_cmd)
        raise ValueError(f"no setup_cmd step matches this checkout (looked for {wanted})")


class ReposFile(_Strict):
    repos: list[RepoConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_names(self) -> ReposFile:
        seen: set[str] = set()
        for r in self.repos:
            if r.name in seen:
                raise ValueError(f"duplicate repo name {r.name!r}")
            seen.add(r.name)
        return self

    def get(self, name: str) -> RepoConfig:
        for r in self.repos:
            if r.name == name:
                return r
        raise KeyError(name)


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def resolve_config_path(path: Path | str | None = None, folder: Path = Path()) -> Path | None:
    if path is not None:
        return Path(path)
    if env := os.environ.get(CONFIG_ENV):
        return Path(env)
    default = folder / "config.yaml"
    return default if default.exists() else None


def load_config(path: Path | str | None = None, folder: Path = Path()) -> Config:
    """Load config.yaml; missing file means all defaults. REPOCTX_DATA_DIR overrides data_dir."""
    resolved = resolve_config_path(path, folder)
    data: dict[str, Any] = {}
    if resolved is not None:
        if not resolved.exists():
            raise FileNotFoundError(f"config file not found: {resolved}")
        data = _read_yaml(resolved)
    if env_dir := os.environ.get(DATA_DIR_ENV):
        data["data_dir"] = env_dir
    return Config.model_validate(data)


def resolve_repos_path(path: Path | str | None = None) -> Path:
    return Path(path or os.environ.get(REPOS_ENV) or "repos.yaml")


def load_repos(path: Path | str | None = None) -> ReposFile:
    resolved = resolve_repos_path(path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"repos file not found: {resolved} (what goes in it: "
            "https://github.com/masengj/repoctx/blob/main/repos.example.yaml)"
        )
    return ReposFile.model_validate(_read_yaml(resolved))

"""Pydantic models and loaders for config.yaml and repos.yaml.

Lookup order for each file: explicit path argument, then an environment variable
(REPOCTX_CONFIG / REPOCTX_REPOS), then ./config.yaml / ./repos.yaml.
config.yaml is optional (defaults apply); repos.yaml is required by commands that use repos.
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
    # UNVERIFIED until Phase 4 (PLAN.md §10): confirm exact Hugging Face repo IDs.
    model_id: str = "Qwen/Qwen3.6-27B-FP8"
    fallback_model_id: str = "Qwen/Qwen4-35B-A3B"
    gpu: str = "L40S"
    max_model_len: int = 32768
    temperature: float = 0.2
    max_tokens_per_summary: int = 400
    throughput_assumptions: ThroughputAssumptions = ThroughputAssumptions()


class EmbedConfig(_Strict):
    model_id: str = "Qwen/Qwen3-Embedding-0.6B"
    where: Literal["local", "modal"] = "local"
    batch_size: int = 16


class SearchConfig(_Strict):
    mode: Literal["bm25", "dense", "hybrid"] = "bm25"
    rrf_k: int = 60
    k_default: int = 10


class McpConfig(_Strict):
    expose_private: bool = False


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


class RepoConfig(_Strict):
    name: str
    path: Path
    # Required on purpose: a repo without an explicit privacy flag must not load.
    privacy: Literal["shareable", "private"]
    languages: list[Language] = Field(default_factory=list)
    test_cmd: str | None = None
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


def resolve_config_path(path: Path | str | None = None) -> Path | None:
    if path is not None:
        return Path(path)
    if env := os.environ.get(CONFIG_ENV):
        return Path(env)
    default = Path("config.yaml")
    return default if default.exists() else None


def load_config(path: Path | str | None = None) -> Config:
    """Load config.yaml; missing file means all defaults. REPOCTX_DATA_DIR overrides data_dir."""
    resolved = resolve_config_path(path)
    data: dict[str, Any] = {}
    if resolved is not None:
        if not resolved.exists():
            raise FileNotFoundError(f"config file not found: {resolved}")
        data = _read_yaml(resolved)
    if env_dir := os.environ.get(DATA_DIR_ENV):
        data["data_dir"] = env_dir
    return Config.model_validate(data)


def load_repos(path: Path | str | None = None) -> ReposFile:
    if path is not None:
        resolved = Path(path)
    elif env := os.environ.get(REPOS_ENV):
        resolved = Path(env)
    else:
        resolved = Path("repos.yaml")
    if not resolved.exists():
        raise FileNotFoundError(
            f"repos file not found: {resolved} (copy repos.example.yaml to repos.yaml and edit it)"
        )
    return ReposFile.model_validate(_read_yaml(resolved))

"""Eval task files: schema, loading and checks against the repos.

Files live in eval/tasks/. A file holds either one task (a mapping with `id`) or several
(a mapping with a `tasks:` list). Files and folders whose name starts with `_` are skipped,
so eval/tasks/_templates/ is never loaded.

Leakage rules enforced here:
- every task uses its repo's cutoff C (`eval_cutoff` in repos.yaml);
- qa tasks, and convention tasks without a commit, are answered on the code at C;
- bug-fix tasks, and convention tasks built from a real feature commit (setup.apply_tests_from),
  start from a commit at or after C (default: that commit's parent), so the fix or feature itself
  was made after C. Its test files are added only after the agent has finished;
- only shareable repos can be used (private or unknown repo names are rejected).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, model_validator

from repoctx.config import RepoConfig
from repoctx.evals import mining
from repoctx.privacy import PrivacyError, RepoRegistry

TaskType = Literal["bugfix", "qa", "convention"]
TASK_ID_RE = r"^[a-z0-9][a-z0-9_.-]*$"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TaskKey(_Strict):
    """Hidden from the agent."""

    files: list[str] = Field(default_factory=list)
    symbols: list[str] = Field(default_factory=list)
    answer: str | None = None
    # QA only: the facts a full-score answer needs, shown to the grader.
    must_mention: list[str] = Field(default_factory=list)
    helper: str | None = None
    # Regex searched in the agent's added lines; defaults to the helper name as a literal.
    helper_pattern: str | None = None


class TaskSetup(_Strict):
    checkout: str | None = None
    apply_tests_from: str | None = None


class TaskCheck(_Strict):
    cmd: str | None = None
    timeout_s: int = Field(default=900, gt=0)
    # Go only: the (sub)tests that `cmd` (`go test -v ...`) has to report as passed. Then they
    # decide, not the exit code, which also fails for a neighbouring test or a failed cleanup.
    must_pass: list[str] = Field(default_factory=list)


class Task(_Strict):
    id: str = Field(pattern=TASK_ID_RE)
    type: TaskType
    repo: str
    cutoff: str | None = None
    prompt: str = Field(min_length=1)
    key: TaskKey = TaskKey()
    setup: TaskSetup = TaskSetup()
    check: TaskCheck = TaskCheck()
    notes: str | None = None

    _source: Path | None = PrivateAttr(default=None)

    @property
    def source(self) -> Path | None:
        return self._source

    @model_validator(mode="after")
    def _type_rules(self) -> Task:
        k, s, c = self.key, self.setup, self.check
        if self.type == "bugfix":
            if not s.apply_tests_from:
                raise ValueError("bugfix tasks need setup.apply_tests_from (the fix commit)")
            if not c.cmd:
                raise ValueError("bugfix tasks need check.cmd")
        elif self.type == "qa":
            if not k.answer:
                raise ValueError("qa tasks need key.answer")
            if not (k.files or k.symbols):
                raise ValueError("qa tasks need key.files and/or key.symbols")
            if s.apply_tests_from or c.cmd:
                raise ValueError("qa tasks take no setup.apply_tests_from or check.cmd")
        elif self.type == "convention":
            if not k.helper:
                raise ValueError("convention tasks need key.helper")
            if not c.cmd:
                raise ValueError("convention tasks need check.cmd")
        if k.helper_pattern:
            try:
                re.compile(k.helper_pattern)
            except re.error as e:
                raise ValueError(f"key.helper_pattern is not a valid regex: {e}") from None
        return self

    def helper_regex(self) -> re.Pattern[str] | None:
        if self.key.helper_pattern:
            return re.compile(self.key.helper_pattern)
        if self.key.helper:
            return re.compile(re.escape(self.key.helper))
        return None


class TaskFileError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("\n".join(problems))
        self.problems = problems


def task_files(tasks_dir: Path) -> list[Path]:
    if not tasks_dir.exists():
        return []
    return sorted(
        p
        for p in tasks_dir.rglob("*.yaml")
        if not any(part.startswith("_") for part in p.relative_to(tasks_dir).parts)
    )


def _entries(data: Any, path: Path) -> list[Any]:
    if data is None:
        return []
    if isinstance(data, dict) and "tasks" in data:
        if set(data) != {"tasks"} or not isinstance(data["tasks"], list):
            raise ValueError("a multi-task file must contain only a `tasks:` list")
        return data["tasks"]
    if isinstance(data, dict):
        return [data]
    raise ValueError("expected a task mapping or a `tasks:` list")


def load_tasks(tasks_dir: Path) -> list[Task]:
    """Load and schema-check every task file. Raises TaskFileError listing all problems."""
    tasks: list[Task] = []
    problems: list[str] = []
    seen: dict[str, Path] = {}
    for path in task_files(tasks_dir):
        try:
            entries = _entries(yaml.safe_load(path.read_text(encoding="utf-8")), path)
        except (yaml.YAMLError, ValueError) as e:
            problems.append(f"{path}: {e}")
            continue
        for i, entry in enumerate(entries):
            label = entry.get("id", f"#{i + 1}") if isinstance(entry, dict) else f"#{i + 1}"
            try:
                task = Task.model_validate(entry)
            except ValidationError as e:
                details = "; ".join(
                    f"{'.'.join(map(str, err['loc'])) or 'task'}: {err['msg']}"
                    for err in e.errors()
                )
                problems.append(f"{path}: task {label}: {details}")
                continue
            if task.id in seen:
                problems.append(f"{path}: duplicate task id {task.id!r} (also in {seen[task.id]})")
                continue
            seen[task.id] = path
            task._source = path
            tasks.append(task)
    if problems:
        raise TaskFileError(problems)
    return tasks


@dataclass
class ResolvedTask:
    task: Task
    repo: RepoConfig
    cutoff: str
    checkout: str
    fix: str | None = None
    hidden_tests: list[mining.FileChange] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def id(self) -> str:
        return self.task.id


def _is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    try:
        mining._git(repo, "merge-base", "--is-ancestor", ancestor, descendant)
    except mining.GitError:
        return False
    return True


def _rev(repo: Path, rev: str, what: str) -> str:
    try:
        sha = mining.resolve_rev(repo, rev)
    except mining.GitError:
        sha = ""
    if not sha:
        raise ValueError(f"{what} {rev!r} is not a commit in {repo}")
    return sha


def resolve_task(task: Task, registry: RepoRegistry) -> ResolvedTask:
    """Check a task against its repo and the leakage rules. Raises ValueError or PrivacyError."""
    repo = registry.get(task.repo)
    if not repo.eval_cutoff:
        raise ValueError(f"repo {repo.name!r} has no eval_cutoff in repos.yaml")
    cutoff = _rev(repo.path, repo.eval_cutoff, "eval_cutoff")
    if task.cutoff and _rev(repo.path, task.cutoff, "cutoff") != cutoff:
        raise ValueError(
            f"cutoff {task.cutoff!r} differs from {repo.name}'s eval_cutoff {cutoff[:10]}"
        )
    warnings: list[str] = []
    if task.setup.apply_tests_from:  # bugfix (required), or convention from a feature commit
        fix = _rev(repo.path, task.setup.apply_tests_from, "setup.apply_tests_from")
        if fix == cutoff or not _is_ancestor(repo.path, cutoff, fix):
            raise ValueError(f"fix {fix[:10]} is not after the cutoff {cutoff[:10]}")
        checkout = _rev(repo.path, task.setup.checkout or f"{fix}^", "setup.checkout")
        if not _is_ancestor(repo.path, cutoff, checkout):
            raise ValueError(f"checkout {checkout[:10]} is before the cutoff {cutoff[:10]}")
        if not _is_ancestor(repo.path, checkout, fix) or checkout == fix:
            raise ValueError(f"checkout {checkout[:10]} must be an ancestor of the fix {fix[:10]}")
        parents = mining._git(repo.path, "rev-list", "--parents", "-n", "1", fix).split()[1:]
        changes = mining.commit_changes(repo.path, mining.CommitInfo(fix, parents, "", "", ""))
        hidden = [c for c in changes if c.kind == "test"]
        if not hidden:
            raise ValueError(f"fix {fix[:10]} changes no test files, so there is nothing to apply")
        prompt = task.prompt.lower()
        if fix[:7] in prompt:
            warnings.append("prompt contains the fix commit SHA")
        for c in changes:
            if c.kind == "source" and c.path.lower() in prompt:
                warnings.append(f"prompt names {c.path}, a file the fix changes (a hint?)")
        return ResolvedTask(task, repo, cutoff, checkout, fix, hidden, warnings)

    checkout = _rev(repo.path, task.setup.checkout or cutoff, "setup.checkout")
    if checkout != cutoff:
        raise ValueError(f"{task.type} tasks run on the code at the cutoff {cutoff[:10]}")
    if (
        task.type == "qa"
        and task.key.answer
        and task.key.answer.strip().lower() in task.prompt.lower()
    ):
        warnings.append("prompt contains the key answer")
    return ResolvedTask(task, repo, cutoff, checkout, None, [], warnings)


@dataclass
class ValidationReport:
    resolved: list[ResolvedTask]
    problems: list[str]


def validate_all(tasks: list[Task], registry: RepoRegistry) -> ValidationReport:
    resolved, problems = [], []
    for t in tasks:
        try:
            resolved.append(resolve_task(t, registry))
        except (ValueError, PrivacyError, mining.GitError) as e:
            problems.append(f"{t.source or '?'}: task {t.id}: {e}")
    return ValidationReport(resolved, problems)

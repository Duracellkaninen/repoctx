"""Mine candidate bug-fix commits made after a cutoff commit C.

Every commit on the first-parent history of HEAD after C is judged as one unit, diffed against its
first parent. That covers squash-merged PRs (task, hono) and merge commits (beets) the same way.

A commit is a candidate when:
- its message (plus, for merges, the merged branch's commit subjects) mentions
  fix / bug / regression / broken, and it isn't a revert, a dependency bump or a bot commit;
- it changes 1 to `max_source_files` non-test files and at most `max_source_lines` non-test lines
  (added + deleted). Docs, changelogs, lock files and CI config are ignored for both limits;
- it adds or modifies at least one test file.
"""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml

DEFAULT_MAX_SOURCE_FILES = 5
DEFAULT_MAX_SOURCE_LINES = 150

FIX_RE = re.compile(r"\b(fix(es|ed|ing)?|hotfix|bugfix|bugs?|regressions?|broken)\b", re.IGNORECASE)
# Feature commits (sources for convention tasks): the title, minus a "scope:" prefix, starts
# with a feature verb, or the title is a conventional `feat:` commit.
FEAT_TITLE_RE = re.compile(r"^\s*feat(\([^)]*\))?!?:", re.IGNORECASE)
FEAT_VERB_RE = re.compile(
    r"^(add(s|ed)?|allow(s)?|support(s)?|implement(s)?|introduce(s)?|expose(s)?|new)\b",
    re.IGNORECASE,
)
_SCOPE_PREFIX_RE = re.compile(r"^\s*[\w./-]+(\([^)]*\))?!?:\s*")
_NON_FEATURE_TYPE_RE = re.compile(
    r"^\s*(docs?|chore|tests?|ci|refactor|style|build|perf|revert)(\([^)]*\))?!?:", re.IGNORECASE
)
KINDS = ("fix", "feature")
DEPS_RE = re.compile(
    r"^\s*(chore|build|fix|ci)\(deps(-dev)?\)|^\s*(bump|update) \S+ from \S+ to ", re.IGNORECASE
)
BOT_RE = re.compile(r"\[bot\]|renovate|dependabot", re.IGNORECASE)
REVERT_RE = re.compile(r"^\s*revert\b", re.IGNORECASE)
MERGE_PR_RE = re.compile(r"^Merge pull request #(\d+)")
SQUASH_PR_RE = re.compile(r"\(#(\d+)\)\s*$")
# Candidate files get committed: drop people's names/emails that commit trailers carry.
_TRAILER_RE = re.compile(
    r"^\s*(co-authored-by|signed-off-by|reviewed-by|acked-by|reported-by|tested-by|"
    r"suggested-by|helped-by|cc):",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"[\w.%+-]+@[\w-]+(\.[\w-]+)+")

_TEST_FILE_RES = (
    re.compile(r"_test\.go$"),
    re.compile(r"(^|/)test_[^/]*\.py$"),
    re.compile(r"_test\.py$"),
    re.compile(r"(^|/)conftest\.py$"),
    re.compile(r"\.(test|spec)\.[cm]?[jt]sx?$"),
)
_TEST_DIRS = {
    "test",
    "tests",
    "testdata",
    "__tests__",
    "__snapshots__",
    "fixtures",
    "runtime-tests",
}
_IGNORED_TOP_DIRS = {"docs", "doc", ".github", ".changeset", "website"}
_DOC_EXTS = {".md", ".rst", ".txt", ".adoc"}
_LOCK_FILES = {
    "go.sum",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "uv.lock",
    "poetry.lock",
    "bun.lock",
    "bun.lockb",
}
_CHANGELOG_RE = re.compile(r"^(changelog|changes|history|news)\b", re.IGNORECASE)

FileKind = Literal["source", "test", "ignored"]


class GitError(RuntimeError):
    pass


def classify_path(path: str) -> FileKind:
    p = PurePosixPath(path.replace("\\", "/"))
    name = p.name
    if len(p.parts) > 1 and p.parts[0] in _IGNORED_TOP_DIRS:
        return "ignored"
    # Before the file name rules: tests need their data files, whatever those are called.
    if any(part in _TEST_DIRS for part in p.parts[:-1]):
        return "test"
    if name in _LOCK_FILES or _CHANGELOG_RE.match(name) or p.suffix.lower() in _DOC_EXTS:
        return "ignored"
    posix = p.as_posix()
    if any(r.search(posix) for r in _TEST_FILE_RES):
        return "test"
    return "source"


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def resolve_rev(repo: Path, rev: str) -> str:
    return _git(repo, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}").strip()


def last_commit_before(repo: Path, day: str, head: str = "HEAD") -> str:
    """Last first-parent commit of `head` committed before 00:00 UTC on `day` (YYYY-MM-DD)."""
    datetime.strptime(day, "%Y-%m-%d")  # validate
    sha = _git(repo, "rev-list", "-1", "--first-parent", f"--before={day} 00:00:00 +0000", head)
    if not sha.strip():
        raise GitError(f"no commit before {day} on {head}")
    return sha.strip()


def commit_date(repo: Path, rev: str) -> str:
    return _git(repo, "show", "-s", "--format=%cI", rev).strip()


@dataclass
class CommitInfo:
    sha: str
    parents: list[str]
    author: str
    date: str
    message: str

    @property
    def subject(self) -> str:
        return self.message.splitlines()[0] if self.message else ""

    @property
    def is_merge(self) -> bool:
        return len(self.parents) > 1


_FIELD = "\x1f"
_RECORD = "\x1e"


def first_parent_commits(repo: Path, base: str, head: str = "HEAD") -> list[CommitInfo]:
    """Commits on the first-parent path base..head, oldest first."""
    out = _git(
        repo,
        "log",
        "--first-parent",
        "--reverse",
        f"--format=%H{_FIELD}%P{_FIELD}%an{_FIELD}%cI{_FIELD}%B{_RECORD}",
        f"{base}..{head}",
    )
    commits = []
    for rec in out.split(_RECORD):
        rec = rec.strip("\n")
        if not rec:
            continue
        sha, parents, author, date, message = rec.split(_FIELD, 4)
        commits.append(CommitInfo(sha, parents.split(), author, date, message.strip()))
    return commits


@dataclass
class FileChange:
    path: str
    status: str  # A, M, D (renames are split into D + A)
    added: int
    deleted: int

    @property
    def kind(self) -> FileKind:
        return classify_path(self.path)

    @property
    def lines(self) -> int:
        return self.added + self.deleted


def commit_changes(repo: Path, commit: CommitInfo) -> list[FileChange]:
    if not commit.parents:
        return []
    base = commit.parents[0]
    statuses: dict[str, str] = {}
    for line in _git(repo, "diff", "--no-renames", "--name-status", base, commit.sha).splitlines():
        if line.strip():
            status, path = line.split("\t", 1)
            statuses[path] = status[0]
    changes = []
    for line in _git(repo, "diff", "--no-renames", "--numstat", base, commit.sha).splitlines():
        if not line.strip():
            continue
        added, deleted, path = line.split("\t", 2)
        changes.append(
            FileChange(
                path=path,
                status=statuses.get(path, "M"),
                added=int(added) if added.isdigit() else 0,  # "-" for binary files
                deleted=int(deleted) if deleted.isdigit() else 0,
            )
        )
    return changes


def _branch_subjects(repo: Path, commit: CommitInfo) -> list[str]:
    if not commit.is_merge:
        return []
    out = _git(repo, "log", "--format=%s", f"{commit.parents[0]}..{commit.parents[1]}")
    return [s for s in out.splitlines() if s.strip()]


def title_and_pr(commit: CommitInfo) -> tuple[str, int | None]:
    subject = commit.subject
    if m := MERGE_PR_RE.match(subject):
        body = [ln.strip() for ln in commit.message.splitlines()[1:] if ln.strip()]
        return (body[0] if body else subject), int(m.group(1))
    if m := SQUASH_PR_RE.search(subject):
        return subject, int(m.group(1))
    return subject, None


@dataclass
class Limits:
    max_source_files: int = DEFAULT_MAX_SOURCE_FILES
    max_source_lines: int = DEFAULT_MAX_SOURCE_LINES


@dataclass
class Candidate:
    sha: str
    parent: str
    date: str
    pr: int | None
    title: str
    message: str
    source_files: list[str]
    tests_added: list[str]
    tests_modified: list[str]
    ignored_files: list[str]
    source_lines: int
    test_lines: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sha": self.sha,
            "parent": self.parent,
            "date": self.date[:10],
            "pr": self.pr,
            "title": self.title,
            "message": self.message,
            "source_files": self.source_files,
            "tests_added": self.tests_added,
            "tests_modified": self.tests_modified,
            "ignored_files": self.ignored_files,
            "source_lines": self.source_lines,
            "test_lines": self.test_lines,
        }


def mask_emails(text: str) -> str:
    return _EMAIL_RE.sub("<email>", text)


def _trim_message(message: str, max_lines: int = 12, max_chars: int = 800) -> str:
    lines = [ln.rstrip() for ln in message.strip().splitlines() if not _TRAILER_RE.match(ln)]
    while lines and not lines[-1]:
        lines.pop()
    text = "\n".join(lines[:max_lines])
    if len(lines) > max_lines or len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n[...]"
    return mask_emails(text)


def is_feature_title(title: str) -> bool:
    if _NON_FEATURE_TYPE_RE.match(title):
        return False
    return bool(FEAT_TITLE_RE.match(title) or FEAT_VERB_RE.match(_SCOPE_PREFIX_RE.sub("", title)))


def evaluate(
    repo: Path, commit: CommitInfo, limits: Limits, kind: str = "fix"
) -> tuple[Candidate | None, str]:
    """Return (candidate, "candidate") or (None, reason it was rejected)."""
    subject = commit.subject
    if BOT_RE.search(commit.author):
        return None, "bot author"
    if REVERT_RE.match(subject):
        return None, "revert"
    if DEPS_RE.search(subject):
        return None, "dependency bump"
    title, pr = title_and_pr(commit)
    if kind == "feature":
        if not is_feature_title(title) or FIX_RE.search(title):
            return None, "no feature keyword"
    else:
        keyword_text = "\n".join([commit.message, *_branch_subjects(repo, commit)])
        if not FIX_RE.search(keyword_text):
            return None, "no fix keyword"
    changes = commit_changes(repo, commit)
    source = [c for c in changes if c.kind == "source"]
    tests = [c for c in changes if c.kind == "test"]
    if not source:
        return None, "no source change"
    if len(source) > limits.max_source_files:
        return None, "too many source files"
    source_lines = sum(c.lines for c in source)
    if source_lines > limits.max_source_lines:
        return None, "too many source lines"
    if not any(c.status in ("A", "M") for c in tests):
        return None, "no test added or changed"
    return (
        Candidate(
            sha=commit.sha,
            parent=commit.parents[0],
            date=commit.date,
            pr=pr,
            title=mask_emails(title),
            message=_trim_message(commit.message),
            source_files=[c.path for c in source],
            tests_added=[c.path for c in tests if c.status == "A"],
            tests_modified=[c.path for c in tests if c.status == "M"],
            ignored_files=[c.path for c in changes if c.kind == "ignored"],
            source_lines=source_lines,
            test_lines=sum(c.lines for c in tests),
        ),
        "candidate",
    )


@dataclass
class MiningResult:
    repo: str
    cutoff: str
    cutoff_date: str
    head: str
    head_date: str
    limits: Limits
    commits_scanned: int
    kind: str = "fix"
    reasons: Counter[str] = field(default_factory=Counter)
    candidates: list[Candidate] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "generated": datetime.now(UTC).isoformat(timespec="seconds"),
            "cutoff": self.cutoff,
            "cutoff_date": self.cutoff_date,
            "head": self.head,
            "head_date": self.head_date,
            "criteria": {
                "keywords": (
                    "title is feat: or starts with add|allow|support|implement|introduce|expose"
                    "|new (after any 'scope:' prefix), and has no fix keyword"
                    if self.kind == "feature"
                    else "fix|bug|regression|broken (message or merged commit subjects)"
                ),
                "max_source_files": self.limits.max_source_files,
                "max_source_lines": self.limits.max_source_lines,
                "requires_test_change": True,
            },
            "commits_scanned": self.commits_scanned,
            "rejected": dict(sorted((k, v) for k, v in self.reasons.items() if k != "candidate")),
            "candidate_count": len(self.candidates),
            "candidates": [c.to_dict() for c in self.candidates],
        }


def mine(
    repo_name: str,
    repo_path: Path,
    cutoff: str,
    head: str = "HEAD",
    limits: Limits | None = None,
    kind: str = "fix",
) -> MiningResult:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    limits = limits or Limits()
    cutoff_sha = resolve_rev(repo_path, cutoff)
    head_sha = resolve_rev(repo_path, head)
    commits = first_parent_commits(repo_path, cutoff_sha, head_sha)
    result = MiningResult(
        repo=repo_name,
        cutoff=cutoff_sha,
        cutoff_date=commit_date(repo_path, cutoff_sha),
        head=head_sha,
        head_date=commit_date(repo_path, head_sha),
        limits=limits,
        commits_scanned=len(commits),
        kind=kind,
    )
    for commit in commits:
        candidate, reason = evaluate(repo_path, commit, limits, kind)
        result.reasons[reason] += 1
        if candidate is not None:
            result.candidates.append(candidate)
    return result


def write_candidates(result: MiningResult, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        if result.kind == "feature":
            f.write(
                "# Generated by `repoctx eval mine --kind feature`. Small feature commits after\n"
                "# the cutoff, as sources for convention tasks: the commit's tests become the\n"
                "# hidden check and the internal helper it used becomes the key.\n"
            )
        else:
            f.write(
                "# Generated by `repoctx eval mine`. Candidate bug-fix commits after the cutoff.\n"
                "# Pick tasks from here; write the issue text yourself (no hints about the fix).\n"
            )
        yaml.safe_dump(result.to_dict(), f, sort_keys=False, allow_unicode=True, width=100)


@dataclass
class CutoffOption:
    day: str
    cutoff: str
    cutoff_date: str
    commits_after: int
    candidates_after: int


def compare_cutoffs(
    repo_name: str,
    repo_path: Path,
    days: list[str],
    head: str = "HEAD",
    limits: Limits | None = None,
) -> list[CutoffOption]:
    """Candidate counts for several cutoff dates, mining the history only once."""
    days = sorted(days)
    cutoffs = {d: last_commit_before(repo_path, d, head) for d in days}
    result = mine(repo_name, repo_path, cutoffs[days[0]], head, limits)
    candidate_shas = {c.sha for c in result.candidates}
    options = []
    for d in days:
        after = {c.sha for c in first_parent_commits(repo_path, cutoffs[d], head)}
        options.append(
            CutoffOption(
                day=d,
                cutoff=cutoffs[d],
                cutoff_date=commit_date(repo_path, cutoffs[d]),
                commits_after=len(after),
                candidates_after=len(after & candidate_shas),
            )
        )
    return options

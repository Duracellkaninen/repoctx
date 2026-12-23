"""Decides which files of a repo are indexed, and reads them.

Only files that git tracks are considered, either from the working tree or straight from a commit's
git objects (no checkout needed). Skipped: languages the repo doesn't list, vendored and generated
code, minified files, symlinks, and anything over 1 MB.
"""

from __future__ import annotations

import re
import stat
import subprocess
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from repoctx.config import Language

MAX_BYTES = 1_000_000
MAX_MEAN_LINE_CHARS = 300  # longer on average: minified or data, not code to read

# extension -> (language in repos.yaml, tree-sitter grammar)
EXTENSIONS: dict[str, tuple[Language, str]] = {
    ".py": ("python", "python"),
    ".pyi": ("python", "python"),
    ".go": ("go", "go"),
    ".ts": ("ts", "typescript"),
    ".mts": ("ts", "typescript"),
    ".cts": ("ts", "typescript"),
    ".tsx": ("ts", "tsx"),
    ".js": ("js", "javascript"),
    ".mjs": ("js", "javascript"),
    ".cjs": ("js", "javascript"),
    ".jsx": ("js", "javascript"),
}
VENDORED_DIRS = {"vendor", "node_modules", "third_party", "bower_components", "dist", ".yarn"}
_MINIFIED_RE = re.compile(r"[.-](min|bundle)\.[cm]?js$")
_GENERATED_RE = re.compile(
    rb"^\W*(Code generated\b.*\bDO NOT EDIT|@generated\b)", re.IGNORECASE | re.MULTILINE
)

TEST_FILE_RES = (
    re.compile(r"_test\.go$"),
    re.compile(r"(^|/)test_[^/]*\.py$"),
    re.compile(r"_test\.py$"),
    re.compile(r"(^|/)conftest\.py$"),
    re.compile(r"\.(test|spec)\.[cm]?[jt]sx?$"),
)
TEST_DIRS = {
    "test",
    "tests",
    "testdata",
    "__tests__",
    "__snapshots__",
    "fixtures",
    "runtime-tests",
}


class WalkError(RuntimeError):
    pass


def is_test_path(path: str) -> bool:
    return any(part in TEST_DIRS for part in PurePosixPath(path).parts[:-1]) or any(
        r.search(path) for r in TEST_FILE_RES
    )


@dataclass(frozen=True)
class Entry:
    """A file that may be indexed. `size` and `mtime_ns` tell whether it can have changed."""

    path: str
    language: Language
    grammar: str
    size: int
    mtime_ns: int | None  # None when read from a commit
    oid: str


@dataclass
class Listing:
    entries: list[Entry] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)  # reason -> number of files


def skip_reason(path: str, languages: list[Language]) -> str | None:
    """Why a path is never indexed, or None if it may be."""
    p = PurePosixPath(path)
    known = EXTENSIONS.get(p.suffix.lower())
    if known is None:
        return "not code"
    if languages and known[0] not in languages:
        return "other language"
    if any(part in VENDORED_DIRS for part in p.parts[:-1]):
        return "vendored"
    if _MINIFIED_RE.search(p.name):
        return "minified"
    return None


def content_skip_reason(data: bytes) -> str | None:
    if b"\0" in data:
        return "binary"
    if _GENERATED_RE.search(data[:4000]):
        return "generated"
    if len(data) / (data.count(b"\n") + 1) > MAX_MEAN_LINE_CHARS:
        return "minified"
    return None


def git(repo: Path, *args: str) -> bytes:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        raise WalkError(f"git {args[0]} failed: {err}")
    return proc.stdout


def resolve_commit(repo: Path, rev: str) -> str:
    return git(repo, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}").decode().strip()


class Source:
    """Where the files come from: a repo's working tree, or one of its commits."""

    def __init__(self, repo: Path, languages: list[Language], commit: str | None = None):
        self.repo = repo
        self.languages = languages
        self.at_commit = commit is not None
        self.commit = resolve_commit(repo, commit or "HEAD")

    def list(self) -> Listing:
        out = Listing()
        for mode, oid, size, path in self._tracked():
            reason = skip_reason(path, self.languages)
            mtime = None
            if reason is None and not mode.startswith("100"):
                reason = "link"  # symlink or submodule: may point outside the repo
            if reason is None and not self.at_commit:
                try:
                    st = (self.repo / path).lstat()
                except OSError:
                    continue  # deleted, but not committed yet
                if stat.S_ISREG(st.st_mode):
                    size, mtime = st.st_size, st.st_mtime_ns
                else:
                    reason = "link"
            if reason is None and size > MAX_BYTES:
                reason = "too large"
            if reason is not None:
                out.skipped[reason] += 1
                continue
            language, grammar = EXTENSIONS[PurePosixPath(path).suffix.lower()]
            out.entries.append(Entry(path, language, grammar, size, mtime, oid))
        return out

    def _tracked(self) -> Iterator[tuple[str, str, int, str]]:
        """(mode, object id, size, path) of every tracked file."""
        if self.at_commit:
            for rec in _records(git(self.repo, "ls-tree", "-r", "-z", "--long", self.commit)):
                meta, path = rec.split("\t", 1)
                mode, _, oid, size = meta.split()
                yield mode, oid, int(size) if size != "-" else 0, path
            return
        seen = set()
        for rec in _records(git(self.repo, "ls-files", "-s", "-z")):
            meta, path = rec.split("\t", 1)
            mode, oid, _ = meta.split()
            if path not in seen:  # a merge conflict lists a file up to three times
                seen.add(path)
                yield mode, oid, 0, path

    def paths(self) -> list[str]:
        """Every tracked file, also those that aren't indexed."""
        return [path for *_, path in self._tracked()]

    def read_text(self, path: str) -> str | None:
        """A single tracked file, or None if it's a link, missing, too large or not text."""
        found = [t for t in self._tracked() if t[3] == path and t[0].startswith("100")]
        if not found:
            return None
        if self.at_commit:
            data = git(self.repo, "cat-file", "blob", found[0][1])
        else:
            p = self.repo / path
            if p.is_symlink() or not p.is_file():
                return None
            data = p.read_bytes()
        return None if len(data) > MAX_BYTES or b"\0" in data else data.decode("utf-8", "replace")

    def read(self, entries: list[Entry]) -> Iterator[tuple[Entry, bytes]]:
        if not self.at_commit:
            for e in entries:
                try:
                    yield e, (self.repo / e.path).read_bytes()
                except FileNotFoundError:
                    continue
            return
        if not entries:
            return
        proc = subprocess.Popen(
            ["git", "-C", str(self.repo), "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        assert proc.stdin and proc.stdout
        try:
            for e in entries:
                proc.stdin.write(e.oid.encode() + b"\n")
                proc.stdin.flush()
                header = proc.stdout.readline().split()
                if len(header) != 3:
                    raise WalkError("git cat-file: object missing (shallow or partial clone?)")
                data = proc.stdout.read(int(header[2]))
                proc.stdout.read(1)  # trailing newline
                yield e, data
        finally:
            proc.stdin.close()
            proc.stdout.close()
            proc.wait()


def _records(raw: bytes) -> Iterator[str]:
    for rec in raw.split(b"\0"):
        if rec:
            yield rec.decode("utf-8", "surrogateescape")

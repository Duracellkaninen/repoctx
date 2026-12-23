"""What the wiki is written from: one version of a repo, read through its index."""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import PurePosixPath

from repoctx.index import store
from repoctx.index.walker import Source

Count = Callable[[str], int]  # text -> tokens

# Files that tell how a project is built, tested and checked. Only from the top folder.
_BUILD_FILES = re.compile(
    r"^(package\.json|pyproject\.toml|setup\.cfg|tox\.ini|noxfile\.py|go\.mod|(GNU)?[Mm]akefile"
    r"|[Tt]askfile\.ya?ml|[Jj]ustfile|bunfig\.toml|deno\.jsonc?|\.golangci\.ya?ml"
    r"|\.pre-commit-config\.yaml|biome\.jsonc?|CONTRIBUTING(\.\w+)?)$"
)
_WORKFLOW = re.compile(r"^\.github/workflows/[^/]*(ci|test|lint|check|build|main)[^/]*\.ya?ml$")
_README = re.compile(r"^README(\.(md|rst|txt))?$", re.IGNORECASE)
MAX_WORKFLOWS = 3
_ASIDE_DIRS = {"benchmark", "benchmarks", "bench", "example", "examples"}


@dataclass(frozen=True)
class File:
    path: str
    language: str
    aside: bool  # a test, benchmark or example: not described file by file
    text: str

    @cached_property
    def lines(self) -> list[str]:
        return self.text.splitlines()


@dataclass(frozen=True)
class Definition:
    path: str
    line: int
    name: str
    qualified: str
    kind: str


@dataclass
class View:
    name: str
    commit: str
    files: dict[str, File]
    paths: frozenset[str]  # every tracked file, and every folder
    readme: str
    build_files: dict[str, str]
    definitions: list[Definition]
    where: dict[str, set[str]] = field(default_factory=dict)  # identifier -> files that use it

    def only(self, prefix: str) -> View:
        """The same repo, but describing just the code under one folder."""
        prefix = prefix.strip("/") + "/"
        kept = {p: f for p, f in self.files.items() if p.startswith(prefix)}
        return View(
            self.name,
            self.commit,
            kept,
            self.paths,
            self.readme,
            self.build_files,
            [d for d in self.definitions if d.path in kept],
            {n: used for n, paths in self.where.items() if (used := paths & kept.keys())},
        )


def _without_html(text: str) -> str:
    """READMEs often start with a screenful of logos and badges."""
    return re.sub(
        r"\n\s*\n\s*", "\n\n", re.sub(r"</?[a-zA-Z][^>]*>|<!--.*?-->", "", text, flags=re.S)
    )


def load_view(name: str, source: Source, con: sqlite3.Connection) -> View:
    """`con` is an index of the same version of the repo as `source`."""
    rows = con.execute("SELECT path, language, is_test FROM files WHERE skipped IS NULL")
    indexed = {
        path: (language, bool(is_test) or not _ASIDE_DIRS.isdisjoint(path.split("/")[:-1]))
        for path, language, is_test in rows
    }
    entries = [e for e in source.list().entries if e.path in indexed]
    files = {
        e.path: File(e.path, *indexed[e.path], data.decode("utf-8", "replace"))
        for e, data in source.read(entries)
    }
    tracked = source.paths()
    folders = {str(d) for p in tracked for d in PurePosixPath(p).parents if str(d) != "."}
    readme = next((p for p in sorted(tracked) if _README.match(p)), None)
    build = [p for p in sorted(tracked) if _BUILD_FILES.match(p)]
    build += [p for p in sorted(tracked) if _WORKFLOW.match(p)][:MAX_WORKFLOWS]
    where: dict[str, set[str]] = defaultdict(set)
    for ident, path in con.execute(
        "SELECT i.name, f.path FROM identifiers i JOIN files f ON f.id = i.file_id"
    ):
        where[ident].add(path)
    definitions = [
        Definition(*r)
        for r in con.execute(
            "SELECT DISTINCT f.path, d.line, d.name, d.qualified, d.kind FROM definitions d"
            " JOIN chunks c ON c.id = d.chunk_id JOIN files f ON f.id = c.file_id"
            " ORDER BY f.path, d.line"
        )
    ]
    return View(
        name=name,
        commit=store.meta(con)["indexed_commit"],
        files=dict(sorted(files.items())),
        paths=frozenset(tracked) | folders,
        readme=_without_html((source.read_text(readme) if readme else None) or ""),
        build_files={p: text for p in build if (text := source.read_text(p))},
        definitions=definitions,
        where=dict(where),
    )

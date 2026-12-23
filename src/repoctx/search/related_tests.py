"""Which tests cover a source file, and the command that runs them.

No model and no running code: a test file counts as related when it's named after the source file,
or when it uses names that the source file defines. Rare names count more than common ones.
"""

from __future__ import annotations

import json
import math
import posixpath
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field

MAX_NAMES = 200  # per source file, so a huge file stays fast
MIN_SHARE = 0.25  # leave out tests that score less than this share of the best one
_TEST_MARK = re.compile(r"^test[_-]|[._-](test|spec)s?$", re.IGNORECASE)


@dataclass
class RelatedTest:
    path: str
    score: float
    uses: list[str] = field(default_factory=list)  # names from the source file, rarest first


def subject(path: str) -> str:
    """The name that a source file and its test share: `src/util/db.py`, `test/test_db.py` -> db."""
    name = posixpath.basename(path).rsplit(".", 1)[0]
    stem = _TEST_MARK.sub("", name).lower()
    if stem in {"index", "__init__", "mod", "main"}:  # named after its folder
        return posixpath.basename(posixpath.dirname(path)).lower() or stem
    return stem


def is_runnable(path: str) -> bool:
    """A test file itself, not a helper or a sample that lies among the tests."""
    return bool(_TEST_MARK.search(posixpath.basename(path).rsplit(".", 1)[0]))


def find(con: sqlite3.Connection, paths: list[str], limit: int = 3) -> list[RelatedTest]:
    """The test files that most likely cover `paths`, best first."""
    rows = con.execute("SELECT id, path FROM files WHERE is_test").fetchall()
    tests = {i: p for i, p in rows if is_runnable(p)}
    [(files,)] = con.execute("SELECT count(*) FROM files")
    total: dict[str, RelatedTest] = {}
    for path in paths:
        found: dict[str, RelatedTest] = {}

        def add(test: str, points: float, name: str = "", found: dict = found) -> None:
            hit = found.setdefault(test, RelatedTest(test, 0.0))
            hit.score += points
            if name:
                hit.uses.append(name)

        rows = con.execute(
            """
            WITH names AS (
                SELECT DISTINCT d.name FROM definitions d
                JOIN chunks c ON c.id = d.chunk_id JOIN files f ON f.id = c.file_id
                WHERE f.path = ? LIMIT ?
            )
            SELECT i.name, i.file_id, (SELECT count(*) FROM identifiers x WHERE x.name = i.name)
            FROM identifiers i JOIN names USING (name) JOIN files f ON f.id = i.file_id
            WHERE f.is_test
            """,
            (path, MAX_NAMES),
        ).fetchall()
        for name, file_id, used_in in sorted(rows, key=lambda r: (r[2], r[0])):
            if file_id in tests:
                add(tests[file_id], math.log(1 + files / used_in) ** 2 / 10, name)
        folder = posixpath.dirname(path)
        for test in tests.values():
            same_name = subject(test) == subject(path)
            same_folder = posixpath.dirname(test) == folder
            if same_name or same_folder:
                add(test, 6.0 * same_name + 3.0 * same_folder + 3.0 * (same_name and same_folder))
        best = max((t.score for t in found.values()), default=0)
        for test in found.values():  # each source file has the same say
            both = total.setdefault(test.path, RelatedTest(test.path, 0.0))
            both.score += test.score / best
            both.uses += [n for n in test.uses if n not in both.uses]
    ranked = sorted(total.values(), key=lambda t: (-t.score, t.path))
    return [t for t in ranked if t.score >= MIN_SHARE * ranked[0].score][:limit]


def command(
    tests: list[str],
    sources: list[str],
    read: Callable[[str], str | None],
    template: str | None = None,
) -> str | None:
    """How to run these test files, or None if the repo's test program isn't one we know.

    `template` is `test_cmd` in repos.yaml: `{files}` is replaced by the test files, `{folders}` by
    their folders and those of the source files. Without either, it runs everything, so it's no use.
    """
    if not tests:
        return None
    # Go tests a folder at a time. The source file's own folder is where a new test would go.
    around = (posixpath.dirname(p) for p in (*sources, *tests))
    folders = " ".join(dict.fromkeys(f"./{d}" if d else "." for d in around))
    files = " ".join(f'"{t}"' if " " in t else t for t in tests)
    if template and ("{files}" in template or "{folders}" in template):
        return template.replace("{files}", files).replace("{folders}", folders)
    kind = tests[0].rsplit(".", 1)[-1]
    if kind == "go":
        return f"go test {folders}"
    if kind == "py":
        return f"python -m pytest -q {files}"
    try:
        package = json.loads(read("package.json") or "{}")
        known = {**package.get("dependencies", {}), **package.get("devDependencies", {})}
    except (ValueError, AttributeError, TypeError):
        return None
    if "vitest" in known:  # without coverage: it's slow, and its table hides the results
        return f"npx vitest run --coverage.enabled=false {files}"
    return f"npx jest {files}" if "jest" in known else None

"""Chooses what goes into the wiki: packages, representative files and the most used symbols."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath

from repoctx.wiki.source import Definition, File, View

MIN_PACKAGE_FILES = 3  # smaller folders are described together with the folder above
TYPICAL_LINES = 200
SIGNATURE_LINES = 6

# Each finds the imported names and the module they come from.
_PY_IMPORT = re.compile(
    r"^[ \t]*from\s+(?P<module>[\w.]+)\s+import\s+(?P<names>\([^)]*\)|[^\n]+)", re.MULTILINE
)
_JS_IMPORT = re.compile(
    r"^[ \t]*(?:import|export)\b(?P<names>[^;'\"]*?)\bfrom\s*['\"](?P<module>[^'\"]+)", re.MULTILINE
)
_GO_PACKAGE = re.compile(r"^package (\w+)", re.MULTILINE)


def _folder(path: str) -> str:
    parent = str(PurePosixPath(path).parent)
    return "" if parent == "." else parent


def packages(paths: list[str]) -> dict[str, list[str]]:
    """Folder -> its files. Folders with few files are merged into the one above."""
    out: dict[str, list[str]] = defaultdict(list)
    for p in paths:
        out[_folder(p)].append(p)
    depth = max((d.count("/") + 1 for d in out if d), default=0)
    for level in range(depth, 0, -1):
        for d in [d for d in out if d and d.count("/") + 1 == level]:
            if len(out[d]) < MIN_PACKAGE_FILES:
                out[_folder(d)] += out.pop(d)
    return {d: sorted(files) for d, files in sorted(out.items())}


def representative(view: View, sources: int = 24, tests: int = 6) -> list[File]:
    """Files of a typical size, spread over the packages."""
    out: list[File] = []
    for limit, aside in ((sources, False), (tests, True)):
        files = [f for f in view.files.values() if f.aside == aside and f.lines]
        size = {f.path: abs(math.log(len(f.lines) / TYPICAL_LINES)) for f in files}
        queues = [
            sorted(group, key=lambda p: (size[p], p))
            for group in packages([f.path for f in files]).values()
        ]
        queues.sort(key=lambda q: -len(q))
        picked: list[str] = []
        while len(picked) < limit and any(queues):
            picked += [q.pop(0) for q in queues if q]
        out += [view.files[p] for p in picked[:limit]]
    return out


def is_public(d: Definition, f: File) -> bool:
    if f.language == "go":
        return d.name[:1].isupper()
    if f.language == "python":
        return not d.name.startswith("_")
    return "export" in f.lines[d.line - 1] or bool(
        re.search(rf"^export\s*(type\s*)?\{{[^}}]*\b{re.escape(d.name)}\b", f.text, re.MULTILINE)
    )


def signature(d: Definition, f: File) -> str:
    """The definition's first line, or all lines up to its closing bracket."""
    out = ""
    for line in f.lines[d.line - 1 : d.line - 1 + SIGNATURE_LINES]:
        out = f"{out} {line.strip()}".strip()
        closed = sum(map(out.count, "([")) <= sum(map(out.count, ")]"))
        if closed and not out.endswith(("=", "<", "|", "&", "=>", ",")):
            break
    return re.sub(r"\s+", " ", out).rstrip(" {:=")[:300]


def top_level(view: View, paths: list[str]) -> list[Definition]:
    """The public functions, types and variables of some files."""
    wanted = set(paths)
    return [
        d
        for d in view.definitions
        if d.path in wanted and d.qualified == d.name and is_public(d, view.files[d.path])
    ]


@dataclass(frozen=True)
class ApiSymbol:
    definition: Definition
    signature: str
    files: int  # other files that use it
    usage: str  # path:line of one real use
    usage_line: str


def _module(path: str) -> str:
    """The name a file is imported by: `util` for util/__init__.py, `context` for context.ts."""
    p = PurePosixPath(path)
    return p.parent.name if p.stem in ("__init__", "index") else p.stem


def _usage_lines(d: Definition, defined_in: File, f: File, ambiguous: bool) -> list[int]:
    """Lines (from 1) of `f` that use a symbol from another file, judging by names and imports.

    For an `ambiguous` name, the import has to name the file that defines it.
    """
    name = re.escape(d.name)
    skip: list[tuple[int, int]] = []
    if f.language == "go":
        if _folder(f.path) == _folder(d.path):
            pattern = rf"(?<![.\w]){name}\b(?!\s*:[^=])"
        else:
            package = _GO_PACKAGE.search(defined_in.text)
            pattern = rf"\b{package.group(1) if package else ''}\.{name}\b"
    else:
        imports = list((_PY_IMPORT if f.language == "python" else _JS_IMPORT).finditer(f.text))
        skip = [m.span() for m in imports]
        by_name = [
            m
            for m in imports
            if re.search(rf"\b{name}\b", m["names"])
            and (not ambiguous or _module(m["module"].replace(".", "/")) == _module(d.path))
        ]
        pattern = (
            rf"(?<![.\w]){name}\b" if by_name else rf"\b{re.escape(_module(d.path))}\.{name}\b"
        )
    comment = "#" if f.language == "python" else "//"
    lines = []
    for m in re.finditer(pattern, f.text):
        line = f.text.count("\n", 0, m.start()) + 1
        if any(a <= m.start() < b for a, b in skip):
            continue
        if not f.lines[line - 1].lstrip().startswith((comment, "*", "/*")):
            lines.append(line)
    return lines


def api_symbols(view: View, limit: int = 40) -> list[ApiSymbol]:
    """The public symbols that most other files use."""
    sources = [f.path for f in view.files.values() if not f.aside]
    found = top_level(view, sources)
    names = Counter(d.name for d in found)
    ranked = []
    for d in found:
        home = view.files[d.path]
        uses = [
            (path, line)
            for path in sorted(view.where.get(d.name, set()) - {d.path})
            if (f := view.files.get(path)) and not f.aside
            for line in _usage_lines(d, home, f, names[d.name] > 1)
        ]
        if not uses:
            continue
        calls = [u for u in uses if f"{d.name}(" in view.files[u[0]].lines[u[1] - 1]]
        path, line = (calls or uses)[0]
        files = len({p for p, _ in uses})
        text = view.files[path].lines[line - 1].strip()[:200]
        symbol = ApiSymbol(d, signature(d, home), files, f"{path}:{line}", text)
        ranked.append((-files, -len(uses), d.path, d.line, symbol))
    return [r[-1] for r in sorted(ranked, key=lambda r: r[:4])[:limit]]

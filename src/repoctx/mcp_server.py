"""The MCP server: lets coding agents search the indexed code and read the wikis. Read-only.

Every repo is looked up through `privacy.RepoRegistry`, so an agent only reaches the repos that the
server's profile may show, and can't tell a private repo from one that doesn't exist.

Tools return plain text: some clients show structured output to the model as escaped JSON.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import re
import sqlite3
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from repoctx import privacy
from repoctx.config import Config, RepoConfig
from repoctx.index import embed, encoder, query_server, store, symbols, walker
from repoctx.search import hybrid, related_tests, setters
from repoctx.wiki import render

MAX_CHUNK_LINES = 40  # per search result
FULL_RESULTS = 3  # the code of the first results is shown, the others only say where they are
NOT_EVERYTHING = (
    "[Best matches only. To see everywhere a setting or function is set, changed or used, "
    "grep for its exact name.]"
)
MAX_READ_LINES = 400
MAX_PAGE_CHARS = 12_000  # longer package pages are shortened; about 3,000 tokens
MAX_SYMBOLS = 30
TOP_FOLDER = {"", ".", "(top folder)"}

# The tools are few and small, so Claude Code may load them at the start of a session. Otherwise an
# agent only sees their names until it searches for them.
_META = {"anthropic/alwaysLoad": True}
_ANNOTATIONS = ToolAnnotations(read_only_hint=True, open_world_hint=False)

Repo = Annotated[
    str | None, Field(description="Repo name from list_repos. Leave out for the current repo.")
]


def current_repo(repos: list[RepoConfig], folder: Path) -> str | None:
    """The repo that `folder` belongs to, also if it's in another git worktree of that repo."""
    folder = folder.resolve()
    around = [r for r in repos if folder.is_relative_to(r.path.resolve())]
    if around:
        return max(around, key=lambda r: len(r.path.resolve().parts)).name
    git_dir = _git_dir(folder)
    if git_dir is None:
        return None
    return next((r.name for r in repos if _git_dir(r.path) == git_dir), None)


def _git_dir(folder: Path) -> Path | None:
    try:
        out = walker.git(folder, "rev-parse", "--path-format=absolute", "--git-common-dir")
    except walker.WalkError:
        return None
    return Path(out.decode("utf-8", "replace").strip()).resolve()


class Library:
    """What the tools read: the index and the wiki of each visible repo."""

    def __init__(
        self,
        cfg: Config,
        registry: privacy.RepoRegistry,
        commit: str | None = None,
        folder: Path | None = None,
        show_wiki: bool = False,
    ):
        self.cfg = cfg
        self.registry = registry
        self.commit = commit  # serve the index and wiki of this commit instead of the newest ones
        self.show_wiki = show_wiki
        self.encode_query = embed.QueryEncoder(cfg.embed)
        repos = registry.visible()
        self.here = current_repo(repos, folder) if folder else None
        self.default = self.here or (repos[0].name if len(repos) == 1 else None)

    def names(self) -> str:
        return ", ".join(r.name for r in self.registry.visible())

    def pick(self, repo: str | None) -> RepoConfig:
        name = repo or self.default
        if name is None:
            raise ToolError(f"Say which repo you mean: {self.names()}")
        return self.registry.get(name)

    def index_path(self, repo: RepoConfig) -> Path:
        return store.index_path(repo, self.cfg.data_dir, self.commit)

    def wiki(self, repo: RepoConfig) -> Path:
        return render.wiki_dir(repo, self.cfg.data_dir, self.commit)

    def page(self, repo: RepoConfig, name: str) -> str:
        path = self.wiki(repo) / name
        if not path.is_file():
            raise ToolError(
                f"There are no notes on {repo.name} yet (`repoctx wiki build` writes them). "
                "Use search_code instead."
            )
        return path.read_text(encoding="utf-8")

    def describe(self, repo: RepoConfig) -> str:
        """One line: name, languages, what is indexed, and with the wiki, if there are notes."""
        languages = ", ".join(repo.languages) or "all languages"
        try:
            with store.open_index(self.index_path(repo)) as con:
                info = store.meta(con)
            index = f"indexed at commit {info.get('indexed_commit', '?')[:12]}"
            if info.get("source") == "working tree":
                index += ", with any changes that weren't committed then"
        except store.IndexUnavailable:
            index = "not indexed"
        if not self.show_wiki:
            return f"{repo.name} ({languages}): {index}"
        notes = "no notes"
        info_file = self.wiki(repo) / "info.json"
        if info_file.is_file():
            commit = json.loads(info_file.read_text(encoding="utf-8")).get("commit", "?")
            notes = f"notes written at commit {commit[:12]}"
        return f"{repo.name} ({languages}): {index}; {notes}"


def instructions(lib: Library) -> str:
    repos = "\n".join(f"- {lib.describe(r)}" for r in lib.registry.visible())
    if lib.default:
        repos += f"\nThe current repo is {lib.default}, so you can leave `repo` out."
    notes = """
- repo_overview and package_summary explain how the code is organised and where to look.
- conventions and internal_api: read them before you write new code, to reuse what exists."""
    if not lib.show_wiki or not any(
        (lib.wiki(r) / "overview.md").is_file() for r in lib.registry.visible()
    ):
        notes = ""  # don't send agents to tools that have nothing to say
    return f"""\
Search{" and written notes" if notes else ""} for these code repositories:
{repos}

Start here instead of searching and reading files one by one:
- search_code finds code by what it does or by name, across a whole repo in one call.
- find_symbol shows where a function, class or type is defined.
- find_tests gives the tests for the files you change, and the command that runs only those.{notes}

Search shows the best matches, not every place that matters. Before you explain how something
behaves, grep for the exact names of the settings and functions involved, to see everywhere they
are set, changed or used, and open the functions your answer depends on.

These tools show the code as it was when it was indexed, so read a file before you edit it."""


def clean_path(path: str) -> str:
    path = path.strip().replace("\\", "/").strip("/")
    while path.startswith("./"):
        path = path[2:]
    return path


def limited(text: str, most: int) -> tuple[str, int]:
    """(at most `most` lines, how many were left out)"""
    lines = text.split("\n")
    return "\n".join(lines[:most]), max(0, len(lines) - most)


def _defining_line(con: sqlite3.Connection, hit: symbols.SymbolHit) -> str:
    [(text, start, end)] = con.execute(
        "SELECT text, start_line, end_line FROM chunks WHERE id = ?", (hit.chunk_id,)
    )
    name = re.compile(rf"(?<!\w){re.escape(hit.qualified.rsplit('.', 1)[-1])}(?!\w)")
    lines = text.split("\n")
    # A chunk can begin with the line of its class, and a class leaves out its methods' bodies. So
    # count from the end, then from the start, and otherwise take the first line with the name.
    likely = [
        lines[i] for i in (hit.line - end - 1, hit.line - start) if -len(lines) <= i < len(lines)
    ]
    return next((line.strip()[:160] for line in (*likely, *lines) if name.search(line)), "")


def _file_notes(page: str) -> dict[str, str]:
    """File path -> its section of a package page, in order."""
    _, _, files = page.partition("\n## Files\n")
    parts = re.split(r"^### (\S+)$", files, flags=re.MULTILINE)
    return {path: text.strip() for path, text in zip(parts[1::2], parts[2::2], strict=True)}


def _shortened(page: str) -> str:
    """The summary, with one line per file."""
    summary, _, _ = page.partition("\n## Files\n")
    lines = []
    for path, text in _file_notes(page).items():
        purpose = next((line for line in text.split("\n") if line.strip()), "")
        lines.append(f"- {path}: {purpose.removeprefix('- **Purpose:** ')}")
    return (
        f"{summary}\n## Files\n\nOnly what each file is for, because there are many. "
        "Pass a file's path as package_path to get its full notes.\n\n" + "\n".join(lines)
    )


def create_server(
    cfg: Config,
    registry: privacy.RepoRegistry,
    *,
    commit: str | None = None,
    folder: Path | None = None,
    wiki: bool = False,
) -> MCPServer:
    """`folder` is where the agent works; its repo is the default of the tools' `repo`. `wiki` adds
    the tools that read the wiki: agents rarely used them, and each makes every request longer."""
    if not registry.visible():
        raise ValueError(f"profile {registry.profile.name!r} has no repos to serve")
    lib = Library(cfg, registry, commit, folder, wiki)
    # The SDK logs failed calls at INFO, with the message; only log what's really broken.
    server = MCPServer(
        "repoctx", version=version("repoctx"), instructions=instructions(lib), log_level="WARNING"
    )

    def tool(func: Callable[..., str]) -> Callable[..., str]:
        checked = func
        if "repo" in inspect.signature(func).parameters:
            checked = privacy.guard_repo_arg(registry)(func)

        @functools.wraps(func)
        def call(*args: Any, **kwargs: Any) -> str:
            try:
                return checked(*args, **kwargs)
            except privacy.PrivacyError as e:
                raise ToolError(f"{e}. Available: {lib.names()}") from None
            except (
                store.IndexUnavailable,
                walker.WalkError,
                encoder.EmbeddingsNotInstalled,
                query_server.QueryServerError,
            ) as e:
                raise ToolError(str(e)) from None

        server.tool(annotations=_ANNOTATIONS, meta=_META, structured_output=False)(call)
        return call

    def wiki_tool(func: Callable[..., str]) -> Callable[..., str]:
        return tool(func) if wiki else func

    @tool
    def list_repos() -> str:
        """List the repositories you can search, and the commit each was indexed at."""
        lines = [
            f"- {lib.describe(r)}" + (" (current repo)" if r.name == lib.here else "")
            for r in registry.visible()
        ]
        return "\n".join(lines)

    @tool
    def search_code(
        query: Annotated[
            str, Field(description="A question, a description of the behaviour, or names.")
        ],
        repo: Repo = None,
        k: Annotated[int, Field(ge=1, le=20, description="Number of results.")] = 8,
        path_prefix: Annotated[
            str | None, Field(description="Only search paths that start with this: `src/router/`.")
        ] = None,
    ) -> str:
        """Find the code that does something. Use it first when you don't know which file to open:
        for a question about behaviour, an error message, or a feature you need to change.

        Results show a method with its class line, and a class without the bodies of its methods.
        The first three show their code, the others only their place. For the exact source, use
        read_chunk or read the file. It also lists where names from your query are set, so use the
        exact names of settings when you know them.
        """
        repos = [lib.pick(repo)] if repo or lib.default else registry.visible()
        prefix = clean_path(path_prefix) if path_prefix else ""
        if path_prefix and path_prefix.rstrip().endswith(("/", "\\")) and prefix:
            prefix += "/"
        found = hybrid.search_repos(cfg, repos, query, k, lib.encode_query, commit, prefix)
        if not found.hits:
            where = f" in paths that start with {prefix}" if prefix else ""
            return f"Nothing found{where}. Try other words, or a name from the code."
        out = []
        for n, (name, h) in enumerate(found.hits, 1):
            place = f"{h.path}:{h.start_line}-{h.end_line}"
            if len(repos) > 1:
                place = f"[{name}] {place}"
            what = f"{h.symbol} ({h.kind})" if h.symbol else h.kind
            line = f"{n}. {place} | {what} | chunk_id {name}:{h.chunk_id}"
            if n <= FULL_RESULTS:
                text, more = limited(h.text, MAX_CHUNK_LINES)
                rest = f"\n[{more} more lines: use read_chunk]" if more else ""
                line += f"\n{text}{rest}\n"
            out.append(line)
        parts = ["\n".join(out).rstrip()]
        places = []
        for r in repos:
            if not lib.index_path(r).exists():
                continue
            with store.open_index(lib.index_path(r)) as con:
                where = f"[{r.name}] " if len(repos) > 1 else ""
                places += [
                    f"- {where}{p.path}:{p.line} | {p.symbol or 'top level'} | {p.code}"
                    for p in setters.find(con, query, prefix)
                ]
        if places:
            parts.append("Names from your query are set or changed here:\n" + "\n".join(places))
        return "\n\n".join([*parts, NOT_EVERYTHING])

    @tool
    def read_chunk(
        chunk_id: Annotated[
            str | None, Field(description="From search_code or find_symbol, such as `web:42`.")
        ] = None,
        path: Annotated[
            str | None, Field(description="Instead of chunk_id: a file path inside the repo.")
        ] = None,
        start: Annotated[int, Field(ge=1, description="First line, with path.")] = 1,
        end: Annotated[int | None, Field(ge=1, description="Last line, with path.")] = None,
        repo: Repo = None,
    ) -> str:
        """Read the exact source of a search result, or of a range of lines in a file (at most 400
        lines). Use it for repos other than the one you're working in, or to see a whole result.
        """
        if (chunk_id is None) == (path is None):
            raise ToolError("Pass either chunk_id or path.")
        indexed_hash = None
        if chunk_id is not None:
            name, _, number = chunk_id.strip().rpartition(":")
            target = lib.pick(name or repo)
            with store.open_index(lib.index_path(target)) as con:
                row = con.execute(
                    "SELECT f.path, c.start_line, c.end_line, f.sha256 FROM chunks c"
                    " JOIN files f ON f.id = c.file_id WHERE c.id = ?",
                    (number,),
                ).fetchone()
            if row is None:
                raise ToolError(f"There is no chunk {chunk_id}; search again for a current one.")
            path, start, end, indexed_hash = row
        else:
            target = lib.pick(repo)
            path = clean_path(path or "")
        source = walker.Source(target.path, target.languages, commit)
        text = source.read_text(path)
        if text is None:
            name = path.rsplit("/", 1)[-1]
            similar = [p for p in source.paths() if p.rsplit("/", 1)[-1] == name][:5]
            hint = f" Did you mean {', '.join(similar)}?" if similar and name else ""
            raise ToolError(f"{target.name} has no readable file {path}.{hint}")
        note = ""
        if indexed_hash and hashlib.sha256(text.encode()).hexdigest() != indexed_hash:
            note = "\n[This file changed after it was indexed, so these may be the wrong lines.]"
        lines = text.replace("\r\n", "\n").removesuffix("\n").split("\n")
        if start > len(lines):
            raise ToolError(f"{path} has only {len(lines)} lines.")
        last = min(end or len(lines), len(lines))
        if last < start:
            raise ToolError("end must not be before start.")
        shown = min(last, start + MAX_READ_LINES - 1)
        rest = f"\n[Stopped after {MAX_READ_LINES} lines; next: start={shown + 1}]"
        return (
            f"{path}:{start}-{shown} (of {len(lines)} lines){note}\n"
            + "\n".join(lines[start - 1 : shown])
            + (rest if shown < last else "")
        )

    @tool
    def find_symbol(
        name: Annotated[str, Field(description="`match`, or with its class: `Router.match`.")],
        repo: Repo = None,
    ) -> str:
        """Find where a function, method, class, type or variable is defined, by its exact name.
        Faster and cleaner than grep, which also returns every use.
        """
        name = name.strip().removesuffix("()").replace("::", ".")
        repos = [lib.pick(repo)] if repo or lib.default else registry.visible()
        out: list[str] = []
        similar: list[str] = []
        for r in repos:
            if len(repos) > 1 and not lib.index_path(r).exists():
                continue
            with store.open_index(lib.index_path(r)) as con:
                hits = symbols.find_symbol(con, name, MAX_SYMBOLS + 1)
                if not hits:
                    similar += symbols.similar_names(con, name)
                for h in hits:
                    place = f"[{r.name}] {h.path}" if len(repos) > 1 else h.path
                    out.append(
                        f"{place}:{h.line} | {h.qualified} ({h.kind}) | chunk_id"
                        f" {r.name}:{h.chunk_id}\n    {_defining_line(con, h)}"
                    )
        if not out:
            hint = f" Similar names: {', '.join(similar[:10])}." if similar else ""
            owner = name.rpartition(".")[0]
            if owner and not (found := find_symbol(owner, repo)).startswith("No definition"):
                hint = f" But {owner} is:\n{found}\n"
            return f"No definition of {name} found.{hint} search_code also finds other text."
        more = f"\n[Only the first {MAX_SYMBOLS} are shown.]" if len(out) > MAX_SYMBOLS else ""
        return "\n".join(out[:MAX_SYMBOLS]) + more

    @tool
    def find_tests(
        files: Annotated[
            list[str], Field(min_length=1, description="The source files you change: `src/db.py`.")
        ],
        repo: Repo = None,
    ) -> str:
        """Find the tests that cover the source files you change, and the command that runs only
        those. Call it once, when you know which files you'll change.
        """
        target = lib.pick(repo)
        paths = [clean_path(f) for f in files]
        with store.open_index(lib.index_path(target)) as con:
            tests = related_tests.find(con, paths)
            big = related_tests.big_folders(con)
        if not tests:
            return f"No tests found for {', '.join(paths)}. search_code may still find some."
        source = walker.Source(target.path, target.languages, commit)
        run = related_tests.command(
            [t.path for t in tests], paths, source.read_text, target.test_cmd, big
        )
        lines = [
            f"- {t.path}" + (f" (uses {', '.join(t.uses[:5])})" if t.uses else "") for t in tests
        ]
        found = "Tests that cover this, most relevant first:\n" + "\n".join(lines)
        if run is None:
            return found
        return (
            f"{found}\n\nWhen your change is complete, run them from the top folder of the repo:\n"
            f"{run}\nIf that passes, you're done testing. Run it again only after you changed "
            "code; other options or filters show nothing new."
        )

    @wiki_tool
    def repo_overview(repo: Repo = None) -> str:
        """What a repo does, how it's organised, how its main flow runs, and which file to open for
        which kind of change. Call it once, when you start on a repo you don't know.
        """
        text, heading, pages = lib.page(lib.pick(repo), "overview.md").partition("\n## Pages\n")
        packages = re.findall(r"^- \[([^\]]+)\]\(packages/[^)]*\)(.*)$", pages, re.MULTILINE)
        listed = "\n".join(f"- {folder}{size}" for folder, size in packages)
        return f"{text}\n## Packages (for package_summary)\n\n{listed}" if heading else text

    @wiki_tool
    def package_summary(
        package_path: Annotated[
            str, Field(description="A folder such as `src/router`, or a single file in it.")
        ],
        repo: Repo = None,
    ) -> str:
        """Notes on one folder: what it's for, where to start reading, pitfalls, and what each file
        does. Call it before you work in a folder you haven't read. Also takes a single file.
        """
        target = lib.pick(repo)
        lib.page(target, "overview.md")  # a clear error if there are no notes
        folder = lib.wiki(target) / "packages"
        # Only ever open pages that are in this list, so a path can't lead out of the folder.
        pages = {p.relative_to(folder).as_posix(): p for p in sorted(folder.rglob("*.md"))}
        key = clean_path(package_path)
        if key.startswith("packages/") and key.removeprefix("packages/") in pages:
            key = key.removeprefix("packages/").removesuffix(".md")  # a link in the wiki
        page = pages.get("_top.md" if key in TOP_FOLDER else f"{key}.md")
        if page is not None:
            text = page.read_text(encoding="utf-8")
            return text if len(text) <= MAX_PAGE_CHARS else _shortened(text)
        notes = {}
        for p in pages.values():
            notes |= _file_notes(p.read_text(encoding="utf-8"))
        # A file, or a small folder that is described on the page of the folder above it.
        found = [f"### {f}\n\n{t}" for f, t in notes.items() if f == key or f.startswith(f"{key}/")]
        if not found:
            names = ", ".join(p.removesuffix(".md") for p in pages)
            raise ToolError(f"No notes on {key}. Folders with notes: {names}")
        text = "\n\n".join(found)
        return text if len(text) <= MAX_PAGE_CHARS else _shortened(f"# {key}\n\n## Files\n{text}")

    @wiki_tool
    def conventions(repo: Repo = None) -> str:
        """How code is written in a repo: patterns, error handling, naming, tests, commands. Call it
        before you write new code or tests there. Each rule names a file that shows it.
        """
        return lib.page(lib.pick(repo), "conventions.md")

    @wiki_tool
    def internal_api(
        repo: Repo = None,
        filter: Annotated[
            str | None, Field(description="Only entries that contain this text: a name or a path.")
        ] = None,
    ) -> str:
        """The helpers and types that a repo uses most, each with its purpose, signature and an
        example. Call it before you write a helper, to check whether there already is one.
        """
        page = lib.page(lib.pick(repo), "api.md")
        _, *entries = re.split(r"^(?=## )", page, flags=re.MULTILINE)
        if not entries:
            return "No symbol is used by enough other files to be listed. Use find_symbol."
        if not filter or not filter.strip():
            return page
        wanted = filter.strip().lower()
        found = [e.strip() for e in entries if wanted in e.lower()]
        if found:
            return "\n\n".join(found)
        names = ", ".join(dict.fromkeys(e.split("\n", 1)[0].removeprefix("## ") for e in entries))
        return f"No entry contains {filter!r}. Entries: {names}. find_symbol searches all code."

    return server

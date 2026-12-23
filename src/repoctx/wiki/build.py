"""Writes a wiki in three rounds of prompts; each round uses the answers of the one before.

1. every source file, conventions in groups of representative files, purposes of the API symbols
2. every package, and the conventions guide
3. the overview and the AGENTS.md draft

Where the answers come from is up to `generate`: the model on Modal, Claude, saved answers, or the
planner, which only counts. Answers are checked before the next round sees them, so a name the
model made up isn't passed on as a fact.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from repoctx.config import WikiConfig
from repoctx.wiki import prompts, select
from repoctx.wiki.prompts import Prompt
from repoctx.wiki.source import Count, File, View
from repoctx.wiki.validate import MARK, Checker, Result, bullets

Generate = Callable[[list[Prompt]], dict[str, str]]  # answers by prompt ID

MARGIN_TOKENS = 700  # rules, instructions and chat template around the content of a prompt
CONVENTION_FILE_TOKENS = 3500
CONVENTION_GROUP_TOKENS = 16_000
API_GROUP = 8
API_CODE_LINES = 30
README_TOKENS = 3000
BUILD_FILE_TOKENS = 2500


@dataclass
class Wiki:
    view: View
    files: dict[str, str] = field(default_factory=dict)
    packages: dict[str, tuple[str, list[str]]] = field(default_factory=dict)  # summary, its files
    api: list[tuple[select.ApiSymbol, str]] = field(default_factory=list)
    conventions: str = ""
    overview: str = ""
    agents: str = ""
    results: dict[str, Result] = field(default_factory=dict)  # by document


class Answers:
    """Saved answers, by everything that determines them. So an interrupted build continues where
    it stopped, and files that are the same in two versions of a repo are summarised once."""

    def __init__(self, path: Path, cfg: WikiConfig):
        self.path = path
        self.model = [cfg.model_id, cfg.revision, cfg.temperature]
        if cfg.writer == "claude":
            self.model = [cfg.claude_model, cfg.claude_effort]
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._open() as con:
            con.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, text TEXT)")
        con.close()

    def _open(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def _key(self, p: Prompt) -> str:
        what = json.dumps([*self.model, p.system, p.user, p.max_tokens])
        return hashlib.sha256(what.encode()).hexdigest()

    def get(self, wanted: list[Prompt]) -> dict[str, str]:
        with self._open() as con:
            saved = dict(con.execute("SELECT key, text FROM answers"))
        con.close()
        return {p.id: saved[key] for p in wanted if (key := self._key(p)) in saved}

    def put(self, answered: list[tuple[Prompt, str]]) -> None:
        with self._open() as con:
            con.executemany(
                "INSERT OR REPLACE INTO answers VALUES (?, ?)",
                [(self._key(p), text) for p, text in answered],
            )
        con.close()


def clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fenced = re.fullmatch(r"```\w*\n(.*?)\n```", text, flags=re.DOTALL)
    return fenced.group(1).strip() if fenced else text


def cut(text: str, count: Count, limit: int) -> str:
    """As many whole lines from the start as fit."""
    return text if count(text) <= limit else split(text, count, limit)[0]


def split(text: str, count: Count, limit: int) -> list[str]:
    """The text in parts of whole lines that fit."""
    if count(text) <= limit:
        return [text]
    parts: list[str] = []
    current: list[str] = []
    used = 0
    for line in text.splitlines():
        size = count(line) + 1
        if size > limit:  # a single huge line, probably data
            line = line[:limit]
            size = count(line) + 1
        if current and used + size > limit:
            parts.append("\n".join(current))
            current, used = [], 0
        current.append(line)
        used += size
    return [*parts, "\n".join(current)]


class Builder:
    def __init__(self, view: View, cfg: WikiConfig, count: Count):
        self.view = view
        self.cfg = cfg
        self.count = count
        self.checker = Checker(view)
        self.sources = [f for f in view.files.values() if not f.aside and f.text.strip()]
        self.packages = select.packages([f.path for f in self.sources])

    def _room(self, max_tokens: int) -> int:
        return self.cfg.max_model_len - max_tokens - MARGIN_TOKENS

    def build(self, generate: Generate) -> Wiki:
        wiki = Wiki(self.view)
        file_prompts = {f.path: self._file(f) for f in self.sources}
        convention_prompts = self._find_conventions()
        symbols = select.api_symbols(self.view)
        round1 = [p for parts in file_prompts.values() for p in parts]
        answers = generate(round1 + convention_prompts + self._api(symbols))

        for path, parts in file_prompts.items():
            text = "\n".join(clean(answers[p.id]) for p in parts)
            wiki.files[path], wiki.results[path] = self.checker.mark(text, path)
        purposes = "\n".join(clean(a) for i, a in answers.items() if i.startswith("api:"))
        by_number = dict(re.findall(r"^\s*(\d+)[.)]\s+(.+)$", purposes, re.MULTILINE))
        api = "\n".join(by_number.get(str(n), "") for n in range(1, len(symbols) + 1))
        marked, wiki.results["api"] = self.checker.mark(api)
        wiki.api = list(zip(symbols, marked.split("\n"), strict=False))
        claims: list[str] = []
        for p in convention_prompts:
            claims += self.checker.supported(clean(answers[p.id]))[0]

        round2 = [self._package(d, paths, wiki) for d, paths in self.packages.items()]
        if claims:
            first = self.sources[0].path if self.sources else next(iter(self.view.files))
            room = self._room(1600)
            text = cut("\n".join(claims), self.count, room)
            round2.append(prompts.merge_conventions(text, first))
        answers = generate(round2) if round2 else {}
        for folder, paths in self.packages.items():
            text, result = self.checker.mark(clean(answers[f"package:{folder}"]), folder=folder)
            wiki.packages[folder] = (text, paths)
            wiki.results[f"package:{folder}"] = result
        if claims:
            wiki.conventions, wiki.results["conventions"] = self._cited(
                clean(answers["conventions"])
            )

        if wiki.packages:
            answers = generate([self._overview(wiki, symbols), self._agents(wiki)])
            wiki.overview, wiki.results["overview"] = self.checker.mark(clean(answers["overview"]))
            wiki.agents, wiki.results["agents"] = self.checker.mark(clean(answers["agents"]))
        return wiki

    def _file(self, f: File) -> list[Prompt]:
        size = self.cfg.max_tokens_per_summary
        parts = split(f.text, self.count, self._room(size))
        if len(parts) == 1:
            return [prompts.file_summary(f.path, parts[0], "", size)]
        return [
            prompts.file_summary(f.path, text, f" (part {i} of {len(parts)})", size)
            for i, text in enumerate(parts, 1)
        ]

    def _find_conventions(self) -> list[Prompt]:
        limit = min(CONVENTION_GROUP_TOKENS, self._room(900))
        groups: list[tuple[str, str, int]] = []  # text, first path, tokens
        for f in select.representative(self.view):
            numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(f.lines, 1))
            shown = cut(numbered, self.count, min(CONVENTION_FILE_TOKENS, limit - 100))
            text = f"File `{f.path}`:\n{shown}\n\n"
            size = self.count(text)
            if groups and groups[-1][2] + size <= limit:
                before, first, used = groups[-1]
                groups[-1] = (before + text, first, used + size)
            else:
                groups.append((text, f.path, size))
        return [
            prompts.find_conventions(i, text.strip(), first)
            for i, (text, first, _) in enumerate(groups, 1)
        ]

    def _api(self, symbols: list[select.ApiSymbol]) -> list[Prompt]:
        out = []
        for start in range(0, len(symbols), API_GROUP):
            shown = []
            for n, s in enumerate(symbols[start : start + API_GROUP], start + 1):
                d = s.definition
                lines = self.view.files[d.path].lines[max(d.line - 4, 0) : d.line + API_CODE_LINES]
                code = cut("\n".join(lines), self.count, 700)
                shown.append(
                    f"{n}. `{d.name}` ({d.kind} in `{d.path}`)\n{code}\nUsed as: {s.usage_line}\n"
                )
            text = "\n".join(shown)
            out.append(prompts.api_purposes(start // API_GROUP + 1, text, 60 * len(shown)))
        return out

    def _fit(self, versions: list[str], limit: int) -> str:
        """The first version that fits, or as much as possible of the last."""
        return next((v for v in versions if self.count(v) <= limit), None) or cut(
            versions[-1], self.count, limit
        )

    def _package(self, folder: str, paths: list[str], wiki: Wiki) -> Prompt:
        offered: dict[str, list[str]] = {p: [] for p in paths}
        for d in select.top_level(self.view, paths):
            offered[d.path].append(select.signature(d, self.view.files[d.path])[:160])

        def show(max_bullets: int, max_signatures: int) -> str:
            out = []
            for p in paths:
                summary = "\n".join(wiki.files[p].splitlines()[:max_bullets])
                signatures = "".join(f"\n  {s}" for s in offered[p][:max_signatures])
                out.append(f"File `{p}`:\n{summary}{signatures}\n")
            return "\n".join(out)

        versions = [show(20, 12), show(20, 4), show(2, 4), show(2, 0), show(1, 0)]
        return prompts.package_summary(folder, self._fit(versions, self._room(600)))

    def _build_files(self, each: int, limit: int) -> str:
        shown = [
            f"File `{p}`:\n{cut(text, self.count, each)}\n"
            for p, text in self.view.build_files.items()
        ]
        return cut("\n".join(shown), self.count, limit)

    def _overview(self, wiki: Wiki, symbols: list[select.ApiSymbol]) -> Prompt:
        room = self._room(1100)
        fixed = "\n\n".join(
            [
                "README:\n" + cut(self.view.readme, self.count, min(README_TOKENS, room // 4)),
                self._build_files(800, min(3000, room // 4)),
                "Most used symbols:\n"
                + "\n".join(f"- `{s.definition.path}`: {s.signature[:160]}" for s in symbols[:20]),
            ]
        )
        packages = [
            "\n\n".join(
                (f"Folder `{folder}`" if folder else "The top folder")
                + f" ({len(paths)} files):\n"
                + "\n".join(text[:n])
                for folder, (whole, paths) in wiki.packages.items()
                for text in [whole.splitlines()]
            )
            for n in (100, 8, 1)
        ]
        shown = self._fit(packages, room - self.count(fixed))
        return prompts.overview(self.view.name, f"{fixed}\n\n{shown}")

    def _agents(self, wiki: Wiki) -> Prompt:
        room = self._room(900)
        conventions = "Conventions:\n" + cut(wiki.conventions, self.count, room // 3)
        files = self._build_files(BUILD_FILE_TOKENS, room - self.count(conventions) - 50)
        return prompts.agents_draft(self.view.name, f"{files}\n\n{conventions}")

    def _cited(self, text: str) -> tuple[str, Result]:
        """Marks unknown names, and claims that have no valid citation."""
        marked, result = self.checker.mark(text)
        out = []
        for line in marked.splitlines():
            if bullets(line):
                result.claims += 1
                if not self.checker.citations(line)[0]:
                    result.uncited += 1
                    line += f" ({MARK}: no valid source)"
            out.append(line)
        return "\n".join(out), result

"""Turns a finished wiki into Markdown files, next to the repo's index."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

from repoctx import privacy
from repoctx.config import RepoConfig
from repoctx.wiki.build import Wiki
from repoctx.wiki.validate import MARK, Result


def wiki_dir(
    repo: RepoConfig,
    data_dir: Path,
    commit: str | None = None,
    only: str | None = None,
    writer: str | None = None,
) -> Path:
    """`writer` is for a version by another writer than usual, to compare the two."""
    name = "wiki" + (f"-{commit[:12]}" if commit else "")
    if only:
        name += "-only-" + only.strip("/").replace("/", "-")
    if writer:
        name += f"-by-{writer}"
    return privacy.repo_data_dir(repo, data_dir) / name


def _package_file(folder: str) -> str:
    return f"packages/{folder or '_top'}.md"


def documents(wiki: Wiki, model: str) -> dict[str, tuple[str, Result]]:
    """File name -> (Markdown, how much of it was found in the code)."""
    note = (
        f"> Written by `{model}` from commit `{wiki.view.commit[:12]}` of {wiki.view.name}. Names "
        f"and paths were checked against the code; {MARK} marks what wasn't found there.\n"
    )
    out: dict[str, tuple[str, Result]] = {}
    links = "\n".join(
        f"- [{folder or '(top folder)'}]({_package_file(folder)}) ({len(paths)} files)"
        for folder, (_, paths) in wiki.packages.items()
    )
    out["overview.md"] = (
        f"# {wiki.view.name}\n\n{note}\n{wiki.overview}\n\n## Pages\n\n"
        f"- [Conventions](conventions.md)\n- [Internal API](api.md)\n{links}\n",
        wiki.results.get("overview", Result()),
    )
    out["conventions.md"] = (
        f"# Conventions\n\n{note}\n{wiki.conventions}\n",
        wiki.results.get("conventions", Result()),
    )
    api = [f"# Internal API\n\n{note}\nThe symbols that most other files use.\n"]
    for s, purpose in wiki.api:
        d = s.definition
        files = f"{s.files} other file{'s' if s.files != 1 else ''}"
        api.append(
            f"## {d.name}\n\n{purpose}\n\n"
            f"- `{s.signature}`\n"
            f"- {d.kind} in `{d.path}:{d.line}`, used in {files}\n"
            f"- example: `{s.usage_line}` (`{s.usage}`)\n"
        )
    out["api.md"] = ("\n".join(api), wiki.results.get("api", Result()))
    for folder, (summary, paths) in wiki.packages.items():
        result = Result()
        result += wiki.results[f"package:{folder}"]
        parts = [f"# {folder or '(top folder)'}\n\n{note}\n{summary}\n\n## Files\n"]
        for p in paths:
            result += wiki.results[p]
            parts.append(f"### {p}\n\n{wiki.files[p]}\n")
        out[_package_file(folder)] = ("\n".join(parts), result)
    out["AGENTS.draft.md"] = (
        f"# AGENTS.md draft for {wiki.view.name}\n\n{note}>\n> A draft: read and correct it before"
        f" copying it into the repo.\n\n{wiki.agents}\n\n## More\n\nThe wiki has an overview, the"
        " conventions, the internal API and a page per package.\n",
        wiki.results.get("agents", Result()),
    )
    return out


def total(docs: dict[str, tuple[str, Result]]) -> Result:
    out = Result()
    for _, result in docs.values():
        out += result
    return out


def write(folder: Path, docs: dict[str, tuple[str, Result]], info: dict[str, Any]) -> None:
    """Replaces the whole folder, so no page of an earlier version is left behind."""
    new = folder.with_name(folder.name + ".new")
    shutil.rmtree(new, ignore_errors=True)
    for name, (text, _) in docs.items():
        path = new / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    checks = {
        "total": round(total(docs).ratio, 4),
        "documents": {
            name: {"verified": round(r.ratio, 4), **asdict(r)} for name, (_, r) in docs.items()
        },
    }
    for name, data in (("validation.json", checks), ("info.json", info)):
        text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        (new / name).write_text(text, encoding="utf-8", newline="\n")
    if folder.exists():
        shutil.rmtree(folder)
    new.rename(folder)

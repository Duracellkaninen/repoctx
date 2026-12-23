"""Checks what the model wrote against the code: every name and path in backticks, every citation.

A name counts as found if a file uses all its parts (`Router.match` needs one file with both
`Router` and `match`), or if the exact text occurs in the repo, which covers settings, commands and
quoted strings. That proves the name is real, not that the sentence around it is right.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase

from repoctx.wiki.source import View

MARK = "⚠️unverified"
_SPAN = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")
_WORD = re.compile(r"[A-Za-z_$][\w$]*")
_RUN = re.compile(r"^(?:task|make|just|npm run|pnpm|yarn|bun run|tox -e|nox -s) ([\w:.-]+)$")
_CITATION = re.compile(r"^(?P<path>[^\s:]+):L?(?P<line>\d+)(?:-L?(?P<end>\d+))?$")
# Part of the languages, so no evidence of anything.
_KEYWORDS = frozenset(
    re.findall(
        r"\w+",
        """any as async await bool boolean break case catch class const continue def default del
        defer dict do elif else enum error except export extends false False finally float for from
        func function go if implements import in int interface is lambda let list map new nil None
        not null number object or and pass raise return self set str string struct super switch
        this throw true True try tuple type undefined var void while with yield""",
    )
)


@dataclass
class Result:
    checked: int = 0
    in_code: int = 0  # names used in the code, and existing paths
    in_text: int = 0  # only found as literal text
    unverified: list[str] = field(default_factory=list)
    claims: int = 0  # only for documents whose claims need a citation
    uncited: int = 0

    @property
    def ratio(self) -> float:
        return (self.in_code + self.in_text) / self.checked if self.checked else 1.0

    def __iadd__(self, other: Result) -> Result:
        self.checked += other.checked
        self.in_code += other.in_code
        self.in_text += other.in_text
        self.unverified += other.unverified
        self.claims += other.claims
        self.uncited += other.uncited
        return self


class Checker:
    def __init__(self, view: View):
        self.view = view
        self.everything = "\n".join(
            [*(f.text for f in view.files.values()), view.readme, *view.build_files.values()]
        )

    def _path(self, span: str) -> bool | None:
        """Whether a path exists, or None if the text isn't one."""
        cited = _CITATION.match(span)
        path = (cited["path"] if cited else span).strip("/").removeprefix("./")
        if path not in self.view.paths:
            return False if cited and re.search(r"[./]", path) else None
        f = self.view.files.get(path)
        if not cited or not f:
            return True
        first, last = int(cited["line"]), int(cited["end"] or cited["line"])
        return 1 <= first <= last <= len(f.lines) and any(
            line.strip() for line in f.lines[first - 1 : last]
        )

    def _together(self, words: Iterable[str], scope: str | None) -> bool:
        """Whether one file uses all these names."""
        files: set[str] | None = {scope} if scope else None
        for w in words:
            used = self.view.where.get(w, set())
            files = used if files is None else files & used
            if not files:
                return False
        return True

    def _target(self, name: str) -> bool:
        """Whether a build file defines this task, script or target."""
        key = re.compile(rf"^\s*[\"']?{re.escape(name)}[\"']?\s*:", re.MULTILINE)
        return any(key.search(text) for text in self.view.build_files.values())

    def find(self, span: str, scope: str | None = None, folder: str | None = None) -> str | None:
        """How a backticked text was found: "code", "text", "" (not checkable) or None (not found).

        `scope` is the file it was written about; names have to occur in that file. `folder` is the
        folder it was written about; files in it may be named without their path.
        """
        if folder and f"{folder}/{span}" in self.view.paths:
            return "code"
        exists = self._path(span)
        if exists is not None:
            return "code" if exists else None
        words = [w for w in _WORD.findall(span) if w not in _KEYWORDS]
        if not words:
            return ""
        pattern = re.sub(r"…|\.\.\.", "*", span)  # `With…` stands for WithDir, WithOutput, ...
        if "*" in pattern and any(
            fnmatchcase(p, pattern) for p in (*self.view.paths, *self.view.where)
        ):
            return "code"
        if "/" not in span and self._together(words, scope):
            return "code"
        run = _RUN.match(span)
        if run and not scope and self._target(run[1]):
            return "text"
        text = self.view.files[scope].text if scope else self.everything
        return "text" if span in text or span.removesuffix("()") in text else None

    def mark(
        self, text: str, scope: str | None = None, folder: str | None = None
    ) -> tuple[str, Result]:
        """The text with a mark after everything that wasn't found."""
        result = Result()

        def check(m: re.Match[str]) -> str:
            found = self.find(m.group(1).strip(), scope, folder)
            if found == "":
                return m.group()
            result.checked += 1
            if found is None:
                result.unverified.append(m.group(1))
                return f"{m.group()} {MARK}"
            if found == "code":
                result.in_code += 1
            else:
                result.in_text += 1
            return m.group()

        return _SPAN.sub(check, text), result

    def citations(self, claim: str) -> tuple[list[str], list[str]]:
        """(valid, invalid) `path:line` citations in a claim."""
        cited = [s.strip() for s in _SPAN.findall(claim) if _CITATION.match(s.strip())]
        valid = [c for c in cited if self._path(c)]
        return valid, [c for c in cited if c not in valid]

    def supported(self, text: str) -> tuple[list[str], int]:
        """The bullets with at least one valid citation, and how many had none."""
        kept, dropped = [], 0
        for claim in bullets(text):
            valid, invalid = self.citations(claim)
            for c in invalid:
                claim = claim.replace(f"`{c}`", "")
            if valid:
                kept.append(claim)
            else:
                dropped += 1
        return kept, dropped


def bullets(text: str) -> list[str]:
    """The bullets of a Markdown list, each as one line. Other text is left out."""
    out: list[str] = []
    for line in text.splitlines():
        if re.match(r"\s*[-*] ", line):
            out.append("- " + line.strip()[2:].strip())
        elif out and line.startswith(" ") and line.strip():
            out[-1] += " " + line.strip()
        elif line.strip():
            out.append("")  # a heading or paragraph ends the bullet
    return [b for b in out if b]

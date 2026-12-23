"""Rewords the questions without exact names, for a second look at search.

Nearly every question names the setting, command or function it is about, which makes word search
easy. People often just describe what they want. A separate Claude rewords each question that way.
It sees only the question: no code, no key files and no search results.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from repoctx.config import EvalConfig
from repoctx.evals.judge import JudgeError, ask

WORDINGS_PATH = Path("eval/tasks/_reworded.yaml")  # "_": not read as a task file
WORDINGS = 3
ATTEMPTS = 3

SYSTEM = f"""\
You reword questions about a software project. You get one question. Write it the way a user of \
the software would put it to a coding assistant: someone who knows what the software does and what \
they want or see happening, but doesn't know, or doesn't bother to look up, what things are called \
in the code or the settings.

- Keep the meaning and every part of the question, so that the same answer is still right.
- Don't use exact names from code or configuration: settings and their values, commands, flags, \
environment variables, functions, classes, files, plugins or middleware. Say what the thing does \
instead. For example, "when I change my last commit instead of adding a new one", not \
`git commit --amend`.
- Names that people use in normal speech are fine: the project, companies, products and public \
standards, such as Spotify, Docker, HTTP or a 404.
- Don't add anything the question doesn't say, such as a guess at how the code works or what \
something is called.
- Plain sentences, no backticks and no code.

Give {WORDINGS} versions that differ in word choice and sentence structure, as if different people \
had written them without seeing each other's."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "versions": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": WORDINGS,
            "maxItems": WORDINGS,
        }
    },
    "required": ["versions"],
    "additionalProperties": False,
}

# snake_case, camelCase, --flag, call(), key: value in code style, and anything in backticks
_CODE_RE = re.compile(r"`|\w_\w|\b[a-z]+[A-Z]|(?<!\w)--?[a-z]|\w\(\)|\w\.\w+\(")
_NAME_RE = re.compile(r"`([^`]+)`")


def leaks(question: str, wording: str) -> list[str]:
    """Code-style text in the wording, and compound names it copied from the question."""
    found = [m.group() for m in _CODE_RE.finditer(wording)]
    names = {
        w for code in _NAME_RE.findall(question) for w in re.findall(r"[A-Za-z][\w.-]*\w", code)
    }
    compound = {n for n in names if re.search(r"[_.-]|[a-z][A-Z]", n)}
    return found + sorted(n for n in compound if n.lower() in wording.lower())


def reword(ec: EvalConfig, task_id: str, question: str) -> tuple[list[str], float]:
    """The wordings, and the API-equivalent cost of getting them."""
    cost = 0.0
    bad: list[str] = []
    for _ in range(ATTEMPTS):
        result = ask(ec, SYSTEM, SCHEMA, question, task_id)
        cost += result.get("total_cost_usd") or 0.0
        versions = (result.get("structured_output") or {}).get("versions") or []
        versions = [" ".join(v.split()) for v in versions]
        bad = [leak for v in versions for leak in leaks(question, v)]
        if len(set(versions)) == WORDINGS and not bad:
            return versions, cost
    raise JudgeError(f"no usable wordings of {task_id} in {ATTEMPTS} attempts (names: {bad})")


def load_wordings(path: Path = WORDINGS_PATH) -> dict[str, list[str]]:
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}


def save_wordings(wordings: dict[str, list[str]], path: Path = WORDINGS_PATH) -> None:
    header = (
        "# The questions in other words, without exact names (`repoctx eval reword`).\n"
        "# Written by a separate Claude that saw only the question. Used by\n"
        "# `repoctx eval retrieval --reworded`, never by `eval run`.\n"
    )
    text = yaml.safe_dump(wordings, sort_keys=True, allow_unicode=True, width=96)
    path.write_text(header + text, encoding="utf-8", newline="\n")

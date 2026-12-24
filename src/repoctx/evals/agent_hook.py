"""Claude Code hook for eval runs: counts the agent's rounds, tells it how many are left, keeps it
to the limit, and can refuse searches.

A round is one message from Claude, however many tools it uses in it, the same as `--max-turns`
counts. Claude Code starts this file on its own for every tool call, so it only uses the standard
library: python agent_hook.py --limit 40 --state rounds.txt [--countdown] [--no-search]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

SEARCH_TOOLS = ("Grep", "Glob")
_SEARCH_COMMANDS = (
    "grep|egrep|fgrep|zgrep|rgrep|pcregrep|rg|ag|ack|ugrep|find|fd|fdfind|findstr|locate|"
    "select-string|sls"
)
# A search command where a command can start: at the beginning, after ; & | ( ` or a line break,
# after words like `xargs` that run another command, and with a path or .exe.
_SEARCH = re.compile(
    r"(?:^|[;&|(`\n{]|\s-c\s+[\"']|\b(?:xargs|time|env|sudo|exec|command|nohup|then|do|else|busybox)\s"
    r"(?:\s*-\S+(?:\s+\d+)?)*)"
    r"\s*(?:\w+=\S*\s+)*[\"'\\]?(?:[\w.:~/\\-]*[/\\])?"
    rf"(?:{_SEARCH_COMMANDS})(?:\.exe)?[\"']?(?=\s|$|[;&|)<>])",
    re.IGNORECASE,
)
# Git's own searches: `git grep`, and `git log` or `git diff` for a text in the changes.
_GIT_SEARCH = re.compile(r"\bgit\b[^;&|\n]*?\s(?:grep\b|--grep\b|-[SG](?=[\s\"'\w]))")
# sed and awk that print the lines matching a pattern: grep by another name.
_PATTERN_PRINT = re.compile(
    r"\bg?awk\b(?:[^'\"|;&]|\"[^\"]*\")*(?:'[^']*(?:/[^/'\n]+/|~)[^']*'|\"[^\"]*/[^/\"\n]+/[^\"]*\")"
    r"|\bsed\s+(?:-\w+\s+)*-\w*n\w*\s+(?:'[^']*/[^/'\n]+/[^']*p\b[^']*'|\"[^\"]*/[^/\"\n]+/[^\"]*p\b[^\"]*\")"
)
_SCRIPT = re.compile(r"\b(?:python3?|node|perl|ruby|bun|deno)\b[^;&|\n]*?\s(?:-\w*[ce]\b|-?\s*<<)")
_SCRIPT_SEARCH = re.compile(r"os\.walk|r?glob\(|re\.(?:search|findall|finditer|match)|readdir")
_HEREDOC = re.compile(r"<<-?\s*[\"']?(\w+)[\"']?[^\n]*\n.*?\n\s*\1\b", re.DOTALL)
_QUOTED = re.compile(r"""(-c\s+)?("(?:[^"\\]|\\.)*"|'[^']*')""", re.DOTALL)


def _without_text(command: str) -> str:
    """The command without quoted text and heredocs, where a word like `find` runs nothing."""

    def keep(m: re.Match[str]) -> str:
        text = m.group(2)
        runs = m.group(1) or (text[0] == '"' and ("$(" in text or "`" in text))
        return m.group(0) if runs or re.fullmatch(r"[\w.:/\\-]+", text[1:-1]) else "''"

    return _QUOTED.sub(keep, _HEREDOC.sub("", command))


NO_SEARCH = (
    "Searching with grep, find and the like is switched off here, also in a pipe. Find code with "
    "the repoctx tools, open files with Read, and shorten long output with head or tail."
)


def is_search(command: str) -> bool:
    """Whether a shell command searches in files or in the output of another command."""
    if _SEARCH.search(_without_text(command)) or _GIT_SEARCH.search(command):
        return True
    if _PATTERN_PRINT.search(command):
        return True
    return bool(_SCRIPT.search(command) and _SCRIPT_SEARCH.search(command))


def countdown(used: int, limit: int) -> str:
    left = limit - used
    text = f"Step {used} of {limit} done, {left} left."
    if left <= 0:
        return f"Step {used} of {limit} done. Time is up."
    if left <= 3:
        return f"{text} Finish now: your code is tested as it is when the steps run out."
    if left <= 10:
        return f"{text} Make sure a working fix is in place before they run out."
    return text


def load_state(state: Path) -> dict[str, int]:
    """The rounds so far, and how often a search was refused. The file has one word per event,
    because hooks of tools that are used at the same time also run at the same time."""
    words = state.read_text(encoding="utf-8").split() if state.exists() else []
    return {"rounds": words.count("round"), "refused": words.count("refused")}


def _note(state: Path, word: str) -> None:
    with state.open("a", encoding="utf-8") as f:
        f.write(word + "\n")


def respond(
    event: dict[str, Any], state: Path, limit: int, *, count: bool, no_search: bool
) -> dict[str, Any]:
    """The hook's answer to one event."""
    name = event.get("hook_event_name")
    if name == "PostToolBatch":
        _note(state, "round")
        rounds = load_state(state)["rounds"]
        text = countdown(rounds, limit)
        # `--max-turns` stops the agent at the limit. But it counts from zero again when the agent
        # goes on after a command in the background, so then it is stopped here.
        if rounds > limit:
            return {"continue": False, "stopReason": text}
        return {"hookSpecificOutput": {"hookEventName": name, "additionalContext": text}}
    if name != "PreToolUse":
        return {}
    command = str((event.get("tool_input") or {}).get("command") or "")
    if count and load_state(state)["rounds"] >= limit:
        reason = f"All {limit} steps are used."
    elif no_search and (event.get("tool_name") in SEARCH_TOOLS or is_search(command)):
        reason = NO_SEARCH
        _note(state, "refused")
    else:
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": name,
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--countdown", action="store_true")
    ap.add_argument("--no-search", action="store_true")
    args = ap.parse_args()
    event = json.loads(sys.stdin.buffer.read().decode("utf-8", "replace"))
    answer = respond(event, args.state, args.limit, count=args.countdown, no_search=args.no_search)
    json.dump(answer, sys.stdout)


if __name__ == "__main__":
    main()

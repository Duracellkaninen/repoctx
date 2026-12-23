"""Asks a fresh Claude session one question: no tools, no settings, an empty folder.

It runs through the `claude` command, so it counts towards the user's Claude plan. Whatever is in
the prompt goes to Anthropic; code from a private repo must never get here.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from typing import Any

from repoctx.config import EvalConfig

TIMEOUT_S = 300
# One question per session, so a cached prompt is never read again, and saving it costs double.
_NO_CACHE = {"DISABLE_PROMPT_CACHING": "1"}


class ClaudeError(RuntimeError):
    """Claude couldn't run (usage limit, sign-in, network) or gave no usable answer."""


def argv(
    ec: EvalConfig, model: str, effort: str, system: str, schema: dict[str, Any] | None = None
) -> list[str]:
    return [
        *ec.claude_cmd,
        "-p",
        "--output-format",
        "json",
        "--model",
        model,
        "--effort",
        effort,
        "--system-prompt",
        system,
        *(["--json-schema", json.dumps(schema)] if schema else []),
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "project,local",
        "--no-session-persistence",
    ]


def ask(ec: EvalConfig, args: list[str], prompt: str, what: str) -> dict[str, Any]:
    """Runs `argv(...)` with the prompt and returns Claude Code's parsed result."""
    with tempfile.TemporaryDirectory(prefix="repoctx-claude-", ignore_cleanup_errors=True) as cwd:
        try:
            proc = subprocess.run(
                args,
                cwd=cwd,
                env={**ec.env(), **_NO_CACHE},
                input=prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            raise ClaudeError(f"no answer on {what} within {TIMEOUT_S}s") from None
    try:
        result = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise ClaudeError(f"no result: {(proc.stderr or proc.stdout).strip()[-300:]}") from None
    if result.get("is_error"):
        raise ClaudeError(str(result.get("result") or result.get("subtype"))[:300])
    return result

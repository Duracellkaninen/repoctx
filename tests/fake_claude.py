"""Stands in for `claude` in runner tests. Behaviour depends on the prompt and FAKE_CLAUDE_MODE.

- prompt contains BUG: fixes calc.py (unless mode is "noop")
- prompt contains QUESTION: answers mentioning calc.py and `add`
- prompt contains FEATURE: adds a function that uses helpers.clamp
- mode "sleep": hangs (to test the timeout)
- mode "limit": the plan's usage limit is reached
- mode "crash": exits without a result
- mode "max_turns": the agent runs out of turns
- mode "mcp_failed": the MCP servers don't start
Writes its argv, cwd and MCP servers to FAKE_CLAUDE_LOG if set.
"""

import json
import os
import pathlib
import sys
import time

argv = sys.argv[1:]
if "--version" in argv:
    print("9.9.9 (Fake Code)")
    sys.exit(0)

if "FAKE_REWORD" in os.environ:  # rewords a question: one JSON list of versions per call
    log_file = pathlib.Path(os.environ["FAKE_JUDGE_LOG"])
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"argv": argv, "prompt": sys.stdin.read()}) + "\n")
    calls = len(log_file.read_text(encoding="utf-8").splitlines())
    answers = json.loads(os.environ["FAKE_REWORD"])
    versions = answers[min(calls, len(answers)) - 1]
    out = {"is_error": False, "structured_output": {"versions": versions}, "total_cost_usd": 0.01}
    print(json.dumps(out))
    sys.exit(0)

if "--json-schema" in argv:  # the judge: scores come from FAKE_JUDGE, one per call
    asked = sys.stdin.read()
    log_file = pathlib.Path(os.environ["FAKE_JUDGE_LOG"])
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"argv": argv, "prompt": asked}) + "\n")
    calls = len(log_file.read_text(encoding="utf-8").splitlines())
    scores = os.environ["FAKE_JUDGE"].split(",")
    text = scores[(calls - 1) % len(scores)]
    if text == "limit":
        print(json.dumps({"is_error": True, "result": "You've hit your session limit"}))
        sys.exit(1)
    verdict = {
        "facts": [{"why": "w", "met": float(text) == 1}],
        "important_error": "",
        "reference_doubt": False,
        "score": float(text),
    }
    print(json.dumps({"is_error": False, "structured_output": verdict, "total_cost_usd": 0.01}))
    sys.exit(0)

prompt = argv[argv.index("-p") + 1]
mode = os.environ.get("FAKE_CLAUDE_MODE", "auto")
mcp = json.loads(pathlib.Path(argv[argv.index("--mcp-config") + 1]).read_text(encoding="utf-8"))
servers = mcp["mcpServers"]
if log := os.environ.get("FAKE_CLAUDE_LOG"):
    record = {"argv": argv, "cwd": os.getcwd(), "servers": servers}
    if "--settings" in argv:
        settings = pathlib.Path(argv[argv.index("--settings") + 1])
        record["settings"] = json.loads(settings.read_text(encoding="utf-8"))
    pathlib.Path(log).write_text(json.dumps(record), encoding="utf-8")
if mode == "sleep":
    time.sleep(60)

if mode == "crash":
    sys.exit(1)
if mode == "limit":
    info = {"status": "rejected", "resetsAt": 1893456000}
    print(json.dumps({"type": "rate_limit_event", "rate_limit_info": info}))
    text = "You've hit your session limit"
    print(json.dumps({"type": "result", "subtype": "success", "is_error": True, "result": text}))
    sys.exit(1)
if mode == "max_turns":
    print(json.dumps({"type": "result", "subtype": "error_max_turns", "is_error": True}))
    sys.exit(1)

answer = "Nothing to do."
calc = pathlib.Path("calc.py")
if "BUG" in prompt and mode != "noop":
    calc.write_text(calc.read_text(encoding="utf-8").replace("a - b", "a + b"), encoding="utf-8")
    answer = "Fixed the subtraction."
elif "QUESTION" in prompt:
    answer = "It is the `add` function in .\\calc.py."
elif "FEATURE" in prompt:
    extra = "\n\ndef bounded(x):\n    from helpers import clamp\n\n    return clamp(x, 0, 10)\n"
    calc.write_text(calc.read_text(encoding="utf-8") + extra, encoding="utf-8")
    answer = "Added bounded()."

if servers:  # Serena keeps its notes on a project in the project's folder
    pathlib.Path(".serena").mkdir()
    pathlib.Path(".serena/project.yml").write_text("x: 1\n", encoding="utf-8")
status = "failed" if mode == "mcp_failed" else "connected"
started = [{"name": name, "status": status} for name in servers]
print(json.dumps({"type": "system", "subtype": "init", "mcp_servers": started}))
tool_use = {"type": "tool_use", "name": "Edit", "input": {}}
print(json.dumps({"type": "assistant", "message": {"content": [tool_use, {"type": "text"}]}}))
print(
    json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": answer,
            "num_turns": 3,
            "duration_ms": 1500,
            "duration_api_ms": 1200,
            "total_cost_usd": 0.25,
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "modelUsage": {
                "claude-sonnet-5": {
                    "inputTokens": 100,
                    "outputTokens": 50,
                    "cacheReadInputTokens": 1000,
                    "cacheCreationInputTokens": 200,
                }
            },
            "permission_denials": [],
        }
    )
)

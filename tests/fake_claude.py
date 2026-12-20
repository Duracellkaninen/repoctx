"""Stands in for `claude` in runner tests. Behaviour depends on the prompt and FAKE_CLAUDE_MODE.

- prompt contains BUG: fixes calc.py (unless mode is "noop")
- prompt contains QUESTION: answers mentioning calc.py and `add`
- prompt contains FEATURE: adds a function that uses helpers.clamp
- mode "sleep": hangs (to test the timeout)
Writes its argv and cwd to FAKE_CLAUDE_LOG if set.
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

prompt = argv[argv.index("-p") + 1]
mode = os.environ.get("FAKE_CLAUDE_MODE", "auto")
if log := os.environ.get("FAKE_CLAUDE_LOG"):
    pathlib.Path(log).write_text(json.dumps({"argv": argv, "cwd": os.getcwd()}), encoding="utf-8")
if mode == "sleep":
    time.sleep(60)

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

print(json.dumps({"type": "system", "subtype": "init"}))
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
                "claude-opus-5-5": {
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
